"""exp07 TODO3 on Colab (todo/todo3.md, approved 2026-12-24): pilot stage 3's sessions, preparation, statecheck, target
runs, supervisor and checks (the part 13 request of 2026-12-24, sec. 2). Standard library only: torch is used only in
the processes it starts (train_exp07.py and todo3_statecheck_entry.py, which torchrun runs).

    python -u todo3_run.py probe
    python -u todo3_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces>
    python -u todo3_run.py session units --units <left>
    python -u todo3_run.py session purchase --units-added <units>
    python -u todo3_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo3_run.py setup
    python -u todo3_run.py start <statecheck|target3|target2|target1> --units-now <left>
    python -u todo3_run.py watch [--process <id>]
    python -u todo3_run.py stop --run-id <run_id>
    python -u todo3_run.py classify --run-id <run_id>
    python -u todo3_run.py statecheck-wait
    python -u todo3_run.py statecheck-judge
    python -u todo3_run.py trash
    python -u todo3_run.py decisions
    python -u todo3_run.py drivecheck
    python -u todo3_run.py finish-check
    (each takes --drive <dir>; default /content/drive/MyDrive/optim-cbs/exp07/todo3)

Items (todo3_items.ITEMS, todo3.md "何をするか"): statecheck, target3, trash, target2, target1. start checks, in stage
2's order, and starts nothing when one fails: (1) the repository is this tool's commit (outside the test mode) and no
stage-3 process runs here; (2) an open session of this runtime, with the units read now; (3) the cost:
todo3_items.stage23_check(stage 2's units used, stage 3's, the items done, stage 3's sessions) is ok, else its rows are
shown (and written into the session's record: no run starts, so no ledger has them; a run that starts has the table
and its verdict in its ledger); (4) no stage-3 run that stops it for a talk (nonfinite, data_exhausted, oom,
exception, tool_error, stopped_by_user; a run still running); (5) the probe (torch 2.14.0+cu130, "highest", TF32 off)
and the A100; (6) setup passed in this runtime and todo3_items.prereq_problems is empty; (7) Drive's usageInDrive at
most DRIVE_STOP_BYTES (written into the ledgers); (8) stage 2's summary chosen again is the file and SHA-256 of this
runtime's setup record. trash is its own command (start trash is refused).

statecheck's phase is decided from the records: with (r)'s last attempt killed_for_statecheck, phase 2 resumes it (same
run id, --resume-from-slots <todo3>/<r>/resume) once the first statecheck-wait result of that attempt has matched true,
and is refused otherwise (statecheck-wait runs once per (r) attempt: a second one is refused without reading the Drive
API, since todo3.md's 10-minute wait is one wait per stop); else phase 1 runs (u) from scratch (its next attempt) unless
its last attempt is complete, and then (r)'s first process (todo3_statecheck_entry.py, its next attempt); with both
complete nothing starts. A target run whose last attempt is interrupted resumes in the same attempt when its Drive
resume/ folder holds a slot that is not SLOT_BLANK; a resume that train_exp07 refuses (exp07_resume_select: chosen null,
exit code 2) adds that JSON to the old ledger as resume_refused (it stays interrupted) and the next attempt runs from
scratch in the same start; with no such slot the next attempt runs from scratch.

The Drive API is read only in this tool's own process (statecheck-wait, statecheck-judge, trash, setup's and start's
storageQuota), never in the detached supervisor (the request, sec. 1). The local and Drive ledgers are compared with
wandb_status, wandb_url and wandb_error left out (finish-check, and watch's repush, which first moves Drive's W&B fields
into the local ledger), so that the W&B upload on the CPU runtime is not undone (sec. 2.10).

Imported unchanged from todo1_run.py: probe, probe_command, units_arg, read_at_arg, run_cmd, header_tokens,
reserved_text, mirror_ok_rows, settings_sha256, this_gpu, gpu_state, Sampler, Syncer, last_step_line, drive_api_folder,
DRIVE_AUTH_HINT, drivecheck_files, and Supervisor's live_pid, local_ledger, save_spec, write_ledger, close_ledger,
end_record, heartbeat and stop_requests. Imported unchanged from todo2_run.py: session_units, per_hour, drive_bytes,
gpu_name_of, fetch_data, run_test4, run_boot_ids. Copied from todo2_run.py and changed in their names (exp07-todo2 ->
exp07-todo3, todo2/ -> todo3/, todo2_run -> todo3_run) and as noted in each docstring: current_session, attempts,
run_status, unit_state, record_folders, new_record_folder, records, session_begin, session_add, session_purchase,
session_end, drive_quota, processes_here, setup, setup_problems, ledger_template, start, launch, Supervisor.run, repush,
watch_line, watch, stop_request, classify, drivecheck and finish_check. Copied from todo1_run.py's Supervisor and
changed: open_ledger, watch_runs, run_command and after_command.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib_util().spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib_util().module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def importlib_util():
    import importlib.util
    return importlib.util


R1 = _load("todo1_run", "exp07_todo1_run_tool")  # the aliases the earlier tests use, so all share one module
R2 = _load("todo2_run", "exp07_todo2_run_tool")
TC = R1.TC
C = TC.C
I = _load("todo3_items", "exp07_todo3_items")
I2 = I.I2
RU = _load("todo3_rules", "exp07_todo3_rules")

THIS = Path(__file__).resolve()
TRAIN = HERE / "train_exp07.py"
ENTRY = HERE / "todo3_statecheck_entry.py"
EXIT_REFUSED = 3
KILLED = "killed_for_statecheck"  # the request's sec. 2.1: as stage 1's killed_for_test3
REOPEN = (KILLED, "interrupted")  # the ledgers a resume opens again with a new segment (sec. 2.5, 2.7)
RERUN = (None, "interrupted", "no_ledger")  # a unit whose next attempt runs from scratch (stage 1's rule)
ASK_STATUSES = ("nonfinite", "data_exhausted", "oom", "exception", "tool_error", "stopped_by_user")
W_FIELDS = ("wandb_status", "wandb_url", "wandb_error")
# train_exp07.SLOT_BLANK, copied (this tool imports no torch); the tests compare the two
SLOT_BLANK = b"exp07-resume-slot-blanked\n"
SLOT_FILES = ("state_a.pt", "state_b.pt")
WAIT_LIMIT_S = 600  # todo3.md "再開用の状態": 10 minutes, statecheck's criterion 3 (never shortened)
TIMES3 = dict(WAIT_EVERY_S=10.0, WAIT_MAX_S=600.0, BLANK_EVERY_S=10.0, BLANK_MAX_S=600.0)  # the request's sec. 2.5
STOP_NOTE = ("none per run: todo3.md stops stage 3 when stage 2's and stage 3's units used plus the remaining rows "
             "are over 70 (start's check)")
TALK_SC = "線3のrunを始めずに相談する（todo3.md）"
TALK_TRASH = "線2と線1のrunを始めずに相談する（todo3.md）"
MARKED_NOTE = "印の付いた線があります（todo3.md 段3を始める条件6：始める前にユーザーに知らせる）"
SD_NOTE = "本番の事前登録の前にユーザーに知らせる"

probe = R1.probe
probe_command = R1.probe_command
units_arg, read_at_arg = R1.units_arg, R1.read_at_arg
run_cmd = R1.run_cmd
header_tokens, reserved_text = R1.header_tokens, R1.reserved_text
mirror_ok_rows = R1.mirror_ok_rows
settings_sha256 = R1.settings_sha256
this_gpu = R1.this_gpu
Sampler, Syncer = R1.Sampler, R1.Syncer
last_step_line = R1.last_step_line
drive_api_folder, DRIVE_AUTH_HINT = R1.drive_api_folder, R1.DRIVE_AUTH_HINT
drivecheck_files = R1.drivecheck_files
session_units, per_hour = R2.session_units, R2.per_hour
drive_bytes, gpu_name_of = R2.drive_bytes, R2.gpu_name_of
fetch_data, run_test4 = R2.fetch_data, R2.run_test4
run_boot_ids = R2.run_boot_ids


# ----------------------------------------------------------------------------- paths, names and test sizes

def default_drive():
    """MyDrive/optim-cbs/exp07/todo3: the mirror of the runs and every TODO3 record."""
    return TC.exp07_drive() / "todo3"


def todo2_drive():
    """Stage 2's records (read only)."""
    return TC.exp07_drive() / "todo2"


def current_file():
    return C.tmp_dir() / "todo3_current_process"


def decisions_dir(drive):
    return Path(drive) / "decisions"


def statecheck_dir(drive):
    return Path(drive) / "statecheck"


def tv3(name):
    """The request's intervals of the Drive API's waits; EXP07_TEST_<name> replaces one in test mode only."""
    if C.test_mode() and os.environ.get(f"EXP07_TEST_{name}"):
        return float(os.environ[f"EXP07_TEST_{name}"])
    return TIMES3[name]


def _shrink_spec():
    if C.test_mode() and os.environ.get("EXP07_TEST_TODO3_SHRINK"):
        return json.loads(os.environ["EXP07_TEST_TODO3_SHRINK"])
    return None


def sc_at():
    """statecheck's state steps (15, 30, 45); a test's small runs may name others of the same shape."""
    s = _shrink_spec()
    return tuple(s["state_at"]) if s else tuple(I.STATECHECK_AT)


def sc_kill():
    s = _shrink_spec()
    return s["kill_after"] if s else I.STATECHECK_KILL_AFTER


def sc_steps():
    s = _shrink_spec()
    return s["statecheck_steps"] if s else I.STATECHECK_STEPS


def shrink(run, kind):
    """Test mode only: EXP07_TEST_TODO3_SHRINK (JSON: batch_tokens, microbatch_seqs, val_microbatch_seqs, steps,
    statecheck_steps, state_at, kill_after, extra_raw) makes a run small under its stage-3 name; outside the test mode
    a run is never changed."""
    s = _shrink_spec()
    if s is None:
        return run
    steps = s["statecheck_steps"] if kind == "statecheck" else s["steps"]
    out = dict(run, batch_tokens=s["batch_tokens"], microbatch_seqs=s["microbatch_seqs"],
               val_microbatch_seqs=s["val_microbatch_seqs"], max_steps=steps)
    if run["extra_val"]:
        out["extra_val"] = [dict(step=x, subset_m=1, versions=["raw"]) for x in s["extra_raw"]] + [
            dict(step=steps, subset_m=1, versions="all")]
    return out


def process_args(kind, drive, mode=None):
    """todo3_items.process_args with the mirror at Drive's todo3/; in test mode the state steps are the small ones."""
    args = I.process_args(kind, mirror_dir=drive, mode=mode)
    if _shrink_spec() is not None and "--state-at-steps" in args:
        k = args.index("--state-at-steps")
        args[k + 1] = ",".join(str(x) for x in sc_at())
    return args


# ----------------------------------------------------------------------------- copied from todo2_run (names)

def current_session(drive):
    rid = C.runtime_id()
    mine = [s for s in TC.open_sessions(drive) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open session of this runtime ({rid}); run `todo3_run.py session begin` first (open "
                          f"sessions: {[s['session_id'] for s in TC.open_sessions(drive)]})")
    return mine[0]


def attempts(drive, unit, runs_root=None, parse=None):
    """[(attempt, run_id)] of every folder of a unit on Drive (and, given runs_root, locally)."""
    parse = parse or I.parse_run_id
    found = {}
    for root in [Path(drive)] + ([Path(runs_root)] if runs_root else []):
        for p in root.glob(f"{unit}_a*"):
            parsed = parse(p.name)
            if p.is_dir() and parsed is not None and parsed[0] == unit:
                found[parsed[1]] = p.name
    return sorted(found.items())


def run_status(drive, rid, runs_root=None):
    """A run's status: its end.json's (local first when runs_root is given, then Drive's), else its ledger's, else
    "no_ledger"."""
    for root in ([Path(runs_root)] if runs_root else []) + [Path(drive)]:
        if (root / rid / "end.json").exists():
            return C.read_json(root / rid / "end.json")["status"]
    led = TC.read_ledger(drive, rid)
    return "no_ledger" if led is None else led.get("status")


def unit_state(drive, unit, runs_root=None):
    """(status of the last attempt or None, its attempt, its run_id, next attempt number)."""
    found = attempts(drive, unit, runs_root)
    if not found:
        return None, None, None, 1
    att, rid = found[-1]
    return run_status(drive, rid, runs_root), att, rid, att + 1


def record_folders(drive, role, gpu=None):
    pat = f"{I.PREFIX}{role}_" + (f"{gpu}_" if gpu else "") + "a*"
    out = []
    for p in sorted(Path(drive).glob(pat)):
        tail = p.name.rpartition("_a")[2]
        if p.is_dir() and tail.isdigit() and not I.is_training_name(p.name) and (p / "record.json").exists():
            out.append((int(tail), p))
    return [p for _, p in sorted(out)]


def new_record_folder(drive, role, gpu=None):
    """The next free folder exp07-todo3-<role>[_<gpu>]_a<k> (k counts every folder of the record, failed ones too)."""
    pat = f"{I.PREFIX}{role}_" + (f"{gpu}_" if gpu else "")
    nums = [int(p.name.rpartition("_a")[2]) for p in Path(drive).glob(pat + "a*")
            if p.is_dir() and p.name.rpartition("_a")[2].isdigit() and not I.is_training_name(p.name)]
    k = max(nums, default=0) + 1
    return Path(drive) / f"{pat}a{k}", k


def records(drive, role):
    """Every record of a role (any GPU kind; statecheck's training runs left out), oldest first by its attempt."""
    out = []
    for p in Path(drive).glob(f"{I.PREFIX}{role}_*"):
        tail = p.name.rpartition("_a")[2]
        if p.is_dir() and tail.isdigit() and not I.is_training_name(p.name) and (p / "record.json").exists():
            out.append((int(tail), p.name, C.read_json(p / "record.json"), p))
    return [(p, r) for _, _, r, p in sorted(out, key=lambda t: (t[0], t[1]))]


# ----------------------------------------------------------------------------- sessions (todo2_run's)

def session_begin(drive, units, read_at):
    still = TC.open_sessions(drive)
    if still:
        raise C.ToolError(f"sessions still open: {[s['session_id'] for s in still]}; close them first (session end, or "
                          "end --from-other-runtime for a lost runtime)")
    made = C.runtime_id() is None
    rid = C.runtime_id(create=True)
    sid, k = C.compact(), 1
    while TC.session_path(drive, sid).exists():
        k += 1
        sid = f"{C.compact()}_{k}"
    state = R1.gpu_state()
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=C.boot_id(), test_mode=C.test_mode(),
                opened_at=C.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                gpu_name=state.get("gpu_name"), gpu_kind=gpu_name_of(C.gpu_kind(state.get("gpu_name"))),
                readings=[TC.reading("start", units, read_at=read_at)], purchases=[], items=[], closed=False)
    TC.drive_write(TC.session_path(drive, sid), C.json_text(sess), create=True)
    return sess


def session_add(drive, kind, units, **extra):
    sess = current_session(drive)
    sess["readings"].append(TC.reading(kind, units, **extra))
    TC.save_session(drive, sess)
    return sess


def session_purchase(drive, added):
    sess = current_session(drive)
    sess["purchases"].append(dict(units_added=added, at=C.iso(), epoch=time.time()))
    TC.save_session(drive, sess)
    return sess


def session_end(drive, units, sid=None, other=False):
    if not other:
        sess = current_session(drive)
        sess["readings"].append(TC.reading("end", units))
        sess.update(closed=True, closed_at=C.iso(), connected_s=time.time() - sess["opened_epoch"])
        sess["per_hour"] = dict(per_hour(sess), gpu_kind=sess.get("gpu_kind"), gpu_name=sess.get("gpu_name"))
        TC.save_session(drive, sess)
        return sess
    path = TC.session_path(drive, sid)
    if not path.exists():
        raise C.ToolError(f"{path} does not exist")
    sess = C.read_json(path)
    if sess.get("closed"):
        raise C.ToolError(f"session {sid} is already closed")
    boot = C.boot_id()
    if boot is None or boot == sess.get("boot_id"):
        raise C.ToolError(f"this machine's boot id is {boot!r}, that of session {sid} or unreadable; use end")
    if C.runtime_id() is not None and C.runtime_id() == sess.get("runtime_id"):
        raise C.ToolError(f"this runtime's id is that of session {sid}; use end")
    sess["readings"].append(TC.reading("end", units, from_other_runtime=True))
    sess.update(closed=True, closed_at=C.iso(), closed_from_other_runtime=dict(boot_id=boot, at=C.iso()))
    sess["per_hour"] = dict(per_hour(sess), gpu_kind=sess.get("gpu_kind"), gpu_name=sess.get("gpu_name"))
    TC.save_session(drive, sess)
    return sess


def stage2_used():
    """Stage 2's units used, from its sessions on Drive's todo2/sessions/ (todo2_run's way of counting)."""
    return TC.used_so_far(TC.sessions(todo2_drive()))


def stage3_used(drive):
    return TC.used_so_far(TC.sessions(drive))


# ----------------------------------------------------------------------------- the Drive API (this process only)

def api_service():
    """The Drive API (read only), after the kernel allowed it (cell 0-2b), as todo1_run's drive_usage builds it; tests
    replace this function."""
    try:
        from googleapiclient.discovery import build
        return build("drive", "v3", cache_discovery=False)
    except Exception as e:  # the credentials or the package: the kernel has not allowed the access
        raise C.ToolError(f"Drive APIを読めない（{type(e).__name__}: {e}）。{DRIVE_AUTH_HINT}") from e


def drive_quota():
    """Drive's storageQuota (todo2_run.drive_quota through api_service): the API's Drive must hold
    MyDrive/optim-cbs/exp07, so that it is the mounted account's."""
    svc = api_service()
    try:
        quota = svc.about().get(fields="storageQuota").execute()["storageQuota"]
    except Exception as e:  # the credentials or the request
        raise C.ToolError(f"Drive APIを読めない（{type(e).__name__}: {e}）。{DRIVE_AUTH_HINT}") from e
    try:
        top = drive_api_folder(svc, "root", "optim-cbs")
        exp = drive_api_folder(svc, top, "exp07") if top else None
    except Exception as e:
        raise C.ToolError(f"Drive APIでMyDrive/optim-cbs/exp07を探せない（{type(e).__name__}: {e}）") from e
    if exp is None:
        raise C.ToolError("Drive APIのアカウントにMyDrive/optim-cbs/exp07がない。0-2のmountと同じアカウントで0-2bを実行する")
    return quota


def drive_parts(drive):
    """The folder names from My Drive to the mounted path drive (the API walks them)."""
    root = (TC.mount_point() / "MyDrive").resolve()
    try:
        return Path(drive).resolve().relative_to(root).parts
    except ValueError:
        raise C.ToolError(f"{drive} is not under {root}: the Drive API cannot find it") from None


def api_folder(svc, drive, *names):
    """The id of <drive>/<names...> by drive_api_folder from My Drive, or None (a folder not there, or in the trash)."""
    fid = "root"
    for name in drive_parts(drive) + tuple(names):
        fid = drive_api_folder(svc, fid, name)
        if fid is None:
            return None
    return fid


def api_list(svc, q):
    """Every file of a query, page after page."""
    out, token = [], None
    while True:
        res = svc.files().list(q=q, fields="nextPageToken,files(id,name,size,md5Checksum,trashedTime,parents)",
                               pageToken=token, pageSize=1000).execute()
        out += res.get("files", [])
        token = res.get("nextPageToken")
        if not token:
            return out


def api_slots(svc, folder_id):
    """{state_a.pt, state_b.pt: dict(count, size, md5)} of the files not in the trash in a resume/ folder (size and
    md5 only when there is exactly one of the name)."""
    files = api_list(svc, f"'{folder_id}' in parents and trashed = false")
    out = {}
    for name in SLOT_FILES:
        same = [f for f in files if f.get("name") == name]
        one = same[0] if len(same) == 1 else None
        out[name] = dict(count=len(same), size=None if one is None or one.get("size") is None else int(one["size"]),
                         md5=None if one is None else one.get("md5Checksum"))
    return out


def md5_file(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- stage 2's summary

def stage2_summaries():
    """[(name, summary or None, SHA-256 of its bytes)] of every todo2_*.json in Drive's todo2/check/."""
    folder = todo2_drive() / "check"
    out = []
    for p in sorted(folder.glob("todo2_*.json")) if folder.is_dir() else []:
        raw = p.read_bytes()
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        out.append((p.name, obj, C.sha256_bytes(raw)))
    return out


def choose_summary():
    """todo3.md 段3を始める条件 2: the summary todo3_items.choose_stage2_summary picks and its values (ToolError when there
    is none; ValueError from stage2_values as it is)."""
    items = stage2_summaries()
    chosen = I.choose_stage2_summary([(n, s) for n, s, _ in items])
    if chosen is None:
        raise C.ToolError(f"no passing stage-2 summary todo2_<UTC time>.json in {todo2_drive() / 'check'} "
                          f"(files: {[n for n, _, _ in items]}; todo3.md 段3を始める条件2)")
    name, summary = chosen
    vals = I.stage2_values(summary)
    return dict(file=name, sha256=next(h for n, _, h in items if n == name), values=vals,
                units_used=summary.get("units_used"), files=[n for n, _, _ in items])


def values_lines(summ):
    """What setup shows of stage 2's values."""
    v = summ["values"]
    lines = [f"stage 2's summary: {summ['file']} (SHA-256 {summ['sha256']})"]
    for line in (3, 2, 1):
        lines.append(f"line {line}: LR {v['center'][line]!r}, mark {v['mark'][line]}")
    lines.append(f"aux multiplier {v['aux_mult']!r}; radius {v['radius']}; 0.9995 added {v['add_09995']}; mode "
                 f"{v['mode']}; line 1's polar {v['polar_impl'] or 'the current method'}")
    if v["marked"]:
        lines.append(MARKED_NOTE + ": " + ", ".join(f"line {m['line']} ({m['mark']})" for m in v["marked"]))
    return lines


def summary_ref(summ):
    return dict(file=summ["file"], sha256=summ["sha256"])


# ----------------------------------------------------------------------------- setup

def processes_here():
    """The todo3 processes of this runtime whose supervisor still lives."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("process_*/process.json")) if root.is_dir() else []:
        try:
            spec = C.read_json(p)
        except (OSError, ValueError):
            continue
        if spec.get("group") == I.GROUP and spec.get("status") != "ended" and \
                C.alive_here(spec.get("supervisor_pid"), "todo3_run"):
            out.append(spec["process_id"])
    return out


def setup_data(rec):
    """Stage 2's data steps (todo2_run.setup): the reserved files moved back, exp04's fetch, the manifest, the tokens,
    reserved_files.json against Drive's exp07/data/, the reserved files moved out, test 4. Tests replace it."""
    data, res_dir = TC.data_dir(), TC.reserved_dir()
    back = []
    for n in TC.RESERVED:  # an earlier setup of this runtime moved them; the fetch and manifest want all 21
        if (res_dir / n).exists():
            if (data / n).exists():
                raise C.ToolError(f"{n} is both in {data} and in {res_dir}")
            data.mkdir(parents=True, exist_ok=True)
            shutil.move(str(res_dir / n), str(data / n))
            back.append(n)
    rec["steps"].append(dict(step="reserved files moved back for the fetch", files=back))
    out, err = fetch_data(data)
    rec["steps"].append(dict(step="exp04 fetch_data.py", ok=out is not None, output=(out or err or "")[-2000:]))
    if out is None:
        raise C.ToolError(f"fetch_data.py: {err}")
    manifest = TC.data_root() / "manifest.json"
    rec["manifest_sha256"] = C.sha256_file(manifest)
    if rec["manifest_sha256"] != TC.MANIFEST_SHA256:
        raise C.ToolError(f"manifest {rec['manifest_sha256']}, {TC.MANIFEST_SHA256} expected")
    rec["tokens"] = {n: header_tokens(data / n) for n in TC.DATA_FILES}
    text, train = reserved_text(data)
    rec["reserved"] = json.loads(text)
    rec["train_tokens"] = sum(rec["tokens"][n] for n in train)
    rec["train_tokens_ok"] = rec["train_tokens"] >= TC.MIN_TRAIN_TOKENS
    if not rec["train_tokens_ok"]:
        raise C.ToolError(f"the 17 training files hold {rec['train_tokens']} tokens, fewer than {TC.MIN_TRAIN_TOKENS}")
    shared = TC.data_drive() / "reserved_files.json"
    if shared.exists():
        if shared.read_text() != text:
            raise C.ToolError(f"{shared} differs from this runtime's reserved_files.json")
    else:
        TC.drive_write(shared, text, create=True)
    C.write_checked(TC.reserved_json_local(), text)
    rec["reserved_files_sha256"] = C.sha256_bytes(text.encode())
    res_dir.mkdir(parents=True, exist_ok=True)
    for n in TC.RESERVED:
        shutil.move(str(data / n), str(res_dir / n))
    rec["steps"].append(dict(step="reserved files moved out of the training folder", to=str(res_dir)))
    out_json = C.tmp_dir() / f"test4_{C.compact()}.json"
    out, err = run_test4(data, out_json)
    rec["test4"] = C.read_json(out_json) if out_json.exists() else dict(passed=False, error=err)
    if rec["test4"].get("passed") is not True:
        raise C.ToolError("test 4 did not pass")


def setup(drive):
    """todo2_run.setup on the A100 only, in the request's order (sec. 2.3): the probe, 1 stage 2's data steps, 2 Drive's
    usage, 3 stage 2's summary, 4 stage 2's units used; any failure makes the record failed."""
    TC.require_drive()
    sess = current_session(drive)
    if processes_here():
        raise C.ToolError(f"todo3 processes still run here: {processes_here()}")
    info = probe()
    gpu = info.get("gpu_kind")
    if gpu != I.GPU:
        raise C.Refused(f"setup runs on the A100 runtime only (todo3.md 固定する条件); this runtime's GPU is {gpu!r}")
    folder, k = new_record_folder(drive, "setup", gpu)
    rec = dict(record_id=folder.name, role="setup", gpu=gpu, attempt=k, experiment=I.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), probe=info, commit=TC.commit(), revision=TC.REVISION, hf_repo=TC.HF_REPO,
               drive_stop_bytes=I.DRIVE_STOP_BYTES, steps=[])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        if info["failures"]:
            raise C.ToolError("probe: " + "; ".join(info["failures"]))
        setup_data(rec)  # 1
        quota = drive_quota()  # 2
        rec.update(storage_quota=quota, drive_usage_bytes=drive_bytes(quota))
        if rec["drive_usage_bytes"] > I.DRIVE_STOP_BYTES:
            raise C.ToolError(f"Drive's usageInDrive {rec['drive_usage_bytes']} bytes is over {I.DRIVE_STOP_BYTES} "
                              "(todo3.md 段3を始める条件4)")
        summ = choose_summary()  # 3
        rec["stage2"] = dict(file=summ["file"], sha256=summ["sha256"], files_seen=summ["files"],
                             values=summ["values"], sources=summ["values"]["sources"],
                             marked=summ["values"]["marked"], versions=summ["values"]["versions"])
        rec["stage2_units"] = dict(sessions=str(stage2_used()), summary_units_used=summ["units_used"],  # 4
                                   used_for_the_stop="sessions")
        rec["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


def this_setup(drive):
    """This runtime's last complete setup record (by its runtime id), or None."""
    rid = C.runtime_id()
    mine = [r for _, r in records(drive, "setup") if rid is not None and r.get("runtime_id") == rid
            and r.get("status") == "complete"]
    return mine[-1] if mine else None


def setup_problems(drive):
    """Why nothing may start here, or []: setup's files in this runtime and this runtime's last complete setup record
    (todo2_run.setup_problems, by this runtime's id: todo3.md's "このランタイムでsetupが通っている")."""
    out = []
    local, shared = TC.reserved_json_local(), TC.data_drive() / "reserved_files.json"
    if not local.exists():
        return [f"{local} does not exist: run setup in this runtime"]
    if not shared.exists() or shared.read_bytes() != local.read_bytes():
        out.append(f"{local} is not {shared}")
    spec = json.loads(local.read_text())
    listing = sorted(p.name for p in TC.data_dir().glob("fineweb_train_*.bin"))
    if listing != sorted(spec["train_files"]):
        out.append(f"{TC.data_dir()} does not hold exactly the 17 training files")
    if any((TC.data_dir() / r["name"]).exists() for r in spec["reserved"]):
        out.append("a reserved file is in the training folder")
    rec = this_setup(drive)
    if rec is None:
        out.append("no complete setup record of this runtime")
    elif (rec.get("test4") or {}).get("passed") is not True:
        out.append(f"test 4 did not pass in this runtime's setup record ({rec.get('record_id')})")
    return out


# ----------------------------------------------------------------------------- the runs of stage 3

def all_units(drive, runs_root=None):
    """Every training unit of stage 3 with a folder on Drive (and locally, given runs_root)."""
    names = set()
    for root in [Path(drive)] + ([Path(runs_root)] if runs_root else []):
        if not root.is_dir():
            continue
        for p in root.glob(f"{I.PREFIX}*"):
            parsed = I.parse_run_id(p.name)
            if p.is_dir() and parsed is not None and I.is_training_name(p.name):
                names.add(parsed[0])
    return sorted(names)


def sc_unit(tag):
    return I.unit_name("statecheck", 3, I.STATECHECK_LR, tag)


def target_state(drive, item, runs_root=None, center=None):
    """(unit, status, attempt, run_id, next attempt) of a target item. Without center, its unit is the one found on
    Drive (None when none is); with center (stage 2's), a unit of the line at another LR refuses."""
    line = I.TARGET_LINE[item]
    units = [u for u in all_units(drive, runs_root) if I.role_of(u) == "target" and I.line_of_name(u) == line]
    if center is not None:
        want = I.unit_name("target", line, center)
        other = [u for u in units if u != want]
        if other:
            raise C.Refused(f"line {line} has target runs at another LR: {other}, not {want} (stage 2's summary is not "
                            "the one they used)")
        units = [want]
    if len(units) > 1:
        raise C.ToolError(f"line {line} has more than one target unit: {units}")
    if not units:
        return None, None, None, None, 1
    return (units[0],) + unit_state(drive, units[0], runs_root)


def target_status(drive, item, runs_root=None):
    return target_state(drive, item, runs_root)[1]


def statecheck_records(drive):
    return records(drive, "statecheck")


def last_statecheck(drive):
    recs = statecheck_records(drive)
    return recs[-1] if recs else (None, None)


def crit(rec, n):
    return (rec or {}).get("criteria", {}).get(str(n))


def passed_1to4(rec):
    return rec is not None and all(crit(rec, n) is True for n in (1, 2, 3, 4))


def done_items(drive, runs_root=None):
    """The request's sec. 2.4 (3): statecheck when a statecheck-judge record exists, target<n> when its last attempt is
    complete, trash when a statecheck record has criterion 5 written."""
    recs = [r for _, r in statecheck_records(drive)]
    done = set()
    if any(r.get("kind") == "judge" for r in recs):
        done.add("statecheck")
    if any(crit(r, 5) is not None for r in recs):
        done.add("trash")
    for item in I.TARGET_ITEMS:
        if target_status(drive, item, runs_root) == "complete":
            done.add(item)
    return done


def cost_check(drive, runs_root=None):
    return I.stage23_check(stage2_used(), stage3_used(drive), done_items(drive, runs_root), len(TC.sessions(drive)))


def cost_lines(check):
    lines = [f"units used: stage 2 {check['stage2_used']}, stage 3 {check['stage3_used']}",
             "remaining rows (todo3.md 費用と上限): " + ", ".join(f"{r['name']} {r['units']}" for r in check["rows"]),
             f"stage 2 + stage 3 + remaining = {check['total']} (stop above {check['limit']})"]
    if not check["ok"]:
        lines.append(f"over {check['limit']}: nothing starts; stage 3 stops for a talk (todo3.md 止める条件)")
    return lines


def ask_problems(drive, runs_root=None):
    """todo3.md 止める規則とやり直し: the stage-3 and statecheck runs that stop stage 3 for a talk."""
    out = []
    for unit in all_units(drive, runs_root):
        status, _, rid, _ = unit_state(drive, unit, runs_root)
        if status == "running":
            out.append(f"{rid} is still running (classify it first if it is not)")
        elif status in ASK_STATUSES:
            out.append(f"{rid} ended {status}")
    return out


def facts(drive, setup_rec, runs_root=None):
    """The prerequisites' facts (todo3_items.PREREQS) from the records; setup_here is start's setup_problems, checked
    before. The target units are those of the LRs in this runtime's setup record (check 8 makes them the summary's)."""
    _, last = last_statecheck(drive)
    center = {int(k): v for k, v in setup_rec["stage2"]["values"]["center"].items()}
    st = {item: target_state(drive, item, runs_root, center[I.TARGET_LINE[item]])[1] for item in I.TARGET_ITEMS}
    return dict(setup_here=True, statecheck_1to4=passed_1to4(last), target3_complete=st["target3"] == "complete",
                statecheck_5=crit(last, 5) is True, target2_complete=st["target2"] == "complete")


# ----------------------------------------------------------------------------- what start runs

def slots_on_drive(drive, rid):
    """{slot: dict(size, blank)} of the slots in Drive's <rid>/resume/ (through the mount)."""
    out = {}
    for s in ("a", "b"):
        p = Path(drive) / rid / "resume" / f"state_{s}.pt"
        if p.is_file():
            size = p.stat().st_size
            out[s] = dict(size=size, blank=size == len(SLOT_BLANK) and p.read_bytes() == SLOT_BLANK)
    return out


def wait_results(drive, rid):
    """statecheck-wait's results for a run id, oldest first."""
    folder = statecheck_dir(drive)
    found = [C.read_json(p) for p in folder.glob(f"wait_{rid}_*.json")] if folder.is_dir() else []
    return sorted(found, key=lambda w: (w.get("epoch", 0), w.get("at", "")))


def first_wait(drive, rid):
    """The result that counts (the request of 2026-12-25): the attempt's first, by epoch. statecheck-wait writes one per
    attempt; a file put there by hand does not replace it."""
    found = wait_results(drive, rid)
    return found[0] if found else None


def run_spec(keys, kind, meta):
    run = shrink(dict(keys["run"]), kind)
    return dict(run=run, meta=dict(meta, unit=keys["unit"], attempt=int(keys["run_id"].rpartition("_a")[2])))


def stage2_used_by(kind, vals, line=None):
    """The stage-2 values a run uses, with their sources (todo3.md 固定する条件)."""
    if kind == "statecheck":
        keys = ("radius", "add_09995")
    else:
        keys = ("center", "aux_mult", "radius", "add_09995", "mode") + (("polar_impl",) if line == 1 else ())
    used = {k: (vals[k][line] if k == "center" else vals[k]) for k in keys}
    srcs = {k: vals["sources"][f"center_{line}" if k == "center" else k] for k in keys}
    if line is not None:
        used["mark"] = vals["mark"][line]
        srcs["mark"] = vals["sources"][f"mark_{line}"]
    return dict(values=used, sources=srcs)


def statecheck_plan(drive, vals, runs_root=None):
    """The request's sec. 2.5: phase 1, phase 2, or None when (u) and (r) are both complete."""
    data, reserved = str(TC.data_dir()), str(TC.reserved_json_local())
    used = stage2_used_by("statecheck", vals)
    us, uatt, urid, unext = unit_state(drive, sc_unit("u"), runs_root)
    rs, ratt, rrid, rnext = unit_state(drive, sc_unit("r"), runs_root)
    if us == "complete" and rs == "complete":
        return None

    def keys(tag, att):
        return I.statecheck_keys(tag, att, radius=vals["radius"], add_09995=vals["add_09995"], data_dir=data,
                                 reserved_files=reserved)
    meta = dict(item="statecheck", kind="statecheck", stage2_used=used)
    if rs == KILLED:
        if us != "complete":
            raise C.Refused(f"{rrid} is {KILLED} but (u)'s last attempt is {us}: phase 2 waits for a complete (u) "
                            "(a talk)")
        led = TC.read_ledger(drive, rrid) or {}
        wait = first_wait(drive, rrid)
        if wait is None or wait.get("matched") is not True:
            raise C.Refused(f"{rrid}: the first statecheck-wait result of this attempt is "
                            f"{None if wait is None else wait.get('matched')}, not matched true: (r) is not resumed "
                            "until Drive's slots are known to be the local ones (the request's sec. 2.5; a talk)")
        cmd = dict(entry="resume", tag="r", resume=True, phase=2, wait=dict(file=wait.get("file"),
                                                                            matched=True, seconds=wait.get("seconds")),
                   kill=led.get("kill"), runs=[run_spec(keys("r", ratt), "statecheck", dict(meta, tag="r",
                                                                                          retry_of=None))])
        return dict(phase=2, commands=[cmd])
    cmds = []
    if us != "complete":
        if us not in RERUN:
            raise C.Refused(f"(u)'s last attempt {urid} is {us}: nothing starts (a talk)")
        cmds.append(dict(entry="train", tag="u", resume=False, phase=1, runs=[run_spec(
            keys("u", unext), "statecheck", dict(meta, tag="u", retry_of=urid))]))
    if rs in RERUN:
        cmds.append(dict(entry="statecheck_kill", tag="r", resume=False, phase=1, runs=[run_spec(
            keys("r", rnext), "statecheck", dict(meta, tag="r", retry_of=rrid))]))
    elif rs == "complete":
        raise C.Refused(f"(r) {rrid} is complete but (u) is {us}: the flow is not statecheck's (a talk)")
    else:
        raise C.Refused(f"(r)'s last attempt {rrid} is {rs}: nothing starts (a talk)")
    return dict(phase=1, commands=cmds)


def target_plan(drive, item, vals, runs_root=None):
    """The request's sec. 2.7: None when the item's last attempt is complete; a resume (with the next attempt from
    scratch as its fallback) when it is interrupted with a slot on Drive that is not SLOT_BLANK; else the next
    attempt from scratch."""
    line = I.TARGET_LINE[item]
    center = vals["center"][line]
    unit, status, att, rid, nxt = target_state(drive, item, runs_root, center)
    if status == "complete":
        return None

    def keys(a):
        return I.target_keys(line, a, lr=center, aux_mult=vals["aux_mult"], radius=vals["radius"],
                             add_09995=vals["add_09995"], data_dir=str(TC.data_dir()),
                             reserved_files=str(TC.reserved_json_local()),
                             polar_impl=vals["polar_impl"] if line == 1 else None)
    meta = dict(item=item, kind="target", line=line, stage2_used=stage2_used_by("target", vals, line))
    fresh = dict(entry="train", resume=False, runs=[run_spec(keys(nxt), "target", dict(meta, retry_of=rid))])
    if status == "interrupted":
        slots = slots_on_drive(drive, rid)
        usable = sorted(s for s, v in slots.items() if not v["blank"])
        if usable:
            return dict(commands=[dict(entry="resume", resume=True, slots_seen=slots, fallback=fresh,
                                       runs=[run_spec(keys(att), "target", dict(meta, retry_of=None))])])
        fresh["no_slot"] = slots
        return dict(commands=[fresh])
    if status not in RERUN:
        raise C.Refused(f"{rid} is {status}: nothing starts (a talk)")
    return dict(commands=[fresh])


# ----------------------------------------------------------------------------- start and launch

def ledger_template(run, meta, base):
    """The ledger's fields at a run's start (the 19 required fields, todo3.md "記録"), as todo2_run's with stage 3's
    values: the item's row as the estimate, stage 2's summary and the values the run uses, and start's cost check."""
    polar, mu = run["polar"], run["mu"]
    item = meta["item"]
    return dict(
        run_id=run["run_id"], protocol_revision=base["commit"], role=I.role_of(meta["unit"]),
        method=I.method(polar, mu), horizon_ot=f"fixed_{run['max_steps']}_steps",
        global_sequences=run["batch_tokens"] // 1024, tokens_per_update=run["batch_tokens"],
        seed_role="init_and_data_order", seed=run["seed"], model_parameters=TC.N_PARAMS,
        planned_tokens=run["max_steps"] * run["batch_tokens"], gpu_model=base["probe"].get("gpu_name"), gpu_count=1,
        estimated_gpu_hours=round(float(I.COST[item]) / I2.A100_UNITS_PER_HOUR, 4), hard_gpu_hour_cap=STOP_NOTE,
        data_manifest_hash=base["manifest_sha"], optimizer_config_hash=settings_sha256(run),
        lr_schedule_hash=base["code_sha"], experiment=I.EXPERIMENT,
        unit=meta["unit"], attempt=meta["attempt"], retry_of=meta.get("retry_of"), item=item, tag=meta.get("tag"),
        line=I.line_of(polar, mu), polar=polar, mu=mu, batch_tokens=run["batch_tokens"], lr_ref=run["lr_ref"],
        aux_mult=run["aux_mult"], warmup_steps=run["warmup_steps"], microbatch_seqs=run["microbatch_seqs"],
        max_steps=run["max_steps"], polar_impl=run.get("polar_impl"), ewa_taus=run["ewa_taus"],
        ewa_radius=run["ewa_radius"], gpu_kind=base["probe"].get("gpu_kind"), probe=base["probe"],
        session_id=base["session_id"], units_before=base["units_before"],
        drive_usage_bytes=base["drive_usage_bytes"], drive_stop_bytes=I.DRIVE_STOP_BYTES,
        process_args=meta["process_args"], stage2_summary=base["stage2"]["summary"],
        stage2_values_used=meta["stage2_used"]["values"], stage2_sources=meta["stage2_used"]["sources"],
        stage2_marked=base["stage2"]["marked"], cost_check=base["cost"], test_mode=C.test_mode(),
        code_file=TC.CODE_REL, code_sha256=base["code_sha"], wandb_status="not_attempted", wandb_url=None)


def start(args):
    drive = Path(args.drive) if args.drive else default_drive()
    runs_root = C.runs_root()
    TC.require_drive()
    if args.item == "trash":
        raise C.Refused("trash is not started: run `todo3_run.py trash` (the request's sec. 2.6)")
    # 1
    if not C.test_mode() and TC.REPO.resolve() != TC.colab_repo().resolve():
        raise C.ToolError(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    if not C.test_mode() and TC.repo_problems():
        raise C.ToolError("; ".join(TC.repo_problems()))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo3 process still runs here: {here} (watch it, or stop it)")
    # 2
    sess = session_add(drive, "units", args.units_now, source=f"start {args.item}")
    # 3
    cost = cost_check(drive, runs_root)
    print("\n".join(cost_lines(cost)))
    if not cost["ok"]:
        sess.setdefault("items", []).append(dict(item=args.item, at=C.iso(), refused="cost", cost_check=cost))
        TC.save_session(drive, sess)
        print(f"REFUSED: the cost check: {cost['total']} is over {cost['limit']} (todo3.md 止める条件; the table and "
              "its verdict are in the session's record)", file=sys.stderr)
        return EXIT_REFUSED, None
    # 4
    problems = ask_problems(drive, runs_root)
    if problems:
        raise C.Refused("stage 3 stops for a talk (todo3.md 止める規則とやり直し): " + "; ".join(problems))
    # 5
    info = probe()
    if info["failures"]:
        raise C.Refused("probe: " + "; ".join(info["failures"]))
    if info.get("gpu_kind") != I.GPU:
        raise C.Refused(f"GPU: stage 3 runs on the A100 only (todo3.md 固定する条件), not {info.get('gpu_kind')!r}")
    # 6
    bad = setup_problems(drive)
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    setup_rec = this_setup(drive)
    bad = I.prereq_problems(args.item, facts(drive, setup_rec, runs_root))
    if bad:
        raise C.Refused("; ".join(bad))
    # 7
    usage = drive_bytes(drive_quota())
    print(f"Drive usageInDrive: {usage} bytes (stop above {I.DRIVE_STOP_BYTES})")
    if usage > I.DRIVE_STOP_BYTES:
        raise C.Refused(f"Drive's usageInDrive {usage} bytes is over {I.DRIVE_STOP_BYTES} (todo3.md 段3を始める条件4)")
    # 8
    try:
        summ = choose_summary()
    except (C.ToolError, ValueError) as e:
        raise C.Refused(f"stage 2's summary: {e}") from e
    mine = setup_rec["stage2"]
    if (summ["file"], summ["sha256"]) != (mine["file"], mine["sha256"]):
        raise C.Refused(f"stage 2's summary chosen now is {summ['file']} ({summ['sha256']}), not this runtime's "
                        f"setup's {mine['file']} ({mine['sha256']}): run setup again")
    vals = summ["values"]
    if args.item == "statecheck":
        plan = statecheck_plan(drive, vals, runs_root)
        if plan is None:
            print("nothing to start: (u) and (r) are both complete; run `todo3_run.py statecheck-judge`")
            return 0, None
    else:
        plan = target_plan(drive, args.item, vals, runs_root)
        if plan is None:
            print(f"nothing to start: {args.item} is complete")
            return 0, None
    return 0, launch(args.item, plan, drive, info, sess, args.units_now, usage, cost, summ)


def train_argv(runs_file, kind, drive, mode, resume_rid=None):
    argv = ["--runs", str(runs_file), "--out-dir", str(C.runs_root())] + process_args(kind, drive, mode)
    if resume_rid is not None:
        argv += ["--resume-from-slots", str(Path(drive) / resume_rid / "resume")]
    if C.test_mode() and os.environ.get("EXP07_TEST_NO_COMPILE") == "1":
        argv.append("--no-compile")
    return argv


def command_line_of(cmd, runs_file, drive, torchrun, pdir, mode):
    head = [torchrun, "--standalone", "--nproc_per_node=1"]
    rid = cmd["run_ids"][0]
    targv = train_argv(runs_file, cmd["kind_of_run"], drive, mode, rid if cmd["resume"] else None)
    if cmd["entry"] == "statecheck_kill":
        return head + [str(ENTRY), "--stop-run", rid, "--marker", str(pdir / "kill_r.json"), "--stop-after",
                       str(sc_kill()), "--state-step", str(sc_at()[-1]), "--slot", "a", "--", *targv]
    return head + [str(TRAIN), *targv]


def prepare_command(cmd, name, pdir, drive, torchrun, mode, base, ledgers):
    """A command's runs file, ledger template and command line (cmd's runs consumed)."""
    entries = cmd.pop("runs")
    runs = [e["run"] for e in entries]
    runs_file = pdir / f"runs_{name}.json"
    C.write_checked(runs_file, json.dumps(runs, indent=1) + "\n")
    kind = entries[0]["meta"]["kind"]
    pargs = process_args(kind, drive, mode if kind == "target" else None)
    for e in entries:
        meta = dict(e["meta"], process_args=pargs)
        ledgers[e["run"]["run_id"]] = ledger_template(e["run"], meta, base)
    cmd.update(kind="train", kind_of_run=kind, run_ids=[e["run"]["run_id"] for e in entries],
               metas={e["run"]["run_id"]: dict(e["meta"], process_args=pargs) for e in entries}, runs_file=str(runs_file))
    cmd["command"] = command_line_of(cmd, runs_file, drive, torchrun, pdir, mode)
    return cmd


def launch(item, plan, drive, info, sess, units_before, usage, cost, summ):
    """todo2_run.launch for stage 3's training commands: one process, its commands in order (statecheck's phase 1 has
    (u) and (r)), and a target resume's fallback prepared here and added by the supervisor when train_exp07 refuses
    the resume."""
    pid = C.compact()
    pdir = C.supervisor_root() / f"process_{pid}"
    pdir.mkdir(parents=True)
    commit = TC.commit()
    manifest = TC.data_root() / "manifest.json"
    vals = summ["values"]
    base = dict(commit=commit, probe=info, manifest_sha=C.sha256_file(manifest) if manifest.exists() else None,
                code_sha=C.sha256_file(TRAIN), session_id=sess["session_id"], units_before=units_before,
                drive_usage_bytes=usage, cost=cost, process_id=pid,
                stage2=dict(summary=summary_ref(summ), marked=vals["marked"]))
    torchrun = info.get("torchrun") or "torchrun"
    ledgers, cmds = {}, []
    for k, cmd in enumerate(plan["commands"]):
        fb = cmd.pop("fallback", None)
        cmd = prepare_command(dict(cmd, index=k), str(k), pdir, drive, torchrun, vals["mode"], base, ledgers)
        if fb is not None:
            cmd["fallback"] = prepare_command(dict(fb), f"{k}_fallback", pdir, drive, torchrun, vals["mode"], base,
                                              ledgers)
        cmds.append(cmd)
    drive_pdir = Path(drive) / cmds[0]["run_ids"][0] / "supervisor" / f"process_{pid}"
    spec = dict(process_id=pid, group=I.GROUP, item=item, kind="train", phase=plan.get("phase"), status="starting",
                created_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
                commit=commit, test_mode=C.test_mode(), drive=str(drive), runs_root=str(C.runs_root()),
                drive_process_dir=str(drive_pdir), commands=cmds, chain=False, ledgers=ledgers, ledger_base=base,
                record=None, heartbeats=[], cost_at_start=cost, stage2_summary=summary_ref(summ))
    C.write_checked(pdir / "process.json", C.json_text(spec))
    sess.setdefault("items", []).append(dict(item=item, process_id=pid, at=C.iso(), phase=plan.get("phase"),
                                             run_ids=[r for c in cmds for r in c["run_ids"]], cost_check=cost))
    TC.save_session(drive, sess)
    C.write_checked(current_file(), pid + "\n")
    out = open(pdir / "supervisor.log", "ab")
    sup = subprocess.Popen([sys.executable, "-u", str(THIS), "supervise", "--process", pid], cwd=pdir,
                           env=TC.child_env(), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                           start_new_session=True)
    out.close()
    started = pdir / "started.json"
    deadline = time.monotonic() + TC.tv("START_WAIT_S")
    while time.monotonic() < deadline and not started.exists() and sup.poll() is None:
        time.sleep(0.1)
    if not started.exists():
        if sup.poll() is None:
            TC.stop_tree(sup.pid, reap=sup.poll)
        raise C.ToolError(f"the supervisor did not start its first command ({pdir / 'supervisor.log'}); process {pid}")
    print(f"process: {pid} ({item}" + (f", phase {plan['phase']}" if plan.get("phase") else "") + ")")
    for cmd in cmds:
        how = {"train": "from scratch", "statecheck_kill": "first process, stopped after step "
               f"{sc_kill()} once step {sc_at()[-1]}'s slot a is on Drive", "resume": "resumed from Drive's slots"}
        print(f"runs: {', '.join(cmd['run_ids'])} ({how[cmd['entry']]})")
        if cmd.get("fallback"):
            print(f"  if the resume is refused: {', '.join(cmd['fallback']['run_ids'])} from scratch")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return pid


# ----------------------------------------------------------------------------- supervisor

def select_line(path):
    """The JSON of train_exp07's exp07_resume_select: line in a process's output, or None."""
    if not Path(path).exists():
        return None
    found = None
    for line in Path(path).read_text(errors="replace").splitlines():
        k = line.find("exp07_resume_select: ")
        if k >= 0:
            try:
                found = json.loads(line[k + len("exp07_resume_select: "):])
            except ValueError:
                continue
    return found


class Supervisor(R1.Supervisor):
    """todo1_run.Supervisor with stage 3's commands: statecheck's (r) stopped by its entry and its folder moved, the
    resumes' ledgers opened again only once train_exp07 chose a slot, a target resume's refusal recorded and its
    fallback run, and no further command after one whose runs did not end as they should."""

    def __init__(self, process_id):
        super().__init__(process_id)
        self.halted = None

    def item(self):
        return self.spec["item"]

    def out_file(self, cmd):
        return self.pdir / f"torchrun_{cmd['index']}.out"

    def open_ledger(self, rid, index, select=None):
        """todo1_run's open_ledger: a resume opens a killed_for_statecheck or interrupted ledger again with a new
        segment (the request's sec. 2.5 and 2.7) and adds the resume's selection; a run that is not a resume must have
        no ledger yet. The start's values (session, units, Drive's usage, the cost check) go into the segment."""
        tpl = self.spec["ledgers"][rid]
        old = TC.read_ledger(self.drive, rid)
        base = self.spec["ledger_base"]
        seg = dict(process_id=self.spec["process_id"], item=self.spec["item"], index=index,
                   drive_process_dir=str(self.drive_pdir), session_id=self.spec["session_id"],
                   runtime_id=C.runtime_id(), boot_id=C.boot_id(), opened_at=C.iso(), opened_epoch=time.time(),
                   units_before=base["units_before"], drive_usage_bytes=base["drive_usage_bytes"],
                   cost_check=base["cost"], stage2_summary=base["stage2"]["summary"])
        if old is not None:
            if select is None:
                raise C.ToolError(f"{rid}: a ledger exists already and this command is not its resume")
            if old.get("status") not in REOPEN:
                raise C.ToolError(f"{rid}: its ledger is {old.get('status')}, not one of {REOPEN}")
            led = dict(old, status="running", status_note=None, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                       supervisor_pid=os.getpid(), torchrun_pid=self.live_pid())
            led["segments"] = list(old.get("segments", [])) + [seg]
            led["resumes"] = list(old.get("resumes", [])) + [dict(
                process_id=self.spec["process_id"], reopened_from=old.get("status"), select=select, at=C.iso())]
            TC.check_required(led, old)
        else:
            now = time.time()
            led = dict(tpl, status="running", status_note=None, start_time=C.iso(), start_epoch=now,
                       runtime_id=C.runtime_id(), boot_id=C.boot_id(), supervisor_pid=os.getpid(),
                       torchrun_pid=self.live_pid(), heartbeats=[], stop_requests_accepted=[],
                       stop_requests_ignored=[], segments=[seg],
                       process=dict(id=self.spec["process_id"], files=str(self.drive_pdir), index=index,
                                    run_ids=[r for c in self.spec["commands"] for r in c["run_ids"]]))
            if select is not None:
                led["resumes"] = [dict(process_id=self.spec["process_id"], reopened_from=None, select=select,
                                       at=C.iso())]
            TC.check_required(led)
        self.open[rid] = led
        self.write_ledger(rid, led)
        TC.drive_write(TC.ledger_path(self.drive, rid), C.json_text(led))  # the start is on Drive before training
        return led

    def watch_runs(self, cmd):
        """todo1_run's watch_runs; a resume's run is opened only after train_exp07 printed its chosen slot."""
        for i, rid in enumerate(cmd["run_ids"]):
            if rid in self.closed:
                continue
            local = self.runs_root / rid
            if rid not in self.open and (local / "config.json").exists():
                if cmd.get("resume"):
                    sel = select_line(self.out_file(cmd))
                    if sel is not None and sel.get("chosen") is not None:
                        self.open_ledger(rid, i, select=sel)
                else:
                    self.open_ledger(rid, i)
            if rid in self.open and "config_settings_sha256" not in self.open[rid] and (local / "config.json").exists():
                cfg = C.read_json(local / "config.json")
                self.open[rid]["config_settings_sha256"] = cfg.get("settings_sha256")
                self.open[rid]["settings_sha256_matches"] = cfg.get("settings_sha256") == self.open[rid][
                    "optimizer_config_hash"]
                self.write_ledger(rid, self.open[rid])
                self.sync.request(rid)
            if rid in self.open and (local / "end.json").exists():
                end = C.read_json(local / "end.json")
                keep = {k: end.get(k) for k in ("status", "stop_reason", "steps", "tokens", "S", "train_time_s",
                                                "first_step_s", "first_step_since_process_start_s",
                                                "max_memory_allocated", "max_memory_reserved", "compiles",
                                                "final_params_sha256", "resume", "ended_at", "wall_s")}
                self.close_ledger(rid, end["status"], None, end=keep)

    def run_command(self, cmd):
        """todo1_run's run_command; a resume's ledger is not opened before torchrun starts (only train_exp07 knows
        whether a slot can be resumed)."""
        env = TC.child_env()
        cache = self.pdir / f"cache_{cmd['index']}"
        env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
        for sub in ("inductor", "triton"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        first = cmd["run_ids"][0]
        if not cmd.get("resume") and first not in self.open and first not in self.closed:
            self.open_ledger(first, 0)  # on Drive before torchrun starts
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(self.out_file(cmd), "ab") as out:
                self.proc = subprocess.Popen(cmd["command"], cwd=self.pdir, env=env, stdin=subprocess.DEVNULL,
                                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        cmd.update(torchrun_pid=self.proc.pid, started_at=C.iso(), started_epoch=time.time())
        self.spec["status"] = "running"
        self.save_spec()
        if first in self.open:
            self.open[first]["torchrun_pid"] = self.proc.pid
            self.write_ledger(first, self.open[first])
            self.sync.request(first)
        if not (self.pdir / "started.json").exists():
            C.write_checked(self.pdir / "started.json", C.json_text(dict(
                supervisor_pid=os.getpid(), torchrun_pid=self.proc.pid, started_at=C.iso(), command=cmd["command"])))
        next_beat = time.time()
        while True:
            self.watch_runs(cmd)
            alive = self.proc.poll() is None
            self.stop_requests(alive)
            if time.time() >= next_beat:
                self.heartbeat()
                next_beat += TC.tv("HEARTBEAT_S")
            if not alive:
                break
            time.sleep(TC.tv("POLL_S"))
        cmd.update(exit_code=self.proc.returncode, ended_at=C.iso(), ended_epoch=time.time())
        C.write_checked(self.pdir / f"exit_{cmd['index']}.json", C.json_text(dict(
            exit_code=self.proc.returncode, at=C.iso(), command_index=cmd["index"])))
        self.watch_runs(cmd)
        self.after_command(cmd)

    def record_refusal(self, rid, sel, cmd):
        """The request's sec. 2.7 (3): the resume's selection added to the old attempt's ledger as resume_refused;
        its status stays interrupted."""
        old = TC.read_ledger(self.drive, rid)
        led = dict(old)
        led["resume_refused"] = list(old.get("resume_refused", [])) + [dict(
            select=sel, exit_code=cmd.get("exit_code"), process_id=self.spec["process_id"], index=cmd["index"],
            at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id())]
        TC.check_required(led, old)
        self.write_ledger(rid, led)
        TC.drive_write(TC.ledger_path(self.drive, rid), C.json_text(led))
        cmd["resume_refused"] = True
        print(f"{C.iso()} {rid}: the resume was refused (no usable slot); it stays interrupted", flush=True)

    def after_command(self, cmd):
        """todo1_run's after_command: statecheck's (r) stopped by its entry (the marker there, no end.json) has its
        local folder moved to exp07_runs_killed/ and its ledger closed as killed_for_statecheck; a target resume that
        train_exp07 refused is recorded; any other resume that ended before its run was opened again is opened and
        closed (tool_error, a talk); the whole local mirror_log.jsonl of each run goes to Drive's
        <run_id>/supervisor/mirror_log_<process>.jsonl."""
        marker = self.pdir / "kill_r.json"
        for rid in list(self.open):
            local = self.runs_root / rid
            if cmd["entry"] == "statecheck_kill" and rid in cmd["run_ids"] and marker.exists() \
                    and not (local / "end.json").exists():
                dest = TC.killed_root() / rid
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    raise C.ToolError(f"{dest} exists")
                shutil.move(str(local), str(dest))
                self.close_ledger(rid, KILLED, f"todo3.md statecheck: stopped after step {sc_kill()} once step "
                                  f"{sc_at()[-1]}'s slot a was on Drive; the local folder moved to {dest}",
                                  kill=C.read_json(marker), exit_code=cmd["exit_code"])
            elif self.stop_kind == "user":
                self.close_ledger(rid, "stopped_by_user", "a stop request was accepted", exit_code=cmd["exit_code"])
            elif self.stop_kind == "external":
                self.close_ledger(rid, "tool_error", "the supervisor was stopped from outside",
                                  exit_code=cmd["exit_code"])
            else:
                self.close_ledger(rid, "tool_error", f"the process ended (exit code {cmd['exit_code']}) without the "
                                  "run's end.json", exit_code=cmd["exit_code"])
        if cmd.get("resume"):
            rid = cmd["run_ids"][0]
            if rid not in self.closed:
                sel = select_line(self.out_file(cmd))
                # train_exp07 ends such a process with exit code 2; torchrun's own exit code is recorded, not judged
                if sel is not None and sel.get("chosen") is None and cmd.get("fallback") is not None \
                        and self.stop_kind is None:
                    self.record_refusal(rid, sel, cmd)
                else:
                    self.open_ledger(rid, 0, select=sel or dict(chosen=None, note="no exp07_resume_select line"))
                    status = "stopped_by_user" if self.stop_kind == "user" else "tool_error"
                    why = "no slot could be resumed" if sel is not None and sel.get("chosen") is None else \
                        "the resume ended before its run was opened again"
                    self.close_ledger(rid, status, f"{why} (exit code {cmd['exit_code']})", exit_code=cmd["exit_code"],
                                      resume_select=sel)
        for rid in cmd["run_ids"]:
            for root in (self.runs_root, TC.killed_root()):
                log = root / rid / "mirror_log.jsonl"
                if log.exists():
                    dst = Path(self.drive) / rid / "supervisor" / f"mirror_log_{self.spec['process_id']}.jsonl"
                    try:
                        TC.drive_copy(log, dst)
                    except C.ToolError as e:
                        self.spec.setdefault("drive_errors", []).append(str(e))
                    break

    def command_ok(self, cmd):
        """(r)'s first process: its run closed as killed_for_statecheck; any other: exit code 0 and every run
        complete."""
        want = KILLED if cmd["entry"] == "statecheck_kill" else "complete"
        if want == "complete" and cmd.get("exit_code") != 0:
            return False
        for rid in cmd["run_ids"]:
            led = self.local_ledger(rid)
            if not led.exists() or C.read_json(led).get("status") != want:
                return False
        return True

    def between(self, cmd):
        if cmd.get("resume_refused"):
            fb = dict(cmd["fallback"], index=len(self.spec["commands"]), fallback_of=cmd["index"])
            self.spec["commands"].append(fb)
            return
        if not self.command_ok(cmd):
            self.halted = (f"command {cmd['index']} (exit code {cmd.get('exit_code')}): its runs did not end "
                           + (KILLED if cmd["entry"] == "statecheck_kill" else "complete with exit code 0")
                           + "; no further command starts (todo3.md 止める規則とやり直し)")

    def run(self):
        """todo2_run.Supervisor.run: between() after each command (a halt starts no further command; a refused
        resume adds its fallback to the commands)."""
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        def on_term(signum, _frame):
            self.signals.append(dict(signal=signal.Signals(signum).name, at=C.iso()))
            if len(self.signals) == 1:
                raise TC.ExternalStop(signal.Signals(signum).name)
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGHUP, on_term)
        self.spec["supervisor_pid"] = os.getpid()
        self.save_spec()
        self.sync = Syncer(self)
        sampler = Sampler(self.pdir / "nvidia_smi.csv", TC.tv("SMI_S"))
        error = None
        try:
            sampler.start()
            self.sync.start()
            k = 0
            while k < len(self.spec["commands"]):
                cmd = self.spec["commands"][k]
                self.run_command(cmd)
                self.between(cmd)
                self.save_spec()
                if self.halted:
                    break
                k += 1
        except TC.ExternalStop as e:
            error = f"the supervisor received {e}"
            self.stop_kind = "external"
        except BaseException as e:  # noqa: BLE001 - any failure of the tool closes the runs as tool_error
            error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            signal.signal(signal.SIGTERM, lambda s, f: self.signals.append(dict(signal="SIGTERM", at=C.iso())))
            signal.signal(signal.SIGHUP, lambda s, f: self.signals.append(dict(signal="SIGHUP", at=C.iso())))
            if self.proc is not None and self.proc.poll() is None:
                self.spec["stop_tree_finally"] = TC.stop_tree(self.proc.pid, reap=self.proc.poll)
            for rid in list(self.open):
                try:
                    self.close_ledger(rid, "tool_error", error or "the supervisor ended with the run open")
                except Exception as e:  # noqa: BLE001
                    print(f"closing {rid} failed: {e}", flush=True)
            sampler.stop()
            self.spec.update(status="ended", ended_at=C.iso(), error=error, halted=self.halted, signals=self.signals,
                             nvidia_smi_failures=sampler.failures, drive_failures=self.sync.failures,
                             drive_errors_last=self.sync.errors)
            print(f"{C.iso()} process {self.spec['process_id']} ended" + (f": {error}" if error else "")
                  + (f" (halted: {self.halted})" if self.halted else ""), flush=True)
            self.save_spec()
            self.sync.stop()
            for rid in list(self.spec["ledgers"]):
                if self.local_ledger(rid).exists():
                    self.sync.dirty.add(rid)
            try:
                self.sync.once()
            except Exception as e:  # noqa: BLE001
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo3_run.py watch` copies it again",
                      flush=True)
        return 0


# ----------------------------------------------------------------------------- ledgers compared without W&B

def without_wandb(led):
    return {k: v for k, v in led.items() if k not in W_FIELDS}


def same_but_wandb(a, b):
    """The request's sec. 2.10: two ledgers compared with wandb_status, wandb_url and wandb_error left out of both."""
    return without_wandb(a) == without_wandb(b)


def local_ledgers():
    root = C.supervisor_root()
    return sorted(root.glob(f"{I.PREFIX}*/ledger.json")) if root.is_dir() else []


def repush(drive):
    """todo2_run.repush with the request's sec. 2.10: Drive's ledger missing, the local one is written; differing with
    the W&B fields left out, Drive's W&B fields are first moved into the local ledger, which is then written; the same,
    nothing is done (so Drive's W&B fields stay)."""
    for p in local_ledgers():
        led = C.read_json(p)
        if led.get("status") == "running":
            continue
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists():
            TC.drive_write(dst, p.read_text())
            print(f"copied again: {dst}")
            continue
        theirs = C.read_json(dst)
        if same_but_wandb(led, theirs):
            continue
        new = {k: v for k, v in led.items() if k not in W_FIELDS}
        new.update({k: theirs[k] for k in W_FIELDS if k in theirs})
        text = C.json_text(new)
        C.write_checked(p, text)
        TC.drive_write(dst, text)
        print(f"copied again (Drive's W&B fields kept): {dst}")


# ----------------------------------------------------------------------------- watch, stop, classify

def states_text(rid):
    """The states a run wrote (slot@step from its local state_index.jsonl, blank@step for the slots blanked)."""
    for root in (C.runs_root(), TC.killed_root()):
        idx = root / rid / "state_index.jsonl"
        if idx.exists():
            out = []
            for row in C.read_jsonl(idx):
                if row.get("kind") == "blank":
                    out.append(f"blank@{row.get('step')}")
                elif row.get("slot"):
                    out.append(f"{row['slot']}@{row.get('step')}")
            return ", ".join(out) or "-"
    return "-"


def watch_line(pid):
    """todo2_run.watch_line for stage 3: each run's status, the training's step and the states written (no loss)."""
    pdir = C.supervisor_root() / f"process_{pid}"
    spec = C.read_json(pdir / "process.json")
    parts = []
    for cmd in spec["commands"]:
        for rid in cmd["run_ids"]:
            p = C.supervisor_root() / rid / "ledger.json"
            led = C.read_json(p) if p.exists() else {}
            status = led.get("status", "waiting")
            if cmd.get("resume") and cmd.get("resume_refused"):
                status = f"resume refused ({status})"
            parts.append(f"{rid[len(I.PREFIX):]} {status}; states {states_text(rid)}")
        if "torchrun_pid" in cmd and "exit_code" not in cmd:
            parts.append(f"train step {last_step_line(pdir / 'torchrun_{}.out'.format(cmd['index'])) or '-'}")
    alive = C.alive_here(spec.get("supervisor_pid"), "todo3_run")
    line = (f"{time.strftime('%H:%M:%S')} {spec['item']} process {pid}: {spec['status']}, supervisor "
            f"{'alive' if alive else 'gone'}; " + "; ".join(parts))
    return line, spec["status"] == "ended" and not alive


def end_lines(pid):
    spec = C.read_json(C.supervisor_root() / f"process_{pid}" / "process.json")
    out = []
    if spec.get("halted"):
        out.append(f"halted: {spec['halted']}")
    if spec.get("error"):
        out.append(f"error: {spec['error']}")
    if spec["item"] == "statecheck" and not spec.get("halted") and not spec.get("error"):
        out.append("next: statecheck-wait" if spec.get("phase") == 1 else "next: statecheck-judge")
    return out


def watch(pid, drive):
    if pid is None:
        if not current_file().exists():
            raise C.ToolError("no process was started in this runtime")
        pid = current_file().read_text().strip()
    while True:
        line, done = watch_line(pid)
        print(line, flush=True)
        if done:
            if TC.drive_mounted():
                repush(drive)
            for x in end_lines(pid):
                print(x)
            print("the process has ended")
            return 0
        time.sleep(TC.tv("WATCH_S"))


def stop_request(rid, drive):
    led = C.supervisor_root() / rid / "ledger.json"
    if not led.exists() or C.read_json(led).get("status") != "running":
        raise C.ToolError(f"{rid} is not running in this runtime; nothing is requested")
    req = dict(id=os.urandom(6).hex(), requested_at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id())
    path = C.supervisor_root() / rid / "stop_request.json"
    try:
        with open(path, "x") as f:
            f.write(C.json_text(req))
    except FileExistsError:
        raise C.ToolError(f"{path} still waits for the supervisor") from None
    try:
        TC.drive_copy(path, Path(drive) / rid / "supervisor" / "stop_requests" / f"{req['id']}.json")
    except C.ToolError as e:
        print(f"WARNING: the copy to Drive failed ({e}); the supervisor still sees the request", file=sys.stderr)
    print(f"stop requested for {rid} at {req['requested_at']} (id {req['id']}); the run ends stopped_by_user and "
          "stage 3 stops for a talk")
    return 0


def alive_stage3(pid, rid):
    return C.alive_here(pid, rid) or C.alive_here(pid, "todo3_run")


def classify(rid, drive, now=None):
    path = TC.ledger_path(drive, rid)
    if not path.exists():
        raise C.ToolError(f"{path} does not exist")
    led = C.read_json(path)
    if led.get("status") != "running":
        raise C.ToolError(f"{rid} has status {led.get('status')}, not running; it is not changed")
    start_led = dict(led)
    end = Path(drive) / rid / "end.json"
    if end.exists():
        status = C.read_json(end)["status"]
        evidence = dict(rule="the mirror holds the run's end.json")
    else:
        status, evidence = C.classify_ledger(led, now=time.time() if now is None else now,
                                             current_runtime=C.runtime_id(), alive=alive_stage3)
    led.update(status=status, status_note=f"classified: {evidence['rule']}", classify_evidence=evidence,
               classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(), classified_by_boot_id=C.boot_id())
    TC.check_required(led, start_led)
    TC.drive_write(path, C.json_text(led))
    return status


# ----------------------------------------------------------------------------- statecheck: the wait, the judge, trash

def new_file(folder, stem):
    """A new file folder/<stem>.json, or <stem>_<k>.json when that exists (never overwritten)."""
    path, k = Path(folder) / f"{stem}.json", 1
    while path.exists():
        k += 1
        path = Path(folder) / f"{stem}_{k}.json"
    return path


def statecheck_wait(drive):
    """The request's sec. 2.5: the size and MD5 of the moved folder's two slots against Drive's (by the API), read every
    WAIT_EVERY_S seconds for at most WAIT_MAX_S; the result goes to a new todo3/statecheck/wait_<r>_<UTC>.json.
    Once per (r) attempt (the request of 2026-12-25): todo3.md waits once per stop, so a second wait cannot extend the
    10-minute limit; with a result of the attempt already there it is refused before the API is read. The seconds
    from the kill to the wait's start are reported only (criterion 3 counts from the wait's start)."""
    TC.require_drive()
    status, att, rid, _ = unit_state(drive, sc_unit("r"), C.runs_root())
    if status != KILLED:
        raise C.Refused(f"(r)'s last attempt {rid} is {status}, not {KILLED}: statecheck-wait follows phase 1")
    before = wait_results(drive, rid)
    if before:
        shown = "; ".join(f"{w.get('file')} (matched {w.get('matched')}, "
                          + (f"{w['seconds']:.1f} s" if isinstance(w.get("seconds"), (int, float)) else
                             f"{w.get('seconds')} s") + ")" for w in before)
        raise C.Refused(f"{rid} already has a statecheck-wait result: {shown}. "
                        "statecheck-waitは(r)を止めるごとに1回（todo3.md）。matched Falseなら相談する")
    kill_epoch = ((TC.read_ledger(drive, rid) or {}).get("kill") or {}).get("epoch")
    folder = TC.killed_root() / rid / "resume"
    local = {}
    for name in SLOT_FILES:
        p = folder / name
        if not p.is_file():
            raise C.ToolError(f"{p} does not exist: (r)'s moved folder has no {name}")
        local[name] = dict(size=p.stat().st_size, md5=md5_file(p))
    svc = api_service()
    t0, reads, last, matched = time.monotonic(), 0, None, False
    since_kill = None if kill_epoch is None else time.time() - kill_epoch
    every, most = tv3("WAIT_EVERY_S"), tv3("WAIT_MAX_S")
    while True:
        fid = api_folder(svc, drive, rid, "resume")
        reads += 1
        files = api_slots(svc, fid) if fid is not None else None
        last = dict(folder_id=fid, files=files, read_at=C.iso())
        matched = files is not None and all(files[n]["count"] == 1 and files[n]["size"] == local[n]["size"]
                                            and files[n]["md5"] == local[n]["md5"] for n in SLOT_FILES)
        secs = time.monotonic() - t0
        if matched or secs >= most:
            break
        time.sleep(min(every, max(0.0, most - secs)))
    out = new_file(statecheck_dir(drive), f"wait_{rid}_{C.compact()}")
    rec = dict(run_id=rid, attempt=att, local=local, local_folder=str(folder), drive_last=last, reads=reads,
               seconds=secs, matched=matched, every_s=every, max_s=most, kill_epoch=kill_epoch,
               since_kill_at_start_s=since_kill, file=out.name, at=C.iso(),
               epoch=time.time(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(),
               test_mode=C.test_mode())
    TC.drive_write(out, C.json_text(rec), create=True)
    print(f"statecheck-wait: matched {matched} after {secs:.1f} s ({reads} reads); {out}")
    return 0 if matched else 1


def final_rows(rows, step):
    return [r for r in rows if "final" in (r.get("kinds") or []) and r.get("step") == step]


def det_report(files):
    """Reported only (todo3.md): stage 2's det run (todo2_items.det_units, tag det), its last complete attempt's
    final_params_sha256."""
    unit = next(x["unit"] for x in I2.det_units("a100", "-", "-") if I2.tag_of(x["unit"]) == "det")
    drive2 = todo2_drive()
    for att, rid in reversed(attempts(drive2, unit, parse=I2.parse_run_id)):
        end = drive2 / rid / "end.json"
        if end.exists() and C.read_json(end).get("status") == "complete":
            files[f"todo2/{rid}/end.json"] = C.sha256_file(end)
            return dict(run_id=rid, final_params_sha256=C.read_json(end).get("final_params_sha256"))
    return dict(run_id=None, final_params_sha256=None, note=f"no complete attempt of {unit}")


def blank_order(drive, rid, files):
    """Criterion 4's second half: in the run's last process's mirror log (the supervisor's copy), end.json's ok row
    comes before the rows of mode "blank" (and there are some)."""
    sup = Path(drive) / rid / "supervisor"
    logs = sorted(sup.glob("mirror_log_*.jsonl")) if sup.is_dir() else []
    if not logs:
        return dict(ok=False, why="no mirror log of the supervisor")
    log = logs[-1]
    files[f"{rid}/supervisor/{log.name}"] = C.sha256_file(log)
    rows = C.read_jsonl(log)
    ends = [i for i, r in enumerate(rows) if r.get("file") == "end.json" and r.get("result") == "ok"]
    blanks = [i for i, r in enumerate(rows) if r.get("mode") == "blank"]
    ok = bool(ends) and bool(blanks) and min(ends) < min(blanks)
    return dict(ok=ok, log=log.name, end_rows=ends, blank_rows=blanks)


def statecheck_judge(drive):
    """The request's sec. 2.5: statecheck's criteria 1 to 4 into a new record exp07-todo3-statecheck_a100_a<k>."""
    TC.require_drive()
    runs_root = C.runs_root()
    us, uatt, urid, _ = unit_state(drive, sc_unit("u"), runs_root)
    rs, ratt, rrid, _ = unit_state(drive, sc_unit("r"), runs_root)
    if us != "complete" or rs != "complete":
        raise C.Refused(f"(u) {urid} is {us} and (r) {rrid} is {rs}: statecheck-judge follows both complete")
    files, details, criteria = {}, {}, {}

    def read(rid, name, jsonl=False):
        p = Path(drive) / rid / name
        files[f"{rid}/{name}"] = C.sha256_file(p)
        return C.read_jsonl(p) if jsonl else C.read_json(p)
    # 1
    steps = sc_steps()
    fu, fr = final_rows(read(urid, "val.jsonl", True), steps), final_rows(read(rrid, "val.jsonl", True), steps)
    eu, er = read(urid, "end.json"), read(rrid, "end.json")
    d1 = dict(step=steps, rows_u=len(fu), rows_r=len(fr), sha_u=eu.get("final_params_sha256"),
              sha_r=er.get("final_params_sha256"))
    if len(fu) == 1 and len(fr) == 1:
        lu = {v: e.get("loss") for v, e in fu[0]["versions"].items()}
        lr = {v: e.get("loss") for v, e in fr[0]["versions"].items()}
        d1.update(losses_u=lu, losses_r=lr, losses_equal=lu == lr and bool(lu))
    else:
        d1["losses_equal"] = False
    d1["sha_equal"] = d1["sha_u"] is not None and d1["sha_u"] == d1["sha_r"]
    criteria["1"] = d1["losses_equal"] and d1["sha_equal"]
    details["1"] = d1
    # 2
    try:
        res = read(rrid, "config.resume1.json")["resume"]
        slots = {s.get("slot"): s for s in res.get("slots") or []}
        at = sc_at()
        d2 = dict(slot=res.get("slot"), step=res.get("step"), records_from=(res.get("records_from") or {}).get("kind"),
                  slots=res.get("slots"), want=dict(slot="a", step=at[-1], records_from="mirror",
                                                    a=dict(step=at[-1], ok=True), b=dict(step=at[-2], ok=True)))
        criteria["2"] = (res.get("slot") == "a" and res.get("step") == at[-1] and d2["records_from"] == "mirror"
                         and (slots.get("a") or {}).get("step") == at[-1] and (slots.get("a") or {}).get("ok") is True
                         and (slots.get("b") or {}).get("step") == at[-2] and (slots.get("b") or {}).get("ok") is True)
    except (OSError, ValueError, KeyError, TypeError) as e:
        d2, criteria["2"] = dict(error=f"{type(e).__name__}: {e}"), False
    details["2"] = d2
    # 3
    waits = wait_results(drive, rrid)
    wait = waits[0] if waits else None
    if wait is not None:
        wf = statecheck_dir(drive) / wait["file"]
        if wf.exists():
            files[f"statecheck/{wait['file']}"] = C.sha256_file(wf)
    details["3"] = dict(file=None if wait is None else wait.get("file"),
                        matched=None if wait is None else wait.get("matched"),
                        seconds=None if wait is None else wait.get("seconds"), limit_s=WAIT_LIMIT_S,
                        results=len(waits), kill_epoch=None if wait is None else wait.get("kill_epoch"),
                        since_kill_at_start_s=None if wait is None else wait.get("since_kill_at_start_s"))
    criteria["3"] = wait is not None and wait.get("matched") is True and wait.get("seconds") is not None \
        and wait["seconds"] <= WAIT_LIMIT_S
    # 4
    svc = api_service()
    t0, every, most, reads = time.monotonic(), tv3("BLANK_EVERY_S"), tv3("BLANK_MAX_S"), 0
    while True:
        seen = {}
        for rid in (urid, rrid):
            fid = api_folder(svc, drive, rid, "resume")
            seen[rid] = None if fid is None else api_slots(svc, fid)
        reads += 1
        sizes_ok = all(seen[rid] is not None and all(seen[rid][n]["count"] == 1
                                                     and seen[rid][n]["size"] == len(SLOT_BLANK) for n in SLOT_FILES)
                       for rid in (urid, rrid))
        secs = time.monotonic() - t0
        if sizes_ok or secs >= most:
            break
        time.sleep(min(every, max(0.0, most - secs)))
    order = {rid: blank_order(drive, rid, files) for rid in (urid, rrid)}
    details["4"] = dict(sizes=seen, size_wanted=len(SLOT_BLANK), sizes_ok=sizes_ok, seconds=secs, reads=reads,
                        order=order)
    criteria["4"] = sizes_ok and all(o["ok"] for o in order.values())
    criteria["5"] = None
    det = det_report(files)
    det["same_as_u"] = det["final_params_sha256"] is not None and det["final_params_sha256"] == d1["sha_u"]
    folder, k = new_record_folder(drive, "statecheck", I.GPU)
    rec = dict(record_id=folder.name, role="statecheck", kind="judge", gpu=I.GPU, attempt=k, experiment=I.EXPERIMENT,
               status="complete", at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(),
               test_mode=C.test_mode(), run_ids=dict(u=urid, r=rrid), criteria=criteria, details=details,
               passed_1to4=all(criteria[str(n)] for n in (1, 2, 3, 4)), det_report=det, files=files)
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    for n in ("1", "2", "3", "4"):
        print(f"criterion {n}: {criteria[n]}  {json.dumps(details[n], sort_keys=True, default=str)}")
    print(f"reported only: (u)'s final_params_sha256 is stage 2's det run's ({det.get('run_id')}): {det['same_as_u']}")
    print(f"record {folder}")
    if not rec["passed_1to4"]:
        print(TALK_SC)
        return 1
    return 0


def trash(drive):
    """The request's sec. 2.6: statecheck's criterion 5 (no trashed file in the resume/ folder of any statecheck
    attempt, by the API, every page), with criteria 1 to 4 copied from the last statecheck record, into a new record."""
    TC.require_drive()
    runs_root = C.runs_root()
    if target_status(drive, "target3", runs_root) != "complete":
        raise C.Refused(f"trash waits until target3 is complete (it is {target_status(drive, 'target3', runs_root)})")
    folder0, last = last_statecheck(drive)
    if not passed_1to4(last):
        raise C.Refused("trash waits until the last statecheck record meets criteria 1 to 4")
    svc = api_service()
    found, folders = [], {}
    for tag in I.STATECHECK_TAGS:
        for _, rid in attempts(drive, sc_unit(tag), runs_root):
            fid = api_folder(svc, drive, rid, "resume")
            folders[rid] = fid
            if fid is None:
                continue
            for f in api_list(svc, f"'{fid}' in parents and trashed = true"):
                found.append(dict(run_id=rid, name=f.get("name"), size=None if f.get("size") is None else int(f["size"]),
                                  trashed_time=f.get("trashedTime")))
    quota = drive_quota()
    mine = this_setup(drive)
    before = ((mine or {}).get("storage_quota") or {}).get("usageInDriveTrash")
    trash_diff = dict(now=quota.get("usageInDriveTrash"), setup=before, setup_record=(mine or {}).get("record_id"),
                      diff=None if before is None or quota.get("usageInDriveTrash") is None else
                      int(quota["usageInDriveTrash"]) - int(before))
    passed5 = not found
    criteria = {n: crit(last, n) for n in ("1", "2", "3", "4")}
    criteria["5"] = passed5
    folder, k = new_record_folder(drive, "statecheck", I.GPU)
    rec = dict(record_id=folder.name, role="statecheck", kind="trash", gpu=I.GPU, attempt=k, experiment=I.EXPERIMENT,
               status="complete", at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(),
               test_mode=C.test_mode(), run_ids=last.get("run_ids"), criteria=criteria,
               copied_from=dict(record_id=last["record_id"], record_sha256=C.sha256_file(folder0 / "record.json")),
               details=dict(last.get("details") or {}, **{"5": dict(folders=folders, trashed=found,
                                                                   count=len(found))}),
               passed_1to4=True, usage_in_drive_trash=trash_diff, storage_quota=quota)
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    print(f"criterion 5: {passed5} ({len(found)} trashed files in statecheck's resume/ folders)")
    for f in found:
        print(f"  trashed: {f['run_id']}/resume/{f['name']} ({f['size']} bytes, {f['trashed_time']})")
    print(f"usageInDriveTrash: {trash_diff['now']} now, {trash_diff['setup']} at setup (difference {trash_diff['diff']}"
          "; not a criterion)")
    print(f"record {folder}")
    if not passed5:
        print(TALK_TRASH)
        return 1
    return 0


# ----------------------------------------------------------------------------- decisions

def decision_path(drive, name):
    return decisions_dir(drive) / f"{name}.json"


def write_once(drive, name, value, inputs):
    """A decided value written once with its inputs; when the file exists it is not written, and the value computed
    now is compared with it: "same" or "differs"."""
    path = decision_path(drive, name)
    norm = json.loads(C.json_text(value))
    if path.exists():
        old = C.read_json(path)
        return "same" if old.get("value") == norm else "differs"
    rec = dict(name=name, value=value, inputs=inputs, decided_at=C.iso(), commit=TC.commit(),
               runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode())
    TC.drive_write(path, C.json_text(rec), create=True)
    return "written"


def target_runs(drive, vals):
    """The three target runs' last attempts as the rules take them, with their files read (Drive's)."""
    runs, inputs, cfgs = {}, {}, {}
    for item in I.TARGET_ITEMS:
        line = I.TARGET_LINE[item]
        unit, status, att, rid, _ = target_state(drive, item, None, vals["center"][line])
        if status != "complete":
            return None, None, None
        folder = Path(drive) / rid
        end, cfg = C.read_json(folder / "end.json"), C.read_json(folder / "config.json")
        runs[line] = dict(status=end["status"], rows=C.read_jsonl(folder / "val.jsonl"))
        cfgs[line] = cfg
        inputs[line] = dict(run_id=rid, attempt=att, files={n: C.sha256_file(folder / n) for n in
                                                          ("val.jsonl", "end.json", "config.json")})
    return runs, inputs, cfgs


def compute_decisions(drive, summ):
    """Rules T, E, C and F and the reported values from the three complete target runs (None before)."""
    vals = summ["values"]
    runs, inputs, cfgs = target_runs(drive, vals)
    if runs is None:
        return None
    V = list(vals["versions"])
    for line, cfg in cfgs.items():
        have = (cfg.get("ewa") or {}).get("versions")
        if have != V:
            raise C.ToolError(f"line {line}'s config.json has the versions {have}, not the summary's {V}")
    cfg = cfgs[3]
    t = RU.target_loss(runs, V)
    e = RU.tokens_to_target(runs, t["L_star_float"], V)
    try:
        c, c_error = RU.common_tokens(e), None
    except ValueError as err:
        c, c_error = None, str(err)
    f = RU.full_val_diff(runs, V, val_class_seqs=cfg["val"]["class_seqs"], seq_len=cfg["model"]["seq_len"])
    ro = RU.report_only(runs, t, e, V)
    ins = dict(runs={str(k): v for k, v in inputs.items()}, versions=V, summary=summary_ref(summ))
    return dict(t=t, e=e, c=c, c_error=c_error, f=f, report=ro, inputs=ins)


def decisions_command(drive):
    """todo3.md 順の6: what has been decided and the next item; with the three target runs complete, rules T, E and C
    written once (decisions/target.json, decisions/common_tokens.json) and shown with rule F and the notices."""
    TC.require_drive()
    runs_root = C.runs_root()
    summ = choose_summary()
    vals = summ["values"]
    for x in values_lines(summ):
        print(x)
    _, last = last_statecheck(drive)
    print("statecheck: " + ("no record" if last is None else f"{last['record_id']} criteria "
                            + json.dumps(last.get("criteria"), sort_keys=True)))
    done = done_items(drive, runs_root)
    for item in I.TARGET_ITEMS:
        unit, status, att, rid, _ = target_state(drive, item, runs_root, vals["center"][I.TARGET_LINE[item]])
        print(f"{item}: {rid or 'not started'} {status or ''}".rstrip())
    print(f"done: {sorted(done)}; next: {I.next_item(done)}")
    out = compute_decisions(drive, summ)
    if out is None:
        print("rules T, E and C wait until the three target runs are complete")
        return 0
    print(f"decisions/target.json: {write_once(drive, 'target', out['t'], out['inputs'])}")
    if out["c"] is None:
        print(f"rule C: {out['c_error']}: decisions/common_tokens.json is not written (a talk)")
    else:
        print("decisions/common_tokens.json: "
              f"{write_once(drive, 'common_tokens', dict(E=out['e'], C=out['c']), out['inputs'])}")
    t, e, c, f, ro = out["t"], out["e"], out["c"], out["f"], out["report"]
    print(f"L* = {t['L_star']} (line {t['line']})")
    for line in (3, 2, 1):
        print(f"line {line}: L = {t['lines'][line]['L']} ({t['lines'][line]['version']}); "
              f"E = {e[line]['E']} ({e[line]['version']}, S {e[line]['S']})")
    if c is not None:
        print(f"T_c = {c['T_c']} ({c['steps']} steps; S_max {c['S_max']}, line {c['line']})")
    print(f"rule F: reference {f['reference']}; pooled sd {f['pooled_sd']}; sd over {f['sd_max']}: {f['sd_over']}")
    if vals["marked"]:
        print(MARKED_NOTE + ": " + ", ".join(f"line {m['line']} ({m['mark']})" for m in vals["marked"]))
    if f["sd_over"]:
        print(f"rule F's sd is over {f['sd_max']}: {SD_NOTE}")
    outside = [line for line, s in ro["switch"].items() if s.get("within") is False]
    if outside:
        print(f"the switch margin's within is false for lines {outside}: {SD_NOTE}")
    return 0


# ----------------------------------------------------------------------------- drivecheck, finish-check

def stage3_runs(drive):
    return sorted(p.name for p in Path(drive).glob(f"{I.PREFIX}*") if p.is_dir() and I.parse_run_id(p.name)
                  and I.is_training_name(p.name) and (p / "supervisor" / "ledger.json").exists())


def drivecheck(drive):
    """todo2_run.drivecheck over every stage-3 run (statecheck's (u) and (r) included): every file that its mirror
    logs call ok, read back from Drive; a run written from this machine's boot id is listed as not checkable here."""
    TC.require_drive()
    here = C.boot_id()
    if here is None:
        raise C.Refused("this machine's boot id cannot be read: no run can be told apart from this VM's")
    runs = stage3_runs(drive)
    checked = [r for r in runs if here not in run_boot_ids(drive, r)]
    unchecked = [r for r in runs if here in run_boot_ids(drive, r)]
    t0 = time.time()
    files = drivecheck_files(drive, checked)
    counts = {k: sum(1 for f in files if f["result"] == k) for k in ("match", "mismatch", "missing")}
    per_run = {r: dict(files=sum(1 for f in files if f["run_id"] == r),
                       match=all(f["result"] == "match" for f in files if f["run_id"] == r)
                       and any(f["run_id"] == r for f in files)) for r in checked}
    gpu = gpu_name_of(this_gpu())
    folder, k = new_record_folder(drive, "drivecheck", gpu)
    rec = dict(record_id=folder.name, role="drivecheck", gpu=gpu, attempt=k, experiment=I.EXPERIMENT,
               status="complete", at=C.iso(), runtime_id=C.runtime_id(), boot_id=here, test_mode=C.test_mode(),
               commit=TC.commit(), runs=runs, runs_checked=checked, runs_not_checkable=unchecked,
               not_checkable_reason="written from this machine's boot id", counts=counts, per_run=per_run,
               checked_all_match=bool(files) and counts["match"] == len(files) and all(
                   v["match"] for v in per_run.values()), every_run_checked=not unchecked,
               seconds=time.time() - t0, files=files)
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    print(f"drivecheck: {counts} over {len(checked)} runs checked; not checkable here (written from this boot id): "
          f"{len(unchecked)}; every checked file matches: {rec['checked_all_match']}; record {folder}")
    return 0 if rec["checked_all_match"] else 1


def finish_check(drive):
    """todo2_run.finish_check with the request's sec. 2.10: no stage-3 process here; every local stage-3 ledger closed
    and on Drive, compared with the W&B fields left out; the last row of each file in the local mirror logs of
    exp07_runs/ and exp07_runs_killed/ ok, a "blank" row that is not ok only noted."""
    why, notes = [], []
    here = processes_here()
    if here:
        why.append(f"todo3 processes still run here: {here}")
    for p in local_ledgers():
        led = C.read_json(p)
        if led.get("status") == "running":
            why.append(f"{led['run_id']}: its ledger is still running")
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists() or not same_but_wandb(led, C.read_json(dst)):
            why.append(f"{led['run_id']}: Drive's ledger is not the local one, W&B fields left out (watch copies it "
                       "again)")
    for root in (C.runs_root(), TC.killed_root()):
        for folder in sorted(root.glob(f"{I.PREFIX}*")) if root.is_dir() else []:
            last = {}
            for row in C.read_jsonl(folder / "mirror_log.jsonl"):
                last[row["file"]] = row
            for f, row in sorted(last.items()):
                if row.get("result") == "ok":
                    continue
                if row.get("mode") == "blank":
                    notes.append(f"{folder.name}: {f}: the slot's blanking was not ok ({row.get('result')}); the "
                                 "run's end is not changed (todo3.md 置き方の10)")
                else:
                    why.append(f"{folder.name}: copy not ok: {f} ({row.get('result')})")
    for n in notes:
        print(f"NOTE: {n}")
    if why:
        for w in why:
            print(f"NOT OK: {w}")
        return 1
    print("OK")
    return 0


# ----------------------------------------------------------------------------- command line

def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    sub.add_parser("setup")
    s = sub.add_parser("session")
    ss = s.add_subparsers(dest="what", required=True)
    b = ss.add_parser("begin")
    b.add_argument("--units", required=True, type=units_arg)
    b.add_argument("--read-at", required=True, type=read_at_arg)
    u = ss.add_parser("units")
    u.add_argument("--units", required=True, type=units_arg)
    q = ss.add_parser("purchase")
    q.add_argument("--units-added", required=True, type=units_arg)
    e = ss.add_parser("end")
    e.add_argument("--units", required=True, type=units_arg)
    e.add_argument("--session")
    e.add_argument("--from-other-runtime", action="store_true")
    for p in (b, u, q, e):
        p.add_argument("--drive")
    st = sub.add_parser("start")
    st.add_argument("item", choices=I.ITEMS)
    st.add_argument("--units-now", required=True, type=units_arg)
    w = sub.add_parser("watch")
    w.add_argument("--process")
    for name in ("stop", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
    for name in ("statecheck-wait", "statecheck-judge", "trash", "decisions", "drivecheck", "finish-check"):
        sub.add_parser(name)
    sv = sub.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for name in ("setup", "probe", "start", "watch", "stop", "classify", "statecheck-wait", "statecheck-judge",
                 "trash", "decisions", "drivecheck", "finish-check"):
        sub.choices[name].add_argument("--drive")
    return ap.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse(argv)
    drive = Path(args.drive) if getattr(args, "drive", None) else default_drive()
    try:
        if args.cmd == "supervise":
            return Supervisor(args.process).run()
        if args.cmd == "probe":
            return probe_command()
        if args.cmd == "session":
            TC.require_drive()
            if args.what == "begin":
                s = session_begin(drive, args.units, args.read_at)
                print(f"session {s['session_id']} opened; runtime id {s['runtime_id']}, boot id {s['boot_id']}, units "
                      f"{args.units}, GPU {s['gpu_kind']}")
            elif args.what == "units":
                s = session_add(drive, "units", args.units)
                print(f"session {s['session_id']}: units {args.units}")
            elif args.what == "purchase":
                s = session_purchase(drive, args.units_added)
                print(f"session {s['session_id']}: bought {args.units_added} units")
            else:
                if bool(args.session) != args.from_other_runtime:
                    raise C.ToolError("--session and --from-other-runtime go together")
                s = session_end(drive, args.units, args.session, args.from_other_runtime)
                print(f"session {s['session_id']} closed; units {args.units}; per hour: {json.dumps(s['per_hour'])}")
            print(f"units used: stage 2 {stage2_used()}, stage 3 {stage3_used(drive)} (stop above {I.STAGE23_STOP} "
                  "with the remaining rows)")
            return 0
        if args.cmd == "setup":
            rec = setup(drive)
            print(json.dumps({k: rec.get(k) for k in ("record_id", "status", "gpu", "manifest_sha256",
                                                      "train_tokens", "train_tokens_ok", "reserved_files_sha256",
                                                      "drive_usage_bytes", "drive_stop_bytes", "stage2_units",
                                                      "error")}, indent=1))
            if rec.get("test4"):
                print(f"test 4: passed {rec['test4'].get('passed')}")
            if rec.get("stage2"):
                st2 = rec["stage2"]
                summ = dict(file=st2["file"], sha256=st2["sha256"], values=dict(
                    st2["values"], center={int(k): v for k, v in st2["values"]["center"].items()},
                    mark={int(k): v for k, v in st2["values"]["mark"].items()}))
                for x in values_lines(summ):
                    print(x)
            return 0 if rec["status"] == "complete" else 1
        if args.cmd == "start":
            code, _ = start(args)
            return code
        if args.cmd == "watch":
            try:
                return watch(args.process, drive)
            except KeyboardInterrupt:
                print("the display stopped; the process goes on")
                return 0
        if args.cmd == "stop":
            return stop_request(args.run_id, drive)
        if args.cmd == "classify":
            TC.require_drive()
            print(f"{args.run_id}: {classify(args.run_id, drive)}")
            return 0
        if args.cmd == "statecheck-wait":
            return statecheck_wait(drive)
        if args.cmd == "statecheck-judge":
            return statecheck_judge(drive)
        if args.cmd == "trash":
            return trash(drive)
        if args.cmd == "decisions":
            return decisions_command(drive)
        if args.cmd == "drivecheck":
            return drivecheck(drive)
        if args.cmd == "finish-check":
            TC.require_drive()
            return finish_check(drive)
    except C.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 2


def _test_patch():
    """Test mode only: EXP07_TEST_TODO3_PATCH names a Python file run with this module (M), the rules (RU), the items
    (I) and the commons (C, TC), so that a test reaches the supervisor's process (the small version set of its runs).
    Outside the test mode nothing is read."""
    path = os.environ.get("EXP07_TEST_TODO3_PATCH")
    if C.test_mode() and path:
        exec(compile(Path(path).read_text(), path, "exec"), dict(M=sys.modules[__name__], RU=RU, I=I, C=C, TC=TC))


_test_patch()

if __name__ == "__main__":
    sys.exit(main())
