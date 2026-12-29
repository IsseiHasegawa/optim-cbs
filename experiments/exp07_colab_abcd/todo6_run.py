"""exp07 TODO6 (Figure C) on Colab (todo/todo6.md, approved 2026-12-27): the sessions, the setups, the GPU kind, the
interval gate run twice with its inputs copied, the GPU tests t1 to t4, Figure C's runs under a supervisor with no
automatic retry and the cap of 8.5 hours of GPU work, the resume through select, watch, stop, classify, release, the
consult flags, the analysis run twice, drivecheck and finish-check (the part 19b request of 2026-12-27, sec. 2).
Standard library and exp07_common only at the top: the tools of todo1 to todo5 are loaded when a command needs them,
and the modules that load torch (todo6_inputs, todo6_plan, todo6_analysis) only by setup, next, gate, start, gputest,
classify, release and analyze; torch uses the GPU only in the processes this tool starts.

    python -u todo6_run.py probe
    python -u todo6_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces>
    python -u todo6_run.py session units --units <left>
    python -u todo6_run.py session purchase --units-added <units>
    python -u todo6_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo6_run.py setup [--cpu] [--a100-unavailable "<words>"]
    python -u todo6_run.py gpu-kind change --to <a100|h100> --note "<words>"
    python -u todo6_run.py next
    python -u todo6_run.py gate
    python -u todo6_run.py gputest <t1|t2|t3|t4>
    python -u todo6_run.py start <l3_adapt_s<seed> or l3_ramp_s<seed>>
    python -u todo6_run.py watch [--run <name>]
    python -u todo6_run.py stop --run <name>
    python -u todo6_run.py classify --run <name>
    python -u todo6_run.py release <name> --note "<words>"
    python -u todo6_run.py resolve <flag file name> --note "<words>"
    python -u todo6_run.py analyze
    python -u todo6_run.py drivecheck
    python -u todo6_run.py finish-check
    (each takes --root <dir>, default /content/drive/MyDrive/optim-cbs/exp07, and --drive <dir>, default <root>/todo6)

<root>/todo4 and <root>/todo5 are only read. Under <todo6>: sessions/, setup/<role>_<UTC>/record.json (role cpu, a100,
h100, drivecheck), decisions/ (gpu_kind_<UTC>.json, release_<run_id>_<UTC>.json), inputs/<UTC>/ (the gate's inputs
copied), gate/<UTC>/ (out/, run_record.json, the children's stdout and stderr), gputest/<UTC>_<t>/ (the test's --out
<UTC>_<t>/, run_record.json, the child's stdout and stderr), processes/ (the processes' *.jsonl and supervisor_<id>/),
runs/<run_id>/ (the training's mirror; the ledger in supervisor/ledger.json beside the supervisors' copies of the local
mirror_log.jsonl), cap/cap_<UTC>.json, trash/trash_<UTC>.json, local_deletions/deleted_<UTC>.json, analysis/<UTC>/
(out/, runs.json, run_record.json, the children's stdout and stderr), consult/<UTC>_<kind>.json and check/. A name is
never written over: the only files written again are the session files, the open supervisor records and ledgers (an
interrupted ledger opened again with a segment, and resume_refused added), resolve's additions to a flag, the W&B
fields (wandb_status, wandb_url, wandb_error, wandb_at) and what todo6_train.py writes again itself. The training's
local folders are /content/exp07_todo6_runs/<run_id>/; a supervisor's local files are /content/exp07_supervisor/
todo6_process_<id>/, copied to processes/supervisor_<id>/.

The screen shows states, the runs' names (l3_adapt_s<seed>, l3_ramp_s<seed>) and attempts, the names of files written
and their SHA-256, times, the GPU's name and memory, passed or not and the consult flags' names. It never shows a loss,
an LR, the target, a batch, an estimate, a decision, a step, a number of tokens, a scale, the branch row, n, the GPU
work time's seconds (only 時間：ok or 時間：上限に届いた), a file name under runs/<run_id>/ or a count of a run's files;
the children's stdout and stderr go to files outside out/. An exception's type, its key names, file name and shape go
to the screen; its text goes into the session's items.

Figure C's training process: a process_start row of <todo6>/processes/*.jsonl with role train and a run_id starting
with exp07-todo6-l3_ (the GPU tests' children, exp07-todo6-gputest-*, are not counted). The GPU work time is
todo6_plan.gpu_work_seconds over the top-level processes/*.jsonl, a process running now in this runtime counted until
now; the cap is 30,600 s.

Imported unchanged from todo1_run.py: probe (as probe_info), probe_failures (every item but the GPU's name),
units_arg, read_at_arg, gpu_state, run_cmd, Sampler, Syncer, probe_seqs_file, torch_python. From todo2_run.py (through
todo4_run.py): per_hour. From todo3_run.py: setup_data, api_folder, api_list. From todo4_run.py: drive_quota,
quota_reading, api_service, tv4 (the trash wait). From todo5_run.py: new_name, new_folder, say, read_json_or_none,
versions_now, repo_problems, run_child, tool_sha256, compare_outputs. Copied from todo5_run.py and changed in their
names (todo5 -> todo6) and as noted in each docstring: current_session, runtime_kind, session_begin, session_add,
session_purchase, session_end, session_item, refusal_item, hidden, flags, unresolved, write_flag, resolve,
processes_here, setup (setup_cpu and setup_gpu), setup_records, this_setup, run_twice, start, launch, Supervisor,
watch, stop_request, classify, drivecheck, finish_check, parse, note_exception and main. Copied from todo4_run.py and
changed: blank_candidates, trash_step, ended_processes_here, delete_local_checkpoints, free_disk_bytes. Copied from
exp07_common.py with four marks added (todo6_run, todo6_train, todo6_estimate, todo6_gputest): alive_here.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    """Imported unchanged from todo5_run.py's way (one module per alias, shared with the tests)."""
    if alias in sys.modules:
        return sys.modules[alias]
    import importlib.util
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")

# Figure D (part 21) imports these three: the GPU kinds of Figures C and D (todo6.md 承認で決めることの1)
H100_NAMES = ("NVIDIA H100 80GB HBM3",)
GPU_NAMES = {"a100": C.A100_NAMES, "h100": H100_NAMES}


def figcd_gpu_kind(name):
    """a100, h100 or None (any other name, an empty one included)."""
    for kind, names in GPU_NAMES.items():
        if name in names:
            return kind
    return None


# ----------------------------------------------------------------------------- the other tools, loaded late

def R1():
    return _load("todo1_run", "exp07_todo1_run_tool")


def R3():
    return _load("todo3_run", "exp07_todo3_run_tool")


def M4():
    return _load("todo4_run", "exp07_todo4_run_tool")


def R5():
    mod = _load("todo5_run", "exp07_todo5_run_tool")
    mod.SHA_CACHE_ON = False  # every file this tool hashes is read again
    return mod


def TC():
    return R1().TC


def I4():
    return M4().I4


def IN():
    return _load("todo6_inputs", "exp07_todo6_inputs")


def PL():
    return _load("todo6_plan", "exp07_todo6_plan")


def AN():
    return _load("todo6_analysis", "exp07_todo6_analysis")


THIS = Path(__file__).resolve()
RULES_PY = HERE / "todo6_rules.py"
ANALYSIS_PY = HERE / "todo6_analysis.py"
TRAIN_PY = HERE / "todo6_train.py"
GPUTEST_PY = HERE / "todo6_gputest.py"
GROUP = "exp07-todo6"
EXPERIMENT = "exp07"
PREFIX = "exp07-todo6-"
RUN_PREFIX = "exp07-todo6-l3_"
GPUTEST_RUN_PREFIX = "exp07-todo6-gputest-"
EXIT_REFUSED = 3
CAP_S = 8.5 * 3600  # todo6.md 承認で決めることの2: 30,600 s of GPU work
TESTS = ("t1", "t2", "t3", "t4")
GPU_KINDS = ("a100", "h100")
FLAG_KINDS = ("gate_failed", "gate_not_reproducible", "gputest_failed", "trial_ask", "resume_mismatch",
              "supervisor_lost", "time_unreadable", "trash_found", "analysis_failed", "analysis_not_reproducible")
TRIAL_STATUSES = ("reached", "unreached", "diverged", "estimate_failed", "stopped_at_cap", "interrupted",
                  "resume_refused", "ask")
REOPEN = ("interrupted",)  # todo4_run's: the only ledger a resume opens again
W_KEYS = ("wandb_status", "wandb_url", "wandb_error", "wandb_at")
STATE_EVERY_MINUTES = 30  # todo6.md 再開の仕様: the states written by time
SUP_FORMAT = "exp07-todo6-supervisor-1"
LEDGER_FORMAT = "exp07-todo6-ledger-1"
RUN_RECORD_FORMAT = "exp07-todo6-run-record-1"
ITEMS_NOTE = "the text is in the session's items"
# the supervisor's intervals: the time read every minute, SIGINT, then SIGTERM after 10 minutes and SIGKILL 30 s later
TIMES6 = dict(CAP_CHECK_S=60.0, TIME_RETRY_S=60.0, STOP_INT_S=600.0, STOP_TERM_S=30.0)
TIME_TRIES = 3
NAME = re.compile(r"l3_(adapt|ramp)_s([0-9]+)")


def tv6(name):
    """An interval of this tool; EXP07_TEST_<name> replaces it in test mode only."""
    if C.test_mode() and os.environ.get(f"EXP07_TEST_{name}"):
        return float(os.environ[f"EXP07_TEST_{name}"])
    return TIMES6[name]


def cap_seconds():
    """The cap; EXP07_TEST_CAP_S replaces it in test mode only (a small cap for the tests)."""
    if C.test_mode() and os.environ.get("EXP07_TEST_CAP_S"):
        return float(os.environ["EXP07_TEST_CAP_S"])
    return CAP_S


def drive_limit():
    return I4().DRIVE_LIMIT_BYTES


# ----------------------------------------------------------------------------- the functions the tests replace

def probe_info():
    """todo1_run.probe, unchanged (written to /content/exp07_tmp/probe_<UTC>.json with todo1's failures)."""
    return R1().probe()


def probe_failures(info):
    """todo1_run.probe_failures' items with only the GPU's name replaced: one of GPU_NAMES' names."""
    out = []
    if figcd_gpu_kind(info.get("gpu_name")) is None:
        out.append(f"GPU {info.get('gpu_name')!r} is not one of the A100s or H100s of Figure C (GPU_NAMES)"
                   + (f" ({info['gpu_error']})" if info.get("gpu_error") else ""))
    # todo1's own name item looks at gpu_kind; with a100 there it is skipped and every other item is todo1's
    return out + R1().probe_failures(dict(info, gpu_kind="a100"))


def probe():
    """probe_info with Figure C's kind and failures (todo1's failures are not used)."""
    info = dict(probe_info())
    info["todo1_failures_not_used"] = info.get("failures")
    info["gpu_kind"] = figcd_gpu_kind(info.get("gpu_name"))
    info["failures"] = probe_failures(info)
    return info


def setup_data(rec):
    """todo3_run.setup_data, unchanged; the tests replace it."""
    return R3().setup_data(rec)


def drive_quota():
    return M4().drive_quota()


def api_service():
    return M4().api_service()


def free_disk_bytes():
    """todo4_run.free_disk_bytes on this tool's local run folder."""
    root = local_runs_root() if local_runs_root().exists() else C.content()
    return shutil.disk_usage(root).free


def trash_listing(t6, rid):
    """The trashed files whose parent is runs/<rid>/resume, through the Drive API (every page)."""
    svc = api_service()
    fid = R3().api_folder(svc, runs_root(t6), rid, "resume")
    if fid is None:
        raise C.ToolError(f"the Drive API finds no folder {rid}/resume")
    return R3().api_list(svc, f"'{fid}' in parents and trashed = true")


# ----------------------------------------------------------------------------- paths and names

def default_root():
    return TC().exp07_drive()


def sub(t6, name):
    return Path(t6) / name


def runs_root(t6):
    return Path(t6) / "runs"


def processes_root(t6):
    return Path(t6) / "processes"


def local_runs_root():
    """Figure C's own local run folders (not C.runs_root())."""
    return C.content() / "exp07_todo6_runs"


def local_pdir(pid):
    return C.supervisor_root() / f"todo6_process_{pid}"


def drive_pdir(t6, pid):
    return processes_root(t6) / f"supervisor_{pid}"


def local_ledger(rid):
    return C.supervisor_root() / rid / "ledger.json"


def current_file():
    return C.tmp_dir() / "todo6_current_process"


def new_name(parent, prefix="", suffix=""):
    return R5().new_name(parent, prefix, suffix)


def new_folder(parent, prefix=""):
    return R5().new_folder(parent, prefix)


def say(*lines):
    for x in lines:
        print(x, flush=True)


def read_json_or_none(path):
    try:
        return C.read_json(path)
    except (OSError, ValueError):
        return None


def rel(t6, path):
    return Path(path).relative_to(Path(t6)).as_posix()


def parse_name(name):
    m = NAME.fullmatch(name or "")
    if m is None:
        raise C.ToolError(f"{name!r} is not l3_adapt_s<seed> or l3_ramp_s<seed>")
    return m.group(1), int(m.group(2))


def name_of(rid):
    """The run's name of a Figure C run_id (exp07-todo6-<name>_<kind>_a<k>)."""
    m = re.fullmatch(r"exp07-todo6-(l3_(?:adapt|ramp)_s[0-9]+)_(a100|h100)_a([0-9]+)", rid or "")
    return None if m is None else m.group(1)


def epoch_of(text):
    return TC().utc_epoch(text)


def no_w(rec):
    return {k: v for k, v in rec.items() if k not in W_KEYS}


def same_but_wandb(a, b):
    """todo3_run.same_but_wandb with wandb_at left out too."""
    return no_w(a) == no_w(b)


# ----------------------------------------------------------------------------- sessions (todo5_run's)

def current_session(t6):
    rid = C.runtime_id()
    mine = [s for s in TC().open_sessions(t6) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open todo6 session of this runtime ({rid}); run `todo6_run.py session begin` first "
                          f"(open sessions: {[s['session_id'] for s in TC().open_sessions(t6)]})")
    return mine[0]


def runtime_kind(gpu_name):
    """A100, H100 or CPU, from the GPU's name (Figure C's names)."""
    return {"a100": "A100", "h100": "H100"}.get(figcd_gpu_kind(gpu_name), "CPU")


def drive_reading():
    """Drive's storageQuota usage, or that it could not be read."""
    try:
        q = M4().quota_reading(drive_quota())
        return dict(readable=True, usage=q["usage"], read_at=q["read_at"])
    except C.ToolError as e:
        return dict(readable=False, usage=None, read_at=C.iso(), error=str(e))


def drive_ok(reading):
    return bool(reading and reading.get("readable") and reading["usage"] < drive_limit())


def drive_line(reading):
    if not reading.get("readable"):
        return "Driveの使用量：読めない"
    return "Driveの使用量：上限未満" if reading["usage"] < drive_limit() else "Driveの使用量：上限以上"


def session_begin(root, t6, units, read_at):
    """Copied from todo5_run.py and changed (the request's sec. 2.2): refused while a session of todo4, todo5, todo6 or
    todo7 is open (todo7 only when its folder is there); Drive's usage read into the session (a reading at or over the
    limit, or none, opens it all the same, and gate, gputest, start and analyze then refuse)."""
    tc = TC()
    for n in (4, 5, 6, 7):
        folder = Path(root) / f"todo{n}" if n != 6 else Path(t6)
        if n == 7 and not folder.is_dir():
            continue
        still = tc.open_sessions(folder)
        if still:
            raise C.Refused(f"todo{n} sessions are open: {[s['session_id'] for s in still]}; close them first "
                            "(session end, or end --from-other-runtime for a lost runtime)")
    made = C.runtime_id() is None
    rid = C.runtime_id(create=True)
    sid, k = C.compact(), 1
    while tc.session_path(t6, sid).exists():
        k += 1
        sid = f"{C.compact()}_{k}"
    state = R1().gpu_state()
    reading = drive_reading()
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=C.boot_id(), test_mode=C.test_mode(),
                opened_at=C.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                gpu_name=state.get("gpu_name"), gpu_kind=figcd_gpu_kind(state.get("gpu_name")),
                runtime_kind=runtime_kind(state.get("gpu_name")), drive_at_begin=reading,
                readings=[tc.reading("start", units, read_at=read_at)], purchases=[], items=[], closed=False)
    tc.drive_write(tc.session_path(t6, sid), C.json_text(sess), create=True)
    return sess


def session_add(t6, kind, units, **extra):
    sess = current_session(t6)
    sess["readings"].append(TC().reading(kind, units, **extra))
    TC().save_session(t6, sess)
    return sess


def session_purchase(t6, added):
    sess = current_session(t6)
    sess["purchases"].append(dict(units_added=added, at=C.iso(), epoch=time.time()))
    TC().save_session(t6, sess)
    return sess


def session_end(t6, units, sid=None, other=False):
    tc = TC()
    if not other:
        sess = current_session(t6)
        sess["readings"].append(tc.reading("end", units))
        sess.update(closed=True, closed_at=C.iso(), connected_s=time.time() - sess["opened_epoch"])
        sess["per_hour"] = dict(M4().per_hour(sess), gpu_kind=sess.get("gpu_kind"), gpu_name=sess.get("gpu_name"))
        tc.save_session(t6, sess)
        return sess
    path = tc.session_path(t6, sid)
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
    sess["readings"].append(tc.reading("end", units, from_other_runtime=True))
    sess.update(closed=True, closed_at=C.iso(), closed_from_other_runtime=dict(boot_id=boot, at=C.iso()))
    sess["per_hour"] = dict(M4().per_hour(sess), gpu_kind=sess.get("gpu_kind"), gpu_name=sess.get("gpu_name"))
    tc.save_session(t6, sess)
    return sess


def session_item(t6, entry):
    try:
        sess = current_session(t6)
    except C.ToolError:
        return False
    sess.setdefault("items", []).append(entry)
    TC().save_session(t6, sess)
    return True


def refusal_item(t6, item, step, reason, **extra):
    session_item(t6, dict(item=item, at=C.iso(), refused=step, reason=reason, **extra))


def hidden(t6, what, e):
    """An exception from the rules or the records: its text into the session's items, a ToolError with its type for
    the screen."""
    session_item(t6, dict(item=what, at=C.iso(), exception=f"{type(e).__name__}: {e}",
                          traceback=traceback.format_exc()[-3000:]))
    return C.ToolError(f"{what}: {type(e).__name__}; {ITEMS_NOTE}")


def drive_check(t6, sess, item):
    """Drive's usage read again (every command reads it) with the session's reading at begin: the reason to refuse, or
    None; both readings go into the session's items."""
    reading = drive_reading()
    session_item(t6, dict(item=item, at=C.iso(), drive=reading, drive_at_begin=sess.get("drive_at_begin"),
                          drive_limit_bytes=drive_limit()))
    say(drive_line(reading))
    if not drive_ok(sess.get("drive_at_begin")):
        return "Drive's usage read at session begin was at or over the limit or not readable (止める条件 4)"
    if not drive_ok(reading):
        return "Drive's usage is at or over the limit or not readable (止める条件 4)"
    return None


# ----------------------------------------------------------------------------- consult flags (the request's 2.9)

def flags(t6):
    folder = sub(t6, "consult")
    return [(p, C.read_json(p)) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []


def unresolved(t6):
    return [(p, f) for p, f in flags(t6) if not f.get("resolved_at")]


def write_flag(t6, kind, reason, *, run_id=None, attempt=None, test=None, **extra):
    """consult/<UTC>_<kind>.json: kind, time, the run, attempt or test and the reason (no value)."""
    if kind not in FLAG_KINDS:
        raise C.ToolError(f"{kind} is not a consult flag kind")
    folder = sub(t6, "consult")
    name = new_name(folder, suffix=f"_{kind}.json")
    obj = dict(kind=kind, at=C.iso(), run_id=run_id, name=name_of(run_id), attempt=attempt, test=test, reason=reason,
               runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode(), **extra)
    TC().drive_write(folder / name, C.json_text(obj), create=True)
    say(f"相談の印：{name}")
    return name


def resolve(t6, name, note):
    if not note or not note.strip():
        raise C.Refused("resolve needs --note with the user's words")
    path = sub(t6, "consult") / (name if name.endswith(".json") else name + ".json")
    if not path.is_file():
        raise C.ToolError(f"{path.name} is not a consult flag of {sub(t6, 'consult')}")
    flag = C.read_json(path)
    if flag.get("resolved_at"):
        raise C.ToolError(f"{path.name} was resolved at {flag['resolved_at']}; it is not changed")
    TC().drive_write(path, C.json_text(dict(flag, resolved_at=C.iso(), note=note)))
    say(f"resolved: {path.name}")
    if flag.get("kind") == "trash_found":
        say("trash_found: the runs do not go on and criterion 5 stays unmet, resolved or not")
    return 0


def flags_refusal(t6):
    open_flags = unresolved(t6)
    if open_flags:
        return f"unresolved consult flags: {[p.name for p, _ in open_flags]} (resolve them after the talk)"
    return None


# ----------------------------------------------------------------------------- the processes and the GPU work time

def process_logs(t6):
    """The top-level processes/*.jsonl (no subfolder)."""
    root = processes_root(t6)
    return sorted(p for p in root.glob("*.jsonl") if p.is_file()) if root.is_dir() else []


def process_rows(t6):
    """{process: [rows]} of every process log; a line that cannot be read raises ValueError."""
    out = {}
    for p in process_logs(t6):
        for line in p.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row["process"], []).append(dict(row, _file=p.name))
    return out


def process_starts(t6):
    return [rows[0] for rows in process_rows(t6).values() if rows and rows[0].get("kind") == "process_start"]


def training_starts(t6, run_id=None):
    """Figure C's training processes (the request's definition), in the order of their process_start."""
    out = [r for r in process_starts(t6) if r.get("role") == "train" and str(r.get("run_id") or "").startswith(
        RUN_PREFIX) and (run_id is None or r.get("run_id") == run_id)]
    return sorted(out, key=lambda r: (r["at"], r["process"]))


MARKS = ("torchrun", "train_exp07", "exp07_group", "todo1_run", "todo6_run", "todo6_train", "todo6_estimate",
         "todo6_gputest")


def has_mark(cmd, run_id):
    return any(mark in cmd for mark in (run_id,) + MARKS)


def alive_here(pid, run_id):
    """exp07_common.alive_here with the marks todo6_run, todo6_train, todo6_estimate and todo6_gputest added."""
    if not C.pid_alive(pid):
        return False
    return has_mark(C.command_line(pid), run_id)


def counts_here(pid, run_id):
    """The part 19c request's sec. 2.4: a process of this runtime with no process_end counts until now when its pid
    lives and its command line has one of the marks, or cannot be read (exp07_common.command_line gives "" then; so
    an error never counts too little). A live pid whose command line has no mark is another program's."""
    if not C.pid_alive(pid):
        return False
    cmd = C.command_line(pid)
    return cmd == "" or has_mark(cmd, run_id)


def gpu_time(t6):
    """The request's sec. 2.8: todo6_plan.gpu_work_seconds over copies of the top-level logs, a row at now added for
    each process of this runtime with no process_end that counts_here counts. Raises todo6_inputs.StopAndAsk (a line
    that cannot be read) and OSError."""
    here = C.boot_id()
    now = C.iso()
    with tempfile.TemporaryDirectory(prefix="todo6_time_", dir=_tmp()) as tmp:
        copies, running = [], []
        for p in process_logs(t6):
            dst = Path(tmp) / p.name
            shutil.copyfile(p, dst)
            copies.append(dst)
        starts, ended = {}, set()
        for dst in copies:
            for line in dst.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("kind") == "process_start":
                    starts[row.get("process")] = (row, dst)
                elif row.get("kind") == "process_end":
                    ended.add(row.get("process"))
        for name, (row, dst) in sorted(starts.items()):
            if name in ended or here is None or row.get("boot_id") != here:
                continue
            if not counts_here(row.get("pid"), str(row.get("run_id") or "todo6_")):
                continue
            running.append(name)
            with open(dst, "a") as f:
                f.write(json.dumps(dict(kind="now", process=name, at=now)) + "\n")
        res = PL().gpu_work_seconds(copies)
    return dict(res, running_here=running, read_at=now, cap_s=cap_seconds())


def _tmp():
    C.tmp_dir().mkdir(parents=True, exist_ok=True)
    return str(C.tmp_dir())


def cap_files(t6):
    folder = sub(t6, "cap")
    return sorted(folder.glob("cap_*.json")) if folder.is_dir() else []


def running_ledgers(t6):
    """[(run_id, ledger)] of the Figure C ledgers on Drive still running."""
    out = []
    root = runs_root(t6)
    for p in sorted(root.glob(f"{RUN_PREFIX}*/supervisor/ledger.json")) if root.is_dir() else []:
        led = read_json_or_none(p)
        if led is not None and led.get("status") == "running":
            out.append((p.parent.parent.name, led))
    return out


def write_cap(t6, t, where):
    """cap/cap_<UTC>.json when none is there (the request's sec. 2.8)."""
    if cap_files(t6):
        return None
    folder = sub(t6, "cap")
    path = folder / new_name(folder, prefix="cap_", suffix=".json")
    rec = dict(at=C.iso(), seconds=t["seconds"], intervals=t["intervals"], no_process_end=t["no_process_end"],
               running_here=t.get("running_here"), cap_s=t["cap_s"], read_at=t["read_at"], written_by=where,
               trials_running=[rid for rid, _ in running_ledgers(t6)], runtime_id=C.runtime_id(),
               boot_id=C.boot_id(), test_mode=C.test_mode())
    TC().drive_write(path, C.json_text(rec), create=True)
    return path.name


def time_check(t6, item):
    """The time against the cap: dict(ok, reached, ...); the numbers go into the session's items, the screen gets
    時間：ok or 時間：上限に届いた. A cap record already there means the cap is reached. An unreadable log is
    ok False with error."""
    try:
        t = gpu_time(t6)
    except Exception as e:  # noqa: BLE001 - the time cannot be read: nothing starts
        res = dict(ok=False, reached=None, error=f"{type(e).__name__}: {e}", read_at=C.iso())
        session_item(t6, dict(item=item, at=C.iso(), time=res))
        say("時間：読めない")
        return res
    reached = bool(cap_files(t6)) or t["seconds"] >= t["cap_s"]
    written = write_cap(t6, t, item) if reached else None
    res = dict(ok=not reached, reached=reached, seconds=t["seconds"], intervals=t["intervals"],
               no_process_end=t["no_process_end"], running_here=t["running_here"], cap_s=t["cap_s"],
               read_at=t["read_at"], cap_written=written)
    session_item(t6, dict(item=item, at=C.iso(), time=res))
    say("時間：上限に届いた" if reached else "時間：ok")
    return res


def processes_here():
    """This runtime's todo6 supervisors still alive."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("todo6_process_*/process.json")) if root.is_dir() else []:
        spec = read_json_or_none(p)
        if spec and spec.get("group") == GROUP and spec.get("status") != "ended" and \
                C.alive_here(spec.get("supervisor_pid"), "todo6_run"):
            out.append(spec["process_id"])
    return out


# ----------------------------------------------------------------------------- setup (the request's 2.3)

def setup_records(t6):
    out = []
    root = sub(t6, "setup")
    for p in sorted(root.glob("*/record.json")) if root.is_dir() else []:
        rec = read_json_or_none(p)
        if rec is not None:
            out.append(rec)
    return sorted(out, key=lambda r: (r.get("started_at") or r.get("at") or "", r.get("record_id") or ""))


def this_setup(t6, role):
    """This runtime's last setup record (cpu, a100 or h100) when it passed and is of role, else None."""
    rid = C.runtime_id()
    mine = [r for r in setup_records(t6) if rid is not None and r.get("runtime_id") == rid
            and r.get("role") in ("cpu",) + GPU_KINDS]
    if not mine or mine[-1].get("status") != "complete" or mine[-1].get("role") != role:
        return None
    return mine[-1]


def kind_decisions(t6):
    folder = sub(t6, "decisions")
    return sorted(folder.glob("gpu_kind_*.json")) if folder.is_dir() else []


def current_decision(t6):
    """The newest gpu_kind_*.json by name, or None."""
    files = kind_decisions(t6)
    if not files:
        return None
    return dict(C.read_json(files[-1]), file=files[-1].name)


def new_record_folder(t6, role):
    return new_folder(sub(t6, "setup"), prefix=f"{role}_")


def _setup_start(t6, role):
    TC().require_drive()
    sess = current_session(t6)
    if processes_here():
        raise C.ToolError(f"todo6 processes still run here: {processes_here()}")
    folder = new_record_folder(t6, role)
    rec = dict(record_id=folder.name, role=role, experiment=EXPERIMENT, group=GROUP, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), commit=TC().commit(), steps=[], notes=[])
    TC().drive_write(folder / "record.json", C.json_text(rec), create=True)
    return folder, rec


def _setup_end(t6, folder, rec, e=None):
    if e is not None:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}" if isinstance(e, C.ToolError)
                   else f"{type(e).__name__} ({ITEMS_NOTE})")
        if not isinstance(e, C.ToolError):
            session_item(t6, dict(item=f"setup {rec['role']}", at=C.iso(), exception=f"{type(e).__name__}: {e}",
                                  traceback=traceback.format_exc()[-3000:]))
    else:
        rec["status"] = "complete"
    rec["ended_at"] = C.iso()
    TC().drive_write(folder / "record.json", C.json_text(rec))
    return rec


def setup_cpu(root, t6):
    """setup --cpu: the repository at this tool's commit with a clean tree (outside the test mode), torch imported, the
    todo5 summary todo6_inputs.read_inputs chooses read, the versions recorded."""
    folder, rec = _setup_start(t6, "cpu")
    try:
        bad = R5().repo_problems()
        if bad:
            raise C.ToolError("; ".join(bad))
        rec["steps"].append("1 repository")
        rec["versions"] = R5().versions_now()
        if not rec["versions"].get("torch"):
            raise C.ToolError("torch cannot be imported on this runtime (the gate and the analysis load it)")
        rec["steps"].append("2 torch")
        try:
            inp = IN().read_inputs(root)
        except IN().StopAndAsk as e:
            raise C.ToolError(f"todo5's outputs cannot be read: StopAndAsk ({ITEMS_NOTE})") from e
        rec["todo5_summary"] = inp["summary"]
        rec["steps"].append("3 todo5's summary")
        return _setup_end(t6, folder, rec)
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        if isinstance(e, C.ToolError) and isinstance(e.__cause__, IN().StopAndAsk):
            session_item(t6, dict(item="setup cpu", at=C.iso(), exception=f"StopAndAsk: {e.__cause__}"))
        return _setup_end(t6, folder, rec, e)


def setup_gpu(root, t6, a100_unavailable):
    """setup on a GPU runtime (todo4_run.setup's steps): the repository and no todo6 process here; probe with no failure
    and the kind a100 or h100; the kind the GPU-kind decision's; the data and probe_seqs.json Drive's; todo6_plan's
    fixed values; Drive's usage below the limit and the local disk's free bytes recorded. The first passed GPU setup
    with no decision writes decisions/gpu_kind_<UTC>.json (h100 only with --a100-unavailable)."""
    probe_rec = None
    try:
        info = probe()
        probe_rec = {k: v for k, v in info.items() if k != "env"}
    except Exception as e:  # noqa: BLE001 - the record says it
        info = dict(failures=[f"probe: {type(e).__name__}"], gpu_kind=None)
    role = info.get("gpu_kind") if info.get("gpu_kind") in GPU_KINDS else "a100"
    folder, rec = _setup_start(t6, role)
    rec["probe"] = probe_rec
    tc = TC()
    try:
        bad = R5().repo_problems()
        if bad:
            raise C.ToolError("; ".join(bad))
        rec["steps"].append("1 repository")
        if info["failures"]:
            raise C.ToolError("probe: " + "; ".join(info["failures"]))
        kind = info["gpu_kind"]
        rec.update(gpu_kind=kind, gpu_name=info.get("gpu_name"), torch=info.get("torch"))
        rec["steps"].append("2 probe")
        dec = current_decision(t6)
        if kind == "a100" and a100_unavailable is not None:
            raise C.ToolError("--a100-unavailable is for an H100 runtime only")
        if dec is None:
            if kind == "h100" and not (a100_unavailable or "").strip():
                raise C.ToolError("the first GPU setup on an H100 needs --a100-unavailable \"<words>\" (A100 first: "
                                  "todo6.md 承認で決めることの1)")
        elif dec["kind"] != kind:
            raise C.ToolError(f"this runtime's GPU is {kind}, the GPU-kind decision ({dec['file']}) is {dec['kind']}")
        rec["a100_unavailable"] = a100_unavailable
        rec["decision"] = None if dec is None else dec["file"]
        rec["steps"].append("3 the GPU kind")
        setup_data(rec)
        local = R1().probe_seqs_file()
        shared = tc.data_drive() / "probe_seqs.json"
        if not shared.is_file() or shared.read_bytes() != Path(local).read_bytes():
            raise C.ToolError("probe_seqs.json made here is not Drive's")
        rec.update(probe_seqs=str(local), probe_seqs_sha256=C.sha256_file(local), data_dir=str(tc.data_dir()),
                   reserved_files=str(tc.reserved_json_local()), reserved_dir=str(tc.reserved_dir()),
                   reserved_json=str(tc.reserved_json_local()))
        rec["steps"].append("4 data and probe_seqs.json")
        try:
            rec["fixed_values_files"] = fixed_files(root)
            PL().fixed_values(root)
        except IN().StopAndAsk as e:
            raise hidden(t6, "setup: todo6_plan.fixed_values", e) from None
        rec["steps"].append("5 fixed values")
        reading = drive_reading()
        rec["drive"] = reading
        rec["disk_free_bytes"] = free_disk_bytes()
        if not drive_ok(reading):
            raise C.ToolError("Drive's usage is at or over the limit or not readable (止める条件 4)")
        rec["steps"].append("6 Drive and the disk")
        rec["versions"] = R5().versions_now()
        rec = _setup_end(t6, folder, rec)
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        return _setup_end(t6, folder, rec, e)
    if dec is None:
        decide_kind(t6, kind, info.get("gpu_name"), rec, a100_unavailable)
    return rec


def fixed_files(root):
    """The files todo6_plan.fixed_values reads, with their SHA-256 now."""
    out = {}
    for name in PL().FIXED_FILES:
        f = I4().INPUT_FILES[name]
        p = Path(root) / f["path"]
        out[name] = dict(path=f["path"], sha256=C.sha256_file(p) if p.is_file() else None)
    return out


def decide_kind(t6, kind, gpu_name, rec, note):
    folder = sub(t6, "decisions")
    path = folder / new_name(folder, prefix="gpu_kind_", suffix=".json")
    obj = dict(kind=kind, gpu_name=gpu_name, setup_record=rec["record_id"], at=C.iso(), commit=rec["commit"],
               a100_unavailable=note, previous=None, note=None, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
               test_mode=C.test_mode())
    TC().drive_write(path, C.json_text(obj), create=True)
    say(f"GPUの種類を決めた：{kind}（decisions/{path.name}）")
    return path.name


def gpu_kind_change(t6, to, note):
    """gpu-kind change (the request's 2.3): only with no Figure C training process and a gputest_failed flag of the
    current kind, every such flag resolved; a new decision file (the old one stays); the GPU tests are run again."""
    TC().require_drive()
    if not note or not note.strip():
        raise C.Refused("gpu-kind change needs --note with the user's words")
    dec = current_decision(t6)
    if dec is None:
        raise C.Refused("no GPU-kind decision yet: the first passed GPU setup writes it")
    if to == dec["kind"]:
        raise C.Refused(f"the GPU kind is {to} already")
    if training_starts(t6):
        raise C.Refused("a Figure C training process has started: the GPU kind does not change (承認で決めることの1)")
    failed = [f for _, f in flags(t6) if f.get("kind") == "gputest_failed" and f.get("gpu_kind") == dec["kind"]]
    if not failed:
        raise C.Refused(f"no gputest_failed flag of {dec['kind']}: the kind changes only after a GPU test failed")
    if any(not f.get("resolved_at") for f in failed):
        raise C.Refused("a gputest_failed flag is not resolved yet (resolve it after the talk)")
    folder = sub(t6, "decisions")
    path = folder / new_name(folder, prefix="gpu_kind_", suffix=".json")
    obj = dict(kind=to, gpu_name=None, setup_record=None, at=C.iso(), commit=TC().commit(), a100_unavailable=None,
               previous=dec["file"], note=note, runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode())
    TC().drive_write(path, C.json_text(obj), create=True)
    say(f"GPUの種類を替えた：{to}（decisions/{path.name}）。GPUのテストを全部やり直す")
    return 0


# ----------------------------------------------------------------------------- the gate (the request's 2.5)

def gate_folders(t6):
    root = sub(t6, "gate")
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []


def gate_exists(folder):
    """Exit code 0, the two runs the same, every output with its SHA-256 and the inputs' copies matching."""
    rr = read_json_or_none(Path(folder) / "run_record.json")
    if rr is None or rr.get("exit_code") != 0 or (rr.get("comparison") or {}).get("same") is not True:
        return False
    if (rr.get("inputs_copy") or {}).get("matched") is not True:
        return False
    return outputs_ok(Path(folder) / "out")


def outputs_ok(out):
    man = read_json_or_none(Path(out) / "manifest.json")
    if not isinstance(man, dict) or not isinstance(man.get("outputs"), dict):
        return False
    return all((Path(out) / n).is_file() and C.sha256_file(Path(out) / n) == sha for n, sha in man["outputs"].items())


def existing_gate(t6):
    for folder in reversed(gate_folders(t6)):
        if gate_exists(folder):
            return folder
    return None


def gate_doc(folder):
    return C.read_json(Path(folder) / "out" / "gate.json")


def gate_action(folder):
    return gate_doc(folder).get("action")


def gate_wandb_ok(folder):
    return (read_json_or_none(Path(folder) / "run_record.json") or {}).get("wandb_status") == "ok"


def run_twice(t6, script, base_args, folder, sess, kind):
    """todo5_run.run_twice with todo6's record: the child with --out <folder>/out; when it ends with 0, once more with
    --out in a new local folder, and the two outputs compared. Returns (run record, flag kind or None)."""
    r5 = R5()
    py = R1().torch_python()
    out = Path(folder) / "out"
    args1 = list(base_args) + ["--out", str(out)]
    first = r5.run_child([py, "-u", str(script), *args1], folder, "run1")
    rec = dict(format=RUN_RECORD_FORMAT, kind=kind, folder=Path(folder).name, args=args1,
               started_at=first["started_at"], ended_at=None, exit_code=first["exit_code"], first_run=first,
               second_run=None, comparison=None, manifest_sha256=None, tool_sha256=r5.tool_sha256(script),
               versions=r5.versions_now(), python=str(py), boot_id=C.boot_id(), runtime_id=C.runtime_id(),
               session_id=sess["session_id"], commit=TC().commit(), test_mode=C.test_mode())
    if first["exit_code"] != 0 or not (out / "manifest.json").is_file():
        rec["ended_at"] = C.iso()
        return rec, f"{kind}_failed"
    rec["manifest_sha256"] = C.sha256_file(out / "manifest.json")
    tmp = new_folder(C.tmp_dir(), prefix=f"todo6_{kind}_rerun_")
    args2 = list(base_args) + ["--out", str(tmp / "out")]
    second = r5.run_child([py, "-u", str(script), *args2], folder, "run2")
    rec["second_run"] = dict(second, out=str(tmp / "out"))
    rec["comparison"] = r5.compare_outputs(out, tmp / "out") if second["exit_code"] == 0 else \
        dict(same=False, reason="the second run's exit code is not 0")
    shutil.rmtree(tmp, ignore_errors=True)
    rec["ended_at"] = C.iso()
    return rec, (None if rec["comparison"]["same"] else f"{kind}_not_reproducible")


def copy_inputs(t6, root, folder_name, out):
    """The files of gate.json's inputs.files copied to inputs/<UTC>/ (the gate folder's UTC) and their SHA-256 checked
    against gate.json's."""
    gate = C.read_json(Path(out) / "gate.json")
    files = gate["inputs"]["files"]
    dst_root = sub(t6, "inputs") / folder_name
    copied = []
    for f in files:
        dst = dst_root / f["path"]
        TC().drive_copy(Path(root) / f["path"], dst)
        sha = C.sha256_file(dst)
        copied.append(dict(path=f["path"], sha256=sha, want=f["sha256"], match=sha == f["sha256"]))
    return dict(folder=f"inputs/{folder_name}", files=copied, matched=bool(copied) and all(c["match"] for c in copied),
                summary=gate["inputs"].get("summary"))


def gate_command(root, t6):
    """2.5: the gate, twice, on the CPU runtime, and its inputs copied."""
    TC().require_drive()
    sess = current_session(t6)
    step = ["setup"]
    try:
        if this_setup(t6, "cpu") is None:
            raise C.Refused("this runtime's last setup is not a passed `setup --cpu`")
        step[0] = "gate"
        if existing_gate(t6) is not None:
            raise C.Refused(f"the gate exists already ({existing_gate(t6).name}); it is made once")
        step[0] = "flags"
        bad = flags_refusal(t6)
        if bad:
            raise C.Refused(bad)
        step[0] = "drive"
        bad = drive_check(t6, sess, "gate")
        if bad:
            raise C.Refused(bad)
    except Exception as e:  # noqa: BLE001 - every refusal goes into the session, then out as it was
        refusal_item(t6, "gate", step[0], f"{type(e).__name__}: {e}")
        raise
    folder = new_folder(sub(t6, "gate"))
    say(f"区間の門：開始（gate/{folder.name}）")
    rec, flag = run_twice(t6, RULES_PY, ["gate", "--root", str(root)], folder, sess, "gate")
    if flag is None:
        try:
            rec["inputs_copy"] = copy_inputs(t6, root, folder.name, folder / "out")
        except Exception as e:  # noqa: BLE001 - not copied: the gate does not exist
            rec["inputs_copy"] = dict(folder=f"inputs/{folder.name}", matched=False, error=type(e).__name__)
            session_item(t6, dict(item="gate: the inputs' copy", at=C.iso(), exception=f"{type(e).__name__}: {e}"))
        if not rec["inputs_copy"]["matched"]:
            flag = "gate_failed"
    TC().drive_write(folder / "run_record.json", C.json_text(rec), create=True)
    if flag:
        why = {"gate_failed": "the first run's exit code is not 0, or the inputs' copies are not gate.json's",
               "gate_not_reproducible": "the second run differs from the first or did not end with 0"}[flag]
        write_flag(t6, flag, why, folder=f"gate/{folder.name}")
        say(f"区間の門：{'失敗' if flag == 'gate_failed' else '2回の走らせが同じでない'}（gate/{folder.name}/run_record.json）")
        return 1
    for name in ("gate.json", "manifest.json"):
        say(f"written: gate/{folder.name}/out/{name} sha256 {C.sha256_file(folder / 'out' / name)}")
    say(f"区間の門：完了、2回の走らせは同じ、入力の写しが合う（gate/{folder.name}/、{rec['inputs_copy']['folder']}/）")
    return 0


# ----------------------------------------------------------------------------- the GPU tests (the request's 2.6)

def gputest_records(t6):
    """[(folder, run_record)] of gputest/<UTC>_<t>/."""
    root = sub(t6, "gputest")
    out = []
    for p in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []:
        out.append((p, read_json_or_none(p / "run_record.json")))
    return out


def passed_tests(t6, commit, dec=None):
    """{t: folder name} of the tests passed for the current decision's kind, written after its time, at commit."""
    dec = current_decision(t6) if dec is None else dec
    if dec is None:
        return {}
    out = {}
    for folder, rr in gputest_records(t6):
        if rr is None or rr.get("passed") is not True or rr.get("gpu_kind") != dec["kind"]:
            continue
        if rr.get("commit") != commit or epoch_of(rr["started_at"]) < epoch_of(dec["at"]):
            continue
        out.setdefault(rr["test"], folder.name)
    return out


def gpu_checks(root, t6, sess, ctx, item):
    """The checks gputest and start share (steps 3 and 4): this runtime's GPU setup passed and of the decision's kind;
    the gate there with W&B ok and not do_not_run; no unresolved flag. Returns (decision, setup record, gate folder)."""
    ctx["step"] = "setup"
    dec = current_decision(t6)
    if dec is None:
        raise C.Refused("no GPU-kind decision yet (the first passed GPU setup writes it)")
    rec = this_setup(t6, dec["kind"])
    if rec is None:
        raise C.Refused(f"this runtime's last setup is not a passed `setup` on the decided kind {dec['kind']}")
    ctx["step"] = "gate"
    gate = existing_gate(t6)
    if gate is None:
        raise C.Refused("the gate does not exist yet (gate on a CPU runtime first)")
    if not gate_wandb_ok(gate):
        raise C.Refused("the gate's record is not on W&B yet (todo6_upload_wandb.py --only gate)")
    if gate_action(gate) == "do_not_run":
        raise C.Refused("図Cは走らせない（(d)）")
    ctx["step"] = "flags"
    bad = flags_refusal(t6)
    if bad:
        raise C.Refused(bad)
    return dec, rec, gate


def gputest_command(root, t6, test):
    TC().require_drive()
    sess = current_session(t6)
    ctx = dict(step="session")
    try:
        dec, setup_rec, gate = gpu_checks(root, t6, sess, ctx, f"gputest {test}")
        ctx["step"] = "processes"
        if processes_here():
            raise C.Refused(f"a todo6 process still runs here: {processes_here()}")
        ctx["step"] = "time"
        t = time_check(t6, f"gputest {test}")
        if not t["ok"]:
            raise C.Refused("the GPU work time is at the cap or cannot be read")
        ctx["step"] = "drive"
        bad = drive_check(t6, sess, f"gputest {test}")
        if bad:
            raise C.Refused(bad)
    except Exception as e:  # noqa: BLE001
        refusal_item(t6, f"gputest {test}", ctx["step"], f"{type(e).__name__}: {e}")
        raise
    folder = new_folder_suffix(sub(t6, "gputest"), f"_{test}")
    processes_root(t6).mkdir(parents=True, exist_ok=True)
    out = folder / folder.name
    plog = processes_root(t6) / f"{folder.name.rsplit('_', 1)[0]}_gputest_{test}.jsonl"
    args = [test, "--out", str(out), "--process-log", str(plog), "--gpu-kind", dec["kind"]]
    if test != "t4":
        args += ["--root", str(root), "--gate", str(gate / "out"), "--data-dir", setup_rec["data_dir"],
                 "--reserved-files", setup_rec["reserved_files"], "--probe-seqs", setup_rec["probe_seqs"],
                 "--reserved-dir", setup_rec["reserved_dir"], "--reserved-json", setup_rec["reserved_json"]]
    say(f"GPUのテスト {test}：開始（gputest/{folder.name}）")
    child = R5().run_child([R1().torch_python(), "-u", str(GPUTEST_PY), *args], folder, "child")
    record = read_json_or_none(out / "record.json")
    rr = dict(format=RUN_RECORD_FORMAT, kind="gputest", test=test, folder=folder.name, out=folder.name,
              args=args, started_at=child["started_at"], ended_at=child["ended_at"], exit_code=child["exit_code"],
              child=child, passed=(record or {}).get("passed") is True,
              record_sha256=C.sha256_file(out / "record.json") if (out / "record.json").is_file() else None,
              manifest_sha256=C.sha256_file(out / "manifest.json") if (out / "manifest.json").is_file() else None,
              manifest_files=(read_json_or_none(out / "manifest.json") or {}).get("files"), process_log=plog.name,
              gpu_kind=dec["kind"], gpu_name=setup_rec.get("gpu_name"), decision=dec["file"],
              setup_record=setup_rec["record_id"], time=t, commit=TC().commit(), boot_id=C.boot_id(),
              runtime_id=C.runtime_id(), session_id=sess["session_id"], test_mode=C.test_mode())
    TC().drive_write(folder / "run_record.json", C.json_text(rr), create=True)
    if not rr["passed"]:
        write_flag(t6, "gputest_failed", "the test's record.json does not say passed", test=test,
                   gpu_kind=dec["kind"], folder=f"gputest/{folder.name}")
        say(f"GPUのテスト {test}：不合格（gputest/{folder.name}/run_record.json）")
        return 1
    for name in ("record.json", "manifest.json"):
        say(f"written: gputest/{folder.name}/{folder.name}/{name} sha256 {C.sha256_file(out / name)}")
    say(f"GPUのテスト {test}：合格（gputest/{folder.name}/run_record.json）")
    return 0


def new_folder_suffix(parent, suffix):
    while True:
        p = Path(parent) / new_name(parent, suffix=suffix)
        try:
            p.mkdir(parents=True, exist_ok=False)
            return p
        except FileExistsError:
            continue


# ----------------------------------------------------------------------------- the trials (the request's 2.9)

def trial_folders(t6, name, kind):
    """[(attempt, run_id)] of runs/exp07-todo6-<name>_<kind>_a<k>, in the order of k."""
    root = runs_root(t6)
    out = []
    for p in root.glob(f"{PREFIX}{name}_{kind}_a*") if root.is_dir() else []:
        m = re.fullmatch(rf"{re.escape(PREFIX + name)}_{kind}_a([0-9]+)", p.name)
        if p.is_dir() and m:
            out.append((int(m.group(1)), p.name))
    return sorted(out)


def released(t6, rid):
    folder = sub(t6, "decisions")
    return bool(folder.is_dir() and list(folder.glob(f"release_{rid}_*.json")))


def first_spec_path(t6, led):
    """The trial's first process's spec.json on Drive (launch copies it there before the supervisor starts), or None."""
    first = first_process_of(led)
    return None if first is None else drive_pdir(t6, first) / "spec.json"


def record_missing(t6, rid, status):
    """The part 19c request's sec. 2.2: a trial stopped at the cap before its training wrote config.json has no record
    of its own (no val.jsonl, decisions.jsonl, train_loss.jsonl or end.json either)."""
    return status == "stopped_at_cap" and not (runs_root(t6) / rid / "config.json").is_file()


def cap_trial_spec(t6, led):
    """The first process's spec.json of a trial with no record, or None when it cannot be read."""
    path = first_spec_path(t6, led)
    spec = read_json_or_none(path) if path is not None else None
    return spec if isinstance(spec, dict) else None


def attempts(t6, gate, kind):
    """{name: [trial]} for todo6_plan.next_action and runs_summary: each trial's attempt, status (the ledger's),
    released, run_id and, for a finished trial of seed 1, val_rows (extra left out), stop_versions and target_loss.
    A trial stopped at the cap with no record (record_missing) takes stop_versions and target_loss from its first
    process's spec.json, no val row, record_missing true and spec_json (that file's path); a spec.json that cannot be
    read stops (todo6_inputs.StopAndAsk). A running ledger is not a trial status: ToolError (classify or watch
    first)."""
    out = {}
    for name in PL().run_order(gate):
        trials = []
        for k, rid in trial_folders(t6, name, kind):
            led = read_json_or_none(TC().ledger_path(runs_root(t6), rid))
            if led is None:
                raise C.ToolError(f"{name} attempt {k} has no readable ledger")
            st = led.get("status")
            if st == "running":
                raise C.ToolError(f"{name} attempt {k} is still running (watch it, or classify it)")
            if st not in TRIAL_STATUSES:
                raise C.ToolError(f"{name} attempt {k}: its ledger's status is not one of the trials'")
            t = dict(attempt=k, status=st, released=released(t6, rid), run_id=rid)
            if record_missing(t6, rid, st):
                spec = cap_trial_spec(t6, led)
                if spec is None:
                    raise IN().StopAndAsk(f"{name} attempt {k}: stopped at the cap with no config.json, and its first "
                                          "process's spec.json cannot be read")
                t.update(record_missing=True, spec_json=str(first_spec_path(t6, led)))
                if name.endswith("_s1"):
                    t.update(val_rows=[], stop_versions=spec["stop_versions"], target_loss=spec["target_loss"])
            elif name.endswith("_s1") and st in PL().FINISHED:
                folder = runs_root(t6) / rid
                spec = C.read_json(folder / "config.json")["spec"]
                t.update(val_rows=[r for r in C.read_jsonl(folder / "val.jsonl") if "extra" not in r.get("kinds", [])],
                         stop_versions=spec["stop_versions"], target_loss=spec["target_loss"])
            trials.append(t)
        if trials:
            out[name] = trials
    return out


def check_gate_dict(root, gate_folder):
    return AN().check_gate(Path(gate_folder) / "out", IN().read_inputs(root))


# ----------------------------------------------------------------------------- next (the request's 2.4)

def next_command(root, t6):
    TC().require_drive()
    open_flags = unresolved(t6)
    gate = existing_gate(t6)
    if gate is None:
        say("次：setup --cpu → gate（CPUのランタイム）")
        _flag_lines(open_flags)
        return 0
    if not gate_wandb_ok(gate):
        say("次：W&Bに区間の門を上げる（todo6_upload_wandb.py --only gate、CPUのランタイム）")
        _flag_lines(open_flags)
        return 0
    if gate_action(gate) == "do_not_run":
        say("図Cは走らせない（(d)）。相談する",
            "次：drivecheck → W&B → まとめ（新しいCPUのランタイム）")
        _flag_lines(open_flags)
        return 0
    t = time_check(t6, "next")
    dec = current_decision(t6)
    if dec is None:
        say("GPUの種類：まだ決まっていない（最初のGPUのsetupが決める。A100を先に）")
    else:
        need = [x for x in TESTS if x not in passed_tests(t6, TC().commit(), dec)]
        say(f"GPUの種類：{dec['kind']}")
        if need:
            say(f"GPUのテスト（このcommitでまだ通っていない）：{', '.join(need)}（GPUのランタイムで setup の後に）")
        else:
            say("GPUのテスト：t1〜t4 は通っている")
    running = running_ledgers(t6)
    if running:
        for rid, led in running:
            say(f"動いている：{name_of(rid)} 試行 {led.get('attempt')}（このランタイムなら watch、ランタイムが失われたなら "
                "classify）")
        _flag_lines(open_flags)
        return 0
    done_line = "次：analyze（CPUのランタイム）→ drivecheck → W&B → まとめ（新しいCPUのランタイム）"
    if t.get("reached"):
        say("時間：上限に届いた（図Cのrunは終わり）", done_line)
        _flag_lines(open_flags)
        return 0
    if dec is None:
        _flag_lines(open_flags)
        return 0
    try:
        g = check_gate_dict(root, gate)
        na = PL().next_action(g, attempts(t6, g, dec["kind"]))
    except IN().StopAndAsk as e:
        raise hidden(t6, "next: the order of the runs", e) from None
    if na["action"] == "start":
        say(f"次のrun：start {na['name']}（試行 {na['attempt']}）")
    elif na["action"] == "resume":
        say(f"次のrun：start {na['name']}（試行 {na['attempt']} の再開）")
    elif na["action"] == "ask":
        say(f"相談：{na['name']} 試行 {na['attempt']}（相談の印を解いた後に release）")
    else:
        say("図Cのrunは全部終わった", done_line)
    _flag_lines(open_flags)
    return 0


def _flag_lines(open_flags):
    if open_flags:
        say(f"相談の印（解かれていない）：{', '.join(p.name for p, _ in open_flags)}")


# ----------------------------------------------------------------------------- the trash and the local checkpoints

def blank_candidates(t6):
    """todo4_run.blank_candidates on Figure C's runs: [(blank epoch, run_id, blank row)] of the complete runs whose
    state_index.jsonl on Drive has slot rows and a blank row with every file ok, oldest blank first."""
    out = []
    root = runs_root(t6)
    for p in sorted(root.glob(f"{RUN_PREFIX}*/state_index.jsonl")) if root.is_dir() else []:
        rid = p.parent.name
        end = read_json_or_none(p.parent / "end.json")
        if end is None or end.get("status") != "complete":
            continue
        rows = C.read_jsonl(p)
        blanks = [r for r in rows if r.get("kind") == "blank"]
        if not any(r.get("slot") for r in rows) or not blanks:
            continue
        b = blanks[0]
        if b.get("files") and all(f.get("result") == "ok" for f in b["files"]):
            out.append((epoch_of(b["at"]), rid, b))
    return sorted(out, key=lambda t: (t[0], t[1]))


def trash_readings(t6):
    folder = sub(t6, "trash")
    return sorted(folder.glob("trash_*.json")) if folder.is_dir() else []


def trash_step(t6, item):
    """todo4_run.trash_step for Figure C (止める条件 5), once: a reading that found a file refuses, now and at every
    later start (flag trash_found); else, with a run whose slots were written over, the wait to its blank row's time +
    TRASH_WAIT_S, then the trashed files whose parent is its resume/ folder, written to trash/trash_<UTC>.json."""
    done = trash_readings(t6)
    if done:
        last = C.read_json(done[-1])
        if last.get("found"):
            raise C.Refused(f"the trash reading {done[-1].name} found trashed files of a run's resume/ (止める条件 5): "
                            "consult")
        return dict(skipped="read already", file=done[-1].name)
    cands = blank_candidates(t6)
    if not cands:
        return dict(skipped="no complete run has its resume slots written over yet")
    epoch, rid, row = cands[0]
    until = epoch + M4().tv4("TRASH_WAIT_S")
    t0 = time.time()
    while time.time() < until:
        left = until - time.time()
        say(f"ゴミ箱の読み：{name_of(rid)}の置き場の上書きから10分まで待つ（残り {left:.0f} 秒）")
        time.sleep(min(M4().tv4("TRASH_EVERY_S"), max(left, 0.0)))
    try:
        files = trash_listing(t6, rid)
    except Exception as e:  # noqa: BLE001 - not read: nothing starts
        raise C.Refused(f"the trash could not be read through the Drive API ({type(e).__name__})") from e
    rec = dict(run_id=rid, blank=row, blank_epoch=epoch, waited_s=round(time.time() - t0, 1),
               wait_s=M4().tv4("TRASH_WAIT_S"), read_at=C.iso(), files=files, found=len(files), item=item,
               runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode())
    folder = sub(t6, "trash")
    path = folder / new_name(folder, prefix="trash_", suffix=".json")
    TC().drive_write(path, C.json_text(rec), create=True)
    if files:
        write_flag(t6, "trash_found", "trashed files have the run's resume/ as their parent", run_id=rid,
                   trash=path.name)
        say(f"ゴミ箱の読み：あり（trash/{path.name}）")
        raise C.Refused(f"trashed files have {name_of(rid)}'s resume/ as their parent (止める条件 5): consult "
                        f"({path.name})")
    say(f"ゴミ箱の読み：なし（trash/{path.name}）")
    return rec


def ended_processes_here():
    """todo4_run.ended_processes_here for todo6: the process.json of this runtime's ended Figure C processes whose
    supervisor is gone."""
    out = []
    root = C.supervisor_root()
    rid = C.runtime_id()
    for p in sorted(root.glob("todo6_process_*/process.json")) if root.is_dir() else []:
        spec = read_json_or_none(p)
        if spec and spec.get("group") == GROUP and rid is not None and spec.get("runtime_id") == rid and \
                spec.get("status") == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo6_run"):
            out.append(spec)
    return out


def delete_local_checkpoints(t6):
    """todo4_run.delete_local_checkpoints for Figure C's local runs: every local ckpt/*.pt of the runs of this
    runtime's ended processes whose last local mirror_log.jsonl row is ok with its SHA-256 is deleted; the deleted and
    the kept go to local_deletions/deleted_<UTC>.json. The screen gets each run's name and whether all matched."""
    deleted, kept, per_run = [], [], {}
    for spec in ended_processes_here():
        rid = spec.get("run_id")
        folder = local_runs_root() / str(rid)
        ckpt = folder / "ckpt"
        if not ckpt.is_dir():
            continue
        last = {}
        for row in C.read_jsonl(folder / "mirror_log.jsonl") if (folder / "mirror_log.jsonl").is_file() else []:
            last[row.get("file")] = row
        for f in sorted(ckpt.glob("*.pt")):
            if not f.is_file():
                continue
            row = last.get(f"ckpt/{f.name}")
            sha = C.sha256_file(f)
            if row is not None and row.get("result") == "ok" and row.get("sha256") == sha:
                size = f.stat().st_size
                f.unlink()
                deleted.append(dict(path=str(f), size=size, sha256=sha, row=row, run_id=rid,
                                    process_id=spec["process_id"]))
                per_run.setdefault(rid, True)
            else:
                why = "no mirror_log row" if row is None else (
                    f"the last row is {row.get('result')}" if row.get("result") != "ok" else "another SHA-256")
                kept.append(dict(path=str(f), sha256=sha, row=row, reason=why, run_id=rid))
                per_run[rid] = False
    rec = dict(at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), deleted=deleted, kept=kept,
               bytes_deleted=sum(d["size"] for d in deleted), test_mode=C.test_mode())
    if deleted or kept:
        folder = sub(t6, "local_deletions")
        path = folder / new_name(folder, prefix="deleted_", suffix=".json")
        TC().drive_write(path, C.json_text(rec), create=True)
        rec["file"] = path.name
        for rid, ok in sorted(per_run.items()):
            say(f"手元の保存点：{name_of(rid)} {'全部合う（消した）' if ok else '合わない（残した）'}"
                f"（local_deletions/{path.name}）")
    return rec


# ----------------------------------------------------------------------------- start (the request's 2.7)

def start(args, root, t6):
    """Copied from todo5_run.py and changed: the request's sec. 2.7, checks 1 to 10, then select for a resume, then the
    launch."""
    TC().require_drive()
    bad = R5().repo_problems()  # 1
    if bad:
        raise C.ToolError("; ".join(bad))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo6 process still runs here: {here} (watch it, or stop it)")
    running = running_ledgers(t6)
    if running:
        raise C.Refused(f"Drive has Figure C ledgers still running: {[name_of(r) for r, _ in running]}; close them with "
                        "classify first")
    sess = current_session(t6)  # 2
    ctx = dict(step="2")
    try:
        return start_checks(args, root, t6, sess, ctx)
    except Exception as e:  # noqa: BLE001 - every failure from step 2 on goes into the session, then out as it was
        refusal_item(t6, f"start {args.name}", ctx["step"], f"{type(e).__name__}: {e}")
        raise


def start_checks(args, root, t6, sess, ctx):
    arm, seed = parse_name(args.name)
    dec, setup_rec, gate = gpu_checks(root, t6, sess, ctx, f"start {args.name}")  # 3, 4
    ctx["step"] = "4 tests"
    need = [x for x in TESTS if x not in passed_tests(t6, TC().commit(), dec)]
    if need:
        raise C.Refused(f"GPU tests not passed for {dec['kind']} at this commit: {need}")
    ctx["step"] = "5"
    try:
        inp = IN().read_inputs(root)
        g = AN().check_gate(gate / "out", inp)
        att = attempts(t6, g, dec["kind"])
        na = PL().next_action(g, att)
    except IN().StopAndAsk as e:
        raise hidden(t6, f"start {args.name}: the order of the runs", e) from None
    if na["action"] not in ("start", "resume") or na["name"] != args.name:
        raise C.Refused(f"next does not start {args.name}: next is {na['action']}"
                        + (f" {na['name']}" if na.get("name") else ""))
    ctx["step"] = "6"
    t = time_check(t6, f"start {args.name}")
    if not t["ok"]:
        raise C.Refused("the GPU work time is at the cap or cannot be read: nothing starts or resumes")
    ctx["step"] = "7"
    trash = trash_step(t6, f"start {args.name}")
    ctx["step"] = "8"
    bad = drive_check(t6, sess, f"start {args.name}")
    if bad:
        raise C.Refused(bad)
    ctx["step"] = "9"
    deletions = delete_local_checkpoints(t6)
    free = free_disk_bytes()
    session_item(t6, dict(item=f"start {args.name}", at=C.iso(), disk_free_bytes=free,
                          local_deletions=deletions.get("file")))
    if free < I4().DISK_MIN_BYTES:
        raise C.Refused("the local disk's free bytes are below the minimum (todo4_items.DISK_MIN_BYTES)")
    ctx["step"] = "10"
    probe_args = dict(probe_seqs=setup_rec["probe_seqs"], reserved_dir=setup_rec["reserved_dir"],
                      reserved_json=setup_rec["reserved_json"])
    try:
        fixed = PL().fixed_values(root)
        if na["action"] == "start":
            spec = PL().run_spec(gate / "out", inp, fixed, arm=arm, seed=seed, attempt=na["attempt"],
                                 gpu_kind=dec["kind"], selected_version=na["selected_version"],
                                 data_dir=setup_rec["data_dir"], reserved_files=setup_rec["reserved_files"],
                                 probe=probe_args)
            select = None
        else:
            spec, first_pid = resume_spec(t6, args.name, na["attempt"], dec["kind"])
            sel = None if seed == 1 else PL().selected_version(att[f"l3_{arm}_s1"][-1])
            again = PL().run_spec(gate / "out", inp, fixed, arm=arm, seed=seed, attempt=na["attempt"],
                                  gpu_kind=dec["kind"], selected_version=sel, data_dir=setup_rec["data_dir"],
                                  reserved_files=setup_rec["reserved_files"], probe=probe_args)
            if again != spec:
                raise C.Refused(f"{args.name}: the spec built again is not the trial's first spec.json "
                                f"(supervisor_{first_pid}); nothing is resumed")
            select = "pending"
    except IN().StopAndAsk as e:
        raise hidden(t6, f"start {args.name}: the spec", e) from None
    inputs = dict(gate_json=dict(path=rel(t6, gate / "out" / "gate.json"),
                                 sha256=C.sha256_file(gate / "out" / "gate.json")),
                  fixed_values=fixed_files(root), read_inputs=inp["inputs"])
    pid = new_process_id(t6)
    pdir = local_pdir(pid)
    pdir.mkdir(parents=True, exist_ok=False)
    C.write_checked(pdir / "spec.json", C.json_text(spec))
    C.write_checked(pdir / "inputs.json", C.json_text(inputs))
    TC().copy_folder(pdir, drive_pdir(t6, pid))
    ctx["step"] = "select"
    if select is not None:
        select = resume_select(t6, pid, spec)
        if select is None:
            return 1
    ctx["step"] = "launch"
    return launch(root, t6, sess, pid, spec, inputs, setup_rec, dec, t, trash, select)


def new_process_id(t6):
    while True:
        pid = C.compact()
        if not local_pdir(pid).exists() and not drive_pdir(t6, pid).exists():
            return pid
        time.sleep(1)


def first_process_of(led):
    return led.get("first_process_id") or (led.get("segments") or [{}])[0].get("process_id")


def resume_spec(t6, name, attempt, kind):
    """The trial's first supervisor's spec.json, unchanged (select checks the settings' SHA-256 of the whole spec)."""
    rid = f"{PREFIX}{name}_{kind}_a{attempt}"
    led = C.read_json(TC().ledger_path(runs_root(t6), rid))
    first = first_process_of(led)
    path = drive_pdir(t6, first) / "spec.json"
    if not path.is_file():
        raise C.Refused(f"{name} attempt {attempt}: the first supervisor's spec.json is not on Drive")
    return C.read_json(path), first


def train_cmd(*args):
    return [R1().torch_python(), "-u", str(TRAIN_PY), *[str(a) for a in args]]


def resume_select(t6, pid, spec):
    """todo6_train.py select in the foreground (the request's 2.7): 0 the chosen slot (returned); 7 no_usable_slot:
    resume_refused added to the ledger, which closes, and the next start uses the next attempt; 8 resume_mismatch: the
    ledger closed as ask and the flag resume_mismatch; any other exit code: refused, the ledger unchanged."""
    rid = spec["run_id"]
    pdir = local_pdir(pid)
    slots = runs_root(t6) / rid / "resume"
    child = R5().run_child(train_cmd("select", "--spec", pdir / "spec.json", "--out-dir", local_runs_root(),
                                     "--slots", slots), pdir, "select")
    TC().copy_folder(pdir, drive_pdir(t6, pid))
    path = TC().ledger_path(runs_root(t6), rid)
    led = C.read_json(path)
    lines = (pdir / "select.stdout.txt").read_text().strip().splitlines()
    try:
        answer = json.loads(lines[-1]) if lines else None
    except ValueError:
        answer = None
    entry = dict(process_id=pid, at=C.iso(), exit_code=child["exit_code"], answer=answer, runtime_id=C.runtime_id(),
                 boot_id=C.boot_id())
    if child["exit_code"] == 0 and answer and answer.get("result") == "chosen":
        return entry
    if child["exit_code"] == 7:
        if led.get("status") not in REOPEN:
            raise C.Refused(f"{name_of(rid)}: its ledger is {led.get('status')}, not interrupted")
        led = dict(led, status="resume_refused", status_note="select: no_usable_slot")
        led["resume_refused"] = list(led.get("resume_refused", [])) + [entry]
        _write_ledger_both(t6, rid, led)
        say(f"再開できない（使える置き場がない）：{name_of(rid)} 試行 {led.get('attempt')} は resume_refused。"
            "次の start は次の試行で初めから")
        return None
    if child["exit_code"] == 8:
        led = dict(led, status="ask", status_note="select: resume_mismatch", closing=dict(kind="resume_mismatch",
                                                                                          select=entry))
        led["resume_refused"] = list(led.get("resume_refused", []))
        _write_ledger_both(t6, rid, led)
        write_flag(t6, "resume_mismatch", "a usable slot's decisions are not decisions.jsonl's", run_id=rid,
                   attempt=led.get("attempt"), process_id=pid)
        say(f"再開しない（決定が合わない）：{name_of(rid)} 試行 {led.get('attempt')} は ask")
        return None
    raise C.Refused(f"todo6_train.py select ended with exit code {child['exit_code']}; nothing is resumed and the "
                    "ledger is unchanged")


def _write_ledger_both(t6, rid, led):
    text = C.json_text(led)
    TC().drive_write(TC().ledger_path(runs_root(t6), rid), text)
    if local_ledger(rid).is_file():
        C.write_checked(local_ledger(rid), text)


def launch(root, t6, sess, pid, spec, inputs, setup_rec, dec, t, trash, select):
    """Copied from todo5_run.py and changed: one training process under a detached supervisor."""
    pdir = local_pdir(pid)
    dpdir = drive_pdir(t6, pid)
    rid = spec["run_id"]
    spec_sha = C.sha256_file(pdir / "spec.json")
    plog = processes_root(t6) / f"{pid}_train_{rid}.jsonl"
    plog.parent.mkdir(parents=True, exist_ok=True)
    proc = dict(process_id=pid, group=GROUP, kind="train", item=f"start {spec['name']}", run_id=rid,
                name=spec["name"], arm=spec["arm"], seed=spec["seed"], attempt=spec["attempt"], resume=select is not None,
                select=select, status="starting", created_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                session_id=sess["session_id"], commit=TC().commit(), test_mode=C.test_mode(), t6=str(t6),
                root=str(root), drive_process_dir=str(dpdir), runs_mirror=str(runs_root(t6)),
                local_runs_root=str(local_runs_root()), spec=str(pdir / "spec.json"), spec_sha256=spec_sha,
                inputs_sha256=C.sha256_file(pdir / "inputs.json"), process_log=str(plog),
                gpu_name=setup_rec.get("gpu_name"), gpu_kind=dec["kind"], decision=dec["file"],
                setup_record=setup_rec["record_id"], cap_s=cap_seconds(), time_at_start=t, trash=trash,
                supervisor_pid=None)
    sup = dict(format=SUP_FORMAT, process_id=pid, group=GROUP, run_id=rid, name=spec["name"], attempt=spec["attempt"],
               resume=select is not None, status="running", status_note=None, closing=None, start_time=C.iso(),
               start_epoch=time.time(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), supervisor_pid=None,
               torchrun_pid=None, heartbeats=[], stop_requests_accepted=[], stop_requests_ignored=[], child=None,
               flags=[], time_checks=[], session_id=sess["session_id"], commit=proc["commit"], test_mode=C.test_mode(),
               gpu_name=setup_rec.get("gpu_name"), gpu_kind=dec["kind"], training_process=None)
    C.write_checked(pdir / "process.json", C.json_text(proc))
    C.write_checked(pdir / "supervisor.json", C.json_text(sup))
    TC().copy_folder(pdir, dpdir)
    C.write_checked(current_file(), pid + "\n")
    out = open(pdir / "supervisor.log", "ab")
    p = subprocess.Popen([sys.executable, "-u", str(THIS), "supervise", "--process", pid], cwd=pdir,
                         env=TC().child_env(), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True)
    out.close()
    started = pdir / "started.json"
    deadline = time.monotonic() + TC().tv("START_WAIT_S")
    while time.monotonic() < deadline and not started.exists() and p.poll() is None:
        time.sleep(0.1)
    if not started.exists():
        if p.poll() is None:
            TC().stop_tree(p.pid, reap=p.poll)
        raise C.ToolError(f"the supervisor did not start the training process ({pdir / 'supervisor.log'}); process "
                          f"{pid}")
    sess = current_session(t6)
    # start takes no units of its own: the reading carries the last units, so the session's use is unchanged
    sess["readings"].append(TC().reading("start", sess["readings"][-1]["units"], units_carried=True,
                                         process_id=pid, run_id=rid, item=f"start {rid}"))
    sess.setdefault("items", []).append(dict(item=f"start {rid}", at=C.iso(), process_id=pid, run_id=rid,
                                             resume=select is not None, setup_record=setup_rec["record_id"]))
    TC().save_session(t6, sess)
    say(f"process: {pid}（{spec['name']} 試行 {spec['attempt']}" + ("、再開" if select is not None else "") + "）",
        "the supervisor runs on its own; a cell's stop button stops only `watch`")
    return 0


# ----------------------------------------------------------------------------- the supervisor (the request's 2.7)

class Supervisor:
    """Copied from todo5_run.py's Supervisor and changed: one training process (todo6_train.py run), no automatic
    retry, the GPU work time against the cap every minute, the stop by SIGINT to the training process (then SIGTERM
    after STOP_INT_S and SIGKILL STOP_TERM_S later), the run's ledger opened at the child's start (a resume opens the
    interrupted one again with a segment) and closed by the child's end.json."""

    def __init__(self, process_id):
        self.pdir = local_pdir(process_id)
        self.spec = C.read_json(self.pdir / "process.json")
        self.sup = C.read_json(self.pdir / "supervisor.json")
        self.t6 = Path(self.spec["t6"])
        self.drive = runs_root(self.t6)  # Syncer's: the ledger goes to <drive>/<run_id>/supervisor/ledger.json
        self.drive_pdir = Path(self.spec["drive_process_dir"])
        self.rid = self.spec["run_id"]
        self.proc, self.stop_kind, self.signals = None, None, []
        self.stopping = None
        self.led = None
        self.sync = None
        self.time_failures = 0

    def local_ledger(self, rid):
        return local_ledger(rid)

    def save(self):
        C.write_checked(self.pdir / "process.json", C.json_text(self.spec))
        C.write_checked(self.pdir / "supervisor.json", C.json_text(self.sup))
        if self.sync is not None:
            self.sync.request()

    def write_ledger(self):
        path = local_ledger(self.rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        C.write_checked(path, C.json_text(self.led))
        if self.sync is not None:
            self.sync.request(self.rid)

    def segment(self):
        return dict(process_id=self.spec["process_id"], session_id=self.spec["session_id"],
                    runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=self.spec["commit"],
                    gpu_name=self.spec["gpu_name"], resume=self.spec["resume"], select=self.spec["select"],
                    opened_at=C.iso(), opened_epoch=time.time())

    def open_ledger(self):
        """A new trial's ledger (none may exist yet), or a resume's interrupted ledger opened again with a segment
        (todo4_run's open_ledger)."""
        old = TC().read_ledger(self.drive, self.rid)
        seg = self.segment()
        if self.spec["resume"]:
            if old is None or old.get("status") not in REOPEN:
                raise C.ToolError(f"{self.rid}: the resume's ledger is not one of {REOPEN}")
            # the part 19c request's sec. 2.5: the W&B fields go, so the resumed trial is uploaded again once closed
            led = dict(no_w(old), status="running", status_note=None, runtime_id=C.runtime_id(),
                       boot_id=C.boot_id(), supervisor_pid=os.getpid(), torchrun_pid=self.proc.pid)
            led["segments"] = list(old.get("segments", [])) + [seg]
            led["resumes"] = list(old.get("resumes", [])) + [dict(
                process_id=self.spec["process_id"], reopened_from=old.get("status"), select=self.spec["select"],
                at=C.iso(), wandb_before_resume={k: old[k] for k in W_KEYS if k in old})]
        else:
            if old is not None:
                raise C.ToolError(f"{self.rid}: a ledger exists already and this is not a resume")
            now = time.time()
            led = dict(format=LEDGER_FORMAT, run_id=self.rid, experiment=EXPERIMENT, group=GROUP,
                       role=self.spec["arm"], name=self.spec["name"], arm=self.spec["arm"], seed=self.spec["seed"],
                       attempt=self.spec["attempt"], gpu_kind=self.spec["gpu_kind"], commit=self.spec["commit"],
                       spec_sha256=self.spec["spec_sha256"], inputs_sha256=self.spec["inputs_sha256"],
                       first_process_id=self.spec["process_id"], status="running", status_note=None,
                       start_time=C.iso(), start_epoch=now, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                       supervisor_pid=os.getpid(), torchrun_pid=self.proc.pid, heartbeats=[],
                       stop_requests_accepted=[], stop_requests_ignored=[], segments=[seg], resumes=[],
                       test_mode=C.test_mode())
        self.led = led
        path = local_ledger(self.rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        C.write_checked(path, C.json_text(led))
        # written here and not through the Syncer, whose thread would write the same .tmp file at the same time
        TC().drive_write(TC().ledger_path(self.drive, self.rid), C.json_text(led))  # on Drive before training

    def close_ledger(self, status, note, closing, flag=None):
        if flag is not None:
            kind, why, extra = flag
            self.sup["flags"].append(write_flag(self.t6, kind, why, run_id=self.rid, attempt=self.spec["attempt"],
                                                process_id=self.spec["process_id"], **extra))
        now = time.time()
        self.led.update(status=status, status_note=note, end_time=C.iso(), end_epoch=now, closing=closing,
                        torchrun_pid=None)
        self.led["segments"][-1].update(closed_at=C.iso(), closed_epoch=now, status=status, closing=closing,
                                        child=self.sup.get("child"), training_process=self.sup.get("training_process"))
        self.write_ledger()
        self.sup.update(status=status, closing=closing, status_note=note, end_time=C.iso(), end_epoch=now)
        self.save()
        print(f"{C.iso()} {self.rid}: {status}" + (f" ({note})" if note else ""), flush=True)

    def heartbeat(self):
        beat = dict(at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id(),
                    drive_failures=0 if self.sync is None else self.sync.failures)
        self.sup["heartbeats"] = (self.sup["heartbeats"] + [beat])[-50:]
        if self.led is not None and self.led.get("status") == "running":
            self.led["heartbeats"].append(beat)
            self.write_ledger()
        self.save()

    def stop_requests(self, alive):
        req = self.pdir / "stop_request.json"
        if not req.exists():
            return
        try:
            data = C.read_json(req)
        except (OSError, ValueError) as e:
            data = dict(unreadable=type(e).__name__)
        k = len(self.sup["stop_requests_accepted"]) + len(self.sup["stop_requests_ignored"]) + 1
        os.replace(req, req.with_name(f"stop_request_{k}.json"))
        entry = dict(request=data, seen_at=C.iso(), seen_epoch=time.time())
        if alive and self.stopping is None:
            self.sup["stop_requests_accepted"].append(entry)
            if self.led is not None:
                self.led["stop_requests_accepted"].append(entry)
                self.write_ledger()
            self.stop_child("user")
        else:
            self.sup["stop_requests_ignored"].append(entry)
            if self.led is not None:
                self.led["stop_requests_ignored"].append(entry)
                self.write_ledger()
            self.save()

    def stop_child(self, kind):
        """SIGINT to the training process only (its own handler ends it with end.json stopped_by_user and
        process_end); stop_tree with STOP_TERM_S after STOP_INT_S if it still lives. A stop of the tool's own (cap,
        time_unreadable) goes into the ledger's tool_stops first, so classify can tell it if the VM is lost while
        stopping (the part 19c request's sec. 2.7). It is written locally and copied to Drive by the Syncer: a Drive
        write from this thread would race the Syncer's on the same temp file, and could hold the SIGINT for minutes."""
        self.stop_kind = kind
        self.stopping = dict(kind=kind, sigint_at=C.iso(), sigint_epoch=time.time(), term=None)
        if kind != "user" and self.led is not None:
            entry = dict(kind=kind, at=self.stopping["sigint_at"], process_id=self.spec["process_id"])
            self.led["tool_stops"] = list(self.led.get("tool_stops") or []) + [entry]
            try:
                self.write_ledger()
            except Exception as e:  # noqa: BLE001 - recorded; the SIGINT is sent all the same
                self.sup["tool_stop_write_error"] = type(e).__name__
        try:
            os.kill(self.proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        self.sup["stopping"] = dict(self.stopping)
        self.save()
        print(f"{C.iso()} stopping the training process ({kind}): SIGINT", flush=True)

    def stop_escalate(self):
        if self.stopping is None or self.stopping["term"] is not None:
            return
        if time.time() - self.stopping["sigint_epoch"] >= tv6("STOP_INT_S"):
            self.stopping["term"] = C.iso()
            self.sup["stopping"] = dict(self.stopping)
            self.save()
            print(f"{C.iso()} the training process still lives: SIGTERM, then SIGKILL", flush=True)
            self.sup["stop_tree"] = TC().stop_tree(self.proc.pid, grace=tv6("STOP_TERM_S"), reap=self.proc.poll)
            self.save()

    def time_tick(self):
        try:
            t = gpu_time(self.t6)
        except Exception as e:  # noqa: BLE001 - read again every TIME_RETRY_S, up to TIME_TRIES times
            self.time_failures += 1
            self.sup["time_checks"] = (self.sup["time_checks"] + [dict(at=C.iso(), error=type(e).__name__)])[-20:]
            self.save()
            if self.time_failures >= TIME_TRIES:
                self.stop_child("time_unreadable")
            return tv6("TIME_RETRY_S")
        self.time_failures = 0
        reached = bool(cap_files(self.t6)) or t["seconds"] >= t["cap_s"]
        self.sup["time_checks"] = (self.sup["time_checks"] + [dict(
            at=C.iso(), seconds=t["seconds"], intervals=t["intervals"], no_process_end=t["no_process_end"],
            cap_s=t["cap_s"], reached=reached)])[-20:]
        self.save()
        if reached:
            write_cap(self.t6, t, f"supervisor {self.spec['process_id']}")
            self.stop_child("cap")
        return tv6("CAP_CHECK_S")

    def child_command(self):
        args = ["run", "--spec", self.spec["spec"], "--out-dir", self.spec["local_runs_root"], "--mirror-dir",
                self.spec["runs_mirror"], "--process-log", self.spec["process_log"], "--state-every-minutes",
                str(STATE_EVERY_MINUTES)]
        if self.spec["resume"]:
            args += ["--resume-from-slots", str(runs_root(self.t6) / self.rid / "resume")]
        return train_cmd(*args)

    def start_child(self):
        """The training process, started while this process has no other thread (the part 19c request's sec. 2.3:
        preexec_fn is not safe in a process with threads, so the Sampler, the Syncer and every Drive call, whose time
        limit runs it in a thread, come after it)."""
        cmd = self.child_command()
        env = TC().child_env()
        cache = self.pdir / "cache"
        env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
        for s in ("inductor", "triton"):
            (cache / s).mkdir(parents=True, exist_ok=True)

        def child_signals():
            # the supervisor ignores SIGINT and blocks SIGTERM and SIGHUP while it forks; the child must take SIGINT
            # as KeyboardInterrupt and see SIGTERM, so both are put back in the child only
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        threads = threading.active_count()
        if threads != 1:
            raise C.ToolError(f"{threads} threads run in the supervisor before the training process starts; it is not "
                              "started")
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(self.pdir / "child.out", "ab") as out, open(self.pdir / "child.err", "ab") as err:
                self.proc = subprocess.Popen(cmd, cwd=self.pdir, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                             stderr=err, start_new_session=True, preexec_fn=child_signals)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        self.sup["child"] = dict(pid=self.proc.pid, args=[str(x) for x in cmd[3:]], started_at=C.iso(),
                                 started_epoch=time.time(), ended_at=None, ended_epoch=None, exit_code=None,
                                 signal=None, end_status=None, stop_reason=None, threads_at_start=threads)
        self.sup["torchrun_pid"] = self.proc.pid
        self.spec["status"] = "running"

    def watch_child(self):
        """The ledger opened, then the loop until the training process ends: heartbeats, stop requests, the time
        against the cap and the stop's escalation."""
        self.open_ledger()
        self.save()
        C.write_checked(self.pdir / "started.json", C.json_text(dict(
            supervisor_pid=os.getpid(), child_pid=self.proc.pid, started_at=C.iso())))
        next_beat = next_time = time.time()
        while True:
            alive = self.proc.poll() is None
            self.stop_requests(alive)
            now = time.time()
            if now >= next_beat:
                self.heartbeat()
                next_beat = now + TC().tv("HEARTBEAT_S")
            if alive and self.stopping is None and now >= next_time:
                next_time = now + self.time_tick()
            if alive and self.stopping is not None:
                self.stop_escalate()
            if self.sup.get("training_process") is None:
                self.read_training_process()
            if not alive:
                break
            time.sleep(TC().tv("POLL_S"))
        code = self.proc.returncode
        self.read_training_process()
        end = read_json_or_none(Path(self.spec["local_runs_root"]) / self.rid / "end.json")
        self.sup["child"].update(exit_code=code, signal=signal.Signals(-code).name if code < 0 else None,
                                 ended_at=C.iso(), ended_epoch=time.time(),
                                 end_status=None if end is None else end.get("status"),
                                 stop_reason=None if end is None else end.get("stop_reason"))
        self.sup["torchrun_pid"] = None
        self.save()
        return code, end

    def read_training_process(self):
        rows = []
        try:
            p = Path(self.spec["process_log"])
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
        except (OSError, ValueError):
            rows = []
        if rows and rows[0].get("kind") == "process_start":
            self.sup["training_process"] = rows[0].get("process")

    def outcome(self, code, end):
        """(ledger status, note, closing, flag) from the child's end, the stop and the cap (the request's 2.7)."""
        rule = None
        if end is not None and code == 0:
            st, why = end.get("status"), end.get("stop_reason")
            for status, (s, r) in PL_END_OF.items():
                if st == s and (r is None or why == r):
                    rule = status
        closing = dict(exit_code=code, end_status=None if end is None else end.get("status"),
                       stop_reason=None if end is None else end.get("stop_reason"), stop=self.stop_kind)
        if rule is not None:  # a rule's end before a stop or the cap keeps its end
            return rule, None, dict(closing, kind="end_json"), None
        if self.stop_kind == "cap":
            return "stopped_at_cap", "the GPU work time reached the cap", dict(closing, kind="cap"), None
        if self.stop_kind == "time_unreadable":
            return "ask", "the GPU work time could not be read", dict(closing, kind="time_unreadable"), (
                "time_unreadable", f"the process logs could not be read {TIME_TRIES} times", {})
        if self.stop_kind == "user":
            return "ask", "stopped_by_user", dict(closing, kind="stop"), (
                "trial_ask", "a stop request ended the trial (stopped_by_user)", dict(end_kind="stopped_by_user"))
        if self.spec["resume"] and code == 8:
            return "ask", "resume_mismatch", dict(closing, kind="resume_mismatch"), (
                "resume_mismatch", "todo6_train.py run --resume-from-slots ended with resume_mismatch", {})
        if self.spec["resume"] and code == 7:
            return "ask", "no_usable_slot", dict(closing, kind="no_usable_slot"), (
                "trial_ask", "todo6_train.py run --resume-from-slots ended with no_usable_slot",
                dict(end_kind="no_usable_slot"))
        if end is None:
            kind = "no end.json"
        elif end.get("status") in ("complete", "nonfinite", "estimate_failed"):
            kind = f"{end.get('status')} with exit code {code}"
        else:
            kind = str(end.get("status"))
        return "ask", kind, dict(closing, kind="ask"), ("trial_ask", f"the trial ended as {kind}",
                                                         dict(end_kind=kind))

    def copy_mirror_log(self):
        src = Path(self.spec["local_runs_root"]) / self.rid / "mirror_log.jsonl"
        dst = runs_root(self.t6) / self.rid / "supervisor" / f"mirror_log_{self.spec['process_id']}.jsonl"
        if src.is_file():
            TC().drive_copy(src, dst)
            self.sup["mirror_log_copy"] = dst.name
        else:
            self.sup["mirror_log_copy"] = None
        self.save()

    def run(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        def on_term(signum, _frame):
            self.signals.append(dict(signal=signal.Signals(signum).name, at=C.iso()))
            if len(self.signals) == 1:
                raise TC().ExternalStop(signal.Signals(signum).name)
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGHUP, on_term)
        self.spec["supervisor_pid"] = self.sup["supervisor_pid"] = os.getpid()
        self.save()
        self.sync = R1().Syncer(self)
        sampler = R1().Sampler(self.pdir / "nvidia_smi.csv", TC().tv("SMI_S"))
        error = None
        try:
            self.start_child()
            sampler.start()
            self.sync.start()
            code, end = self.watch_child()
            status, note, closing, flag = self.outcome(code, end)
            try:
                self.copy_mirror_log()
            except Exception as e:  # noqa: BLE001 - recorded; the trial's end is not changed by it
                self.sup["mirror_log_copy_error"] = type(e).__name__
            self.close_ledger(status, note, closing, flag)
        except TC().ExternalStop as e:
            error = f"the supervisor received {e}"
        except BaseException as e:  # noqa: BLE001 - any failure of the tool closes the trial as ask
            error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            signal.signal(signal.SIGTERM, lambda s, f: self.signals.append(dict(signal="SIGTERM", at=C.iso())))
            signal.signal(signal.SIGHUP, lambda s, f: self.signals.append(dict(signal="SIGHUP", at=C.iso())))
            if self.proc is not None and self.proc.poll() is None:
                self.spec["stop_tree_finally"] = TC().stop_tree(self.proc.pid, reap=self.proc.poll)
            if self.led is not None and self.led.get("status") == "running":
                try:
                    self.close_ledger("ask", error or "the supervisor ended with the trial open",
                                      dict(kind="supervisor_error", error=error),
                                      ("supervisor_lost", "the supervisor ended without closing the trial", {}))
                except Exception as e:  # noqa: BLE001
                    print(f"closing the ledger failed: {e}", flush=True)
            elif self.led is None and self.sup.get("status") == "running":
                self.sup.update(status="tool_error", closing=dict(kind="supervisor_error", error=error),
                                end_time=C.iso(), end_epoch=time.time())
            if sampler.ident is not None:  # not started when the training process was not
                sampler.stop()
            self.spec.update(status="ended", ended_at=C.iso(), error=error, signals=self.signals,
                             nvidia_smi_failures=sampler.failures, drive_failures=self.sync.failures,
                             drive_errors_last=self.sync.errors)
            self.save()
            print(f"{C.iso()} process {self.spec['process_id']} ended" + (f": {error}" if error else ""), flush=True)
            if self.sync.ident is not None:
                self.sync.stop()
            try:
                if self.led is not None:
                    TC().drive_write(TC().ledger_path(self.drive, self.rid), C.json_text(self.led))
                TC().copy_folder(self.pdir, self.drive_pdir)
            except Exception as e:  # noqa: BLE001
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo6_run.py watch` copies it again", flush=True)
        return 0


# todo6_plan.END_OF without loading todo6_plan (it loads torch) in the supervisor
PL_END_OF = dict(reached=("complete", "target_reached"), unreached=("complete", "token_cap"),
                 diverged=("nonfinite", None), estimate_failed=("estimate_failed", None))


# ----------------------------------------------------------------------------- watch, stop, classify, release

def local_process_of(name):
    """This runtime's newest local process of run name (or of the current process when name is None)."""
    root = C.supervisor_root()
    if name is None:
        if not current_file().exists():
            raise C.ToolError("no process was started in this runtime")
        return current_file().read_text().strip()
    found = []
    for p in sorted(root.glob("todo6_process_*/process.json")) if root.is_dir() else []:
        spec = read_json_or_none(p)
        if spec and spec.get("name") == name and spec.get("runtime_id") == C.runtime_id():
            found.append(spec["process_id"])
    if not found:
        raise C.ToolError(f"{name}: no process of this run was started in this runtime")
    return found[-1]


def smi_max_mib(path):
    best = None
    try:
        for line in Path(path).read_text().splitlines()[1:]:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                try:
                    v = int(float(parts[2]))
                except ValueError:
                    continue
                best = v if best is None else max(best, v)
    except OSError:
        return None
    return best


def estimator_running(t6, train_pid):
    if train_pid is None:
        return False
    for p in processes_root(t6).glob(f"*_estimate_{train_pid}.jsonl") if processes_root(t6).is_dir() else []:
        rows = [x for x in p.read_text().splitlines() if x.strip()]
        if rows and json.loads(rows[-1]).get("kind") != "process_end":
            return True
    return False


def watch_line(t6, pid):
    pdir = local_pdir(pid)
    sup = C.read_json(pdir / "supervisor.json")
    spec = read_json_or_none(pdir / "process.json") or {}
    beats = sup.get("heartbeats") or []
    age = time.time() - beats[-1]["epoch"] if beats else None
    child = sup.get("child") or {}
    mem = smi_max_mib(pdir / "nvidia_smi.csv")
    est = estimator_running(t6, child.get("pid")) if child.get("ended_at") is None else False
    line = (f"{sup['name']} 試行 {sup['attempt']}: {sup.get('status')}、最後のheartbeatから "
            f"{'-' if age is None else f'{age:.0f}'} 秒、GPUメモリの最大 {'-' if mem is None else mem} MiB、推定の子 "
            f"{'動いている' if est else '動いていない'}")
    if sup.get("flags"):
        line += f"（印 {', '.join(sup['flags'])}）"
    return line, spec.get("status") == "ended"


def watch(t6, name):
    pid = local_process_of(name)
    while True:
        line, done = watch_line(t6, pid)
        say(line)
        if done:
            if TC().drive_mounted():
                TC().copy_folder(local_pdir(pid), drive_pdir(t6, pid))
                led = read_json_or_none(local_ledger(C.read_json(local_pdir(pid) / "process.json")["run_id"]))
                if led is not None:
                    path = TC().ledger_path(runs_root(t6), led["run_id"])
                    old = read_json_or_none(path)
                    if old is None or not same_but_wandb(led, old):
                        TC().drive_write(path, C.json_text(led))
            say("the process has ended")
            return 0
        time.sleep(TC().tv("WATCH_S"))


def stop_request(t6, name):
    pid = local_process_of(name)
    sup = read_json_or_none(local_pdir(pid) / "supervisor.json")
    if sup is None or sup.get("status") != "running":
        raise C.ToolError(f"{name}: its process is not running in this runtime; nothing is requested")
    req = dict(id=os.urandom(6).hex(), requested_at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id())
    path = local_pdir(pid) / "stop_request.json"
    try:
        with open(path, "x") as f:
            f.write(C.json_text(req))
    except FileExistsError:
        raise C.ToolError(f"{path} still waits for the supervisor") from None
    try:
        TC().drive_copy(path, drive_pdir(t6, pid) / "stop_requests" / f"{req['id']}.json")
    except C.ToolError as e:
        print(f"WARNING: the copy to Drive failed ({type(e).__name__}); the supervisor still sees the request",
              file=sys.stderr)
    say(f"stop requested for {sup['name']} at {req['requested_at']} (id {req['id']}); the trial closes as ask "
        "(stopped_by_user) without a retry")
    return 0


def last_trial_ledger(t6, name):
    dec = current_decision(t6)
    if dec is None:
        raise C.ToolError("no GPU-kind decision: there is no trial")
    trials = trial_folders(t6, name, dec["kind"])
    if not trials:
        raise C.ToolError(f"{name} has no trial")
    rid = trials[-1][1]
    path = TC().ledger_path(runs_root(t6), rid)
    if not path.exists():
        raise C.ToolError(f"{name} attempt {trials[-1][0]} has no ledger")
    return rid, path, C.read_json(path)


def last_tool_stop(led):
    """The ledger's last tool_stops entry when it belongs to the last segment's process (a stop of an earlier
    process was followed by its own close and a resume), else None."""
    stops = led.get("tool_stops") or []
    segs = led.get("segments") or []
    if not stops or not segs or stops[-1].get("process_id") != segs[-1].get("process_id"):
        return None
    return stops[-1]


def classify(t6, name, now=None):
    """Copied from todo5_run.py and changed: the last trial's ledger, still running, closed by
    exp07_common.classify_ledger's rule (from any runtime): interrupted (the next start resumes it), stopped_by_user
    (ask, flag trial_ask) or tool_error (ask, flag supervisor_lost). An interrupted trial whose last process was being
    stopped by the tool (last_tool_stop; the part 19c request's sec. 2.7) is closed as its supervisor would have closed
    it: the cap gives stopped_at_cap when a cap record is there (else ask, flag supervisor_lost), an unreadable time
    gives ask with the flag time_unreadable."""
    rid, path, led = last_trial_ledger(t6, name)
    if led.get("status") != "running":
        raise C.ToolError(f"{name} attempt {led.get('attempt')} has status {led.get('status')}, not running; it is not "
                          "changed")
    kind, evidence = C.classify_ledger(led, now=time.time() if now is None else now, current_runtime=C.runtime_id(),
                                       alive=alive_here)
    status = "interrupted" if kind == "interrupted" else "ask"
    stop = last_tool_stop(led) if kind == "interrupted" else None
    if stop is not None:
        evidence = dict(evidence, tool_stop=stop)
        if stop.get("kind") == "cap" and cap_files(t6):
            kind = status = "stopped_at_cap"
            led["closing"] = dict(kind="cap", classified=True)
        elif stop.get("kind") == "cap":
            kind, status = "stopped_at_cap_without_record", "ask"
            write_flag(t6, "supervisor_lost", "the tool was stopping the trial at the cap, and no cap record is there",
                       run_id=rid, attempt=led.get("attempt"))
        elif stop.get("kind") == "time_unreadable":
            kind, status = "time_unreadable", "ask"
            write_flag(t6, "time_unreadable", "the tool was stopping the trial: the GPU work time could not be read",
                       run_id=rid, attempt=led.get("attempt"))
    led.update(status=status, status_note=f"classified {kind}: {evidence['rule']}", classify_evidence=evidence,
               classified_as=kind, classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(),
               classified_by_boot_id=C.boot_id(), end_time=C.iso(), end_epoch=time.time())
    if kind == "stopped_by_user":
        write_flag(t6, "trial_ask", "classified stopped_by_user", run_id=rid, attempt=led.get("attempt"),
                   end_kind="stopped_by_user")
    elif kind == "tool_error":
        write_flag(t6, "supervisor_lost", "the supervisor is gone in the runtime that started it, the trial open",
                   run_id=rid, attempt=led.get("attempt"))
    _write_ledger_both(t6, rid, led)
    for seg in led.get("segments") or []:
        pdir = local_pdir(seg.get("process_id"))
        sup = read_json_or_none(pdir / "supervisor.json")
        if sup is not None and sup.get("status") == "running":
            sup.update(status=status, closing=dict(kind="classified", as_=kind), end_time=C.iso())
            C.write_checked(pdir / "supervisor.json", C.json_text(sup))
            spec = read_json_or_none(pdir / "process.json")
            if spec is not None and spec.get("status") != "ended":
                spec.update(status="ended", ended_at=C.iso(), error=f"classified {kind}")
                C.write_checked(pdir / "process.json", C.json_text(spec))
            TC().copy_folder(pdir, drive_pdir(t6, seg.get("process_id")))
    return kind, status


def release(t6, name, note):
    """release: only when the last trial is ask and every flag of it is resolved; decisions/release_<run_id>_<UTC>.json
    (the next start runs the run from the start with the next attempt)."""
    if not note or not note.strip():
        raise C.Refused("release needs --note with the user's words")
    parse_name(name)
    rid, _, led = last_trial_ledger(t6, name)
    if led.get("status") != "ask":
        raise C.Refused(f"{name} attempt {led.get('attempt')} is {led.get('status')}, not ask")
    if released(t6, rid):
        raise C.Refused(f"{name} attempt {led.get('attempt')} is released already")
    mine = [(p, f) for p, f in flags(t6) if f.get("run_id") == rid]
    if any(not f.get("resolved_at") for _, f in mine):
        raise C.Refused(f"{name} attempt {led.get('attempt')} has unresolved flags: "
                        f"{[p.name for p, f in mine if not f.get('resolved_at')]}")
    folder = sub(t6, "decisions")
    path = folder / new_name(folder, prefix=f"release_{rid}_", suffix=".json")
    obj = dict(run_id=rid, name=name, attempt=led.get("attempt"), note=note, at=C.iso(),
               flags=[p.name for p, _ in mine], commit=TC().commit(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
               test_mode=C.test_mode())
    TC().drive_write(path, C.json_text(obj), create=True)
    say(f"released: {name} 試行 {led.get('attempt')}（decisions/{path.name}）。次の start は次の試行で初めから")
    return 0


# ----------------------------------------------------------------------------- the analysis (the request's 2.10)

def analysis_folders(t6):
    root = sub(t6, "analysis")
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []


def analysis_exists(folder):
    rr = read_json_or_none(Path(folder) / "run_record.json")
    if rr is None or rr.get("exit_code") != 0 or (rr.get("comparison") or {}).get("same") is not True:
        return False
    return outputs_ok(Path(folder) / "out")


def newest_analysis(t6):
    for folder in reversed(analysis_folders(t6)):
        if analysis_exists(folder):
            return folder
    return None


def counted_trials(att):
    from_plan = PL().FINISHED
    return [(name, trials[-1]) for name, trials in att.items() if trials and trials[-1]["status"] in from_plan]


def gpu_names_of(t6, att):
    """The GPU names of the counted trials' training processes and of the estimator processes their decisions.jsonl
    names (estimate.attempts[].process)."""
    starts = {r["process"]: r for r in process_starts(t6)}
    names = set()
    for _, t in counted_trials(att):
        for r in training_starts(t6, t["run_id"]):
            names.add(r.get("gpu_name"))
        for d in C.read_jsonl(runs_root(t6) / t["run_id"] / "decisions.jsonl") \
                if (runs_root(t6) / t["run_id"] / "decisions.jsonl").is_file() else []:
            for a in ((d.get("estimate") or {}).get("attempts") or []):
                r = starts.get(a.get("process"))
                if r is not None:
                    names.add(r.get("gpu_name"))
    return sorted(n for n in names if n is not None)


def analyze_command(root, t6):
    TC().require_drive()
    sess = current_session(t6)
    step = ["setup"]
    try:
        if this_setup(t6, "cpu") is None:
            raise C.Refused("this runtime's last setup is not a passed `setup --cpu`")
        step[0] = "gate"
        gate = existing_gate(t6)
        if gate is None:
            raise C.Refused("the gate does not exist")
        if gate_action(gate) == "do_not_run":
            raise C.Refused("図Cは走らせない（(d)）: there is nothing to analyze")
        step[0] = "running"
        running = running_ledgers(t6)
        if running:
            raise C.Refused(f"Figure C ledgers still running: {[name_of(r) for r, _ in running]}")
        step[0] = "flags"
        bad = flags_refusal(t6)
        if bad:
            raise C.Refused(bad)
        step[0] = "drive"
        bad = drive_check(t6, sess, "analyze")
        if bad:
            raise C.Refused(bad)
        step[0] = "order"
        dec = current_decision(t6)
        t = time_check(t6, "analyze")
        try:
            g = check_gate_dict(root, gate)
            att = attempts(t6, g, dec["kind"]) if dec is not None else {}
            na = PL().next_action(g, att)
        except IN().StopAndAsk as e:
            raise hidden(t6, "analyze: the order of the runs", e) from None
        if na["action"] != "done" and not t.get("reached"):
            raise C.Refused(f"the runs are not over (next is {na['action']}) and the cap is not reached")
        step[0] = "trash"
        if not trash_readings(t6) and blank_candidates(t6):
            trash_step(t6, "analyze")
        elif trash_readings(t6) and C.read_json(trash_readings(t6)[-1]).get("found"):
            raise C.Refused("the trash reading found files (止める条件 5): consult")
        step[0] = "summary"
        try:
            doc = PL().runs_summary(runs_root(t6), att, g, dec["kind"] if dec else None, gpu_names_of(t6, att),
                                    bool(cap_files(t6)))
        except IN().StopAndAsk as e:
            raise hidden(t6, "analyze: the runs' summary", e) from None
    except Exception as e:  # noqa: BLE001
        refusal_item(t6, "analyze", step[0], f"{type(e).__name__}: {e}")
        raise
    folder = new_folder(sub(t6, "analysis"))
    runs_json = folder / "runs.json"
    TC().drive_write(runs_json, C.json_text(doc), create=True)
    say(f"図Cの解析：開始（analysis/{folder.name}）")
    rec, flag = run_twice(t6, ANALYSIS_PY, ["analyze", "--root", str(root), "--gate", str(gate / "out"), "--runs",
                                            str(runs_json)], folder, sess, "analysis")
    rec["runs_sha256"] = C.sha256_file(runs_json)
    rec["time"] = t
    TC().drive_write(folder / "run_record.json", C.json_text(rec), create=True)
    if flag:
        write_flag(t6, flag, "the first run's exit code is not 0" if flag.endswith("_failed") else
                   "the second run differs from the first or did not end with 0", folder=f"analysis/{folder.name}")
        say(f"図Cの解析：{'失敗' if flag.endswith('_failed') else '2回の走らせが同じでない'}（analysis/{folder.name}/"
            "run_record.json）")
        return 1
    say(f"written: analysis/{folder.name}/runs.json sha256 {rec['runs_sha256']}",
        f"written: analysis/{folder.name}/out/manifest.json sha256 {rec['manifest_sha256']}",
        f"図Cの解析：完了、2回の走らせは同じ（analysis/{folder.name}/）")
    return 0


# ----------------------------------------------------------------------------- drivecheck and finish-check (2.11)

def supervisor_boot(t6, pid):
    return (read_json_or_none(drive_pdir(t6, pid) / "supervisor.json") or {}).get("boot_id")


def run_files(t6, rid):
    """{file: (sha256, writer boot id)} of a trial: the last row of each file over its supervisors' copies of the
    local mirror_log.jsonl (in the order of the processes), kept when that row is ok."""
    folder = runs_root(t6) / rid / "supervisor"
    last = {}
    for p in sorted(folder.glob("mirror_log_*.jsonl")) if folder.is_dir() else []:
        pid = p.stem[len("mirror_log_"):]
        boot = supervisor_boot(t6, pid)
        for row in C.read_jsonl(p):
            last[row.get("file")] = (row, boot)
    return {f: (row.get("sha256"), boot) for f, (row, boot) in sorted(last.items()) if row.get("result") == "ok"}


def drivecheck_targets(root, t6):
    """(a) each counted trial's files, (b) the existing gate's and analyses' out/manifest.json and outputs and the
    passed GPU tests' manifest.json and files, (c) the gate's inputs' copies: [{part, unit, file, want,
    writer_boot_id}]."""
    out = []
    gate = existing_gate(t6)
    dec = current_decision(t6)
    if gate is not None and gate_action(gate) != "do_not_run" and dec is not None:
        g = gate_doc(gate)
        att = attempts_light(t6, g, dec["kind"])
        for name, t in counted_trials_light(att):
            for f, (sha, boot) in run_files(t6, t["run_id"]).items():
                out.append(dict(part="run", unit=name, file=f"runs/{t['run_id']}/{f}", want=sha, writer_boot_id=boot))
    folders = ([gate] if gate is not None else []) + [f for f in analysis_folders(t6) if analysis_exists(f)]
    for folder in folders:
        rr = C.read_json(folder / "run_record.json")
        unit = rel(t6, folder)
        out.append(dict(part=unit.split("/")[0], unit=unit, file=f"{unit}/out/manifest.json",
                        want=rr["manifest_sha256"], writer_boot_id=rr.get("boot_id")))
        man = C.read_json(folder / "out" / "manifest.json")
        for n, sha in sorted(man["outputs"].items()):
            out.append(dict(part=unit.split("/")[0], unit=unit, file=f"{unit}/out/{n}", want=sha,
                            writer_boot_id=rr.get("boot_id")))
        if folder == gate:
            for c in (rr.get("inputs_copy") or {}).get("files") or []:
                out.append(dict(part="inputs", unit=rr["inputs_copy"]["folder"],
                                file=f"{rr['inputs_copy']['folder']}/{c['path']}", want=c["want"],
                                writer_boot_id=rr.get("boot_id")))
    for folder, rr in gputest_records(t6):
        if rr is None or rr.get("passed") is not True:
            continue
        unit = rel(t6, folder)
        inner = f"{unit}/{rr['out']}"
        out.append(dict(part="gputest", unit=unit, file=f"{inner}/manifest.json", want=rr["manifest_sha256"],
                        writer_boot_id=rr.get("boot_id")))
        for n, sha in sorted((rr.get("manifest_files") or {}).items()):
            out.append(dict(part="gputest", unit=unit, file=f"{inner}/{n}", want=sha, writer_boot_id=rr.get("boot_id")))
    return out


def attempts_light(t6, gate, kind):
    """attempts without the seed-1 rows (drivecheck and the W&B tool need only the statuses), and without
    todo6_plan: the run order of gate.json's action and n."""
    order = []
    for s in range(1, gate["n"] + 2):
        order.append(f"l3_adapt_s{s}")
        if gate["action"] == "run_both":
            order.append(f"l3_ramp_s{s}")
    out = {}
    for name in order:
        trials = []
        for k, rid in trial_folders(t6, name, kind):
            led = read_json_or_none(TC().ledger_path(runs_root(t6), rid)) or {}
            trials.append(dict(attempt=k, status=led.get("status"), run_id=rid))
        if trials:
            out[name] = trials
    return out


FINISHED = ("reached", "unreached", "diverged", "estimate_failed", "stopped_at_cap")


def counted_trials_light(att):
    return [(name, trials[-1]) for name, trials in att.items() if trials and trials[-1]["status"] in FINISHED]


def drivecheck(root, t6):
    """Copied from todo5_run.py and changed (the request's sec. 2.11): the files of drivecheck_targets read back from
    Drive; one written from this machine's boot id is listed as not checkable here. The screen gets each unit's name
    and 全部合う, 合わない or ここでは確かめられないものがある; the names and counts go into the record only."""
    TC().require_drive()
    current_session(t6)
    here = C.boot_id()
    if here is None:
        raise C.Refused("this machine's boot id cannot be read: no file can be told apart from this VM's")
    t0 = time.time()
    files = []
    for f in drivecheck_targets(root, t6):
        if f["writer_boot_id"] is None:
            raise C.Refused(f"{f['unit']}: the writer's boot id cannot be read")
        if f["writer_boot_id"] == here:
            files.append(dict(f, result="not_checkable_here"))
            continue
        path = Path(t6) / f["file"]
        if not path.is_file():
            files.append(dict(f, result="missing"))
            continue
        sha = C.sha256_file(path)
        files.append(dict(f, result="match" if sha == f["want"] else "mismatch", have=sha))
    counts = {k: sum(1 for f in files if f["result"] == k) for k in ("match", "mismatch", "missing",
                                                                      "not_checkable_here")}
    units = {}
    for f in files:
        u = units.setdefault(f["unit"], dict(part=f["part"], results=set()))
        u["results"].add(f["result"])
    verdicts = {}
    for unit, u in units.items():
        r = u["results"]
        verdicts[unit] = "not_checkable_here" if "not_checkable_here" in r else (
            "match" if r == {"match"} else "mismatch")
    folder = new_record_folder(t6, "drivecheck")
    rec = dict(record_id=folder.name, role="drivecheck", experiment=EXPERIMENT, group=GROUP, status="complete",
               started_at=C.iso(), at=C.iso(), runtime_id=C.runtime_id(), boot_id=here, test_mode=C.test_mode(),
               commit=TC().commit(), counts=counts, n_files=len(files), units=verdicts,
               not_checkable=[f["file"] for f in files if f["result"] == "not_checkable_here"],
               not_checkable_reason="written from this machine's boot id",
               checked_all_match=bool(files) and all(f["result"] == "match" for f in files),
               every_file_checked=counts["not_checkable_here"] == 0, seconds=time.time() - t0, files=files)
    TC().drive_write(folder / "record.json", C.json_text(rec), create=True)
    shown = dict(match="全部合う", mismatch="合わない", not_checkable_here="ここでは確かめられないものがある")
    for unit in sorted(verdicts):
        say(f"drivecheck: {unit}: {shown[verdicts[unit]]}")
    say(f"drivecheck: {'全部合う' if rec['checked_all_match'] else '合わないものがある'}（setup/{folder.name}/record.json）")
    return 0 if rec["checked_all_match"] else 1


def finish_check(t6):
    """Copied from todo5_run.py and changed: no todo6 process here; each local supervisor record and ledger closed and
    its Drive copy the same (the W&B fields left out); the local mirror_log.jsonl of the runs that ran here with an ok
    last row for each file (todo4_run.finish_check). The screen names the runs, never their files."""
    why, notes = [], []
    here = processes_here()
    if here:
        why.append(f"todo6 processes still run here: {here}")
    root = C.supervisor_root()
    names = set()
    for pdir in sorted(root.glob("todo6_process_*")) if root.is_dir() else []:
        pid = pdir.name[len("todo6_process_"):]
        for name in ("process.json", "supervisor.json"):
            local = read_json_or_none(pdir / name)
            if local is None:
                continue
            if name == "supervisor.json" and local.get("status") == "running":
                why.append(f"process {pid}: its supervisor record is still running")
            dst = read_json_or_none(drive_pdir(t6, pid) / name)
            if dst is None or not same_but_wandb(local, dst):
                why.append(f"process {pid}: Drive's {name} is not the local one, W&B fields left out (watch copies it "
                           "again)")
        spec = read_json_or_none(pdir / "process.json") or {}
        if spec.get("run_id"):
            names.add(spec["run_id"])
    for rid in sorted(names):
        led = read_json_or_none(local_ledger(rid))
        if led is not None:
            if led.get("status") == "running":
                why.append(f"{name_of(rid)}: its ledger is still running")
            dst = read_json_or_none(TC().ledger_path(runs_root(t6), rid))
            if dst is None or not same_but_wandb(led, dst):
                why.append(f"{name_of(rid)}: Drive's ledger is not the local one, W&B fields left out")
        log = local_runs_root() / rid / "mirror_log.jsonl"
        if log.is_file():
            last = {}
            for row in C.read_jsonl(log):
                last[row.get("file")] = row
            if any(row.get("result") != "ok" for row in last.values()):
                why.append(f"{name_of(rid)}: a file's last copy to Drive is not ok (合わない)")
    rid = C.runtime_id()
    for s in TC().open_sessions(t6):
        if rid is not None and s.get("runtime_id") == rid:
            notes.append(f"this runtime's session {s['session_id']} is still open: close it with `session end` now, or "
                         "from the next runtime with `session end --from-other-runtime`")
    for n in notes:
        print(f"NOTE: {n}")
    if why:
        for w in why:
            print(f"NOT OK: {w}")
        return 1
    print("OK")
    return 0


# ----------------------------------------------------------------------------- command line

PROBE_SHOW = ("gpu_name", "gpu_kind", "gpu_memory_total_mib", "gpu_driver", "smi_cuda_version", "gpu_memory_used_mib",
              "gpu_processes", "python", "torch", "cuda", "cudnn", "triton", "numpy", "wandb", "cuda_available",
              "float32_matmul_precision", "cuda_matmul_allow_tf32", "mem_total_kib", "torchrun", "pip_freeze_sha256")


def probe_command():
    """todo1_run.probe_command with Figure C's kind and failures."""
    info = probe()
    for k in PROBE_SHOW:
        print(f"{k}: {info.get(k)}")
    if info.get("file"):
        print(f"written: {info['file']}")
    for f in info["failures"]:
        print(f"NOT MET {f}", file=sys.stderr)
    if info["failures"]:
        return 1
    print(f"all probe conditions hold: {info['gpu_name']} ({info['gpu_kind']})")
    return 0


def parse(argv):
    """Copied from todo5_run.py and changed (todo6's commands)."""
    r1 = R1()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("session")
    ss = s.add_subparsers(dest="what", required=True)
    b = ss.add_parser("begin")
    b.add_argument("--units", required=True, type=r1.units_arg)
    b.add_argument("--read-at", required=True, type=r1.read_at_arg)
    u = ss.add_parser("units")
    u.add_argument("--units", required=True, type=r1.units_arg)
    q = ss.add_parser("purchase")
    q.add_argument("--units-added", required=True, type=r1.units_arg)
    e = ss.add_parser("end")
    e.add_argument("--units", required=True, type=r1.units_arg)
    e.add_argument("--session")
    e.add_argument("--from-other-runtime", action="store_true")
    subs = [b, u, q, e]
    for name in ("probe", "next", "gate", "analyze", "drivecheck", "finish-check"):
        subs.append(sp.add_parser(name))
    p = sp.add_parser("setup")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--a100-unavailable")
    subs.append(p)
    g = sp.add_parser("gpu-kind")
    gs = g.add_subparsers(dest="what", required=True)
    gc = gs.add_parser("change")
    gc.add_argument("--to", required=True, choices=GPU_KINDS)
    gc.add_argument("--note", required=True)
    subs.append(gc)
    p = sp.add_parser("gputest")
    p.add_argument("test", choices=TESTS)
    subs.append(p)
    p = sp.add_parser("start")
    p.add_argument("name")
    subs.append(p)
    p = sp.add_parser("watch")
    p.add_argument("--run")
    subs.append(p)
    for name in ("stop", "classify"):
        p = sp.add_parser(name)
        p.add_argument("--run", required=True)
        subs.append(p)
    p = sp.add_parser("release")
    p.add_argument("name")
    p.add_argument("--note", required=True)
    subs.append(p)
    p = sp.add_parser("resolve")
    p.add_argument("flag")
    p.add_argument("--note", required=True)
    subs.append(p)
    sv = sp.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for p in subs:
        p.add_argument("--root")
        p.add_argument("--drive")
    return ap.parse_args(argv)


def note_exception(t6, args, e):
    where = getattr(args, "cmd", "?") + (f" {args.what}" if getattr(args, "what", None) else "")
    kept = False
    try:
        kept = session_item(t6, dict(item=where, at=C.iso(), exception=f"{type(e).__name__}: {e}",
                                     traceback=traceback.format_exc()[-3000:]))
    except Exception:  # noqa: BLE001 - the screen line is still printed
        kept = False
    name = getattr(e, "filename", None)
    shown = f"{type(e).__name__}" + (f" ({Path(name).name})" if name and not re.match(r"step[0-9]", Path(name).name)
                                     else "")
    print(f"ERROR: {shown}; " + (ITEMS_NOTE if kept else "no open session of this runtime holds the text"),
          file=sys.stderr)


def main(argv=None):
    """Copied from todo5_run.py and changed (todo6's commands)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse(argv)
    if args.cmd == "supervise":
        return Supervisor(args.process).run()
    root = Path(args.root) if getattr(args, "root", None) else default_root()
    t6 = Path(args.drive) if getattr(args, "drive", None) else root / "todo6"
    try:
        if args.cmd == "probe":
            return probe_command()
        if args.cmd == "session":
            TC().require_drive()
            if args.what == "begin":
                s = session_begin(root, t6, args.units, args.read_at)
                say(f"session {s['session_id']} opened; runtime id {s['runtime_id']}, boot id {s['boot_id']}, "
                    f"{s['runtime_kind']}", drive_line(s["drive_at_begin"]))
            elif args.what == "units":
                s = session_add(t6, "units", args.units)
                say(f"session {s['session_id']}: units reading written")
            elif args.what == "purchase":
                s = session_purchase(t6, args.units_added)
                say(f"session {s['session_id']}: purchase written")
            else:
                if bool(args.session) != args.from_other_runtime:
                    raise C.ToolError("--session and --from-other-runtime go together")
                s = session_end(t6, args.units, args.session, args.from_other_runtime)
                say(f"session {s['session_id']} closed")
            return 0
        if args.cmd == "setup":
            rec = setup_cpu(root, t6) if args.cpu else setup_gpu(root, t6, args.a100_unavailable)
            say(f"setup {rec['role']}: {'合格' if rec['status'] == 'complete' else '不合格'}"
                f"（setup/{rec['record_id']}/record.json）")
            if rec.get("error"):
                say(f"理由: {rec['error']}")
            if rec.get("probe"):
                say(f"GPU {rec['probe'].get('gpu_name')}, torch {rec['probe'].get('torch')}")
            if rec.get("versions"):
                say("versions: " + ", ".join(f"{k} {rec['versions'].get(k)}" for k in ("numpy", "matplotlib", "torch")))
            return 0 if rec["status"] == "complete" else 1
        if args.cmd == "gpu-kind":
            return gpu_kind_change(t6, args.to, args.note)
        if args.cmd == "next":
            return next_command(root, t6)
        if args.cmd == "gate":
            return gate_command(root, t6)
        if args.cmd == "gputest":
            return gputest_command(root, t6, args.test)
        if args.cmd == "start":
            return start(args, root, t6)
        if args.cmd == "watch":
            try:
                return watch(t6, args.run)
            except KeyboardInterrupt:
                say("the display stopped; the process goes on")
                return 0
        if args.cmd == "stop":
            return stop_request(t6, args.run)
        if args.cmd == "classify":
            TC().require_drive()
            kind, status = classify(t6, args.run)
            say(f"{args.run}: classified {kind}; the trial is {status}")
            return 0
        if args.cmd == "release":
            TC().require_drive()
            return release(t6, args.name, args.note)
        if args.cmd == "resolve":
            TC().require_drive()
            return resolve(t6, args.flag, args.note)
        if args.cmd == "analyze":
            return analyze_command(root, t6)
        if args.cmd == "drivecheck":
            return drivecheck(root, t6)
        if args.cmd == "finish-check":
            TC().require_drive()
            return finish_check(t6)
    except C.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except C.ToolError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, StopIteration) as e:
        note_exception(t6, args, e)
        return 1
    except Exception as e:  # noqa: BLE001 - the rules' StopAndAsk and the like: the type only on the screen
        note_exception(t6, args, e)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
