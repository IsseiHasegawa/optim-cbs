"""exp07 TODO5 on Colab (todo/todo5.md, approved 2026-12-26 06:34 EST): the sessions, the preparation, the next step,
Figure A's analysis, the first GPU check, Figure B's estimate processes under a supervisor, Figure B's analysis and
their checks (the part 15b request of 2026-12-26, sec. 2). Standard library only: todo5_items (which loads torch
through train_exp07, without CUDA) is loaded late, by next, figa, first-check, start, figb, session begin --appendix
and the cost checks only; torch uses the GPU only in the processes this tool starts.

    python -u todo5_run.py probe
    python -u todo5_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces> [--appendix]
    python -u todo5_run.py session units --units <left>
    python -u todo5_run.py session purchase --units-added <units>
    python -u todo5_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo5_run.py setup [--cpu]
    python -u todo5_run.py next
    python -u todo5_run.py figa --units-now <left>
    python -u todo5_run.py first-check --units-now <left>
    python -u todo5_run.py start <run_id or l<line>_b<batch>_s<seed>> --units-now <left>
    python -u todo5_run.py watch [--process <id>]
    python -u todo5_run.py stop --process <id>
    python -u todo5_run.py classify --process <id>
    python -u todo5_run.py figb --scope <line3|all> --units-now <left>
    python -u todo5_run.py drivecheck
    python -u todo5_run.py finish-check
    python -u todo5_run.py resolve <flag file name> --note <the user's words>
    (each takes --root <dir>, default /content/drive/MyDrive/optim-cbs/exp07, and --drive <dir>, default <root>/todo5)

Production's folder <root>/todo4 is only read. Under <todo5>: sessions/, setup/<role>_<UTC>/record.json (role a100,
cpu, drivecheck), cost/<UTC>.json, first_check/<UTC>/, processes/<process_id>/ (plan.json, F16's process records
process_record_a<k>.json, excluded.json of an appendix run, and the copies of the supervisor's files: process.json,
supervisor.json, the child's stdout and stderr), estimates/<run_id>/ (F16's outputs), figA/<UTC>/ and figB/<UTC>/
(out/ and, outside it, run_record.json, the children's stdout and stderr and compare_line3.json), consult/<UTC>_<kind>.json
and check/. A name is never written over: the only files written again are F16's own points without .sha256.json,
the session files, the open supervisor records, a flag's resolved_at and note (resolve) and the W&B fields
(todo5_upload_wandb.py). The supervisor's process.json and supervisor.json live in /content/exp07_supervisor/
todo5_process_<id>/ and are copied to processes/<id>/; every other record is written on Drive directly.

The screen never shows an estimate value, an analysis value or a number made from the cost table (estimates, the unit
rate, the session preparation, the remaining estimate, the totals): it shows states, times, seconds, GPU memory, point
counts, file names, passed or not and the first check's relative differences. The cost checks' numbers go into the
session's items and cost/<UTC>.json only; the children's stdout and stderr go into files. An exception from reading
the cost table or the records shows only its type (and the cost table's key names it names) on the screen; its text
goes into the session's items.

next lists the order of todo5 (図Bの推定 4, 図Aの解析 8, 図Bの解析 8): figa; first-check; the required runs (1) line 3
262,144 seed 2, (2) line 3 65,536 seed 2, (3) line 2 262,144 seed 2, (4) line 1 262,144 seed 2, (5) the seed 1 runs of
lines 3, 2, 1 at 262,144 (todo5_items.required_runs); figb --scope line3 after (1) and (2) (optional); figb --scope
all after (1) to (5); the appendix runs (todo5_items.appendix_runs, in an appendix session); W&B, drivecheck and the
summary on a CPU runtime. A run is done when each of its checkpoints (todo5_items.run_checkpoints) has a
.sha256.json under estimates/ whose files are there with their SHA-256 (an estimate or a non-finite-weights record);
next, figb's timing and the cost checks use this alone. It prints the next estimate, the analyses and steps allowed
now, the cost check's verdict and the unresolved consult flags.

The cost checks (2.8): the required side is production's units used (todo1_common.used_so_far over <root>/todo4/
sessions/) + todo5's units used (its sessions that are not appendix ones) + the sum over the Figure B rows not done of
max(0, the row's figB_estimates - its actual), ok when at most 340. A row's actual: the todo5 sessions' readings cut as
todo4_rules.group_units cuts them, at each estimate_start reading, an interval ending at the next estimate_start,
first_check_start or analysis_start reading, else the session's end reading, else its last reading, with the purchases
inside; an estimate_start interval goes to its row (main_262144 or line3_65536_seed2), the other two to none. No
session preparation on the required side. The appendix side: the appendix sessions' units used + (the appendix
checkpoints not done) x (the mean seconds of an estimated point over the process records in processes/, the first
check left out) x (unit_rate_per_hour / 3600) + (session_prep.units_per_session, at session begin --appendix only), ok
when at most 50; without a point for the mean it is undetermined and the appendix does not start. Each check reads
Drive's storageQuota usage too and writes everything, with the process id or output folder it is for, to
cost/<UTC>.json and the session's items.

figa (2.5), first-check (2.6), start (2.7) and figb (2.9) check before they start; a refusal from the session on is
written into the session's items. Each first adds a units reading with --units-now (kept when a later check refuses)
and, once it starts, an analysis_start, first_check_start or estimate_start reading with the same units and time.
start runs one run's checkpoints in one estimate process: a detached supervisor runs todo5_estimate.py estimate; the
child's end decides: exit code 0 and its record complete closes the process complete; F16's SHA-256 mismatch writes
checkpoint_sha_mismatch (no retry, and the run stays stopped); a stop request closes it stopped_by_user; any other end
runs the same plan once more as the process's second child, only when the first child failed and its failed
checkpoint (the failed row, else the first plan point not done) failed in no other process of the run, else
estimate_failed_twice. A supervisor gone without closing is closed by classify (exp07_common.classify_ledger):
interrupted (the next start goes on), stopped_by_user, or tool_error with supervisor_lost.

Imported unchanged from todo1_run.py: probe, probe_command, units_arg, read_at_arg, gpu_state, Sampler, Syncer,
probe_seqs_file, torch_python, run_cmd. From todo2_run.py (through todo4_run.py): per_hour. From todo3_run.py:
setup_data, without_wandb, same_but_wandb. From todo4_run.py: drive_quota, quota_reading, input_files and
processes_here (production's processes). Copied from todo4_run.py and changed in their names (exp07-todo4 ->
exp07-todo5, todo4/ -> todo5/, todo4_run -> todo5_run) and as noted in each docstring: current_session,
session_begin, session_add, session_purchase, session_end, refusal_item, processes_here, setup, this_setup,
start, start_checks, launch, Supervisor (one estimate process instead of a group process), watch, stop_request,
classify, drivecheck, finish_check, parse and main. Copied from todo4_rules.py and changed: group_units (row_units).
"""
import argparse
import json
import math
import os
import re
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
    """Imported unchanged from todo4_run.py's way (one module per alias, shared with the tests)."""
    if alias in sys.modules:
        return sys.modules[alias]
    import importlib.util
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R1 = _load("todo1_run", "exp07_todo1_run_tool")  # the aliases the earlier tests use, so all share one module
R3 = _load("todo3_run", "exp07_todo3_run_tool")
M4 = _load("todo4_run", "exp07_todo4_run_tool")
TC = R1.TC
C = TC.C
I4 = M4.I4
FP = R1.FP


def items5():
    """todo5_items, loaded late (the request's sec. 1: it loads torch through train_exp07; CUDA is not used)."""
    return _load("todo5_items", "exp07_todo5_items")


THIS = Path(__file__).resolve()
ESTIMATE_PY = HERE / "todo5_estimate.py"
FIGB_ESTIMATE_PY = HERE / "figb_estimate.py"
FIGA_PY = HERE / "todo5_figa.py"
FIGB_PY = HERE / "todo5_figb.py"
GROUP = "exp07-todo5"
EXPERIMENT = "exp07"
EXIT_REFUSED = 3
LIMIT_REQUIRED = I4.UNITS_LIMIT  # todo5 図Bの推定 6: production and todo5 together, 340
LIMIT_APPENDIX = Decimal("50")  # todo5 図Bの推定 6: the appendix runs' own limit
DRIVE_LIMIT_BYTES = I4.DRIVE_LIMIT_BYTES
PROBE_MBS = 8  # todo5 図Bの推定 2: microbatches of 8 sequences
ROW_MAIN, ROW_LINE3, ROW_APPENDIX = "main_262144", "line3_65536_seed2", "appendix"
CUT_KINDS = ("estimate_start", "first_check_start", "analysis_start")
FLAG_KINDS = ("figa_failed", "figa_not_reproducible", "first_check_failed", "checkpoint_excluded",
              "checkpoint_sha_mismatch", "estimate_failed_twice", "figb_failed", "figb_not_reproducible",
              "figb_line3_differs", "supervisor_lost")
SHA_MISMATCH_TEXT = "SHA-256 is not the plan's ckpt_sha256"  # todo5_estimate.do_row's ValueError (止める条件 2)
DONE_STATUSES = ("estimated", "skipped_done", "nonfinite_weights")
CLOSINGS = ("complete", "stopped_by_user", "consult", "interrupted", "tool_error")
COST_FORMAT = "exp07-todo5-cost-1"
SUP_FORMAT = "exp07-todo5-supervisor-1"
RUN_RECORD_FORMAT = "exp07-todo5-analysis-run-1"
FIRST_FORMAT = "exp07-todo5-first-check-record-1"
SCOPES = ("line3", "all")
ITEMS_NOTE = "the text is in the session's items"
COST_KEYS = ("schema", "groups", "aux", "aux_always", "figB_estimates", "session_prep",
             "outside_sessions_units_per_session", "unit_rate_per_hour", "units_per_session", "expected_sessions",
             "hours_per_session_assumed", "runs", "units", "name", "line", "batch", "variant")
LABEL = re.compile(r"l([0-9])_b([0-9]+)_s([0-9]+)")
_LOAD = re.compile(r'_load\("([A-Za-z0-9_]+)"')

probe_command = R1.probe_command
units_arg, read_at_arg = R1.units_arg, R1.read_at_arg
gpu_state = R1.gpu_state
Sampler, Syncer = R1.Sampler, R1.Syncer
per_hour = M4.per_hour
setup_data = R3.setup_data  # stage 2's and stage 3's data steps; the tests replace it
without_wandb, same_but_wandb = R3.without_wandb, R3.same_but_wandb


def probe():
    """todo1_run.probe, unchanged (here so that the tests can replace it in this module)."""
    return R1.probe()


# ----------------------------------------------------------------------------- paths and names

def default_root():
    """MyDrive/optim-cbs/exp07: production's todo4/ is under it, todo5's folder is <root>/todo5."""
    return TC.exp07_drive()


def todo4_of(root):
    return Path(root) / "todo4"


def setup_root(t5):
    return Path(t5) / "setup"


def cost_root(t5):
    return Path(t5) / "cost"


def first_root(t5):
    return Path(t5) / "first_check"


def processes_root(t5):
    return Path(t5) / "processes"


def estimates_root(t5):
    return Path(t5) / "estimates"


def figa_root(t5):
    return Path(t5) / "figA"


def figb_root(t5):
    return Path(t5) / "figB"


def consult_root(t5):
    return Path(t5) / "consult"


def check_root(t5):
    return Path(t5) / "check"


def local_pdir(pid):
    return C.supervisor_root() / f"todo5_process_{pid}"


def current_file():
    return C.tmp_dir() / "todo5_current_process"


def new_name(parent, prefix="", suffix=""):
    """<prefix><UTC>[_k]<suffix>, a name not in parent (todo5 図Bの推定 8: names carry the time, none written over)."""
    stamp = C.compact()
    name, k = f"{prefix}{stamp}{suffix}", 1
    while (Path(parent) / name).exists():
        k += 1
        name = f"{prefix}{stamp}_{k}{suffix}"
    return name


def new_folder(parent, prefix=""):
    while True:
        p = Path(parent) / new_name(parent, prefix)
        try:
            p.mkdir(parents=True, exist_ok=False)
            return p
        except FileExistsError:
            continue


def rel(t5, path):
    return Path(path).relative_to(Path(t5)).as_posix()


def label(row):
    return f"l{row['line']}_b{row['batch']}_s{row['seed']}"


def row_name(row):
    """The Figure B row of a run: required (2) is line3_65536_seed2, the other required runs main_262144, the appendix
    runs appendix (the request's sec. 2.7)."""
    if row["role"] == "appendix":
        return ROW_APPENDIX
    return ROW_LINE3 if (row["line"], row["batch"], row["seed"]) == (3, 65536, 2) else ROW_MAIN


def say(*lines):
    for x in lines:
        print(x, flush=True)


def read_json_or_none(path):
    try:
        return C.read_json(path)
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- sessions (todo4_run's)

def current_session(t5):
    """Copied from todo4_run.py (the command's name)."""
    rid = C.runtime_id()
    mine = [s for s in TC.open_sessions(t5) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open todo5 session of this runtime ({rid}); run `todo5_run.py session begin` first "
                          f"(open sessions: {[s['session_id'] for s in TC.open_sessions(t5)]})")
    return mine[0]


def runtime_kind(gpu_name):
    """The request's sec. 2.2: A100 or CPU, from the GPU's name."""
    return "A100" if C.gpu_kind(gpu_name) == "a100" else "CPU"


def session_begin(root, t5, units, read_at, appendix=False):
    """Copied from todo4_run.py and changed (the request's sec. 2.2): refused while a todo5 or a production session is
    open; an appendix session is opened only when the appendix side of the cost check is ok (with one session's
    preparation); the session records appendix and runtime_kind."""
    still = TC.open_sessions(t5)
    if still:
        raise C.ToolError(f"todo5 sessions still open: {[s['session_id'] for s in still]}; close them first (session "
                          "end, or end --from-other-runtime for a lost runtime)")
    prod = TC.open_sessions(todo4_of(root))
    if prod:
        raise C.Refused(f"production (todo4) sessions are open: {[s['session_id'] for s in prod]}; todo5 runs after "
                        "production (todo5 図Bの推定 4)")
    first_items = []
    if appendix:
        st = State(root, t5)
        rec, name = cost_check(st, "session begin --appendix", sides=("appendix",), prep=True, in_session=False,
                               drive_gate=False)
        first_items.append(dict(item="session begin --appendix", at=C.iso(), cost_record=name, cost=rec))
        if not rec["passed"]:
            raise C.Refused(f"the appendix side of the cost check is not ok ({name}); the appendix session is not "
                            "opened (todo5 図Bの推定 6)")
    made = C.runtime_id() is None
    rid = C.runtime_id(create=True)
    sid, k = C.compact(), 1
    while TC.session_path(t5, sid).exists():
        k += 1
        sid = f"{C.compact()}_{k}"
    state = gpu_state()
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=C.boot_id(), test_mode=C.test_mode(),
                opened_at=C.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                gpu_name=state.get("gpu_name"), gpu_kind=C.gpu_kind(state.get("gpu_name")),
                runtime_kind=runtime_kind(state.get("gpu_name")), appendix=bool(appendix),
                readings=[TC.reading("start", units, read_at=read_at)], purchases=[], items=first_items,
                closed=False)
    TC.drive_write(TC.session_path(t5, sid), C.json_text(sess), create=True)
    return sess


def session_add(t5, kind, units, **extra):
    """Copied from todo4_run.py."""
    sess = current_session(t5)
    sess["readings"].append(TC.reading(kind, units, **extra))
    TC.save_session(t5, sess)
    return sess


def session_purchase(t5, added):
    """Copied from todo4_run.py."""
    sess = current_session(t5)
    sess["purchases"].append(dict(units_added=added, at=C.iso(), epoch=time.time()))
    TC.save_session(t5, sess)
    return sess


def session_end(t5, units, sid=None, other=False):
    """Copied from todo4_run.py."""
    if not other:
        sess = current_session(t5)
        sess["readings"].append(TC.reading("end", units))
        sess.update(closed=True, closed_at=C.iso(), connected_s=time.time() - sess["opened_epoch"])
        sess["per_hour"] = dict(per_hour(sess), gpu_kind=sess.get("gpu_kind"), gpu_name=sess.get("gpu_name"))
        TC.save_session(t5, sess)
        return sess
    path = TC.session_path(t5, sid)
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
    TC.save_session(t5, sess)
    return sess


def session_item(t5, entry):
    """An entry in this runtime's open session's items; False when there is none."""
    try:
        sess = current_session(t5)
    except C.ToolError:
        return False
    sess.setdefault("items", []).append(entry)
    TC.save_session(t5, sess)
    return True


def refusal_item(t5, item, step, reason, **extra):
    """Copied from todo4_run.py: a refused command written into this runtime's open session."""
    session_item(t5, dict(item=item, at=C.iso(), refused=step, reason=reason, **extra))


def keys_in(text):
    return [k for k in COST_KEYS if re.search(rf"(?<![A-Za-z_]){re.escape(k)}(?![A-Za-z_])", text)]


def hidden(t5, what, e):
    """The request's sec. 1: an exception from reading the cost table or the records: its text into the session's items,
    a ToolError with its type (and the cost table's key names its text names) for the screen."""
    session_item(t5, dict(item=what, at=C.iso(), exception=f"{type(e).__name__}: {e}",
                          traceback=traceback.format_exc()[-3000:]))
    keys = keys_in(str(e))
    return C.ToolError(f"{what}: {type(e).__name__}" + (f" (keys: {', '.join(keys)})" if keys else "")
                       + f"; {ITEMS_NOTE}")


# ----------------------------------------------------------------------------- consult flags (2.11)

def flags(t5):
    folder = consult_root(t5)
    out = []
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        out.append((p, C.read_json(p)))
    return out


def unresolved(t5):
    return [(p, f) for p, f in flags(t5) if not f.get("resolved_at")]


def write_flag(t5, kind, reason, *, run_id=None, process_id=None, **extra):
    """consult/<UTC>_<kind>.json: kind, time, the run or process and the reason (no value)."""
    if kind not in FLAG_KINDS:
        raise C.ToolError(f"{kind} is not a consult flag kind")
    folder = consult_root(t5)
    name = new_name(folder, suffix=f"_{kind}.json")
    obj = dict(kind=kind, at=C.iso(), run_id=run_id, process_id=process_id, reason=reason,
               runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode(), **extra)
    TC.drive_write(folder / name, C.json_text(obj), create=True)
    say(f"相談の印：{name}")
    return name


def resolve(t5, name, note):
    """2.11: resolved_at and the user's words added to the flag; nothing else changes and no file is removed."""
    if not note or not note.strip():
        raise C.Refused("resolve needs --note with the user's words")
    path = consult_root(t5) / (name if name.endswith(".json") else name + ".json")
    if not path.is_file():
        raise C.ToolError(f"{path.name} is not a consult flag of {consult_root(t5)}")
    flag = C.read_json(path)
    if flag.get("resolved_at"):
        raise C.ToolError(f"{path.name} was resolved at {flag['resolved_at']}; it is not changed")
    TC.drive_write(path, C.json_text(dict(flag, resolved_at=C.iso(), note=note)))
    say(f"resolved: {path.name}")
    if flag.get("kind") == "checkpoint_sha_mismatch":
        say(f"{flag.get('run_id')}: the run stays stopped after this flag (2.7); a new request decides what follows")
    return 0


def sha_mismatch_runs(t5):
    """Runs with a checkpoint_sha_mismatch flag, resolved or not: next and start stay stopped at them (2.7)."""
    return {f.get("run_id") for _, f in flags(t5) if f.get("kind") == "checkpoint_sha_mismatch"}


# ----------------------------------------------------------------------------- the files that say a point is done

_SHA_CACHE = {}
SHA_CACHE_ON = True  # drivecheck and the summary turn it off: they read every file again


def _cache_path():
    return C.tmp_dir() / "todo5_sha_cache.json"


def file_sha(path):
    """A file's SHA-256, kept for this runtime by (path, size, mtime) in /content/exp07_tmp so that next, start and the
    cost checks do not read every estimate again (drivecheck never uses it)."""
    p = Path(path)
    if not SHA_CACHE_ON:
        return C.sha256_file(p)
    st = p.stat()
    if not _SHA_CACHE and _cache_path().is_file():
        try:
            _SHA_CACHE.update(json.loads(_cache_path().read_text()))
        except (OSError, ValueError):
            pass
    hit = _SHA_CACHE.get(str(p))
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    sha = C.sha256_file(p)
    _SHA_CACHE[str(p)] = [st.st_size, st.st_mtime_ns, sha]
    try:
        C.write_checked(_cache_path(), json.dumps(_SHA_CACHE))
    except (OSError, C.ToolError):
        pass
    return sha


def point_state(prefix):
    """(kind, None), kind estimate or nonfinite_weights, when <prefix>.sha256.json is there and each file it names is
    there with its SHA-256 (todo5_figb.check_sha_file's rule, standard library); else (None, the reason)."""
    prefix = Path(prefix)
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    if not sha_file.is_file():
        return None, "no .sha256.json"
    try:
        shas = json.loads(sha_file.read_text())
    except (OSError, ValueError) as e:
        return None, f"{sha_file.name} cannot be read ({type(e).__name__})"
    if not isinstance(shas, dict) or not shas:
        return None, f"{sha_file.name} names no file"
    for name, sha in shas.items():
        f = prefix.parent / name
        if not f.is_file() or file_sha(f) != sha:
            return None, f"{name} is not there with the SHA-256 of {sha_file.name}"
    names = set(shas)
    if prefix.name + ".nonfinite.json" in names:
        return "nonfinite_weights", None
    if {prefix.name + ".json", prefix.name + ".pt"} <= names:
        return "estimate", None
    return None, f"{sha_file.name} names neither the estimate nor .nonfinite.json"


class State:
    """todo5's runs, their checkpoints and the files that say which points are done, read once per command."""

    def __init__(self, root, t5):
        self.root, self.t5 = Path(root), Path(t5)
        self.I5 = items5()
        self._groups = self._req = self._app = None
        self._ck, self._pt = {}, {}

    def groups(self):
        if self._groups is None:
            self._groups = self.I5.read_groups(self.root)
        return self._groups

    def required(self):
        if self._req is None:
            self._req = self.I5.required_runs(self.groups())
        return self._req

    def appendix(self):
        if self._app is None:
            self._app = self.I5.appendix_runs(self.groups())
        return self._app

    def runs(self):
        return self.required() + self.appendix()["rows"]

    def checkpoints(self, rid):
        if rid not in self._ck:
            self._ck[rid] = self.I5.run_checkpoints(self.I5.run_dir(self.root, rid))
        return self._ck[rid]

    def prefix(self, rid, step):
        return estimates_root(self.t5) / rid / f"step{step:07d}"

    def point(self, rid, step):
        key = (rid, step)
        if key not in self._pt:
            self._pt[key] = point_state(self.prefix(rid, step))[0]
        return self._pt[key]

    def not_done(self, rid):
        return [c["step"] for c in self.checkpoints(rid)["included"] if self.point(rid, c["step"]) is None]

    def done(self, rid):
        return all(self.point(rid, c["step"]) is not None for c in self.checkpoints(rid)["included"])

    def n_done(self, rid):
        return sum(1 for c in self.checkpoints(rid)["included"] if self.point(rid, c["step"]) is not None)

    def find_run(self, text):
        rows = self.runs()
        m = LABEL.fullmatch(text)
        if m:
            key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            hits = [r for r in rows if (r["line"], r["batch"], r["seed"]) == key]
        else:
            hits = [r for r in rows if r["run_id"] == text]
        if len(hits) != 1:
            raise C.Refused(f"{text}: not one of todo5's runs (required or appendix; l<line>_b<batch>_s<seed> or a "
                            "run id)")
        return hits[0]

    def next_estimate(self):
        """2.4: the first required run not done, then the first appendix run not done, or None."""
        for r in self.required():
            if not self.done(r["run_id"]):
                return r
        for r in self.appendix()["rows"]:
            if not self.done(r["run_id"]):
                return r
        return None

    def required_done(self, indexes):
        req = {r["index"]: r for r in self.required()}
        return all(self.done(req[i]["run_id"]) for i in indexes)


# ----------------------------------------------------------------------------- setup (2.3)

VERSIONS_PY = r'''
import json, sys
out = dict(python=sys.version.split()[0])
for name in ("numpy", "matplotlib", "torch"):
    try:
        out[name] = __import__(name).__version__
    except Exception as e:
        out[name] = None
        out[name + "_error"] = type(e).__name__
print(json.dumps(out, sort_keys=True))
'''


def versions_now():
    """numpy's, matplotlib's and torch's versions of this runtime's Python (setup --cpu, the run records)."""
    out, err = R1.run_cmd([sys.executable, "-c", VERSIONS_PY], env=TC.child_env(), timeout=900)
    if out is None:
        return dict(numpy=None, matplotlib=None, torch=None, error=err)
    return json.loads(out.strip().splitlines()[-1])


def repo_problems():
    """Check 1 of setup and start: outside the test mode the tools run from the Colab clone and its tree is clean, so
    the commit the records name is the code that ran."""
    if C.test_mode():
        return []
    out = []
    if TC.REPO.resolve() != TC.colab_repo().resolve():
        out.append(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    return out + TC.repo_problems()


def cost_spec():
    return M4.input_files()["cost_table"]


def cost_table(root):
    """The cost table production used (2.3 4): its SHA-256 todo4_items.INPUT_FILES's, todo4_items.read_cost_table, and
    unit_rate_per_hour finite and positive. Returns (table, the JSON, its SHA-256)."""
    spec = cost_spec()
    path = Path(root) / spec["path"]
    if not path.is_file():
        raise C.ToolError(f"{spec['path']} is not there")
    raw = path.read_bytes()
    sha = C.sha256_bytes(raw)
    if sha != spec["sha256"]:
        raise C.ToolError(f"{spec['path']}'s SHA-256 is not todo4_items.INPUT_FILES's (the table production used)")
    obj = json.loads(raw)
    table = I4.read_cost_table(obj)
    rate = obj.get("unit_rate_per_hour")
    if not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0):
        raise ValueError("cost table: unit_rate_per_hour is not a finite number > 0")
    return table, obj, sha


def production_summary(root):
    """2.3 5: the newest todo4/check/todo4_<UTC>.json by name, with all_passed true (only that key is read)."""
    folder = todo4_of(root) / "check"
    files = sorted((p for p in folder.glob("todo4_*.json")), key=lambda p: p.name) if folder.is_dir() else []
    if not files:
        raise C.ToolError("production's summary todo4/check/todo4_<UTC>.json is not there (todo5 図Bの推定 4)")
    p = files[-1]
    raw = p.read_bytes()
    try:
        passed = json.loads(raw).get("all_passed")
    except (ValueError, AttributeError) as e:
        raise C.ToolError(f"{p.name} cannot be read ({type(e).__name__})") from None
    if passed is not True:
        raise C.ToolError(f"{p.name}: all_passed is not true; todo5 starts only after production's summary passes")
    return dict(file=p.name, sha256=C.sha256_bytes(raw), all_passed=True)


def processes_here():
    """Copied from todo4_run.py: the todo5 processes of this runtime whose supervisor still lives."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("todo5_process_*/process.json")) if root.is_dir() else []:
        spec = read_json_or_none(p)
        if spec and spec.get("group") == GROUP and spec.get("status") != "ended" and \
                C.alive_here(spec.get("supervisor_pid"), "todo5_run"):
            out.append(spec["process_id"])
    return out


def setup(root, t5, cpu):
    """Copied from todo4_run.py and changed (the request's sec. 2.3): checks 1 to 7; any failure makes the record
    failed, and figa, first-check, start and figb are then refused in this runtime."""
    TC.require_drive()
    sess = current_session(t5)
    if processes_here():
        raise C.ToolError(f"todo5 processes still run here: {processes_here()}")
    role = "cpu" if cpu else "a100"
    folder = new_folder(setup_root(t5), prefix=f"{role}_")
    rec = dict(record_id=folder.name, role=role, experiment=EXPERIMENT, group=GROUP, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), commit=TC.commit(), steps=[], notes=[])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        bad = repo_problems()  # 1
        if bad:
            raise C.ToolError("; ".join(bad))
        rec["steps"].append("1 repository")
        if cpu:  # 2
            rec["versions"] = versions_now()
            if not rec["versions"].get("torch"):
                raise C.ToolError("torch cannot be imported on this runtime (Figure A's analysis loads train_exp07)")
        else:
            info = probe()
            rec["probe"] = {k: v for k, v in info.items() if k != "env"}
            if info["failures"]:
                raise C.ToolError("probe: " + "; ".join(info["failures"]))
            if info.get("gpu_kind") != "a100" or info.get("torch") != TC.EXPECT_TORCH:
                raise C.ToolError(f"the estimates run on an A100 with torch {TC.EXPECT_TORCH} (todo5 図Bの推定 2), not "
                                  f"{info.get('gpu_name')!r} with {info.get('torch')!r}")
        rec["steps"].append("2 runtime")
        if not cpu:  # 3
            setup_data(rec)
            local = R1.probe_seqs_file()
            shared = TC.data_drive() / "probe_seqs.json"
            if not shared.is_file() or shared.read_bytes() != Path(local).read_bytes():
                raise C.ToolError("probe_seqs.json made here is not Drive's")
            _, rname, rsha = FP.checked_file(TC.reserved_dir(), TC.reserved_json_local())
            rec.update(probe_seqs_sha256=C.sha256_file(local), reserved_file=rname, reserved_file_sha256=rsha)
            rec["steps"].append("3 data and probe_seqs.json")
        try:  # 4
            _, _, sha = cost_table(root)
        except C.ToolError:
            raise
        except Exception as e:  # noqa: BLE001 - the text may hold the table's numbers
            raise hidden(t5, "setup: the cost table", e) from None
        rec.update(cost_table=cost_spec()["path"], cost_table_sha256=sha)
        rec["steps"].append("4 cost table")
        rec["production_summary"] = production_summary(root)  # 5
        rec["steps"].append("5 production's summary")
        prod = TC.open_sessions(todo4_of(root))  # 6
        if prod:
            raise C.ToolError(f"production (todo4) sessions are open: {[s['session_id'] for s in prod]}")
        if M4.processes_here():
            raise C.ToolError(f"production (todo4) processes run here: {M4.processes_here()}")
        rec["steps"].append("6 production closed")
        if not cpu:
            rec["versions"] = versions_now()  # recorded for the summary's report
        rec["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        rec.update(status="failed", error=f"{type(e).__name__}: {e}" if isinstance(e, C.ToolError)
                   else f"{type(e).__name__} ({ITEMS_NOTE})")
        if not isinstance(e, C.ToolError):
            session_item(t5, dict(item=f"setup {role}", at=C.iso(), exception=f"{type(e).__name__}: {e}"))
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


def setup_records(t5):
    out = []
    root = setup_root(t5)
    for p in sorted(root.glob("*/record.json")) if root.is_dir() else []:
        rec = read_json_or_none(p)
        if rec is not None:
            out.append(rec)
    return sorted(out, key=lambda r: (r.get("started_at") or r.get("at") or "", r.get("record_id") or ""))


def this_setup(t5, role):
    """Copied from todo4_run.py and changed: this runtime's last setup record (a100 or cpu) when it passed and is of
    role, else None."""
    rid = C.runtime_id()
    mine = [r for r in setup_records(t5) if rid is not None and r.get("runtime_id") == rid
            and r.get("role") in ("a100", "cpu")]
    if not mine or mine[-1].get("status") != "complete" or mine[-1].get("role") != role:
        return None
    return mine[-1]


def setup_problems(root, t5, role):
    """Why figa, first-check, start or figb may not start in this runtime: its last setup did not pass or is not of
    role, or production's summary or sessions changed since (2.3 5 and 6 again)."""
    rec = this_setup(t5, role)
    if rec is None:
        return [f"this runtime's last setup is not a passed `setup{' --cpu' if role == 'cpu' else ''}`"]
    out = []
    try:
        production_summary(root)
    except C.ToolError as e:
        out.append(str(e))
    if TC.open_sessions(todo4_of(root)):
        out.append("a production (todo4) session is open")
    if role == "a100" and not ((TC.data_root() / "probe_seqs.json").is_file() and TC.reserved_json_local().is_file()):
        out.append("the local probe_seqs.json or reserved_files.json is not there: run setup in this runtime")
    return out


# ----------------------------------------------------------------------------- the analyses' records

def analysis_folders(t5, kind):
    root = figa_root(t5) if kind == "figA" else figb_root(t5)
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []


def analysis_ok(folder, scope=None):
    """2.5 and 2.9: run_record.json with exit code 0 and the two runs the same, out/manifest.json there and every
    output of it with its SHA-256 (and run_record's scope, for Figure B)."""
    rr = read_json_or_none(Path(folder) / "run_record.json")
    if rr is None or rr.get("exit_code") != 0 or (rr.get("comparison") or {}).get("same") is not True:
        return False
    if scope is not None and rr.get("scope") != scope:
        return False
    man = read_json_or_none(Path(folder) / "out" / "manifest.json")
    if not isinstance(man, dict) or not isinstance(man.get("outputs"), dict):
        return False
    for name, sha in man["outputs"].items():
        f = Path(folder) / "out" / name
        if not f.is_file() or file_sha(f) != sha:
            return False
    return True


def newest_analysis(t5, kind, scope=None):
    for folder in reversed(analysis_folders(t5, kind)):
        if analysis_ok(folder, scope):
            return folder
    return None


def first_checks(t5):
    root = first_root(t5)
    out = []
    for p in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []:
        out.append((p, read_json_or_none(p / "record.json")))
    return out


def first_check_passed(t5):
    return any(rec is not None and rec.get("passed") is True for _, rec in first_checks(t5))


def process_dirs(t5):
    root = processes_root(t5)
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []


def running_supervisors(t5):
    """Drive's supervisor records still running (2.7 1)."""
    out = []
    for d in process_dirs(t5):
        sup = read_json_or_none(d / "supervisor.json")
        if sup is not None and sup.get("status") == "running":
            out.append(d.name)
    return out


def process_records(folder):
    return sorted(Path(folder).glob("process_record_a*.json"), key=lambda p: p.name)


def estimate_seconds(t5):
    """The seconds of every estimated point in the process records of processes/ (the first check is not there)."""
    out = []
    for d in process_dirs(t5):
        for p in process_records(d):
            rec = read_json_or_none(p)
            for r in (rec or {}).get("rows") or []:
                if r.get("status") == "estimated" and isinstance(r.get("seconds"), (int, float)):
                    out.append(TC.dec(r["seconds"]))
    return out


def estimate_files(t5):
    """{path relative to <todo5>: SHA-256} of every file a .sha256.json under estimates/ names."""
    out = {}
    root = estimates_root(t5)
    for sf in sorted(root.glob("*/*.sha256.json")) if root.is_dir() else []:
        shas = read_json_or_none(sf)
        if isinstance(shas, dict):
            for name, sha in shas.items():
                out[rel(t5, sf.parent / name)] = sha
    return out


def figb_current(t5, folder):
    """The estimate files of estimates/ are all in Figure B's manifest's inputs (criterion 7's "the inputs changed")."""
    man = read_json_or_none(Path(folder) / "out" / "manifest.json") or {}
    have = {i.get("path") for i in man.get("inputs") or []}
    return sorted(p for p in estimate_files(t5) if p not in have)


# ----------------------------------------------------------------------------- the cost checks (2.8)

def row_units(sessions):
    """Copied from todo4_rules.group_units and changed (the request's sec. 2.8): each session's readings, sorted by
    epoch (stable), are cut at each estimate_start, first_check_start and analysis_start reading; an interval ends at
    the next such reading, else at the session's end reading, else at its last reading; its units are its first
    reading's minus its last's plus the purchases with an epoch after its first reading and at most its last. An
    estimate_start interval goes to its row; first_check_start and analysis_start intervals go to none."""
    per, intervals = {}, []
    for s in sessions:
        rs = sorted(s.get("readings", []), key=lambda r: r["epoch"])
        buys = s.get("purchases", [])
        cuts = [i for i, r in enumerate(rs) if r.get("kind") in CUT_KINDS]
        for n, i in enumerate(cuts):
            first = rs[i]
            if n + 1 < len(cuts):
                j = cuts[n + 1]
                end_kind = rs[j]["kind"]
            else:
                ends = [k for k in range(i + 1, len(rs)) if rs[k].get("kind") == "end"]
                j, end_kind = (ends[0], "end") if ends else (len(rs) - 1, "last")
            last = rs[j]
            bought = [p for p in buys if first["epoch"] < p["epoch"] <= last["epoch"]]
            added = sum((TC.dec(p["units_added"]) for p in bought), Decimal(0))
            value = TC.dec(first["units"]) - TC.dec(last["units"]) + added
            row = first.get("row") if first["kind"] == "estimate_start" else None
            if row:
                per[row] = per.get(row, Decimal(0)) + value
            intervals.append(dict(session_id=s.get("session_id"), kind=first["kind"], row=row,
                                  process_id=first.get("process_id"), run_id=first.get("run_id"),
                                  analysis=first.get("analysis"), start_at=first.get("at"),
                                  units_start=str(first["units"]), end_kind=end_kind, end_at=last.get("at"),
                                  units_end=str(last["units"]), purchases=[str(p["units_added"]) for p in bought],
                                  units=str(value)))
    return dict(rows={k: str(v) for k, v in per.items()}, intervals=intervals)


def required_cost(st, table):
    """2.8, the required side: production's used + todo5's used (not appendix sessions) + the rows not done."""
    prod = TC.used_so_far(TC.sessions(todo4_of(st.root)))
    t5_sessions = TC.sessions(st.t5)
    used = TC.used_so_far([s for s in t5_sessions if not s.get("appendix")])
    ru = row_units(t5_sessions)
    rows, remaining = [], Decimal(0)
    for name in (ROW_MAIN, ROW_LINE3):
        runs = [r for r in st.required() if row_name(r) == name]
        done = all(st.done(r["run_id"]) for r in runs)
        est, actual = table["figB"][name], TC.dec(ru["rows"].get(name, "0"))
        rem = Decimal(0) if done else max(Decimal(0), est - actual)
        remaining += rem
        rows.append(dict(name=name, runs=[r["run_id"] for r in runs], done=done, estimate=str(est),
                         actual=str(actual), remaining=str(rem)))
    total = prod + used + remaining
    return dict(production_used=str(prod), todo5_used=str(used), rows=rows, remaining=str(remaining),
                total=str(total), limit=str(LIMIT_REQUIRED), ok=total <= LIMIT_REQUIRED, intervals=ru["intervals"])


def appendix_cost(st, table, obj, prep):
    """2.8, the appendix side: the appendix sessions' used + the appendix checkpoints not done x the mean seconds of
    an estimated point x the unit rate per second (+ one session's preparation at session begin --appendix)."""
    used = TC.used_so_far([s for s in TC.sessions(st.t5) if s.get("appendix")])
    left = {r["run_id"]: len(st.not_done(r["run_id"])) for r in st.appendix()["rows"]}
    n_left = sum(left.values())
    secs = estimate_seconds(st.t5)
    rate = TC.dec(obj["unit_rate_per_hour"])
    prep_units = table["session_prep"]["units_per_session"] if prep else Decimal(0)
    out = dict(appendix_used=str(used), points_left=n_left, points_left_by_run=left, n_points_for_mean=len(secs),
               unit_rate_per_hour=str(rate), session_prep=str(prep_units), prep_counted=bool(prep),
               limit=str(LIMIT_APPENDIX))
    if not secs:
        return dict(out, determined=False, mean_seconds=None, remaining=None, total=None, ok=False)
    mean = sum(secs, Decimal(0)) / len(secs)
    remaining = Decimal(n_left) * mean * rate / Decimal(3600) + prep_units
    total = used + remaining
    return dict(out, determined=True, mean_seconds=str(mean), remaining=str(remaining), total=str(total),
                ok=total <= LIMIT_APPENDIX)


def drive_reading():
    """Drive's storageQuota usage (todo4_run.drive_quota and quota_reading), or that it could not be read."""
    try:
        q = M4.quota_reading(M4.drive_quota())
        return dict(readable=True, usage=q["usage"], read_at=q["read_at"])
    except C.ToolError as e:
        return dict(readable=False, usage=None, read_at=C.iso(), error=str(e))


def cost_line(rec):
    if rec.get("error"):
        keys = keys_in(rec["error"])
        return f"費用：確かめられない（{rec['error'].split(':')[0]}" + (f"; keys: {', '.join(keys)}" if keys else "") + "）"
    req, app = rec.get("required"), rec.get("appendix")
    if req is not None and not req["ok"]:
        return f"費用：上限を超える（相談）：必須の側（上限{LIMIT_REQUIRED}）"
    if app is not None and not app["determined"]:
        return "費用：決まらない（付録の側：推定1回の平均を出す点がまだない）"
    if app is not None and not app["ok"]:
        return f"費用：上限を超える（相談）：付録の側（上限{LIMIT_APPENDIX}）"
    return "費用：ok"


def drive_line(rec):
    d = rec.get("drive") or {}
    if not d:
        return None
    if not d.get("readable"):
        return "Driveの使用量：読めない"
    return "Driveの使用量：上限未満" if d["usage"] < DRIVE_LIMIT_BYTES else "Driveの使用量：上限以上"


def cost_check(st, item, *, sides, starts=None, prep=False, in_session=True, drive_gate=True):
    """One check before a start (2.8): the sides asked for, Drive's usage, the record cost/<UTC>.json (with starts: the
    process id or output folder this check is for, which a session reading then names when it starts) and the
    session's item. passed: every side ok and, with drive_gate, Drive's usage read and below 350 x 10^9 bytes. The
    screen shows only the verdicts. Returns (record, its file name)."""
    t5 = st.t5
    sess = None
    if in_session:
        try:
            sess = current_session(t5)
        except C.ToolError:
            sess = None
    rec = dict(format=COST_FORMAT, item=item, at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
               session_id=None if sess is None else sess["session_id"], starts=starts, sides=list(sides),
               required=None, appendix=None, drive=None, drive_ok=None, drive_gate=drive_gate, error=None)
    try:
        table, obj, sha = cost_table(st.root)
        rec["cost_table_sha256"] = sha
        if "required" in sides:
            rec["required"] = required_cost(st, table)
        if "appendix" in sides:
            rec["appendix"] = appendix_cost(st, table, obj, prep)
    except Exception as e:  # noqa: BLE001 - recorded with its text; the screen gets the type
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["drive"] = drive_reading()
    rec["drive_ok"] = bool(rec["drive"]["readable"] and rec["drive"]["usage"] < DRIVE_LIMIT_BYTES)
    sides_ok = rec["error"] is None and all(rec[s]["ok"] for s in sides)
    rec["passed"] = bool(sides_ok and (rec["drive_ok"] or not drive_gate))
    name = new_name(cost_root(t5), suffix=".json")
    TC.drive_write(cost_root(t5) / name, C.json_text(rec), create=True)
    if in_session:
        session_item(t5, dict(item=item, at=C.iso(), cost_record=name, cost=rec))
    say(cost_line(rec))
    if drive_gate:
        say(drive_line(rec))
    return rec, name


def cost_refusal(rec, name):
    """The refusal of a cost check whose sides did not pass (the numbers stay in the records). Drive's usage, read in
    the same check, is refused by drive_refusal, as the next step."""
    if rec["error"] is not None:
        return C.Refused(f"the cost check could not be made ({rec['error'].split(':')[0]}; {name}; {ITEMS_NOTE})")
    for side, limit in (("required", LIMIT_REQUIRED), ("appendix", LIMIT_APPENDIX)):
        r = rec.get(side)
        if r is not None and not r["ok"]:
            why = "undetermined: no estimated point for the mean yet" if side == "appendix" and not r["determined"] \
                else f"over {limit}"
            return C.Refused(f"the cost check's {side} side is not ok ({why}; the numbers are in {name} and the "
                             "session's items) (todo5 図Bの推定 6)")
    return None


def drive_refusal(rec, name):
    """The refusal of Drive's storageQuota usage read by the cost check (start's and first-check's step 8)."""
    if rec["drive_gate"] and not rec["drive_ok"]:
        why = "could not be read" if not rec["drive"]["readable"] else f"is {DRIVE_LIMIT_BYTES} bytes or more"
        return C.Refused(f"Drive's storageQuota usage {why} (todo5 図Bの推定 7 の 3; {name})")
    return None


# ----------------------------------------------------------------------------- next (2.4)

def next_info(st):
    t5 = st.t5
    figa = newest_analysis(t5, "figA")
    fc = first_check_passed(t5)
    req = st.required()
    done = {r["index"]: st.done(r["run_id"]) for r in req}
    nxt = st.next_estimate()
    steps = []
    if figa is None:
        steps.append("figa（図Aの解析。済むまで、ほかの推定と解析は始めない）")
    elif not fc:
        steps.append("first-check（GPUの最初の確かめ。A100のランタイム）")
    if figa is not None:
        if done[1] and done[2] and newest_analysis(t5, "figB", "line3") is None:
            steps.append("figb --scope line3（任意。必須の組の(1)(2)の後）")
        if all(done.values()):
            all_out = newest_analysis(t5, "figB", "all")
            if all_out is None:
                steps.append("figb --scope all（必須の組の(1)〜(5)の後）")
            elif figb_current(t5, all_out):
                steps.append("figb --scope all（推定が増えたので、もう一度）")
            else:
                steps.append("W&B、drivecheck、まとめ（CPUの新しいランタイム。notebookのB2）")
    return dict(figa=figa, first_check=fc, done=done, next=nxt, steps=steps)


def next_command(root, t5):
    st = State(root, t5)
    info = next_info(st)
    req = st.required()
    app = st.appendix()["rows"]
    say(f"図Aの解析：{'ある（' + info['figa'].name + '）' if info['figa'] is not None else 'まだない'}")
    say(f"GPUの最初の確かめ：{'合格' if info['first_check'] else 'まだ合格していない'}")
    say(f"必須の組：{sum(info['done'].values())}/{len(req)} 済んだ")
    if all(info["done"].values()):
        say(f"付録の組：{sum(1 for r in app if st.done(r['run_id']))}/{len(app)} 済んだ")
    nxt = info["next"]
    stuck = sha_mismatch_runs(t5)
    if nxt is None:
        say("次の推定：なし（必須の組と付録の組はすべて済んだ）")
    else:
        where = f"必須の組の({nxt['order']})" if nxt["role"] == "required" else "付録の組（付録のセッションで）"
        cont = "続き" if st.n_done(nxt["run_id"]) else "新しく"
        say(f"次の推定：{label(nxt)} {nxt['run_id']}（{where}、{cont}、点 {st.n_done(nxt['run_id'])}/"
            f"{len(st.checkpoints(nxt['run_id'])['included'])}）")
        if nxt["run_id"] in stuck:
            say("  このrunには保存点のSHA-256の食い違いの印がある：解いても続けられない（相談で新しい依頼を決める）")
    say("今行ってよい解析・手順：" + ("、".join(info["steps"]) if info["steps"] else "なし"))
    sides = ("required",) if nxt is None or nxt["role"] == "required" else ("required", "appendix")
    cost_check(st, "next", sides=sides, drive_gate=False)
    names = [p.name for p, _ in unresolved(t5)]
    say("相談の印（解かれていない）：" + (", ".join(names) if names else "なし"))
    return 0


# ----------------------------------------------------------------------------- children in the foreground

def run_child(cmd, folder, tag):
    """One child process in the foreground; its stdout and stderr go to <tag>.stdout.txt and <tag>.stderr.txt in
    folder (outside out/), never to the screen."""
    out_name, err_name = f"{tag}.stdout.txt", f"{tag}.stderr.txt"
    env = TC.child_env()
    cache = C.tmp_dir() / f"todo5_cache_{folder.name}_{tag}"
    env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
    C.tmp_dir().mkdir(parents=True, exist_ok=True)
    started, t0 = C.iso(), time.time()
    with open(Path(folder) / out_name, "ab") as out, open(Path(folder) / err_name, "ab") as err:
        code = subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env, cwd=C.tmp_dir(),
                              check=False).returncode
    return dict(args=[str(x) for x in cmd[3:]], exit_code=code, started_at=started, ended_at=C.iso(),
                seconds=time.time() - t0, stdout=out_name, stderr=err_name)


def tool_sha256(script):
    """The SHA-256 of a tool and of every module it loads with _load, and of theirs."""
    seen, todo = {}, [Path(script).stem]
    while todo:
        name = todo.pop()
        path = HERE / f"{name}.py"
        if name in seen or not path.is_file():
            continue
        seen[name] = C.sha256_file(path)
        todo += _LOAD.findall(path.read_text())
    return {f"{n}.py": seen[n] for n in sorted(seen)}


def compare_outputs(a, b):
    """manifest.json and every file of its outputs in two output folders (2.5's two runs)."""
    ma, mb = Path(a) / "manifest.json", Path(b) / "manifest.json"
    if not ma.is_file() or not mb.is_file():
        return dict(same=False, reason="a manifest.json is not there")
    sa, sb = C.sha256_file(ma), C.sha256_file(mb)
    man_a, man_b = C.read_json(ma), C.read_json(mb)
    names = sorted(set(man_a.get("outputs") or {}) | set(man_b.get("outputs") or {}))
    differ = [n for n in names if not ((Path(a) / n).is_file() and (Path(b) / n).is_file()
                                       and C.sha256_file(Path(a) / n) == C.sha256_file(Path(b) / n))]
    return dict(same=sa == sb and not differ, manifest_sha256=[sa, sb], n_outputs=len(names), differ=differ)


def run_twice(t5, kind, scope, script, base_args, folder, sess, cost_name):
    """2.5 and 2.9: the child with --out <folder>/out; when it ends with 0, once more with --out in a new local folder
    under /content, and the two outputs compared. Returns (run record, flag kind or None)."""
    py = R1.torch_python()
    out = Path(folder) / "out"
    args1 = list(base_args) + ["--out", str(out)]
    first = run_child([py, "-u", str(script), *args1], folder, "run1")
    rec = dict(format=RUN_RECORD_FORMAT, kind=kind, scope=scope, folder=Path(folder).name, args=args1,
               started_at=first["started_at"], ended_at=None, exit_code=first["exit_code"], first_run=first,
               second_run=None, comparison=None, manifest_sha256=None, tool_sha256=tool_sha256(script),
               versions=versions_now(), python=str(py), boot_id=C.boot_id(), runtime_id=C.runtime_id(),
               session_id=sess["session_id"], commit=TC.commit(), test_mode=C.test_mode(), cost_record=cost_name)
    low = kind.lower()
    if first["exit_code"] != 0 or not (out / "manifest.json").is_file():
        rec["ended_at"] = C.iso()
        return rec, f"{low}_failed"
    rec["manifest_sha256"] = C.sha256_file(out / "manifest.json")
    tmp = new_folder(C.tmp_dir(), prefix=f"todo5_{low}_rerun_")
    args2 = list(base_args) + ["--out", str(tmp / "out")]
    second = run_child([py, "-u", str(script), *args2], folder, "run2")
    rec["second_run"] = dict(second, out=str(tmp / "out"))
    if second["exit_code"] == 0:
        rec["comparison"] = compare_outputs(out, tmp / "out")
    else:
        rec["comparison"] = dict(same=False, reason="the second run's exit code is not 0")
    shutil.rmtree(tmp, ignore_errors=True)
    rec["ended_at"] = C.iso()
    return rec, (None if rec["comparison"]["same"] else f"{low}_not_reproducible")


def analysis_prechecks(st, item, sess, scope=None):
    """figa's and figb's checks (2.5, 2.9), in order: a session that is not an appendix one, setup --cpu passed here,
    no unresolved flag, Figure A's analysis (none yet for figa; there for figb) and figb's timing."""
    t5 = st.t5
    if sess.get("appendix"):
        raise C.Refused("an appendix session runs only the appendix estimates (2.2)")
    bad = setup_problems(st.root, t5, "cpu")
    if bad:
        raise C.Refused("setup --cpu: " + "; ".join(bad))
    open_flags = unresolved(t5)
    if open_flags:
        raise C.Refused(f"unresolved consult flags: {[p.name for p, _ in open_flags]} (resolve them after the talk)")
    figa = newest_analysis(t5, "figA")
    if scope is None:
        if figa is not None:
            raise C.Refused(f"Figure A's analysis exists already ({figa.name})")
        return None
    if figa is None:
        raise C.Refused("Figure A's analysis is not there yet (figa first)")
    need = (1, 2) if scope == "line3" else tuple(r["index"] for r in st.required())
    if not st.required_done(need):
        raise C.Refused("figb --scope line3 waits for the required runs (1) and (2)" if scope == "line3" else
                        "figb --scope all waits for the required runs (1) to (5)")
    return figa


def analysis_start_reading(t5, reading, analysis, folder, cost_name):
    sess = current_session(t5)
    sess["readings"].append(dict(kind="analysis_start", units=reading["units"], at=reading["at"],
                                 epoch=reading["epoch"], analysis=analysis, folder=rel(t5, folder),
                                 cost_record=cost_name))
    TC.save_session(t5, sess)
    return sess


def figa_command(args, root, t5):
    """2.5: Figure A's analysis, twice, on the CPU runtime."""
    TC.require_drive()
    current_session(t5)
    sess = session_add(t5, "units", args.units_now, source="figa")
    reading = sess["readings"][-1]
    step = ["session"]
    try:
        st = State(root, t5)
        analysis_prechecks(st, "figa", sess)
        step[0] = "cost"
        name = new_name(figa_root(t5))
        rec, cost_name = cost_check(st, "figa", sides=("required",), starts=dict(folder=f"figA/{name}"))
        bad = cost_refusal(rec, cost_name)
        if bad:
            raise bad
        step[0] = "drive"
        bad = drive_refusal(rec, cost_name)
        if bad:
            raise bad
    except Exception as e:  # noqa: BLE001 - every refusal goes into the session, then out as it was
        refusal_item(t5, "figa", step[0], f"{type(e).__name__}: {e}")
        raise
    folder = figa_root(t5) / name
    folder.mkdir(parents=True, exist_ok=False)
    sess = analysis_start_reading(t5, reading, "figA", folder, cost_name)
    say(f"図Aの解析：開始（figA/{name}）")
    rec, flag = run_twice(t5, "figA", None, FIGA_PY, ["--root", str(root)], folder, sess, cost_name)
    TC.drive_write(folder / "run_record.json", C.json_text(rec), create=True)
    if flag:
        write_flag(t5, flag, "the first run's exit code is not 0" if flag.endswith("_failed") else
                   "the second run differs from the first (manifest.json or an output) or did not end with 0",
                   folder=f"figA/{name}")
        say(f"図Aの解析：{'失敗' if flag.endswith('_failed') else '2回の走らせが同じでない'}（figA/{name}/run_record.json）")
        return 1
    say(f"図Aの解析：完了、2回の走らせは同じ（figA/{name}/out/、run_record.json）")
    return 0


def figb_command(args, root, t5):
    """2.9: Figure B's analysis of scope line3 or all, twice, and the line 3 comparison after all."""
    TC.require_drive()
    current_session(t5)
    scope = args.scope
    sess = session_add(t5, "units", args.units_now, source=f"figb {scope}")
    reading = sess["readings"][-1]
    step = ["session"]
    try:
        st = State(root, t5)
        figa = analysis_prechecks(st, f"figb {scope}", sess, scope=scope)
        step[0] = "cost"
        name = new_name(figb_root(t5))
        rec, cost_name = cost_check(st, f"figb {scope}", sides=("required",), starts=dict(folder=f"figB/{name}"))
        bad = cost_refusal(rec, cost_name)
        if bad:
            raise bad
        step[0] = "drive"
        bad = drive_refusal(rec, cost_name)
        if bad:
            raise bad
    except Exception as e:  # noqa: BLE001
        refusal_item(t5, f"figb {scope}", step[0], f"{type(e).__name__}: {e}")
        raise
    folder = figb_root(t5) / name
    folder.mkdir(parents=True, exist_ok=False)
    sess = analysis_start_reading(t5, reading, f"figB_{scope}", folder, cost_name)
    say(f"図Bの解析（{scope}）：開始（figB/{name}）")
    base = ["analyze", "--root", str(root), "--estimates", str(estimates_root(t5)), "--figa", str(figa / "out"),
            "--scope", scope]
    rec, flag = run_twice(t5, "figB", scope, FIGB_PY, base, folder, sess, cost_name)
    flags_out = []
    if flag:
        flags_out.append((flag, "the first run's exit code is not 0" if flag.endswith("_failed") else
                          "the second run differs from the first (manifest.json or an output) or did not end with 0"))
    elif scope == "all":
        rec["compare_line3"] = compare_line3_step(t5, folder, flags_out)
    TC.drive_write(folder / "run_record.json", C.json_text(rec), create=True)
    for kind, why in flags_out:
        write_flag(t5, kind, why, folder=f"figB/{name}")
    if flag:
        say(f"図Bの解析（{scope}）：{'失敗' if flag.endswith('_failed') else '2回の走らせが同じでない'}"
            f"（figB/{name}/run_record.json）")
        return 1
    c3 = rec.get("compare_line3")
    if c3 is not None:
        say(f"線3の分との比べ：{c3['result']}（{c3.get('line3') or '-'}）")
    say(f"図Bの解析（{scope}）：完了、2回の走らせは同じ（figB/{name}/out/、run_record.json）")
    return 1 if flags_out else 0


def compare_line3_step(t5, folder, flags_out):
    """2.9: after all, the newest existing line3 output: a different tool is a flag without a comparison; else
    todo5_figb.py compare-line3, read by compare_line3.json's passed."""
    line3 = newest_analysis(t5, "figB", "line3")
    if line3 is None:
        return dict(result="線3の分の出力がない", line3=None, compared=False)
    tool_l3 = (read_json_or_none(line3 / "out" / "manifest.json") or {}).get("tool")
    tool_all = (read_json_or_none(Path(folder) / "out" / "manifest.json") or {}).get("tool")
    if tool_l3 != tool_all:
        flags_out.append(("figb_line3_differs", f"the line3 output {line3.name} was made by another tool (manifest "
                          "tool differs); not compared"))
        return dict(result="道具が違う（比べない）", line3=line3.name, compared=False, tool_differs=True)
    out_file = Path(folder) / "compare_line3.json"
    child = run_child([R1.torch_python(), "-u", str(FIGB_PY), "compare-line3", "--partial", str(line3 / "out"),
                       "--full", str(Path(folder) / "out"), "--out", str(out_file)], folder, "compare_line3")
    doc = read_json_or_none(out_file)
    if doc is None:
        flags_out.append(("figb_failed", "compare-line3 wrote no compare_line3.json"))
        return dict(result="compare_line3.json ができなかった", line3=line3.name, compared=True, child=child,
                    passed=None)
    passed = doc.get("passed") is True
    if not passed:
        flags_out.append(("figb_line3_differs", f"compare-line3 against {line3.name} did not pass"))
    return dict(result="合格" if passed else "合わない", line3=line3.name, compared=True, child=child, passed=passed,
                file="compare_line3.json", sha256=C.sha256_file(out_file), n_items=len(doc.get("items") or []),
                n_differ=len(doc.get("differ") or []))


# ----------------------------------------------------------------------------- start's shared checks (2.7)

def gpu_problems(info):
    if info["failures"]:
        return ["probe: " + "; ".join(info["failures"])]
    if info.get("gpu_kind") != "a100" or info.get("torch") != TC.EXPECT_TORCH:
        return [f"the estimates run on an A100 with torch {TC.EXPECT_TORCH} (todo5 図Bの推定 2 and 7 の 4), not "
                f"{info.get('gpu_name')!r} with {info.get('torch')!r}"]
    return []


def excluded_check(st, row, t5):
    """2.7 9: a required run with an excluded checkpoint (other than ckpt/pre_resume*) writes checkpoint_excluded and
    is refused, unless a resolved flag of the same run has the same list (recorded, and the run goes on). An appendix
    run's excluded checkpoints are returned to be recorded."""
    ck = st.checkpoints(row["run_id"])
    if row["role"] == "appendix":
        return dict(excluded=ck["excluded"], accepted_flag=None)
    bad = [dict(step=x["step"], file=x["file"], reason=x["reason"]) for x in ck["excluded"]
           if not (isinstance(x["file"], str) and x["file"].startswith("ckpt/pre_resume"))]
    if not bad:
        return dict(excluded=ck["excluded"], accepted_flag=None)
    key = sorted(json.dumps(x, sort_keys=True) for x in bad)
    for p, f in flags(t5):
        if f.get("kind") == "checkpoint_excluded" and f.get("run_id") == row["run_id"] and f.get("resolved_at") and \
                sorted(json.dumps(x, sort_keys=True) for x in f.get("excluded") or []) == key:
            return dict(excluded=ck["excluded"], accepted_flag=p.name)
    write_flag(t5, "checkpoint_excluded", "a checkpoint of ckpt_index.jsonl is excluded (todo5 図Bの推定 1 and 7 の 2)",
               run_id=row["run_id"], excluded=bad)
    raise C.Refused(f"{row['run_id']}: {len(bad)} checkpoints of ckpt_index.jsonl are excluded (the list is in the flag)")


def flag_and_figa_checks(t5, *, need_first_check):
    open_flags = unresolved(t5)
    if open_flags:
        raise C.Refused(f"unresolved consult flags: {[p.name for p, _ in open_flags]} (resolve them after the talk)")
    if newest_analysis(t5, "figA") is None:
        raise C.Refused("Figure A's analysis is not there yet (figa first; todo5 図Bの推定 4)")
    if need_first_check and not first_check_passed(t5):
        raise C.Refused("the first GPU check has not passed (first-check first; todo5 図Bの推定 5)")


def new_process_id(t5):
    while True:
        pid = new_name(processes_root(t5))
        if not local_pdir(pid).exists():
            return pid
        time.sleep(1)


# ----------------------------------------------------------------------------- first-check (2.6)

def first_check(args, root, t5):
    """2.6: required run (1)'s smallest checkpoint estimated by F16 twice in one process and by figb_estimate.py once,
    then todo5_estimate.py compare; in the foreground, without a supervisor or a retry."""
    TC.require_drive()
    bad = repo_problems()  # 1
    if bad:
        raise C.ToolError("; ".join(bad))
    if processes_here():
        raise C.Refused(f"a todo5 estimate process still runs here: {processes_here()}")
    running = running_supervisors(t5)
    if running:
        raise C.Refused(f"Drive's processes/ has supervisor records still running: {running}; close them with classify "
                        "first")
    current_session(t5)  # 2
    sess = session_add(t5, "units", args.units_now, source="first-check")
    reading = sess["readings"][-1]
    step = ["2"]
    try:
        if sess.get("appendix"):
            raise C.Refused("an appendix session runs only the appendix estimates (2.2)")
        step[0] = "3"
        bad = setup_problems(root, t5, "a100")
        if bad:
            raise C.Refused("setup: " + "; ".join(bad))
        step[0] = "4"
        flag_and_figa_checks(t5, need_first_check=False)
        if first_check_passed(t5):
            raise C.Refused("a passed first check exists already")
        step[0] = "6"
        info = probe()
        bad = gpu_problems(info)
        if bad:
            raise C.Refused("; ".join(bad))
        step[0] = "7"
        st = State(root, t5)
        run1 = next(r for r in st.required() if r["index"] == 1)
        name = new_name(first_root(t5))
        rec, cost_name = cost_check(st, "first-check", sides=("required",), starts=dict(folder=f"first_check/{name}"))
        bad = cost_refusal(rec, cost_name)
        if bad:
            raise bad
        step[0] = "8"
        bad = drive_refusal(rec, cost_name)
        if bad:
            raise bad
        step[0] = "9"
        exc = excluded_check(st, run1, t5)
    except Exception as e:  # noqa: BLE001
        refusal_item(t5, "first-check", step[0], f"{type(e).__name__}: {e}")
        raise
    folder = first_root(t5) / name
    folder.mkdir(parents=True, exist_ok=False)
    sess = current_session(t5)
    sess["readings"].append(dict(kind="first_check_start", units=reading["units"], at=reading["at"],
                                 epoch=reading["epoch"], folder=rel(t5, folder), run_id=run1["run_id"],
                                 cost_record=cost_name))
    sess.setdefault("items", []).append(dict(item="first-check", at=C.iso(), folder=rel(t5, folder),
                                             cost_record=cost_name, excluded_accepted=exc["accepted_flag"]))
    TC.save_session(t5, sess)
    say(f"GPUの最初の確かめ：開始（first_check/{name}）")
    return first_check_run(st, run1, folder, info, cost_name)


def first_check_run(st, run1, folder, info, cost_name):
    t5 = st.t5
    I5 = st.I5
    rows = []
    for sub in ("a", "b"):
        plan = I5.estimate_plan(st.root, [run1], folder / sub)
        rows.append(min(plan["rows"], key=lambda r: r["step"]))
    plan = dict(format=I5.PLAN_FORMAT, rows=rows)
    plan_path = folder / "plan.json"
    C.write_checked(plan_path, C.json_text(plan))
    row = rows[0]
    py = R1.torch_python()
    data = dict(probe_seqs=str(TC.data_root() / "probe_seqs.json"), reserved_dir=str(TC.reserved_dir()),
                reserved_json=str(TC.reserved_json_local()))
    rec = dict(format=FIRST_FORMAT, folder=folder.name, passed=False, started_at=C.iso(), run_id=row["run_id"],
               step=row["step"], ckpt_sha256=row["ckpt_sha256"], gpu_name=info.get("gpu_name"),
               torch=info.get("torch"), boot_id=C.boot_id(), runtime_id=C.runtime_id(), commit=TC.commit(),
               test_mode=C.test_mode(), cost_record=cost_name, plan_sha256=C.sha256_file(plan_path), children={},
               relative_differences=None, max_relative_difference=None, threshold=I5.FIRST_CHECK_REL, seconds={},
               failure=None, files={})
    flag = None
    f16 = run_child([py, "-u", str(ESTIMATE_PY), "estimate", "--plan", str(plan_path), "--probe-seqs",
                     data["probe_seqs"], "--reserved-dir", data["reserved_dir"], "--reserved-json",
                     data["reserved_json"], "--probe-mbs", str(PROBE_MBS), "--record",
                     str(folder / "process_record.json")], folder, "f16")
    rec["children"]["f16"] = f16
    prec = read_json_or_none(folder / "process_record.json") or {}
    rec["seconds"]["f16_rows"] = [r.get("seconds") for r in prec.get("rows") or []]
    rec["seconds"]["f16_prep"] = prec.get("prep_seconds")
    rec["seconds"]["f16_total"] = prec.get("seconds_total")
    if f16["exit_code"] != 0 or prec.get("status") != "complete":
        if prec.get("exception_type") == "ValueError" and SHA_MISMATCH_TEXT in (prec.get("exception_text") or ""):
            flag = ("checkpoint_sha_mismatch", "the checkpoint's SHA-256 is not the plan's ckpt_sha256 (F16)")
        else:
            flag = ("first_check_failed", f"F16 ended with {prec.get('exception_type') or 'exit code ' + str(f16['exit_code'])}"
                    + (f" at {prec.get('exception_where')}" if prec.get("exception_where") else ""))
        rec["failure"] = "f16"
    else:
        c_prefix = folder / "c" / row["run_id"] / f"step{row['step']:07d}"
        c_prefix.parent.mkdir(parents=True, exist_ok=True)
        fe = run_child([py, "-u", str(FIGB_ESTIMATE_PY), "estimate", "--ckpt", row["ckpt"], "--probe-seqs",
                        data["probe_seqs"], "--reserved-dir", data["reserved_dir"], "--reserved-json",
                        data["reserved_json"], "--probe-mbs", str(PROBE_MBS), "--out", str(c_prefix)], folder,
                       "figb_estimate")
        rec["children"]["figb_estimate"] = fe
        c_json = c_prefix.with_name(c_prefix.name + ".json")
        point = (read_json_or_none(c_json) or {}).get("point") or {}
        rec["seconds"]["figb_estimate"] = point.get("seconds_total")
        rec["seconds"]["figb_estimate_wall"] = fe["seconds"]
        if fe["exit_code"] != 0 or not c_json.is_file():
            flag = ("first_check_failed", f"figb_estimate.py estimate ended with exit code {fe['exit_code']}")
            rec["failure"] = "figb_estimate"
        else:
            pa = Path(rows[0]["out_prefix"])
            pb = Path(rows[1]["out_prefix"])
            cmp_path = folder / "compare.json"
            cmp_child = run_child([py, "-u", str(ESTIMATE_PY), "compare", "--a", str(pa.with_name(pa.name + ".json")),
                                   "--b", str(pb.with_name(pb.name + ".json")), "--c", str(c_json), "--out",
                                   str(cmp_path)], folder, "compare")
            rec["children"]["compare"] = cmp_child
            doc = read_json_or_none(cmp_path)
            if doc is None:
                flag = ("first_check_failed", f"compare wrote no compare.json (exit code {cmp_child['exit_code']})")
                rec["failure"] = "compare"
            else:
                rec.update(relative_differences=doc.get("relative_differences"),
                           max_relative_difference=doc.get("max_relative_difference"),
                           threshold=doc.get("threshold"), passed=doc.get("passed") is True)
                if not rec["passed"]:
                    flag = ("first_check_failed", "a relative difference is over the threshold (compare.json)")
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != "record.json" and not p.name.endswith((".stdout.txt", ".stderr.txt", ".tmp")):
            rec["files"][rel(folder, p)] = C.sha256_file(p)
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    if flag:
        write_flag(t5, flag[0], flag[1], run_id=row["run_id"], folder=f"first_check/{folder.name}",
                   **({"step": row["step"]} if flag[0] == "checkpoint_sha_mismatch" else {}))
    for q, d in (rec["relative_differences"] or {}).items():
        say(f"{q}: " + ", ".join(f"{k} {v:.3e}" for k, v in d.items()))
    secs = rec["seconds"]

    def s(x):
        return "-" if not isinstance(x, (int, float)) else f"{x:.1f}"
    say("秒：F16 " + ", ".join(s(x) for x in secs.get("f16_rows") or []) + f"（準備 {s(secs.get('f16_prep'))}）、"
        f"figb_estimate {s(secs.get('figb_estimate'))}")
    say(f"GPUの最初の確かめ：{'合格' if rec['passed'] else '不合格'}（first_check/{folder.name}/record.json）")
    return 0 if rec["passed"] else 1


# ----------------------------------------------------------------------------- start (2.7)

def start(args, root, t5):
    """Copied from todo4_run.py and changed: the request's sec. 2.7, checks 1 to 10, then the launch."""
    TC.require_drive()
    bad = repo_problems()  # 1
    if bad:
        raise C.ToolError("; ".join(bad))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo5 estimate process still runs here: {here} (watch it, or stop it)")
    running = running_supervisors(t5)
    if running:
        raise C.Refused(f"Drive's processes/ has supervisor records still running: {running}; close them with classify "
                        "first")
    current_session(t5)  # 2
    sess = session_add(t5, "units", args.units_now, source=f"start {args.run}")
    reading = sess["readings"][-1]
    ctx = dict(step="2")
    try:
        return start_checks(args, root, t5, sess, reading, ctx)
    except Exception as e:  # noqa: BLE001 - every failure from step 2 on goes into the session, then out as it was
        refusal_item(t5, f"start {args.run}", ctx["step"], f"{type(e).__name__}: {e}")
        raise


def start_checks(args, root, t5, sess, reading, ctx):
    st = State(root, t5)
    row = st.find_run(args.run)
    appendix = row["role"] == "appendix"
    if appendix and not sess.get("appendix"):
        raise C.Refused(f"{label(row)} is an appendix run: it runs in an appendix session only (session begin "
                        "--appendix; 2.2)")
    if not appendix and sess.get("appendix"):
        raise C.Refused(f"{label(row)} is a required run: an appendix session runs only the appendix runs (2.2)")
    ctx["step"] = "3"
    bad = setup_problems(root, t5, "a100")
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    setup_rec = this_setup(t5, "a100")
    ctx["step"] = "4"
    flag_and_figa_checks(t5, need_first_check=True)
    if row["run_id"] in sha_mismatch_runs(t5):
        raise C.Refused(f"{row['run_id']} has a checkpoint_sha_mismatch flag: it does not go on, resolved or not "
                        "(2.7); a new request decides what follows")
    ctx["step"] = "5"
    nxt = st.next_estimate()
    if nxt is None or nxt["run_id"] != row["run_id"]:
        raise C.Refused(f"next does not start {label(row)}: the next estimate is "
                        f"{'none' if nxt is None else label(nxt) + ' ' + nxt['run_id']}")
    ctx["step"] = "6"
    info = probe()
    bad = gpu_problems(info)
    if bad:
        raise C.Refused("; ".join(bad))
    ctx["step"] = "7"
    pid = new_process_id(t5)
    rec, cost_name = cost_check(st, f"start {args.run}", sides=("appendix",) if appendix else ("required",),
                                starts=dict(process_id=pid))
    bad = cost_refusal(rec, cost_name)
    if bad:
        raise bad
    ctx["step"] = "8"
    bad = drive_refusal(rec, cost_name)
    if bad:
        raise bad
    ctx["step"] = "9"
    exc = excluded_check(st, row, t5)
    ctx["step"] = "10"
    plan = st.I5.estimate_plan(st.root, [row], estimates_root(t5))
    drive_pdir = processes_root(t5) / pid
    drive_pdir.mkdir(parents=True, exist_ok=False)
    TC.drive_write(drive_pdir / "plan.json", C.json_text(plan), create=True)
    if appendix:
        TC.drive_write(drive_pdir / "excluded.json", C.json_text(dict(run_id=row["run_id"], excluded=exc["excluded"])),
                       create=True)
        session_item(t5, dict(item=f"start {args.run}", at=C.iso(), process_id=pid, excluded=exc["excluded"]))
    ctx["step"] = "launch"
    return launch(st, row, pid, plan, reading, cost_name, info, setup_rec, exc)


def child_command(spec, k):
    return [R1.torch_python(), "-u", str(ESTIMATE_PY), "estimate", "--plan", spec["plan"], "--probe-seqs",
            spec["probe_seqs"], "--reserved-dir", spec["reserved_dir"], "--reserved-json", spec["reserved_json"],
            "--probe-mbs", str(PROBE_MBS), "--record", str(Path(spec["drive_process_dir"]) / f"process_record_a{k}.json")]


def launch(st, row, pid, plan, reading, cost_name, info, setup_rec, exc):
    """Copied from todo4_run.py and changed: the estimate process under a detached supervisor; once its child has
    started, the session gets an estimate_start reading (the units and time of check 2) and an items row."""
    t5 = st.t5
    drive_pdir = processes_root(t5) / pid
    pdir = local_pdir(pid)
    pdir.mkdir(parents=True, exist_ok=False)
    sess = current_session(t5)
    kind = "appendix" if row["role"] == "appendix" else "estimate"
    spec = dict(process_id=pid, group=GROUP, kind=kind, item=f"start {label(row)}", run_id=row["run_id"],
                label=label(row), row=row_name(row), order=row["order"], status="starting", created_at=C.iso(),
                runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"], commit=TC.commit(),
                test_mode=C.test_mode(), drive=str(t5), root=str(st.root), drive_process_dir=str(drive_pdir),
                runs_root=str(C.runs_root()), plan=str(drive_pdir / "plan.json"),
                plan_sha256=C.sha256_file(drive_pdir / "plan.json"), n_plan_rows=len(plan["rows"]),
                probe_seqs=str(TC.data_root() / "probe_seqs.json"), reserved_dir=str(TC.reserved_dir()),
                reserved_json=str(TC.reserved_json_local()), cost_record=cost_name,
                setup_record=setup_rec.get("record_id"), excluded=exc["excluded"],
                excluded_accepted_flag=exc["accepted_flag"], gpu_name=info.get("gpu_name"), torch=info.get("torch"),
                estimate_code_sha256=tool_sha256(ESTIMATE_PY), supervisor_pid=None)
    sup = dict(format=SUP_FORMAT, process_id=pid, group=GROUP, kind=kind, run_id=row["run_id"], label=label(row),
               row=row_name(row), status="running", status_note=None, closing=None, start_time=C.iso(),
               start_epoch=time.time(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), supervisor_pid=None,
               torchrun_pid=None, heartbeats=[], stop_requests_accepted=[], stop_requests_ignored=[], children=[],
               flags=[], session_id=sess["session_id"], commit=spec["commit"], test_mode=C.test_mode(),
               plan_sha256=spec["plan_sha256"], n_plan_rows=spec["n_plan_rows"], drive_process_dir=str(drive_pdir),
               gpu_name=info.get("gpu_name"))
    C.write_checked(pdir / "process.json", C.json_text(spec))
    C.write_checked(pdir / "supervisor.json", C.json_text(sup))
    TC.copy_folder(pdir, drive_pdir)
    C.write_checked(current_file(), pid + "\n")
    out = open(pdir / "supervisor.log", "ab")
    proc = subprocess.Popen([sys.executable, "-u", str(THIS), "supervise", "--process", pid], cwd=pdir,
                            env=TC.child_env(), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)
    out.close()
    started = pdir / "started.json"
    deadline = time.monotonic() + TC.tv("START_WAIT_S")
    while time.monotonic() < deadline and not started.exists() and proc.poll() is None:
        time.sleep(0.1)
    if not started.exists():
        if proc.poll() is None:
            TC.stop_tree(proc.pid, reap=proc.poll)
        sup = C.read_json(pdir / "supervisor.json")
        if sup.get("status") == "running":
            sup.update(status="tool_error", closing="tool_error", status_note="the supervisor did not start the child",
                       end_time=C.iso(), end_epoch=time.time())
            C.write_checked(pdir / "supervisor.json", C.json_text(sup))
            spec = dict(C.read_json(pdir / "process.json"), status="ended")
            C.write_checked(pdir / "process.json", C.json_text(spec))
            TC.copy_folder(pdir, drive_pdir)
            write_flag(t5, "supervisor_lost", "the supervisor did not start the estimate process", run_id=row["run_id"],
                       process_id=pid)
        raise C.ToolError(f"the supervisor did not start the estimate process ({pdir / 'supervisor.log'}); process {pid}")
    sess = current_session(t5)
    sess["readings"].append(dict(kind="estimate_start", units=reading["units"], at=reading["at"],
                                 epoch=reading["epoch"], row=row_name(row), process_id=pid, run_id=row["run_id"],
                                 cost_record=cost_name))
    sess.setdefault("items", []).append(dict(item=f"start {label(row)}", at=C.iso(), process_id=pid,
                                             run_id=row["run_id"], row=row_name(row), cost_record=cost_name,
                                             setup_record=setup_rec.get("record_id"),
                                             excluded_accepted_flag=exc["accepted_flag"]))
    TC.save_session(t5, sess)
    say(f"process: {pid}（{label(row)}、{row['run_id']}、点 {len(plan['rows'])}）",
        "the supervisor runs on its own; a cell's stop button stops only `watch`")
    return 0


# ----------------------------------------------------------------------------- the supervisor (2.7)

class Supervisor:
    """Copied from todo4_run.py's Supervisor and changed (the request's sec. 2.7): one estimate process, its children
    todo5_estimate.py estimate of the same plan (a second one only as the retry), and its record supervisor.json in
    exp07_common.classify_ledger's form, copied to Drive's processes/<id>/ with the other local files."""

    def __init__(self, process_id):
        self.pdir = local_pdir(process_id)
        self.spec = C.read_json(self.pdir / "process.json")
        self.sup = C.read_json(self.pdir / "supervisor.json")
        self.drive = Path(self.spec["drive"])
        self.drive_pdir = Path(self.spec["drive_process_dir"])
        self.proc, self.stop_kind, self.signals = None, None, []
        self.sync = None

    def local_ledger(self, rid):  # Syncer's: this process has no run ledger
        return self.pdir / f"{rid}.json"

    def save(self):
        C.write_checked(self.pdir / "process.json", C.json_text(self.spec))
        C.write_checked(self.pdir / "supervisor.json", C.json_text(self.sup))
        if self.sync is not None:
            self.sync.request()

    def heartbeat(self):
        beat = dict(at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id(),
                    drive_failures=0 if self.sync is None else self.sync.failures)
        self.sup["heartbeats"] = (self.sup["heartbeats"] + [beat])[-50:]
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
        if alive and self.stop_kind is None:
            self.sup["stop_requests_accepted"].append(entry)
            self.stop_kind = "user"
            self.save()
            print(f"{C.iso()} stop requested: stopping the child", flush=True)
            self.spec["stop_tree"] = TC.stop_tree(self.proc.pid, reap=self.proc.poll)
        else:
            self.sup["stop_requests_ignored"].append(entry)
            self.save()

    def record(self, k):
        return read_json_or_none(self.drive_pdir / f"process_record_a{k}.json")

    def run_child(self, k):
        cmd = child_command(self.spec, k)
        env = TC.child_env()
        cache = self.pdir / f"cache_a{k}"
        env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
        for sub in ("inductor", "triton"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(self.pdir / f"child_a{k}.out", "ab") as out, open(self.pdir / f"child_a{k}.err", "ab") as err:
                self.proc = subprocess.Popen(cmd, cwd=self.pdir, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                             stderr=err, start_new_session=True)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        child = dict(index=k, retry=k > 1, record=f"process_record_a{k}.json", pid=self.proc.pid,
                     started_at=C.iso(), started_epoch=time.time(), ended_at=None, ended_epoch=None, exit_code=None,
                     signal=None, record_status=None, outcome=None, failed_point=None)
        self.sup["children"].append(child)
        self.sup["torchrun_pid"] = self.proc.pid
        self.spec["status"] = "running"
        self.save()
        if k == 1:
            C.write_checked(self.pdir / "started.json", C.json_text(dict(
                supervisor_pid=os.getpid(), child_pid=self.proc.pid, started_at=C.iso())))
        next_beat = time.time()
        while True:
            alive = self.proc.poll() is None
            self.stop_requests(alive)
            if time.time() >= next_beat:
                self.heartbeat()
                next_beat += TC.tv("HEARTBEAT_S")
            if not alive:
                break
            time.sleep(TC.tv("POLL_S"))
        code = self.proc.returncode
        rec = self.record(k)
        child.update(exit_code=code, signal=signal.Signals(-code).name if code < 0 else None, ended_at=C.iso(),
                     ended_epoch=time.time(), record_status=None if rec is None else rec.get("status"),
                     exception_type=None if rec is None else rec.get("exception_type"),
                     exception_where=None if rec is None else rec.get("exception_where"))
        self.sup["torchrun_pid"] = None
        self.save()
        return child, rec

    def failed_point(self, rec):
        """The failed row's run and step, else the first plan point not done (2.7)."""
        failed = [r for r in (rec or {}).get("rows") or [] if r.get("status") == "failed"]
        if failed:
            return dict(run_id=failed[-1].get("run_id"), step=failed[-1].get("step"))
        plan = read_json_or_none(self.spec["plan"]) or {}
        for r in plan.get("rows") or []:
            if point_state(r["out_prefix"])[0] is None:
                return dict(run_id=r["run_id"], step=r["step"])
        return None

    def failed_elsewhere(self, point):
        """The point failed in another process of this run (a failed row of its records or a child's failed_point)."""
        if point is None:
            return False
        for d in process_dirs(self.drive):
            if d.name == self.spec["process_id"]:
                continue
            sup = read_json_or_none(d / "supervisor.json") or {}
            if sup.get("run_id") != self.spec["run_id"]:
                continue
            for p in process_records(d):
                for r in (read_json_or_none(p) or {}).get("rows") or []:
                    if r.get("status") == "failed" and r.get("run_id") == point["run_id"] and \
                            r.get("step") == point["step"]:
                        return True
            if any(c.get("failed_point") == point for c in sup.get("children") or []):
                return True
        return False

    def close(self, closing, note, flag=None):
        if flag is not None:
            kind, why, extra = flag
            self.sup["flags"].append(write_flag(self.drive, kind, why, run_id=self.spec["run_id"],
                                                process_id=self.spec["process_id"], **extra))
        self.sup.update(status=closing, closing=closing, status_note=note, end_time=C.iso(), end_epoch=time.time())
        self.save()
        print(f"{C.iso()} process {self.spec['process_id']}: {closing}" + (f" ({note})" if note else ""), flush=True)

    def outcome(self, child, rec):
        if self.stop_kind == "user":
            return "stopped_by_user"
        if child["exit_code"] == 0 and rec is not None and rec.get("status") == "complete":
            return "complete"
        if rec is not None and rec.get("status") == "failed" and rec.get("exception_type") == "ValueError" and \
                SHA_MISMATCH_TEXT in (rec.get("exception_text") or ""):
            return "sha_mismatch"
        return "exception"

    def loop(self):
        k = 1
        while True:
            child, rec = self.run_child(k)
            out = self.outcome(child, rec)
            child["outcome"] = out
            if out == "complete":
                self.close("complete", None)
                return
            if out == "stopped_by_user":
                self.close("stopped_by_user", "a stop request was accepted")
                return
            if out == "sha_mismatch":
                point = self.failed_point(rec)
                child["failed_point"] = point
                self.close("consult", "a checkpoint's SHA-256 is not the plan's (止める条件 2)",
                           ("checkpoint_sha_mismatch", "the checkpoint's SHA-256 is not the plan's ckpt_sha256",
                            dict(step=None if point is None else point["step"])))
                return
            point = self.failed_point(rec)
            child["failed_point"] = point
            where = (f"{child.get('exception_type')} at {child.get('exception_where')}" if child.get("exception_type")
                     else f"signal {child['signal']}" if child["signal"] else
                     f"exit code {child['exit_code']}, record status {child['record_status']}")
            child["ended_as"] = where
            if k == 1 and not self.failed_elsewhere(point):
                child["retry_next"] = True
                self.save()
                print(f"{C.iso()} child a1 ended as an exception ({where}); the same plan once more", flush=True)
                k = 2
                continue
            self.close("consult", f"the child ended as an exception ({where})",
                       ("estimate_failed_twice", f"the estimate ended as an exception twice ({where})",
                        dict(step=None if point is None else point["step"])))
            return

    def run(self):
        """todo4_run's Supervisor.run with the children of one estimate process."""
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        def on_term(signum, _frame):
            self.signals.append(dict(signal=signal.Signals(signum).name, at=C.iso()))
            if len(self.signals) == 1:
                raise TC.ExternalStop(signal.Signals(signum).name)
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGHUP, on_term)
        self.spec["supervisor_pid"] = self.sup["supervisor_pid"] = os.getpid()
        self.save()
        self.sync = Syncer(self)
        sampler = Sampler(self.pdir / "nvidia_smi.csv", TC.tv("SMI_S"))
        error = None
        try:
            sampler.start()
            self.sync.start()
            self.loop()
        except TC.ExternalStop as e:
            error = f"the supervisor received {e}"
        except BaseException as e:  # noqa: BLE001 - any failure of the tool closes the process as tool_error
            error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            signal.signal(signal.SIGTERM, lambda s, f: self.signals.append(dict(signal="SIGTERM", at=C.iso())))
            signal.signal(signal.SIGHUP, lambda s, f: self.signals.append(dict(signal="SIGHUP", at=C.iso())))
            if self.proc is not None and self.proc.poll() is None:
                self.spec["stop_tree_finally"] = TC.stop_tree(self.proc.pid, reap=self.proc.poll)
            if self.sup.get("status") == "running":
                try:
                    self.close("tool_error", error or "the supervisor ended with the process open",
                               ("supervisor_lost", f"the supervisor ended without closing the process ({error})", {}))
                except Exception as e:  # noqa: BLE001
                    print(f"closing the process failed: {e}", flush=True)
            sampler.stop()
            self.spec.update(status="ended", ended_at=C.iso(), error=error, signals=self.signals,
                             nvidia_smi_failures=sampler.failures, drive_failures=self.sync.failures,
                             drive_errors_last=self.sync.errors)
            self.save()
            print(f"{C.iso()} process {self.spec['process_id']} ended" + (f": {error}" if error else ""), flush=True)
            self.sync.stop()
            try:
                TC.copy_folder(self.pdir, self.drive_pdir)
            except Exception as e:  # noqa: BLE001
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo5_run.py watch` copies it again", flush=True)
        return 0


# ----------------------------------------------------------------------------- watch, stop, classify (2.10)

def watch_lines(t5, pid):
    pdir = local_pdir(pid)
    local = (pdir / "supervisor.json").is_file()
    sup = C.read_json(pdir / "supervisor.json") if local else read_json_or_none(processes_root(t5) / pid /
                                                                                  "supervisor.json")
    if sup is None:
        raise C.ToolError(f"process {pid} has no supervisor record here or on Drive")
    spec = read_json_or_none(pdir / "process.json") if local else None
    ended = (spec or {}).get("status") == "ended" if local else sup.get("status") != "running"
    lines, now = [], time.time()
    for ch in sup.get("children") or []:
        rec = read_json_or_none(processes_root(t5) / pid / ch["record"]) or {}
        rows = rec.get("rows") or []
        done = sum(1 for r in rows if r.get("status") in DONE_STATUSES)
        n = rec.get("n_rows") if rec.get("n_rows") is not None else sup.get("n_plan_rows")
        mems = [(r.get("gpu_memory") or {}).get("max_allocated") for r in rows]
        mems = [m for m in mems if isinstance(m, int)]
        secs = (ch.get("ended_epoch") or now) - ch["started_epoch"]
        status = ch.get("outcome") or rec.get("status") or "starting"
        lines.append(f"{pid} a{ch['index']}: {status}, 点 {done}/{n}, {secs:.0f} s, GPUメモリの最大 "
                     f"{max(mems) if mems else '-'} bytes, やり直し {'yes' if ch.get('retry') else 'no'}")
    lines.append(f"{pid}: {sup.get('status')}" + (f"（印 {', '.join(sup['flags'])}）" if sup.get("flags") else ""))
    return lines, ended


def watch(t5, pid):
    """Copied from todo4_run.py and changed (one estimate process)."""
    if pid is None:
        if not current_file().exists():
            raise C.ToolError("no process was started in this runtime")
        pid = current_file().read_text().strip()
    while True:
        lines, done = watch_lines(t5, pid)
        say(*lines)
        if done:
            if local_pdir(pid).is_dir() and TC.drive_mounted():
                TC.copy_folder(local_pdir(pid), processes_root(t5) / pid)
            say("the process has ended")
            return 0
        time.sleep(TC.tv("WATCH_S"))


def stop_request(t5, pid):
    """Copied from todo4_run.py and changed: a stop request to this runtime's supervisor of process pid."""
    sup = read_json_or_none(local_pdir(pid) / "supervisor.json")
    if sup is None or sup.get("status") != "running":
        raise C.ToolError(f"process {pid} is not running in this runtime; nothing is requested")
    req = dict(id=os.urandom(6).hex(), requested_at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id())
    path = local_pdir(pid) / "stop_request.json"
    try:
        with open(path, "x") as f:
            f.write(C.json_text(req))
    except FileExistsError:
        raise C.ToolError(f"{path} still waits for the supervisor") from None
    try:
        TC.drive_copy(path, processes_root(t5) / pid / "stop_requests" / f"{req['id']}.json")
    except C.ToolError as e:
        print(f"WARNING: the copy to Drive failed ({e}); the supervisor still sees the request", file=sys.stderr)
    say(f"stop requested for process {pid} at {req['requested_at']} (id {req['id']}); it closes stopped_by_user "
        "without a retry")
    return 0


def alive_todo5(pid, rid):
    return C.alive_here(pid, rid) or C.alive_here(pid, "todo5_run") or C.alive_here(pid, "todo5_estimate")


def classify(t5, pid, now=None):
    """Copied from todo4_run.py and changed: Drive's supervisor record of process pid, still running, closed by
    exp07_common.classify_ledger's rule (from any runtime); tool_error also writes supervisor_lost."""
    path = processes_root(t5) / pid / "supervisor.json"
    if not path.exists():
        raise C.ToolError(f"{path} does not exist")
    sup = C.read_json(path)
    if sup.get("status") != "running":
        raise C.ToolError(f"process {pid} has status {sup.get('status')}, not running; it is not changed")
    status, evidence = C.classify_ledger(sup, now=time.time() if now is None else now, current_runtime=C.runtime_id(),
                                         alive=alive_todo5)
    sup.update(status=status, closing=status, status_note=f"classified: {evidence['rule']}", classify_evidence=evidence,
               classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(), classified_by_boot_id=C.boot_id(),
               end_time=C.iso(), end_epoch=time.time())
    if status == "tool_error":
        sup.setdefault("flags", []).append(write_flag(
            t5, "supervisor_lost", "the supervisor is gone in the runtime that started it, the process not closed",
            run_id=sup.get("run_id"), process_id=pid))
    text = C.json_text(sup)
    TC.drive_write(path, text)
    local = local_pdir(pid)
    if (local / "supervisor.json").is_file():
        C.write_checked(local / "supervisor.json", text)
        spec = read_json_or_none(local / "process.json")
        if spec is not None and spec.get("status") != "ended":
            spec.update(status="ended", ended_at=C.iso(), error=f"classified {status}")
            C.write_checked(local / "process.json", C.json_text(spec))
            TC.drive_write(processes_root(t5) / pid / "process.json", C.json_text(spec))
    return status


# ----------------------------------------------------------------------------- drivecheck and finish-check (2.10)

def writer_boots(t5):
    """{estimates/<run_id>/<point prefix name>: the boot id of the supervisor of the process whose record marked the
    point estimated (or non-finite)}."""
    out = {}
    for d in process_dirs(t5):
        boot = (read_json_or_none(d / "supervisor.json") or {}).get("boot_id")
        for p in process_records(d):
            for r in (read_json_or_none(p) or {}).get("rows") or []:
                if r.get("status") in ("estimated", "nonfinite_weights") and r.get("prefix"):
                    pre = Path(r["prefix"])
                    out[f"estimates/{pre.parent.name}/{pre.name}"] = boot
    return out


def drivecheck_targets(t5):
    """(a) every file a .sha256.json under estimates/ names, (b) each existing analysis's out/manifest.json and its
    outputs, (c) the files a first check's record.json lists: [{file, want, writer_boot_id, part}]."""
    out = []
    boots = writer_boots(t5)
    root = estimates_root(t5)
    for sf in sorted(root.glob("*/*.sha256.json")) if root.is_dir() else []:
        shas = read_json_or_none(sf)
        prefix = f"estimates/{sf.parent.name}/{sf.name[:-len('.sha256.json')]}"
        for name, sha in sorted((shas or {}).items()):
            out.append(dict(part="estimates", file=rel(t5, sf.parent / name), want=sha,
                            writer_boot_id=boots.get(prefix)))
    for kind in ("figA", "figB"):
        for folder in analysis_folders(t5, kind):
            if not analysis_ok(folder):
                continue
            rr = C.read_json(folder / "run_record.json")
            man = C.read_json(folder / "out" / "manifest.json")
            out.append(dict(part=kind, file=rel(t5, folder / "out" / "manifest.json"), want=rr["manifest_sha256"],
                            writer_boot_id=rr.get("boot_id")))
            for name, sha in sorted(man["outputs"].items()):
                out.append(dict(part=kind, file=rel(t5, folder / "out" / name), want=sha,
                                writer_boot_id=rr.get("boot_id")))
    for folder, rec in first_checks(t5):
        for name, sha in sorted(((rec or {}).get("files") or {}).items()):
            out.append(dict(part="first_check", file=rel(t5, folder / name), want=sha,
                            writer_boot_id=rec.get("boot_id")))
    return out


def drivecheck(t5):
    """Copied from todo4_run.py and changed (the request's sec. 2.10): the files of drivecheck_targets read back from
    Drive; one written from this machine's boot id is listed as not checkable here."""
    global SHA_CACHE_ON
    SHA_CACHE_ON = False
    TC.require_drive()
    here = C.boot_id()
    if here is None:
        raise C.Refused("this machine's boot id cannot be read: no file can be told apart from this VM's")
    t0 = time.time()
    files, unchecked = [], []
    for f in drivecheck_targets(t5):
        if f["writer_boot_id"] == here:
            unchecked.append(f["file"])
            files.append(dict(f, result="not_checkable_here"))
            continue
        path = Path(t5) / f["file"]
        if not path.is_file():
            files.append(dict(f, result="missing"))
            continue
        sha = C.sha256_file(path)
        files.append(dict(f, result="match" if sha == f["want"] else "mismatch", have=sha))
    counts = {k: sum(1 for f in files if f["result"] == k) for k in ("match", "mismatch", "missing",
                                                                      "not_checkable_here")}
    checked = [f for f in files if f["result"] != "not_checkable_here"]
    folder = new_folder(setup_root(t5), prefix="drivecheck_")
    rec = dict(record_id=folder.name, role="drivecheck", experiment=EXPERIMENT, group=GROUP, status="complete",
               started_at=C.iso(), at=C.iso(), runtime_id=C.runtime_id(), boot_id=here, test_mode=C.test_mode(),
               commit=TC.commit(), counts=counts, n_files=len(files), not_checkable=unchecked,
               n_not_checkable=len(unchecked), not_checkable_reason="written from this machine's boot id",
               checked_all_match=bool(checked) and all(f["result"] == "match" for f in checked),
               every_file_checked=not unchecked, seconds=time.time() - t0, files=files)
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    say(f"drivecheck: 一致 {counts['match']}、食い違い {counts['mismatch']}、ない {counts['missing']}、ここでは確かめ"
        f"られない {counts['not_checkable_here']}; 確かめたものが全部合う {rec['checked_all_match']}"
        f"（setup/{folder.name}/record.json）")
    return 0 if rec["checked_all_match"] else 1


def finish_check(t5):
    """Copied from todo4_run.py and changed: no todo5 process here; each local supervisor record closed and its Drive
    copy the same (the W&B fields left out); this runtime's open session only noted (the unattended section closes it
    from the next runtime)."""
    why, notes = [], []
    here = processes_here()
    if here:
        why.append(f"todo5 processes still run here: {here}")
    root = C.supervisor_root()
    for pdir in sorted(root.glob("todo5_process_*")) if root.is_dir() else []:
        pid = pdir.name[len("todo5_process_"):]
        for name in ("process.json", "supervisor.json"):
            local = read_json_or_none(pdir / name)
            if local is None:
                continue
            if name == "supervisor.json" and local.get("status") == "running":
                why.append(f"process {pid}: its supervisor record is still running")
            dst = read_json_or_none(processes_root(t5) / pid / name)
            if dst is None or not same_but_wandb(local, dst):
                why.append(f"process {pid}: Drive's {name} is not the local one, W&B fields left out (watch copies it "
                           "again)")
    rid = C.runtime_id()
    for s in TC.open_sessions(t5):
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

def parse(argv):
    """Copied from todo4_run.py and changed (todo5's commands)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session")
    ss = s.add_subparsers(dest="what", required=True)
    b = ss.add_parser("begin")
    b.add_argument("--units", required=True, type=units_arg)
    b.add_argument("--read-at", required=True, type=read_at_arg)
    b.add_argument("--appendix", action="store_true")
    u = ss.add_parser("units")
    u.add_argument("--units", required=True, type=units_arg)
    q = ss.add_parser("purchase")
    q.add_argument("--units-added", required=True, type=units_arg)
    e = ss.add_parser("end")
    e.add_argument("--units", required=True, type=units_arg)
    e.add_argument("--session")
    e.add_argument("--from-other-runtime", action="store_true")
    subs = [b, u, q, e]
    for name in ("probe", "next", "drivecheck", "finish-check"):
        subs.append(sub.add_parser(name))
    p = sub.add_parser("setup")
    p.add_argument("--cpu", action="store_true")
    subs.append(p)
    for name in ("figa", "first-check"):
        p = sub.add_parser(name)
        p.add_argument("--units-now", required=True, type=units_arg)
        subs.append(p)
    p = sub.add_parser("start")
    p.add_argument("run")
    p.add_argument("--units-now", required=True, type=units_arg)
    subs.append(p)
    p = sub.add_parser("figb")
    p.add_argument("--scope", required=True, choices=SCOPES)
    p.add_argument("--units-now", required=True, type=units_arg)
    subs.append(p)
    p = sub.add_parser("watch")
    p.add_argument("--process")
    subs.append(p)
    for name in ("stop", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--process", required=True)
        subs.append(p)
    p = sub.add_parser("resolve")
    p.add_argument("flag")
    p.add_argument("--note", required=True)
    subs.append(p)
    sv = sub.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for p in subs:
        p.add_argument("--root")
        p.add_argument("--drive")
    return ap.parse_args(argv)


def note_exception(t5, args, e):
    """The request's sec. 1: any other exception: its type on the screen, its text in the session's items."""
    where = getattr(args, "cmd", "?") + (f" {args.what}" if getattr(args, "what", None) else "")
    kept = False
    try:
        kept = session_item(t5, dict(item=where, at=C.iso(), exception=f"{type(e).__name__}: {e}",
                                     traceback=traceback.format_exc()[-3000:]))
    except Exception:  # noqa: BLE001 - the screen line is still printed
        kept = False
    name = getattr(e, "filename", None)
    shown = f"{type(e).__name__}" + (f" ({Path(name).name})" if name else "")
    print(f"ERROR: {shown}; " + (ITEMS_NOTE if kept else "no open session of this runtime holds the text"),
          file=sys.stderr)


def main(argv=None):
    """Copied from todo4_run.py and changed (todo5's commands)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse(argv)
    if args.cmd == "supervise":
        return Supervisor(args.process).run()
    root = Path(args.root) if getattr(args, "root", None) else default_root()
    t5 = Path(args.drive) if getattr(args, "drive", None) else root / "todo5"
    try:
        if args.cmd == "probe":
            return probe_command()
        if args.cmd == "session":
            TC.require_drive()
            if args.what == "begin":
                s = session_begin(root, t5, args.units, args.read_at, args.appendix)
                say(f"session {s['session_id']} opened; runtime id {s['runtime_id']}, boot id {s['boot_id']}, "
                    f"{s['runtime_kind']}" + ("; appendix session" if s["appendix"] else ""))
            elif args.what == "units":
                s = session_add(t5, "units", args.units)
                say(f"session {s['session_id']}: units reading written")
            elif args.what == "purchase":
                s = session_purchase(t5, args.units_added)
                say(f"session {s['session_id']}: purchase written")
            else:
                if bool(args.session) != args.from_other_runtime:
                    raise C.ToolError("--session and --from-other-runtime go together")
                s = session_end(t5, args.units, args.session, args.from_other_runtime)
                say(f"session {s['session_id']} closed")
            return 0
        if args.cmd == "setup":
            rec = setup(root, t5, args.cpu)
            say(f"setup {rec['role']}: {'合格' if rec['status'] == 'complete' else '不合格'}"
                f"（setup/{rec['record_id']}/record.json）")
            if rec.get("error"):
                say(f"理由: {rec['error']}")
            if rec.get("probe"):
                say(f"GPU {rec['probe'].get('gpu_name')}, torch {rec['probe'].get('torch')}")
            if rec.get("versions"):
                say("versions: " + ", ".join(f"{k} {rec['versions'].get(k)}" for k in ("numpy", "matplotlib", "torch")))
            return 0 if rec["status"] == "complete" else 1
        if args.cmd == "next":
            TC.require_drive()
            return next_command(root, t5)
        if args.cmd == "figa":
            return figa_command(args, root, t5)
        if args.cmd == "first-check":
            return first_check(args, root, t5)
        if args.cmd == "start":
            return start(args, root, t5)
        if args.cmd == "figb":
            return figb_command(args, root, t5)
        if args.cmd == "watch":
            try:
                return watch(t5, args.process)
            except KeyboardInterrupt:
                say("the display stopped; the process goes on")
                return 0
        if args.cmd == "stop":
            return stop_request(t5, args.process)
        if args.cmd == "classify":
            TC.require_drive()
            say(f"{args.process}: {classify(t5, args.process)}")
            return 0
        if args.cmd == "resolve":
            TC.require_drive()
            return resolve(t5, args.flag, args.note)
        if args.cmd == "drivecheck":
            return drivecheck(t5)
        if args.cmd == "finish-check":
            TC.require_drive()
            return finish_check(t5)
    except C.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except C.ToolError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, StopIteration) as e:
        note_exception(t5, args, e)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
