"""exp07 TODO4 on Colab (todo/todo4.md, v4, approved 2026-12-25 12:03 EST): production's sessions, preparation, next
step, decisions, acks, group starts, the groups' supervisor and checks (the part 14b request of 2026-12-25, sec. 4).
Standard library only: torch is used only in the process it starts (exp07_group.py, which torchrun runs).

    python -u todo4_run.py probe
    python -u todo4_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces>
    python -u todo4_run.py session units --units <left>
    python -u todo4_run.py session purchase --units-added <units>
    python -u todo4_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo4_run.py setup
    python -u todo4_run.py close-setup --record <record_id> --note <why>
    python -u todo4_run.py next
    python -u todo4_run.py decide
    python -u todo4_run.py ack <stopping_check|aux_rule> --note <the user's words>
    python -u todo4_run.py start <l<line>_b<batch> or group_id> --units-now <left>
    python -u todo4_run.py watch [--process <id>]
    python -u todo4_run.py stop --run-id <run_id>
    python -u todo4_run.py classify --run-id <run_id>
    python -u todo4_run.py drivecheck
    python -u todo4_run.py finish-check
    (each takes --drive <dir>; default /content/drive/MyDrive/optim-cbs/exp07/todo4)

The records: groups in <drive>/groups/<group_id>/ (exp07_group.py's, and the supervisor's process files in its
supervisor/process_<id>/), runs in <drive>/<run_id>/, decisions, acks and the cost table in <drive>/decisions/,
summaries in <drive>/check/, sessions in <drive>/sessions/, the trash readings in <drive>/trash/trash_<UTC>.json and
the local deletions in <drive>/local_deletions/deleted_<UTC>.json (a name there is never written over), setup and
drivecheck records in <drive>/exp07-todo4-<role>_<gpu>_a<k>/record.json.

next prints todo4_rules.next_step over the records: the groups (state.json, plan.jsonl's drive_stop after the last
process_start), the decisions and the acks. decide computes every decision whose "when" holds and writes each once
with its inputs (the groups, their state.json SHA-256s and the numbers used); a file there is compared (same or
differs; differs stops for a talk, exit code 1). ack writes decisions/ack_<name>.json once, only when next asks for it.

close-setup (部分16の依頼（2026-12-27）, sec. 2.1) closes a setup record that an interrupted setup left running, from
another VM than the one that wrote it (a CPU runtime will do: no GPU, probe or open session is needed): its status
becomes interrupted and closed is added, nothing else in it changes. setup itself is as it was.

start checks, in the request's order, and starts nothing when one fails (each failure from step 2 on is written into
the session's items): (1) the repository is this tool's commit (outside the test mode) and no todo4 process runs here;
(2) an open session of this runtime, with a units reading "start <group_id>" that stays even when a later check
refuses; (3) setup passed in this runtime; (4) next_step starts this group; (5) the probe and the A100; (6) the cost:
todo4_rules.cost_check over the sessions' units, the groups' units (group_units), the decisions, and the A100 sessions
begun; refused when it is not ok or --units-now is less than this group's counted units; (7) the trash, once, at the
first start after the first complete run with resume states has its slots blanked with every file ok: 10 minutes
after its blank row, the Drive API lists the trashed files whose parent is its resume/ folder (any is a talk; a reading
that found one refuses every later start); (8) Drive's storageQuota usage, unreadable or 350 x 10^9 bytes or more
refuses; (9) the local checkpoints ckpt/*.pt of the runs of this runtime's ended processes whose last local
mirror_log.jsonl row is ok with the same SHA-256 are deleted (nothing on Drive, nothing in resume/), then less than
40 GB free refuses; (10) the five input files read again (SHA-256 and production's values as setup's), and group.json
as Drive's bytes when it is there, else todo4_items.group_json; (11) the process's inputs (todo4_items.process_inputs
with step 8's reading; the first check's S_ref for line 3/524,288 only); (12) the group process under a detached
supervisor, then a group_start reading in the session (the units and time of step 2).

The supervisor (one group process) reads the group's plan.jsonl on the Drive mount, never the Drive API: its rows
after the process_start row whose argv names this start's inputs file. A run row's ledger opens when the run's
config.json appears in the local runs root; a resume row's old interrupted ledger opens again once train_exp07's
exp07_resume_select: line chose a slot (an old ledger still running is first closed as interrupted when this process's
classified row says so); a resume_refused row is added to the old ledger (commit 32: an old ledger still running is
first closed as interrupted in the same way when this process's classified row says so, and one still running without
that row stays running and goes into the process's errors). Ledgers close at
their end.json (with its common); at the process's end the runs without one close with this process's classified
status, else as todo3's supervisor does, and the process's process_end row is recorded (or that there is none).

Imported unchanged from todo1_run.py: probe, probe_command, units_arg, read_at_arg, gpu_state, Sampler, Syncer,
last_step_line, drive_api_folder, DRIVE_AUTH_HINT, drivecheck_files, this_gpu, and Supervisor's live_pid,
local_ledger, save_spec, write_ledger, close_ledger, end_record, heartbeat and stop_requests. Imported unchanged from
todo2_run.py: session_units, per_hour, gpu_name_of, run_boot_ids. Imported unchanged from todo3_run.py: drive_parts,
api_folder, api_list, setup_data, decision_path, write_once, without_wandb, same_but_wandb, new_file, states_text.
Copied from todo3_run.py and changed in their names (exp07-todo3 -> exp07-todo4, todo3/ -> todo4/, todo3_run ->
todo4_run) and as noted in each docstring: current_session, record_folders, new_record_folder, records,
session_begin, session_add, session_purchase, session_end, api_service, drive_quota, processes_here, setup,
this_setup, setup_problems, ledger_template, start, launch, select_line, Supervisor, local_ledgers, repush, watch_line,
watch, stop_request, classify, drivecheck, finish_check, parse and main.
"""
import argparse
import json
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
    """Imported unchanged from todo3_run.py."""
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
R3 = _load("todo3_run", "exp07_todo3_run_tool")
TC = R1.TC
C = TC.C
I4 = _load("todo4_items", "exp07_todo4_items")
R4 = _load("todo4_rules", "exp07_todo4_rules")

THIS = Path(__file__).resolve()
GROUP_PY = HERE / "exp07_group.py"
TRAIN = HERE / "train_exp07.py"
EXIT_REFUSED = 3
REOPEN = ("interrupted",)  # the old ledger a resume opens again (todo4.md 止める条件 2)
W_FIELDS = ("wandb_status", "wandb_url", "wandb_error")
TIMES4 = dict(TRASH_WAIT_S=600.0, TRASH_EVERY_S=10.0)  # todo4.md 止める条件 6: 10 minutes after the blank row
SLOT_FILES = ("state_a.pt", "state_b.pt")
STOP_NOTE = ("none per run: todo4.md stops production before a group when the units used plus the remaining estimate "
             "are over 340 (start's cost check)")
ACK_NAMES = R4.ACKS
CHILD_ARGS = ("--on-nonfinite", "next_run", "--state-every-minutes", str(I4.STATE_MINUTES))

probe = R1.probe
probe_command = R1.probe_command
units_arg, read_at_arg = R1.units_arg, R1.read_at_arg
gpu_state = R1.gpu_state
Sampler, Syncer = R1.Sampler, R1.Syncer
last_step_line = R1.last_step_line
drive_api_folder, DRIVE_AUTH_HINT = R1.drive_api_folder, R1.DRIVE_AUTH_HINT
drivecheck_files = R1.drivecheck_files
this_gpu = R1.this_gpu
session_units, per_hour = R2.session_units, R2.per_hour
gpu_name_of, run_boot_ids = R2.gpu_name_of, R2.run_boot_ids
drive_parts, api_folder, api_list = R3.drive_parts, R3.api_folder, R3.api_list
setup_data = R3.setup_data  # stage 2's and stage 3's data steps; the tests replace it
decision_path, write_once = R3.decision_path, R3.write_once
without_wandb, same_but_wandb = R3.without_wandb, R3.same_but_wandb
new_file, states_text = R3.new_file, R3.states_text


# ----------------------------------------------------------------------------- paths, names and test values

def default_drive():
    """MyDrive/optim-cbs/exp07/todo4: the mirror of the runs and every TODO4 record."""
    return TC.exp07_drive() / "todo4"


def current_file():
    return C.tmp_dir() / "todo4_current_process"


def decisions_dir(drive):
    return Path(drive) / "decisions"


def groups_root(drive):
    return Path(drive) / "groups"


def group_dir(drive, gid):
    return groups_root(drive) / gid


def trash_dir(drive):
    return Path(drive) / "trash"


def deletions_dir(drive):
    return Path(drive) / "local_deletions"


def tv4(name):
    """todo4.md's trash wait (and its reading interval); EXP07_TEST_<name> replaces one in test mode only."""
    if C.test_mode() and os.environ.get(f"EXP07_TEST_{name}"):
        return float(os.environ[f"EXP07_TEST_{name}"])
    return TIMES4[name]


def input_files():
    """todo4_items.INPUT_FILES; in test mode EXP07_TEST_TODO4_INPUT_FILES (JSON, {name: {path, sha256}}) replaces
    them."""
    if C.test_mode() and os.environ.get("EXP07_TEST_TODO4_INPUT_FILES"):
        return json.loads(os.environ["EXP07_TEST_TODO4_INPUT_FILES"])
    return I4.INPUT_FILES


def _shrink_spec():
    if C.test_mode() and os.environ.get("EXP07_TEST_TODO4_SHRINK"):
        return json.loads(os.environ["EXP07_TEST_TODO4_SHRINK"])
    return None


def shrink_group(g):
    """Test mode only: EXP07_TEST_TODO4_SHRINK (JSON: batch_tokens, microbatch_seqs, val_microbatch_seqs,
    token_cap_steps, common_steps) makes a group small; its group_id, line, LR points and the rest stay production's.
    Outside the test mode a group is never changed."""
    s = _shrink_spec()
    if s is None:
        return g
    out = dict(g, batch_tokens=s["batch_tokens"], microbatch_seqs=s["microbatch_seqs"],
               token_cap=s["token_cap_steps"] * s["batch_tokens"])
    if g["seed2_common_tokens"] is not None:
        out["seed2_common_tokens"] = s["common_steps"] * s["batch_tokens"]
    out["run_template"] = dict(g["run_template"], val_microbatch_seqs=s["val_microbatch_seqs"])
    return out


def free_disk_bytes():
    """The local disk's free bytes where the runs are written (tests replace it)."""
    root = C.runs_root() if C.runs_root().exists() else C.content()
    return shutil.disk_usage(root).free


def parse_group(text):
    """(line, batch) of l<line>_b<batch> or of a group_id; ValueError for any other name."""
    name = text[len(I4.PREFIX):] if text.startswith(I4.PREFIX) else text
    m = re.fullmatch(r"l([0-9])_b([0-9]+)", name)
    if m is None:
        raise ValueError(f"{text!r} is not l<line>_b<batch> or {I4.PREFIX}l<line>_b<batch>")
    key = (int(m.group(1)), int(m.group(2)))
    I4.group_id(*key)  # ValueError for a line or batch that is not production's
    return key


def gname(key):
    return f"l{key[0]}_b{key[1]}"


def is_run(name):
    return I4.parse_run_id(name) is not None


# ----------------------------------------------------------------------------- sessions (todo3_run's)

def current_session(drive):
    """Copied from todo3_run.py (the command's name)."""
    rid = C.runtime_id()
    mine = [s for s in TC.open_sessions(drive) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open session of this runtime ({rid}); run `todo4_run.py session begin` first (open "
                          f"sessions: {[s['session_id'] for s in TC.open_sessions(drive)]})")
    return mine[0]


def session_begin(drive, units, read_at):
    """Copied from todo3_run.py."""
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
    state = gpu_state()
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=C.boot_id(), test_mode=C.test_mode(),
                opened_at=C.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                gpu_name=state.get("gpu_name"), gpu_kind=gpu_name_of(C.gpu_kind(state.get("gpu_name"))),
                readings=[TC.reading("start", units, read_at=read_at)], purchases=[], items=[], closed=False)
    TC.drive_write(TC.session_path(drive, sid), C.json_text(sess), create=True)
    return sess


def session_add(drive, kind, units, **extra):
    """Copied from todo3_run.py."""
    sess = current_session(drive)
    sess["readings"].append(TC.reading(kind, units, **extra))
    TC.save_session(drive, sess)
    return sess


def session_purchase(drive, added):
    """Copied from todo3_run.py."""
    sess = current_session(drive)
    sess["purchases"].append(dict(units_added=added, at=C.iso(), epoch=time.time()))
    TC.save_session(drive, sess)
    return sess


def session_end(drive, units, sid=None, other=False):
    """Copied from todo3_run.py."""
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


def production_used(drive):
    """todo4.md "費用の規則": production's units used, from its sessions (stages 1 to 3's way of counting)."""
    return TC.used_so_far(TC.sessions(drive))


def refusal_item(drive, gid, step, reason, **extra):
    """A refused start written into this runtime's open session (nothing is written when there is none)."""
    try:
        sess = current_session(drive)
    except C.ToolError:
        return
    sess.setdefault("items", []).append(dict(item=f"start {gid}", at=C.iso(), refused=step, reason=reason, **extra))
    TC.save_session(drive, sess)


# ----------------------------------------------------------------------------- records (todo3_run's)

def record_folders(drive, role, gpu=None):
    """Copied from todo3_run.py (todo4's names: a production run id is never a record)."""
    pat = f"{I4.PREFIX}{role}_" + (f"{gpu}_" if gpu else "") + "a*"
    out = []
    for p in sorted(Path(drive).glob(pat)):
        tail = p.name.rpartition("_a")[2]
        if p.is_dir() and tail.isdigit() and not is_run(p.name) and (p / "record.json").exists():
            out.append((int(tail), p))
    return [p for _, p in sorted(out)]


def new_record_folder(drive, role, gpu=None):
    """Copied from todo3_run.py: the next free folder exp07-todo4-<role>[_<gpu>]_a<k>."""
    pat = f"{I4.PREFIX}{role}_" + (f"{gpu}_" if gpu else "")
    nums = [int(p.name.rpartition("_a")[2]) for p in Path(drive).glob(pat + "a*")
            if p.is_dir() and p.name.rpartition("_a")[2].isdigit() and not is_run(p.name)]
    k = max(nums, default=0) + 1
    return Path(drive) / f"{pat}a{k}", k


def records(drive, role):
    """Copied from todo3_run.py: every record of a role, oldest first by its attempt."""
    out = []
    for p in Path(drive).glob(f"{I4.PREFIX}{role}_*"):
        tail = p.name.rpartition("_a")[2]
        if p.is_dir() and tail.isdigit() and not is_run(p.name) and (p / "record.json").exists():
            out.append((int(tail), p.name, C.read_json(p / "record.json"), p))
    return [(p, r) for _, _, r, p in sorted(out, key=lambda t: (t[0], t[1]))]


def production_runs(drive):
    """Every production run on Drive with a supervisor ledger, by name."""
    return sorted(p.name for p in Path(drive).glob(f"{I4.PREFIX}*") if p.is_dir() and is_run(p.name)
                  and (p / "supervisor" / "ledger.json").exists())


# ----------------------------------------------------------------------------- the Drive API (this process only)

def api_service():
    """Copied from todo3_run.py: the Drive API (read only), after the kernel allowed it (cell 0-2b); tests replace
    this function."""
    try:
        from googleapiclient.discovery import build
        return build("drive", "v3", cache_discovery=False)
    except Exception as e:  # the credentials or the package: the kernel has not allowed the access
        raise C.ToolError(f"Drive APIを読めない（{type(e).__name__}: {e}）。{DRIVE_AUTH_HINT}") from e


def drive_quota():
    """Copied from todo3_run.py (this module's api_service): Drive's storageQuota; the API's Drive must hold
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


def quota_reading(quota):
    """todo4.md 止める条件 5: storageQuota's usage (an integer; ToolError when it cannot be read) and the other two."""
    try:
        usage = int(quota["usage"])
    except (KeyError, TypeError, ValueError) as e:
        raise C.ToolError(f"storageQuota.usage cannot be read from {quota!r} ({type(e).__name__}: {e})") from e
    return dict(usage=usage, usageInDrive=quota.get("usageInDrive"), usageInDriveTrash=quota.get("usageInDriveTrash"),
                read_at=C.iso())


# ----------------------------------------------------------------------------- the inputs

def read_inputs(drive):
    """The five input files under the parent of drive (part 14b, sec. 4.2 1 and 2): each SHA-256 that of
    input_files(), then todo4_items.production_values and read_cost_table. ToolError or ValueError when one fails."""
    root = Path(drive).parent
    files, docs = {}, {}
    for name, spec in input_files().items():
        path = root / spec["path"]
        if not path.is_file():
            raise C.ToolError(f"{name}: {path} does not exist")
        raw = path.read_bytes()
        sha = C.sha256_bytes(raw)
        if sha != spec["sha256"]:
            raise C.ToolError(f"{name}: {path} has SHA-256 {sha}, not {spec['sha256']} (todo4_items.INPUT_FILES)")
        files[name] = dict(path=spec["path"], sha256=sha)
        docs[name] = json.loads(raw)
    if sorted(files) != sorted(I4.INPUT_FILES):
        raise C.ToolError(f"the input files are {sorted(files)}, not {sorted(I4.INPUT_FILES)}")
    values = I4.production_values(docs["stage2_summary"], docs["stage3_summary"], docs["target"],
                                  docs["common_tokens"])
    table = I4.read_cost_table(docs["cost_table"])
    return dict(files=files, values=values, table=table, docs=docs)


def norm(x):
    """A value as its JSON file holds it (int keys as strings)."""
    return json.loads(C.json_text(x))


# ----------------------------------------------------------------------------- setup

def processes_here():
    """Copied from todo3_run.py: the todo4 processes of this runtime whose supervisor still lives."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("process_*/process.json")) if root.is_dir() else []:
        try:
            spec = C.read_json(p)
        except (OSError, ValueError):
            continue
        if spec.get("group") == I4.GROUP and spec.get("status") != "ended" and \
                C.alive_here(spec.get("supervisor_pid"), "todo4_run"):
            out.append(spec["process_id"])
    return out


def stage3_setup_record(drive):
    """Stage 3's last complete A100 setup record (todo3/), or None."""
    recs = [r for _, r in R3.records(Path(drive).parent / "todo3", "setup")
            if r.get("status") == "complete" and r.get("gpu") == I4.GPU]
    return recs[-1] if recs else None


def setup(drive):
    """Copied from todo3_run.py and changed (the part 14b request, sec. 4.2): the probe and the A100, stage 2's and 3's
    data steps (setup_data), then the five input files (SHA-256, production_values, read_cost_table), Drive's
    storageQuota usage (readable and below 350 x 10^9 bytes), the local free disk (read), the probe's pip freeze
    against stage 3's setup record (a difference is noted, not refused); any failure makes the record failed."""
    TC.require_drive()
    sess = current_session(drive)
    if processes_here():
        raise C.ToolError(f"todo4 processes still run here: {processes_here()}")
    info = probe()
    gpu = info.get("gpu_kind")
    if gpu != I4.GPU:
        raise C.Refused(f"setup runs on the A100 runtime only (todo4.md 固定する条件); this runtime's GPU is {gpu!r}")
    folder, k = new_record_folder(drive, "setup", gpu)
    rec = dict(record_id=folder.name, role="setup", gpu=gpu, attempt=k, experiment=I4.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), probe=info, commit=TC.commit(), revision=TC.REVISION, hf_repo=TC.HF_REPO,
               drive_limit_bytes=I4.DRIVE_LIMIT_BYTES, disk_min_bytes=I4.DISK_MIN_BYTES, steps=[], notes=[])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        if info["failures"]:
            raise C.ToolError("probe: " + "; ".join(info["failures"]))
        setup_data(rec)
        inp = read_inputs(drive)  # 1, 2
        rec.update(inputs=inp["files"], production_values=norm(inp["values"]), sources=inp["values"]["sources"],
                   cost_table_sha256=inp["files"]["cost_table"]["sha256"])
        rec["storage_quota"] = drive_quota()  # 3
        q = quota_reading(rec["storage_quota"])
        rec.update(drive_usage_bytes=q["usage"], drive_read_at=q["read_at"])
        if not R4.drive_ok(q["usage"]):
            raise C.ToolError(f"Drive's storageQuota usage {q['usage']} bytes is {I4.DRIVE_LIMIT_BYTES} or more "
                              "(todo4.md 止める条件 5)")
        rec["free_disk_bytes"] = free_disk_bytes()
        s3 = stage3_setup_record(drive)  # 4
        old = None if s3 is None else (s3.get("probe") or {}).get("pip_freeze_sha256")
        rec["pip_freeze"] = dict(now=info.get("pip_freeze_sha256"), stage3=old,
                                 stage3_record=None if s3 is None else s3.get("record_id"),
                                 same=None if old is None else old == info.get("pip_freeze_sha256"))
        if rec["pip_freeze"]["same"] is not True:
            rec["notes"].append(f"pip freeze {info.get('pip_freeze_sha256')} is not stage 3's setup record's "
                                f"{old} ({rec['pip_freeze']['stage3_record']}); noted, not refused")
        rec["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


def close_setup(drive, record, note):
    """部分16の依頼（2026-12-27）, sec. 2.1: a setup record left running (setup closes its record on an Exception only, so
    a KeyboardInterrupt leaves it running) becomes interrupted, with closed added and every other field as it was. A
    refusal writes nothing. A record of this VM's boot id is refused, since that setup may still be running; so is one
    when either boot id is unknown, since the two VMs cannot be told apart then."""
    TC.require_drive()
    if processes_here():
        raise C.ToolError(f"todo4 processes still run here: {processes_here()}")
    found = [(p, r) for p, r in records(drive, "setup") if p.name == record]
    if not found:
        raise C.ToolError(f"no setup record {record!r} in {drive}")
    folder, rec = found[0]
    if not note.strip():
        raise C.ToolError("the note is empty: write why the record is closed")
    if rec.get("status") != "running":
        raise C.ToolError(f"{record}: its status is {rec.get('status')!r}, not 'running'; only a running setup record "
                          "is closed")
    wrote, here = rec.get("boot_id"), C.boot_id()
    if not wrote:
        raise C.ToolError(f"{record}: it has no boot id, so the VM that wrote it cannot be told from this one")
    if here is None:
        raise C.ToolError(f"this machine's boot id cannot be read, so it cannot be told from {record}'s ({wrote})")
    if wrote == here:
        raise C.ToolError(f"{record}: written from this machine's boot id ({here}), so its setup may still be running; "
                          "close it from another runtime")
    rec["status"] = "interrupted"
    rec["closed"] = dict(by="close-setup", at=C.iso(), runtime_id=C.runtime_id(), boot_id=here, commit=TC.commit(),
                         note=note, previous_status="running")
    TC.drive_write(folder / "record.json", C.json_text(rec))
    print(f"{record}: closed as interrupted (written from boot {wrote}; closed from boot {here})")
    return 0


def this_setup(drive):
    """Copied from todo3_run.py: this runtime's last complete setup record, or None."""
    rid = C.runtime_id()
    mine = [r for _, r in records(drive, "setup") if rid is not None and r.get("runtime_id") == rid
            and r.get("status") == "complete"]
    return mine[-1] if mine else None


def setup_problems(drive):
    """Copied from todo3_run.py: why nothing may start here, or []."""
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


# ----------------------------------------------------------------------------- production's state

def group_records(drive):
    """{(line, batch): {state, marks, result, reason, drive_stop, group_id, state_sha256}} of every group folder on
    Drive (todo4_rules.next_step's groups and a little more)."""
    out = {}
    for line in I4.LINE_ORDER:
        for batch in I4.ALL_BATCHES:
            gid = I4.group_id(line, batch)
            gdir = group_dir(drive, gid)
            if not gdir.is_dir():
                continue
            st = C.read_json(gdir / "state.json") if (gdir / "state.json").is_file() else None
            plan = C.read_jsonl(gdir / "plan.jsonl")
            starts = [i for i, r in enumerate(plan) if r.get("kind") == "process_start"]
            after = plan[starts[-1] + 1:] if starts else []
            out[(line, batch)] = dict(
                state=None if st is None else st.get("state"), marks=[] if st is None else st.get("marks") or [],
                result=None if st is None else st.get("result"), reason=None if st is None else st.get("reason"),
                drive_stop=any(r.get("kind") == "drive_stop" for r in after), group_id=gid,
                state_sha256=C.sha256_file(gdir / "state.json") if st is not None else None)
    return out


def read_decisions(drive):
    """({name: value} of decisions/<name>.json, the names of decisions/ack_<name>.json)."""
    dec, acks = {}, []
    for name in R4.DECISIONS:
        p = decision_path(drive, name)
        if p.is_file():
            dec[name] = C.read_json(p)["value"]
    for name in ACK_NAMES:
        if (decisions_dir(drive) / f"ack_{name}.json").is_file():
            acks.append(name)
    return dec, acks


def production_state(drive):
    groups = group_records(drive)
    dec, acks = read_decisions(drive)
    return groups, dec, acks


def plan_info(drive, key, decisions):
    """What a start of the group would run: point_rule and has_aux, from Drive's group.json when it is there, else as
    start would build it."""
    gj = group_dir(drive, I4.group_id(*key)) / "group.json"
    if gj.is_file():
        g = C.read_json(gj)
        return dict(point_rule=g.get("point_rule"), has_aux=bool(g.get("after_selection")), source="group.json")
    pr = "all" if key[0] == 3 else ((decisions.get("stopping_check") or {}).get("point_rule") or "まだ決まっていない")
    return dict(point_rule=pr, has_aux=key in I4.AUX_ALWAYS or R4.aux_worked(decisions), source="as start builds it")


def running_ledgers(drive):
    """Production runs whose Drive ledger is still running (after a lost runtime: `classify --run-id`)."""
    return [rid for rid in production_runs(drive) if (TC.read_ledger(drive, rid) or {}).get("status") == "running"]


def step_lines(step, drive, decisions):
    kind = step["kind"]
    if kind == "start":
        key = step["group"]
        info = plan_info(drive, key, decisions)
        out = [f"next: start {gname(key)} ({I4.group_id(*key)}): "
               + ("it goes on (continue)" if step["continue"] else "a new group")
               + f"; point_rule {info['point_rule']}; auxiliary runs {'yes' if info['has_aux'] else 'no'} "
               f"({info['source']})",
               f"  run: !python -u todo4_run.py start {gname(key)} --units-now <the units left now>"]
    elif kind == "decide":
        out = [f"next: decide {', '.join(step['names'])}", "  run: todo4_run.py decide"]
    elif kind == "ack":
        out = [f"next: ack {', '.join(step['names'])} (the user's words are needed before line 2)"]
        out += [f"  run: todo4_run.py ack {n} --note \"<the user's words>\"" for n in step["names"]]
    elif kind == "talk":
        out = ["next: talk (start nothing; consult)"] + [f"  talk: {r}" for r in step["reasons"]]
    else:
        out = ["next: done (every group has started and is done): the summary, W&B and drivecheck on the CPU runtime"]
    out.append(f"  why: {step['why']}")
    out += [f"  note: {n}" for n in step["notes"]]
    return out


def next_command(drive):
    groups, dec, acks = production_state(drive)
    step = R4.next_step(groups, dec, acks)
    for line in step_lines(step, drive, dec):
        print(line)
    busy = running_ledgers(drive)
    if busy:
        print(f"  Drive ledgers still running: {busy} (from a lost runtime: session end --from-other-runtime, then "
              "classify --run-id)")
    return 0


# ----------------------------------------------------------------------------- the cost

def cost_now(drive, table, decisions, groups):
    """start's step 6 (todo4_rules.cost_check) over the records as they are now."""
    sessions = TC.sessions(drive)
    units = R4.group_units(sessions)
    cgroups = {}
    for key, g in groups.items():
        gj = group_dir(drive, g["group_id"]) / "group.json"
        has_aux = bool(C.read_json(gj).get("after_selection")) if gj.is_file() else \
            key in I4.AUX_ALWAYS or R4.aux_worked(decisions)
        cgroups[key] = dict(status="done" if g["state"] == "done" else "started",
                            actual=Decimal(units["groups"].get(g["group_id"], "0")), has_aux=has_aux)
    sc = decisions.get("stopping_check")
    r13 = {line: decisions[f"rule13_l{line}"]["added"] for line in I4.LINE_ORDER if f"rule13_l{line}" in decisions}
    started = sum(1 for s in sessions if s.get("gpu_kind") == I4.GPU)
    cost = R4.cost_check(table, used=production_used(drive), groups=cgroups,
                         stopping_check=None if sc is None else sc["matches"], rule13=r13,
                         aux_worked=R4.aux_worked(decisions), figb_done=[], sessions_started=started)
    return dict(cost, group_units=units)


def cost_lines(cost):
    out = [f"cost: used {cost['used']} + remaining {cost['remaining']} = {cost['total']} (limit {cost['limit']}): "
           + ("ok" if cost["ok"] else "OVER")]
    for r in cost["rows"]:
        if r["kind"] == "group":
            out.append(f"  l{r['line']}_b{r['batch']} ({r['variant']}, aux {'yes' if r['has_aux'] else 'no'}): "
                       f"{r['status']}, estimate {r['estimate']} x ratio {r['ratio']}, actual {r['actual'] or '-'}, "
                       f"counted {r['counted']}")
        elif r["kind"] == "figB":
            out.append(f"  figB {r['name']}: estimate {r['estimate']}, counted {r['counted']}")
        else:
            out.append(f"  sessions: {r['left']} of {r['expected']} left x {r['units_per_session']} = {r['counted']}")
    return out


# ----------------------------------------------------------------------------- decide and ack

def decide(drive):
    """The part 14b request, sec. 4.4: every decision whose "when" holds, computed from the groups' state.json results
    and written once with its inputs; a file there is compared (same or differs)."""
    groups, dec, acks = production_state(drive)
    results, wrote = {}, []
    for name in R4.DECISIONS:
        if not R4.decision_due(name, groups):
            continue
        value = R4.compute_decision(name, groups)
        inputs = dict(groups=[dict(group_id=I4.group_id(*k), state_sha256=groups[k]["state_sha256"])
                              for k in R4.decision_groups(name)], values=R4.decision_inputs(name, groups))
        res = write_once(drive, name, value, inputs)
        results[name] = res
        if res == "written":
            wrote.append(name)
        print(f"{name}: {res}: {json.dumps(norm(value), sort_keys=True)}")
    if not results:
        print("no decision is due")
    differs = [n for n, r in results.items() if r == "differs"]
    if differs:
        print(f"differs: {differs}: the file is not the value computed now; stop and consult")
    groups, dec, acks = production_state(drive)
    step = R4.next_step(groups, dec, acks)
    for line in step_lines(step, drive, dec):
        print(line)
    if wrote and {"stopping_check", "rule13_l3"} & set(wrote) and {"stopping_check", "rule13_l3"} <= set(dec):
        inp = read_inputs(drive)
        print("todo4.md 順番 4: the cost computed again (refuses nothing here):")
        for line in cost_lines(cost_now(drive, inp["table"], dec, groups)):
            print(line)
    return 1 if differs else 0


def ack(drive, name, note):
    """The part 14b request, sec. 4.4: decisions/ack_<name>.json written once, only when next_step asks for it."""
    if not note or not note.strip():
        raise C.Refused("the note is empty: write the user's words")
    groups, dec, acks = production_state(drive)
    step = R4.next_step(groups, dec, acks)
    if step["kind"] != "ack" or name not in step["names"]:
        raise C.Refused(f"next_step does not ask for ack {name} (it says {step['kind']}: {step['why']})")
    path = decisions_dir(drive) / f"ack_{name}.json"
    rec = dict(name=name, note=note, at=C.iso(), commit=TC.commit(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
               test_mode=C.test_mode(), decision=dec.get(name), next_step=norm(step))
    TC.drive_write(path, C.json_text(rec), create=True)
    print(f"ack {name} written: {path}")
    return 0


# ----------------------------------------------------------------------------- the trash and the local checkpoints

def blank_candidates(drive):
    """[(blank epoch, run_id, blank row)] of the complete production runs whose state_index.jsonl on Drive has slot
    rows and a blank row with every file ok, oldest blank first."""
    out = []
    for p in sorted(Path(drive).glob(f"{I4.PREFIX}*/state_index.jsonl")):
        rid = p.parent.name
        if not is_run(rid) or not (p.parent / "end.json").is_file():
            continue
        if C.read_json(p.parent / "end.json").get("status") != "complete":
            continue
        rows = C.read_jsonl(p)
        blanks = [r for r in rows if r.get("kind") == "blank"]
        if not any(r.get("slot") for r in rows) or not blanks:
            continue
        b = blanks[0]
        if b.get("files") and all(f.get("result") == "ok" for f in b["files"]):
            out.append((TC.utc_epoch(b["at"]), rid, b))
    return sorted(out, key=lambda t: (t[0], t[1]))


def trash_readings(drive):
    folder = trash_dir(drive)
    return sorted(folder.glob("trash_*.json")) if folder.is_dir() else []


def trash_step(drive, setup_rec):
    """start's step 7 (todo4.md 止める条件 6), once: a reading there that found a file refuses; else, with a candidate
    run, the wait to its blank row's time + TRASH_WAIT_S, then the trashed files whose parent is its resume/ folder
    (every page) and usageInDriveTrash's difference from setup's, written to trash/trash_<UTC>.json."""
    done = trash_readings(drive)
    if done:
        last = C.read_json(done[-1])
        if last.get("found"):
            raise C.Refused(f"the trash reading {done[-1].name} found {last['found']} files in {last['run_id']}'s "
                            "resume/ trash (todo4.md 止める条件 6): consult")
        return dict(skipped="read already", file=done[-1].name)
    cands = blank_candidates(drive)
    if not cands:
        return dict(skipped="no complete run has its resume slots blanked yet")
    epoch, rid, row = cands[0]
    until = epoch + tv4("TRASH_WAIT_S")
    t0 = time.time()
    while time.time() < until:
        left = until - time.time()
        print(f"waiting for the trash reading of {rid}: {left:.0f} s left (todo4.md 止める条件 6)", flush=True)
        time.sleep(min(tv4("TRASH_EVERY_S"), max(left, 0.0)))
    try:
        svc = api_service()
        fid = api_folder(svc, drive, rid, "resume")
        if fid is None:
            raise C.ToolError(f"the Drive API finds no folder {rid}/resume")
        files = api_list(svc, f"'{fid}' in parents and trashed = true")
        quota = svc.about().get(fields="storageQuota").execute()["storageQuota"]
    except Exception as e:  # noqa: BLE001 - not read: nothing starts
        raise C.Refused(f"the trash could not be read through the Drive API ({type(e).__name__}: {e})") from e
    before = (setup_rec.get("storage_quota") or {}).get("usageInDriveTrash")
    now = quota.get("usageInDriveTrash")
    try:
        diff = int(now) - int(before)
    except (TypeError, ValueError):
        diff = None
    rec = dict(run_id=rid, folder_id=fid, blank=row, blank_epoch=epoch, waited_s=round(time.time() - t0, 1),
               wait_s=tv4("TRASH_WAIT_S"), read_at=C.iso(), files=files, found=len(files),
               usage_in_drive_trash=dict(setup=before, now=now, diff=diff, setup_record=setup_rec.get("record_id")),
               runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode())
    path = new_file(trash_dir(drive), f"trash_{C.compact()}")
    TC.drive_write(path, C.json_text(rec), create=True)
    rec["file"] = path.name
    print(f"trash: {len(files)} files in {rid}/resume's trash; usageInDriveTrash difference {diff} ({path.name})")
    if files:
        raise C.Refused(f"{len(files)} trashed files have {rid}/resume as their parent (todo4.md 止める条件 6): consult "
                        f"({path.name})")
    return rec


def ended_processes_here():
    """The process.json of this runtime's ended todo4 processes whose supervisor is gone."""
    out = []
    root = C.supervisor_root()
    rid = C.runtime_id()
    for p in sorted(root.glob("process_*/process.json")) if root.is_dir() else []:
        try:
            spec = C.read_json(p)
        except (OSError, ValueError):
            continue
        if spec.get("group") == I4.GROUP and rid is not None and spec.get("runtime_id") == rid and \
                spec.get("status") == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo4_run"):
            out.append(spec)
    return out


def delete_local_checkpoints(drive):
    """start's step 9 (todo4.md 止める条件 7, 記録): for the runs of this runtime's ended processes, every local
    ckpt/*.pt whose last local mirror_log.jsonl row is ok with its SHA-256 is deleted; nothing on Drive, nothing in
    resume/ and nothing else. The deleted and the kept go to local_deletions/deleted_<UTC>.json."""
    deleted, kept = [], []
    for spec in ended_processes_here():
        for rid in spec.get("run_ids", []):
            folder = C.runs_root() / rid
            ckpt = folder / "ckpt"
            if not ckpt.is_dir():
                continue
            last = {}
            for row in C.read_jsonl(folder / "mirror_log.jsonl"):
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
                else:
                    why = "no mirror_log row" if row is None else (
                        f"the last row is {row.get('result')}" if row.get("result") != "ok" else "another SHA-256")
                    kept.append(dict(path=str(f), sha256=sha, row=row, reason=why, run_id=rid))
    rec = dict(at=C.iso(), runtime_id=C.runtime_id(), deleted=deleted, kept=kept,
               bytes_deleted=sum(d["size"] for d in deleted))
    if deleted or kept:
        path = new_file(deletions_dir(drive), f"deleted_{C.compact()}")
        TC.drive_write(path, C.json_text(rec), create=True)
        rec["file"] = path.name
        print(f"local checkpoints: {len(deleted)} deleted ({rec['bytes_deleted']} bytes), {len(kept)} kept "
              f"({path.name})")
    return rec


# ----------------------------------------------------------------------------- start

def ledger_template(row, base):
    """Copied from todo3_run.py and changed: the ledger's fields at a run's start (the 19 required fields) from the
    group's run row (plan.jsonl) and the start's values, with group_id, line, batch, role, point, index, attempt,
    settings_sha256 and drive_estimate (the part 14b request, sec. 4.6)."""
    run = row["run"]
    polar, mu = run["polar"], run["mu"]
    return dict(
        run_id=row["run_id"], protocol_revision=base["commit"], role=row["role"], method=I4.I3.method(polar, mu),
        horizon_ot=f"target_or_{run['max_steps']}_steps", global_sequences=run["batch_tokens"] // 1024,
        tokens_per_update=run["batch_tokens"], seed_role="init_and_data_order", seed=run["seed"],
        model_parameters=TC.N_PARAMS, planned_tokens=run["max_steps"] * run["batch_tokens"],
        gpu_model=base["probe"].get("gpu_name"), gpu_count=1, estimated_gpu_hours=base["estimated_gpu_hours"],
        estimated_gpu_hours_basis=base["estimated_gpu_hours_basis"], hard_gpu_hour_cap=STOP_NOTE,
        data_manifest_hash=base["manifest_sha"], optimizer_config_hash=row["settings_sha256"],
        lr_schedule_hash=base["code_sha"], experiment=I4.EXPERIMENT,
        group_id=base["group_id"], line=base["line"], batch=base["batch"], point=row["point"], index=row.get("index"),
        attempt=row["attempt"], settings_sha256=row["settings_sha256"], drive_estimate=row.get("drive_estimate"),
        group_process=row.get("process"), decided_at=row.get("at"), decided_why=row.get("reason"), cap=row.get("cap"),
        polar=polar, mu=mu, batch_tokens=run["batch_tokens"], lr_ref=run["lr_ref"], aux_mult=run["aux_mult"],
        warmup_steps=run["warmup_steps"], microbatch_seqs=run["microbatch_seqs"], max_steps=run["max_steps"],
        polar_impl=run.get("polar_impl"), ewa_taus=run["ewa_taus"], ewa_radius=run["ewa_radius"],
        stop_versions=run["stop_versions"], stop_at_target=run["stop_at_target"], common_step=run.get("common_step"),
        ckpt_grid=run["ckpt_grid"], target_loss=run["target_loss"], gpu_kind=base["probe"].get("gpu_kind"),
        probe=base["probe"], session_id=base["session_id"], units_before=base["units_before"],
        drive_usage_bytes=base["drive"]["usage"], drive_read_at=base["drive"]["read_at"],
        drive_limit_bytes=I4.DRIVE_LIMIT_BYTES, inputs=base["inputs"], sources=base["sources"],
        cost_table_sha256=base["cost_table_sha256"], cost_check=base["cost"], test_mode=C.test_mode(),
        code_file=TC.CODE_REL, code_sha256=base["code_sha"], wandb_status="not_attempted", wandb_url=None)


def start(args, drive):
    """Copied from todo3_run.py and changed: the part 14b request's sec. 4.5, steps 1 to 12."""
    TC.require_drive()
    key = parse_group(args.group)
    gid = I4.group_id(*key)
    # 1
    if not C.test_mode() and TC.REPO.resolve() != TC.colab_repo().resolve():
        raise C.ToolError(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    if not C.test_mode() and TC.repo_problems():
        raise C.ToolError("; ".join(TC.repo_problems()))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo4 process still runs here: {here} (watch it, or stop it)")
    # 2
    sess = session_add(drive, "units", args.units_now, source=f"start {gid}")
    reading = sess["readings"][-1]
    ctx = dict(step="3", cost=None)
    try:
        return start_checks(args, drive, key, gid, reading, ctx)
    except Exception as e:  # noqa: BLE001 - every failure from step 3 on goes into the session, then out as it was
        refusal_item(drive, gid, ctx["step"], f"{type(e).__name__}: {e}", cost_check=ctx["cost"])
        raise


def start_checks(args, drive, key, gid, reading, ctx):
    # 3
    bad = setup_problems(drive)
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    setup_rec = this_setup(drive)
    # 4
    ctx["step"] = "4"
    groups, dec, acks = production_state(drive)
    step = R4.next_step(groups, dec, acks)
    if step["kind"] != "start" or tuple(step["group"]) != key:
        if step["kind"] == "start":
            what = gname(step["group"])
        else:
            what = ", ".join(step.get("names") or step.get("reasons") or [])
        raise C.Refused(f"next_step does not start {gname(key)}: it says {step['kind']} {what} ({step['why']})")
    # 5
    ctx["step"] = "5"
    info = probe()
    if info["failures"]:
        raise C.Refused("probe: " + "; ".join(info["failures"]))
    if info.get("gpu_kind") != I4.GPU:
        raise C.Refused(f"GPU: production runs on the A100 only (todo4.md 固定する条件), not {info.get('gpu_kind')!r}")
    # 6
    ctx["step"] = "6"
    path = Path(drive).parent / input_files()["cost_table"]["path"]
    raw = path.read_bytes()
    if C.sha256_bytes(raw) != setup_rec.get("cost_table_sha256"):
        raise C.Refused(f"{path}'s SHA-256 is not this runtime's setup's {setup_rec.get('cost_table_sha256')}")
    cost = cost_now(drive, I4.read_cost_table(json.loads(raw)), dec, groups)
    ctx["cost"] = {k: v for k, v in cost.items() if k != "group_units"}
    for line in cost_lines(cost):
        print(line)
    row = next(r for r in cost["rows"] if r["kind"] == "group" and (r["line"], r["batch"]) == key)
    if not cost["ok"]:
        raise C.Refused(f"the cost check: {cost['total']} is over {cost['limit']} (todo4.md 止める条件 4; the rows are "
                        "in the session's record)")
    if Decimal(args.units_now) < Decimal(row["counted"]):
        raise C.Refused(f"the units left now {args.units_now} are fewer than {gname(key)}'s counted {row['counted']}: "
                        "buy units first (todo4.md 費用の規則)")
    # 7
    ctx["step"] = "7"
    trash = trash_step(drive, setup_rec)
    # 8
    ctx["step"] = "8"
    try:
        q = quota_reading(drive_quota())
    except C.ToolError as e:
        raise C.Refused(f"Drive's storageQuota usage could not be read (todo4.md 止める条件 5): {e}") from e
    print(f"Drive storageQuota usage: {q['usage']} bytes (stop at {I4.DRIVE_LIMIT_BYTES} or more)")
    if not R4.drive_ok(q["usage"]):
        raise C.Refused(f"Drive's storageQuota usage {q['usage']} bytes is {I4.DRIVE_LIMIT_BYTES} or more (todo4.md "
                        "止める条件 5)")
    # 9
    ctx["step"] = "9"
    deletions = delete_local_checkpoints(drive)
    free = free_disk_bytes()
    print(f"local disk free: {free} bytes (stop below {I4.DISK_MIN_BYTES})")
    if not R4.disk_ok(free):
        raise C.Refused(f"the local disk has {free} bytes free, less than {I4.DISK_MIN_BYTES} (todo4.md 止める条件 7)")
    # 10
    ctx["step"] = "10"
    try:
        inp = read_inputs(drive)
    except (C.ToolError, ValueError) as e:
        raise C.Refused(f"the input files: {e}") from e
    if inp["files"] != setup_rec.get("inputs") or norm(inp["values"]) != setup_rec.get("production_values"):
        raise C.Refused("the input files or production's values are not this runtime's setup's: run setup again")
    values = inp["values"]
    pid, k = C.compact(), 1
    while (C.supervisor_root() / f"process_{pid}").exists():  # two starts in one second (a refused one included)
        k += 1
        pid = f"{C.compact()}_{k}"
    pdir = C.supervisor_root() / f"process_{pid}"
    pdir.mkdir(parents=True)
    gj_drive = group_dir(drive, gid) / "group.json"
    if gj_drive.is_file():
        raw_group, group_source = gj_drive.read_bytes(), "drive"
    else:
        point_rule = None
        if key[0] != 3:
            sc = dec.get("stopping_check")
            if sc is None:
                raise C.Refused(f"line {key[0]}'s point_rule needs decisions/stopping_check.json")
            point_rule = sc["point_rule"]
        g = I4.group_json(key[0], key[1], values, aux_worked=R4.aux_worked(dec), point_rule=point_rule,
                          data_dir=TC.data_dir(), reserved_files=TC.reserved_json_local())
        raw_group, group_source = C.json_text(shrink_group(g)).encode(), "built"
    C.write_checked(pdir / "group.json", raw_group.decode())
    # 11
    ctx["step"] = "11"
    kw = {}
    if key == I4.FIRST_CHECK_GROUP:
        kw = dict(S_ref=values["S_ref"], S_ref_source=dict(values["sources"]["S_ref"],
                                                          sha256=inp["files"]["stage3_summary"]["sha256"]))
    inputs = I4.process_inputs(key[0], key[1], drive_usage_bytes=q["usage"], drive_read_at=q["read_at"], **kw)
    C.write_checked(pdir / "inputs.json", C.json_text(inputs))
    # 12
    ctx["step"] = "12"
    return 0, launch(drive, key, gid, step, pid, pdir, info, args.units_now, reading, q, cost, inp, trash,
                     deletions, free, group_source, setup_rec)


def child_command(torchrun, pdir, drive):
    cmd = [torchrun, "--standalone", "--nproc_per_node=1", str(GROUP_PY), "--group", str(pdir / "group.json"),
           "--out-dir", str(C.runs_root()), "--mirror-dir", str(drive), *CHILD_ARGS, "--inputs",
           str(pdir / "inputs.json")]
    if C.test_mode() and os.environ.get("EXP07_TEST_NO_COMPILE") == "1":
        cmd.append("--no-compile")
    return cmd


def launch(drive, key, gid, step, pid, pdir, info, units_now, reading, q, cost, inp, trash, deletions, free,
           group_source, setup_rec):
    """Copied from todo3_run.py and changed: one command (the group process) under a detached supervisor; once its
    torchrun has started, the session gets a group_start reading (step 2's units and time) and an items row."""
    commit = TC.commit()
    manifest = TC.data_root() / "manifest.json"
    row = next(r for r in cost["rows"] if r["kind"] == "group" and (r["line"], r["batch"]) == key)
    hours = round(float(Decimal(row["estimate"]) / Decimal(str(R2.I.A100_UNITS_PER_HOUR))), 4)
    base = dict(commit=commit, probe=info, manifest_sha=C.sha256_file(manifest) if manifest.exists() else None,
                code_sha=C.sha256_file(TRAIN), session_id=current_session(drive)["session_id"],
                units_before=units_now, drive=q, cost={k: v for k, v in cost.items() if k != "group_units"},
                process_id=pid, group_id=gid, line=key[0], batch=key[1], inputs=inp["files"],
                sources=inp["values"]["sources"], cost_table_sha256=inp["files"]["cost_table"]["sha256"],
                estimated_gpu_hours=hours,
                estimated_gpu_hours_basis=f"the group's cost-table estimate {row['estimate']} units (with its "
                f"auxiliary runs when it has them) / {R2.I.A100_UNITS_PER_HOUR} units per A100 hour, for the whole "
                "group")
    torchrun = info.get("torchrun") or "torchrun"
    cmd = dict(index=0, command=child_command(torchrun, pdir, drive))
    drive_pdir = group_dir(drive, gid) / "supervisor" / f"process_{pid}"
    spec = dict(process_id=pid, group=I4.GROUP, group_id=gid, line=key[0], batch=key[1], item=f"start {gid}",
                kind="group", status="starting", created_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                session_id=base["session_id"], commit=commit, test_mode=C.test_mode(), drive=str(drive),
                runs_root=str(C.runs_root()), drive_process_dir=str(drive_pdir), commands=[cmd], ledgers={},
                ledger_base=base, heartbeats=[], inputs_file=str(pdir / "inputs.json"),
                group_json_file=str(pdir / "group.json"), group_json_source=group_source,
                continues=bool(step["continue"]), run_ids=[], record=None)
    C.write_checked(pdir / "process.json", C.json_text(spec))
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
        raise C.ToolError(f"the supervisor did not start the group process ({pdir / 'supervisor.log'}); process {pid}")
    sess = current_session(drive)
    sess["readings"].append(dict(kind="group_start", units=reading["units"], at=reading["at"],
                                 epoch=reading["epoch"], group_id=gid, process_id=pid))
    sess.setdefault("items", []).append(dict(
        item=f"start {gid}", group_id=gid, process_id=pid, at=C.iso(), continues=bool(step["continue"]),
        cost_check=base["cost"], drive=q, trash=trash, local_deletions=deletions, free_disk_bytes=free,
        group_json_source=group_source, setup_record=setup_rec.get("record_id")))
    TC.save_session(drive, sess)
    print(f"process: {pid} ({gid}, {'continue' if step['continue'] else 'new group'})")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return pid


# ----------------------------------------------------------------------------- supervisor

def select_line(path, rid=None):
    """Copied from todo3_run.py and changed: the JSON of the last exp07_resume_select: line in a process's output
    (of run rid when given), or None."""
    if not Path(path).exists():
        return None
    found = None
    for line in Path(path).read_text(errors="replace").splitlines():
        k = line.find("exp07_resume_select: ")
        if k >= 0:
            try:
                obj = json.loads(line[k + len("exp07_resume_select: "):])
            except ValueError:
                continue
            if rid is None or obj.get("run_id") == rid:
                found = obj
    return found


class Supervisor(R1.Supervisor):
    """Copied from todo3_run.py's Supervisor and changed (the part 14b request, sec. 4.6): one command, the group
    process; the run ledgers come from the group's plan.jsonl rows of this process."""

    def __init__(self, process_id):
        super().__init__(process_id)
        self.gdir = group_dir(self.drive, self.spec["group_id"])
        self.inputs_file = self.spec["inputs_file"]
        self.start_at = None  # the index of this process's process_start row in plan.jsonl
        self.runs, self.resumes, self.classified, self.refused_done = {}, {}, {}, set()
        self.at = {}  # rid -> the position of its run or resume row among this process's rows
        self.process_end = None

    def out_file(self, cmd):
        return self.pdir / f"torchrun_{cmd['index']}.out"

    def my_rows(self):
        """The plan.jsonl rows after this process's process_start (the one whose argv names its inputs file)."""
        try:
            rows = C.read_jsonl(self.gdir / "plan.jsonl")
        except (OSError, ValueError):
            return []
        if self.start_at is None:
            for i, r in enumerate(rows):
                if r.get("kind") == "process_start" and self.inputs_file in (r.get("argv") or []):
                    self.start_at = i
                    if self.spec.get("group_process") != r.get("process"):
                        self.spec["group_process"] = r.get("process")
                        self.save_spec()
            if self.start_at is None:
                return []
        return rows[self.start_at + 1:]

    def read_rows(self):
        for i, r in enumerate(self.my_rows()):
            kind, rid = r.get("kind"), r.get("run_id")
            if kind == "run":
                self.runs.setdefault(rid, r)
                self.at.setdefault(rid, i)
            elif kind == "resume":
                self.resumes.setdefault(rid, r)
                self.at.setdefault(rid, i)
            elif kind == "classified":
                self.classified[rid] = (i, r)  # the last classification of this process holds
            elif kind == "resume_refused" and rid not in self.refused_done:
                self.refused_done.add(rid)
                self.record_refusal(rid, r)
            elif kind == "process_end":
                self.process_end = r

    def seen(self, rid):
        if rid not in self.spec["run_ids"]:
            self.spec["run_ids"].append(rid)
            self.save_spec()

    def segment(self, index):
        base = self.spec["ledger_base"]
        return dict(process_id=self.spec["process_id"], group_id=self.spec["group_id"],
                    group_process=self.spec.get("group_process"), index=index, drive_process_dir=str(self.drive_pdir),
                    session_id=self.spec["session_id"], runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                    opened_at=C.iso(), opened_epoch=time.time(), units_before=base["units_before"],
                    drive_usage_bytes=base["drive"]["usage"], drive_read_at=base["drive"]["read_at"],
                    cost_check=base["cost"])

    def open_ledger(self, rid, row, select=None):
        """todo3_run's open_ledger: a run row's new ledger (none may exist yet), or a resume's old interrupted ledger
        opened again with a new segment and the selection (an old ledger still running is first closed as interrupted
        when this process's classified row says so)."""
        old = TC.read_ledger(self.drive, rid)
        index = len(self.spec["run_ids"])
        seg = self.segment(index)
        if select is not None:
            if old is None:
                raise C.ToolError(f"{rid}: the resume has no old ledger on Drive")
            old = self.closed_as_interrupted(rid, old)
            if old.get("status") not in REOPEN:
                raise C.ToolError(f"{rid}: its ledger is {old.get('status')}, not one of {REOPEN}")
            led = dict(old, status="running", status_note=None, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                       supervisor_pid=os.getpid(), torchrun_pid=self.live_pid())
            led["segments"] = list(old.get("segments", [])) + [seg]
            led["resumes"] = list(old.get("resumes", [])) + [dict(
                process_id=self.spec["process_id"], group_process=self.spec.get("group_process"),
                reopened_from=old.get("status"), select=select, resume_row=row, at=C.iso())]
            TC.check_required(led, old)
        else:
            if old is not None:
                raise C.ToolError(f"{rid}: a ledger exists already and its row is not a resume")
            now = time.time()
            led = dict(ledger_template(row, self.spec["ledger_base"]), status="running", status_note=None,
                       start_time=C.iso(), start_epoch=now, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                       supervisor_pid=os.getpid(), torchrun_pid=self.live_pid(), heartbeats=[],
                       stop_requests_accepted=[], stop_requests_ignored=[], segments=[seg],
                       process=dict(id=self.spec["process_id"], files=str(self.drive_pdir), index=index))
            TC.check_required(led)
        self.seen(rid)
        self.open[rid] = led
        self.write_ledger(rid, led)
        TC.drive_write(TC.ledger_path(self.drive, rid), C.json_text(led))  # the start is on Drive before training
        return led

    def closed_as_interrupted(self, rid, old):
        """The old ledger closed as interrupted when it is still running and this process's classified row says
        interrupted (the classify fields), else the old ledger as it is; nothing is written here. Commit 32: shared by
        open_ledger and record_refusal."""
        c = self.classified.get(rid, (None, None))[1]
        if old.get("status") == "running" and c is not None and c.get("status") == "interrupted":
            start = dict(old)
            old = dict(old, status="interrupted", status_note=f"classified by the group process {c.get('process')}"
                       f": {(c.get('evidence') or {}).get('rule')}", classify_evidence=c.get("evidence"),
                       classified_at=c.get("at"), classified_by_runtime_id=C.runtime_id(),
                       classified_by_boot_id=C.boot_id())
            TC.check_required(old, start)
        return old

    def record_refusal(self, rid, row):
        """A resume_refused row added to the old ledger (todo4.md 止める条件 2). Commit 32: an old ledger still running is
        first closed as interrupted when this process's classified row says so (closed_as_interrupted, as a resume
        does); one still running without that row stays running and goes into the process's errors."""
        old = TC.read_ledger(self.drive, rid)
        if old is None:
            self.spec.setdefault("errors", []).append(f"{rid}: resume_refused without an old ledger on Drive")
            self.save_spec()
            return
        led = dict(self.closed_as_interrupted(rid, old))
        if led.get("status") == "running":
            self.spec.setdefault("errors", []).append(
                f"{rid}: resume_refused while its Drive ledger is running and this process has no classified row "
                "interrupted for it; the ledger stays running")
            self.save_spec()
        led["resume_refused"] = list(old.get("resume_refused", [])) + [dict(
            row=row, process_id=self.spec["process_id"], at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id())]
        TC.check_required(led, old)
        self.seen(rid)
        self.write_ledger(rid, led)
        TC.drive_write(TC.ledger_path(self.drive, rid), C.json_text(led))
        why = "no config.json on the mirror" if row.get("slots") is None else "no usable slot"
        print(f"{C.iso()} {rid}: the resume was refused ({why}); its ledger is {led.get('status')}", flush=True)

    def watch_runs(self, cmd):
        """todo3_run's watch_runs over this process's rows: a run's ledger opens at its local config.json, a resume's
        once train_exp07 printed its chosen slot; each closes at its end.json."""
        self.read_rows()
        for rid, row in self.runs.items():
            if rid not in self.open and rid not in self.closed and (self.runs_root / rid / "config.json").exists():
                self.open_ledger(rid, row)
        for rid, row in self.resumes.items():
            if rid not in self.open and rid not in self.closed:
                sel = select_line(self.out_file(cmd), rid)
                if sel is not None and sel.get("chosen") is not None:
                    self.open_ledger(rid, row, select=sel)
        for rid in list(self.open):
            local = self.runs_root / rid
            if "config_settings_sha256" not in self.open[rid] and (local / "config.json").exists():
                cfg = C.read_json(local / "config.json")
                self.open[rid]["config_settings_sha256"] = cfg.get("settings_sha256")
                self.open[rid]["settings_sha256_matches"] = cfg.get("settings_sha256") == self.open[rid][
                    "optimizer_config_hash"]
                self.write_ledger(rid, self.open[rid])
                self.sync.request(rid)
            if (local / "end.json").exists():
                end = C.read_json(local / "end.json")
                keep = {k: end.get(k) for k in ("status", "stop_reason", "steps", "tokens", "S", "train_time_s",
                                                "first_step_s", "first_step_since_process_start_s",
                                                "max_memory_allocated", "max_memory_reserved", "compiles",
                                                "final_params_sha256", "resume", "ended_at", "wall_s", "common")}
                self.close_ledger(rid, end["status"], None, end=keep)

    def run_command(self, cmd):
        """todo3_run's run_command for the group process: no ledger opens before torchrun starts (the group's rows
        name its runs)."""
        env = TC.child_env()
        cache = self.pdir / f"cache_{cmd['index']}"
        env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
        for sub in ("inductor", "triton"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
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

    def close_without_end(self, rid, cmd, **extra):
        """This process's classification of the run made after its run or resume row (own_end's), else todo3's
        rule."""
        pos, c = self.classified.get(rid, (None, None))
        if c is not None and pos > self.at.get(rid, -1):
            why = (c.get("evidence") or {}).get("rule")
            self.close_ledger(rid, c["status"], f"the group process classified it: {why}", exit_code=cmd["exit_code"],
                              classified_row=c, **extra)
        elif self.stop_kind == "user":
            self.close_ledger(rid, "stopped_by_user", "a stop request was accepted", exit_code=cmd["exit_code"],
                              **extra)
        elif self.stop_kind == "external":
            self.close_ledger(rid, "tool_error", "the supervisor was stopped from outside", exit_code=cmd["exit_code"],
                              **extra)
        else:
            self.close_ledger(rid, "tool_error", f"the process ended (exit code {cmd['exit_code']}) without the run's "
                              "end.json", exit_code=cmd["exit_code"], **extra)

    def after_command(self, cmd):
        """todo3_run's after_command: the open runs without end.json close with this process's classified status,
        else as todo3's; a resume row whose ledger never opened again is opened and closed the same way (when its old
        ledger can be); each run's local mirror_log.jsonl goes to Drive's <run_id>/supervisor/mirror_log_<process>
        .jsonl; this process's process_end row is recorded (or that there is none)."""
        self.read_rows()
        for rid in list(self.open):
            self.close_without_end(rid, cmd)
        for rid, row in self.resumes.items():
            if rid in self.closed or rid in self.open:
                continue
            sel = select_line(self.out_file(cmd), rid)
            try:
                self.open_ledger(rid, row, select=sel or dict(chosen=None, note="no exp07_resume_select line"))
            except C.ToolError as e:
                self.spec.setdefault("errors", []).append(f"{rid}: the resume's ledger could not be opened: {e}")
                continue
            self.close_without_end(rid, cmd, resume_select=sel)
        for rid in self.spec["run_ids"]:
            log = self.runs_root / rid / "mirror_log.jsonl"
            if log.exists():
                dst = Path(self.drive) / rid / "supervisor" / f"mirror_log_{self.spec['process_id']}.jsonl"
                try:
                    TC.drive_copy(log, dst)
                except C.ToolError as e:
                    self.spec.setdefault("drive_errors", []).append(str(e))
        self.spec["process_end"] = self.process_end
        self.spec["process_end_note"] = None if self.process_end is not None else \
            "no process_end row of this group process in plan.jsonl"
        self.save_spec()
        end = self.process_end
        print(f"{C.iso()} group process end: " + (f"ended_by {end.get('ended_by')}, exit code {end.get('exit_code')}"
                                                   if end is not None else "none (no process_end row)"), flush=True)

    def run(self):
        """todo3_run's Supervisor.run with one command."""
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
            self.run_command(self.spec["commands"][0])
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
            self.spec.update(status="ended", ended_at=C.iso(), error=error, signals=self.signals,
                             nvidia_smi_failures=sampler.failures, drive_failures=self.sync.failures,
                             drive_errors_last=self.sync.errors)
            print(f"{C.iso()} process {self.spec['process_id']} ended" + (f": {error}" if error else ""), flush=True)
            self.save_spec()
            self.sync.stop()
            for rid in list(self.spec["run_ids"]):
                if self.local_ledger(rid).exists():
                    self.sync.dirty.add(rid)
            try:
                self.sync.once()
            except Exception as e:  # noqa: BLE001
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo4_run.py watch` copies it again",
                      flush=True)
        return 0


# ----------------------------------------------------------------------------- ledgers compared without W&B

def local_ledgers():
    """Copied from todo3_run.py (todo4's prefix)."""
    root = C.supervisor_root()
    return sorted(root.glob(f"{I4.PREFIX}*/ledger.json")) if root.is_dir() else []


def repush(drive):
    """Copied from todo3_run.py: a missing Drive ledger is written; one that differs with the W&B fields left out gets
    the local one with Drive's W&B fields."""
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

def run_counts(drive, gid):
    """{status: count} of the group's attempts (plan.jsonl's run rows), by the local ledger, else Drive's."""
    counts = {}
    for r in C.read_jsonl(group_dir(drive, gid) / "plan.jsonl"):
        if r.get("kind") != "run":
            continue
        rid = r["run_id"]
        local = C.supervisor_root() / rid / "ledger.json"
        led = C.read_json(local) if local.exists() else (TC.read_ledger(drive, rid) or {})
        st = led.get("status", "no ledger")
        counts[st] = counts.get(st, 0) + 1
    return counts


def row_text(row):
    if row is None:
        return "-"
    kind = row.get("kind")
    if kind == "run":
        return f"run {row['role']} point {row['point']}" + (f" x{row.get('index')}" if row.get("index") is not None
                                                            else "") + f" ({row['run_id'][len(I4.PREFIX):]})"
    if kind == "stop":
        return f"stop {row.get('state')}"
    if kind == "process_end":
        return f"process_end ended_by {row.get('ended_by')}"
    return kind


def watch_line(pid):
    """Copied from todo3_run.py and changed: the group, the run now, plan.jsonl's last row and the runs' count by
    status (no loss)."""
    pdir = C.supervisor_root() / f"process_{pid}"
    spec = C.read_json(pdir / "process.json")
    drive, gid = Path(spec["drive"]), spec["group_id"]
    plan = C.read_jsonl(group_dir(drive, gid) / "plan.jsonl")
    now = [rid for rid in spec.get("run_ids", []) if (C.supervisor_root() / rid / "ledger.json").exists()
           and C.read_json(C.supervisor_root() / rid / "ledger.json").get("status") == "running"]
    step = last_step_line(pdir / "torchrun_0.out")
    alive = C.alive_here(spec.get("supervisor_pid"), "todo4_run")
    counts = run_counts(drive, gid)
    line = (f"{time.strftime('%H:%M:%S')} {gid} process {pid}: {spec['status']}, supervisor "
            f"{'alive' if alive else 'gone'}; run now {', '.join(r[len(I4.PREFIX):] for r in now) or '-'} (step "
            f"{step or '-'}); last row {row_text(plan[-1] if plan else None)}; runs "
            + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "-"))
    return line, spec["status"] == "ended" and not alive


def end_lines(pid):
    spec = C.read_json(C.supervisor_root() / f"process_{pid}" / "process.json")
    out = []
    if spec.get("error"):
        out.append(f"error: {spec['error']}")
    end = spec.get("process_end")
    out.append("group process end: " + (f"ended_by {end.get('ended_by')}, exit code {end.get('exit_code')}"
                                        if end else "none (no process_end row)"))
    st = Path(spec["drive"]) / "groups" / spec["group_id"] / "state.json"
    if st.exists():
        s = C.read_json(st)
        out.append(f"group state: {s.get('state')} ({s.get('reason')})")
    out.append("next: todo4_run.py next")
    return out


def watch(pid, drive):
    """Copied from todo3_run.py."""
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
    """Copied from todo3_run.py (todo4's words)."""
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
    print(f"stop requested for {rid} at {req['requested_at']} (id {req['id']}); the run ends stopped_by_user and the "
          "group stops for a talk (todo4.md 止める条件 1)")
    return 0


def alive_todo4(pid, rid):
    return C.alive_here(pid, rid) or C.alive_here(pid, "todo4_run")


def classify(rid, drive, now=None):
    """Copied from todo3_run.py (todo4's processes)."""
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
                                             current_runtime=C.runtime_id(), alive=alive_todo4)
    led.update(status=status, status_note=f"classified: {evidence['rule']}", classify_evidence=evidence,
               classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(), classified_by_boot_id=C.boot_id())
    TC.check_required(led, start_led)
    TC.drive_write(path, C.json_text(led))
    return status


# ----------------------------------------------------------------------------- drivecheck and finish-check

def drivecheck(drive):
    """Copied from todo3_run.py: every production run's files that its mirror logs call ok, read back from Drive; a
    run written from this machine's boot id is listed as not checkable here."""
    TC.require_drive()
    here = C.boot_id()
    if here is None:
        raise C.Refused("this machine's boot id cannot be read: no run can be told apart from this VM's")
    runs = production_runs(drive)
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
    rec = dict(record_id=folder.name, role="drivecheck", gpu=gpu, attempt=k, experiment=I4.EXPERIMENT,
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
    """Copied from todo3_run.py: no todo4 process here; every local ledger closed and on Drive, compared with the W&B
    fields left out; the last row of each file in the local mirror logs ok, a "blank" row that is not ok only
    noted."""
    why, notes = [], []
    here = processes_here()
    if here:
        why.append(f"todo4 processes still run here: {here}")
    for p in local_ledgers():
        led = C.read_json(p)
        if led.get("status") == "running":
            why.append(f"{led['run_id']}: its ledger is still running")
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists() or not same_but_wandb(led, C.read_json(dst)):
            why.append(f"{led['run_id']}: Drive's ledger is not the local one, W&B fields left out (watch copies it "
                       "again)")
    for root in (C.runs_root(), TC.killed_root()):
        for folder in sorted(root.glob(f"{I4.PREFIX}*")) if root.is_dir() else []:
            last = {}
            for row in C.read_jsonl(folder / "mirror_log.jsonl"):
                last[row["file"]] = row
            for f, row in sorted(last.items()):
                if row.get("result") == "ok":
                    continue
                if row.get("mode") == "blank":
                    notes.append(f"{folder.name}: {f}: the slot's blanking was not ok ({row.get('result')}); the "
                                 "run's end is not changed (todo4.md 止める条件 3)")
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
    """Copied from todo3_run.py and changed (todo4's commands)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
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
    for name in ("probe", "setup", "next", "decide", "drivecheck", "finish-check"):
        sub.add_parser(name)
    cs = sub.add_parser("close-setup")
    cs.add_argument("--record", required=True)
    cs.add_argument("--note", required=True)
    a = sub.add_parser("ack")
    a.add_argument("name", choices=ACK_NAMES)
    a.add_argument("--note", required=True)
    st = sub.add_parser("start")
    st.add_argument("group")
    st.add_argument("--units-now", required=True, type=units_arg)
    w = sub.add_parser("watch")
    w.add_argument("--process")
    for name in ("stop", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
    sv = sub.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for name in ("probe", "setup", "close-setup", "next", "decide", "ack", "start", "watch", "stop", "classify",
                 "drivecheck", "finish-check"):
        sub.choices[name].add_argument("--drive")
    return ap.parse_args(argv)


def main(argv=None):
    """Copied from todo3_run.py and changed (todo4's commands)."""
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
            print(f"production's units used: {production_used(drive)} (limit {I4.UNITS_LIMIT}, start's cost check)")
            return 0
        if args.cmd == "setup":
            rec = setup(drive)
            print(json.dumps({k: rec.get(k) for k in ("record_id", "status", "gpu", "manifest_sha256", "train_tokens",
                                                      "train_tokens_ok", "reserved_files_sha256", "drive_usage_bytes",
                                                      "drive_limit_bytes", "free_disk_bytes", "cost_table_sha256",
                                                      "pip_freeze", "error")}, indent=1))
            if rec.get("test4"):
                print(f"test 4: passed {rec['test4'].get('passed')}")
            for name, f in sorted((rec.get("inputs") or {}).items()):
                print(f"input {name}: {f['path']} ({f['sha256']})")
            for n in rec.get("notes") or []:
                print(f"NOTE: {n}")
            return 0 if rec["status"] == "complete" else 1
        if args.cmd == "close-setup":
            return close_setup(drive, args.record, args.note)
        if args.cmd == "next":
            TC.require_drive()
            return next_command(drive)
        if args.cmd == "decide":
            TC.require_drive()
            return decide(drive)
        if args.cmd == "ack":
            TC.require_drive()
            return ack(drive, args.name, args.note)
        if args.cmd == "start":
            code, _ = start(args, drive)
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


if __name__ == "__main__":
    sys.exit(main())
