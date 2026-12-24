"""exp07 TODO2 on Colab (todo/todo2.md, approved 2026-12-24): pilot stage 2's sessions, preparation, items, supervisor
and checks (the part 11 request of 2026-12-24, sec. 3.1, and the answers of the same day). Standard library only:
torch is used only in the processes it starts (train_exp07.py, todo2_polar.py, todo1_gputests.py, and the sweeps'
entry below, which torchrun runs).

    python -u todo2_run.py probe
    python -u todo2_run.py setup
    python -u todo2_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces>
    python -u todo2_run.py session units --units <left>
    python -u todo2_run.py session purchase --units-added <units>
    python -u todo2_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo2_run.py start <item> --units-now <left> [--gpu-fallback-l4]
    python -u todo2_run.py watch [--process <id>]
    python -u todo2_run.py stop --run-id <run_id>
    python -u todo2_run.py classify --run-id <run_id>
    python -u todo2_run.py decisions
    python -u todo2_run.py drivecheck
    python -u todo2_run.py finish-check
    python -u todo2_run.py close-todo1-drivecheck
    (each takes --drive <dir>; default /content/drive/MyDrive/optim-cbs/exp07/todo2)

Items (todo2_items.ITEMS, todo2.md "何をするか"): polar, det, sweep3, aux, sweep2, sweep1, ewa65k, postcheck, sweep1cur.
start checks, in this order, and starts nothing when one fails: (1) the repository is this tool's commit (outside the
test mode) and no stage-2 process runs here; (2) an open session of this runtime, with the units read now; (3) the
cost: the units used by stage 2's sessions plus the remaining estimate (every item not done, whole; the preparation for
the sessions not begun, 2.1 each of two; the compile row until every sweep and ewa65k is done; the extra runs decided
or due and not finished) at most 48.9, else the rows are shown; (4) no run that stops stage 2 for a talk (todo2.md
止める規則とやり直し: nonfinite outside the sweeps and the auxiliary runs, data_exhausted, oom, exception, tool_error,
stopped_by_user, det's det run's exception included; a sweep whose points all diverged; test 2 failed or the data
differing from stage 1's); (5) the probe (torch 2.14.0+cu130, "highest", TF32 off) and the GPU kind (the A100; the
L4 only for lines 2 and 3 with --gpu-fallback-l4, never two kinds in one group); (6) setup passed in this runtime and
the item's prerequisites; (7) Drive's usage (usageInDrive) at most 350,000,000,000 bytes, written into the ledgers.
A sweep is one process: start gives its first run; each later run (the grid's in the order 2nd, 3rd, 1st, 4th, then
the runs of rules B and C) is chosen inside the process by train_exp07's next_run from the records (end.json and
val.jsonl: local, else Drive); an interrupted run is run again as its next attempt, complete and nonfinite runs are
kept. Before each extra run the process makes start's cost check with start's reading and estimate plus the extra runs
decided in it (the answer of 2026-12-24); over 48.9 it stops without that run and writes why. det runs norm and then,
after test 2 passed, det (--deterministic), each its own process; rule H follows. aux runs x0.5 and x2 at line 3's
best LR; rule F follows. polar runs todo2_polar.py measure and then detcall (--impls the candidates that met
acceptance 2 and 3; omitted when none did) on stage 1's dump; postcheck runs todo2_polar.py postcheck on every
dump_step382.pt of line 1's sweep. Decided values go once into Drive's todo2/decisions/<name>.json with their inputs
(run ids and the SHA-256 of the files read); a run's ledger names the decided values it uses and their file.
The supervisor, its files, the ledger's required fields, watch (no loss is shown), stop and classify are stage 1's
(todo1_run.py). drivecheck reads every file a stage-2 run's mirror logs call ok back from Drive (runs written from
this machine's boot id are listed as not checkable). decisions shows what has been decided and the items that may
start, and writes nothing. finish-check: no stage-2 process here, every local ledger closed and on Drive, every local
copy ok. close-todo1-drivecheck closes stage 1's usage-only drivecheck record (todo1.md "残っていること") once.

Taken from stage 1 and changed only in its names (exp07-todo1 -> exp07-todo2, todo1/ -> todo2/), as todo1_common took
exp04's: todo1_common.py's current_session, attempts, run_status, unit_state, record_folders, new_record_folder,
default_drive, current_file; todo1_run.py's session_begin, session_add, session_purchase, session_end (end adds the
units per hour and the GPU kind), setup (adds Drive's usage), processes_here, setup_problems, ledger_template (stage 2's
fields), start, launch, Supervisor.run (stops after a command whose runs did not end as they should), repush,
watch_line, watch, stop_request, classify (alive also knows todo2_run), drive_usage (as drive_quota: storageQuota
only) and drivecheck (checks what it can). Imported unchanged from todo1_run.py: probe, probe_command, units_arg, read_at_arg, run_cmd,
header_tokens, reserved_text, mirror_ok_rows, settings_sha256, gpucheck_files, this_gpu, Sampler, Syncer, the rest of
Supervisor, last_step_line, drive_api_folder, drivecheck_files.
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


R1 = _load("todo1_run", "exp07_todo1_run_tool")  # the alias stage 1's tests use, so both share one module
TC = R1.TC
C = TC.C
I = _load("todo2_items", "exp07_todo2_items")
R = _load("todo2_rules", "exp07_todo2_rules")

THIS = Path(__file__).resolve()
TRAIN = HERE / "train_exp07.py"
POLAR = HERE / "todo2_polar.py"
GPUTESTS = HERE / "todo1_gputests.py"
FETCH_DATA = R1.FETCH_DATA
EXIT_REFUSED = 3
RERUN = (None, "interrupted", "no_ledger")  # a unit whose next attempt runs (stage 1's rule)
ENDED_OK = ("complete", "nonfinite")  # a sweep's or an auxiliary run's end that rule C takes as a result
STOP_NOTE = "none per run: todo2.md stops stage 2 when used + remaining > 48.9 units (start's and the sweeps' checks)"

probe = R1.probe
probe_command = R1.probe_command
units_arg, read_at_arg = R1.units_arg, R1.read_at_arg
run_cmd = R1.run_cmd
header_tokens, reserved_text = R1.header_tokens, R1.reserved_text
mirror_ok_rows = R1.mirror_ok_rows
settings_sha256 = R1.settings_sha256
gpucheck_files = R1.gpucheck_files
this_gpu = R1.this_gpu
Sampler, Syncer = R1.Sampler, R1.Syncer
last_step_line = R1.last_step_line
drive_api_folder, DRIVE_AUTH_HINT = R1.drive_api_folder, R1.DRIVE_AUTH_HINT
drivecheck_files = R1.drivecheck_files


# ----------------------------------------------------------------------------- paths and names

def default_drive():
    """MyDrive/optim-cbs/exp07/todo2: the mirror of the runs and every TODO2 record."""
    return TC.exp07_drive() / "todo2"


def todo1_drive():
    return TC.exp07_drive() / "todo1"


def current_file():
    return C.tmp_dir() / "todo2_current_process"


def decisions_dir(drive):
    return Path(drive) / "decisions"


def item_of(unit):
    """The item a training unit (a run id without its attempt) belongs to, or None."""
    role = I.role_of(unit)
    if role == "sweep":
        line, tag = I.line_of_name(unit), I.tag_of(unit)
        if line == 1 and tag == "cur":
            return "sweep1cur"
        return f"sweep{line}" if tag is None else None
    return role if role in ("det", "aux", "ewa65k") else None


def gpu_name_of(gpu):
    return gpu if gpu else "cpu"


def dump_prefix():
    """todo2.md 段2を始める条件 4: stage 1's dump starts 9d1f311a; a test may name another prefix."""
    if C.test_mode() and os.environ.get("EXP07_TEST_DUMP_PREFIX") is not None:
        return os.environ["EXP07_TEST_DUMP_PREFIX"]
    return I.DUMP_SHA256_PREFIX


def polar_tool():
    """todo2_polar.py; in test mode EXP07_TEST_POLAR_TOOL may name a stand-in."""
    if C.test_mode() and os.environ.get("EXP07_TEST_POLAR_TOOL"):
        return os.environ["EXP07_TEST_POLAR_TOOL"]
    return str(POLAR)


def shrink(run):
    """Test mode only: EXP07_TEST_TODO2_SHRINK (JSON: batch_tokens, microbatch_seqs, val_microbatch_seqs, steps,
    det_steps, mid, ewa_taus) makes a run small under its stage-2 name; outside the test mode a run is never changed."""
    if not C.test_mode() or not os.environ.get("EXP07_TEST_TODO2_SHRINK"):
        return run
    s = json.loads(os.environ["EXP07_TEST_TODO2_SHRINK"])
    steps = s["det_steps"] if run["timing"] else s["steps"]
    out = dict(run, batch_tokens=s["batch_tokens"], microbatch_seqs=s["microbatch_seqs"],
               val_microbatch_seqs=s["val_microbatch_seqs"], max_steps=steps, ewa_taus=list(s["ewa_taus"]))
    out["extra_val"] = [dict(e, step=s["mid"]) for e in run["extra_val"]]
    if run.get("dump_step") is not None:
        out["dump_step"] = steps
    return out


# ----------------------------------------------------------------------------- copied from todo1_common (names)

def current_session(drive):
    rid = C.runtime_id()
    mine = [s for s in TC.open_sessions(drive) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open session of this runtime ({rid}); run `todo2_run.py session begin` first (open "
                          f"sessions: {[s['session_id'] for s in TC.open_sessions(drive)]})")
    return mine[0]


def attempts(drive, unit, runs_root=None):
    """[(attempt, run_id)] of every folder of a unit on Drive (and, given runs_root, locally)."""
    found = {}
    for root in [Path(drive)] + ([Path(runs_root)] if runs_root else []):
        for p in root.glob(f"{unit}_a*"):
            parsed = I.parse_run_id(p.name)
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
        if p.is_dir() and tail.isdigit() and (p / "record.json").exists():
            out.append((int(tail), p))
    return [p for _, p in sorted(out)]


def new_record_folder(drive, role, gpu=None):
    """The next free folder exp07-todo2-<role>[_<gpu>]_a<k> (k counts every folder of the record, failed ones too)."""
    pat = f"{I.PREFIX}{role}_" + (f"{gpu}_" if gpu else "")
    nums = [int(p.name.rpartition("_a")[2]) for p in Path(drive).glob(pat + "a*")
            if p.is_dir() and p.name.rpartition("_a")[2].isdigit()]
    k = max(nums, default=0) + 1
    return Path(drive) / f"{pat}a{k}", k


def records(drive, role):
    """Every record of a role (any GPU kind), oldest first by its folder's attempt."""
    out = []
    for p in Path(drive).glob(f"{I.PREFIX}{role}_*"):
        tail = p.name.rpartition("_a")[2]
        if p.is_dir() and tail.isdigit() and (p / "record.json").exists():
            out.append((int(tail), p.name, C.read_json(p / "record.json"), p))
    return [(p, r) for _, _, r, p in sorted(out, key=lambda t: (t[0], t[1]))]


def last_complete(drive, role):
    done = [(p, r) for p, r in records(drive, role) if r.get("status") == "complete"]
    return done[-1] if done else (None, None)


# ----------------------------------------------------------------------------- sessions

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


def session_units(sess):
    """A session's units (exp04's rule: its first reading - its last, plus every unit bought in it)."""
    return TC.used_so_far([sess])


def per_hour(sess):
    """todo2.md "L4では1時間あたりのユニットを記録" (on every GPU): the session's units over its connected hours,
    or None when the connected time is not known (a session closed from another runtime)."""
    units = session_units(sess)
    secs = sess.get("connected_s")
    if not secs:
        return dict(units=str(units), connected_s=None, units_per_hour=None,
                    note="closed from another runtime: the connected time is not known")
    return dict(units=str(units), connected_s=secs,
                units_per_hour=str((units / (Decimal(repr(float(secs))) / 3600)).quantize(Decimal("0.0001"))))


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


# ----------------------------------------------------------------------------- Drive's usage and setup

def drive_quota():
    """Drive's storageQuota by the Drive API (read only), after the kernel allowed it (cell 0-2b), as todo1_run's
    drive_usage reads it; the API's Drive must hold MyDrive/optim-cbs/exp07, so that it is the mounted account's."""
    from googleapiclient.discovery import build
    try:
        svc = build("drive", "v3", cache_discovery=False)
        quota = svc.about().get(fields="storageQuota").execute()["storageQuota"]
    except Exception as e:  # the credentials or the request: the kernel has not allowed the access
        raise C.ToolError(f"Drive APIを読めない（{type(e).__name__}: {e}）。{DRIVE_AUTH_HINT}") from e
    try:
        top = drive_api_folder(svc, "root", "optim-cbs")
        exp = drive_api_folder(svc, top, "exp07") if top else None
    except Exception as e:
        raise C.ToolError(f"Drive APIでMyDrive/optim-cbs/exp07を探せない（{type(e).__name__}: {e}）") from e
    if exp is None:
        raise C.ToolError("Drive APIのアカウントにMyDrive/optim-cbs/exp07がない。0-2のmountと同じアカウントで0-2bを実行する")
    return quota


def drive_bytes(quota):
    return int(quota["usageInDrive"])


def processes_here():
    """The todo2 processes of this runtime whose supervisor still lives."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("process_*/process.json")) if root.is_dir() else []:
        try:
            spec = C.read_json(p)
        except (OSError, ValueError):
            continue
        if spec.get("group") == I.GROUP and spec.get("status") != "ended" and \
                C.alive_here(spec.get("supervisor_pid"), "todo2_run"):
            out.append(spec["process_id"])
    return out


def fetch_data(data):
    return run_cmd([sys.executable, "-u", str(FETCH_DATA), "--data", str(data)], env=TC.child_env(),
                   timeout=6 * 3600)


def run_test4(data, out_json):
    return run_cmd([sys.executable, "-u", str(GPUTESTS), "data", "--data", str(data), "--reserved",
                    str(TC.reserved_json_local()), "--out", str(out_json)], env=TC.child_env())


def setup(drive):
    TC.require_drive()
    sess = current_session(drive)
    if processes_here():
        raise C.ToolError(f"todo2 processes still run here: {processes_here()}")
    info = probe()
    gpu = info.get("gpu_kind")
    folder, k = new_record_folder(drive, "setup", gpu or "unknown")
    rec = dict(record_id=folder.name, role="setup", gpu=gpu, attempt=k, experiment=I.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), probe=info, commit=TC.commit(), revision=TC.REVISION, hf_repo=TC.HF_REPO,
               drive_stop_bytes=I.DRIVE_STOP_BYTES, steps=[])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        if info["failures"]:
            raise C.ToolError("probe: " + "; ".join(info["failures"]))
        quota = drive_quota()
        rec.update(storage_quota=quota, drive_usage_bytes=drive_bytes(quota))
        if rec["drive_usage_bytes"] > I.DRIVE_STOP_BYTES:
            raise C.ToolError(f"Drive's usageInDrive {rec['drive_usage_bytes']} bytes is over {I.DRIVE_STOP_BYTES} "
                              "(todo2.md 段2を始める条件)")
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
            raise C.ToolError(f"the 17 training files hold {rec['train_tokens']} tokens, fewer than "
                              f"{TC.MIN_TRAIN_TOKENS}")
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
        rec["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


def setup_problems(drive):
    """Why nothing may start here, or []: setup's files in this runtime and this machine's last complete setup record
    with test 4 passed (todo1_run.setup_problems on stage 2's records)."""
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
    boot = C.boot_id()
    recs = [C.read_json(f / "record.json") for gpu in I.GPU_KINDS for f in record_folders(drive, "setup", gpu)]
    mine = [rec for rec in recs if rec.get("boot_id") == boot and rec.get("status") == "complete"]
    if not mine:
        out.append("no complete setup record of this machine")
    elif (mine[-1].get("test4") or {}).get("passed") is not True:
        out.append(f"test 4 did not pass in this machine's last complete setup record ({mine[-1].get('record_id')})")
    return out


# ----------------------------------------------------------------------------- the runs of stage 2 on Drive

def all_units(drive, runs_root=None):
    """Every training unit of stage 2 with a folder on Drive (and locally, given runs_root)."""
    names = set()
    for root in [Path(drive)] + ([Path(runs_root)] if runs_root else []):
        if not root.is_dir():
            continue
        for p in root.glob(f"{I.PREFIX}*"):
            parsed = I.parse_run_id(p.name)
            if p.is_dir() and parsed is not None and I.role_of(p.name) in I.ROLES:
                names.add(parsed[0])
    return sorted(names)


def item_units(drive, item, runs_root=None):
    return [u for u in all_units(drive, runs_root) if item_of(u) == item]


def run_folder(drive, rid, runs_root=None):
    """Where a run's records are read: the local folder when it holds end.json, else Drive's."""
    if runs_root and (Path(runs_root) / rid / "end.json").exists():
        return Path(runs_root) / rid
    return Path(drive) / rid


def run_record(drive, rid, runs_root=None):
    """dict(name, status, rows, max_steps, folder, files) of a run that has ended, for the rules."""
    folder = run_folder(drive, rid, runs_root)
    end = C.read_json(folder / "end.json")
    cfg = C.read_json(folder / "config.json")
    files = {n: C.sha256_file(folder / n) for n in ("end.json", "config.json", "val.jsonl")
             if (folder / n).exists()}
    # a run that diverged early may have no val row: rule A needs none of a run that is not complete
    rows = C.read_jsonl(folder / "val.jsonl") if (folder / "val.jsonl").exists() else []
    return dict(name=rid, status=end["status"], rows=rows,
                max_steps=cfg["run"]["max_steps"], lr=cfg["run"]["lr_ref"], folder=str(folder), files=files,
                config=cfg)


def group_kinds(drive, item, runs_root=None):
    group = I.group_of(item)
    return {I.gpu_of(u) for u in all_units(drive, runs_root) if item_of(u) in group}


# ----------------------------------------------------------------------------- decisions

def decision_path(drive, name):
    return decisions_dir(drive) / f"{name}.json"


def read_decision(drive, name):
    p = decision_path(drive, name)
    return C.read_json(p) if p.exists() else None


def decision_ref(drive, name):
    p = decision_path(drive, name)
    return dict(file=f"decisions/{name}.json", sha256=C.sha256_file(p))


def write_decision(drive, name, obj):
    """A decided value, written once with its inputs; a second write must decide the same value."""
    old = read_decision(drive, name)
    if old is not None:
        if old.get("value") != obj.get("value"):
            raise C.ToolError(f"decisions/{name}.json decided {old.get('value')!r}; the records now give "
                              f"{obj.get('value')!r} (a decision is not made again)")
        return old
    rec = dict(obj, name=name, decided_at=C.iso(), commit=TC.commit(), runtime_id=C.runtime_id(),
               boot_id=C.boot_id(), test_mode=C.test_mode())
    TC.drive_write(decision_path(drive, name), C.json_text(rec), create=True)
    return rec


# ----------------------------------------------------------------------------- sweeps: rules A to D on the records

def sweep_points(drive, item, runs_root=None):
    """{lr: dict(lr, unit, status, attempt, run_id, next_attempt, grid, gpu)} of a sweep's units."""
    grid = I.GRIDS[I.SWEEP_LINE[item]]
    pts = {}
    for unit in item_units(drive, item, runs_root):
        lr = I.lr_of(unit)
        if lr in pts:
            raise C.ToolError(f"{item}: two units with LR {lr}: {pts[lr]['unit']} and {unit}")
        status, att, rid, nxt = unit_state(drive, unit, runs_root)
        pts[lr] = dict(lr=lr, unit=unit, status=status, attempt=att, run_id=rid, next_attempt=nxt, grid=lr in grid,
                       gpu=I.gpu_of(unit))
    return pts


def first_reason(drive, p, runs_root=None):
    """The rule (B下, B上, C下, C上) that added an extra point: its first attempt's ledger."""
    found = attempts(drive, p["unit"], runs_root)
    led = TC.read_ledger(drive, found[0][1]) if found else None
    return (led or {}).get("sweep_reason")


def sweep_next_action(drive, item, runs_root=None, versions=None):
    """What a sweep does next, from its records: dict(kind=grid|retry|extra|done|ask, ...). grid: a grid point (new, or
    an interrupted one's next attempt); retry: an interrupted extra point's next attempt; extra: rules B and C add a
    point (lr, reason); done: rule D's center and mark; ask: a run that stops stage 2, or every point diverged."""
    versions = R.V15 if versions is None else versions
    line = I.SWEEP_LINE[item]
    grid = I.GRIDS[line]
    pts = sweep_points(drive, item, runs_root)
    extras = sorted((p for p in pts.values() if not p["grid"]), key=lambda p: p["lr"])
    base = dict(item=item, line=line, n_added=len(extras), points=pts)
    for k in I.GRID_ORDER:
        p = pts.get(grid[k])
        if p is None:
            return dict(base, kind="grid", lr=grid[k], unit=None, attempt=1, retry_of=None, pending_extras=0)
        if p["status"] in RERUN:
            return dict(base, kind="grid", lr=p["lr"], unit=p["unit"], attempt=p["next_attempt"],
                        retry_of=p["run_id"] if p["status"] == "interrupted" else None, pending_extras=0)
        if p["status"] not in ENDED_OK:
            return dict(base, kind="ask", reason=f"{p['run_id']} ended {p['status']}", pending_extras=0)
    for p in extras:
        if p["status"] not in RERUN and p["status"] not in ENDED_OK:
            return dict(base, kind="ask", reason=f"{p['run_id']} ended {p['status']}", pending_extras=0)
    again = [p for p in extras if p["status"] in RERUN]
    if again:
        p = again[0]
        return dict(base, kind="retry", lr=p["lr"], unit=p["unit"], attempt=p["next_attempt"],
                    retry_of=p["run_id"] if p["status"] == "interrupted" else None,
                    reason=first_reason(drive, p, runs_root), pending_extras=len(again))
    recs = {lr: run_record(drive, p["run_id"], runs_root) for lr, p in pts.items()}
    points = [dict(lr=lr, score=R.score(recs[lr], versions)) for lr in sorted(pts)]
    nxt = R.sweep_next(points, len(extras))
    base.update(scored=points, inputs=[dict(run_id=recs[lr]["name"], status=recs[lr]["status"],
                                            files=recs[lr]["files"]) for lr in sorted(pts)])
    if nxt["kind"] == "add":
        return dict(base, kind="extra", lr=nxt["lr"], unit=None, attempt=1, retry_of=None, reason=nxt["reason"],
                    rule=dict(raw_lr=nxt["raw_lr"], best=nxt["best"], lower=nxt["lower"], upper=nxt["upper"]),
                    pending_extras=1)
    if nxt["mark"] == R.ALL_DIVERGED:
        return dict(base, kind="ask", reason=f"{item}: every point diverged (todo2.md 決め方: 全部発散)", rule=nxt,
                    pending_extras=0)
    return dict(base, kind="done", rule=nxt, pending_extras=0)


def sweep_decision_value(act, drive, runs_root=None):
    nxt = act["rule"]
    pts = act["points"]
    return dict(center=nxt["center"], mark=nxt["mark"], versions="V15",
                best=dict(lr=nxt["best"]["lr"], score=nxt["best"]["score"], run_id=pts[nxt["best"]["lr"]]["run_id"]),
                lower=None if nxt["lower"] is None else dict(nxt["lower"], run_id=pts[nxt["lower"]["lr"]]["run_id"]),
                upper=None if nxt["upper"] is None else dict(nxt["upper"], run_id=pts[nxt["upper"]["lr"]]["run_id"]),
                parabola=nxt["parabola"], note=nxt.get("note"),
                points=[dict(p, run_id=pts[p["lr"]]["run_id"], grid=pts[p["lr"]]["grid"],
                             status=pts[p["lr"]]["status"]) for p in act["scored"]],
                extras=[dict(lr=p["lr"], run_id=p["run_id"], reason=first_reason(drive, p, runs_root))
                        for p in sorted(pts.values(), key=lambda q: q["lr"]) if not p["grid"]])


def sweep_decision(drive, item, runs_root=None, write=True):
    """The center of a done sweep (decisions/<item>.json), or None while it is not done."""
    if write and read_decision(drive, item) is not None:
        return read_decision(drive, item)
    act = sweep_next_action(drive, item, runs_root)
    if act["kind"] != "done":
        return None
    obj = dict(kind="sweep_center", item=item, line=act["line"], value=sweep_decision_value(act, drive, runs_root),
               inputs=act["inputs"])
    return write_decision(drive, item, obj) if write else obj


# ----------------------------------------------------------------------------- test 2, rules H and F

def det_units_found(drive, runs_root=None):
    out = {}
    for unit in item_units(drive, "det", runs_root):
        out[I.tag_of(unit)] = unit
    return out


def det_state(drive, runs_root=None):
    """{tag: (status, attempt, run_id, next)} of det's norm and det units."""
    found = det_units_found(drive, runs_root)
    return {tag: unit_state(drive, found[tag], runs_root) if tag in found else (None, None, None, 1)
            for tag in ("norm", "det")}


def test2_value(drive, runs_root=None):
    """todo2.md test 2 (the answer of 2026-12-24): the norm run's and stage 1's gpucheck seed 1 (A100) run's
    init_params_sha256 (config.json) and data_manifest_hash (ledger) are the same; besides, config.json's data order,
    tokens and reserved_files_sha256 are compared and recorded (a difference stops stage 2 for a talk). Stage 1's
    config.json is the copy its mirror logs call ok (gpucheck_files); its ledger is todo1/<run_id>/supervisor/."""
    st = det_state(drive, runs_root)["norm"]
    if st[0] != "complete":
        return None
    rid = st[2]
    folder = run_folder(drive, rid, runs_root)
    cfg2 = C.read_json(folder / "config.json")
    led2 = TC.read_ledger(drive, rid) or {}
    got = gpucheck_files(todo1_drive(), ("config",))
    f1 = got["files"]["config"]
    cfg1 = C.read_json(Path(f1["path"]))
    led1 = TC.read_ledger(todo1_drive(), got["run_id"]) or {}
    same_init = cfg1.get("init_params_sha256") == cfg2.get("init_params_sha256") and cfg2.get("init_params_sha256")
    same_manifest = led1.get("data_manifest_hash") == led2.get("data_manifest_hash") and \
        led2.get("data_manifest_hash")
    data = {k: (cfg1.get("data") or {}).get(k) == (cfg2.get("data") or {}).get(k)
            for k in ("order", "tokens", "reserved_files_sha256")}
    return dict(
        value=dict(passed=bool(same_init and same_manifest), init_params_same=bool(same_init),
                   manifest_same=bool(same_manifest), data_same=all(data.values()), data=data),
        stage2=dict(run_id=rid, config=str(folder / "config.json"), config_sha256=C.sha256_file(folder / "config.json"),
                    init_params_sha256=cfg2.get("init_params_sha256"),
                    data_manifest_hash=led2.get("data_manifest_hash")),
        stage1=dict(run_id=got["run_id"], config=f1["path"], config_sha256=f1["sha256"],
                    init_params_sha256=cfg1.get("init_params_sha256"),
                    data_manifest_hash=led1.get("data_manifest_hash"),
                    ledger=str(TC.ledger_path(todo1_drive(), got["run_id"]))))


def test2_decision(drive, runs_root=None, write=True):
    if write and read_decision(drive, "test2") is not None:
        return read_decision(drive, "test2")
    obj = test2_value(drive, runs_root)
    if obj is None:
        return None
    obj = dict(obj, kind="test2")
    return write_decision(drive, "test2", obj) if write else obj


def polar_record(drive):
    """The last complete polar record, or None."""
    return last_complete(drive, "polar")[1]


def polar_method(rec):
    """The method line 1 uses: polar's chosen candidate, or "current"."""
    impl = (rec.get("choice") or {}).get("polar_impl")
    return impl if impl else "current"


def timing_rows(drive, rid, runs_root=None):
    folder = run_folder(drive, rid, runs_root)
    return C.read_jsonl(folder / "timing.jsonl"), C.sha256_file(folder / "timing.jsonl")


def rule_h_decision(drive, runs_root=None, write=True):
    if write and read_decision(drive, "rule_H") is not None:
        return read_decision(drive, "rule_H")
    st = det_state(drive, runs_root)
    rec = polar_record(drive)
    if st["norm"][0] != "complete" or st["det"][0] != "complete" or rec is None:
        return None
    norm, nsha = timing_rows(drive, st["norm"][2], runs_root)
    det, dsha = timing_rows(drive, st["det"][2], runs_root)
    detcall = ((rec.get("parts") or {}).get("detcall") or {}).get("result") or {}
    res = R.mode(norm, det, detcall, polar_method(rec))
    obj = dict(kind="rule_H", value=dict(mode=res["mode"], ratio_ok=res["ratio_ok"], method=res["method"],
                                         method_raised=res["method_raised"]),
               t_norm=res["t_norm"], t_det=res["t_det"], ratio=res["ratio"],
               inputs=dict(norm=dict(run_id=st["norm"][2], timing_sha256=nsha),
                           det=dict(run_id=st["det"][2], timing_sha256=dsha), polar=rec["record_id"]))
    return write_decision(drive, "rule_H", obj) if write else obj


def aux_state(drive, runs_root=None):
    """{mult: (status, attempt, run_id, next, unit)} of the auxiliary units found."""
    out = {}
    for unit in item_units(drive, "aux", runs_root):
        m = {v: k for k, v in I.AUX_TAGS.items()}[I.tag_of(unit)]
        out[m] = unit_state(drive, unit, runs_root) + (unit,)
    return out


def rule_f_decision(drive, runs_root=None, write=True):
    if write and read_decision(drive, "rule_F") is not None:
        return read_decision(drive, "rule_F")
    s3 = read_decision(drive, "sweep3") if write else (read_decision(drive, "sweep3") or sweep_decision(
        drive, "sweep3", runs_root, write=False))
    st = aux_state(drive, runs_root)
    if s3 is None or set(st) != set(I.AUX_MULTS) or any(st[m][0] not in ENDED_OK for m in I.AUX_MULTS):
        return None
    best = s3["value"]["best"]
    scores, inputs = {1.0: best["score"]}, dict(x1=dict(run_id=best["run_id"], decision="decisions/sweep3.json"))
    for m in I.AUX_MULTS:
        status, _, rid, _, unit = st[m]
        if I.lr_of(unit) != best["lr"]:
            raise C.ToolError(f"{rid} ran at LR {I.lr_of(unit)}, not line 3's best {best['lr']}")
        r = run_record(drive, rid, runs_root)
        scores[m] = R.score(r, R.V15)
        inputs[I.AUX_TAGS[m]] = dict(run_id=rid, status=status, files=r["files"])
    res = R.aux(scores)
    obj = dict(kind="rule_F", value=dict(mult=res["mult"]), scores=res["scores"], inputs=inputs)
    return write_decision(drive, "rule_F", obj) if write else obj


def ensure_decisions(drive, runs_root=None):
    """Every decision the records allow, written once (start, and the supervisor after its item); one already written
    is not computed again here (the summary computes each again and compares)."""
    test2_decision(drive, runs_root)
    rule_h_decision(drive, runs_root)
    for item in I.SWEEPS:
        if item_units(drive, item, runs_root):
            sweep_decision(drive, item, runs_root)
    rule_f_decision(drive, runs_root)


def mode_now(drive):
    d = read_decision(drive, "rule_H")
    return None if d is None else d["value"]["mode"]


# ----------------------------------------------------------------------------- items: done, cost, talks, prerequisites

def item_done(drive, item, runs_root=None):
    if item == "polar":
        return polar_record(drive) is not None
    if item == "det":
        return all(s[0] == "complete" for s in det_state(drive, runs_root).values())
    if item in I.SWEEPS:
        return bool(item_units(drive, item, runs_root)) and sweep_next_action(drive, item, runs_root)["kind"] == "done"
    if item == "aux":
        st = aux_state(drive, runs_root)
        return set(st) == set(I.AUX_MULTS) and all(st[m][0] in ENDED_OK for m in I.AUX_MULTS)
    if item == "ewa65k":
        units = item_units(drive, "ewa65k", runs_root)
        return bool(units) and unit_state(drive, units[0], runs_root)[0] == "complete"
    if item == "postcheck":
        return last_complete(drive, "postcheck")[1] is not None
    raise ValueError(item)


def postcheck_failed(drive):
    rec = last_complete(drive, "postcheck")[1]
    return rec is not None and rec.get("passed") is False


def done_items(drive, runs_root=None):
    return {i for i in I.ITEMS if item_done(drive, i, runs_root)}


def pending_extras(drive, done, runs_root=None):
    """[(item, n, lrs)]: the extra runs decided or due and not finished, of each sweep that is not done."""
    out = []
    for item in I.SWEEPS:
        if item in done or not item_units(drive, item, runs_root):
            continue
        act = sweep_next_action(drive, item, runs_root)
        if act["kind"] in ("retry", "extra"):
            lrs = [p["lr"] for p in act["points"].values() if not p["grid"] and p["status"] in RERUN]
            if act["kind"] == "extra":
                lrs.append(act["lr"])
            out.append((item, len(lrs), lrs))
    return out


def cost_report(drive, runs_root=None):
    used = TC.used_so_far(TC.sessions(drive))
    done = done_items(drive, runs_root)
    extras = pending_extras(drive, done, runs_root)
    rows = I.cost_rows(sessions_begun=len(TC.sessions(drive)), done=done, sweep1cur_needed=postcheck_failed(drive),
                       extras=[(i, n) for i, n, _ in extras])
    total, over = I.cost_total(used, rows)
    return dict(used=used, rows=rows, total=total, over=over, extras=extras, done=sorted(done))


def cost_lines(cost):
    lines = [f"units used by stage 2's sessions: {cost['used']}",
             "remaining estimate (todo2.md 費用と上限): " + (", ".join(f"{n} ({v})" for n, v in cost["rows"]) or "none"),
             f"used + remaining = {cost['total']} (stop above {I.STAGE2_STOP})"]
    if cost["over"]:
        lines.append(f"over {I.STAGE2_STOP}: nothing starts; stage 2 stops for a talk (todo2.md 止める条件)")
    return lines


def ask_problems(drive, runs_root=None):
    """todo2.md 止める規則とやり直し: what stops stage 2 for a talk."""
    out = []
    for unit in all_units(drive, runs_root):
        status, _, rid, _ = unit_state(drive, unit, runs_root)
        if status == "running":
            out.append(f"{rid} is still running (classify it first if it is not)")
        elif status in I.ASK_STATUSES:
            if status == "nonfinite" and item_of(unit) in I.NEXT_RUN_ITEMS:
                continue  # rule C's result
            out.append(f"{rid} ended {status}")
    for item in I.SWEEPS:
        if item_units(drive, item, runs_root):
            act = sweep_next_action(drive, item, runs_root)
            if act["kind"] == "ask" and "every point diverged" in act["reason"]:
                out.append(act["reason"])
    t2 = read_decision(drive, "test2")
    if t2 is not None:
        if not t2["value"]["passed"]:
            out.append("test 2 did not pass (decisions/test2.json)")
        if not t2["value"]["data_same"]:
            out.append(f"the data differ from stage 1's ({t2['value']['data']}; decisions/test2.json)")
    return out


def facts(drive, runs_root=None):
    """The prerequisites' facts (todo2_items.PREREQS); setup_here is start's setup_problems, checked before."""
    rec = polar_record(drive)
    return dict(setup_here=True, polar_complete=rec is not None,
                polar_chose=rec is not None and (rec.get("choice") or {}).get("polar_impl") is not None,
                det_complete=item_done(drive, "det", runs_root), mode_decided=read_decision(drive, "rule_H") is not None,
                sweep3_done=item_done(drive, "sweep3", runs_root), aux_done=item_done(drive, "aux", runs_root),
                aux_decided=read_decision(drive, "rule_F") is not None,
                sweep1_done=item_done(drive, "sweep1", runs_root), postcheck_failed=postcheck_failed(drive))


# ----------------------------------------------------------------------------- the runs of an item

def run_entry(entry, unit, attempt, retry_of, meta):
    run = shrink(dict(entry["run"]))
    return dict(run=dict(run, run_id=I.run_id(unit, attempt)),
                meta=dict(meta, unit=unit, attempt=attempt, retry_of=retry_of))


def sweep_inputs(drive, item):
    """The decided values a sweep's runs use, with their files: (mult, polar_impl, inputs)."""
    inputs = {}
    mode = read_decision(drive, "rule_H")
    inputs["mode"] = dict(value=mode["value"]["mode"], source=decision_ref(drive, "rule_H"))
    if I.SWEEP_LINE[item] == 3:
        mult = 1.0
    else:
        f = read_decision(drive, "rule_F")
        mult = f["value"]["mult"]
        inputs["aux_mult"] = dict(value=mult, source=decision_ref(drive, "rule_F"))
    impl = None
    if item == "sweep1":
        folder, rec = last_complete(drive, "polar")
        impl = (rec.get("choice") or {}).get("polar_impl")
        inputs["polar_impl"] = dict(value=impl, source=dict(file=f"{folder.name}/record.json",
                                                            sha256=C.sha256_file(folder / "record.json")))
    if item == "sweep1cur":
        folder, rec = last_complete(drive, "postcheck")
        inputs["postcheck"] = dict(value=rec.get("passed"), source=dict(
            file=f"{folder.name}/record.json", sha256=C.sha256_file(folder / "record.json")))
    return mult, impl, inputs


def build_sweep_run(act, plan):
    """The run of a sweep's next action (grid, retry or extra)."""
    item = plan["item"]
    entry = I.sweep_unit(item, act["lr"], plan["gpu"], plan["mult"], plan["data_dir"], plan["reserved"],
                         plan["polar_impl"])
    unit = act["unit"] or entry["unit"]
    why = {"grid": "grid", "retry": "extra", "extra": "extra"}[act["kind"]]
    return run_entry(entry, unit, act["attempt"], act["retry_of"],
                     dict(item=item, sweep_why=why, sweep_reason=act.get("reason"),
                          sweep_rule=act.get("rule") if act["kind"] == "extra" else None))


def plan_item(item, drive, info, runs_root=None):
    """The item's commands and the decided values it uses: dict(commands, inputs, plan), or None when it is done.
    Raises Refused when it must not start."""
    gpu = info["gpu_kind"]
    data_dir, reserved = str(TC.data_dir()), str(TC.reserved_json_local())
    mode = mode_now(drive)
    if item == "polar":
        if item_done(drive, "polar"):
            return None
        got = gpucheck_files(todo1_drive(), ("dump",))
        f = got["files"]["dump"]
        if not f["sha256"].startswith(dump_prefix()):
            raise C.Refused(f"stage 1's dump {f['path']} has SHA-256 {f['sha256']}, not {dump_prefix()}... "
                            "(todo2.md 段2を始める条件 4)")
        dump = dict(path=f["path"], sha256=f["sha256"], run_id=got["run_id"], mirror_row=f["mirror_row"])
        return dict(kind="tool", dump=dump, inputs={}, commands=[dict(kind="tool", part="measure"),
                                                                dict(kind="tool", part="detcall")])
    if item == "postcheck":
        if item_done(drive, "postcheck"):
            return None
        impl = polar_method(polar_record(drive))
        targets = postcheck_targets(drive, runs_root)
        if not targets:
            raise C.Refused("postcheck: no run of line 1's sweep reached its last step")
        return dict(kind="tool", impl=impl, targets=targets, inputs={},
                    commands=[dict(kind="tool", part=t["run_id"], target=t) for t in targets])
    if item == "det":
        st = det_state(drive, runs_root)
        cmds = []
        for entry, tag in zip(I.det_units(gpu, data_dir, reserved), ("norm", "det")):
            status, _, rid, nxt = st[tag]
            if status == "complete":
                continue
            if status not in RERUN:
                raise C.Refused(f"{rid} ended {status}: only an interrupted run is run again")
            found = det_units_found(drive, runs_root)
            unit = found.get(tag, entry["unit"])
            r = run_entry(entry, unit, nxt, rid if status == "interrupted" else None, dict(item="det"))
            cmds.append(dict(kind="train", runs=[r], flags=I.process_flags("det", mode=None, det_run=tag == "det")))
        return dict(kind="train", commands=cmds, inputs={}) if cmds else None
    if item in I.SWEEPS:
        act = sweep_next_action(drive, item, runs_root)
        if act["kind"] == "done":
            sweep_decision(drive, item, runs_root)
            return None
        if act["kind"] == "ask":
            raise C.Refused(act["reason"])
        mult, impl, inputs = sweep_inputs(drive, item)
        plan = dict(item=item, gpu=gpu, mult=mult, polar_impl=impl, data_dir=data_dir, reserved=reserved)
        first = build_sweep_run(act, plan)
        return dict(kind="sweep", plan=plan, inputs=inputs, act=act,
                    commands=[dict(kind="sweep", runs=[first], flags=I.process_flags(item, mode=mode))])
    if item == "aux":
        s3 = read_decision(drive, "sweep3")
        lr = s3["value"]["best"]["lr"]
        inputs = dict(lr_ref=dict(value=lr, source=decision_ref(drive, "sweep3"), rule="line 3's best point (V15)"),
                      mode=dict(value=mode, source=decision_ref(drive, "rule_H")))
        st = aux_state(drive, runs_root)
        runs = []
        for entry, m in zip(I.aux_units(lr, gpu, data_dir, reserved), I.AUX_MULTS):
            status, _, rid, nxt, unit = st.get(m, (None, None, None, 1, entry["unit"]))
            if status in ENDED_OK:
                continue
            if status not in RERUN:
                raise C.Refused(f"{rid} ended {status}: only an interrupted run is run again")
            runs.append(run_entry(entry, unit, nxt, rid if status == "interrupted" else None, dict(item="aux")))
        if not runs:
            return None
        return dict(kind="train", inputs=inputs, commands=[dict(kind="train", runs=runs,
                                                                flags=I.process_flags("aux", mode=mode))])
    if item == "ewa65k":
        s3, f = read_decision(drive, "sweep3"), read_decision(drive, "rule_F")
        lr, mult = s3["value"]["center"], f["value"]["mult"]
        inputs = dict(lr_ref=dict(value=lr, source=decision_ref(drive, "sweep3"), rule="line 3's center (rule D, V15)"),
                      aux_mult=dict(value=mult, source=decision_ref(drive, "rule_F")),
                      mode=dict(value=mode, source=decision_ref(drive, "rule_H")))
        entry = I.ewa65k_unit(lr, gpu, mult, data_dir, reserved)
        units = item_units(drive, "ewa65k", runs_root)
        unit = units[0] if units else entry["unit"]
        status, _, rid, nxt = unit_state(drive, unit, runs_root)
        if status == "complete":
            return None
        if status not in RERUN:
            raise C.Refused(f"{rid} ended {status}: only an interrupted run is run again")
        r = run_entry(entry, unit, nxt, rid if status == "interrupted" else None, dict(item="ewa65k"))
        return dict(kind="train", inputs=inputs, commands=[dict(kind="train", runs=[r],
                                                                flags=I.process_flags("ewa65k", mode=mode))])
    raise ValueError(item)


def postcheck_targets(drive, runs_root=None):
    """Every line-1 sweep run that reached its last step (complete), with its dump_step<k>.pt (local or on Drive) whose
    SHA-256 is the last ok copy's in its mirror logs."""
    out = []
    for unit in item_units(drive, "sweep1", runs_root):
        status, _, rid, _ = unit_state(drive, unit, runs_root)
        if status != "complete":
            continue
        cfg = C.read_json(run_folder(drive, rid, runs_root) / "config.json")
        rel = f"dump_step{cfg['run']['dump_step']}.pt"
        row = mirror_ok_rows(drive, rid, runs_root).get(rel)
        if row is None:
            raise C.Refused(f"{rid}: no ok copy of {rel} in its mirror logs")
        for base in ([Path(runs_root) / rid] if runs_root else []) + [Path(drive) / rid]:
            path = base / rel
            if path.exists():
                sha = C.sha256_file(path)
                if sha != row["sha256"]:
                    raise C.Refused(f"{path}: SHA-256 {sha}, mirror_log has {row['sha256']}")
                out.append(dict(run_id=rid, path=str(path), sha256=sha, mirror_row=row))
                break
        else:
            raise C.Refused(f"{rid}: {rel} is neither local nor on Drive")
    return out


# ----------------------------------------------------------------------------- start and launch

def ledger_template(run, meta, base):
    """The ledger's fields at a run's start (exp04 todo1_ledger's 19 required fields, todo2.md "記録")."""
    polar, mu = run["polar"], run["mu"]
    item = meta["item"]
    # todo1_run's rule: the row of the item for its process; an extra run's own row (the request's EXTRA_COST)
    hours = round(I.EXTRA_COST[item] / I.A100_UNITS_PER_HOUR, 4) if meta.get("sweep_why") == "extra" else \
        I.estimated_gpu_hours(item)
    return dict(
        run_id=run["run_id"], protocol_revision=base["commit"], role=I.role_of(meta["unit"]),
        method=I.method(polar, mu), horizon_ot=f"fixed_{run['max_steps']}_steps",
        global_sequences=run["batch_tokens"] // 1024, tokens_per_update=run["batch_tokens"],
        seed_role="init_and_data_order", seed=run["seed"], model_parameters=TC.N_PARAMS,
        planned_tokens=run["max_steps"] * run["batch_tokens"], gpu_model=base["probe"].get("gpu_name"), gpu_count=1,
        estimated_gpu_hours=hours, hard_gpu_hour_cap=STOP_NOTE,
        data_manifest_hash=base["manifest_sha"], optimizer_config_hash=settings_sha256(run),
        lr_schedule_hash=base["code_sha"], experiment=I.EXPERIMENT,
        unit=meta["unit"], attempt=meta["attempt"], retry_of=meta.get("retry_of"), item=item,
        line=I.line_of(polar, mu), polar=polar, mu=mu, batch_tokens=run["batch_tokens"], lr_ref=run["lr_ref"],
        aux_mult=run["aux_mult"], warmup_steps=run["warmup_steps"], microbatch_seqs=run["microbatch_seqs"],
        max_steps=run["max_steps"], polar_impl=run.get("polar_impl"), dump_step=run.get("dump_step"),
        gpu_kind=base["probe"].get("gpu_kind"), gpu_fallback_l4=base["gpu_fallback_l4"], probe=base["probe"],
        session_id=base["session_id"], units_before=base["units_before"],
        drive_usage_bytes=base["drive_usage_bytes"], drive_stop_bytes=I.DRIVE_STOP_BYTES,
        deterministic=meta["flags"]["deterministic"], on_nonfinite=meta["flags"]["on_nonfinite"],
        inputs=base["inputs"], sweep_why=meta.get("sweep_why"), sweep_reason=meta.get("sweep_reason"),
        sweep_rule=meta.get("sweep_rule"), cost_check=meta.get("cost_check"), test_mode=C.test_mode(),
        code_file=TC.CODE_REL, code_sha256=base["code_sha"], wandb_status="not_attempted", wandb_url=None)


def start(args):
    drive = Path(args.drive) if args.drive else default_drive()
    runs_root = C.runs_root()
    TC.require_drive()
    # 1
    if not C.test_mode() and TC.REPO.resolve() != TC.colab_repo().resolve():
        raise C.ToolError(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    if not C.test_mode() and TC.repo_problems():
        raise C.ToolError("; ".join(TC.repo_problems()))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo2 process still runs here: {here} (watch it, or stop it)")
    # 2
    sess = session_add(drive, "units", args.units_now, source=f"start {args.item}")
    ensure_decisions(drive, runs_root)
    # 3
    cost = cost_report(drive, runs_root)
    print("\n".join(cost_lines(cost)))
    if cost["over"]:
        return EXIT_REFUSED, None
    # 4
    problems = ask_problems(drive, runs_root)
    if problems:
        raise C.Refused("stage 2 stops for a talk (todo2.md 止める規則とやり直し): " + "; ".join(problems))
    # 5
    info = probe()
    if info["failures"]:
        raise C.Refused("probe: " + "; ".join(info["failures"]))
    bad = I.gpu_problems(args.item, info.get("gpu_kind"), args.gpu_fallback_l4,
                         group_kinds(drive, args.item, runs_root))
    if bad:
        raise C.Refused("GPU: " + "; ".join(bad))
    # 6
    bad = setup_problems(drive)
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    bad = I.prereq_problems(args.item, facts(drive, runs_root))
    if bad:
        raise C.Refused("; ".join(bad))
    # 7
    usage = drive_bytes(drive_quota())
    print(f"Drive usageInDrive: {usage} bytes (stop above {I.DRIVE_STOP_BYTES})")
    if usage > I.DRIVE_STOP_BYTES:
        raise C.Refused(f"Drive's usageInDrive {usage} bytes is over {I.DRIVE_STOP_BYTES} (todo2.md 段2を始める条件)")
    plan = plan_item(args.item, drive, info, runs_root)
    if plan is None:
        print(f"nothing to start: {args.item} is done")
        return 0, None
    return 0, launch(args.item, plan, drive, info, sess, args.units_now, usage, args.gpu_fallback_l4, cost)


def train_argv(cmd, pdir, drive):
    argv = ["--runs", str(pdir / f"runs_{cmd['index']}.json"), "--out-dir", str(C.runs_root()), "--mirror-dir",
            str(drive), "--on-nonfinite", cmd["flags"]["on_nonfinite"], "--resume-every", cmd["flags"]["resume_every"]]
    if cmd["flags"]["deterministic"]:
        argv.append("--deterministic")
    if C.test_mode() and os.environ.get("EXP07_TEST_NO_COMPILE") == "1":
        argv.append("--no-compile")
    return argv


def command_line_of(cmd, pdir, drive, torchrun):
    head = [torchrun, "--standalone", "--nproc_per_node=1"]
    if cmd["kind"] == "sweep":
        return head + [str(THIS), "sweep-entry", "--process", pdir.name[len("process_"):], "--index",
                       str(cmd["index"]), "--", *train_argv(cmd, pdir, drive)]
    return head + [str(TRAIN), *train_argv(cmd, pdir, drive)]


def cap_of(cost, item):
    """The answer of 2026-12-24: start's reading and estimate, for the sweep's own checks."""
    pending = [lr for i, _, lrs in cost["extras"] if i == item for lr in lrs]
    return dict(used=str(cost["used"]), rows=[[n, str(v)] for n, v in cost["rows"]], pending_lrs=pending)


def launch(item, plan, drive, info, sess, units_before, usage, fallback, cost):
    pid = C.compact()
    pdir = C.supervisor_root() / f"process_{pid}"
    pdir.mkdir(parents=True)
    commit = TC.commit()
    manifest = TC.data_root() / "manifest.json"
    base = dict(commit=commit, probe=info, manifest_sha=C.sha256_file(manifest) if manifest.exists() else None,
                code_sha=C.sha256_file(TRAIN), session_id=sess["session_id"], units_before=units_before,
                drive_usage_bytes=usage, gpu_fallback_l4=bool(fallback), inputs=plan["inputs"], process_id=pid)
    cmds, ledgers = plan["commands"], {}
    torchrun = info.get("torchrun") or "torchrun"
    record = None
    if plan["kind"] == "tool":
        folder, k = new_record_folder(drive, item, "a100")
        record = folder
        rec = dict(record_id=folder.name, role=item, gpu="a100", attempt=k, experiment=I.EXPERIMENT,
                   status="running", started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                   session_id=sess["session_id"], commit=commit, test_mode=C.test_mode(), probe=info,
                   process_id=pid, drive_usage_bytes=usage, parts={})
        if item == "polar":
            rec.update(dump=plan["dump"])
        else:
            rec.update(polar_impl=plan["impl"], targets=plan["targets"],
                       polar_record=last_complete(drive, "polar")[0].name)
        TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
        py = R1.torch_python()
        for k, cmd in enumerate(cmds):
            cmd.update(index=k, run_ids=[], entry="tool", out=str(pdir / f"tool_{k}.json"))
            if item == "polar" and cmd["part"] == "measure":
                cmd["command"] = [py, "-u", polar_tool(), "measure", "--dump", plan["dump"]["path"], "--dump-sha256",
                                  plan["dump"]["sha256"], "--out", cmd["out"]]
            elif item == "polar":
                cmd["command"] = None  # made from measure's output
            else:
                t = cmd["target"]
                cmd["command"] = [py, "-u", polar_tool(), "postcheck", "--dump", t["path"], "--dump-sha256",
                                  t["sha256"], "--impl", plan["impl"], "--out", cmd["out"]]
        drive_pdir = folder / f"process_{pid}"
    else:
        for k, cmd in enumerate(cmds):
            cmd.update(index=k, entry="train")
            runs = [r["run"] for r in cmd["runs"]]
            C.write_checked(pdir / f"runs_{k}.json", json.dumps(runs, indent=1) + "\n")
            for r in cmd["runs"]:
                ledgers[r["run"]["run_id"]] = ledger_template(r["run"], dict(r["meta"], flags=cmd["flags"]), base)
            cmd["run_ids"] = [r["run"]["run_id"] for r in cmd["runs"]]
            cmd["metas"] = {r["run"]["run_id"]: r["meta"] for r in cmd["runs"]}
            cmd["command"] = command_line_of(cmd, pdir, drive, torchrun)
            cmd.pop("runs")
        drive_pdir = Path(drive) / cmds[0]["run_ids"][0] / "supervisor" / f"process_{pid}"
    spec = dict(process_id=pid, group=I.GROUP, item=item, kind=plan["kind"], status="starting", created_at=C.iso(),
                runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"], commit=commit,
                test_mode=C.test_mode(), drive=str(drive), runs_root=str(C.runs_root()),
                drive_process_dir=str(drive_pdir), commands=cmds, chain=False, ledgers=ledgers, ledger_base=base,
                record=None if record is None else str(record), heartbeats=[], cost_at_start=dict(
                    used=str(cost["used"]), rows=[[n, str(v)] for n, v in cost["rows"]], total=str(cost["total"])))
    if plan["kind"] == "sweep":
        spec["plan"] = dict(plan["plan"], cap=cap_of(cost, item))
    C.write_checked(pdir / "process.json", C.json_text(spec))
    sess.setdefault("items", []).append(dict(item=item, process_id=pid, at=C.iso(), run_ids=[
        r for c in cmds for r in c["run_ids"]], record=None if record is None else record.name))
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
    print(f"process: {pid} ({item})")
    for cmd in cmds:
        print(f"runs: {', '.join(cmd['run_ids'])}" if cmd["run_ids"] else f"part: {cmd['part']}")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return pid


# ----------------------------------------------------------------------------- the sweeps' entry (in torchrun)

def cap_check(cap, item, lr, decided_here):
    """The answer of 2026-12-24: start's reading of used units plus start's estimate (this item's row included), the
    extra runs this process decided before, and the one about to start; an extra already in start's estimate
    (pending_lrs) is not counted twice."""
    rows = [(n, Decimal(v)) for n, v in cap["rows"]]
    cost = Decimal(repr(I.EXTRA_COST[item]))
    added = [x for x in decided_here if x not in cap["pending_lrs"]]
    if added:
        rows.append((f"足すrun（{item}、このprocessで決めたもの）×{len(added)}", cost * len(added)))
    if lr not in cap["pending_lrs"]:
        rows.append((f"足すrun（{item}、これから始める1本、LR {lr}）", cost))
    total, over = I.cost_total(Decimal(cap["used"]), rows)
    return dict(used=cap["used"], rows=[[n, str(v)] for n, v in rows], total=str(total), over=over,
                stop=str(Decimal(repr(I.STAGE2_STOP))), decided_here=list(decided_here),
                pending_at_start=list(cap["pending_lrs"]))


def sweep_entry(argv, **train_kw):
    """torchrun's script for a sweep: train_exp07.main with next_run choosing each later run from the records."""
    if "--" not in argv:
        raise C.ToolError("sweep-entry: the training arguments follow --")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(prog="todo2_run.py sweep-entry")
    ap.add_argument("--process", required=True)
    ap.add_argument("--index", required=True, type=int)
    args = ap.parse_args(argv[:cut])
    targv = argv[cut + 1:]
    pdir = C.supervisor_root() / f"process_{args.process}"
    spec = C.read_json(pdir / "process.json")
    plan = spec["plan"]
    drive, runs_root = Path(spec["drive"]), Path(spec["runs_root"])
    decided = pdir / f"decided_{args.index}.jsonl"
    here, failed = [], []

    def next_run(done):
        try:
            return plan_next(done)
        except Exception as e:  # noqa: BLE001 - the planner's failure ends the process as tool_error, recorded
            failed.append(e)
            C.append_checked(decided, dict(kind="error", at=C.iso(), error=f"{type(e).__name__}: {e}",
                                           traceback=traceback.format_exc()[-3000:]))
            print(f"todo2: the sweep's planner failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return None

    def plan_next(done):
        act = sweep_next_action(drive, plan["item"], runs_root)
        if act["kind"] in ("done", "ask"):
            C.append_checked(decided, dict(kind=act["kind"], at=C.iso(), reason=act.get("reason"),
                                           center=(act.get("rule") or {}).get("center"),
                                           mark=(act.get("rule") or {}).get("mark")))
            return None
        check = None
        if act["kind"] in ("extra", "retry"):
            check = cap_check(plan["cap"], plan["item"], act["lr"], here)
            if check["over"]:
                row = dict(kind="cap_stop", at=C.iso(), item=plan["item"], lr=act["lr"], reason=act["reason"],
                           check=check, process_id=spec["process_id"])
                C.append_checked(decided, row)
                TC.drive_write(decisions_dir(drive) / f"cap_stop_{plan['item']}_{spec['process_id']}.json",
                               C.json_text(row), create=True)
                print(f"todo2: over {I.STAGE2_STOP} units with the extra run at LR {act['lr']}: the process stops "
                      "without it (todo2.md 止める条件)", file=sys.stderr, flush=True)
                return None
            if act["lr"] not in plan["cap"]["pending_lrs"]:
                here.append(act["lr"])
        built = build_sweep_run(act, plan)
        built["meta"]["cost_check"] = check
        C.append_checked(decided, dict(kind="run", at=C.iso(), run=built["run"], meta=built["meta"]))
        return built["run"]

    T = _load("train_exp07", "exp07_train")
    try:
        T.main(targv, next_run=next_run, **train_kw)
        code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    return T.EXIT_CODES["tool_error"] if failed and code == 0 else code


# ----------------------------------------------------------------------------- supervisor

class Supervisor(R1.Supervisor):
    """todo1_run.Supervisor with stage 2's commands: a sweep's runs chosen inside its process, the tools of polar and
    postcheck, and no further command after one whose runs did not end as they should."""

    def __init__(self, process_id):
        super().__init__(process_id)
        self.halted = None

    def item(self):
        return self.spec["item"]

    def absorb(self, cmd):
        """The runs and the cap stop the sweep's next_run wrote (decided_<index>.jsonl)."""
        path = self.pdir / f"decided_{cmd['index']}.jsonl"
        rows = C.read_jsonl(path) if path.exists() else []
        changed = False
        for row in rows[cmd.get("absorbed", 0):]:
            if row["kind"] == "run":
                rid = row["run"]["run_id"]
                if rid not in cmd["run_ids"]:
                    cmd["run_ids"].append(rid)
                    cmd["metas"][rid] = row["meta"]
                    self.spec["ledgers"][rid] = ledger_template(row["run"], dict(row["meta"], flags=cmd["flags"]),
                                                                self.spec["ledger_base"])
            elif row["kind"] == "cap_stop":
                self.spec["cap_stop"] = row
                last = cmd["run_ids"][-1]
                if last in self.open:
                    self.open[last]["cap_stop_after"] = row
                    self.write_ledger(last, self.open[last])
                elif self.local_ledger(last).exists():
                    led = C.read_json(self.local_ledger(last))
                    led["cap_stop_after"] = row
                    self.write_ledger(last, led)
                self.sync.request(last)
            elif row["kind"] in ("done", "ask", "error"):
                self.spec["sweep_end"] = row
            cmd["absorbed"] = cmd.get("absorbed", 0) + 1
            changed = True
        if changed:
            self.save_spec()

    def watch_runs(self, cmd):
        if cmd["kind"] == "sweep":
            self.absorb(cmd)
        super().watch_runs(cmd)

    def run_command(self, cmd):
        if cmd["kind"] == "tool":
            return self.run_tool(cmd)
        return super().run_command(cmd)

    def run_tool(self, cmd):
        env = TC.child_env()
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(self.pdir / f"tool_{cmd['index']}.out", "ab") as out:
                self.proc = subprocess.Popen(cmd["command"], cwd=self.pdir, env=env, stdin=subprocess.DEVNULL,
                                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        cmd.update(pid=self.proc.pid, started_at=C.iso(), started_epoch=time.time())
        self.spec["status"] = "running"
        self.save_spec()
        if not (self.pdir / "started.json").exists():
            C.write_checked(self.pdir / "started.json", C.json_text(dict(
                supervisor_pid=os.getpid(), tool_pid=self.proc.pid, started_at=C.iso(), command=cmd["command"])))
        next_beat = time.time()
        while True:
            alive = self.proc.poll() is None
            if time.time() >= next_beat:
                self.heartbeat()
                next_beat += TC.tv("HEARTBEAT_S")
            if not alive:
                break
            time.sleep(TC.tv("POLL_S"))
        cmd.update(exit_code=self.proc.returncode, ended_at=C.iso(), ended_epoch=time.time())
        C.write_checked(self.pdir / f"exit_{cmd['index']}.json", C.json_text(dict(
            exit_code=self.proc.returncode, at=C.iso(), command_index=cmd["index"])))

    def command_ok(self, cmd):
        if cmd["kind"] == "tool":
            return cmd.get("exit_code") == 0 and Path(cmd["out"]).exists()
        if cmd.get("exit_code") != 0:
            return False
        allowed = ENDED_OK if self.item() in I.NEXT_RUN_ITEMS else ("complete",)
        for rid in cmd["run_ids"]:
            led = self.local_ledger(rid)
            if not led.exists() or C.read_json(led).get("status") not in allowed:
                return False
        return True

    # the records of the tools
    def record_path(self):
        return Path(self.spec["record"]) / "record.json"

    def tool_part(self, cmd):
        out = Path(cmd["out"])
        text = (self.pdir / f"tool_{cmd['index']}.out").read_text(errors="replace") if \
            (self.pdir / f"tool_{cmd['index']}.out").exists() else ""
        part = dict(status="complete" if self.command_ok(cmd) else "failed", exit_code=cmd.get("exit_code"),
                    started_at=cmd.get("started_at"), ended_at=cmd.get("ended_at"), command=cmd["command"],
                    output=text[-3000:])
        if out.exists():
            part["result"] = C.read_json(out)
            name = f"{cmd['part']}.json" if self.item() == "polar" else f"postcheck_{cmd['part']}.json"
            TC.drive_copy(out, Path(self.spec["record"]) / name)
            part["file"] = name
        return part

    def after_tool(self, cmd):
        rec = C.read_json(self.record_path())
        part = self.tool_part(cmd)
        rec["parts"][cmd["part"]] = part
        if self.item() == "polar" and cmd["part"] == "measure" and part["status"] == "complete":
            res = part["result"]
            impls = [m["name"] for m in res["methods"][1:] if m["accept2"] and m["accept3"]]
            rec.update(choice=res["choice"], detcall_impls=impls, detcall_impls_omitted=not impls)
            if not impls:
                rec["detcall_note"] = ("no candidate met acceptance 2 and 3: --impls omitted, detcall called the "
                                       "current method only")
            nxt = self.spec["commands"][cmd["index"] + 1]
            nxt["command"] = [R1.torch_python(), "-u", polar_tool(), "detcall", "--dump", rec["dump"]["path"],
                              "--dump-sha256", rec["dump"]["sha256"]] + (["--impls", ",".join(impls)] if impls else []) \
                + ["--out", nxt["out"]]
            self.save_spec()
        if self.item() == "postcheck":
            res = part.get("result") or {}
            part.update(run_id=cmd["part"], passed=res.get("passed"), failed2=res.get("failed2"),
                        failed3=res.get("failed3"))
        TC.drive_write(self.record_path(), C.json_text(rec))
        if part["status"] != "complete":
            self.halted = f"{cmd['part']} did not complete (exit code {cmd.get('exit_code')})"

    def finish_tool_record(self):
        rec = C.read_json(self.record_path())
        want = [c["part"] for c in self.spec["commands"]]
        ok = all((rec["parts"].get(p) or {}).get("status") == "complete" for p in want)
        rec.update(status="complete" if ok else "failed", ended_at=C.iso(), halted=self.halted)
        if self.item() == "postcheck" and ok:
            rec["passed"] = all(rec["parts"][p].get("passed") is True for p in want)
            if not rec["passed"]:
                rec["next"] = "線1の掃引を今の方法でやり直す（sweep1cur、約11.6ユニット）"
        TC.drive_write(self.record_path(), C.json_text(rec))

    def between(self, cmd):
        """After a command: the tools' records; test 2 after det's norm run."""
        if cmd["kind"] == "tool":
            self.after_tool(cmd)
            return
        if not self.command_ok(cmd):
            self.halted = f"command {cmd['index']} (exit code {cmd.get('exit_code')}): its runs did not all end " + (
                "complete or nonfinite" if self.item() in I.NEXT_RUN_ITEMS else "complete") + " with exit code 0"
            return
        if self.item() == "det" and any(I.tag_of(m["unit"]) == "norm" for m in cmd["metas"].values()):
            d = test2_decision(self.drive, self.runs_root)
            self.spec["test2"] = None if d is None else d["value"]
            if d is None or not d["value"]["passed"] or not d["value"]["data_same"]:
                self.halted = "test 2 did not pass or the data differ from stage 1's: det's det run does not start"

    def after_item(self):
        if self.spec["kind"] == "tool":
            self.finish_tool_record()
            return
        if self.item() == "det":
            d = rule_h_decision(self.drive, self.runs_root)
            self.spec["rule_H"] = None if d is None else d["value"]
        elif self.item() in I.SWEEPS:
            d = sweep_decision(self.drive, self.item(), self.runs_root)
            self.spec["sweep_center"] = None if d is None else d["value"]["center"]
        elif self.item() == "aux":
            d = rule_f_decision(self.drive, self.runs_root)
            self.spec["rule_F"] = None if d is None else d["value"]

    def run(self):
        """todo1_run.Supervisor.run, with between() after each command (a halt starts no further command) and
        after_item() at the end."""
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
            for cmd in self.spec["commands"]:
                self.run_command(cmd)
                self.between(cmd)
                self.save_spec()
                if self.halted:
                    break
            self.after_item()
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
            if error and self.spec["kind"] == "tool":
                try:
                    rec = C.read_json(self.record_path())
                    if rec.get("status") == "running":
                        rec.update(status="failed", error=error, ended_at=C.iso())
                        TC.drive_write(self.record_path(), C.json_text(rec))
                except Exception as e:  # noqa: BLE001
                    print(f"closing the record failed: {e}", flush=True)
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
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo2_run.py watch` copies it again",
                      flush=True)
        return 0


def repush(drive):
    """Local stage-2 supervisor ledgers that differ from Drive's (a last copy that failed) are written again."""
    root = C.supervisor_root()
    for p in sorted(root.glob(f"{I.PREFIX}*/ledger.json")) if root.is_dir() else []:
        led = C.read_json(p)
        if led.get("status") == "running":
            continue
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists() or dst.read_bytes() != p.read_bytes():
            TC.drive_write(dst, p.read_text())
            print(f"copied again: {dst}")


# ----------------------------------------------------------------------------- watch, stop, classify

def watch_line(pid):
    pdir = C.supervisor_root() / f"process_{pid}"
    spec = C.read_json(pdir / "process.json")
    parts = []
    for cmd in spec["commands"]:
        if cmd["kind"] == "tool":
            state = "waiting" if "pid" not in cmd else ("running" if "exit_code" not in cmd else
                                                        f"exit {cmd['exit_code']}")
            parts.append(f"{cmd['part']} {state}")
            continue
        rids = list(cmd["run_ids"])
        path = pdir / f"decided_{cmd['index']}.jsonl"
        decided = C.read_jsonl(path) if path.exists() else []
        rids += [r["run"]["run_id"] for r in decided if r["kind"] == "run" and r["run"]["run_id"] not in rids]
        for rid in rids:
            p = C.supervisor_root() / rid / "ledger.json"
            led = C.read_json(p) if p.exists() else {}
            text = f"{rid[len(I.PREFIX):]} {led.get('status', 'waiting')}"
            meta = (cmd.get("metas") or {}).get(rid) or next(
                (r["meta"] for r in decided if r["kind"] == "run" and r["run"]["run_id"] == rid), {})
            if meta.get("sweep_why") == "extra":
                text += f" (added: LR {I.lr_of(rid)}, {meta.get('sweep_reason')})"
            parts.append(text)
        for r in decided:
            if r["kind"] == "cap_stop":
                parts.append(f"stopped before the extra run at LR {r['lr']} ({r['reason']}): over {I.STAGE2_STOP} "
                             f"units ({r['check']['total']})")
        if "torchrun_pid" in cmd and "exit_code" not in cmd:
            out = pdir / "torchrun_{}.out".format(cmd["index"])
            parts.append(f"train step {last_step_line(out) or '-'}")
    alive = C.alive_here(spec.get("supervisor_pid"), "todo2_run")
    line = (f"{time.strftime('%H:%M:%S')} {spec['item']} process {pid}: {spec['status']}, supervisor "
            f"{'alive' if alive else 'gone'}; " + "; ".join(parts))
    return line, spec["status"] == "ended" and not alive


def end_lines(pid):
    """What the process decided (no loss): shown once it has ended."""
    spec = C.read_json(C.supervisor_root() / f"process_{pid}" / "process.json")
    out = []
    if spec.get("halted"):
        out.append(f"halted: {spec['halted']}")
    if spec.get("error"):
        out.append(f"error: {spec['error']}")
    for key in ("test2", "rule_H", "rule_F"):
        if spec.get(key) is not None:
            out.append(f"{key}: {json.dumps(spec[key], sort_keys=True)}")
    if spec.get("sweep_center") is not None:
        out.append(f"{spec['item']}: center {spec['sweep_center']}")
    if spec.get("record"):
        rec = C.read_json(Path(spec["record"]) / "record.json")
        out.append(f"record {rec['record_id']}: {rec.get('status')}")
        if spec["item"] == "polar":
            out.append(f"chosen polar_impl: {(rec.get('choice') or {}).get('polar_impl')}; detcall --impls: "
                       f"{rec.get('detcall_impls')}" + (f" ({rec['detcall_note']})" if rec.get("detcall_note") else ""))
        if spec["item"] == "postcheck":
            out.append(f"postcheck passed: {rec.get('passed')}" + (f"; {rec['next']}" if rec.get("next") else ""))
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
          "stage 2 stops for a talk")
    return 0


def alive_stage2(pid, rid):
    return C.alive_here(pid, rid) or C.alive_here(pid, "todo2_run")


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
                                             current_runtime=C.runtime_id(), alive=alive_stage2)
    led.update(status=status, status_note=f"classified: {evidence['rule']}", classify_evidence=evidence,
               classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(), classified_by_boot_id=C.boot_id())
    TC.check_required(led, start_led)
    TC.drive_write(path, C.json_text(led))
    return status


# ----------------------------------------------------------------------------- after the sweeps: rules E and G

def line_item(drive, line):
    """The sweep whose points stand for a line: sweep1cur once it ran (postcheck failed), else sweepN."""
    if line == 1 and postcheck_failed(drive):
        return "sweep1cur"
    return f"sweep{line}"


def after_sweeps(drive, runs_root=None):
    """Rules E, the recentering and G, and the report at 100M tokens, once the three lines and ewa65k are done
    (computed, never written: the summary records them). None before."""
    items = {line: line_item(drive, line) for line in (3, 2, 1)}
    if not all(item_done(drive, i, runs_root) for i in items.values()) or not item_done(drive, "ewa65k", runs_root):
        return None
    lines = {}
    for line, item in items.items():
        pts = sweep_points(drive, item, runs_root)
        recs = {lr: (run_record(drive, p["run_id"], runs_root) if p["status"] == "complete" else
                     dict(name=p["run_id"], status=p["status"], rows=[], max_steps=None, lr=lr))
                for lr, p in pts.items()}
        lines[line] = dict(item=item, recs=recs)
    ewa = item_units(drive, "ewa65k", runs_root)[0]
    ewa_rec = run_record(drive, unit_state(drive, ewa, runs_root)[2], runs_root)
    best15 = {}
    for line, d in lines.items():
        b = R.best_point([dict(lr=lr, score=R.score(r, R.V15)) for lr, r in d["recs"].items()])
        best15[line] = d["recs"][b["lr"]]
    e = R.radius([best15[line] for line in (3, 2, 1)] + [ewa_rec])
    radius = e["radius"]
    recentered, best8 = {}, {}
    for line, d in lines.items():
        pts = [dict(lr=lr, score=R.score(r, R.V8(radius))) for lr, r in sorted(d["recs"].items())]
        rc = R.recenter(pts)
        recentered[line] = dict(center=rc["center"], mark=rc["mark"], parabola=rc["parabola"],
                                best=None if rc["best"] is None else rc["best"]["lr"])
        best8[line] = d["recs"][rc["best"]["lr"]]
    g = R.tau_top([best8[line] for line in (3, 2, 1)] + [ewa_rec], radius)
    report = {}
    for line, d in lines.items():
        done = [r for r in d["recs"].values() if r["status"] == "complete"]
        mid = done[0]["config"]["run"]["extra_val"][0]["step"] if done else None
        report[line] = R.report_100m(list(d["recs"].values()), mid) if mid is not None else None
    return dict(rule_E=e, recentered=recentered, rule_G=g, report_100m=report,
                items={line: d["item"] for line, d in lines.items()}, ewa65k=ewa_rec["name"])


# ----------------------------------------------------------------------------- decisions (shown, not written)

def decisions_view(drive, runs_root=None):
    out = {}
    rec = polar_record(drive)
    out["polar"] = None if rec is None else dict(record=rec["record_id"], polar_impl=(rec.get("choice") or {}).get(
        "polar_impl"), detcall=[(m["name"], m["raised"]) for m in ((rec.get("parts") or {}).get("detcall") or {}).get(
            "result", {}).get("methods", [])], detcall_note=rec.get("detcall_note"))
    for name, fn in (("test2", test2_decision), ("rule_H", rule_h_decision)):
        d = read_decision(drive, name) or fn(drive, runs_root, write=False)
        out[name] = None if d is None else dict(d["value"], written=read_decision(drive, name) is not None)
    for item in I.SWEEPS:
        if not item_units(drive, item, runs_root):
            continue
        d = read_decision(drive, item) or sweep_decision(drive, item, runs_root, write=False)
        if d is not None:
            v = d["value"]
            out[item] = dict(center=v["center"], mark=v["mark"], best=v["best"]["lr"], extras=v["extras"],
                             written=read_decision(drive, item) is not None)
        else:
            act = sweep_next_action(drive, item, runs_root)
            out[item] = dict(next=act["kind"], lr=act.get("lr"), reason=act.get("reason"))
    d = read_decision(drive, "rule_F") or rule_f_decision(drive, runs_root, write=False)
    out["rule_F"] = None if d is None else dict(d["value"], written=read_decision(drive, "rule_F") is not None)
    pc = last_complete(drive, "postcheck")[1]
    out["postcheck"] = None if pc is None else dict(record=pc["record_id"], passed=pc.get("passed"), next=pc.get("next"))
    out["after_sweeps"] = after_sweeps(drive, runs_root)
    if out["after_sweeps"] is not None:
        a = out["after_sweeps"]
        out["after_sweeps"] = dict(radius=a["rule_E"]["radius"], deltas=a["rule_E"]["deltas"],
                                   mean=a["rule_E"]["mean"], recentered=a["recentered"],
                                   add_09995=a["rule_G"]["add_09995"],
                                   tau_top=[(x["name"], x["version"]) for x in a["rule_G"]["runs"]])
    f = facts(drive, runs_root)
    done = done_items(drive, runs_root)
    out["may_start"] = [i for i in I.ITEMS if i not in done and not I.prereq_problems(i, f)
                        and (i != "sweep1cur" or f["postcheck_failed"])]
    out["done"] = sorted(done)
    return out


def decisions_command(drive):
    view = decisions_view(drive, C.runs_root())
    for k, v in view.items():
        print(f"{k}: {json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)}")
    return 0


# ----------------------------------------------------------------------------- drivecheck, finish-check

def stage2_runs(drive):
    return sorted(p.name for p in Path(drive).glob(f"{I.PREFIX}*") if p.is_dir() and I.parse_run_id(p.name)
                  and I.role_of(p.name) in I.ROLES and (p / "supervisor" / "ledger.json").exists())


def run_boot_ids(drive, rid):
    led = TC.read_ledger(drive, rid) or {}
    return {b for b in [led.get("boot_id")] + [s.get("boot_id") for s in led.get("segments", [])] if b}


def drivecheck(drive):
    """todo2.md 合格基準5: every stage-2 run's files that its mirror logs call ok, read back from Drive; a run written
    from this machine's boot id is listed as not checkable here."""
    TC.require_drive()
    here = C.boot_id()
    if here is None:
        raise C.Refused("this machine's boot id cannot be read: no run can be told apart from this VM's")
    runs = stage2_runs(drive)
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
    """No stage-2 process here, every local stage-2 ledger closed and the same bytes on Drive, every local run's copies
    ok (the last row of each file in its mirror_log.jsonl)."""
    why = []
    here = processes_here()
    if here:
        why.append(f"todo2 processes still run here: {here}")
    root = C.supervisor_root()
    for p in sorted(root.glob(f"{I.PREFIX}*/ledger.json")) if root.is_dir() else []:
        led = C.read_json(p)
        if led.get("status") == "running":
            why.append(f"{led['run_id']}: its ledger is still running")
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists() or dst.read_bytes() != p.read_bytes():
            why.append(f"{led['run_id']}: Drive's ledger is not the local one (watch copies it again)")
    runs = C.runs_root()
    for folder in sorted(runs.glob(f"{I.PREFIX}*")) if runs.is_dir() else []:
        last = {}
        for row in C.read_jsonl(folder / "mirror_log.jsonl") if (folder / "mirror_log.jsonl").exists() else []:
            last[row["file"]] = row
        bad = sorted(f for f, row in last.items() if row.get("result") != "ok")
        if bad:
            why.append(f"{folder.name}: copies not ok: {bad}")
    if why:
        for w in why:
            print(f"NOT OK: {w}")
        return 1
    print("OK")
    return 0


# ----------------------------------------------------------------------------- close-todo1-drivecheck

TODO1_DRIVECHECK = "exp07-todo1-drivecheck_a100_a1"


def close_todo1_drivecheck():
    """todo1.md "残っていること": stage 1's usage-only drivecheck record, left running with no parts, is closed once
    (its bytes first copied to record.before_close.json; status complete and closed_by added, nothing else changed),
    then uploaded alone to W&B by todo1_upload_wandb's upload_record (group exp07-todo1)."""
    TC.require_drive()
    folder = todo1_drive() / TODO1_DRIVECHECK
    path = folder / "record.json"
    if not path.exists():
        raise C.Refused(f"{path} does not exist")
    rec = C.read_json(path)
    if rec.get("closed_by") is not None:
        print(f"{rec['record_id']} was closed already ({rec['closed_by']['at']}); not closed again")
    else:
        if rec.get("status") != "running" or rec.get("parts") != {}:
            raise C.Refused(f"{rec.get('record_id')}: status {rec.get('status')!r} and parts {rec.get('parts')!r}, "
                            "not running with no parts (a usage-only record)")
        before = folder / "record.before_close.json"
        raw = path.read_bytes()
        TC.drive_write(before, raw.decode(), create=True)
        if before.read_bytes() != raw:
            raise C.ToolError(f"{before} does not read back as record.json's bytes")
        rec.update(status="complete", closed_by=dict(commit=TC.commit(), at=C.iso(),
                                                     note="usage-only record closed in stage 2"))
        TC.drive_write(path, C.json_text(rec))
        print(f"{rec['record_id']}: status complete; the earlier bytes are in {before.name}")
    if C.read_json(path).get("wandb_status") == "ok":
        print(f"{rec['record_id']}: on W&B already; nothing more to do")
        return 0
    U1 = _load("todo1_upload_wandb", "exp07_todo1_upload_tool")
    os.environ["WANDB_DIR"] = str(TC.wandb_dir())
    TC.wandb_dir().mkdir(parents=True, exist_ok=True)
    code = U1.upload_record(todo1_drive(), folder)
    return 1 if code == 1 else 0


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
    st.add_argument("--gpu-fallback-l4", action="store_true")
    w = sub.add_parser("watch")
    w.add_argument("--process")
    for name in ("stop", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
    for name in ("decisions", "drivecheck", "finish-check", "close-todo1-drivecheck"):
        sub.add_parser(name)
    sv = sub.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for name in ("setup", "probe", "start", "watch", "stop", "classify", "decisions", "drivecheck", "finish-check"):
        sub.choices[name].add_argument("--drive")
    return ap.parse_args(argv)


def main(argv=None, **train_kw):
    """The command line. train_kw goes to train_exp07.main in the sweeps' entry only (the tests' small runs)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["sweep-entry"]:
        return sweep_entry(argv[1:], **train_kw)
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
            used = TC.used_so_far(TC.sessions(drive))
            print(f"units used by stage 2 so far: {used} (stop above {I.STAGE2_STOP} with the remaining estimate)")
            return 0
        if args.cmd == "setup":
            rec = setup(drive)
            print(json.dumps({k: rec.get(k) for k in ("record_id", "status", "gpu", "manifest_sha256",
                                                      "train_tokens", "train_tokens_ok", "reserved_files_sha256",
                                                      "drive_usage_bytes", "drive_stop_bytes", "error")}, indent=1))
            if rec.get("test4"):
                print(f"test 4: passed {rec['test4'].get('passed')}: " + json.dumps(
                    {k: v.get("passed") for k, v in (rec["test4"].get("tests") or {}).items()}))
            return 0 if rec["status"] == "complete" and rec.get("test4", {}).get("passed") else 1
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
        if args.cmd == "decisions":
            TC.require_drive()
            return decisions_command(drive)
        if args.cmd == "drivecheck":
            return drivecheck(drive)
        if args.cmd == "finish-check":
            TC.require_drive()
            return finish_check(drive)
        if args.cmd == "close-todo1-drivecheck":
            return close_todo1_drivecheck()
    except C.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 2


def _test_patch():
    """Test mode only: EXP07_TEST_TODO2_PATCH names a Python file run with this module (M), the rules (R), the items
    (I) and the commons (C, TC), so that a test reaches the supervisor's and the sweeps' processes (fewer EWA versions
    for its small runs, a stand-in rule or Drive's usage). Outside the test mode nothing is read."""
    path = os.environ.get("EXP07_TEST_TODO2_PATCH")
    if C.test_mode() and path:
        exec(compile(Path(path).read_text(), path, "exec"), dict(M=sys.modules[__name__], R=R, I=I, C=C, TC=TC))


_test_patch()

if __name__ == "__main__":
    sys.exit(main())
