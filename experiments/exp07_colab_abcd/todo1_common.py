"""exp07 TODO1 (todo/todo1.md revision 3): the shared parts of todo1_run.py, exp07_todo1_check.py and
todo1_upload_wandb.py. Standard library only.

Paths (todo1.md "記録"): Drive MyDrive/optim-cbs/exp07/todo1/ (one folder per run id, the sessions, the check, the
drops), MyDrive/optim-cbs/exp07/data/reserved_files.json; on the Colab disk /content/exp07_runs/<run_id>/ (training),
/content/exp07_supervisor/ (the supervisor: <run_id>/ per run, process_<UTC>/ per process, the answer of 2026-12-22),
/content/track3data/fineweb10B/ and /content/track3data/reserved/.

Taken from exp04 (experiments/exp04_small_scale_colab/, not changed; the functions are copied, not imported, since the
tests import exp04's modules by their plain names):
  exp04_common.py sha256 5d24ff0c0d75f3d7afe85631cfffb1545e7def1b036b903d854b7a6718d2ee5b: call_with_timeout,
    child_env, env_record, ps_rows, descendants, stop_tree, the Drive write (read back and compared)
  session.py sha256 477e207e9e492e15654d8399b93a990016745946cd5377b6415a4b4dcf02b8c6: the sessions and their units
    (begin, units, purchase, end, end --from-other-runtime, used_so_far)
  todo1_ledger.py sha256 31b8150a31fed4b058e90938445efc0f421008dcfff3c007dc282f4e2b3255c7: REQUIRED_AT_START (the 19
    fields) and check_required
  todo1_run.py sha256 b08d90534ad9aad421f747cb392af9bb69ba443e4e4b1db2c6be8039faed5d1f: the nvidia-smi sampler (each
    row now led by its UTC time, the answer of 2026-12-22)
"""
import datetime
import importlib.util
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def _sibling(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _sibling("exp07_common", "exp07_common")
I = _sibling("todo1_items", "exp07_todo1_items")

REQUIRED_AT_START = (
    "run_id", "protocol_revision", "role", "method", "horizon_ot", "global_sequences", "tokens_per_update",
    "seed_role", "seed", "model_parameters", "planned_tokens", "gpu_model", "gpu_count", "estimated_gpu_hours",
    "hard_gpu_hour_cap", "data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash", "experiment",
)  # exp04 todo1_ledger.REQUIRED_AT_START (protocol sec. 13.2)
N_PARAMS = 52_874_112
HF_REPO = "kjj0/fineweb10B-gpt2"
REVISION = "889765ea1f903759787add96995d81171b632d0c"
MANIFEST_SHA256 = "4dfef810a39025bc070b1d6dcd226f6b488334b5ac5779d36e35d803e607c8de"  # exp03's (exp04_common.py)
DATA_FILES = ["fineweb_val_000000.bin"] + [f"fineweb_train_{i:06d}.bin" for i in range(1, 21)]
RESERVED = [f"fineweb_train_{i:06d}.bin" for i in (18, 19, 20)]  # todo1.md 決めること 5
MIN_TRAIN_TOKENS = 1_600_000_000  # todo1.md 決めること 5: 16億 (the cap when 1,048,576 is added)
EXPECT_TORCH = "2.14.0+cu130"
GPU_FREE_MIB = 100  # exp04's: memory.used before a process
CODE_REL = "experiments/exp07_colab_abcd/train_exp07.py"
SECRET_NAME = re.compile(r"(^|_)(PAT|TOKEN|KEY|SECRET|PASSWORD|PASS|AUTH|CREDENTIALS?)(_|$)", re.IGNORECASE)
RECORD_PREFIXES = ("TORCH", "PYTORCH", "CUDA", "NCCL", "TRITON")
RECORD_NAMES = ("LD_LIBRARY_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "WANDB_DIR", "NVIDIA_TF32_OVERRIDE",
                "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS")

# Operational intervals (exp04's, the request's 5 s and 60 s); tests may shorten them with EXP07_TEST_<NAME>
TIMES = dict(SMI_S=5.0, HEARTBEAT_S=60.0, POLL_S=2.0, WATCH_S=60.0, START_WAIT_S=180.0, KILL_GRACE_S=120.0,
             DRIVE_TIMEOUT_S=120.0, DRIVE_TRIES=3)


class ExternalStop(BaseException):
    """SIGTERM or SIGHUP to the supervisor: stopped from outside (tool_error)."""


def tv(name):
    """An operational interval; EXP07_TEST_<name> replaces it in test mode only."""
    if C.test_mode() and os.environ.get(f"EXP07_TEST_{name}"):
        return float(os.environ[f"EXP07_TEST_{name}"])
    return TIMES[name]


# ----------------------------------------------------------------------------- paths

def mount_point():
    return C.content() / "drive"


def exp07_drive():
    return mount_point() / "MyDrive" / "optim-cbs" / "exp07"


def default_drive():
    """MyDrive/optim-cbs/exp07/todo1: the mirror of the runs and every TODO1 record."""
    return exp07_drive() / "todo1"


def data_drive():
    return exp07_drive() / "data"


def data_root():
    return C.content() / "track3data"


def data_dir():
    return data_root() / "fineweb10B"


def reserved_dir():
    return data_root() / "reserved"


def reserved_json_local():
    return data_root() / "reserved_files.json"


def killed_root():
    return C.content() / "exp07_runs_killed"


def colab_repo():
    return C.content() / "optim-cbs"


def wandb_dir():
    return C.content() / "wandb"


def current_file():
    return C.tmp_dir() / "todo1_current_process"


def drive_mounted():
    if C.test_mode():
        return (mount_point() / ".exp07_test_mounted").exists()
    return os.path.ismount(str(mount_point()))


def require_drive():
    if not drive_mounted():
        raise C.ToolError(f"Google Drive is not mounted at {mount_point()}; nothing that uses Drive is done")


def inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------------- Drive writes

def call_with_timeout(fn, timeout=None):
    """(ok, value or exception) of fn() in a daemon thread given up after timeout s: a hung Drive never blocks."""
    timeout = tv("DRIVE_TIMEOUT_S") if timeout is None else timeout
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - returned to the caller
            box["error"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return False, TimeoutError(f"no answer within {timeout} s")
    if "error" in box:
        return False, box["error"]
    return True, box.get("value")


def drive_write(path, text, create=False):
    """C.write_checked (temp file, read back, rename) on Drive, tried DRIVE_TRIES times with the time limit."""
    errors = []
    for _ in range(int(tv("DRIVE_TRIES"))):
        def once():
            if create and Path(path).exists():
                raise FileExistsError(f"{path} exists")
            C.write_checked(path, text)
        ok, value = call_with_timeout(once)
        if ok:
            return
        if isinstance(value, FileExistsError):
            raise C.ToolError(str(value))
        errors.append(f"{type(value).__name__}: {value}")
    raise C.ToolError(f"{path}: every try failed: {errors}")


def drive_copy(src, dst):
    """One local file to Drive: a temp file, read back by SHA-256, renamed."""
    def once():
        dst_p = Path(dst)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_p.with_name(f"{dst_p.name}.{secrets.token_hex(4)}.tmp")
        shutil.copyfile(src, tmp)
        if C.sha256_file(tmp) != C.sha256_file(src):
            raise OSError(f"{tmp} does not read back as {src}")
        os.replace(tmp, dst_p)
    ok, value = call_with_timeout(once)
    if not ok:
        raise C.ToolError(f"{src} -> {dst}: {type(value).__name__}: {value}")


def copy_folder(src, dst):
    """Every file of src (its own files, no subfolder) to dst whose bytes differ; returns the names copied."""
    done = []
    for f in sorted(Path(src).iterdir()):
        if not f.is_file() or f.name.endswith(".tmp"):
            continue
        target = Path(dst) / f.name
        if target.exists() and target.stat().st_size == f.stat().st_size and C.sha256_file(target) == \
                C.sha256_file(f):
            continue
        drive_copy(f, target)
        done.append(f.name)
    return done


# ----------------------------------------------------------------------------- environment and processes

def secret_like(name):
    return SECRET_NAME.search(name) is not None


def child_env(env=None):
    env = os.environ if env is None else env
    return {k: v for k, v in env.items() if not secret_like(k)}


def env_record(env=None):
    env = os.environ if env is None else env
    ok = [k for k in env if (k.startswith(RECORD_PREFIXES) or k in RECORD_NAMES) and not secret_like(k)]
    return dict(values={k: env[k] for k in sorted(ok)}, other_names=sorted(k for k in env if k not in ok))


def ps_rows():
    res = subprocess.run(["ps", "-eo", "pid=,ppid=,pgid=,stat="], capture_output=True, text=True, check=False)
    rows = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].isdigit():
            rows[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[3])
    return rows


def _live(pid, rows):
    return pid in rows and not rows[pid][2].startswith("Z")


def descendants(root, rows):
    children = {}
    for pid, (ppid, _, _) in rows.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = [], [root]
    while todo:
        for c in children.get(todo.pop(), []):
            if c not in out and c != root:
                out.append(c)
                todo.append(c)
    return out


def _signal_groups(pids, rows, sig, own, sent):
    for pid in pids:
        if pid not in rows:
            continue
        pgid = rows[pid][1]
        try:
            if pgid == own:
                os.kill(pid, sig)
                sent.append(f"{sig.name} pid {pid}")
            elif f"{sig.name} group {pgid}" not in sent:
                os.killpg(pgid, sig)
                sent.append(f"{sig.name} group {pgid}")
        except (ProcessLookupError, PermissionError):
            pass


def stop_tree(root, grace=None, reap=None):
    """SIGTERM to root's process groups and its descendants', SIGKILL to what is left after grace s (exp04's)."""
    grace = tv("KILL_GRACE_S") if grace is None else grace
    own = os.getpgid(0)
    rows = ps_rows()
    tracked = {p for p in [root] + descendants(root, rows) if _live(p, rows)}
    sent = []
    _signal_groups(sorted(tracked), rows, signal.SIGTERM, own, sent)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if reap:
            reap()
        rows = ps_rows()
        for p in list(tracked):
            tracked.update(descendants(p, rows))
        if not any(_live(p, rows) for p in tracked):
            return dict(signals=sent, killed=[], tracked=sorted(tracked))
        time.sleep(0.2)
    rows = ps_rows()
    alive = sorted(p for p in tracked if _live(p, rows))
    _signal_groups(alive, rows, signal.SIGKILL, own, sent)
    for _ in range(50):
        if reap:
            reap()
        if not any(_live(p, ps_rows()) for p in alive):
            break
        time.sleep(0.1)
    return dict(signals=sent, killed=alive, tracked=sorted(tracked))


def git(*args, cwd=None):
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=cwd or REPO, capture_output=True, text=True,
                          check=False)


def repo_problems():
    st = git("status", "--porcelain")
    if st.returncode != 0:
        return [f"git status failed: {st.stderr.strip()}"]
    return ["the working tree is not clean: " + "; ".join(st.stdout.strip().splitlines())] if st.stdout.strip() else []


def commit():
    res = git("rev-parse", "HEAD")
    if res.returncode != 0:
        raise C.ToolError(f"git rev-parse HEAD failed: {res.stderr.strip()}")
    return res.stdout.strip()


def meminfo_total_kib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


# ----------------------------------------------------------------------------- sessions (exp04 session.py)

def sessions_dir(drive):
    return Path(drive) / "sessions"


def sessions(drive):
    folder = sessions_dir(drive)
    return [C.read_json(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []


def open_sessions(drive):
    return [s for s in sessions(drive) if not s.get("closed")]


def session_path(drive, sid):
    return sessions_dir(drive) / f"{sid}.json"


def current_session(drive):
    rid = C.runtime_id()
    mine = [s for s in open_sessions(drive) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise C.ToolError(f"no open session of this runtime ({rid}); run `todo1_run.py session begin` first (open "
                          f"sessions: {[s['session_id'] for s in open_sessions(drive)]})")
    return mine[0]


def save_session(drive, sess):
    drive_write(session_path(drive, sess["session_id"]), C.json_text(sess))


def reading(kind, units, **extra):
    return dict(kind=kind, units=units, at=C.iso(), epoch=time.time(), **extra)


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def used_so_far(all_sessions):
    """exp04's rule: every session's (units at its first reading - its last reading) plus every unit bought."""
    total = Decimal(0)
    for s in all_sessions:
        rs = sorted(s.get("readings", []), key=lambda r: r["epoch"])
        if rs:
            total += dec(rs[0]["units"]) - dec(rs[-1]["units"])
        total += sum((dec(p["units_added"]) for p in s.get("purchases", [])), Decimal(0))
    return total


# ----------------------------------------------------------------------------- the runs and records on Drive

def ledger_path(drive, rid):
    return C.ledger_path(drive, rid)


def read_ledger(drive, rid):
    p = ledger_path(drive, rid)
    return C.read_json(p) if p.exists() else None


def attempts(drive, unit):
    """[(attempt, run_id)] of every Drive folder of a unit (a folder without a ledger is a start that failed)."""
    out = []
    for p in Path(drive).glob(f"{unit}_a*"):
        parsed = I.parse_run_id(p.name)
        if p.is_dir() and parsed is not None and parsed[0] == unit:
            out.append((parsed[1], p.name))
    return sorted(out)


def run_status(drive, rid):
    """A run's status from Drive: its end.json's when the mirror has it (the run's own record), else its ledger's
    (running, killed_for_test3, a status classify or the supervisor wrote), else "no_ledger"."""
    folder = Path(drive) / rid
    if (folder / "end.json").exists():
        return C.read_json(folder / "end.json")["status"]
    led = read_ledger(drive, rid)
    return "no_ledger" if led is None else led.get("status")


def unit_state(drive, unit):
    """(status of the last attempt or None, its attempt, its run_id, next attempt number)."""
    found = attempts(drive, unit)
    if not found:
        return None, None, None, 1
    att, rid = found[-1]
    return run_status(drive, rid), att, rid, att + 1


def record_folders(drive, role, gpu=None):
    pat = f"{I.PREFIX}{role}_" + (f"{gpu}_" if gpu else "") + "a*"
    out = []
    for p in sorted(Path(drive).glob(pat)):
        if p.is_dir() and (p / "record.json").exists():
            out.append((int(p.name.rpartition("_a")[2]), p))
    return [p for _, p in sorted(out)]


def latest_record(drive, role, gpu=None):
    folders = record_folders(drive, role, gpu)
    return C.read_json(folders[-1] / "record.json") if folders else None


def new_record_folder(drive, role, gpu=None):
    """The next free folder exp07-todo1-<role>[_<gpu>]_a<k> (k counts every folder of the record, failed ones too)."""
    pat = f"{I.PREFIX}{role}_" + (f"{gpu}_" if gpu else "")
    nums = [int(p.name.rpartition("_a")[2]) for p in Path(drive).glob(pat + "a*")
            if p.is_dir() and p.name.rpartition("_a")[2].isdigit()]
    k = max(nums, default=0) + 1
    return Path(drive) / f"{pat}a{k}", k


def check_required(rec, start=None):
    empty = [k for k in REQUIRED_AT_START if rec.get(k) is None or rec.get(k) == ""]
    if empty:
        raise C.ToolError(f"{rec.get('run_id')}: required ledger fields are empty: {empty} (CLAUDE.md 4.4)")
    if start is not None:
        changed = [k for k in REQUIRED_AT_START if rec.get(k) != start.get(k)]
        if changed:
            raise C.ToolError(f"{rec.get('run_id')}: required ledger fields changed after the start: {changed}")


def utc_epoch(text):
    """The epoch of an ISO time (train_exp07's started_at and ended_at, or C.iso's)."""
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
