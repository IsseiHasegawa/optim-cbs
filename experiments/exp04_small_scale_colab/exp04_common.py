"""Shared parts of the exp04 TODO1 tools on Colab (spec 17-1 sec. 3). Standard library only.

Holds the numbers of todo/todo1.md, the paths (all outside the repository), the run ids, strict JSON, the Google Drive
reads and writes, the environment given to child processes and the part of it that is recorded, and stopping a
process tree.

Tests only: with EXP04_TEST=1 the roots and the operational intervals can be replaced through EXP04_* variables
(test_value, content); every record made in that mode carries test_mode: true. The judgement numbers (the memory
limit, the window, the largest gap, the staleness of a heartbeat, the attempt and cost limits) are never replaced.
"""
import datetime
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

# todo1.md (spec 17-1 sec. 2); tests/test_exp04_todo1.py pins every value
MEM_LIMIT_MIB = 39936            # 40,960 MiB less 1 GiB (todo1.md step 0.5)
GPU_FREE_MIB = 100               # memory.used before each run (step 0.7)
MEMCHECK_STEP = 250
MEMCHECK_WINDOW_S = 300
MEMCHECK_MAX_GAP_S = 15
HEARTBEAT_S = 300
STALE_S = 600
SMI_MEMCHECK_S = 5
SMI_RUN_S = 30
DRIVE_SYNC_S = 300
MAX_ATTEMPTS = 3
COST_CAP_UNITS = 95
COST_SESSIONS_LEFT = 2
COST_PREP_UNITS = 1
# Tool-side values (spec sec. 2, proposal): used only to check the units left before a run, never by a result
UNITS_EXPECTED = {"memcheck": 3, "r1": 20}
CAP_S = 6 * 3600
START_WAIT_S = 120
KILL_GRACE_S = 120
DRIVE_TIMEOUT_S = 60
DRIVE_TRIES = 3
POLL_S = 5
WATCH_S = 60
HF_REPO = "kjj0/fineweb10B-gpt2"
REVISION = "889765ea1f903759787add96995d81171b632d0c"
MANIFEST_SHA256 = "4dfef810a39025bc070b1d6dcd226f6b488334b5ac5779d36e35d803e607c8de"
DATA_FILES = ["fineweb_val_000000.bin"] + [f"fineweb_train_{i:06d}.bin" for i in range(1, 21)]
CODE_REL = "third_party/modded_nanogpt/track3_36_muon.py"
CODE_SHA256 = "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec"
SHA256SUMS_REL = "third_party/modded_nanogpt/SHA256SUMS"
TRAIN_STEPS = 3250
EXPECT_GPU = "NVIDIA A100-SXM4-40GB"
EXPECT_GPU_MIB = 40960
EXPECT_TORCH = "2.14.0+cu130"
EXPECT_CUDA = "13.0"
# The software compared between r1 and r2/r3 (todo1.md "each run's condition to go on"; env_probe keys)
VERSION_KEYS = ("torch", "cuda", "cudnn", "nccl", "triton", "python", "gpu_driver")

# Names (CLAUDE.md sec. 5, the exp04 exception)
GROUP = "exp04-colab-todo1"
EXPERIMENT = "exp04"
ROLES = ("memcheck", "r1", "r2", "r3")
RUN_ID = re.compile(rf"^{GROUP}_(?:(?P<memcheck>memcheck)|muon36_(?P<rep>r[123]))_a(?P<attempt>[1-9][0-9]*)$")
PROC = Path("/proc")  # Linux; tests point it at a folder of their own

# Operational intervals that tests may shorten (never the judgement numbers above)
TEST_TIMES = ("HEARTBEAT_S", "SMI_MEMCHECK_S", "SMI_RUN_S", "DRIVE_SYNC_S", "CAP_S", "START_WAIT_S", "KILL_GRACE_S",
              "DRIVE_TIMEOUT_S", "POLL_S", "WATCH_S")

# Child processes never see a variable whose name has one of these words between underscores (spec sec. 3): not a
# substring match, so PATH, LD_LIBRARY_PATH, PYTHONPATH and CUDA_PATH stay
SECRET_NAME = re.compile(r"(^|_)(PAT|TOKEN|KEY|SECRET|PASSWORD|PASS|AUTH|CREDENTIALS?)(_|$)", re.IGNORECASE)
RECORD_PREFIXES = ("TORCH", "PYTORCH", "CUDA", "NCCL", "TRITON")
RECORD_NAMES = ("LD_LIBRARY_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "WANDB_DIR", "NVIDIA_TF32_OVERRIDE",
                "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "PYTHONPATH", "PATH", "PYTHON_EXEC")


class ToolError(Exception):
    """A refusal or a failure the user must see; commands print it and exit 1."""


class DriveError(ToolError):
    pass


# ----------------------------------------------------------------------------- test mode, paths

def test_mode():
    return os.environ.get("EXP04_TEST") == "1"


def test_value(name):
    """An operational interval in seconds, replaced by EXP04_T_<name> in test mode only."""
    value = globals()[name]
    if test_mode() and f"EXP04_T_{name}" in os.environ:
        return float(os.environ[f"EXP04_T_{name}"])
    return value


def fail_point(name, path=None):
    """Tests only: EXP04_TEST_FAIL lists the failures to cause (drive_write, drive_readback, drive_sync, drive_hang,
    supervisor_exception, no_started); <name>@<file name> limits one to the files of that name."""
    if not test_mode():
        return False
    wanted = os.environ.get("EXP04_TEST_FAIL", "").split(",")
    return name in wanted or (path is not None and f"{name}@{Path(path).name}" in wanted)


def expected_manifest():
    """The SHA-256 the data manifest must have: exp03's. Tests (EXP04_TEST=1) may name another, since no test data
    can have exp03's manifest; their records are test records that no real command accepts."""
    if test_mode() and os.environ.get("EXP04_TEST_MANIFEST_SHA256"):
        return os.environ["EXP04_TEST_MANIFEST_SHA256"]
    return MANIFEST_SHA256


def content():
    """/content on Colab; EXP04_CONTENT in test mode."""
    if test_mode() and os.environ.get("EXP04_CONTENT"):
        return Path(os.environ["EXP04_CONTENT"])
    return Path("/content")


def colab_repo():
    return content() / "optim-cbs"


def work_root():
    return content() / "exp04_runs"


def tmp_dir():
    return content() / "exp04_tmp"


def default_data():
    return content() / "track3data" / "fineweb10B"


def mount_point():
    return content() / "drive"


def default_drive():
    return mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo1"


def wandb_dir():
    return content() / "wandb"


def boot_id_file():
    if test_mode() and os.environ.get("EXP04_BOOT_ID_FILE"):
        return Path(os.environ["EXP04_BOOT_ID_FILE"])
    return Path("/proc/sys/kernel/random/boot_id")


def manifest_of(data):
    return Path(data).parent / "manifest.json"


def code_path():
    return REPO / CODE_REL


def inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


# ----------------------------------------------------------------------------- time

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso(dt=None):
    return (dt or utc_now()).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def compact(dt=None):
    """A name-safe UTC time, e.g. 20261210T013000Z."""
    return (dt or utc_now()).strftime("%Y%m%dT%H%M%SZ")


def smi_time(epoch=None):
    """The local time in nvidia-smi's timestamp form (YYYY/MM/DD HH:MM:SS.mmm, no time zone), so that a stop time
    compares with the gpu_memory.csv rows on the same clock (spec sec. 9)."""
    dt = datetime.datetime.fromtimestamp(time.time() if epoch is None else epoch)
    return dt.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def parse_smi_time(text):
    return datetime.datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S.%f")


# ----------------------------------------------------------------------------- hashes, strict JSON

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite_or_null(obj, path, found):
    """Copy of obj with every NaN and +-inf replaced by None; their paths go to found (as scripts/train.py)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.append(path)
        return None
    if isinstance(obj, dict):
        return {k: finite_or_null(v, f"{path}.{k}" if path else str(k), found) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_or_null(v, f"{path}.{i}", found) for i, v in enumerate(obj)]
    return obj


def json_text(rec):
    """Strict JSON of a record; non-finite numbers become null and are listed in nonfinite_fields."""
    found = []
    clean = finite_or_null({k: v for k, v in rec.items() if k != "nonfinite_fields"}, "", found)
    clean["nonfinite_fields"] = found
    return json.dumps(clean, indent=1, sort_keys=True, allow_nan=False) + "\n"


def plain_json_text(obj):
    return json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_local(path, text, create=False):
    """Write text to a local file: a temporary file, fsync, then rename (create=True refuses an existing file)."""
    path = Path(path)
    if create and path.exists():
        raise FileExistsError(f"{path} exists")
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_line(path, line):
    """Append one line, flushed and fsynced at once (the nvidia-smi samples, spec sec. 7 step 3)."""
    with open(path, "a") as f:
        f.write(line if line.endswith("\n") else line + "\n")
        f.flush()
        os.fsync(f.fileno())


# ----------------------------------------------------------------------------- Google Drive

def drive_mounted():
    """os.path.ismount("/content/drive"); in test mode a marker file stands for the mount."""
    if test_mode():
        return (mount_point() / ".exp04_test_mounted").exists()
    return os.path.ismount(str(mount_point()))


def require_drive():
    if not drive_mounted():
        raise DriveError(f"Google Drive is not mounted at {mount_point()}; nothing that uses Drive is done")


def call_with_timeout(fn, timeout=None):
    """(ok, value or exception) of fn() run in a daemon thread that is given up after timeout seconds: a hung Drive
    call never blocks the caller (spec sec. 3)."""
    timeout = test_value("DRIVE_TIMEOUT_S") if timeout is None else timeout
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - every failure is returned to the caller
            box["error"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return False, TimeoutError(f"no answer within {timeout} s")
    if "error" in box:
        return False, box["error"]
    return True, box.get("value")


def _drive_write_once(path, text, create):
    if fail_point("drive_hang", path):
        time.sleep(3600)
    if fail_point("drive_write", path):
        raise OSError("test: Drive write fails")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if create and path.exists():
        raise FileExistsError(f"{path} exists")
    write_local(path, text)
    back = path.read_text()
    if fail_point("drive_readback", path):
        back = back + " "
    if back != text:
        raise OSError(f"{path}: the text read back differs from the text written")


def drive_write(path, text, create=False, tries=None):
    """Write a file on Drive: temporary file, fsync, rename, read back and compare; tried up to DRIVE_TRIES times,
    each try in a daemon thread with the Drive time limit. Raises DriveError if every try failed. A read back only
    checks DriveFS's local copy, not that the upload finished (spec sec. 1.2)."""
    tries = DRIVE_TRIES if tries is None else tries
    errors = []
    for _ in range(tries):
        ok, value = call_with_timeout(lambda: _drive_write_once(path, text, create))
        if ok:
            return
        if isinstance(value, FileExistsError):
            raise DriveError(str(value))
        errors.append(f"{type(value).__name__}: {value}")
    raise DriveError(f"{path}: {tries} tries failed: {errors}")


def drive_copy(src, dst):
    """Copy one local file to Drive (temporary file and rename); used by the periodic and final copies."""
    if fail_point("drive_hang", dst):
        time.sleep(3600)
    if fail_point("drive_sync", dst):
        raise OSError("test: Drive copy fails")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{secrets.token_hex(4)}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


# ----------------------------------------------------------------------------- run ids, trials on Drive

def run_id(role, attempt):
    if role not in ROLES:
        raise ToolError(f"unknown role {role!r} (one of {', '.join(ROLES)})")
    if role == "memcheck":
        return f"{GROUP}_memcheck_a{attempt}"
    return f"{GROUP}_muon36_{role}_a{attempt}"


def parse_run_id(rid):
    """(role, attempt) of a TODO1 run id, or None."""
    m = RUN_ID.match(rid)
    if m is None:
        return None
    return ("memcheck" if m["memcheck"] else m["rep"]), int(m["attempt"])


def drive_trials(drive):
    """Every trial folder on Drive: {run_id: ledger record, or None if the folder has no ledger.json}."""
    out = {}
    drive = Path(drive)
    if not drive.is_dir():
        return out
    for d in sorted(drive.iterdir()):
        if d.is_dir() and parse_run_id(d.name) is not None:
            led = d / "ledger.json"
            out[d.name] = read_json(led) if led.exists() else None
    return out


def folder_files(folder):
    """The files under a folder, as paths relative to it."""
    folder = Path(folder)
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def late_finishes(drive):
    return sorted(Path(drive).glob("*/ledger.late_finish*.json"))


def stop_and_ask_records(drive):
    folder = Path(drive) / "stop_and_ask"
    return [read_json(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []


def sessions(drive):
    folder = Path(drive) / "sessions"
    return [read_json(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []


# ----------------------------------------------------------------------------- runtime id

def runtime_id():
    """The id of this Colab runtime (made by session.py begin), or None."""
    path = tmp_dir() / "runtime_id"
    return path.read_text().strip() if path.exists() else None


def ensure_runtime_id():
    path = tmp_dir() / "runtime_id"
    if path.exists():
        return path.read_text().strip(), False
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_hex(8)
    with open(path, "x") as f:
        f.write(value + "\n")
    return value, True


def boot_id():
    try:
        return boot_id_file().read_text().strip() or None
    except OSError:
        return None


# ----------------------------------------------------------------------------- environment

def secret_like(name):
    return SECRET_NAME.search(name) is not None


def child_env(env=None):
    """The environment for child processes: every variable whose name looks secret is left out (spec sec. 3)."""
    env = os.environ if env is None else env
    return {k: v for k, v in env.items() if not secret_like(k)}


def recordable(name):
    return (name.startswith(RECORD_PREFIXES) or name in RECORD_NAMES) and not secret_like(name)


def env_record(env=None):
    """The values of the allowed variables, and only the names of the others (spec sec. 3)."""
    env = os.environ if env is None else env
    return dict(values={k: env[k] for k in sorted(env) if recordable(k)},
                other_names=sorted(k for k in env if not recordable(k)))


# ----------------------------------------------------------------------------- processes

def ps_rows():
    """{pid: (ppid, pgid, state)} of every process (ps -eo works on Linux and macOS)."""
    res = subprocess.run(["ps", "-eo", "pid=,ppid=,pgid=,stat="], capture_output=True, text=True, check=False)
    rows = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].isdigit():
            rows[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[3])
    return rows


def live(pid, rows):
    return pid in rows and not rows[pid][2].startswith("Z")


def pid_alive(pid):
    """The process exists and is not a zombie (/proc on Linux, ps elsewhere)."""
    if pid is None:
        return False
    if (PROC / "self" / "stat").exists():
        try:
            return (PROC / str(int(pid)) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False
    return live(int(pid), ps_rows())


def command_line(pid):
    """The whole command line of pid. ps without a terminal cuts it at about 80 characters on Linux (procps-ng
    3.3.17), which hid the run id of a live supervisor (fix 1 of spec 17-1), so /proc/<pid>/cmdline comes first and
    ps gets -ww where there is no /proc."""
    try:
        raw = (PROC / str(int(pid)) / "cmdline").read_bytes()
    except (OSError, ValueError, TypeError):
        raw = None
    if raw is not None:
        return " ".join(a.decode(errors="replace") for a in raw.rstrip(b"\0").split(b"\0")) if raw else ""
    res = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                         check=False)
    return res.stdout.strip()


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


def _signal_groups(pids, rows, sig, own_pgid, sent):
    for pid in pids:
        if pid not in rows:
            continue
        pgid = rows[pid][1]
        try:
            if pgid == own_pgid:  # never our own group; the process alone
                os.kill(pid, sig)
                sent.append(f"{sig.name} pid {pid}")
            elif f"{sig.name} group {pgid}" not in sent:
                os.killpg(pgid, sig)
                sent.append(f"{sig.name} group {pgid}")
        except (ProcessLookupError, PermissionError):
            pass


def stop_tree(root, grace=None, reap=None):
    """Stop root and every descendant (spec sec. 3): SIGTERM to each of their process groups (a worker in another
    session included), then SIGKILL to what is left after grace seconds. The caller's own group is never signalled.
    reap() is called while waiting so that the caller's own dead child does not stay a zombie. Returns a summary."""
    grace = test_value("KILL_GRACE_S") if grace is None else grace
    own = os.getpgid(0)
    rows = ps_rows()
    tracked = {p for p in [root] + descendants(root, rows) if live(p, rows)}
    sent = []
    sigterm_epoch = time.time()  # the time the tree was stopped (the memory check compares nvidia-smi rows with it)
    _signal_groups(sorted(tracked), rows, signal.SIGTERM, own, sent)
    deadline = time.monotonic() + grace
    alive = sorted(tracked)
    while time.monotonic() < deadline:
        if reap:
            reap()
        rows = ps_rows()
        for p in list(tracked):
            tracked.update(descendants(p, rows))
        alive = sorted(p for p in tracked if live(p, rows))
        if not alive:
            return dict(signals=sent, killed=[], tracked=sorted(tracked), sigterm_epoch=sigterm_epoch)
        time.sleep(min(0.2, max(0.01, deadline - time.monotonic())))
    rows = ps_rows()
    alive = sorted(p for p in tracked if live(p, rows))
    _signal_groups(alive, rows, signal.SIGKILL, own, sent)
    for _ in range(50):
        if reap:
            reap()
        rows = ps_rows()
        if not any(live(p, rows) for p in alive):
            break
        time.sleep(0.1)
    return dict(signals=sent, killed=alive, tracked=sorted(tracked), sigterm_epoch=sigterm_epoch)


# ----------------------------------------------------------------------------- repository

def git(*args, cwd=None):
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=cwd or REPO, capture_output=True, text=True,
                          check=False)


def repo_problems():
    """Empty if `git status --porcelain` is empty and every line of SHA256SUMS matches (hashlib)."""
    out = []
    st = git("status", "--porcelain")
    if st.returncode != 0:
        out.append(f"git status failed: {st.stderr.strip()}")
    elif st.stdout.strip():
        out.append("the working tree is not clean: " + "; ".join(st.stdout.strip().splitlines()))
    sums = REPO / SHA256SUMS_REL
    try:
        lines = [x for x in sums.read_text().splitlines() if x.strip()]
    except OSError as e:
        return out + [f"{sums} cannot be read: {e}"]
    for line in lines:
        want, name = line.split(None, 1)
        path = REPO / name.strip().lstrip("*")
        try:
            have = sha256_file(path)
        except OSError:
            out.append(f"{name}: missing")
            continue
        if have != want:
            out.append(f"{name}: sha256 {have}, {want} in SHA256SUMS")
    return out


def commit():
    res = git("rev-parse", "HEAD")
    if res.returncode != 0:
        raise ToolError(f"git rev-parse HEAD failed: {res.stderr.strip()}")
    return res.stdout.strip()
