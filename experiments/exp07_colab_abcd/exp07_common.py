"""exp07: the small shared parts of the Colab tools (part 3 of the request of 2026-12-22). Standard library only.

Holds the Colab paths, the runtime id and boot id, strict JSON and the writes to Drive (a temp file, read back, then
renamed), process liveness, the GPU kinds, and the rule that closes a run left without end.json (exp04 TODO3's).

Taken from exp04 and changed for exp07 (the paths are /content/exp07_*, the ledger is the supervisor's
<run_id>/supervisor/ledger.json, the answer of 2026-12-22):
  experiments/exp04_small_scale_colab/exp04_common.py
    sha256 5d24ff0c0d75f3d7afe85631cfffb1545e7def1b036b903d854b7a6718d2ee5b
    (test_mode, content, ensure_runtime_id, boot_id, iso, compact, json_text, pid_alive, command_line)
  experiments/exp04_small_scale_colab/todo5_run.py
    sha256 ac8342cac78797c171e39e698334a436f056df69972026ad123d9ebbd41a00cd (classify: TODO3's rule)
  experiments/exp04_small_scale_colab/todo3_common.py
    sha256 eb61f3d0390488a30526a67e2eb43402cfc59c6997afeb08a36ee20cdcd607b9 (GPUS: the four A100 names)

Tests only: with EXP07_TEST=1, EXP07_CONTENT replaces /content and EXP07_BOOT_ID_FILE the boot id's file. The
judgement numbers (STALE_S) are never replaced.
"""
import datetime
import hashlib
import json
import math
import os
import secrets
import subprocess
import time
from pathlib import Path

STALE_S = 600  # exp04 TODO3: from another runtime, a run is interrupted only when its last heartbeat is older
# todo1.md "止める規則とやり直し", request sec. 2.3: a run that ended so stops its group or stage, for a talk
ASK_STATUSES = ("oom", "exception", "tool_error", "data_exhausted", "stopped_by_user")

# todo1.md "固定する条件" GPU: the four A100s count as one kind (exp04 todo3_common.GPUS); L4 by its name
# 【未確認】 on Colab. G4's name is not known here, so no name maps to g4 and a G4 is refused until it is recorded.
A100_NAMES = ("NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB", "NVIDIA A100-PCIE-40GB", "NVIDIA A100 80GB PCIe")
L4_NAMES = ("NVIDIA L4",)
GPU_KINDS = ("a100", "l4", "g4")


class ToolError(Exception):
    """The tool cannot go on; nothing is decided."""


class Refused(ToolError):
    """The tool refuses to go on, with the reason; the records are left as they are."""


def test_mode():
    return os.environ.get("EXP07_TEST") == "1"


def content():
    """/content on Colab; EXP07_CONTENT in test mode."""
    if test_mode() and os.environ.get("EXP07_CONTENT"):
        return Path(os.environ["EXP07_CONTENT"])
    return Path("/content")


def tmp_dir():
    return content() / "exp07_tmp"


def runs_root():
    """todo1.md "記録": the training's run folders, /content/exp07_runs/<run_id>/."""
    return content() / "exp07_runs"


def supervisor_root():
    """The answer of 2026-12-22: the supervisor's local files, outside the training's folders."""
    return content() / "exp07_supervisor"


def boot_id_file():
    if test_mode() and os.environ.get("EXP07_BOOT_ID_FILE"):
        return Path(os.environ["EXP07_BOOT_ID_FILE"])
    return Path("/proc/sys/kernel/random/boot_id")


def boot_id():
    try:
        return boot_id_file().read_text().strip() or None
    except OSError:
        return None


def runtime_id(create=False):
    """The id of this Colab runtime (a file in /content/exp07_tmp, so a new VM has a new one), or None."""
    path = tmp_dir() / "runtime_id"
    if path.exists():
        return path.read_text().strip()
    if not create:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_hex(8)
    try:
        with open(path, "x") as f:
            f.write(value + "\n")
    except FileExistsError:
        return path.read_text().strip()
    return value


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso(dt=None):
    return (dt or utc_now()).isoformat(timespec="seconds").replace("+00:00", "Z")


def compact(dt=None):
    """A UTC time for names: 20261222T130501Z."""
    return (dt or utc_now()).strftime("%Y%m%dT%H%M%SZ")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite(obj, path="$"):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"{path} is {obj!r}: strict JSON has no NaN or Infinity")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def json_text(obj):
    """Strict JSON (no NaN or Infinity), indented, with a final newline."""
    _check_finite(obj)
    return json.dumps(obj, indent=1, allow_nan=False) + "\n"


def line_text(obj):
    _check_finite(obj)
    return json.dumps(obj, allow_nan=False) + "\n"


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_checked(path, text):
    """Writes text to a temp file beside path, reads it back, and renames it only when the bytes are the same (a Drive
    write is not trusted until it reads back)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode()
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    back = tmp.read_bytes()
    if back != data:
        raise ToolError(f"{tmp} did not read back as written ({len(back)} bytes, not {len(data)})")
    os.replace(tmp, path)


def append_checked(path, obj):
    """One line added to a JSON-lines file: the whole file is written again by write_checked, so a half line is
    never left."""
    path = Path(path)
    old = path.read_text() if path.exists() else ""
    if old and not old.endswith("\n"):
        raise ToolError(f"{path} does not end with a newline: it was not written by this tool")
    write_checked(path, old + line_text(obj))


def pid_alive(pid):
    """The process exists and is not a zombie (/proc on Linux, ps elsewhere)."""
    if pid is None:
        return False
    try:
        pid = int(pid)
        os.kill(pid, 0)
    except (ProcessLookupError, ValueError, TypeError, OverflowError):
        return False
    except PermissionError:
        pass
    stat = Path("/proc") / str(pid) / "stat"
    if stat.exists():
        try:
            return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False
    res = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return bool(res.stdout.strip()) and not res.stdout.strip().startswith("Z")


def command_line(pid):
    """The whole command line of pid (/proc/<pid>/cmdline, else ps -ww), or ""."""
    try:
        raw = (Path("/proc") / str(int(pid)) / "cmdline").read_bytes()
        return " ".join(a.decode(errors="replace") for a in raw.rstrip(b"\0").split(b"\0"))
    except (OSError, ValueError, TypeError):
        pass
    res = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return res.stdout.strip()


def gpu_kind(name):
    """The kind (a100, l4) of a GPU name, or None for a name not listed (G4 and T4 included)."""
    if name in A100_NAMES:
        return "a100"
    if name in L4_NAMES:
        return "l4"
    return None


def ledger_path(mirror, run_id):
    """The answer of 2026-12-22: the supervisor's ledger of a run, beside the run's records on Drive."""
    return Path(mirror) / run_id / "supervisor" / "ledger.json"


def classify_ledger(ledger, *, now, current_runtime, alive):
    """exp04 TODO3's rule (todo5_run.classify) for a run with no end.json, from its supervisor's ledger. alive(pid,
    run_id) says whether a process of the ledger still runs here. Returns (status, evidence) or raises Refused.

    A closed ledger keeps its status. A running one: in the runtime that started it, refused while its supervisor
    or torchrun is alive, else tool_error; from another runtime, refused while its last heartbeat (else its start) is
    at most STALE_S old, else stopped_by_user when a stop request had been accepted and interrupted otherwise."""
    rid = ledger.get("run_id")
    status = ledger.get("status")
    beats = ledger.get("heartbeats") or []
    last = beats[-1]["epoch"] if beats else ledger.get("start_epoch")
    age = None if last is None else now - last
    evidence = dict(ledger_status=status, runtime_id=ledger.get("runtime_id"), current_runtime_id=current_runtime,
                    last_heartbeat=beats[-1] if beats else None, heartbeat_age_s=age)
    if status != "running":
        if status in ("interrupted", "tool_error", "stopped_by_user", "complete", "nonfinite", "oom", "exception",
                      "data_exhausted"):
            return status, dict(evidence, rule="the ledger is closed with this status")
        raise Refused(f"{rid}: its ledger has status {status!r}, which this rule does not know")
    if current_runtime is not None and current_runtime == ledger.get("runtime_id"):
        pids = [p for p in (ledger.get("supervisor_pid"), ledger.get("torchrun_pid")) if p is not None]
        if any(alive(p, rid) for p in pids):
            raise Refused(f"{rid}: its supervisor or torchrun still runs in this runtime; nothing is changed")
        return "tool_error", dict(evidence, rule="the runtime that started it: its processes are gone and the "
                                  "ledger was never closed")
    if age is None:
        raise Refused(f"{rid}: its ledger has no heartbeat and no start time")
    if age <= STALE_S:
        raise Refused(f"{rid}: the last heartbeat is {age:.0f} s old, at most {STALE_S} s; it may still run in "
                      "another runtime; nothing is changed")
    if ledger.get("stop_requests_accepted"):
        return "stopped_by_user", dict(evidence, rule="another runtime; a stop request had been accepted")
    return "interrupted", dict(evidence, rule=f"another runtime; the last heartbeat was {age:.0f} s old")


def alive_here(pid, run_id):
    """A process of the ledger still runs here: alive, and its command line is one of exp07's (so a pid used again by
    another program does not count)."""
    if not pid_alive(pid):
        return False
    cmd = command_line(pid)
    return any(mark in cmd for mark in (run_id, "torchrun", "train_exp07", "exp07_group", "todo1_run"))


def now_epoch():
    return time.time()
