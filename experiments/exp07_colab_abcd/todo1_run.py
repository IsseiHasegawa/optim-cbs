"""exp07 TODO1 on Colab (todo/todo1.md revision 3): pilot stage 1's sessions, preparation, items, supervisor and
checks (the part 3 request of 2026-12-22, sec. 3.2, and the answers of the same day). Standard library only: torch is
used only in the processes it starts (train_exp07.py, todo1_resume_entry.py, todo1_gputests.py).

    python -u todo1_run.py probe
    python -u todo1_run.py setup
    python -u todo1_run.py session begin --units <left> --read-at <ISO 8601 time, no spaces>
    python -u todo1_run.py session units --units <left>
    python -u todo1_run.py session purchase --units-added <units>
    python -u todo1_run.py session end --units <left> [--session <id> --from-other-runtime]
    python -u todo1_run.py start --item <item> --units-now <left> [--drop <item>]
    python -u todo1_run.py watch [--process <id>]
    python -u todo1_run.py stop --run-id <run_id>
    python -u todo1_run.py classify --run-id <run_id>
    python -u todo1_run.py ns5gpu --part random|real
    python -u todo1_run.py momtest --units-now <left>
    python -u todo1_run.py esttime --probe 8|32 --units-now <left>
    python -u todo1_run.py drive --when <name>
    python -u todo1_run.py drivecheck
    (each takes --drive <dir>; default /content/drive/MyDrive/optim-cbs/exp07/todo1)

probe: the GPU (one of the four A100s or the L4; a G4, a T4 or any other GPU is refused), torch 2.14.0+cu130 with
CUDA, cuDNN, triton, numpy, wandb, the SHA-256 of pip freeze, the RAM (MemTotal: whether the runtime is High-RAM is
recorded, not checked), the float32 matmul precision ("highest") and TF32 (off), an idle GPU and the torchrun shebang
(exp04's checks). setup (todo1.md "何をするか" 0): the data by exp04's fetch_data.py (its manifest must be exp03's),
the token counts of the 21 headers, the 3 reserved files of 決めること 5 (names and SHA-256 in reserved_files.json,
locally and in MyDrive/optim-cbs/exp07/data/, where a later setup must give the same bytes; the files moved to
/content/track3data/reserved/), the 17 training files' sum of at least 1.6e9 tokens, test 4 and the versions.
sessions: the units left, typed by a person from Colab's page, as exp04's session.py.
start: the item's runs (todo1_items: every key is the tool's, none comes from the command line), after the checks: the
repository, an open session, setup done in this runtime with test 4 passed, the GPU kind of the item, no run left
running, no run that ended so that stage 1 stops for a talk, the warmup check (決めること 4, revision 5: the mean over
2,621,440 tokens up to 26,214,400 tokens at the run's batch; every attempt), the item's prerequisites, and the cost: the
units used by every session of stage 1 plus the rows of todo1.md's cost table not finished (a row stays until all its
items are complete) must be at most 30; otherwise nothing starts and todo1.md's drop order is shown. A person may drop
the head of that order (--drop), recorded with its time in the session and in drops.jsonl; the estimate is never
lowered by a drop. A restarted item skips its complete runs and runs an interrupted run as its next attempt. The
supervisor, detached from the notebook's cell, runs the item's processes (`torchrun --standalone --nproc_per_node=1`),
samples nvidia-smi every 5 s (each row led by its UTC time), writes a heartbeat to Drive every 60 s, records each
process's exit code, opens a run's ledger when the run starts and closes it from its end.json. Its files are outside
the training folders (the answers of 2026-12-22): locally /content/exp07_supervisor/<run_id>/ (the ledger and the stop
requests) and /content/exp07_supervisor/process_<UTC>/ (nvidia-smi, its log, torchrun's output, the exit codes); on
Drive <run_id>/supervisor/ and the process's files in its first run's <run_id>/supervisor/process_<UTC>/. resume1 runs
r through todo1_resume_entry.py, which stops it after step 109; the supervisor then closes r as killed_for_test3 and
moves its local folder to /content/exp07_runs_killed/. resume2 resumes r from the mirror's resume state. mbfit runs
64, 32 and 16 in turn, each in its own process, and stops at the first that fits (an oom in training tries the next;
an oom in a val stops for a talk). At each process's end the complete local mirror_log.jsonl of each of its runs goes to
<run_id>/supervisor/mirror_log_<process UTC>.jsonl (the copy that train_exp07 makes lacks its own last rows).
watch shows the step and the time, never a loss. stop is the only way a person stops a run (stopped_by_user). classify
closes a run left running by exp04 TODO3's rule.
ns5gpu: test 1 (todo1_gputests.py); real uses gpucheck s1's dump_step109.pt, its SHA-256 checked against the last ok
row of mirror_log, and records (never judges) figb_estimate's gains against the NS5 output's (the part 4 request, sec.
3.4). drive: todo1.md 測ること 9 by the Drive API (read only). drivecheck: test 5, refused on a machine with the boot
id of an A100 session. Their records: exp07-todo1-ns5gpu_a<k>, exp07-todo1-drivecheck_<gpu>_a<k>.
momtest and esttime (todo1.md "何をするか" 4; the part 4 request of 2026-12-22, secs. 3.2 and 3.3) first make start's
checks (the repository, no todo1 process here, the units in the open session, the cost cap with start's lines, no run
that stops stage 1 for a talk, the probe on an A100, setup in this runtime). momtest: test 2 in a torch process
(todo1_gputests.py momtest) on gpucheck s1's config.json, ckpt/step0000108.pt and dump_step109.pt (gpucheck_files: the
last attempt complete, each file's SHA-256 the last ok copy's and, for a checkpoint, its ckpt_index.jsonl row's); record
exp07-todo1-momtest_a<k>. esttime: 測ること 7, figb_estimate.py's time mode in a child process on gpucheck s1's
ckpt/step0000200.pt with probe_seqs.json (made by figb_probe's rule when Drive has none and written there and locally;
else the bytes rebuilt here must be Drive's, or the record ends tool_error); record exp07-todo1-esttime_p<8|32>_a<k>,
whose keys are ESTTIME_KEYS only; the child's record gives exception_type, exception_text and exception_where (where
its exception was raised: file name, line and function of frames, no value; None without a child record and for this
tool's own exceptions); no value of the estimate is shown or kept (the child's output is discarded), the screen has 4
lines: the status, the total seconds, the first microbatch's seconds and the largest GPU memory.
"""
import argparse
import datetime
import importlib.util
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


TC = _load("todo1_common", "exp07_todo1_common")
C, I = TC.C, TC.I
FP = _load("figb_probe", "exp07_figb_probe")  # standard library only, as this file

FETCH_DATA = TC.REPO / "experiments" / "exp04_small_scale_colab" / "fetch_data.py"
GPUTESTS = HERE / "todo1_gputests.py"
ENTRY_RESUME = HERE / "todo1_resume_entry.py"
TRAIN = HERE / "train_exp07.py"
FIGB = HERE / "figb_estimate.py"
GPUCHECK_KEYS = ("dump", "ckpt_prev", "ckpt_last", "config")
ESTTIME_TIME_KEYS = ("stages", "seconds_total", "gpu_memory", "settings", "material_bytes", "materials_finite")
ESTTIME_KEYS = ("record_id", "role", "gpu", "attempt", "experiment", "status", "started_at", "ended_at", "runtime_id",
                "boot_id", "commit", "test_mode", "session_id", "probe_mbs", "probe", "ckpt", "ckpt_sha256",
                "probe_seqs_sha256", "reserved_file", "reserved_file_sha256", "exit_code", "exception_type",
                "exception_text", "exception_where", "time")
VERSIONS_PY = r'''
import json, sys
def get(f):
    try:
        return f()
    except Exception as e:
        return f"unavailable: {type(e).__name__}"
out = dict(python=sys.version.split()[0])
import torch
out.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=get(torch.backends.cudnn.version),
           cuda_available=get(torch.cuda.is_available),
           float32_matmul_precision=get(torch.get_float32_matmul_precision),
           cuda_matmul_allow_tf32=get(lambda: torch.backends.cuda.matmul.allow_tf32),
           cudnn_allow_tf32=get(lambda: torch.backends.cudnn.allow_tf32))
def ver(name):
    def f():
        return __import__(name).__version__
    return get(f)
out.update(triton=ver("triton"), numpy=ver("numpy"), wandb=ver("wandb"))
print(json.dumps(out, sort_keys=True))
'''
SMI_HEADER = "utc,timestamp,memory.used [MiB],memory.total [MiB],utilization.gpu [%]"


def nvidia_smi():
    return os.environ.get("EXP07_NVIDIA_SMI") if C.test_mode() and os.environ.get("EXP07_NVIDIA_SMI") else \
        "nvidia-smi"


def probe_python():
    return os.environ.get("EXP07_PYTHON_FOR_PROBE") if C.test_mode() and os.environ.get("EXP07_PYTHON_FOR_PROBE") \
        else sys.executable


def run_cmd(cmd, env=None, timeout=600):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    if res.returncode != 0:
        return None, f"exit {res.returncode}: {(res.stdout + res.stderr).strip()[-800:]}"
    return res.stdout, None


# ----------------------------------------------------------------------------- probe

def gpu_state():
    out, err = run_cmd([nvidia_smi(), "--query-gpu=name,memory.total,driver_version,memory.used",
                        "--format=csv,noheader,nounits"], timeout=60)
    state = dict(gpu_name=None, gpu_memory_total_mib=None, gpu_driver=None, gpu_memory_used_mib=None,
                 gpu_processes=None, gpu_error=None)
    if out is None:
        state["gpu_error"] = err
        return state
    lines = [x for x in out.splitlines() if x.strip()]
    state["gpu_count"] = len(lines)
    try:
        name, total, driver, used = [f.strip() for f in lines[0].split(",")]
        state.update(gpu_name=name, gpu_memory_total_mib=int(total), gpu_driver=driver, gpu_memory_used_mib=int(used))
    except (ValueError, IndexError) as e:
        state["gpu_error"] = f"nvidia-smi output cannot be read: {e}"
        return state
    plain, _ = run_cmd([nvidia_smi()], timeout=60)
    found = re.search(r"CUDA Version:\s*([0-9.]+)", plain or "")
    state["smi_cuda_version"] = found.group(1) if found else None
    apps, err = run_cmd([nvidia_smi(), "--query-compute-apps=pid", "--format=csv,noheader"], timeout=60)
    state["gpu_processes"] = None if apps is None else len([x for x in apps.splitlines() if x.strip()])
    if apps is None:
        state["gpu_error"] = f"--query-compute-apps: {err}"
    return state


def shebang_python(path):
    try:
        with open(path, "rb") as f:
            first = f.readline(512).decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    words = first[2:].split()
    if not words:
        return None
    if os.path.basename(words[0]) == "env" and len(words) > 1:
        return shutil.which(words[1])
    return words[0]


def probe_failures(info):
    out = []
    if info.get("gpu_kind") not in I.GPU_KINDS:
        out.append(f"GPU {info.get('gpu_name')!r} is not one of the four A100s or the L4 (todo1.md: G4 and T4 are "
                   "not used in stage 1)" + (f" ({info['gpu_error']})" if info.get("gpu_error") else ""))
    if info.get("torch") != TC.EXPECT_TORCH:
        out.append(f"torch {info.get('torch')!r}, {TC.EXPECT_TORCH} expected")
    if info.get("cuda_available") is not True:
        out.append(f"torch.cuda.is_available() is {info.get('cuda_available')!r}")
    if info.get("float32_matmul_precision") != "highest" or info.get("cuda_matmul_allow_tf32") is not False:
        out.append(f"float32 matmuls: precision {info.get('float32_matmul_precision')!r}, TF32 "
                   f"{info.get('cuda_matmul_allow_tf32')!r} (highest and off expected)")
    if info.get("gpu_processes") != 0:
        out.append(f"{info.get('gpu_processes')} processes on the GPU, 0 expected")
    used = info.get("gpu_memory_used_mib")
    if used is None or used > TC.GPU_FREE_MIB:
        out.append(f"memory.used {used} MiB, at most {TC.GPU_FREE_MIB} expected")
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        out.append("PYTORCH_CUDA_ALLOC_CONF is set")
    exe = os.path.realpath(sys.executable)
    named = info.get("torchrun_shebang_python")
    if not info.get("torchrun") or named is None or os.path.realpath(named) != exe:
        out.append(f"torchrun {info.get('torchrun')!r} names {named!r}, not this Python {exe}")
    return out


def probe():
    """Everything a process would run on; written to /content/exp07_tmp/probe_<UTC>.json with pip_freeze."""
    env = TC.child_env()
    stamp = C.compact()
    folder = C.tmp_dir()
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(probed_at=C.iso(), test_mode=C.test_mode(), sys_executable=sys.executable, platform=sys.platform,
                runtime_id=C.runtime_id(), boot_id=C.boot_id(), mem_total_kib=TC.meminfo_total_kib())
    out, err = run_cmd([probe_python(), "-c", VERSIONS_PY], env=env)
    if out is None:
        info["torch_error"] = err
    else:
        try:
            info.update(json.loads(out.strip().splitlines()[-1]))
        except (ValueError, IndexError) as e:
            info["torch_error"] = f"no JSON from the torch probe: {e}"
    info.update(gpu_state())
    info["gpu_kind"] = C.gpu_kind(info.get("gpu_name"))
    tr = os.environ.get("EXP07_TORCHRUN") if C.test_mode() and os.environ.get("EXP07_TORCHRUN") else \
        shutil.which("torchrun")
    info.update(torchrun=tr, torchrun_shebang_python=shebang_python(tr) if tr else None)
    freeze, err = run_cmd([sys.executable, "-m", "pip", "freeze"], env=env)
    if freeze is None:
        info.update(pip_freeze_sha256=None, pip_freeze_error=err)
    else:
        (folder / f"pip_freeze_{stamp}.txt").write_text(freeze)
        info.update(pip_freeze_sha256=C.sha256_bytes(freeze.encode()), pip_freeze_file=f"pip_freeze_{stamp}.txt")
    info["env"] = TC.env_record(env)
    info["failures"] = probe_failures(info)
    path = folder / f"probe_{stamp}.json"
    C.write_checked(path, C.json_text(info))
    info["file"] = str(path)
    return info


PROBE_SHOW = ("gpu_name", "gpu_kind", "gpu_memory_total_mib", "gpu_driver", "smi_cuda_version", "gpu_memory_used_mib",
              "gpu_processes",
              "python", "torch", "cuda", "cudnn", "triton", "numpy", "wandb", "cuda_available",
              "float32_matmul_precision", "cuda_matmul_allow_tf32", "mem_total_kib", "torchrun", "pip_freeze_sha256")


def probe_command():
    info = probe()
    for k in PROBE_SHOW:
        print(f"{k}: {info.get(k)}")
    print(f"written: {info['file']}")
    for f in info["failures"]:
        print(f"NOT MET {f}", file=sys.stderr)
    if info["failures"]:
        return 1
    print(f"all probe conditions hold: {info['gpu_name']} ({info['gpu_kind']})")
    return 0


# ----------------------------------------------------------------------------- sessions

def units_arg(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a finite number >= 0")
    return str(value)


def read_at_arg(text):
    if any(c.isspace() for c in text):
        raise argparse.ArgumentTypeError(f"{text!r} has a space (ISO 8601 without spaces)")
    try:
        datetime.datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO 8601 time") from None
    return text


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
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=C.boot_id(), test_mode=C.test_mode(),
                opened_at=C.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                readings=[TC.reading("start", units, read_at=read_at)], purchases=[], drops=[], items=[],
                closed=False)
    TC.drive_write(TC.session_path(drive, sid), C.json_text(sess), create=True)
    return sess


def session_add(drive, kind, units, **extra):
    sess = TC.current_session(drive)
    sess["readings"].append(TC.reading(kind, units, **extra))
    TC.save_session(drive, sess)
    return sess


def session_purchase(drive, added):
    sess = TC.current_session(drive)
    sess["purchases"].append(dict(units_added=added, at=C.iso(), epoch=time.time()))
    TC.save_session(drive, sess)
    return sess


def session_end(drive, units, sid=None, other=False):
    if not other:
        sess = TC.current_session(drive)
        sess["readings"].append(TC.reading("end", units))
        sess.update(closed=True, closed_at=C.iso(), connected_s=time.time() - sess["opened_epoch"])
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
    TC.save_session(drive, sess)
    return sess


# ----------------------------------------------------------------------------- setup

def header_tokens(path):
    """The token count of a shard's header (int32 x 256: magic, version, tokens), read with the standard library."""
    with open(path, "rb") as f:
        head = f.read(12)
    magic, version, tokens = struct.unpack("<3i", head)
    if magic != 20240520 or version != 1:
        raise C.ToolError(f"{path}: header magic {magic}, version {version}")
    return tokens


def reserved_text(data, names=TC.RESERVED):
    """reserved_files.json (todo1.md 決めること 5): the 17 training files by name, the 3 reserved with their SHA-256."""
    train = [n for n in TC.DATA_FILES if n.startswith("fineweb_train_") and n not in names]
    res = [dict(name=n, sha256=C.sha256_file(Path(data) / n)) for n in names]
    return C.json_text(dict(train_files=train, reserved=res)), train


def processes_here():
    """The todo1 processes of this runtime whose supervisor still lives."""
    out = []
    root = C.supervisor_root()
    for p in sorted(root.glob("process_*/process.json")) if root.is_dir() else []:
        try:
            spec = C.read_json(p)
        except (OSError, ValueError):
            continue
        if spec.get("status") != "ended" and C.alive_here(spec.get("supervisor_pid"), "todo1_run"):
            out.append(spec["process_id"])
    return out


def setup(drive):
    TC.require_drive()
    sess = TC.current_session(drive)
    if processes_here():
        raise C.ToolError(f"todo1 processes still run here: {processes_here()}")
    info = probe()
    gpu = info.get("gpu_kind")
    folder, k = TC.new_record_folder(drive, "setup", gpu or "unknown")
    rec = dict(record_id=folder.name, role="setup", gpu=gpu, attempt=k, experiment=I.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), session_id=sess["session_id"],
               test_mode=C.test_mode(), probe=info, commit=TC.commit(), revision=TC.REVISION, hf_repo=TC.HF_REPO,
               steps=[])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        if info["failures"]:
            raise C.ToolError("probe: " + "; ".join(info["failures"]))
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
        out, err = run_cmd([sys.executable, "-u", str(FETCH_DATA), "--data", str(data)], env=TC.child_env(),
                           timeout=6 * 3600)
        rec["steps"].append(dict(step="exp04 fetch_data.py", ok=out is not None, output=(out or err)[-2000:]))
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
        out, err = run_cmd([sys.executable, "-u", str(GPUTESTS), "data", "--data", str(data), "--reserved",
                            str(TC.reserved_json_local()), "--out", str(out_json)], env=TC.child_env())
        rec["test4"] = C.read_json(out_json) if out_json.exists() else dict(passed=False, error=err)
        rec["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - every failure is the record's
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


# ----------------------------------------------------------------------------- the state of stage 1 on Drive

def drops(drive):
    return C.read_jsonl(Path(drive) / "drops.jsonl")


def dropped_names(drive):
    return [d["name"] for d in drops(drive)]


def mbfit_phase(drive, rid):
    led = TC.read_ledger(drive, rid) or {}
    return led.get("mbfit_oom_phase")


def unit_statuses(drive):
    """{unit: (status, attempt, run_id)} of every unit of stage 1 with an attempt."""
    out = {}
    for item in I.ITEMS:
        for unit in I.item_units(item):
            st, att, rid, _ = TC.unit_state(drive, unit)
            if st is not None:
                out[unit] = (st, att, rid)
    return out


def mbfit_result(drive, st=None):
    """(training microbatch that fits or None, why): the first size, in 64, 32, 16, whose run is complete; a size
    whose run had an oom in training is passed; anything else ends the search."""
    st = unit_statuses(drive) if st is None else st
    for m in I.MBFIT_SIZES:
        unit = I.unit_name("mbfit", 3, I.B_BIG, 1, "l4", f"m{m}")
        s = st.get(unit)
        if s is None:
            return None, f"m{m} has not run"
        if s[0] == "complete":
            return m, f"m{m} complete"
        if s[0] == "oom" and mbfit_phase(drive, s[2]) == "train":
            continue
        return None, f"m{m} ended {s[0]}" + (f" ({mbfit_phase(drive, s[2])})" if s[0] == "oom" else "")
    return None, "none of 64, 32 and 16 fits"


def record_done(drive, role, gpu=None, part=None):
    for folder in reversed(TC.record_folders(drive, role, gpu)):
        rec = C.read_json(folder / "record.json")
        if part is None and rec.get("status") == "complete":
            return True
        if part is not None and ((rec.get("parts") or {}).get(part) or {}).get("status") == "complete":
            return True
    return False


def done_items(drive, st=None):
    """The items of the cost table that are done (a dropped unit counts as done)."""
    st = unit_statuses(drive) if st is None else st
    dropped = dropped_names(drive)
    gone = {I.drop_unit(n) for n in dropped}

    def ok(unit, also=()):
        return unit in gone or (unit in st and st[unit][0] in ("complete",) + tuple(also))
    done = set()
    for item in I.ITEMS:
        units = I.item_units(item)
        if item == "detprobe" and ok(units[0], ("exception",)):
            done.add(item)
        elif item == "resume1" and ok(units[0]) and ok(units[1]) and ok(units[2], (I.KILLED,)):
            done.add(item)
        elif item == "resume2" and ok(units[2]):
            done.add(item)
        elif item == "mbfit" and mbfit_result(drive, st)[0] is not None:
            done.add(item)
        elif item not in ("detprobe", "resume1", "resume2", "mbfit") and all(ok(u) for u in units):
            done.add(item)
    for gpu in I.GPU_KINDS:
        if record_done(drive, "setup", gpu):
            done.add(f"setup_{gpu}")
    for part in ("random", "real"):
        if record_done(drive, "ns5gpu", part=part):
            done.add(f"ns5gpu_{part}")
    if record_done(drive, "drivecheck", "l4", part="drivecheck"):
        done.add("drivecheck")
    if record_done(drive, "momtest"):
        done.add("momtest")
    for p in ("p8", "p32"):
        if record_done(drive, "esttime", p):
            done.add(f"esttime_{p}")
    return done


def ask_problems(drive, st=None):
    """todo1.md "止める規則とやり直し": a run whose last attempt ended so that stage 1 stops for a talk (mbfit's oom
    with mbfit_oom_phase train and detprobe's exception are results; an oom of mbfit in a val stops), a run left
    running, and the warmup check (決めること 4: "全部のrunで") on every attempt's training loss, an interrupted one
    too (the part 5 request, sec. 1.6: the summary's decide4 reads the same). Revision 5: the moving average over
    2,621,440 tokens (2,621,440 / B steps) up to 26,214,400 tokens (step 26,214,400 / B), B the run's batch from its run
    id, checked against its config.json on Drive when there is one (todo1_items.run_batch)."""
    st = unit_statuses(drive) if st is None else st
    out = []
    for unit, (status, att, rid) in sorted(st.items()):
        if status == "running":
            out.append(f"{rid} is still running (classify it first if it is not)")
        elif status in I.ASK_STATUSES:
            if I.role_of(unit) == "mbfit" and status == "oom" and mbfit_phase(drive, rid) == "train":
                continue
            if I.role_of(unit) == "detprobe" and status == "exception":
                continue
            out.append(f"{rid} ended {status}")
    m, why = mbfit_result(drive, st)
    if m is None and why == "none of 64, 32 and 16 fits":
        out.append("mbfit: " + why)
    for unit in sorted(st):
        for _, rid in TC.attempts(drive, unit):
            rows = C.read_jsonl(Path(drive) / rid / "train_loss.jsonl")
            batch = I.run_batch(drive, rid)
            bad = I.warmup_violation({r["step"]: r["train_loss"] for r in rows if I.finite(r.get("train_loss"))},
                                     batch)
            if bad is not None:
                out.append(f"{rid}: the warmup check fails at step {bad[0]} ({I.warmup_window(batch)[0]}-step average "
                           f"{bad[1]}, least before {bad[2]})")
    return out


def cost_report(drive, st=None):
    used = TC.used_so_far(TC.sessions(drive))
    total, rows = I.cost_sum(used, done_items(drive, st))
    return used, total, rows


def cost_lines(used, total, rows, drive):
    dropped = dropped_names(drive)
    lines = [f"units used by stage 1's sessions: {used}",
             "rows of todo1.md's cost table not finished: " + (", ".join(f"{n} ({v})" for n, v in rows) or "none"),
             f"used + not finished = {total} (cap {I.UNITS_CAP})"]
    if total > I.UNITS_CAP:
        head = next((x for x in I.DROP_ORDER if x not in dropped), None)
        lines.append(f"over {I.UNITS_CAP}: nothing starts. todo1.md's drop order: {' -> '.join(I.DROP_ORDER)}; dropped"
                     f" so far: {dropped or 'none'}; a person may drop the head ({head}) with start --drop {head}")
    return lines


def record_drop(drive, name, sess):
    st = unit_statuses(drive)
    done_units = {u for u, (s, _, _) in st.items() if s not in (None, "no_ledger", "interrupted")}
    why = I.check_drop(name, dropped_names(drive), done_units)
    if why:
        raise C.Refused(f"--drop {name}: {why}")
    entry = dict(name=name, unit=I.drop_unit(name), at=C.iso(), epoch=time.time(), session_id=sess["session_id"],
                 runtime_id=C.runtime_id())
    C.append_checked(Path(drive) / "drops.jsonl", entry)
    sess.setdefault("drops", []).append(entry)
    TC.save_session(drive, sess)
    return entry


# ----------------------------------------------------------------------------- start

def mirror_ok_rows(drive, rid, runs_root=None):
    """{file: last row with result ok} of a run's copies: the supervisor's complete local logs (by process, in
    order), else the mirror's own mirror_log.jsonl, else the local one."""
    sup = Path(drive) / rid / "supervisor"
    logs = sorted(sup.glob("mirror_log_*.jsonl")) if sup.is_dir() else []
    if not logs:
        logs = [p for p in (Path(drive) / rid / "mirror_log.jsonl",
                            (runs_root or C.runs_root()) / rid / "mirror_log.jsonl") if p.exists()][:1]
    out = {}
    for p in logs:
        for row in C.read_jsonl(p):
            if row.get("result") == "ok":
                out[row["file"]] = row
    return out


def resume2_problems(drive, rid):
    out = []
    led = TC.read_ledger(drive, rid)
    if led is None or led.get("status") != I.KILLED:
        out.append(f"{rid}'s ledger is {None if led is None else led.get('status')}, not {I.KILLED}")
    state = Path(drive) / rid / "resume" / "state.pt"
    idx = C.read_jsonl(Path(drive) / rid / "state_index.jsonl")
    if not state.exists():
        out.append(f"{state} does not exist")
    elif not idx or idx[-1]["step"] != I.KILL_STATE_STEP or idx[-1]["sha256"] != C.sha256_file(state):
        out.append(f"{state} is not the resume state of step {I.KILL_STATE_STEP} in state_index.jsonl")
    return out


def plan_item(item, drive, *, data_dir, reserved, st=None):
    """The item's commands: [dict(entry, units, runs (with run_id), resume_every, deterministic, resume_from)], or []
    when it is done. Raises Refused when it must not start."""
    st = unit_statuses(drive) if st is None else st
    dropped = dropped_names(drive)
    det = False
    if item in ("resume1", "resume2"):
        d = st.get(I.unit_name("detprobe", 3, I.B_SMALL, 1, "a100"))
        if d is None or d[0] not in ("complete", "exception"):
            raise C.Refused(f"{item} waits for detprobe to end (todo1.md test 3: the mode follows detprobe)")
        det = d[0] == "complete"
    l4 = None
    if item in ("gpucheck_l4", "timing_l4"):
        l4, why = mbfit_result(drive, st)
        if l4 is None:
            raise C.Refused(f"{item} needs mbfit's result: {why}")
    if item in I.DROP_ORDER and item in dropped:
        return []
    procs = I.item_processes(item, data_dir=data_dir, reserved=reserved, l4_mbs=l4, dropped=dropped,
                             deterministic=det)
    if item == "mbfit":
        for k, m in enumerate(I.MBFIT_SIZES):
            unit = procs[k]["units"][0]["unit"]
            s = st.get(unit)
            if s is None or s[0] in ("interrupted", "no_ledger"):
                procs = procs[k:]
                break
            if s[0] == "complete":
                return []
            if s[0] == "oom" and mbfit_phase(drive, s[2]) == "train":
                continue
            raise C.Refused(f"mbfit: {s[2]} ended {s[0]}")
        else:
            raise C.Refused("mbfit: none of 64, 32 and 16 fits")
    out = []
    for p in procs:
        runs = []
        for u in p["units"]:
            unit = u["unit"]
            if unit in {I.drop_unit(n) for n in dropped}:
                continue
            status, att, rid, nxt = TC.unit_state(drive, unit)
            if item == "resume2":
                if status == "complete":
                    return []
                bad = resume2_problems(drive, rid) if rid else [f"{unit} has no attempt"]
                if bad:
                    raise C.Refused("resume2: " + "; ".join(bad))
                runs.append(dict(u["run"], run_id=rid, unit=unit, attempt=att, resume=True))
                continue
            if status == "complete" or (item == "resume1" and status == I.KILLED and unit.endswith("_r")):
                continue
            if status not in (None, "interrupted", "no_ledger"):
                raise C.Refused(f"{rid} ended {status}: only an interrupted run is run again")
            runs.append(dict(u["run"], run_id=I.run_id(unit, nxt), unit=unit, attempt=nxt,
                             retry_of=rid if status == "interrupted" else None))
        if runs:
            entry = p["entry"]
            if entry == "resume1" and not any(r["unit"].endswith("_r") for r in runs):
                entry = "train"  # u1 or u2 again after an interruption, r already stopped on purpose
            out.append(dict(p, runs=runs, units=None, entry=entry))
    return out


def setup_problems(drive):
    """Why nothing may start here, or []: setup's files in this runtime (reserved_files.json here and on Drive the same
    bytes, the training folder holding exactly its 17 files and none of the reserved), and this machine's last complete
    setup record with test 4 passed (the part 5 request, sec. 1.5: setup writes complete whatever test 4 gives, so the
    checks before start, momtest and esttime read it)."""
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
    # a machine has one GPU kind, so the last of its records in folder order is its latest
    recs = [C.read_json(f / "record.json") for gpu in I.GPU_KINDS for f in TC.record_folders(drive, "setup", gpu)]
    mine = [rec for rec in recs if rec.get("boot_id") == boot and rec.get("status") == "complete"]
    if not mine:
        out.append("no complete setup record of this machine")
    elif (mine[-1].get("test4") or {}).get("passed") is not True:
        out.append(f"test 4 did not pass in this machine's last complete setup record ({mine[-1].get('record_id')}): "
                   "nothing starts until a setup here passes it (todo1.md テスト4)")
    return out


def train_argv(cmd, pdir, drive):
    argv = ["--runs", str(pdir / f"runs_{cmd['index']}.json"), "--out-dir", str(C.runs_root()), "--mirror-dir",
            str(drive), "--on-nonfinite", "stop_process", "--resume-every", cmd["resume_every"]]
    if cmd["deterministic"]:
        argv.append("--deterministic")
    if cmd.get("resume_from"):
        argv += ["--resume-from", cmd["resume_from"]]
    if C.test_mode() and os.environ.get("EXP07_TEST_NO_COMPILE") == "1":
        argv.append("--no-compile")
    return argv


def command_line_of(cmd, pdir, drive, torchrun):
    head = [torchrun, "--standalone", "--nproc_per_node=1"]
    if cmd["entry"] == "resume1":
        r = next(x["run_id"] for x in cmd["runs"] if x["unit"].endswith("_r"))
        return head + [str(ENTRY_RESUME), "--stop-run", r, "--marker", str(pdir / "kill_r.json"), "--stop-after",
                       str(I.KILL_AFTER_STEP), "--state-step", str(I.KILL_STATE_STEP), "--",
                       *train_argv(cmd, pdir, drive)]
    return head + [str(TRAIN), *train_argv(cmd, pdir, drive)]


def ledger_template(run, item, process_id, probe_info, commit, manifest_sha, code_sha, session, units_before):
    """The ledger's fields at a run's start (exp04 todo1_ledger's 19 required fields, todo1.md "記録")."""
    polar, mu = run["polar"], run["mu"]
    role = run["unit"][len(I.PREFIX):].split("_", 1)[0]
    rec = dict(
        run_id=run["run_id"], protocol_revision=commit, role=role, method=I.method(polar, mu),
        horizon_ot=f"fixed_{run['max_steps']}_steps", global_sequences=run["batch_tokens"] // 1024,
        tokens_per_update=run["batch_tokens"], seed_role="init_and_data_order", seed=run["seed"],
        model_parameters=TC.N_PARAMS, planned_tokens=run["max_steps"] * run["batch_tokens"],
        gpu_model=probe_info.get("gpu_name"), gpu_count=1,
        estimated_gpu_hours=round(I.row_minutes(item) / 60, 4),
        hard_gpu_hour_cap="none per run: todo1.md caps stage 1 at 30 units (start's cost check)",
        data_manifest_hash=manifest_sha, optimizer_config_hash=None, lr_schedule_hash=code_sha,
        experiment=I.EXPERIMENT,
        unit=run["unit"], attempt=run["attempt"], retry_of=run.get("retry_of"), item=item, line=I.line_of(polar, mu),
        polar=polar, mu=mu, batch_tokens=run["batch_tokens"], lr_ref=run["lr_ref"], aux_mult=run["aux_mult"],
        warmup_steps=run["warmup_steps"], microbatch_seqs=run["microbatch_seqs"], max_steps=run["max_steps"],
        gpu_kind=probe_info.get("gpu_kind"), probe=probe_info, session_id=session["session_id"],
        units_before=units_before, test_mode=C.test_mode(), code_file=TC.CODE_REL, code_sha256=code_sha,
        wandb_status="not_attempted", wandb_url=None)
    return rec


def start(args):
    drive = Path(args.drive) if args.drive else TC.default_drive()
    TC.require_drive()
    if not C.test_mode() and TC.REPO.resolve() != TC.colab_repo().resolve():
        raise C.ToolError(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    if not C.test_mode() and TC.repo_problems():
        raise C.ToolError("; ".join(TC.repo_problems()))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo1 process still runs here: {here} (watch it, or stop it)")
    sess = session_add(drive, "units", args.units_now, source=f"start {args.item or ''} {args.drop or ''}".strip())
    if args.drop:
        entry = record_drop(drive, args.drop, sess)
        print(f"dropped {entry['name']} ({entry['unit']}) at {entry['at']}; recorded in drops.jsonl and session "
              f"{sess['session_id']} (the estimate is not lowered by a drop)")
    st = unit_statuses(drive)
    used, total, rows = cost_report(drive, st)
    print("\n".join(cost_lines(used, total, rows, drive)))
    if total > I.UNITS_CAP:
        return 3, None
    if not args.item:
        return 0, None
    problems = ask_problems(drive, st)
    if problems:
        raise C.Refused("stage 1 stops for a talk (todo1.md 止める規則とやり直し): " + "; ".join(problems))
    info = probe()
    if info["failures"]:
        raise C.Refused("probe: " + "; ".join(info["failures"]))
    if info["gpu_kind"] != I.ITEM_GPU[args.item]:
        raise C.Refused(f"{args.item} runs on the {I.ITEM_GPU[args.item]}, this GPU is {info['gpu_name']}")
    bad = setup_problems(drive)
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    cmds = plan_item(args.item, drive, data_dir=TC.data_dir(), reserved=TC.reserved_json_local(), st=st)
    if not cmds:
        print(f"nothing to start: {args.item} is done")
        return 0, None
    return 0, launch(args.item, cmds, drive, info, sess, args.units_now)


def launch(item, cmds, drive, info, sess, units_before):
    pid = C.compact()
    pdir = C.supervisor_root() / f"process_{pid}"
    pdir.mkdir(parents=True)
    commit = TC.commit()
    manifest = TC.data_root() / "manifest.json"
    manifest_sha = C.sha256_file(manifest) if manifest.exists() else None
    code_sha = C.sha256_file(TRAIN)
    first = cmds[0]["runs"][0]["run_id"]
    ledgers = {}
    for k, cmd in enumerate(cmds):
        cmd["index"] = k
        runs = []
        for r in cmd["runs"]:
            run = {key: r[key] for key in r if key not in ("unit", "attempt", "retry_of", "resume")}
            runs.append(run)
            led = ledger_template(r, item, pid, info, commit, manifest_sha, code_sha, sess, units_before)
            ledgers[r["run_id"]] = led
        C.write_checked(pdir / f"runs_{k}.json", json.dumps(runs, indent=1) + "\n")
        for r, run in zip(cmd["runs"], runs):
            ledgers[r["run_id"]]["optimizer_config_hash"] = settings_sha256(run)
        if any(r.get("resume") for r in cmd["runs"]):  # resume2: its one run, from the mirror's state
            cmd["resume_from"] = str(Path(drive) / cmd["runs"][0]["run_id"] / "resume" / "state.pt")
        cmd["run_ids"] = [r["run_id"] for r in cmd["runs"]]
    torchrun = info.get("torchrun") or "torchrun"
    for cmd in cmds:
        cmd["command"] = command_line_of(cmd, pdir, drive, torchrun)
        cmd.pop("runs")
    spec = dict(process_id=pid, item=item, status="starting", created_at=C.iso(), runtime_id=C.runtime_id(),
                boot_id=C.boot_id(), session_id=sess["session_id"], commit=commit, test_mode=C.test_mode(),
                drive=str(drive), runs_root=str(C.runs_root()), drive_process_dir=str(
                    Path(drive) / first / "supervisor" / f"process_{pid}"), commands=cmds, chain=item == "mbfit",
                ledgers=ledgers, heartbeats=[])
    C.write_checked(pdir / "process.json", C.json_text(spec))
    sess.setdefault("items", []).append(dict(item=item, process_id=pid, at=C.iso(), run_ids=[
        r for c in cmds for r in c["run_ids"]]))
    TC.save_session(drive, sess)
    C.write_checked(TC.current_file(), pid + "\n")
    out = open(pdir / "supervisor.log", "ab")
    sup = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "supervise", "--process", pid],
                           cwd=pdir, env=TC.child_env(), stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, start_new_session=True)
    out.close()
    started = pdir / "started.json"
    deadline = time.monotonic() + TC.tv("START_WAIT_S")
    while time.monotonic() < deadline and not started.exists() and sup.poll() is None:
        time.sleep(0.1)
    if not started.exists():
        if sup.poll() is None:
            TC.stop_tree(sup.pid, reap=sup.poll)
        raise C.ToolError(f"the supervisor did not start torchrun ({pdir / 'supervisor.log'}); process {pid}")
    print(f"process: {pid} ({item})")
    for cmd in cmds:
        print(f"runs: {', '.join(cmd['run_ids'])}")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return pid


def settings_sha256(run):
    """train_exp07.run_settings_sha256 without torch (json.dumps with sorted keys); the runs here have every key of
    validate_run already, so it is the value train_exp07 writes into config.json (test 8 checks it, and the ledger's
    close compares it with config.json's)."""
    return C.sha256_bytes(json.dumps(run, sort_keys=True).encode())


# ----------------------------------------------------------------------------- supervisor

class Sampler(threading.Thread):
    """nvidia-smi every SMI_S seconds; each row led by its UTC time (the answer of 2026-12-22), appended and fsynced."""

    def __init__(self, path, interval):
        super().__init__(daemon=True)
        self.path, self.interval = Path(path), interval
        self.halt = threading.Event()
        self.failures = 0

    def run(self):
        if not self.path.exists():
            with open(self.path, "a") as f:
                f.write(SMI_HEADER + "\n")
        t0, k = time.monotonic(), 0
        while not self.halt.is_set():
            try:
                res = subprocess.run([nvidia_smi(), "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                                     check=False)
                if res.returncode != 0:
                    raise OSError(f"exit {res.returncode}")
                stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
                with open(self.path, "a") as f:
                    for line in res.stdout.splitlines():
                        if line.strip():
                            f.write(f"{stamp.replace('+00:00', 'Z')},{line.strip()}\n")
                    f.flush()
                    os.fsync(f.fileno())
            except (OSError, subprocess.TimeoutExpired) as e:
                self.failures += 1
                print(f"{C.iso()} nvidia-smi failed: {e}", flush=True)
            k += 1
            self.halt.wait(max(0.0, t0 + k * self.interval - time.monotonic()))

    def stop(self):
        self.halt.set()
        self.join(timeout=30)


class Syncer(threading.Thread):
    """Copies the supervisor's local files to Drive on request or every HEARTBEAT_S: each dirty run's ledger to
    <run_id>/supervisor/ledger.json and the process folder's own files to the Drive process folder. One copy at a time,
    given up after the Drive time limit; failures are counted, never raised (exp04's DriveSync)."""

    def __init__(self, sup):
        super().__init__(daemon=True)
        self.sup = sup
        self.wake, self.halt = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.dirty = set()
        self.failures, self.errors = 0, []

    def request(self, rid=None):
        with self.lock:
            if rid is not None:
                self.dirty.add(rid)
        self.wake.set()

    def once(self):
        with self.lock:
            todo, self.dirty = sorted(self.dirty), set()
        failed = []
        for rid in todo:
            try:
                TC.drive_write(TC.ledger_path(self.sup.drive, rid), self.sup.local_ledger(rid).read_text())
            except Exception as e:  # noqa: BLE001 - kept for the next copy
                failed.append(f"{rid}: {type(e).__name__}: {e}")
                with self.lock:
                    self.dirty.add(rid)
        try:
            TC.copy_folder(self.sup.pdir, self.sup.drive_pdir)
        except Exception as e:  # noqa: BLE001
            failed.append(f"process files: {type(e).__name__}: {e}")
        if failed:
            raise C.ToolError("; ".join(failed))

    def run(self):
        while not self.halt.is_set():
            self.wake.wait(TC.tv("HEARTBEAT_S"))
            self.wake.clear()
            if self.halt.is_set():
                break
            try:
                self.once()
            except Exception as e:  # noqa: BLE001 - counted
                self.failures += 1
                self.errors = (self.errors + [f"{C.iso()} {type(e).__name__}: {e}"])[-20:]

    def stop(self):
        self.halt.set()
        self.wake.set()
        self.join(timeout=TC.tv("DRIVE_TIMEOUT_S") * 2)


class Supervisor:
    def __init__(self, process_id):
        self.pdir = C.supervisor_root() / f"process_{process_id}"
        self.spec = C.read_json(self.pdir / "process.json")
        self.drive = Path(self.spec["drive"])
        self.drive_pdir = Path(self.spec["drive_process_dir"])
        self.runs_root = Path(self.spec["runs_root"])
        self.open, self.closed = {}, set()  # rid -> ledger dict
        self.proc, self.stop_kind, self.signals = None, None, []

    def live_pid(self):
        return self.proc.pid if self.proc is not None and self.proc.poll() is None else None

    def local_ledger(self, rid):
        return C.supervisor_root() / rid / "ledger.json"

    def save_spec(self):
        C.write_checked(self.pdir / "process.json", C.json_text(self.spec))

    def write_ledger(self, rid, led):
        path = self.local_ledger(rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        C.write_checked(path, C.json_text(led))

    def open_ledger(self, rid, index):
        tpl = self.spec["ledgers"][rid]
        old = TC.read_ledger(self.drive, rid)
        seg = dict(process_id=self.spec["process_id"], item=self.spec["item"], index=index,
                   drive_process_dir=str(self.drive_pdir), session_id=self.spec["session_id"],
                   runtime_id=C.runtime_id(), boot_id=C.boot_id(), opened_at=C.iso(), opened_epoch=time.time())
        if old is not None:  # resume2: r's ledger, closed as killed_for_test3 by resume1's supervisor
            if old.get("status") != I.KILLED:
                raise C.ToolError(f"{rid}: its ledger is {old.get('status')}, not {I.KILLED}")
            led = dict(old, status="running", status_note=None, runtime_id=C.runtime_id(), boot_id=C.boot_id(),
                       supervisor_pid=os.getpid(), torchrun_pid=self.live_pid())
            led["segments"] = list(old.get("segments", [])) + [seg]
            TC.check_required(led, old)
        else:
            now = time.time()
            led = dict(tpl, status="running", status_note=None, start_time=C.iso(), start_epoch=now,
                       runtime_id=C.runtime_id(), boot_id=C.boot_id(), supervisor_pid=os.getpid(),
                       torchrun_pid=self.live_pid(), heartbeats=[], stop_requests_accepted=[],
                       stop_requests_ignored=[], segments=[seg],
                       process=dict(id=self.spec["process_id"], files=str(self.drive_pdir), index=index,
                                    run_ids=[r for c in self.spec["commands"] for r in c["run_ids"]]))
            TC.check_required(led)
        self.open[rid] = led
        self.write_ledger(rid, led)
        TC.drive_write(TC.ledger_path(self.drive, rid), C.json_text(led))  # the start is on Drive before training
        return led

    def close_ledger(self, rid, status, note, **extra):
        led = self.open.pop(rid)
        start = dict(led)
        now = time.time()
        led.update(status=status, status_note=note, end_time=C.iso(), end_epoch=now, **extra)
        led["segments"][-1].update(closed_at=C.iso(), closed_epoch=now, status=status)
        TC.check_required(led, start)
        self.closed.add(rid)
        self.write_ledger(rid, led)
        self.sync.request(rid)
        print(f"{C.iso()} {rid}: {status}" + (f" ({note})" if note else ""), flush=True)

    def end_record(self, rid):
        for root in (self.runs_root, TC.killed_root()):
            p = root / rid / "end.json"
            if p.exists():
                return C.read_json(p)
        return None

    def heartbeat(self):
        beat = dict(at=C.iso(), epoch=time.time(), runtime_id=C.runtime_id(), drive_failures=self.sync.failures)
        self.spec["heartbeats"] = (self.spec["heartbeats"] + [beat])[-50:]
        self.save_spec()
        for rid, led in self.open.items():
            led["heartbeats"].append(beat)
            self.write_ledger(rid, led)
            self.sync.request(rid)
        self.sync.request()

    def stop_requests(self, training):
        for rid in list(self.open):
            req = C.supervisor_root() / rid / "stop_request.json"
            if not req.exists():
                continue
            led = self.open[rid]
            try:
                data = C.read_json(req)
            except (OSError, ValueError) as e:
                data = dict(unreadable=str(e))
            k = len(led["stop_requests_accepted"]) + len(led["stop_requests_ignored"]) + 1
            os.replace(req, req.with_name(f"stop_request_{k}.json"))
            entry = dict(request=data, seen_at=C.iso(), seen_epoch=time.time())
            if training and self.stop_kind is None:
                led["stop_requests_accepted"].append(entry)
                self.stop_kind = "user"
                self.write_ledger(rid, led)
                self.sync.request(rid)
                print(f"{C.iso()} stop requested for {rid}: stopping the process", flush=True)
                self.spec["stop_tree"] = TC.stop_tree(self.proc.pid, reap=self.proc.poll)
            else:
                led["stop_requests_ignored"].append(entry)
                self.write_ledger(rid, led)

    def watch_runs(self, cmd):
        for i, rid in enumerate(cmd["run_ids"]):
            if rid in self.closed:
                continue
            local = self.runs_root / rid
            if rid not in self.open and (local / "config.json").exists():
                self.open_ledger(rid, i)  # a run that started and ended between two looks is opened, then closed
            if rid in self.open and "config_settings_sha256" not in self.open[rid] and (local / "config.json").exists():
                # as soon as the training has written it, so that a run killed later carries it too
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
                                                "final_params_sha256", "ended_at", "wall_s")}
                self.close_ledger(rid, end["status"], None, end=keep)

    def run_command(self, cmd):
        env = TC.child_env()
        cache = self.pdir / f"cache_{cmd['index']}"
        env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
        for sub in ("inductor", "triton"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        first = cmd["run_ids"][0]
        if first not in self.open and first not in self.closed:
            self.open_ledger(first, 0)  # on Drive before torchrun starts
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(self.pdir / f"torchrun_{cmd['index']}.out", "ab") as out:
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

    def after_command(self, cmd):
        """The runs of the command still open after its process ended, and the complete local mirror logs."""
        for rid in list(self.open):
            local = self.runs_root / rid
            marker = self.pdir / "kill_r.json"
            if cmd["entry"] == "resume1" and rid.startswith(I.unit_name("resume", 3, I.B_SMALL, 1, "a100", "r")) \
                    and marker.exists() and not (local / "end.json").exists():
                dest = TC.killed_root() / rid
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    raise C.ToolError(f"{dest} exists")
                shutil.move(str(local), str(dest))
                self.close_ledger(rid, I.KILLED, "todo1.md test 3: stopped after step 109 once step 108's resume "
                                  f"state was on Drive; the local folder moved to {dest}",
                                  kill=C.read_json(marker), exit_code=cmd["exit_code"])
            elif self.stop_kind == "user":
                self.close_ledger(rid, "stopped_by_user", "a stop request was accepted", exit_code=cmd["exit_code"])
            elif self.stop_kind == "external":
                self.close_ledger(rid, "tool_error", "the supervisor was stopped from outside",
                                  exit_code=cmd["exit_code"])
            else:
                self.close_ledger(rid, "tool_error", f"the process ended (exit code {cmd['exit_code']}) without the "
                                  "run's end.json", exit_code=cmd["exit_code"])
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

    def mbfit_phase(self, rid):
        """oom in a val (no row at step 0, or every step done and no row at the last) or in training."""
        end = self.end_record(rid) or {}
        rows = C.read_jsonl(self.runs_root / rid / "val.jsonl")
        steps = {r["step"] for r in rows}
        if 0 not in steps:
            return "val"
        if end.get("steps") == I.MBFIT_STEPS and I.MBFIT_STEPS not in steps:
            return "val"
        return "train"

    def run(self):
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
                if not self.spec["chain"]:
                    continue
                rid = cmd["run_ids"][0]
                end = self.end_record(rid) or {}
                if end.get("status") == "oom":
                    phase = self.mbfit_phase(rid)
                    led = C.read_json(self.local_ledger(rid))
                    led["mbfit_oom_phase"] = phase
                    self.write_ledger(rid, led)
                    self.sync.request(rid)
                    if phase == "train":
                        continue
                break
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
            for rid in list(self.spec["ledgers"]):
                if self.local_ledger(rid).exists():
                    self.sync.dirty.add(rid)
            try:
                self.sync.once()
            except Exception as e:  # noqa: BLE001
                print(f"{C.iso()} the last copy to Drive failed: {e}; `todo1_run.py watch` copies it again",
                      flush=True)
        return 0


def repush(drive):
    """Local supervisor ledgers that differ from Drive's (a last copy that failed) are written again."""
    root = C.supervisor_root()
    for p in sorted(root.glob("*/ledger.json")) if root.is_dir() else []:
        led = C.read_json(p)
        if led.get("status") == "running":
            continue
        dst = TC.ledger_path(drive, led["run_id"])
        if not dst.exists() or dst.read_bytes() != p.read_bytes():
            TC.drive_write(dst, p.read_text())
            print(f"copied again: {dst}")


# ----------------------------------------------------------------------------- watch, stop, classify

def last_step_line(path):
    if not path.exists():
        return None
    step = None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("step:"):
            try:
                step = line.split()[0][5:]
            except IndexError:
                pass
    return step


def watch_line(pid):
    pdir = C.supervisor_root() / f"process_{pid}"
    spec = C.read_json(pdir / "process.json")
    parts = []
    for cmd in spec["commands"]:
        for rid in cmd["run_ids"]:
            p = C.supervisor_root() / rid / "ledger.json"
            st = C.read_json(p)["status"] if p.exists() else "waiting"
            parts.append(f"{rid[len(I.PREFIX):]} {st}")
        if "torchrun_pid" in cmd and "exit_code" not in cmd:
            out = pdir / "torchrun_{}.out".format(cmd["index"])
            parts.append(f"train step {last_step_line(out) or '-'}")
    alive = C.alive_here(spec.get("supervisor_pid"), "todo1_run")
    line = (f"{time.strftime('%H:%M:%S')} {spec['item']} process {pid}: {spec['status']}, supervisor "
            f"{'alive' if alive else 'gone'}; " + "; ".join(parts))
    return line, spec["status"] == "ended" and not alive


def watch(pid, drive):
    if pid is None:
        if not TC.current_file().exists():
            raise C.ToolError("no process was started in this runtime")
        pid = TC.current_file().read_text().strip()
    while True:
        line, done = watch_line(pid)
        print(line, flush=True)
        if done:
            if TC.drive_mounted():
                repush(drive)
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
          "stage 1 stops for a talk")
    return 0


def classify(rid, drive, now=None):
    path = TC.ledger_path(drive, rid)
    if not path.exists():
        raise C.ToolError(f"{path} does not exist")
    led = C.read_json(path)
    if led.get("status") != "running":
        raise C.ToolError(f"{rid} has status {led.get('status')}, not running; it is not changed")
    start = dict(led)
    end = Path(drive) / rid / "end.json"
    if end.exists():
        status = C.read_json(end)["status"]
        evidence = dict(rule="the mirror holds the run's end.json")
    else:
        status, evidence = C.classify_ledger(led, now=time.time() if now is None else now,
                                             current_runtime=C.runtime_id(), alive=C.alive_here)
    led.update(status=status, status_note=f"classified: {evidence['rule']}", classify_evidence=evidence,
               classified_at=C.iso(), classified_by_runtime_id=C.runtime_id(), classified_by_boot_id=C.boot_id())
    TC.check_required(led, start)
    TC.drive_write(path, C.json_text(led))
    return status


# ----------------------------------------------------------------------------- ns5gpu, drive, drivecheck

def ns5gpu(part, drive):
    TC.require_drive()
    if part == "random":
        folder, k = TC.new_record_folder(drive, "ns5gpu")
        rec = dict(record_id=folder.name, role="ns5gpu", attempt=k, experiment=I.EXPERIMENT, parts={},
                   runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(), test_mode=C.test_mode())
        dump = None
    else:
        folders = TC.record_folders(drive, "ns5gpu")
        recs = [(f, C.read_json(f / "record.json")) for f in folders]
        open_ = [(f, r) for f, r in recs if "real" not in r.get("parts", {})]
        if open_:
            folder, rec = open_[-1]
        else:
            folder, k = TC.new_record_folder(drive, "ns5gpu")
            rec = dict(record_id=folder.name, role="ns5gpu", attempt=k, experiment=I.EXPERIMENT, parts={},
                       runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(), test_mode=C.test_mode())
        dump = real_dump(drive)
    info = probe()
    part_rec = dict(status="running", started_at=C.iso(), probe=info, dump=dump)
    rec["parts"][part] = part_rec
    rec["status"] = "complete" if all(p.get("status") == "complete" for p in rec["parts"].values()) else "running"
    TC.drive_write(folder / "record.json", C.json_text(rec))
    out_json = C.tmp_dir() / f"ns5gpu_{part}_{C.compact()}.json"
    cmd = [sys.executable, "-u", str(GPUTESTS), "ns5", "--part", part, "--out", str(out_json)]
    if dump is not None:
        cmd += ["--dump", dump["path"]]
    res = subprocess.run(cmd, capture_output=True, text=True, env=TC.child_env(), check=False)
    part_rec.update(exit_code=res.returncode, output=(res.stdout + res.stderr)[-3000:], ended_at=C.iso())
    if out_json.exists():
        part_rec["result"] = C.read_json(out_json)
        part_rec["passed"] = part_rec["result"]["passed"]
        part_rec["status"] = "complete"
    else:
        part_rec["status"] = "failed"
    rec["status"] = "complete" if all(p.get("status") == "complete" for p in rec["parts"].values()) else "partial"
    TC.drive_write(folder / "record.json", C.json_text(rec))
    print(f"ns5gpu {part}: {part_rec['status']}, passed {part_rec.get('passed')}; record {folder}")
    return 0 if part_rec.get("passed") else 1


def gpucheck_rels():
    return dict(dump=f"dump_step{I.DUMP_STEP}.pt", ckpt_prev=f"ckpt/step{I.DUMP_STEP - 1:07d}.pt",
                ckpt_last=f"ckpt/step{I.GPUCHECK_STEPS:07d}.pt", config="config.json")


def gpucheck_files(drive, want=GPUCHECK_KEYS):
    """The part 4 request, sec. 3.1: gpucheck seed 1 (A100)'s dump_step109.pt, ckpt/step0000108.pt,
    ckpt/step0000200.pt and config.json (want: which of them), local or on Drive, after its last attempt is found
    complete. Each file's SHA-256 is the last ok row of the run's copies (mirror_ok_rows); a checkpoint's is also its
    last ckpt_index.jsonl row in the folder it was found in. Returns dict(unit, run_id, files={key: dict(rel, path,
    sha256, mirror_row[, index_row])})."""
    unit = I.unit_name("gpucheck", 3, I.B_BIG, 1, "a100")
    status, att, rid, _ = TC.unit_state(drive, unit)
    if status != "complete":
        raise C.Refused(f"{unit}: its last attempt is {status}, not complete")
    ok = mirror_ok_rows(drive, rid)
    rels = gpucheck_rels()
    out = dict(unit=unit, run_id=rid, files={})
    for key in want:
        rel = rels[key]
        row = ok.get(rel)
        if row is None:
            raise C.Refused(f"{rid}: no ok copy of {rel} in its mirror logs")
        for base in (C.runs_root() / rid, Path(drive) / rid):
            path = base / rel
            if not path.exists():
                continue
            sha = C.sha256_file(path)
            if sha != row["sha256"]:
                raise C.Refused(f"{path}: SHA-256 {sha}, mirror_log has {row['sha256']}")
            entry = dict(rel=rel, path=str(path), sha256=sha, mirror_row=row)
            if key.startswith("ckpt"):
                rows = [r for r in C.read_jsonl(base / "ckpt_index.jsonl") if r.get("file") == rel]
                if not rows:
                    raise C.Refused(f"{base / 'ckpt_index.jsonl'} has no row of {rel}")
                if rows[-1]["sha256"] != sha:
                    raise C.Refused(f"{path}: SHA-256 {sha}, ckpt_index.jsonl has {rows[-1]['sha256']}")
                entry["index_row"] = rows[-1]
            out["files"][key] = entry
            break
        else:
            raise C.Refused(f"{rid}: {rel} is neither local nor on Drive")
    return out


def real_dump(drive):
    """ns5gpu real's dump (gpucheck_files' dump, in the form ns5gpu has recorded since part 3)."""
    got = gpucheck_files(drive, ("dump",))
    f = got["files"]["dump"]
    return dict(path=f["path"], sha256=f["sha256"], run_id=got["run_id"], mirror_row=f["mirror_row"])


def torch_python():
    """The Python of momtest's and esttime's torch processes: this one. In test mode EXP07_TORCH_PYTHON may name a
    wrapper that runs them on the CPU at small sizes."""
    if C.test_mode() and os.environ.get("EXP07_TORCH_PYTHON"):
        return os.environ["EXP07_TORCH_PYTHON"]
    return sys.executable


def probe_size():
    """(N, seq_len) of probe_seqs.json: figb_probe's 8,192 and 1,024; in test mode EXP07_TEST_PROBE_N and
    EXP07_TEST_PROBE_SEQ_LEN may make them small."""
    n, seq = FP.PROBE_N, FP.SEQ_LEN
    if C.test_mode():
        n = int(os.environ.get("EXP07_TEST_PROBE_N", n))
        seq = int(os.environ.get("EXP07_TEST_PROBE_SEQ_LEN", seq))
    return n, seq


def item_prechecks(drive, units_now, source, show_cost=True):
    """The part 4 request, sec. 3.2: start's checks before momtest and esttime, in start's order. Returns (session,
    probe) or None when the cost is over the cap (start's lines are then shown and nothing starts); show_cost=False
    shows them only then (esttime's screen keeps to its four lines)."""
    TC.require_drive()
    if not C.test_mode() and TC.REPO.resolve() != TC.colab_repo().resolve():
        raise C.ToolError(f"the tools run from {TC.REPO}, not {TC.colab_repo()}")
    if not C.test_mode() and TC.repo_problems():
        raise C.ToolError("; ".join(TC.repo_problems()))
    here = processes_here()
    if here:
        raise C.Refused(f"a todo1 process still runs here: {here} (watch it, or stop it)")
    sess = session_add(drive, "units", units_now, source=source)
    st = unit_statuses(drive)
    used, total, rows = cost_report(drive, st)
    if show_cost or total > I.UNITS_CAP:
        print("\n".join(cost_lines(used, total, rows, drive)))
    if total > I.UNITS_CAP:
        return None
    problems = ask_problems(drive, st)
    if problems:
        raise C.Refused("stage 1 stops for a talk (todo1.md 止める規則とやり直し): " + "; ".join(problems))
    info = probe()
    if info["failures"]:
        raise C.Refused("probe: " + "; ".join(info["failures"]))
    if info["gpu_kind"] != "a100":
        raise C.Refused(f"{source} runs on an A100, this GPU is {info['gpu_name']}")
    bad = setup_problems(drive)
    if bad:
        raise C.Refused("setup: " + "; ".join(bad))
    return sess, info


def momtest(drive, units_now):
    """Test 2 (the part 4 request, sec. 3.2) in a torch process; its record exp07-todo1-momtest_a<k>."""
    pre = item_prechecks(drive, units_now, "momtest")
    if pre is None:
        return 3
    sess, info = pre
    files = gpucheck_files(drive, ("config", "ckpt_prev", "dump"))
    folder, k = TC.new_record_folder(drive, "momtest")
    rec = dict(record_id=folder.name, role="momtest", attempt=k, experiment=I.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(),
               test_mode=C.test_mode(), session_id=sess["session_id"], probe=info,
               inputs={key: dict(run_id=files["run_id"], file=f["rel"], sha256=f["sha256"])
                       for key, f in files["files"].items()})
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    out_json = C.tmp_dir() / f"momtest_{C.compact()}.json"
    f = files["files"]
    cmd = [torch_python(), "-u", str(GPUTESTS), "momtest", "--config", f["config"]["path"], "--ckpt",
           f["ckpt_prev"]["path"], "--dump", f["dump"]["path"], "--data", str(TC.data_dir()), "--reserved",
           str(TC.reserved_json_local()), "--step", str(I.DUMP_STEP), "--out", str(out_json)]
    res = subprocess.run(cmd, capture_output=True, text=True, env=TC.child_env(), check=False)
    rec.update(exit_code=res.returncode, output=(res.stdout + res.stderr)[-3000:], ended_at=C.iso())
    if out_json.exists():
        rec["result"] = C.read_json(out_json)
        rec["passed"] = rec["result"]["passed"]
        rec["status"] = "complete"
    else:
        rec.update(passed=False, status="failed")
    TC.drive_write(folder / "record.json", C.json_text(rec))
    r = rec.get("result") or {}
    print(f"momtest: {rec['status']}, passed {rec['passed']}; record {folder}")
    if r:
        a, b, c = r["a"], r["b"], r["c"]
        print(f"(a) e_a {a['e_a']:.3e}, e11 {a['e11']:.3e}: {'passed' if a['passed'] else 'failed'}")
        print(f"(b) M {b['rel_M']:.3e}, C {b['rel_C']:.3e}: {'passed' if b['passed'] else 'failed'}")
        print(f"(c) step {I.DUMP_STEP + 1} {c['e_c']:.3e}: {'passed' if c['passed'] else 'failed'}")
        print("(d) " + ", ".join(f"b_mb {bm} {v:.3e}" for bm, v in r["d"].items()))
        print(f"(e) params bit-equal {r['e']['params_equal']}, momentum bit-equal {r['e']['momentum_equal']}")
    return 0 if rec["passed"] else 1


def probe_seqs_file():
    """probe_seqs.json (the part 4 request, sec. 3.3): made by figb_probe's rule from the reserved file; written to
    Drive when Drive has none, else the bytes made here must be Drive's (ToolError otherwise, as reserved_files.json);
    then written locally. Returns the local path."""
    n, seq = probe_size()
    text = FP.record_text(FP.make_record(TC.reserved_dir(), TC.reserved_json_local(), n=n, seq_len=seq))
    local, shared = TC.data_root() / "probe_seqs.json", TC.data_drive() / "probe_seqs.json"
    if shared.exists():
        if shared.read_text() != text:
            raise C.ToolError(f"{shared} differs from the probe_seqs.json rebuilt in this runtime")
    else:
        TC.drive_write(shared, text, create=True)
    C.write_checked(local, text)
    return local


def esttime_lines(probe_mbs, rec):
    t = rec.get("time") or {}
    mem = t.get("gpu_memory") or {}

    def sec(x):
        return "-" if x is None else f"{x:.3f}"
    return [f"esttime p{probe_mbs}: {rec['status']}", f"seconds_total: {sec(t.get('seconds_total'))}",
            f"seconds_first_microbatch: {sec((t.get('stages') or {}).get('first_microbatch'))}",
            f"max_gpu_memory_allocated_bytes: {mem.get('max_allocated', '-')}"]


def esttime(drive, probe_mbs, units_now):
    """測ること 7 (the part 4 request, sec. 3.3): figb_estimate.py time in a child process; record
    exp07-todo1-esttime_p<probe_mbs>_a<k> with the keys of ESTTIME_KEYS only."""
    pre = item_prechecks(drive, units_now, f"esttime p{probe_mbs}", show_cost=False)
    if pre is None:
        return 3
    sess, info = pre
    files = gpucheck_files(drive, ("ckpt_last",))
    ck = files["files"]["ckpt_last"]
    gpu = f"p{probe_mbs}"
    folder, k = TC.new_record_folder(drive, "esttime", gpu)
    rec = dict.fromkeys(ESTTIME_KEYS)
    rec.update(record_id=folder.name, role="esttime", gpu=gpu, attempt=k, experiment=I.EXPERIMENT, status="running",
               started_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(), commit=TC.commit(),
               test_mode=C.test_mode(), session_id=sess["session_id"], probe_mbs=probe_mbs, probe=info,
               ckpt=dict(run_id=files["run_id"], file=ck["rel"]), ckpt_sha256=ck["sha256"])
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    try:
        local = probe_seqs_file()
        rec["probe_seqs_sha256"] = C.sha256_file(local)
        _, name, sha = FP.checked_file(TC.reserved_dir(), TC.reserved_json_local())
        rec.update(reserved_file=name, reserved_file_sha256=sha)
        out_json = C.tmp_dir() / f"esttime_{gpu}_{C.compact()}.json"
        cmd = [torch_python(), "-u", str(FIGB), "time", "--ckpt", ck["path"], "--probe-seqs", str(local),
               "--reserved-dir", str(TC.reserved_dir()), "--reserved-json", str(TC.reserved_json_local()),
               "--probe-mbs", str(probe_mbs), "--out-record", str(out_json)]
        # the child's screen is not kept: only its record's fixed keys reach this record
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=TC.child_env(),
                             check=False)
        rec["exit_code"] = res.returncode
        child = C.read_json(out_json) if out_json.exists() else None
        if child is None:
            rec.update(status="failed", exception_type="no_record",
                       exception_text=f"figb_estimate.py time wrote no record (exit code {res.returncode})",
                       exception_where=None)
        else:
            rec["time"] = {key: child.get(key) for key in ESTTIME_TIME_KEYS}
            rec.update(exception_type=child.get("exception_type"), exception_text=child.get("exception_text"),
                       exception_where=child.get("exception_where"),
                       status="complete" if child.get("status") == "complete" and res.returncode == 0 else "failed")
            out_json.unlink()
    except C.ToolError as e:
        rec.update(status="tool_error", exception_type=type(e).__name__, exception_text=str(e), exception_where=None)
    except (OSError, ValueError) as e:  # FP.ProbeError is a ValueError
        rec.update(status="failed", exception_type=type(e).__name__, exception_text=str(e), exception_where=None)
    rec["ended_at"] = C.iso()
    TC.drive_write(folder / "record.json", C.json_text({key: rec[key] for key in ESTTIME_KEYS}))
    print("\n".join(esttime_lines(probe_mbs, rec)))
    return 0 if rec["status"] == "complete" else 1


def drive_record(drive, gpu):
    """The drivecheck record of this GPU kind made in this runtime, or a new one."""
    for folder in reversed(TC.record_folders(drive, "drivecheck", gpu)):
        rec = C.read_json(folder / "record.json")
        if rec.get("runtime_id") == C.runtime_id():
            return folder, rec
    folder, k = TC.new_record_folder(drive, "drivecheck", gpu)
    return folder, dict(record_id=folder.name, role="drivecheck", gpu=gpu, attempt=k, experiment=I.EXPERIMENT,
                        runtime_id=C.runtime_id(), boot_id=C.boot_id(), test_mode=C.test_mode(), parts={},
                        drive_usage=[], status="running")


def this_gpu():
    return C.gpu_kind(gpu_state().get("gpu_name"))


DRIVE_AUTH_HINT = ("0-2b（`from google.colab import auth; auth.authenticate_user()`）をこのランタイムで、0-2のmountと"
                   "同じアカウントで実行してから、もう一度")
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"


def drive_api_folder(svc, parent, name):
    """The id of a folder named name directly in parent ("root": My Drive), not in the trash, or None."""
    q = f"'{parent}' in parents and name = '{name}' and mimeType = '{DRIVE_FOLDER_MIME}' and trashed = false"
    files = svc.files().list(q=q, fields="files(id)", pageSize=10).execute().get("files", [])
    return files[0]["id"] if files else None


def drive_usage(when, drive):
    """todo1.md 測ること 9: Drive's storageQuota and the trashed state.pt and *.tmp under MyDrive/optim-cbs/exp07/
    (read only). Colab only.

    The Google account is allowed in the notebook's kernel (cell 0-2b, auth.authenticate_user()), not here: that call
    works only inside the IPython kernel, and in this tool's process (run by `!python`) it failed with AttributeError
    in stage 1's attempt 1 (todo1.md revision 4). On 2026-12-23, on a CPU runtime, a child process read Drive's
    about.get(fields="storageQuota") and files.list(q="trashed = true") with build("drive", "v3",
    cache_discovery=False) after the kernel had run auth.authenticate_user() (only the warning "httplib2 transport
    does not support per-request timeout" was shown). So build or about.get failing here means the kernel has not
    allowed it (ToolError naming 0-2b), and the API's Drive must hold MyDrive/optim-cbs/exp07 (not in the trash), so
    that the usage is that of the account whose Drive 0-2 mounted (ToolError otherwise). Neither writes a record, and
    no value naming the account is recorded."""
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
        raise C.ToolError("Drive APIのアカウントにMyDrive/optim-cbs/exp07がない。"
                          "0-2のmountと同じアカウントで0-2bを実行する")
    parents = {}

    def path_of(fid):
        names = []
        while fid:
            if fid not in parents:
                meta = svc.files().get(fileId=fid, fields="name,parents").execute()
                parents[fid] = (meta.get("name"), (meta.get("parents") or [None])[0])
            name, fid = parents[fid]
            names.append(name)
        return "/".join(reversed(names))
    found, token = [], None
    q = "trashed = true"  # Drive's name contains matches word prefixes only, so the names are checked here
    while True:
        res = svc.files().list(q=q, fields="nextPageToken,files(id,name,size,parents,trashedTime)",
                               pageToken=token, pageSize=1000).execute()
        for f in res.get("files", []):
            if not (f["name"] == "state.pt" or f["name"].endswith(".tmp")):
                continue
            parent = (f.get("parents") or [None])[0]
            where = path_of(parent) if parent else ""
            if "optim-cbs/exp07" in where:
                found.append(dict(name=f["name"], size=int(f.get("size", 0)), folder=where,
                                  trashed_time=f.get("trashedTime")))
        token = res.get("nextPageToken")
        if not token:
            break
    entry = dict(when=when, at=C.iso(), storage_quota=quota, trashed=dict(
        count=len(found), bytes=sum(x["size"] for x in found), files=found))
    gpu = this_gpu() or "unknown"
    folder, rec = drive_record(drive, gpu)
    rec["drive_usage"].append(entry)
    TC.drive_write(folder / "record.json", C.json_text(rec))
    print(f"drive {when}: usage {quota.get('usage')}, in Drive {quota.get('usageInDrive')}, in the trash "
          f"{quota.get('usageInDriveTrash')}; trashed state.pt/*.tmp under exp07: {entry['trashed']['count']} "
          f"({entry['trashed']['bytes']} bytes); record {folder}")
    return 0


def a100_runs(drive):
    return sorted(p.name for p in Path(drive).glob(f"{I.PREFIX}*") if p.is_dir() and I.gpu_of(p.name) == "a100"
                  and I.parse_run_id(p.name) is not None and (p / "supervisor" / "ledger.json").exists())


def a100_boot_ids(drive, runs):
    boots = set()
    for rid in runs:
        led = TC.read_ledger(drive, rid)
        boots.add(led.get("boot_id"))
        boots.update(seg.get("boot_id") for seg in led.get("segments", []))
    for s in TC.sessions(drive):
        if any(I.gpu_of(r) == "a100" for i in s.get("items", []) for r in i.get("run_ids") or []):
            boots.add(s.get("boot_id"))
    for folder in TC.record_folders(drive, "setup", "a100"):
        boots.add(C.read_json(folder / "record.json").get("boot_id"))
    return {b for b in boots if b}


def drivecheck_files(drive, runs):
    """Test 5: every file whose last copy in a run's complete mirror logs is ok, read again from Drive: match,
    mismatch or missing (mirror_log.jsonl itself is left out: its copy never holds its own last rows)."""
    out = []
    for rid in runs:
        for name, row in sorted(mirror_ok_rows(drive, rid).items()):
            if name == "mirror_log.jsonl":
                continue
            path = Path(drive) / rid / name
            if not path.exists():
                out.append(dict(run_id=rid, file=name, result="missing", want=row["sha256"]))
                continue
            sha = C.sha256_file(path)
            out.append(dict(run_id=rid, file=name, result="match" if sha == row["sha256"] else "mismatch",
                            want=row["sha256"], have=sha, size=path.stat().st_size))
    return out


def drivecheck(drive):
    TC.require_drive()
    runs = a100_runs(drive)
    boots = a100_boot_ids(drive, runs)
    here = C.boot_id()
    if here is None or here in boots:
        raise C.Refused(f"this machine's boot id {here!r} is an A100 session's: test 5 runs on another VM")
    t0 = time.time()
    files = drivecheck_files(drive, runs)
    counts = {k: sum(1 for f in files if f["result"] == k) for k in ("match", "mismatch", "missing")}
    gpu = this_gpu() or "unknown"
    folder, rec = drive_record(drive, gpu)
    rec["parts"]["drivecheck"] = dict(status="complete", at=C.iso(), boot_id=here, a100_boot_ids=sorted(boots),
                                      runs=runs, counts=counts, passed=bool(files) and counts["match"] == len(files),
                                      seconds=time.time() - t0, files=files)
    rec["status"] = "complete"
    TC.drive_write(folder / "record.json", C.json_text(rec))
    print(f"drivecheck: {counts} over {len(runs)} runs; passed {rec['parts']['drivecheck']['passed']}; record {folder}")
    return 0 if rec["parts"]["drivecheck"]["passed"] else 1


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
    st.add_argument("--item", choices=I.ITEMS)
    st.add_argument("--units-now", required=True, type=units_arg)
    st.add_argument("--drop", choices=I.DROP_ORDER)
    w = sub.add_parser("watch")
    w.add_argument("--process")
    for name in ("stop", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
    n = sub.add_parser("ns5gpu")
    n.add_argument("--part", required=True, choices=("random", "real"))
    mt = sub.add_parser("momtest")
    mt.add_argument("--units-now", required=True, type=units_arg)
    et = sub.add_parser("esttime")
    et.add_argument("--probe", required=True, type=int, choices=(8, 32))
    et.add_argument("--units-now", required=True, type=units_arg)
    d = sub.add_parser("drive")
    d.add_argument("--when", required=True)
    sub.add_parser("drivecheck")
    sv = sub.add_parser("supervise")
    sv.add_argument("--process", required=True)
    for p in (st, w, sub.choices["stop"], sub.choices["classify"], n, mt, et, d, sub.choices["drivecheck"],
              sub.choices["setup"], sub.choices["probe"]):
        p.add_argument("--drive")
    args = ap.parse_args(argv)
    if args.cmd == "start" and not (args.item or args.drop):
        ap.error("start needs --item, --drop or both")
    return args


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    drive = Path(args.drive) if getattr(args, "drive", None) else TC.default_drive()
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
                      f"{args.units}")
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
                print(f"session {s['session_id']} closed; units {args.units}")
            used = TC.used_so_far(TC.sessions(drive))
            print(f"units used by stage 1 so far: {used} (cap {I.UNITS_CAP})")
            return 0
        if args.cmd == "setup":
            rec = setup(drive)
            print(json.dumps({k: rec.get(k) for k in ("record_id", "status", "gpu", "manifest_sha256",
                                                      "train_tokens", "train_tokens_ok", "reserved_files_sha256",
                                                      "error")}, indent=1))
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
        if args.cmd == "ns5gpu":
            return ns5gpu(args.part, drive)
        if args.cmd == "momtest":
            return momtest(drive, args.units_now)
        if args.cmd == "esttime":
            return esttime(drive, args.probe, args.units_now)
        if args.cmd == "drive":
            TC.require_drive()
            return drive_usage(args.when, drive)
        if args.cmd == "drivecheck":
            return drivecheck(drive)
    except C.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
