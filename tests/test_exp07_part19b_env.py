"""exp07 part 19b (commit 45, the request of 2026-12-27, sec. 8.1): the test environment the part 19b tests share, and
tests 1 (the GPU kind), 2 (the kind's decision) and 3 (sessions). CPU only, no GPU, no network, nothing uploaded.

The tools run as on Colab in EXP07_TEST mode under the test's tmp_path/content: a mounted Drive, a boot id, a fake
nvidia-smi, the probe's information made up in this process, the Drive API's storageQuota replaced by a made-up
reading, and part 18's made-up world (todo5's outputs) under MyDrive/optim-cbs/exp07/. The children todo6_run starts
run through EXP07_TORCH_PYTHON, a wrapper that runs them on the CPU at part 19a's small sizes (the training's GPU name
made up, its clock of --state-every-minutes sped up, nothing compiled), or a made-up child the test names
(EXP07_TEST_FAKE_<TOOL>): the GPU tests, the analysis, a training that ends as told, a gate that fails or differs.
Every number is made up (no value of todo4, todo5 or Figure C).
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part18_world as W18  # noqa: E402
import test_exp07_part19a_world as W19  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TESTS = Path(__file__).resolve().parent
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
A100 = "NVIDIA A100-SXM4-40GB"
H100 = "NVIDIA H100 80GB HBM3"
L4 = "NVIDIA L4"
READ_AT = "2026-12-27T09:00:00-05:00"
RESERVED = "fineweb_train_000018.bin"
GB = 10**9


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R6 = _load("todo6_run", "exp07_todo6_run_tool")
C = R6.C
TC, R1, R5, M4, PL, IN = R6.TC(), R6.R1(), R6.R5(), R6.M4(), R6.PL(), R6.IN()
U6 = _load("todo6_upload_wandb", "exp07_todo6_upload_wandb")
CK = _load("exp07_todo6_check", "exp07_todo6_check")

# made-up fixed values of todo6_plan.fixed_values' form (the target is the made-up world's L*)
FIXED = dict(target_loss=W18.L_STAR, versions=list(W18.VERSIONS), aux_mult=1.0, ewa_taus=[0.9], radius="keep")
GOOD_INFO = dict(torch=None, cuda_available=True, float32_matmul_precision="highest", cuda_matmul_allow_tf32=False,
                 gpu_processes=0, gpu_memory_used_mib=0, torchrun="/usr/local/bin/torchrun",
                 torchrun_shebang_python=sys.executable, gpu_driver="550.54.15", gpu_memory_total_mib=40960)


# ----------------------------------------------------------------------------- the children's stand-ins

TORCH_PY = r'''import importlib.util, json, os, sys, time
from pathlib import Path
args = [a for a in sys.argv[1:] if a != "-u"]
script, rest = Path(args[0]), args[1:]
name = script.stem
fake = os.environ.get("EXP07_TEST_FAKE_" + name.upper())
if fake:
    ns = dict(rest=rest, script=str(script), __name__="exp07_fake_child")
    exec(compile(open(fake).read(), fake, "exec"), ns)
    sys.exit(ns.get("EXIT", 0))
EXP = script.parent
def load(n, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{n}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
if name in ("todo6_train", "todo6_gputest"):
    import torch
    torch.set_float32_matmul_precision("highest")
    T = load("train_exp07", "exp07_train")
    FE = load("figb_estimate", "exp07_figb_estimate")
    RU = load("todo6_rules", "exp07_todo6_rules")
    T.GRID_T0, RU.B0, RU.STEP_BATCH, FE.MBS_CHOICES = 400, 64, 64, (1, 8, 32)
    TR = load("todo6_train", "exp07_todo6_train")
    gpu = os.environ.get("EXP07_FAKE_GPU") or None
    TR.gpu_name = lambda: gpu
    speed = float(os.environ.get("EXP07_TEST_STATE_SPEED") or "1")
    TR._state_clock = lambda: time.monotonic() * speed
    est = os.environ["EXP07_TEST_EST_CHILD"]
    TR.estimator_command = lambda spec, log, compile_on: [sys.executable, est] + TR.estimator_command_args(spec, log)
    if name == "todo6_gputest":
        GT = load("todo6_gputest", "exp07_todo6_gputest")
        sys.exit(GT.main(rest, compile_on=False, device=torch.device("cpu")))
    # not compiled, as with --no-compile, but with the argv of a normal run (the summary's criterion 3 reads it)
    T.muon_update_compiled = T.muon_update
    build = T.build_model
    T.build_model = lambda device, compile_on: build(device, False)
    sys.exit(TR.main(rest, seq_len=64, val_class_seqs=2, restore_check="always"))
sys.exit(load(name, "exp07_" + name).main(rest))
'''

EST_CHILD = W19.child_code("""
import os
TR = _load("todo6_train", "exp07_todo6_train")
TR.gpu_name = lambda: os.environ.get("EXP07_FAKE_GPU") or None
ES = _load("todo6_estimate", "exp07_todo6_estimate")
sys.exit(ES.main(sys.argv[1:], n=16, seq_len=64, compile_on=False, device=torch.device("cpu")))
""")

# the rows a made-up child writes to --process-log (todo6_train.ProcessLog's form)
PLOG = r'''
import datetime as _dt
def _now():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def _boot():
    try:
        return Path(os.environ["EXP07_BOOT_ID_FILE"]).read_text().strip()
    except OSError:
        return None
def _rid():
    p = Path(os.environ["EXP07_CONTENT"]) / "exp07_tmp" / "runtime_id"
    return p.read_text().strip() if p.exists() else None
PROCESS = None
def row(path, kind, **f):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(dict(kind=kind, process=PROCESS, at=_now(), **f)) + "\n")
def start(path, role, run_id=None):
    global PROCESS
    PROCESS = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{role}_{os.getpid()}"
    row(path, "process_start", role=role, runtime_id=_rid(), boot_id=_boot(), pid=os.getpid(),
        gpu_name=os.environ.get("EXP07_FAKE_GPU") or None, argv=list(rest), code_sha256="0" * 64, run_id=run_id)
def arg(n):
    return rest[rest.index(n) + 1] if n in rest else None
'''

# the GPU tests: EXP07_TEST_GT_MODE (JSON) {t: pass | fail | exception}
FAKE_GPUTEST = r'''import hashlib, json, os, sys
from pathlib import Path
''' + PLOG + r'''
t = rest[0]
out, plog = Path(arg("--out")), Path(arg("--process-log"))
mode = json.loads(os.environ.get("EXP07_TEST_GT_MODE") or "{}").get(t, "pass")
Path(os.environ["EXP07_TEST_MARKERS"]).mkdir(parents=True, exist_ok=True)
(Path(os.environ["EXP07_TEST_MARKERS"]) / f"gputest_{t}_{os.getpid()}.json").write_text(json.dumps(rest))
start(plog, "gputest")
if out.exists():
    row(plog, "process_end", exit_code=2, ended_by="exists", error=None)
    EXIT = 2
elif mode == "exception":
    row(plog, "process_end", exit_code=1, ended_by="exception", error=dict(type="RuntimeError", where="made up"))
    EXIT = 1
else:
    out.mkdir(parents=True)
    (out / "record.json").write_text(json.dumps(dict(test=t, passed=mode == "pass")) + "\n")
    sha = hashlib.sha256((out / "record.json").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(files={"record.json": sha})) + "\n")
    row(plog, "process_end", exit_code=0 if mode == "pass" else 1, ended_by="done", error=None)
    EXIT = 0 if mode == "pass" else 1
'''

# a training: EXP07_TEST_TR_MODE (JSON): end (status), stop_reason, exit, sleep (s), no_end, select_exit
FAKE_TRAIN = r'''import hashlib, json, os, sys, time
from pathlib import Path
''' + PLOG + r'''
mode = json.loads(os.environ.get("EXP07_TEST_TR_MODE") or "{}")
if rest[0] == "select":
    code = int(mode.get("select_exit", 0))
    res = {0: "chosen", 7: "no_usable_slot", 8: "resume_mismatch"}.get(code, "error")
    print(json.dumps(dict(result=res, chosen="a" if code == 0 else None, slots=[])))
    EXIT = code
else:
    spec = json.loads(Path(arg("--spec")).read_text())
    rid = spec["run_id"]
    local, mirror = Path(arg("--out-dir")) / rid, Path(arg("--mirror-dir")) / rid
    plog = Path(arg("--process-log"))
    start(plog, "train", rid)
    if mode.get("ignore_int"):  # part 19c: a child slow to stop, so the supervisor can be lost while stopping
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    if mode.get("pre_sleep"):  # part 19c: stopped before config.json, the trial has no record at all
        try:
            t0 = time.time()
            while time.time() - t0 < float(mode["pre_sleep"]):
                time.sleep(0.05)
        except KeyboardInterrupt:
            row(plog, "process_end", exit_code=130, ended_by="stopped_by_user", error=None)
            raise SystemExit(130)
    local.mkdir(parents=True, exist_ok=True)
    mirror.mkdir(parents=True, exist_ok=True)
    cfg = json.dumps(dict(spec=spec, deterministic=dict(enabled=False))) + "\n"
    for name, text in (("config.json", cfg), ("val.jsonl", ""), ("train_loss.jsonl", ""), ("decisions.jsonl", "")):
        (local / name).write_text(text)
        (mirror / name).write_text(text)
        with open(local / "mirror_log.jsonl", "a") as fh:
            fh.write(json.dumps(dict(file=name, step=0, sha256=hashlib.sha256(text.encode()).hexdigest(),
                                     result="ok")) + "\n")
    status, reason, code = mode.get("end", "complete"), mode.get("stop_reason", "token_cap"), mode.get("exit", 0)
    try:
        t0 = time.time()
        while time.time() - t0 < float(mode.get("sleep", 0)):
            time.sleep(0.05)
    except KeyboardInterrupt:
        status, reason, code = "stopped_by_user", None, 130
    if not mode.get("no_end"):
        end = dict(status=status, stop_reason=reason, train_time_s=1.0, estimate_seconds_total=0.0)
        for d in (local, mirror):
            (d / "end.json").write_text(json.dumps(end) + "\n")
    row(plog, "process_end", exit_code=code, ended_by=status, error=None)
    EXIT = code
'''

# the analysis: out/figC_runs_copy.json (runs.json's bytes) and a manifest with todo6_inputs.tool_record();
# EXP07_TEST_AN_MODE fail or differ (the second run)
FAKE_ANALYSIS = r'''import hashlib, importlib.util, json, os, sys
from pathlib import Path
def arg(n):
    return rest[rest.index(n) + 1]
out, runs = Path(arg("--out")), Path(arg("--runs"))
mode = os.environ.get("EXP07_TEST_AN_MODE", "copy")
if out.exists() or mode == "fail":
    EXIT = 1
else:
    spec = importlib.util.spec_from_file_location("exp07_todo6_inputs", Path(script).parent / "todo6_inputs.py")
    IN = importlib.util.module_from_spec(spec)
    sys.modules["exp07_todo6_inputs"] = IN
    spec.loader.exec_module(IN)
    data = runs.read_bytes()
    if mode == "differ" and "_rerun_" in str(out):
        data += b" "
    out.mkdir(parents=True)
    (out / "figC_runs_copy.json").write_bytes(data)
    man = dict(format="made-up", tool=IN.tool_record(), inputs=[],
               outputs={"figC_runs_copy.json": hashlib.sha256(data).hexdigest()})
    (out / "manifest.json").write_text(json.dumps(man, sort_keys=True, indent=1) + "\n")
    EXIT = 0
'''

# the gate: the real todo6_rules, then EXP07_TEST_RULES_MODE: fail, differ (the second run) or badsha (an input's
# SHA-256 in gate.json changed, the manifest kept in step)
FAKE_RULES = r'''import hashlib, importlib.util, json, os, sys
from pathlib import Path
mode = os.environ.get("EXP07_TEST_RULES_MODE", "")
out = Path(rest[rest.index("--out") + 1])
if mode == "fail":
    EXIT = 1
else:
    spec = importlib.util.spec_from_file_location("exp07_todo6_rules", Path(script).parent / "todo6_rules.py")
    RU = importlib.util.module_from_spec(spec)
    sys.modules["exp07_todo6_rules"] = RU
    spec.loader.exec_module(RU)
    EXIT = RU.main(rest)
    if EXIT == 0 and (mode == "badsha" or (mode == "differ" and "_rerun_" in str(out))):
        g = json.loads((out / "gate.json").read_text())
        if mode == "badsha":
            g["inputs"]["files"][0]["sha256"] = "0" * 64
        else:
            g["made_up"] = True
        (out / "gate.json").write_text(json.dumps(g))
        man = json.loads((out / "manifest.json").read_text())
        man["outputs"]["gate.json"] = hashlib.sha256((out / "gate.json").read_bytes()).hexdigest()
        (out / "manifest.json").write_text(json.dumps(man))
'''


# ----------------------------------------------------------------------------- the made-up inputs

def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def put_reserved():
    """A real reserved file and reserved_files.json (local and on Drive), enough for 16 probe sequences of 64."""
    toks = np.random.default_rng(5).integers(0, W19.T.VOCAB_SIZE, size=64 * 40 + 9)
    write_shard(TC.reserved_dir() / RESERVED, toks)
    doc = C.json_text({"train_files": ["fineweb_train_000001.bin", "fineweb_train_000002.bin"], "reserved": [
        {"name": RESERVED, "sha256": C.sha256_file(TC.reserved_dir() / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]})
    C.write_checked(TC.reserved_json_local(), doc)
    TC.drive_write(TC.data_drive() / "reserved_files.json", doc)


def env6(mp, tmp_path, *, gpu=A100, boot="boot-1", usage=2000, session=True, units="300", statement="at_most",
         world=True):
    """EXP07_TEST mode under tmp_path/content with part 18's world (its line-3 statement statement: at_most gives
    run_adaptive_only with n 1, None gives do_not_run) and, with session, an open todo6 session of this runtime."""
    content = tmp_path / "content"
    (content / "drive" / "MyDrive").mkdir(parents=True, exist_ok=True)
    (content / "drive" / ".exp07_test_mounted").write_text("")
    bootf = tmp_path / "boot_id"
    bootf.write_text(boot + "\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    smi = bin_ / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\n" + '''import os, sys, datetime
a = " ".join(sys.argv[1:])
gpu = os.environ.get("EXP07_FAKE_GPU", "")
if "--query-gpu=name" in a:
    if not gpu:
        sys.exit(9)
    print(gpu + ", 40960, 550.54.15, 0")
elif "--query-gpu=timestamp" in a:
    print(datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.000") + ", 1234, 40960, 50")
''')
    wrapper = bin_ / "torch_python"
    wrapper.write_text(f"#!{sys.executable}\n" + TORCH_PY)
    est = bin_ / "est_child.py"
    est.write_text(EST_CHILD)
    fakes = {}
    for name, text in (("gputest", FAKE_GPUTEST), ("train", FAKE_TRAIN), ("analysis", FAKE_ANALYSIS),
                       ("rules", FAKE_RULES)):
        fakes[name] = bin_ / f"fake_{name}.py"
        fakes[name].write_text(text)
    for f in (smi, wrapper):
        f.chmod(0o755)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_FAKE_GPU=gpu, EXP07_TORCH_PYTHON=str(wrapper), EXP07_TEST_EST_CHILD=str(est),
               EXP07_TEST_SMI_S="0.2", EXP07_TEST_HEARTBEAT_S="0.3", EXP07_TEST_POLL_S="0.1",
               EXP07_TEST_WATCH_S="0.3", EXP07_TEST_START_WAIT_S="120", EXP07_TEST_KILL_GRACE_S="5",
               EXP07_TEST_DRIVE_TIMEOUT_S="30", EXP07_TEST_PROBE_N="16", EXP07_TEST_PROBE_SEQ_LEN="64",
               EXP07_TEST_TRASH_WAIT_S="0.5", EXP07_TEST_TRASH_EVERY_S="0.1", EXP07_TEST_CAP_CHECK_S="0.3",
               EXP07_TEST_TIME_RETRY_S="0.2", EXP07_TEST_STOP_INT_S="20", EXP07_TEST_STOP_TERM_S="3",
               EXP07_TEST_MARKERS=str(tmp_path / "markers"), EXP07_TEST_FAKE_TODO6_ANALYSIS=str(fakes["analysis"]),
               EXP07_TEST_FAKE_TODO6_GPUTEST=str(fakes["gputest"]), PYTHONDONTWRITEBYTECODE="1")
    for k, v in env.items():
        mp.setenv(k, v)
    for k in ("EXP07_TEST_FAKE_TODO6_TRAIN", "EXP07_TEST_FAKE_TODO6_RULES", "EXP07_TEST_TR_MODE", "EXP07_TEST_GT_MODE",
              "EXP07_TEST_AN_MODE", "EXP07_TEST_RULES_MODE", "EXP07_TEST_CAP_S", "EXP07_TEST_STATE_SPEED"):
        mp.delenv(k, raising=False)
    ns = SimpleNamespace(tmp=tmp_path, content=content, boot=bootf, bin=bin_, fakes=fakes, usage=usage,
                         quota_error=None, gpu=gpu, trash=[], trash_calls=[])

    def quota():
        if ns.quota_error:
            raise C.ToolError(ns.quota_error)
        return dict(usage=str(ns.usage), usageInDrive=str(ns.usage), usageInDriveTrash="0", limit=str(5000 * GB))

    def info():
        return dict(GOOD_INFO, gpu_name=ns.gpu or None, torch=TC.EXPECT_TORCH, cuda_available=bool(ns.gpu))

    def trash(t6, rid):
        ns.trash_calls.append(rid)
        return list(ns.trash)
    mp.setattr(R6, "drive_quota", quota)
    mp.setattr(R6, "probe_info", info)
    mp.setattr(R6, "setup_data", lambda rec: rec["steps"].append("setup_data: the test's stand-in"))
    mp.setattr(R6, "trash_listing", trash)
    mp.setattr(R5, "versions_now", lambda: dict(numpy="made-up", matplotlib="made-up", torch=TC.EXPECT_TORCH))
    mp.setattr(PL, "fixed_values", lambda root: dict(FIXED))
    ns.root = TC.exp07_drive()
    ns.t6 = ns.root / "todo6"
    if world:
        w = W18.World(tmp_path / "w18")
        w.root = ns.root
        w.fit3["statement"] = None if statement is None else {"kind": statement, "text": "made up"}
        ns.world = w.write()
    put_reserved()
    ns.data = W19.make_data(tmp_path / "data")
    ns.session = R6.session_begin(ns.root, ns.t6, units, READ_AT) if session else None
    return ns


# ----------------------------------------------------------------------------- running the tool

def run6(*args):
    """todo6_run.main in this process, its output caught: (exit code, stdout + stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = R6.main(list(args))
    return code, out.getvalue() + err.getvalue()


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **kw)


def session_now(ns):
    return R6.current_session(ns.t6)


def items(ns):
    return session_now(ns)["items"]


def flags_of(ns, kind=None):
    return [f for _, f in R6.flags(ns.t6) if kind is None or f["kind"] == kind]


def set_gpu(mp, ns, gpu):
    mp.setenv("EXP07_FAKE_GPU", gpu)
    ns.gpu = gpu


def new_runtime(mp, ns, boot, units="250"):
    """Another VM: a new boot id, this runtime's local files set aside, the old session closed from here and a new one
    opened."""
    old = R6.current_session(ns.t6) if C.runtime_id() is not None and any(
        s.get("runtime_id") == C.runtime_id() for s in TC.open_sessions(ns.t6)) else None
    ns.boot.write_text(boot + "\n")
    keep = ns.tmp / f"old_vm_{boot}"
    keep.mkdir()
    for p in list(ns.content.iterdir()):
        if p.name != "drive":
            shutil.move(str(p), str(keep / p.name))
    put_reserved()
    if old is not None:
        quiet(R6.session_end, ns.t6, units, old["session_id"], True)
    ns.session = R6.session_begin(ns.root, ns.t6, units, READ_AT)
    return ns.session


def gate_up(ns):
    """setup --cpu, the gate and its W&B fields as the uploader writes them (no upload)."""
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("gate")
    assert code == 0, text
    folder = R6.existing_gate(ns.t6)
    rr = C.read_json(folder / "run_record.json")
    TC.drive_write(folder / "run_record.json", C.json_text(dict(rr, wandb_status="ok", wandb_url="made-up",
                                                                 wandb_error=None, wandb_at=C.iso())))
    return folder


def gpu_ready(ns, tests=R6.TESTS):
    """setup on this GPU runtime and the GPU tests passed (made-up children)."""
    code, text = run6("setup")
    assert code == 0, text
    for t in tests:
        code, text = run6("gputest", t)
        assert code == 0, text


def small_spec(ns, *, token_cap=1300, calls=None, b_cap=None):
    """todo6_plan.run_spec's stand-in: part 19a's small spec of the name and attempt asked for (the gate, the inputs
    and the fixed values are not used: the runs are the tests' sizes). b_cap 128 keeps every decision point's estimate
    in part 19a's probe of 16 sequences (8 blocks of the batch's sequences must fit)."""
    def run_spec(gate_dir, inp, fixed, *, arm, seed, attempt, gpu_kind, selected_version, data_dir, reserved_files,
                 probe):
        if calls is not None:
            calls.append(dict(arm=arm, seed=seed, attempt=attempt, selected_version=selected_version))
        s = W19.spec(ns.data, arm=arm, seed=seed, attempt=attempt, token_cap=token_cap,
                     **({} if b_cap is None else dict(B_cap=b_cap)))
        s["run_id"] = f"exp07-todo6-l3_{arm}_s{seed}_{gpu_kind}_a{attempt}"
        if selected_version is not None:
            s["stop_versions"] = [selected_version]
        return s
    return run_spec


def wait_ended(pid, timeout=600):
    pdir = R6.local_pdir(pid)
    t0 = time.time()
    while time.time() - t0 < timeout:
        spec = json.loads((pdir / "process.json").read_text())
        if spec["status"] == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo6_run"):
            return json.loads((pdir / "supervisor.json").read_text())
        time.sleep(0.2)
    raise AssertionError(f"process {pid} did not end: {(pdir / 'supervisor.log').read_text()[-3000:]}")


def pid_of(text):
    m = re.search(r"^process: (\S+)（", text, re.M)
    assert m, text
    return m.group(1)


def ledger(ns, rid):
    return C.read_json(TC.ledger_path(R6.runs_root(ns.t6), rid))


def kill_tree(pid):
    """The supervisor's process group and its child's (a lost VM)."""
    for p in (pid,):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(p), signal.SIGKILL)


def put_trial(ns, name, attempt, status, *, kind="a100", released=False, at=None):
    """A made-up trial folder with its ledger (and, for a finished seed 1, config.json and val.jsonl)."""
    rid = f"exp07-todo6-{name}_{kind}_a{attempt}"
    folder = R6.runs_root(ns.t6) / rid
    (folder / "supervisor").mkdir(parents=True, exist_ok=True)
    arm, seed = R6.parse_name(name)
    spec = W19.spec(ns.data, arm=arm, seed=seed, attempt=attempt)
    spec["run_id"] = rid
    (folder / "config.json").write_text(json.dumps(dict(spec=spec, deterministic=dict(enabled=False))))
    (folder / "val.jsonl").write_text("")
    led = dict(run_id=rid, name=name, arm=arm, seed=seed, attempt=attempt, status=status, segments=[],
               first_process_id=None, start_epoch=time.time(), runtime_id="rt-other", boot_id="boot-other",
               supervisor_pid=None, torchrun_pid=None, heartbeats=[], stop_requests_accepted=[])
    (folder / "supervisor" / "ledger.json").write_text(C.json_text(led))
    if released:
        d = R6.sub(ns.t6, "decisions")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"release_{rid}_{C.compact()}.json").write_text("{}")
    return rid


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ============================================================================= test 1: the GPU kind

def test_1_a_figcd_gpu_kind():
    for name in C.A100_NAMES:
        assert R6.figcd_gpu_kind(name) == "a100"
    assert R6.figcd_gpu_kind(H100) == "h100"
    for name in ("NVIDIA H100 PCIe", "NVIDIA H100 NVL", L4, "", None):
        assert R6.figcd_gpu_kind(name) is None
    assert R6.GPU_NAMES == {"a100": C.A100_NAMES, "h100": ("NVIDIA H100 80GB HBM3",)}
    assert R6.H100_NAMES == ("NVIDIA H100 80GB HBM3",)


def test_1_b_the_probes_failures_are_todo1s_but_the_name():
    good = dict(GOOD_INFO, torch=TC.EXPECT_TORCH)
    for name in (H100, C.A100_NAMES[0]):
        info = dict(good, gpu_name=name, gpu_kind=C.gpu_kind(name))
        assert R6.probe_failures(info) == R1.probe_failures(dict(info, gpu_kind="a100")) == []
    bad = dict(good, gpu_name=H100, torch="2.0", gpu_processes=1)
    mine = R6.probe_failures(bad)
    todo1 = R1.probe_failures(dict(bad, gpu_kind=None))
    # todo1's first item is its name item (H100 is not of its kinds); every other item is the same
    assert todo1[0].startswith("GPU ") and mine == todo1[1:]
    l4 = dict(good, gpu_name=L4)
    assert R6.probe_failures(l4)[0].startswith("GPU 'NVIDIA L4' is not one of the A100s or H100s")
    assert R1.probe_failures(dict(l4, gpu_kind="l4")) == []  # todo1 takes an L4, Figure C does not


# ============================================================================= test 2: the kind's decision

def test_2_a_the_first_gpu_setup_decides_the_kind(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    code, text = run6("setup", "--a100-unavailable", "words")
    assert code == 1 and "--a100-unavailable is for an H100 runtime only" in text
    assert R6.current_decision(ns.t6) is None
    code, text = run6("setup")
    assert code == 0 and "GPUの種類を決めた：a100" in text
    dec = R6.current_decision(ns.t6)
    assert dec["kind"] == "a100" and dec["gpu_name"] == A100 and dec["setup_record"].startswith("a100_")
    assert dec["commit"] == TC.commit()
    set_gpu(monkeypatch, ns, H100)
    code, text = run6("setup")  # another kind than the decision
    assert code == 1 and "the GPU-kind decision" in text
    assert len(R6.kind_decisions(ns.t6)) == 1


def test_2_b_h100_needs_the_words_and_a_failed_setup_decides_nothing(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, gpu=H100)
    code, text = run6("setup")
    assert code == 1 and "needs --a100-unavailable" in text and R6.current_decision(ns.t6) is None
    set_gpu(monkeypatch, ns, L4)
    assert run6("setup", "--a100-unavailable", "none")[0] == 1 and R6.current_decision(ns.t6) is None
    set_gpu(monkeypatch, ns, H100)
    code, text = run6("setup", "--a100-unavailable", "no A100 for two hours")
    assert code == 0 and "GPUの種類を決めた：h100" in text
    dec = R6.current_decision(ns.t6)
    assert dec["kind"] == "h100" and dec["a100_unavailable"] == "no A100 for two hours"


def test_2_c_gpu_kind_change(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    assert run6("setup")[0] == 0
    code, text = run6("gpu-kind", "change", "--to", "h100", "--note", "n")
    assert code == R6.EXIT_REFUSED and "no gputest_failed flag" in text
    quiet(R6.write_flag, ns.t6, "gputest_failed", "made up", test="t2", gpu_kind="a100")
    code, text = run6("gpu-kind", "change", "--to", "h100", "--note", "n")
    assert code == R6.EXIT_REFUSED and "not resolved" in text
    name = R6.flags(ns.t6)[0][0].name
    assert run6("resolve", name, "--note", "talked")[0] == 0
    # the GPU tests' children write process_start rows: they are not Figure C's training processes
    plog = R6.processes_root(ns.t6) / "x_gputest_t1.jsonl"
    plog.parent.mkdir(parents=True, exist_ok=True)
    plog.write_text(json.dumps(dict(kind="process_start", process="p1", at=C.iso(), role="train",
                                    run_id="exp07-todo6-gputest-t1", pid=1)) + "\n")
    time.sleep(1.05)
    code, text = run6("gpu-kind", "change", "--to", "h100", "--note", "talked")
    assert code == 0 and "GPUの種類を替えた：h100" in text
    dec = R6.current_decision(ns.t6)
    assert dec["kind"] == "h100" and dec["previous"].startswith("gpu_kind_") and dec["note"] == "talked"
    assert len(R6.kind_decisions(ns.t6)) == 2
    assert R6.passed_tests(ns.t6, TC.commit()) == {}  # the old kind's tests do not count
    # with a Figure C training process the kind does not change
    plog2 = R6.processes_root(ns.t6) / "y_train.jsonl"
    plog2.write_text(json.dumps(dict(kind="process_start", process="p2", at=C.iso(), role="train",
                                     run_id="exp07-todo6-l3_adapt_s1_h100_a1", pid=2)) + "\n")
    code, text = run6("gpu-kind", "change", "--to", "a100", "--note", "n")
    assert code == R6.EXIT_REFUSED and "training process has started" in text


def test_2_d_old_kind_tests_do_not_count(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    set_gpu(monkeypatch, ns, A100)
    gpu_ready(ns)
    assert set(R6.passed_tests(ns.t6, TC.commit())) == set(R6.TESTS)
    time.sleep(1.05)
    folder = R6.sub(ns.t6, "decisions")
    (folder / R6.new_name(folder, prefix="gpu_kind_", suffix=".json")).write_text(json.dumps(dict(
        kind="h100", at=C.iso())))
    assert R6.passed_tests(ns.t6, TC.commit()) == {}


# ============================================================================= test 3: sessions

def test_3_a_begin_refuses_while_another_todos_session_is_open(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, session=False)
    for n in (4, 5, 7):
        folder = ns.root / f"todo{n}" / "sessions"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "x.json").write_text(json.dumps(dict(session_id="x", closed=False, readings=[])))
        code, text = run6("session", "begin", "--units", "300", "--read-at", READ_AT)
        assert code == R6.EXIT_REFUSED and f"todo{n} sessions are open" in text
        (folder / "x.json").write_text(json.dumps(dict(session_id="x", closed=True, readings=[])))
    shutil.rmtree(ns.root / "todo7")  # no todo7 folder: not looked at
    code, text = run6("session", "begin", "--units", "300", "--read-at", READ_AT)
    assert code == 0 and "Driveの使用量：上限未満" in text
    code, text = run6("session", "begin", "--units", "300", "--read-at", READ_AT)
    assert code == R6.EXIT_REFUSED and "todo6 sessions are open" in text
    s = session_now(ns)
    assert s["runtime_kind"] == "A100" and s["drive_at_begin"]["readable"] is True


def test_3_b_drive_at_the_limit_refuses_the_gate(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, session=False, gpu="")
    ns.usage = 350 * GB  # at the limit
    code, text = run6("session", "begin", "--units", "300", "--read-at", READ_AT)
    assert code == 0 and "Driveの使用量：上限以上" in text  # the session opens all the same
    assert session_now(ns)["runtime_kind"] == "CPU"
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("gate")
    assert code == R6.EXIT_REFUSED and "at or over the limit" in text
    assert items(ns)[-1]["refused"] == "drive" and "limit" in items(ns)[-1]["reason"]
    ns.usage = 2000  # the session's reading at begin refuses even when today's is below the limit
    code, text = run6("gate")
    assert code == R6.EXIT_REFUSED and "at session begin" in text and "Driveの使用量：上限未満" in text
    assert R6.existing_gate(ns.t6) is None


def test_3_c_drive_at_the_limit_or_unreadable_refuses_gputest_start_and_analyze(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    gpu_ready(ns)
    ns.usage = 350 * GB
    for cmd, step in ((["gputest", "t1"], "drive"), (["start", "l3_adapt_s1"], "8")):
        code, text = run6(*cmd)
        assert code == R6.EXIT_REFUSED and "at or over the limit" in text, (cmd, text)
        assert items(ns)[-1]["refused"] == step and "limit" in items(ns)[-1]["reason"]
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("analyze")
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "drive"
    ns.usage = 2000
    code, text = run6("analyze")  # past the Drive: the runs are not over
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "order"
    # unreadable when the session began
    assert run6("session", "end", "--units", "290")[0] == 0
    ns.quota_error = "made up"
    assert run6("session", "begin", "--units", "290", "--read-at", READ_AT)[0] == 0
    assert session_now(ns)["drive_at_begin"]["readable"] is False
    ns.quota_error = None
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("analyze")
    assert code == R6.EXIT_REFUSED and "not readable" in text and items(ns)[-1]["refused"] == "drive"
    ns.quota_error = "made up"  # unreadable now
    code, text = run6("analyze")
    assert code == R6.EXIT_REFUSED and "Driveの使用量：読めない" in text
