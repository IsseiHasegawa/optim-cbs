"""exp07 part 14b (commit 31, the request of 2026-12-25, sec. 9.1 items 1 to 11, 14 and 15): production's Colab tool
todo4_run.py (setup, next, decide, ack, start, the group's supervisor), todo4_rules' next_step and group_units,
exp07_todo4_check.py and todo4_upload_wandb.py, and part 14a's fixes F1 (read_cost_table's runs) and F3 (process_end
on every exit of exp07_group.py). CPU only, no GPU, no network; the Drive API is a stand-in over the test's Drive
folder (FakeDrive), wandb is a stand-in, and nothing is uploaded.

The tool runs as on Colab: start launches its detached supervisor, which runs a fake torchrun. In this file the fake
torchrun runs a group process written by the test (EXP07_TEST_FAKE_GROUP: plan.jsonl rows and local run files, no
training); tests/test_exp07_part14b_flow.py has the two tests that train (exp07_group.py at seq_len 64). The input
files are made up and written where production reads them (under MyDrive/optim-cbs/exp07/), with their SHA-256 in
EXP07_TEST_TODO4_INPUT_FILES; the cost table is test_exp07_part14a_rules.py's made-up one. This file imports no other
part's test file (the helpers it shares with parts 13a and 14a are copied).
"""
import ast
import contextlib
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
QUICK = os.environ.get("EXP07_QUICK") == "1"
SLOW = pytest.mark.skipif(QUICK, reason="EXP07_QUICK=1 skips the slow tests")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("todo4_run", "exp07_todo4_run_tool")
TC, C, I4, R4 = M.TC, M.C, M.I4, M.R4
K = _load("exp07_todo4_check", "exp07_todo4_check_tool")
U = _load("todo4_upload_wandb", "exp07_todo4_upload_wandb_tool")
G = _load("exp07_group", "exp07_part14b_group")
T = G.T
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
A100, L4 = "NVIDIA A100-SXM4-40GB", "NVIDIA L4"
SHRINK = dict(batch_tokens=SEQ, microbatch_seqs=1, val_microbatch_seqs=1, token_cap_steps=3, common_steps=2)
S_REF = 2.5  # the made-up stage 3's S at 524,288 (points 4 and 5 of the flow tests are near it)
L_STAR = "3.91234"
BIG = 1 << 20  # a .pt file larger than this is a state or a checkpoint, deleted when a test ends
GB = 10**9


# ----------------------------------------------------------------------------- the Drive API's stand-in

class _Req:
    def __init__(self, fn):
        self.fn = fn

    def execute(self):
        return self.fn()


class FakeDrive:
    """Copied from tests/test_exp07_part13a.py and changed (no md5 or stale reads: todo4 reads folders, the trash and
    the quota only): files().list and about().get over the test's My Drive folder; ids are paths relative to it
    ("root" is it). trash: trashed files (each with its parent's id); page: the page size; fail: an exception the
    next call raises."""

    def __init__(self, root):
        self.root = Path(root)
        self.trash = []
        self.page = 1000
        self.quota = dict(usageInDrive="1000", usage="2000", limit="5000000000000", usageInDriveTrash="10")
        self.queries = []
        self.fail = None

    def path(self, fid):
        return self.root if fid == "root" else self.root / fid

    def rel(self, p):
        return Path(p).relative_to(self.root).as_posix()

    def files(self):
        return self

    def about(self):
        return self

    def get(self, fields=None):
        return _Req(lambda: self._call(lambda: dict(storageQuota=dict(self.quota))))

    def list(self, q, fields=None, pageToken=None, pageSize=1000):
        self.queries.append(q)
        return _Req(lambda: self._call(lambda: self._list(q, pageToken)))

    def _call(self, fn):
        if self.fail is not None:
            raise self.fail
        return fn()

    def _list(self, q, token):
        m = re.fullmatch(r"'([^']*)' in parents and name = '([^']*)' and mimeType = '[^']*' and trashed = false", q)
        if m:
            p = self.path(m.group(1)) / m.group(2)
            return dict(files=[dict(id=self.rel(p))] if p.is_dir() else [])
        m = re.fullmatch(r"'([^']*)' in parents and trashed = true", q)
        assert m, q
        found = [dict(id=f"trash-{i}", name=t["name"], size=str(t["size"]), trashedTime=t["trashedTime"],
                      parents=[t["parent"]]) for i, t in enumerate(self.trash) if t["parent"] == m.group(1)]
        start = int(token or 0)
        out = dict(files=found[start:start + self.page])
        if start + self.page < len(found):
            out["nextPageToken"] = str(start + self.page)
        return out


# ----------------------------------------------------------------------------- the made-up inputs

def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def stage2_summary():
    """A made-up stage-2 summary (tests/test_exp07_part14a_group.py's, copied, with the ewa65k unit that the summary's
    reference reads)."""
    centers = {3: 0.0123, 2: 0.0456, 1: 0.0789}
    return dict(made_at="2026-12-25T01:00:00Z", all_passed=True, units_used="30",
                done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]),
                after_sweeps=dict(rule_E=dict(deltas={}, mean="0.001", radius="restore"),
                                  recentered={str(line): dict(center=c, mark=None, parabola=None, best=c)
                                              for line, c in centers.items()},
                                  rule_G=dict(radius="restore", runs=[], top_version="ewa0.9:restore",
                                              add_09995=False)),
                rule_F=dict(value=dict(mult=1.0)), rule_H=dict(value=dict(mode="normal")),
                polar=dict(record="exp07-todo2-polar_a100_a1", chosen="svd_batched", reason="fastest"),
                postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", passed=True)],
                units={"ewa65k": dict(item="ewa65k", status="complete", run_id="exp07-todo2-ewa65k_t_a1")})


BASE_UNITS = {32768: 9, 65536: 6, 131072: 5, 262144: 4, 524288: 3, 1048576: 8}


def cost_obj():
    """tests/test_exp07_part14a_rules.py's made-up cost table, copied."""
    groups = []
    for b, u in BASE_UNITS.items():
        groups.append(dict(line=3, batch=b, variant="eight", units=u, runs=10))
        groups.append(dict(line=2, batch=b, variant="eight", units=u, runs=10))
        groups.append(dict(line=2, batch=b, variant="adaptive", units=u / 2, runs=5))
        groups.append(dict(line=1, batch=b, variant="eight", units=2 * u, runs=10))
        groups.append(dict(line=1, batch=b, variant="adaptive", units=u, runs=5))
    aux = [dict(line=line, batch=b, units={3: 1, 2: 0.5, 1: 1.5}[line], runs=2) for line in (1, 2, 3)
           for b in BASE_UNITS]
    return dict(schema="exp07_todo4_cost_table/v1", made="2026-12-25", scenario="central", unit_rate_per_hour=7.52,
                groups=groups, aux=aux, aux_always=[[3, 1048576], [3, 65536], [3, 524288]],
                figB_estimates=[dict(name="main_262144", units=2.5), dict(name="line3_65536_seed2", units=1.25)],
                session_prep=dict(units_per_session=0.75, expected_sessions=10, hours_per_session_assumed=3),
                outside_sessions_units_per_session=0.1, notes=["not read"])


def input_docs(s_ref=S_REF):
    return dict(stage2_summary=stage2_summary(),
                stage3_summary=dict(all_passed=True, decisions=dict(computed=dict(e={"3": dict(S=s_ref)}))),
                target=dict(name="target", value=dict(L_star=L_STAR, L_star_float=float(L_STAR))),
                common_tokens=dict(name="common_tokens", value=dict(C=dict(T_c=524288 * 700, steps=700),
                                                                    E={"3": dict(S=s_ref)})),
                cost_table=cost_obj())


def write_inputs(mp, docs):
    """The five files where production reads them (paths of todo4_items.INPUT_FILES), their SHA-256 in
    EXP07_TEST_TODO4_INPUT_FILES."""
    spec = {}
    for name, doc in docs.items():
        path = TC.exp07_drive() / I4.INPUT_FILES[name]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1) + "\n")
        spec[name] = dict(path=I4.INPUT_FILES[name]["path"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    mp.setenv("EXP07_TEST_TODO4_INPUT_FILES", json.dumps(spec))
    return spec


def values_now():
    docs = {n: json.loads((TC.exp07_drive() / I4.INPUT_FILES[n]["path"]).read_text()) for n in I4.INPUT_FILES}
    return I4.production_values(docs["stage2_summary"], docs["stage3_summary"], docs["target"],
                                docs["common_tokens"])


# ----------------------------------------------------------------------------- the environment of a test

TORCHRUN = r'''import importlib.util, json, os, signal, sys, time
from pathlib import Path
args = [a for a in sys.argv[1:] if a not in ("--standalone", "--nproc_per_node=1")]
script, rest = args[0], args[1:]
fake = os.environ.get("EXP07_TEST_FAKE_GROUP")
if fake:  # a group process written by the test: plan.jsonl rows and local files, no training
    ns = dict(rest=rest, __name__="exp07_fake_group")
    exec(compile(open(fake).read(), fake, "exec"), ns)
    sys.exit(ns.get("EXIT", 0))
spec = importlib.util.spec_from_file_location("exp07_group_main", script)
G = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = G
spec.loader.exec_module(G)
T = G.T
T.GRID_T0 = int(os.environ["EXP07_TEST_GRID_T0"])
hook = None
if os.environ.get("EXP07_TEST_STATE_EVERY_STEP") == "1":  # 1801 s a call: a 30-minute state at every step
    clock = [0.0]
    def fake_clock():
        clock[0] += 1801.0
        return clock[0]
    T._state_clock = fake_clock
kill = json.loads(os.environ["EXP07_TEST_KILL"]) if os.environ.get("EXP07_TEST_KILL") else None
if kill:  # the VM lost: the supervisor and this process killed once a slot's copy is ok on the mirror
    def state_row(log, step, slot):
        if not log.exists():
            return None
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("file") == f"resume/state_{slot}.pt" and row.get("step") == step and \
                    row.get("mode") == "inplace":
                return row
        return None
    def hook(event, step):
        if event != "step" or step != kill["stop_after"] or T._logfile is None:
            return
        run_dir = Path(T._logfile).parent
        if run_dir.name != kill["stop_run"]:
            return
        deadline = time.monotonic() + 600
        row = None
        while row is None:
            row = state_row(run_dir / "mirror_log.jsonl", kill["state_step"], kill["slot"])
            if row is None:
                if time.monotonic() > deadline:
                    raise T.ToolError("no copy of the slot within 600 s")
                time.sleep(0.2)
        with open(kill["marker"], "w") as f:
            f.write(json.dumps(dict(run_id=kill["stop_run"], after_step=step, mirror_row=row,
                                    supervisor_pid=os.getppid())) + "\n")
            f.flush()
            os.fsync(f.fileno())
        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(os.getppid(), signal.SIGKILL)
        os.kill(os.getpid(), signal.SIGKILL)
sys.exit(G.main(rest, seq_len=__SEQ__, val_class_seqs=__VCS__, restore_check="always", gpu=("__GPU__", "a100"),
                hook=hook))
'''


def apply_env(mp, ns):
    for k, v in ns.env.items():
        mp.setenv(k, v)
    mp.setattr(M, "api_service", lambda: ns.fake)


def fake_setup_data(rec):
    """setup_data's stand-in: stage 2's and 3's data steps are tested in their parts (no fetch here)."""
    rec["steps"].append(dict(step="setup_data: the test's stand-in"))
    rec["test4"] = dict(passed=True)


def fake_env(mp, tmp_path, *, gpu=A100, boot="boot-a100", units="300", setup=True, s_ref=S_REF):
    """EXP07_TEST mode under tmp_path/content: a mounted Drive, a boot id, fast intervals, fake nvidia-smi, torch probe
    and torchrun, small training data, the five input files, an open session of this runtime (units given) and, with
    setup, this runtime's setup (its data steps replaced), and the Drive API's stand-in."""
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
if "--query-gpu=name" in a:
    print(os.environ.get("EXP07_FAKE_GPU", "") + ", 40960, 550.54.15, 0")
elif "--query-compute-apps" in a:
    pass
elif "--query-gpu=timestamp" in a:
    print(datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.000") + ", 1234, 40960, 50")
else:
    print("| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 13.0 |")
''')
    probe = bin_ / "probe_python"
    probe.write_text(f"#!{sys.executable}\n" + '''import json
print(json.dumps(dict(python="3.12.0", torch="2.14.0+cu130", cuda="13.0", cudnn=91000, cuda_available=True,
                      float32_matmul_precision="highest", cuda_matmul_allow_tf32=False, cudnn_allow_tf32=True,
                      triton="3.6.0", numpy="2.5.3", wandb="0.30.0")))
''')
    torchrun = bin_ / "torchrun"
    torchrun.write_text(f"#!{sys.executable}\n" + TORCHRUN.replace("__SEQ__", str(SEQ)).replace(
        "__VCS__", str(VCS)).replace("__GPU__", A100 + " (test)"))
    for f in (smi, probe, torchrun):
        f.chmod(0o755)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_PYTHON_FOR_PROBE=str(probe), EXP07_TORCHRUN=str(torchrun), EXP07_FAKE_GPU=gpu,
               EXP07_TEST_NO_COMPILE="1", EXP07_TEST_GRID_T0="64", EXP07_TEST_SMI_S="0.2",
               EXP07_TEST_HEARTBEAT_S="0.3", EXP07_TEST_POLL_S="0.1", EXP07_TEST_WATCH_S="0.3",
               EXP07_TEST_START_WAIT_S="90", EXP07_TEST_KILL_GRACE_S="5", EXP07_TEST_DRIVE_TIMEOUT_S="30",
               EXP07_TEST_TODO4_SHRINK=json.dumps(SHRINK), EXP07_TEST_TRASH_WAIT_S="0.3",
               EXP07_TEST_TRASH_EVERY_S="0.05", PYTHONDONTWRITEBYTECODE="1")
    for k in ("EXP07_TEST_FAKE_GROUP", "EXP07_TEST_STATE_EVERY_STEP", "EXP07_TEST_KILL"):
        mp.delenv(k, raising=False)
    ns = SimpleNamespace(env=env, tmp=tmp_path, content=content, boot=bootf, boot_name=boot, bin=bin_,
                         torchrun=torchrun, fake=FakeDrive(content / "drive" / "MyDrive"))
    apply_env(mp, ns)
    mp.setattr(M, "setup_data", fake_setup_data)
    (content / "track3data").mkdir(parents=True, exist_ok=True)
    (content / "track3data" / "manifest.json").write_text("{}\n")
    rng = np.random.default_rng(0)
    names = [f"fineweb_train_{i:06d}.bin" for i in (1, 2)]
    for n in names:
        write_shard(TC.data_dir() / n, rng.integers(0, T.VOCAB_SIZE, size=20000))
    write_shard(TC.data_dir() / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    reserved = C.json_text(dict(train_files=names, reserved=[dict(name="fineweb_train_000099.bin", sha256="0" * 64)]))
    C.write_checked(TC.reserved_json_local(), reserved)
    TC.drive_write(TC.data_drive() / "reserved_files.json", reserved)
    ns.drive = M.default_drive()
    ns.drive.mkdir(parents=True, exist_ok=True)
    ns.inputs = write_inputs(mp, input_docs(s_ref))
    ns.session = M.session_begin(ns.drive, units, "2026-12-26T09:00:00-05:00")
    if setup:
        with contextlib.redirect_stdout(io.StringIO()):
            ns.setup = M.setup(ns.drive)
        assert ns.setup["status"] == "complete", ns.setup.get("traceback")
    return ns


def run_tool(*args):
    """todo4_run.main in this process, its output caught: (exit code, stdout + stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = M.main(list(args))
    return code, out.getvalue() + err.getvalue()


def pid_of(text):
    m = re.search(r"^process: (\S+) ", text, re.M)
    assert m, text
    return m.group(1)


def wait_ended(pid, timeout=900):
    pdir = C.supervisor_root() / f"process_{pid}"
    t0 = time.time()
    while time.time() - t0 < timeout:
        spec = json.loads((pdir / "process.json").read_text())
        if spec["status"] == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo4_run"):
            return spec
        time.sleep(0.2)
    raise AssertionError(f"process {pid} did not end: {(pdir / 'supervisor.log').read_text()[-3000:]}")


def nothing_started():
    root = C.supervisor_root()
    return not root.is_dir() or not [p for p in root.glob("process_*") if (p / "process.json").exists()]


def session_now(env):
    return json.loads(TC.session_path(env.drive, env.session["session_id"]).read_text())


def drop_big_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file() and f.stat().st_size > BIG:
            f.unlink()


REQ = {k: "x" for k in TC.REQUIRED_AT_START}


def put_ledger(drive, rid, status, **extra):
    """A Drive ledger written by hand (tests/test_exp07_part13a.py's, copied)."""
    led = dict(REQ, run_id=rid, status=status, heartbeats=[], segments=[dict(process_id="p0", boot_id="boot-lost")],
               wandb_status="not_attempted", wandb_url=None)
    led.update(extra)
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(led))
    return led


def rid_of(line, batch, point=4, seed=1, aux="1p000", attempt=1, lr=None):
    polar, mu = I4.LINES[line]
    return (f"{I4.PREFIX}{polar}_mu{round(mu * 1000):04d}_b{batch}_lr{lr or f'0p0{point}00'}_s{seed}_a100_x{aux}"
            f"_a{attempt}")


def put_group(drive, key, state, result=None, *, marks=(), reason="r", plan=None, group_json=None):
    """A group's folder on Drive written by hand: state.json (None: none), plan.jsonl rows and group.json."""
    gdir = M.group_dir(drive, I4.group_id(*key))
    gdir.mkdir(parents=True, exist_ok=True)
    if state is not None:
        (gdir / "state.json").write_text(json.dumps(dict(group_id=I4.group_id(*key), state=state, reason=reason,
                                                         marks=list(marks), result=result)))
    if plan is not None:
        (gdir / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plan))
    if group_json is not None:
        (gdir / "group.json").write_text(group_json)
    return gdir


# ----------------------------------------------------------------------------- results written by hand

S_WALK = {1: 1300, 2: 950, 3: 900, 4: 1000, 5: 1200, 6: 1250, 7: 1400, 8: 1500}  # the walk selects the least: 3
S_BAD = {1: 1500, 2: 1400, 3: 1100, 4: 1000, 5: 1200, 6: 1300, 7: 800, 8: 1600}  # the walk: 4 at 1000 > 1.03 x 800
FC_PASS = dict(points={"4": 2.5, "5": 3.0}, run_ids={"4": "r4", "5": "r5"}, S_min=2.5, S_ref=S_REF, ratio="1",
               lo="0.85", hi="1.15", passed=True, source=dict(file="todo3/check/todo3_20261225T071523Z.json", key="k"))
FC_FAIL = dict(FC_PASS, points={"4": 2.0, "5": None}, S_min=2.0, ratio="0.8", passed=False)
NO_ADD = {65536: 4000, 131072: 2000, 262144: 1000, 524288: 900}  # rule 13 adds nothing
BOTH = {65536: 1000, 131072: 900, 262144: 1000, 524288: 500}  # rule 13 adds 1,048,576 and 32,768


def aux_runs(s2, worked=False):
    s = 0.9 * s2 if worked else s2
    return [dict(index=i, mult=m, aux_mult=m, run_id=f"x{m}", status="complete", S=s, stop_reason="target_reached",
                 steps=int(s) + 1, max_steps=3000, after_target_nonfinite=False) for i, m in enumerate((0.5, 2.0))]


def result(points=None, s1=900, s2=900, aux=(), first_check=None):
    """A state.json result of exp07_group.result_of's form, S chosen by the test (selected's S need not be the
    least: the rules read it as it is written)."""
    points = S_WALK if points is None else points
    return dict(points=[dict(point=p, lr_ref=0.01 * p, run_id=f"r{p}", status="complete", S=s,
                             version=None if s is None else "raw", after_target_nonfinite=False)
                        for p, s in sorted(points.items())],
                selected=dict(point=3, lr_ref=0.03, version="raw", S=s1, run_id="r3"),
                seed2=dict(point=3, run_id="s2", status="complete", S=s2, version="raw", stop_reason="target_reached",
                           steps=None if s2 is None else int(s2) + 1, max_steps=3000, common_step=None, common=None,
                           after_target_nonfinite=False),
                aux=list(aux), first_check=first_check)


def norm(x):
    return json.loads(C.json_text(x))


# ============================================================================= item 1: no torch on import

def test_01_importing_todo4_run_and_the_summary_loads_no_torch():
    code = ("import importlib.util, sys\n"
            "for name, alias in (('todo4_run', 'a1'), ('exp07_todo4_check', 'a2')):\n"
            f"    spec = importlib.util.spec_from_file_location(alias, r'{EXP}/' + name + '.py')\n"
            "    m = importlib.util.module_from_spec(spec); sys.modules[alias] = m; spec.loader.exec_module(m)\n"
            "print('torch' in sys.modules, 'numpy' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False False"


def test_01_b_the_tools_do_not_import_the_group_or_train_exp07():
    for name in ("todo4_run.py", "exp07_todo4_check.py"):
        text = (EXP / name).read_text()
        tree = ast.parse(text)
        loaded = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None)
                  == "_load" and n.args and isinstance(n.args[0], ast.Constant)]
        assert "exp07_group" not in loaded and "train_exp07" not in loaded, (name, loaded)
        imports = [a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   for a in getattr(n, "names", [])]
        assert "torch" not in imports and "numpy" not in imports and "wandb" not in imports, (name, imports)


# ============================================================================= item 2: F1, read_cost_table's runs

@pytest.mark.parametrize("runs", [0, 0.0, 3, 4.5, 1e6])
def test_02_a_group_row_takes_any_finite_number_of_runs_of_at_least_0(runs):
    obj = cost_obj()
    obj["groups"][0]["runs"] = runs
    t = I4.read_cost_table(obj)
    r = obj["groups"][0]
    assert t["groups"][(r["line"], r["batch"], r["variant"])]["runs"] == runs


@pytest.mark.parametrize("runs", [-1, -0.5, True, False, float("nan"), float("inf"), float("-inf"), "3", None])
def test_02_b_a_group_row_refuses_a_bool_a_negative_nan_inf_and_a_string(runs):
    obj = cost_obj()
    obj["groups"][0]["runs"] = runs
    with pytest.raises(ValueError, match=r"cost table: groups .*: runs .* is not a finite number >= 0"):
        I4.read_cost_table(obj)


@pytest.mark.parametrize("runs", [1, 3, 2.0, 2.5, True, 0])
def test_02_c_an_auxiliary_row_keeps_exactly_2_runs(runs):
    obj = cost_obj()
    obj["aux"][0]["runs"] = runs
    if runs == 2 and not isinstance(runs, bool) and isinstance(runs, int):
        I4.read_cost_table(obj)
        return
    with pytest.raises(ValueError, match="cost table"):
        I4.read_cost_table(obj)
    obj["aux"][0]["runs"] = 2
    assert I4.read_cost_table(obj)["aux"][(obj["aux"][0]["line"], obj["aux"][0]["batch"])]["runs"] == 2


# ============================================================================= item 3: F3, process_end on every exit

B524 = 524288
TEMPLATE = dict(aux_mult=1.0, warmup_steps=0, data_dir="/content/track3data/fineweb10B",
                reserved_files="/content/track3data/reserved_files.json", ewa_taus=[0.9, 0.99], ewa_radius=["restore"],
                val_subset_m=8, val_microbatch_seqs=64, val_grid="grid", target_loss=3.5, fine_margin=0.1)
LR = [0.018 * 2 ** ((k - 3.5) / 2) for k in range(8)]
LIMIT = 350 * 10**9
GPU_A100 = ("NVIDIA A100-SXM4-40GB", "a100")


def hand_group(**kw):
    """tests/test_exp07_part14a_group.py's group(), copied."""
    g = dict(group_id="l3_b524288", polar="ns5", mu=0.95, batch_tokens=B524, microbatch_seqs=64, gpu_kind="a100",
             lr_points=list(LR), point_rule="all", select_versions=["raw", "ewa0.9:restore", "ewa0.99:restore"],
             token_cap=800_000_000, seed1=1, seed2=2, seed2_common_tokens=None, after_selection=[],
             cap_after_selection=True, on_interrupted="restart", run_template=dict(TEMPLATE),
             run_id_format="t14b-{polar}_mu{mu4}_b{batch}_lr{lr}_s{seed}_{gpu}_x{aux}_a{attempt}")
    g.update(kw)
    return g


def version_rows(versions_s, target, last_step):
    """tests/test_exp07_part14a_group.py's, copied: val.jsonl rows that give each version its S."""
    rows = []
    for v, s in versions_s.items():
        def row(step, loss):
            versions = {name: None for name in versions_s}
            versions[v] = dict(loss=loss)
            return dict(step=step, kinds=["coarse"], versions=versions)
        rows.append(row(0, target + 1))
        if s is None:
            rows.append(row(last_step, target + 1))
            continue
        assert (2 * s) == int(2 * s) and s >= 1
        s1 = math.floor(s) if s != int(s) else int(s) - 1
        s2 = int(2 * s - s1)
        rows += [row(s1, target + 0.25), row(s2, target - 0.25)]
    return rows


def finish(mirror, run, outcome, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    """tests/test_exp07_part14a_group.py's, copied: the records of a run that ended (outcome its S, None not reached,
    or a status)."""
    run = T.validate_run(run, seq, vcs)
    d = Path(mirror) / run["run_id"]
    d.mkdir(parents=True)
    versions = run["stop_versions"]
    status = "complete"
    if isinstance(outcome, str):
        status, per = outcome, {v: None for v in versions}
    else:
        per = {v: outcome for v in versions}
    rows = version_rows(per, run["target_loss"], run["max_steps"])
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    S = T.crossing_steps(rows, run["target_loss"], versions)
    steps = max(r["step"] for r in rows)
    reached = any(x is not None for x in S.values())
    end = dict(run_id=run["run_id"], status=status, S=S, steps=steps,
               stop_reason=None if status != "complete" else ("target_reached" if reached else "max_steps"))
    if "common_step" in run:
        c = run["common_step"]
        end["common"] = dict(step=c, reached=steps >= c, crossed_by_common_step=False if steps >= c else None,
                             extended=steps > c)
        if status == "complete" and reached:
            end["stop_reason"] = "target_reached"
    (d / "end.json").write_text(json.dumps(end))


def entry_env(mp, tmp_path, name="content"):
    mp.setenv("EXP07_TEST", "1")
    mp.setenv("EXP07_CONTENT", str(tmp_path / name))
    boot = tmp_path / f"{name}_boot_id"
    boot.write_text(f"boot-{name}\n")
    mp.setenv("EXP07_BOOT_ID_FILE", str(boot))


def inputs_file(tmp_path, name="inputs", **kw):
    js = tmp_path / f"{name}.json"
    js.write_text(json.dumps(dict(dict(drive_usage_bytes=0, drive_read_at="2026-12-26T18:00:00Z", first_check=None),
                                  **kw)))
    return js


def entry_argv(js, out, mirror, inputs):
    return ["--group", str(js), "--out-dir", str(out), "--mirror-dir", str(mirror), "--on-nonfinite", "next_run",
            "--state-every-minutes", "30", "--inputs", str(inputs)]


def plan_of(mirror, g):
    return C.read_jsonl(G.group_dir(mirror, g["group_id"]) / "plan.jsonl")


FC_IN = dict(S_ref=1000.0, source=dict(file="todo3/check/todo3_20261225T071523Z.json", key="k"))


def points_by_hand(mirror, g, S, n, first_check=None, process="hand"):
    """The first n decisions of the planner recorded and finished by hand (S by point)."""
    assert S is not None
    gc = G.check_group(copy.deepcopy(g), T.SEQ_LEN, T.VAL_CLASS_SEQS)
    gdir = G.group_dir(mirror, g["group_id"])
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "group.json").write_text(json.dumps(g))
    out = []
    for _ in range(n):
        d = G.plan(gc, G.rebuild(gc, mirror), first_check=first_check)
        G.record_decision(gc, mirror, d, process=process, drive_estimate=None)
        out.append(d)
        finish(mirror, d["run"], S[d["point"]])
    return gc, out


def end_rows(log):
    return [r for r in log if r["kind"] == "process_end"]


def test_03_a_refused_after_process_start_ends_with_process_end_refused(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", bad), gpu=GPU_A100) == 2
    log = plan_of(tmp_path / "m", g)
    assert [r["kind"] for r in log] == ["process_start", "refused", "process_end"]
    end = log[-1]
    assert sorted(end) == ["at", "ended_by", "error", "exit_code", "kind", "process", "stopped"]
    assert end["ended_by"] == "refused" and end["exit_code"] == 2 and end["process"] == log[0]["process"]
    assert end["stopped"] is None and end["error"] is None
    # another GPU kind: refused after process_start too
    assert G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", inputs_file(tmp_path)),
                  gpu=("NVIDIA L4", "l4")) == 2
    log = plan_of(tmp_path / "m", g)
    assert [r["kind"] for r in log][-3:] == ["process_start", "refused", "process_end"]
    assert log[-1]["ended_by"] == "refused" and "not the group's gpu_kind a100" in log[-2]["reason"]


def test_03_b_a_stop_ends_with_process_end_stop(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    mirror = tmp_path / "m"
    points_by_hand(mirror, g, {4: 800, 5: None}, 2)  # points 4 and 5: the first check fails (0.8)
    js = tmp_path / "group.json"
    js.write_text((G.group_dir(mirror, g["group_id"]) / "group.json").read_text())
    called = []
    monkeypatch.setattr(T, "main", lambda *a, **k: called.append(1))
    assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path, first_check=FC_IN)),
                  gpu=GPU_A100) == 0
    log = plan_of(mirror, g)
    start = max(i for i, r in enumerate(log) if r["kind"] == "process_start")
    assert [r["kind"] for r in log[start:]] == ["process_start", "first_check", "stop", "process_end"]
    assert log[-1]["ended_by"] == "stop" and log[-1]["exit_code"] == 0 and called == []


def test_03_c_a_drive_stop_before_a_resume_ends_with_process_end_drive_stop(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = hand_group(on_interrupted="resume")
    mirror = tmp_path / "m"
    gc, _ = points_by_hand(mirror, g, {4: 150, 5: 120}, 2)
    d = G.plan(gc, G.rebuild(gc, mirror))  # point 3 decided; its config.json on the mirror, no end.json
    G.record_decision(gc, mirror, d, process="hand", drive_estimate=None)
    rid = d["run"]["run_id"]
    run = T.validate_run(d["run"])
    (mirror / rid).mkdir()
    (mirror / rid / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    path = C.ledger_path(mirror, rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(run_id=rid, status="running", runtime_id="other", start_epoch=1000.0,
                                    heartbeats=[dict(at="t", epoch=2000.0)], stop_requests_accepted=[],
                                    supervisor_pid=None, torchrun_pid=None)))
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    monkeypatch.setattr(T, "main", lambda *a, **k: pytest.fail("no run starts"))
    assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path, drive_usage_bytes=LIMIT)),
                  gpu=GPU_A100, now=2601.0) == 0
    log = plan_of(mirror, g)
    assert [r["kind"] for r in log][-4:] == ["process_start", "classified", "drive_stop", "process_end"]
    assert log[-1]["ended_by"] == "drive_stop" and log[-1]["exit_code"] == 0


@pytest.mark.parametrize("how", ["returned", "exit3"])
def test_03_d_trained_ends_with_process_end_trained(tmp_path, monkeypatch, how):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))

    def stub(targv, *, next_run, **kw):
        if how == "exit3":
            raise SystemExit(3)
        return SimpleNamespace(stopped="a stop request")
    monkeypatch.setattr(T, "main", stub)
    code = G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", inputs_file(tmp_path)), gpu=GPU_A100)
    log = plan_of(tmp_path / "m", g)
    end = log[-1]
    assert end["kind"] == "process_end" and end["ended_by"] == "trained" and len(end_rows(log)) == 1
    if how == "exit3":
        assert code == 3 and end["exit_code"] == 3 and end["stopped"] == "exit 3"
    else:
        assert code == 0 and end["exit_code"] == 0 and end["stopped"] == "a stop request"
    assert end["error"] is None and "state_error" not in end


def test_03_e_an_exception_ends_with_process_end_exception_and_the_traceback(tmp_path, monkeypatch, capsys):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))

    def boom(*a, **k):
        raise RuntimeError("the records cannot be read (a test)")
    monkeypatch.setattr(G, "rebuild", boom)
    code = G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", inputs_file(tmp_path)), gpu=GPU_A100)
    assert code == G.C_TOOL_ERROR == T.EXIT_CODES["tool_error"]
    log = plan_of(tmp_path / "m", g)
    assert [r["kind"] for r in log] == ["process_start", "process_end"]
    end = log[-1]
    assert end["ended_by"] == "exception" and end["exit_code"] == G.C_TOOL_ERROR and end["stopped"] is None
    assert end["error"].startswith("Traceback (most recent call last):")
    assert "RuntimeError: the records cannot be read (a test)" in end["error"]
    err = capsys.readouterr().err
    assert "Traceback (most recent call last):" in err and "RuntimeError: the records cannot be read" in err


def test_03_f_refusals_before_process_start_write_no_process_end(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    mirror = tmp_path / "m"
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    monkeypatch.setattr(T, "main", lambda *a, **k: SimpleNamespace(stopped=None))
    assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path)), gpu=GPU_A100) == 0
    before = (G.group_dir(mirror, g["group_id"]) / "plan.jsonl").read_bytes()
    # a group.json whose bytes are not the recorded one
    js2 = tmp_path / "group2.json"
    js2.write_text(json.dumps(g, indent=2))
    assert G.main(entry_argv(js2, tmp_path / "out", mirror, inputs_file(tmp_path)), gpu=GPU_A100) == 2
    assert (G.group_dir(mirror, g["group_id"]) / "plan.jsonl").read_bytes() == before
    # a group.json that does not load: the argument parser's exit, no row
    js3 = tmp_path / "group3.json"
    js3.write_text(json.dumps(dict(g, polar="adam")))
    with pytest.raises(SystemExit) as e:
        G.main(entry_argv(js3, tmp_path / "out", mirror, inputs_file(tmp_path)), gpu=GPU_A100)
    assert e.value.code == 2
    assert (G.group_dir(mirror, g["group_id"]) / "plan.jsonl").read_bytes() == before


def test_03_g_a_process_end_that_cannot_be_written_ends_the_process_with_that_exception(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = hand_group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    monkeypatch.setattr(T, "main", lambda *a, **k: SimpleNamespace(stopped=None))
    real = G.C.append_checked

    def append(path, row):
        if row.get("kind") == "process_end":
            raise OSError("Drive is gone (a test)")
        return real(path, row)
    monkeypatch.setattr(G.C, "append_checked", append)
    with pytest.raises(OSError, match="Drive is gone"):
        G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", inputs_file(tmp_path)), gpu=GPU_A100)
    log = plan_of(tmp_path / "m", g)
    assert log[0]["kind"] == "process_start" and "process_end" not in [r["kind"] for r in log]


# ============================================================================= item 4: next_step

def simulate(scenario, *, acks_given=None, limit=200):
    """next_step over records that change as production would: decide writes compute_decision's value (as JSON reads
    it back), ack writes the names that acks_given lets through, start makes the group done with scenario(key)'s
    result. Returns the steps until talk or done, and the final records."""
    groups, dec, acks = {}, {}, []
    steps = []
    for _ in range(limit):
        st = R4.next_step(groups, dec, acks)
        steps.append(st)
        if st["kind"] == "decide":
            for n in st["names"]:
                dec[n] = norm(R4.compute_decision(n, groups))
        elif st["kind"] == "ack":
            allowed = [n for n in st["names"] if acks_given is None or n in acks_given]
            if not allowed:
                break
            acks += allowed
        elif st["kind"] == "start":
            res, marks = scenario(st["group"])
            groups[st["group"]] = dict(state="done", marks=list(marks), result=res, drive_stop=False)
        else:
            break
    return steps, groups, dec, acks


def short(steps):
    out = []
    for s in steps:
        if s["kind"] == "start":
            out.append(f"start l{s['group'][0]}_b{s['group'][1]}" + (" c" if s["continue"] else ""))
        elif s["kind"] in ("decide", "ack"):
            out.append(f"{s['kind']} " + ",".join(s["names"]))
        else:
            out.append(s["kind"])
    return out


def plain(*, points3=S_WALK, line_S=None, aux_worked_at=(), first_check=FC_PASS, marks_at=()):
    """A scenario: S1 = S2 by batch (line_S, default rule 13 adds nothing), line 3's points as given, the auxiliary
    runs of AUX_ALWAYS groups (working at aux_worked_at)."""
    line_S = NO_ADD if line_S is None else line_S

    def scen(key):
        line, batch = key
        s = line_S.get(batch, 700)
        aux = aux_runs(s, key in aux_worked_at) if key in I4.AUX_ALWAYS else []
        fc = first_check if key == I4.FIRST_CHECK_GROUP else None
        return result(points3 if line == 3 else S_WALK, s1=s, s2=s, aux=aux, first_check=fc), (
            ["edge"] if key in marks_at else [])
    return scen


LINE = ["start l{l}_b524288", "start l{l}_b65536", "start l{l}_b262144", "start l{l}_b131072"]


def test_04_a_the_plain_flow_runs_every_line_in_the_order_and_ends_done():
    steps, groups, dec, acks = simulate(plain())
    assert short(steps) == (["start l3_b524288", "decide first_check", "start l3_b65536", "decide aux_rule",
                             "start l3_b262144", "start l3_b131072", "decide stopping_check,rule13_l3"]
                            + [x.format(l=2) for x in LINE] + ["decide rule13_l2"]
                            + [x.format(l=1) for x in LINE] + ["decide rule13_l1", "done"])
    assert acks == [] and dec["stopping_check"]["matches"] is True and dec["aux_rule"]["worked"] is False
    assert all(dec[f"rule13_l{line}"]["added"] == [] for line in (1, 2, 3))
    assert all(s["continue"] is False for s in steps if s["kind"] == "start")
    assert all(isinstance(s["why"], str) and s["why"] and s["notes"] == [] for s in steps)


def test_04_b_rule_13_adds_1048576_then_32768_on_each_line():
    steps, groups, dec, acks = simulate(plain(line_S=BOTH))
    s = short(steps)
    i = s.index("decide stopping_check,rule13_l3")
    assert s[i + 1:i + 5] == ["start l3_b1048576", "decide aux_rule_l3_b1048576", "start l3_b32768",
                              "start l2_b524288"]
    j = s.index("decide rule13_l2")
    assert s[j + 1:j + 3] == ["start l2_b1048576", "start l2_b32768"]
    k = s.index("decide rule13_l1")
    assert s[k + 1:] == ["start l1_b1048576", "start l1_b32768", "done"]
    assert dec["rule13_l3"]["added"] == [1048576, 32768] and len(groups) == 18


def test_04_c_the_acks_before_line_2():
    # the stopping check did not match: ack stopping_check, then line 2
    steps, _, dec, acks = simulate(plain(points3=S_BAD), acks_given=())
    assert dec["stopping_check"]["matches"] is False and steps[-1]["kind"] == "ack"
    assert steps[-1]["names"] == ["stopping_check"] and "line 2" in steps[-1]["why"]
    steps, _, _, acks = simulate(plain(points3=S_BAD))
    s = short(steps)
    assert s[s.index("ack stopping_check") + 1] == "start l2_b524288" and acks == ["stopping_check"]
    # the 5% rule worked (line 3/65,536): ack aux_rule
    steps, _, dec, _ = simulate(plain(aux_worked_at=[(3, 65536)]), acks_given=())
    assert dec["aux_rule"]["worked"] is True and steps[-1]["kind"] == "ack" and steps[-1]["names"] == ["aux_rule"]
    # both, one already written: the other is still asked for
    steps, _, _, acks = simulate(plain(points3=S_BAD, aux_worked_at=[(3, 524288)]), acks_given=("aux_rule",))
    assert steps[-2]["kind"] == "ack" and steps[-2]["names"] == ["stopping_check", "aux_rule"]
    assert steps[-1]["kind"] == "ack" and steps[-1]["names"] == ["stopping_check"] and acks == ["aux_rule"]
    steps, _, _, acks = simulate(plain(points3=S_BAD, aux_worked_at=[(3, 524288)]))
    assert acks == ["stopping_check", "aux_rule"] and short(steps)[-1] == "done"


def test_04_d_only_line_3_1048576s_auxiliary_runs_working_is_a_talk_before_line_2():
    steps, _, dec, _ = simulate(plain(line_S=BOTH, aux_worked_at=[(3, 1048576)]))
    assert dec["aux_rule"]["worked"] is False and dec["aux_rule_l3_b1048576"]["worked"] is True
    assert short(steps)[-4:] == ["start l3_b1048576", "decide aux_rule_l3_b1048576", "start l3_b32768", "talk"]
    assert "1,048,576" in steps[-1]["reasons"][0] and "revision" in steps[-1]["reasons"][0]
    assert not any(s["kind"] == "start" and s["group"][0] == 2 for s in steps)


def test_04_e_talks_from_the_decisions():
    # the first check did not pass
    steps, _, dec, _ = simulate(plain(first_check=FC_FAIL))
    assert short(steps) == ["start l3_b524288", "decide first_check", "talk"]
    assert "the first check did not pass: ratio 0.8 outside [0.85, 1.15]" in steps[-1]["reasons"][0]
    # the 5% rule says consult (no S_2 at 65,536)

    def scen(key):
        res, marks = plain()(key)
        if key == (3, 65536):
            res["seed2"]["S"] = None
        return res, marks
    steps, _, dec, _ = simulate(scen)
    assert dec["aux_rule"]["consult"] is True and steps[-1]["kind"] == "talk"
    assert steps[-1]["reasons"][0].startswith("aux_rule says consult")
    # a side of rule 13 not judged (line 3/131,072 without S_2): no added group of line 3 starts

    def scen13(key):
        res, marks = plain(line_S=BOTH)(key)
        if key == (3, 131072):
            res["seed2"]["S"] = None
        return res, marks
    steps, _, dec, _ = simulate(scen13)
    assert dec["rule13_l3"]["consult"] and dec["rule13_l3"]["added"] == [1048576]
    assert short(steps)[-2:] == ["decide stopping_check,rule13_l3", "talk"]
    assert steps[-1]["reasons"][0].startswith("rule13_l3: a side was not judged")


def test_04_f_started_groups_not_done():
    base = dict(marks=[], result=None, drive_stop=False)
    for state, kind, cont in (("running", "start", True), (None, "start", True), ("unreached", "talk", None),
                              ("ask", "talk", None)):
        st = R4.next_step({(3, 524288): dict(base, state=state, reason="a reason")}, {}, [])
        assert st["kind"] == kind, state
        if kind == "start":
            assert st["group"] == (3, 524288) and st["continue"] is cont
        else:
            assert st["reasons"] == [f"l3_b524288 ended {state}: a reason (todo4.md 止める条件 1)"]
    st = R4.next_step({(3, 524288): dict(base, state="ask", drive_stop=True)}, {}, [])
    assert st["kind"] == "start" and st["continue"] is True and "drive_stop" in st["why"]
    # two or more: a talk
    groups = {(3, 524288): dict(base, state="done", result=result(first_check=FC_PASS)),
              (3, 65536): dict(base, state="running"), (3, 262144): dict(base, state=None)}
    st = R4.next_step(groups, {"first_check": norm(FC_PASS)}, [])
    assert st["kind"] == "talk" and "two or more groups are started and not done" in st["reasons"][0]


def test_04_g_marks():
    # line 3/524,288 done with marks: talk (after its decision); marks elsewhere: notes only
    steps, _, _, _ = simulate(plain(marks_at=[(3, 524288)]))
    assert short(steps) == ["start l3_b524288", "decide first_check", "talk"]
    assert steps[-1]["reasons"] == ["l3_b524288 is done with marks ['edge']"]
    steps, _, _, _ = simulate(plain(marks_at=[(3, 65536), (2, 131072)]))
    assert short(steps)[-1] == "done"
    assert steps[-1]["notes"] == ["l2_b131072 has marks ['edge'] (reported, no talk)",
                                  "l3_b65536 has marks ['edge'] (reported, no talk)"]
    # a decision due comes first
    groups = {(3, 524288): dict(state="done", marks=["edge"], result=result(first_check=FC_PASS), drive_stop=False)}
    assert R4.next_step(groups, {}, [])["kind"] == "decide"


def test_04_h_the_decisions_when_due():
    done = dict(state="done", marks=[], drive_stop=False)
    groups = {(3, 524288): dict(done, result=result(first_check=None))}
    assert not R4.decision_due("first_check", groups)
    groups[(3, 524288)]["result"]["first_check"] = FC_FAIL
    assert R4.decision_due("first_check", groups) and R4.compute_decision("first_check", groups) == FC_FAIL
    assert not R4.decision_due("aux_rule", groups)
    groups[(3, 65536)] = dict(done, state="running", result=None)
    assert not R4.decision_due("aux_rule", groups)
    groups[(3, 65536)] = dict(done, result=result(s2=1000, aux=aux_runs(1000, True)))
    assert R4.decision_due("aux_rule", groups) and not R4.decision_due("stopping_check", groups)
    for b in (262144, 131072):
        groups[(3, b)] = dict(done, result=result())
    assert R4.decision_due("stopping_check", groups) and R4.decision_due("rule13_l3", groups)
    assert not R4.decision_due("rule13_l2", groups) and not R4.decision_due("aux_rule_l3_b1048576", groups)
    assert R4.decision_inputs("rule13_l3", groups) == dict(S={"524288": [900, 900], "65536": [900, 1000],
                                                              "262144": [900, 900], "131072": [900, 900]})
    with pytest.raises(ValueError, match="not due"):
        R4.compute_decision("rule13_l2", groups)


# ============================================================================= item 5: group_units

def rd(kind, units, epoch, **kw):
    return dict(kind=kind, units=units, at=f"t{epoch}", epoch=epoch, **kw)


def test_05_a_each_group_start_opens_an_interval_and_the_purchases_inside_it_count():
    A, B = I4.group_id(3, 524288), I4.group_id(3, 65536)
    s = dict(session_id="s1", readings=[
        rd("units", "100", 2.0, source=f"start {A}"), rd("start", "100", 1.0),  # out of order: sorted by epoch
        rd("group_start", "100", 2.0, group_id=A, process_id="p1"),
        rd("units", "90", 5.0), rd("units", "105", 7.0), rd("units", "104", 8.0, source=f"start {B}"),
        rd("group_start", "104", 8.0, group_id=B, process_id="p2"), rd("end", "99", 10.0)],
             purchases=[dict(units_added="20", epoch=6.0), dict(units_added="7", epoch=2.0),
                        dict(units_added="3", epoch=8.0), dict(units_added="1", epoch=11.0)])
    out = R4.group_units([s])
    # A: 100 - 104 + 20 + 3 (epoch 8 is its end: at most the end counts; epoch 2 is its start: not after it)
    assert out["groups"] == {A: "19", B: "5"}
    a, b = out["intervals"]
    assert (a["group_id"], a["process_id"], a["end_kind"], a["units_start"], a["units_end"], a["purchases"],
            a["units"]) == (A, "p1", "group_start", "100", "104", ["20", "3"], "19")
    assert (b["end_kind"], b["units_end"], b["purchases"], b["units"]) == ("end", "99", [], "5")
    assert a["start_epoch"] == 2.0 and a["end_epoch"] == 8.0 and b["session_id"] == "s1"


def test_05_b_without_an_end_the_interval_ends_at_the_last_reading_and_sessions_add_up():
    A = I4.group_id(3, 524288)
    s1 = dict(session_id="s1", readings=[rd("start", "50", 1.0), rd("group_start", "50", 2.0, group_id=A),
                                         rd("units", "42.5", 3.0)], purchases=[])
    s2 = dict(session_id="s2", readings=[rd("start", "40", 4.0), rd("group_start", "40", 5.0, group_id=A),
                                         rd("end", "37.25", 9.0, from_other_runtime=True)], purchases=[])
    s3 = dict(session_id="s3", readings=[rd("start", "30", 10.0), rd("group_start", "30", 11.0, group_id=A)],
              purchases=[])
    out = R4.group_units([s1, s2, s3])
    assert out["groups"] == {A: "10.25"}  # 7.5 + 2.75 + 0
    assert [(i["end_kind"], i["units"]) for i in out["intervals"]] == [("last", "7.5"), ("end", "2.75"),
                                                                       ("last", "0")]
    # a start reading and a units reading cut nothing; no group_start, no interval
    assert R4.group_units([dict(session_id="s", readings=[rd("start", "9", 1.0), rd("units", "8", 2.0)],
                                purchases=[])]) == dict(groups={}, intervals=[])
    assert isinstance(Decimal(out["groups"][A]), Decimal)


# ============================================================================= items 6 and 7: decide and ack

def line3_done(drive, *, points=S_WALK, aux65=False, line_S=NO_ADD, fc=FC_PASS, only=None):
    for b in I4.BASE_BATCHES if only is None else only:
        s = line_S[b]
        aux = aux_runs(s, aux65 and b == 65536) if (3, b) in I4.AUX_ALWAYS else []
        put_group(drive, (3, b), "done", result(points, s1=s, s2=s, aux=aux, first_check=fc if b == 524288 else None))


def test_06_a_decide_writes_each_due_decision_once_with_its_inputs(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    code, out = run_tool("decide")
    assert code == 0 and "no decision is due" in out and "next: start l3_b524288" in out
    line3_done(env.drive, only=[524288])
    code, out = run_tool("decide")
    assert code == 0 and "first_check: written: " in out and "next: start l3_b65536" in out
    rec = json.loads(M.decision_path(env.drive, "first_check").read_text())
    gid = I4.group_id(3, 524288)
    st = M.group_dir(env.drive, gid) / "state.json"
    assert rec["value"] == FC_PASS and rec["name"] == "first_check" and rec["test_mode"] is True
    assert rec["inputs"] == dict(groups=[dict(group_id=gid, state_sha256=hashlib.sha256(st.read_bytes()).hexdigest())],
                                 values=dict(first_check=FC_PASS))
    assert rec["commit"] == TC.commit() and rec["runtime_id"] == C.runtime_id()
    # again: the same value is not written again
    raw = M.decision_path(env.drive, "first_check").read_bytes()
    code, out = run_tool("decide")
    assert code == 0 and "first_check: same: " in out and M.decision_path(env.drive, "first_check").read_bytes() == raw


def test_06_b_a_file_that_differs_says_stop_and_consult(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    line3_done(env.drive, only=[524288])
    assert run_tool("decide")[0] == 0
    path = M.decision_path(env.drive, "first_check")
    rec = json.loads(path.read_text())
    rec["value"]["passed"] = False
    path.write_text(json.dumps(rec))
    code, out = run_tool("decide")
    assert code == 1 and "first_check: differs: " in out
    assert "differs: ['first_check']: the file is not the value computed now; stop and consult" in out
    assert json.loads(path.read_text())["value"]["passed"] is False  # never overwritten


def test_06_c_after_the_stopping_check_and_rule13_l3_decide_prints_the_cost(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    line3_done(env.drive)
    # line 3's groups ran in an earlier A100 session: 4, 7, 4 and 5 units, their estimates (ratio 1)
    gids = [I4.group_id(3, b) for b in I4.BASE_BATCHES]
    TC.drive_write(TC.session_path(env.drive, "20261225T000000Z"), C.json_text(dict(
        session_id="20261225T000000Z", runtime_id="old", closed=True, gpu_kind="a100", purchases=[], items=[],
        readings=[rd("start", "100", 1.0)] + [rd("group_start", u, 2.0 + k, group_id=gid)
                                             for k, (gid, u) in enumerate(zip(gids, ("100", "96", "89", "85")))]
        + [rd("end", "80", 9.0)])))
    for name in ("first_check", "aux_rule"):
        M.write_once(env.drive, name, R4.compute_decision(name, M.group_records(env.drive)), {})
    code, out = run_tool("decide")
    assert code == 0
    for name in ("stopping_check", "rule13_l3"):
        assert f"{name}: written: " in out, name
        assert M.decision_path(env.drive, name).exists()
    assert "todo4.md 順番 4: the cost computed again (refuses nothing here):" in out
    # used 20; line 3 done at its estimates (ratio 1); line 2 adaptive 13 and line 1 adaptive 26 (1,048,576 not
    # added: rule 13 is written for line 3 only, so lines 2 and 1 count it); figB 3.75; 8 sessions left x 0.75 = 6
    assert "cost: used 20 + remaining 48.75 = 68.75 (limit 340): ok" in out
    assert "  l3_b65536 (eight, aux yes): done, estimate 7.0 x ratio 1, actual 7, counted 0" in out
    assert "  l2_b1048576 (adaptive, aux no): not_started, estimate 4.0 x ratio 1, actual -, counted 4.0" in out
    assert "l3_b1048576" not in out and "  sessions: 8 of 10 left x 0.75 = 6.00" in out
    assert "next: start l2_b524288" in out
    dec = json.loads(M.decision_path(env.drive, "stopping_check").read_text())
    assert dec["value"]["matches"] is True and dec["value"]["point_rule"] == "adaptive"
    assert sorted(dec["inputs"]["values"]["points"]) == sorted(I4.group_id(3, b) for b in I4.BASE_BATCHES)
    # nothing new written: no cost lines
    code, out = run_tool("decide")
    assert code == 0 and "順番 4" not in out


def test_07_ack_is_written_once_and_only_when_next_step_asks_for_it(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    line3_done(env.drive, points=S_BAD)
    code, out = run_tool("ack", "stopping_check", "--note", "ok from the user")
    assert code == M.EXIT_REFUSED and "REFUSED: next_step does not ask for ack stopping_check (it says decide" in out
    assert run_tool("decide")[0] == 0
    code, out = run_tool("next")
    assert code == 0 and "next: ack stopping_check (the user's words are needed before line 2)" in out
    code, out = run_tool("ack", "aux_rule", "--note", "ok")
    assert code == M.EXIT_REFUSED and "does not ask for ack aux_rule" in out
    code, out = run_tool("ack", "stopping_check", "--note", "   ")
    assert code == M.EXIT_REFUSED and "the note is empty" in out
    assert not (M.decisions_dir(env.drive) / "ack_stopping_check.json").exists()
    code, out = run_tool("ack", "stopping_check", "--note", "line 2 runs all 8 points: agreed (the user, 12:00)")
    assert code == 0, out
    rec = json.loads((M.decisions_dir(env.drive) / "ack_stopping_check.json").read_text())
    assert rec["name"] == "stopping_check" and rec["note"] == "line 2 runs all 8 points: agreed (the user, 12:00)"
    assert rec["commit"] == TC.commit() and rec["runtime_id"] == C.runtime_id() and rec["boot_id"] == env.boot_name
    assert rec["decision"]["matches"] is False and rec["next_step"]["kind"] == "ack" and rec["at"]
    raw = (M.decisions_dir(env.drive) / "ack_stopping_check.json").read_bytes()
    code, out = run_tool("ack", "stopping_check", "--note", "again")
    assert code == M.EXIT_REFUSED and (M.decisions_dir(env.drive) / "ack_stopping_check.json").read_bytes() == raw
    code, out = run_tool("next")
    assert "next: start l2_b524288 (exp07-todo4-l2_b524288): a new group; point_rule all; auxiliary runs no" in out
    with pytest.raises(SystemExit):
        M.parse(["ack", "first_check", "--note", "x"])


# ============================================================================= item 8: start

FAKE_HEAD = r'''
import json, os, sys, time
from pathlib import Path
def opt(name):
    return rest[rest.index(name) + 1]
GROUP = json.loads(Path(opt("--group")).read_text())
GDIR = Path(opt("--mirror-dir")) / "groups" / GROUP["group_id"]
GDIR.mkdir(parents=True, exist_ok=True)
OUT = Path(opt("--out-dir"))
PROCESS = "P" + str(os.getpid())
def row(**r):
    r = dict(r, process=PROCESS, at="2026-12-26T00:00:00Z")
    with open(GDIR / "plan.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
def local(rid, name, obj):
    d = OUT / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj))
def run_row(rid, point, role="point", index=None, common_step=None, attempt=1):
    run = dict(run_id=rid, polar=GROUP["polar"], mu=GROUP["mu"], batch_tokens=GROUP["batch_tokens"],
               microbatch_seqs=GROUP["microbatch_seqs"], lr_ref=0.01, seed=2 if role != "point" else 1,
               aux_mult=1.0, warmup_steps=0, max_steps=3, ewa_taus=[0.9], ewa_radius=["restore"],
               stop_versions=["raw"], stop_at_target=common_step is None, ckpt_grid=8, target_loss=3.9,
               fine_from_start=common_step is not None)
    if common_step is not None:
        run["common_step"] = common_step
    return dict(kind="run", run_id=rid, role=role, point=point, index=index, attempt=attempt, run=run,
                settings_sha256="set-" + rid[-12:], drive_estimate=dict(usage=0, copied=0, estimate=0,
                                                                         limit=350 * 10**9, run_ids=[]),
                reason=f"the test's {role}", cap=None)
row(kind="process_start", argv=list(rest), inputs=json.loads(Path(opt("--inputs")).read_text()))
'''

FAKE_STOP = FAKE_HEAD + r'''
row(kind="stop", state="ask", reason="the test's stop")
row(kind="process_end", exit_code=0, ended_by="stop", stopped=None, error=None)
'''


def fake_group(mp, tmp_path, body, name="fake_group.py"):
    path = tmp_path / name
    path.write_text(body)
    mp.setenv("EXP07_TEST_FAKE_GROUP", str(path))
    return path


def start_ok(group="l3_b524288", units="300"):
    code, text = run_tool("start", group, "--units-now", units)
    assert code == 0, text
    pid = pid_of(text)
    return pid, wait_ended(pid), text


def test_08_a_a_start_launches_the_group_with_its_records(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    code, out = run_tool("next")
    assert "next: start l3_b524288 (exp07-todo4-l3_b524288): a new group; point_rule all; auxiliary runs yes (as " \
           "start builds it)" in out
    pid, spec, text = start_ok()
    gid = I4.group_id(3, 524288)
    pdir = C.supervisor_root() / f"process_{pid}"
    # the cost rows printed: line 3's 29, line 2's 13, line 1's 26, figB 3.75, 9 sessions x 0.75
    assert "cost: used 0 + remaining 78.50 = 78.50 (limit 340): ok" in text
    assert "  l3_b524288 (eight, aux yes): not_started, estimate 4.0 x ratio 1, actual -, counted 4.0" in text
    assert "Drive storageQuota usage: 2000 bytes (stop at 350000000000 or more)" in text
    assert "local disk free: " in text and f"process: {pid} ({gid}, new group)" in text
    # group.json: todo4_items' (made small in the test mode), written with json_text
    v = values_now()
    expect = C.json_text(M.shrink_group(I4.group_json(3, 524288, v, aux_worked=False, point_rule=None,
                                                      data_dir=TC.data_dir(), reserved_files=TC.reserved_json_local())))
    assert (pdir / "group.json").read_text() == expect and spec["group_json_source"] == "built"
    g = json.loads(expect)
    assert g["group_id"] == gid and g["after_selection"] == [0.5, 2.0] and g["batch_tokens"] == SEQ
    assert g["seed2_common_tokens"] == 2 * SEQ and g["token_cap"] == 3 * SEQ and g["point_rule"] == "all"
    # inputs: S_ref and its source with stage 3's summary's SHA-256; Drive's usage and its time
    inputs = json.loads((pdir / "inputs.json").read_text())
    assert inputs["drive_usage_bytes"] == 2000 and inputs["drive_read_at"]
    assert inputs["first_check"] == dict(S_ref=S_REF, source=dict(
        file=I4.INPUT_FILES["stage3_summary"]["path"], key=v["sources"]["S_ref"]["key"],
        sha256=env.inputs["stage3_summary"]["sha256"]))
    # the command: torchrun with exp07_group.py and its arguments
    cmd = spec["commands"][0]["command"]
    assert cmd[1:] == ["--standalone", "--nproc_per_node=1", str(M.GROUP_PY), "--group", str(pdir / "group.json"),
                       "--out-dir", str(C.runs_root()), "--mirror-dir", str(env.drive), "--on-nonfinite", "next_run",
                       "--state-every-minutes", "30", "--inputs", str(pdir / "inputs.json"), "--no-compile"]
    assert cmd[0] == str(env.torchrun) and spec["group_id"] == gid and spec["continues"] is False
    # the session: the units reading of step 2, then the group_start reading with its units and time, and the item
    sess = session_now(env)
    r1, r2 = sess["readings"][-2:]
    assert r1["kind"] == "units" and r1["units"] == "300" and r1["source"] == f"start {gid}"
    assert r2 == dict(kind="group_start", units="300", at=r1["at"], epoch=r1["epoch"], group_id=gid, process_id=pid)
    item = sess["items"][-1]
    assert item["item"] == f"start {gid}" and item["process_id"] == pid and item["group_id"] == gid
    assert item["cost_check"]["ok"] is True and item["drive"]["usage"] == 2000 and "refused" not in item
    assert item["trash"]["skipped"].startswith("no complete run") and item["group_json_source"] == "built"
    assert item["setup_record"] == env.setup["record_id"] and item["free_disk_bytes"] > 0
    # the supervisor saw the fake group process's rows: no run, its process_end
    assert spec["process_end"]["ended_by"] == "stop" and spec["process_end_note"] is None
    assert spec["group_process"].startswith("P") and spec["run_ids"] == []
    assert "group process end: ended_by stop, exit code 0" in (pdir / "supervisor.log").read_text()
    # the next start of the group goes on and uses Drive's group.json, as it is
    M.group_dir(env.drive, gid).mkdir(parents=True, exist_ok=True)
    (M.group_dir(env.drive, gid) / "group.json").write_text(expect + " ")
    (M.group_dir(env.drive, gid) / "state.json").write_text(json.dumps(dict(state="running", marks=[])))
    code, out = run_tool("next")
    assert "next: start l3_b524288 (exp07-todo4-l3_b524288): it goes on (continue)" in out
    pid2, spec2, _ = start_ok(units="299.5")
    assert (C.supervisor_root() / f"process_{pid2}" / "group.json").read_text() == expect + " "
    assert spec2["group_json_source"] == "drive" and spec2["continues"] is True and pid2 != pid


def test_08_b_line_3_65536_has_no_first_check(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    line3_done(env.drive, only=[524288])
    assert run_tool("decide")[0] == 0
    pid, spec, text = start_ok("l3_b65536")
    inputs = json.loads((C.supervisor_root() / f"process_{pid}" / "inputs.json").read_text())
    assert inputs["first_check"] is None and set(inputs) == {"drive_usage_bytes", "drive_read_at", "first_check"}
    g = json.loads((C.supervisor_root() / f"process_{pid}" / "group.json").read_text())
    assert g["group_id"] == I4.group_id(3, 65536) and g["after_selection"] == [0.5, 2.0]


def items_of(env):
    return session_now(env).get("items", [])


def assert_refused(env, group, units, step, why):
    n = len(session_now(env)["readings"])
    code, out = run_tool("start", group, "--units-now", units)
    assert code == M.EXIT_REFUSED, out
    assert "REFUSED: " in out and why in out, out
    item = items_of(env)[-1]
    gid = I4.group_id(*M.parse_group(group))
    assert item["refused"] == step and why in item["reason"] and item["item"] == f"start {gid}"
    readings = session_now(env)["readings"]
    assert len(readings) == n + 1 and readings[-1]["source"] == f"start {gid}"
    assert "group_start" not in [r["kind"] for r in readings]
    return item, out


def test_08_c_steps_1_to_5_refuse_in_their_order(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    # 2: no open session of this runtime (it is closed first)
    M.session_end(env.drive, "300")
    code, out = run_tool("start", "l3_b524288", "--units-now", "300")
    assert code == 1 and "ERROR: no open session of this runtime" in out and nothing_started()
    env.session = M.session_begin(env.drive, "300", "2026-12-26T10:00:00-05:00")
    # 1: a todo4 process still runs here: nothing is written
    real = M.processes_here
    monkeypatch.setattr(M, "processes_here", lambda: ["p0"])
    code, out = run_tool("start", "l3_b524288", "--units-now", "300")
    assert code == M.EXIT_REFUSED and "a todo4 process still runs here: ['p0']" in out
    assert len(session_now(env)["readings"]) == 1 and items_of(env) == []
    monkeypatch.setattr(M, "processes_here", real)
    # 3: no setup in this runtime
    assert_refused(env, "l3_b524288", "300", "3", "no complete setup record of this runtime")
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.setup(env.drive)["status"] == "complete"
    # 4: not next_step's group
    item, _ = assert_refused(env, "l3_b65536", "300", "4", "next_step does not start l3_b65536: it says start "
                             "l3_b524288")
    assert item["cost_check"] is None
    # 5: the GPU of this runtime is not an A100
    monkeypatch.setenv("EXP07_FAKE_GPU", L4)
    assert_refused(env, "l3_b524288", "300", "5", "GPU: production runs on the A100 only")
    monkeypatch.setenv("EXP07_FAKE_GPU", A100)
    assert nothing_started()
    # a name that is not a group: nothing is read or written
    n = len(session_now(env)["readings"])
    code, out = run_tool("start", "l3_b4096", "--units-now", "300")
    assert code == 1 and "ERROR: " in out and len(session_now(env)["readings"]) == n
    with pytest.raises(SystemExit):
        M.parse(["start", "l3_b524288"])


def put_closed_session(drive, used, sid="20261225T000000Z"):
    """A closed CPU session of production that used `used` units."""
    TC.drive_write(TC.session_path(drive, sid), C.json_text(dict(
        session_id=sid, runtime_id="old", closed=True, gpu_kind=None, purchases=[], items=[],
        readings=[dict(kind="start", units="600", at="t", epoch=1.0),
                  dict(kind="end", units=str(Decimal(600) - Decimal(used)), at="t", epoch=2.0)])))


def test_08_d_step_6_the_cost(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    # 261.75 used before + 78.5 = 340.25: over 340
    put_closed_session(env.drive, "261.75")
    item, out = assert_refused(env, "l3_b524288", "300", "6", "the cost check: 340.25 is over 340")
    assert "cost: used 261.75 + remaining 78.50 = 340.25 (limit 340): OVER" in out
    rows = item["cost_check"]["rows"]
    assert item["cost_check"]["ok"] is False and len([r for r in rows if r["kind"] == "group"]) == 15
    assert [r for r in rows if r["kind"] == "sessions"][0]["left"] == 9 and nothing_started()
    # at exactly 340 (261.5 + 78.5) it starts
    TC.session_path(env.drive, "20261225T000000Z").unlink()
    put_closed_session(env.drive, "261.5")
    pid, spec, text = start_ok(units="300")
    assert "= 340.00 (limit 340): ok" in text


def test_08_e_step_6_buy_units_first(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path, units="5")
    item, out = assert_refused(env, "l3_b524288", "3.5", "6", "the units left now 3.5 are fewer than l3_b524288's "
                               "counted 4.0: buy units first")
    assert item["cost_check"]["ok"] is True and nothing_started()
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    start_ok(units="4")


def test_08_f_step_8_the_drive_quota(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    env.fake.quota["usage"] = str(350 * GB)
    assert_refused(env, "l3_b524288", "300", "8", "Drive's storageQuota usage 350000000000 bytes is 350000000000 or "
                   "more")
    env.fake.quota["usage"] = "not a number"
    assert_refused(env, "l3_b524288", "300", "8", "Drive's storageQuota usage could not be read")
    env.fake.quota.pop("usage")
    assert_refused(env, "l3_b524288", "300", "8", "storageQuota.usage cannot be read")
    env.fake.quota["usage"] = str(350 * GB - 1)
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    pid, spec, text = start_ok()
    assert json.loads((C.supervisor_root() / f"process_{pid}" / "inputs.json").read_text())[
        "drive_usage_bytes"] == 350 * GB - 1
    assert items_of(env)[-1]["drive"]["usageInDrive"] == "1000" and items_of(env)[-1]["drive"][
        "usageInDriveTrash"] == "10"


def test_08_g_step_10_the_input_files_again(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    path = TC.exp07_drive() / I4.INPUT_FILES["target"]["path"]
    path.write_text(path.read_text() + " ")
    item, _ = assert_refused(env, "l3_b524288", "300", "10", "the input files: target: ")
    assert "has SHA-256" in item["reason"] and env.inputs["target"]["sha256"] in item["reason"]
    assert nothing_started()


# ============================================================================= setup's additions (sec. 4.2)

def test_08_h_setup_records_the_inputs_the_quota_the_disk_and_pip_freeze(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rec = env.setup
    assert rec["record_id"] == "exp07-todo4-setup_a100_a1" and rec["status"] == "complete"
    assert rec["inputs"] == {n: dict(path=s["path"], sha256=s["sha256"]) for n, s in env.inputs.items()}
    assert rec["production_values"] == norm(values_now()) and rec["sources"] == norm(values_now())["sources"]
    assert rec["cost_table_sha256"] == env.inputs["cost_table"]["sha256"]
    assert rec["drive_usage_bytes"] == 2000 and rec["storage_quota"]["usageInDriveTrash"] == "10"
    assert rec["free_disk_bytes"] > 0 and rec["drive_limit_bytes"] == 350 * GB and rec["disk_min_bytes"] == 40 * GB
    assert rec["pip_freeze"]["stage3"] is None and rec["pip_freeze"]["same"] is None
    assert any("pip freeze" in n and "noted, not refused" in n for n in rec["notes"])
    # stage 3's setup record with the same pip freeze: no note; another: a note, not a refusal
    for sha, same in ((rec["probe"]["pip_freeze_sha256"], True), ("0" * 64, False)):
        folder = TC.exp07_drive() / "todo3" / "exp07-todo3-setup_a100_a1"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "record.json").write_text(json.dumps(dict(record_id=folder.name, role="setup", gpu="a100",
                                                            status="complete", probe=dict(pip_freeze_sha256=sha))))
        code, out = run_tool("setup")
        assert code == 0, out
        new = M.this_setup(env.drive)
        assert new["pip_freeze"]["same"] is same and new["pip_freeze"]["stage3_record"] == folder.name
        assert any("pip freeze" in n for n in new["notes"]) is (not same)
    assert "input target: todo3/decisions/target.json (" in out
    # Drive at the limit: setup fails
    env.fake.quota["usage"] = str(350 * GB)
    code, out = run_tool("setup")
    last = M.records(env.drive, "setup")[-1][1]
    assert code == 1 and last["status"] == "failed" and "is 350000000000 or more" in last["error"]
    # an input file of another SHA-256: setup fails
    env.fake.quota["usage"] = "5"
    path = TC.exp07_drive() / I4.INPUT_FILES["cost_table"]["path"]
    path.write_text(path.read_text() + "\n")
    code, out = run_tool("setup")
    assert code == 1 and "cost_table: " in out and "not " in out
    # an L4 runtime: refused
    monkeypatch.setenv("EXP07_FAKE_GPU", L4)
    code, out = run_tool("setup")
    assert code == M.EXIT_REFUSED and "setup runs on the A100 runtime only" in out


# ============================================================================= item 9: the trash

def blanked_run(drive, rid, *, at=None, ok=True, slots=True, status="complete"):
    """A run on Drive whose state_index.jsonl has its slot rows and the blank row (train_exp07's form)."""
    folder = Path(drive) / rid
    (folder / "resume").mkdir(parents=True, exist_ok=True)
    (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status=status)))
    rows = [dict(step=1, slot="a", at="2026-12-26T00:00:01Z"), dict(step=2, slot="b", at="2026-12-26T00:00:02Z")] \
        if slots else []
    rows.append(dict(kind="blank", step=3, at=at or C.iso(),
                     files=[dict(where="mirror", file="resume/state_a.pt", result="ok" if ok else "failed"),
                            dict(where="mirror", file="resume/state_b.pt", result="ok")]))
    (folder / "state_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def test_09_a_the_production_wait_and_no_candidate():
    assert M.TIMES4 == dict(TRASH_WAIT_S=600.0, TRASH_EVERY_S=10.0)  # todo4.md 止める条件 6: 10 minutes


def test_09_b_the_first_complete_blanked_run_is_read_once_after_its_wait(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    n = len(env.fake.queries)  # setup's quota reading looked for MyDrive/optim-cbs/exp07
    assert M.trash_step(env.drive, env.setup) == dict(skipped="no complete run has its resume slots blanked yet")
    assert len(env.fake.queries) == n and not M.trash_dir(env.drive).exists()
    r1, r2 = rid_of(3, 524288, 4), rid_of(3, 524288, 5)
    blanked_run(env.drive, rid_of(3, 524288, 6), status="nonfinite")  # not complete
    blanked_run(env.drive, rid_of(3, 524288, 7), ok=False)  # a blank file not ok
    blanked_run(env.drive, rid_of(3, 524288, 8), slots=False)  # no slot rows
    blanked_run(env.drive, r2, at="2026-12-26T00:00:05Z")
    blanked_run(env.drive, r1, at=C.iso())
    assert [c[1] for c in M.blank_candidates(env.drive)] == [r2, r1]
    # the first blank's time + the wait: r2's was long ago, so no wait; trashed files of another folder are not read
    env.fake.page = 1
    env.fake.trash = [dict(name="state_a.pt", size=5, trashedTime="t", parent=f"optim-cbs/exp07/todo4/{r1}/resume")]
    env.fake.quota["usageInDriveTrash"] = "25"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rec = M.trash_step(env.drive, env.setup)
    assert rec["run_id"] == r2 and rec["folder_id"] == f"optim-cbs/exp07/todo4/{r2}/resume" and rec["found"] == 0
    assert rec["files"] == [] and rec["wait_s"] == 0.3 and rec["waited_s"] < 0.3 and rec["blank"]["kind"] == "blank"
    assert rec["usage_in_drive_trash"] == dict(setup="10", now="25", diff=15, setup_record=env.setup["record_id"])
    assert f"'{rec['folder_id']}' in parents and trashed = true" in env.fake.queries
    saved = json.loads((M.trash_dir(env.drive) / rec["file"]).read_text())
    assert saved["found"] == 0 and saved["run_id"] == r2 and rec["file"].startswith("trash_")
    # read once: the next start does not read again
    n = len(env.fake.queries)
    assert M.trash_step(env.drive, env.setup) == dict(skipped="read already", file=rec["file"])
    assert len(env.fake.queries) == n


def test_09_c_a_trashed_file_refuses_and_every_page_is_read(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = rid_of(3, 524288, 4)
    soon = C.iso(C.utc_now() + datetime.timedelta(seconds=1))
    blanked_run(env.drive, rid, at=soon)  # blanked a second from now: more than the wait (0.3 s here) is waited
    parent = f"optim-cbs/exp07/todo4/{rid}/resume"
    env.fake.page = 1
    env.fake.trash = [dict(name=f"state_{x}.pt", size=10 + i, trashedTime="t", parent=parent)
                      for i, x in enumerate("aab")]
    out = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(out), pytest.raises(C.Refused, match=f"3 trashed files have {rid}/resume"):
        M.trash_step(env.drive, env.setup)
    assert time.time() - t0 >= 0.3 and "waiting for the trash reading of " in out.getvalue()
    saved = json.loads(next(M.trash_dir(env.drive).glob("trash_*.json")).read_text())
    assert saved["found"] == 3 and [f["name"] for f in saved["files"]] == ["state_a.pt", "state_a.pt", "state_b.pt"]
    assert saved["waited_s"] >= 0.3 and saved["blank_epoch"] == TC.utc_epoch(soon)
    # the reading stays: every later start refuses without reading
    n = len(env.fake.queries)
    with pytest.raises(C.Refused, match="found 3 files in"):
        M.trash_step(env.drive, env.setup)
    assert len(env.fake.queries) == n
    # through start: step 7, in the session
    item, _ = assert_refused(env, "l3_b524288", "300", "7", "found 3 files in")
    assert nothing_started()


def test_09_d_an_api_failure_refuses_and_writes_no_reading(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    blanked_run(env.drive, rid_of(3, 524288, 4), at="2026-12-26T00:00:00Z")
    env.fake.fail = RuntimeError("the API is down (a test)")
    with pytest.raises(C.Refused, match=r"the trash could not be read through the Drive API \(RuntimeError: the API"):
        M.trash_step(env.drive, env.setup)
    assert not M.trash_dir(env.drive).exists()
    env.fake.fail = None
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    pid, spec, text = start_ok()
    item = items_of(env)[-1]
    assert item["trash"]["found"] == 0 and item["trash"]["run_id"] == rid_of(3, 524288, 4)


# ============================================================================= item 10: the local checkpoints

def ended_process(pid, run_ids, *, runtime=None, status="ended"):
    pdir = C.supervisor_root() / f"process_{pid}"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "process.json").write_text(json.dumps(dict(
        process_id=pid, group=I4.GROUP, status=status, runtime_id=runtime or C.runtime_id(), supervisor_pid=None,
        run_ids=run_ids)))


def local_ckpt(rid, name, data):
    p = C.runs_root() / rid / "ckpt" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def mirror_rows(rid, rows):
    with open(C.runs_root() / rid / "mirror_log.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_10_a_the_copied_checkpoints_of_ended_processes_are_deleted_and_nothing_else(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    r1, r2, r3, r4 = (rid_of(3, 524288, p) for p in (4, 5, 6, 7))
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    a = local_ckpt(r1, "step0000003.pt", b"a" * 10)
    b = local_ckpt(r1, "step0000006.pt", b"b" * 10)
    c = local_ckpt(r1, "step0000009.pt", b"c" * 10)
    d = local_ckpt(r1, "step0000012.pt", b"d" * 10)
    slot = C.runs_root() / r1 / "resume" / "state_a.pt"
    slot.parent.mkdir(parents=True)
    slot.write_bytes(b"s" * 10)
    mirror_rows(r1, [dict(file="ckpt/step0000003.pt", step=3, size=10, sha256=sha(b"a" * 10), seconds=0.1, result="ok"),
                     dict(file="ckpt/step0000006.pt", step=6, size=10, sha256=sha(b"b" * 10), seconds=0.1, result="ok"),
                     dict(file="ckpt/step0000006.pt", step=6, size=10, sha256=sha(b"b" * 10), seconds=0.1,
                          result="mismatch"),
                     dict(file="ckpt/step0000012.pt", step=12, size=10, sha256=sha(b"x"), seconds=0.1, result="ok"),
                     dict(file="resume/state_a.pt", step=1, mode="inplace", size=10, sha256=sha(b"s" * 10),
                          seconds=0.1, result="ok")])
    on_drive = Path(env.drive) / r1 / "ckpt" / "step0000003.pt"
    on_drive.parent.mkdir(parents=True)
    on_drive.write_bytes(b"a" * 10)
    e = local_ckpt(r2, "step0000003.pt", b"e" * 10)  # another runtime's process
    mirror_rows(r2, [dict(file="ckpt/step0000003.pt", step=3, size=10, sha256=sha(b"e" * 10), result="ok")])
    f = local_ckpt(r3, "step0000003.pt", b"f" * 10)  # a process still running
    mirror_rows(r3, [dict(file="ckpt/step0000003.pt", step=3, size=10, sha256=sha(b"f" * 10), result="ok")])
    g = local_ckpt(r4, "step0000003.pt", b"g" * 10)  # a run of no ended process
    mirror_rows(r4, [dict(file="ckpt/step0000003.pt", step=3, size=10, sha256=sha(b"g" * 10), result="ok")])
    ended_process("p1", [r1])
    ended_process("p2", [r2], runtime="another")
    ended_process("p3", [r3], status="running")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rec = M.delete_local_checkpoints(env.drive)
    assert not a.exists() and all(p.exists() for p in (b, c, d, e, f, g, slot, on_drive))
    assert [(x["path"], x["size"], x["sha256"], x["run_id"], x["process_id"]) for x in rec["deleted"]] == [
        (str(a), 10, sha(b"a" * 10), r1, "p1")]
    assert rec["deleted"][0]["row"]["result"] == "ok" and rec["bytes_deleted"] == 10
    assert [(Path(x["path"]).name, x["reason"]) for x in rec["kept"]] == [
        ("step0000006.pt", "the last row is mismatch"), ("step0000009.pt", "no mirror_log row"),
        ("step0000012.pt", "another SHA-256")]
    saved = json.loads((M.deletions_dir(env.drive) / rec["file"]).read_text())
    assert saved["deleted"] == rec["deleted"] and saved["kept"] == rec["kept"] and saved["runtime_id"] == C.runtime_id()
    assert "local checkpoints: 1 deleted (10 bytes), 3 kept" in out.getvalue()
    # nothing left to delete: nothing written
    files = sorted(M.deletions_dir(env.drive).iterdir())
    with contextlib.redirect_stdout(io.StringIO()):
        again = M.delete_local_checkpoints(env.drive)
    assert again["deleted"] == [] and len(again["kept"]) == 3 and len(list(M.deletions_dir(env.drive).iterdir())) == \
        len(files) + 1


def test_10_b_start_deletes_first_then_refuses_below_40_gb(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = rid_of(3, 524288, 4)
    a = local_ckpt(rid, "step0000003.pt", b"a" * 10)
    mirror_rows(rid, [dict(file="ckpt/step0000003.pt", step=3, size=10, sha256=hashlib.sha256(b"a" * 10).hexdigest(),
                           result="ok")])
    ended_process("p1", [rid])
    monkeypatch.setattr(M, "free_disk_bytes", lambda: 40 * GB - 1)
    item, out = assert_refused(env, "l3_b524288", "300", "9", "the local disk has 39999999999 bytes free, less than "
                               "40000000000")
    assert not a.exists() and len(list(M.deletions_dir(env.drive).glob("deleted_*.json"))) == 1
    assert "local disk free: 39999999999 bytes (stop below 40000000000)" in out
    assert [p.name for p in C.supervisor_root().glob("process_*")] == ["process_p1"]
    monkeypatch.setattr(M, "free_disk_bytes", lambda: 40 * GB)
    fake_group(monkeypatch, tmp_path, FAKE_STOP)
    pid, spec, text = start_ok()
    assert items_of(env)[-1]["free_disk_bytes"] == 40 * GB and items_of(env)[-1]["local_deletions"]["deleted"] == []


# ============================================================================= item 11: the supervisor

FAKE_SUP = FAKE_HEAD + r'''
R0, R9, R1, R2 = (os.environ["EXP07_TEST_RID_" + k] for k in ("R0", "R9", "R1", "R2"))
row(kind="classified", run_id=R0, status="interrupted", evidence=dict(rule="the heartbeat is old (a test)"))
row(kind="resume_refused", run_id=R9, dir="d", slots=[])
print("exp07_resume_select: " + json.dumps(dict(run_id=R0, chosen="b", slots=[dict(slot="a", step=1, ok=True),
                                                                            dict(slot="b", step=2, ok=True)])),
      flush=True)
row(kind="resume", run_id=R0, slot="b", reason="the test's resume")
local(R0, "config.json", dict(settings_sha256="x"))
time.sleep(1.0)
local(R0, "end.json", dict(run_id=R0, status="complete", stop_reason="target_reached", steps=3, S={"raw": 2.5},
                           resume=dict(n=1, step=2)))
time.sleep(0.5)
r1 = run_row(R1, 3, role="seed2", common_step=2)
row(**r1)
local(R1, "config.json", dict(settings_sha256=r1["settings_sha256"]))
(OUT / R1 / "mirror_log.jsonl").write_text(json.dumps(dict(file="ckpt/step0000002.pt", step=2, size=5, sha256="s",
                                                           seconds=0.1, result="ok")) + "\n")
time.sleep(1.0)
local(R1, "end.json", dict(run_id=R1, status="complete", stop_reason="max_steps", steps=3, S={"raw": None},
                           common=dict(step=2, reached=True, crossed_by_common_step=False, extended=True)))
time.sleep(0.5)
r2 = run_row(R2, 3, role="after", index=0)
row(**r2)
local(R2, "config.json", dict(settings_sha256="another"))
time.sleep(1.0)
row(kind="classified", run_id=R2, status="tool_error",
    evidence=dict(rule="a local run folder without end.json after the process", exit_code=1))
row(kind="process_end", exit_code=1, ended_by="trained", stopped="exit 1", error=None)
EXIT = 1
'''

FAKE_NOEND = FAKE_HEAD + r'''
R1 = os.environ["EXP07_TEST_RID_R1"]
r1 = run_row(R1, 4)
row(**r1)
local(R1, "config.json", dict(settings_sha256=r1["settings_sha256"]))
time.sleep(1.0)
EXIT = 2
'''

FAKE_LONG = FAKE_HEAD + r'''
R1 = os.environ["EXP07_TEST_RID_R1"]
r1 = run_row(R1, 4)
row(**r1)
local(R1, "config.json", dict(settings_sha256=r1["settings_sha256"]))
time.sleep(60)
'''


def test_11_a_the_ledgers_from_the_group_processs_rows(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rids = dict(R0=rid_of(3, 524288, 5), R9=rid_of(3, 524288, 6), R1=rid_of(3, 524288, 3, seed=2),
                R2=rid_of(3, 524288, 3, seed=2, aux="0p500"))
    for k, v in rids.items():
        monkeypatch.setenv(f"EXP07_TEST_RID_{k}", v)
    put_ledger(env.drive, rids["R0"], "running", runtime_id="lost", heartbeats=[dict(at="t", epoch=1.0)])
    put_ledger(env.drive, rids["R9"], "interrupted")
    fake_group(monkeypatch, tmp_path, FAKE_SUP)
    pid, spec, text = start_ok()
    led = {k: json.loads(TC.ledger_path(env.drive, v).read_text()) for k, v in rids.items()}
    for k, v in rids.items():  # Drive's ledger is the local one
        assert TC.ledger_path(env.drive, v).read_bytes() == (C.supervisor_root() / v / "ledger.json").read_bytes(), k
    # R0: the old running ledger closed as interrupted by the classified row, opened again at the chosen slot
    r0 = led["R0"]
    assert r0["status"] == "complete" and r0["classify_evidence"] == dict(rule="the heartbeat is old (a test)")
    assert len(r0["segments"]) == 2 and r0["segments"][1]["process_id"] == pid and r0["segments"][1]["status"] == \
        "complete"
    assert len(r0["resumes"]) == 1 and r0["resumes"][0]["reopened_from"] == "interrupted"
    assert r0["resumes"][0]["select"]["chosen"] == "b" and r0["resumes"][0]["resume_row"]["kind"] == "resume"
    assert r0["end"]["resume"] == dict(n=1, step=2) and len(r0["heartbeats"]) >= 2
    # R9: the refused resume is added to its old ledger, which stays interrupted
    r9 = led["R9"]
    assert r9["status"] == "interrupted" and len(r9["resume_refused"]) == 1
    assert r9["resume_refused"][0]["row"]["kind"] == "resume_refused" and r9["resume_refused"][0]["process_id"] == pid
    # R1: a new ledger from its run row, with the group's fields; closed at its end.json with common
    r1 = led["R1"]
    TC.check_required(r1)
    assert (r1["group_id"], r1["line"], r1["batch"], r1["role"], r1["point"], r1["index"], r1["attempt"]) == (
        I4.group_id(3, 524288), 3, 524288, "seed2", 3, None, 1)
    assert r1["settings_sha256"] == r1["optimizer_config_hash"] == "set-" + rids["R1"][-12:]
    assert r1["settings_sha256_matches"] is True and r1["common_step"] == 2 and r1["tokens_per_update"] == SEQ
    assert r1["drive_estimate"] == dict(usage=0, copied=0, estimate=0, limit=350 * GB, run_ids=[])
    assert r1["method"] == I4.I3.method("ns5", 0.95) and r1["group_process"] == spec["group_process"]
    assert r1["status"] == "complete" and r1["end"]["common"] == dict(step=2, reached=True,
                                                                     crossed_by_common_step=False, extended=True)
    assert len(r1["heartbeats"]) >= 1 and r1["wandb_status"] == "not_attempted" and r1["session_id"] == \
        env.session["session_id"]
    assert r1["cost_check"]["ok"] is True and r1["inputs"] == env.setup["inputs"]
    # R2: no end.json, this process's classified row
    r2 = led["R2"]
    assert r2["status"] == "tool_error" and r2["settings_sha256_matches"] is False and r2["index"] == 0
    assert r2["status_note"] == "the group process classified it: a local run folder without end.json after the " \
                                "process" and r2["classified_row"]["status"] == "tool_error" and r2["exit_code"] == 1
    # the process: its rows' end, the run ids, the mirror log on Drive
    assert spec["process_end"]["ended_by"] == "trained" and spec["process_end"]["exit_code"] == 1
    assert sorted(spec["run_ids"]) == sorted(rids.values()) and spec["error"] is None
    assert (Path(env.drive) / rids["R1"] / "supervisor" / f"mirror_log_{pid}.jsonl").read_bytes() == \
        (C.runs_root() / rids["R1"] / "mirror_log.jsonl").read_bytes()
    log = (C.supervisor_root() / f"process_{pid}" / "supervisor.log").read_text()
    assert "group process end: ended_by trained, exit code 1" in log and "the resume was refused" in log
    # watch, after the end: the group, the last row, the counts and the end
    code, out = run_tool("watch", "--process", pid)
    assert code == 0 and f"{I4.group_id(3, 524288)} process {pid}: ended, supervisor gone" in out
    assert "last row process_end ended_by trained; runs complete 1, tool_error 1" in out
    assert "group process end: ended_by trained, exit code 1" in out and "next: todo4_run.py next" in out
    assert "loss" not in out
    assert run_tool("finish-check") == (0, "OK\n")


def test_11_b_no_process_end_row_and_a_run_without_end_json(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = rid_of(3, 524288, 4)
    monkeypatch.setenv("EXP07_TEST_RID_R1", rid)
    fake_group(monkeypatch, tmp_path, FAKE_NOEND)
    pid, spec, text = start_ok()
    led = json.loads(TC.ledger_path(env.drive, rid).read_text())
    assert led["status"] == "tool_error" and led["status_note"] == "the process ended (exit code 2) without the " \
                                                                   "run's end.json"
    assert spec["process_end"] is None and spec["process_end_note"] == "no process_end row of this group process in " \
                                                                       "plan.jsonl"
    assert "group process end: none (no process_end row)" in (C.supervisor_root() / f"process_{pid}" /
                                                              "supervisor.log").read_text()


def test_11_c_a_stop_request_ends_the_run_stopped_by_user(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = rid_of(3, 524288, 4)
    monkeypatch.setenv("EXP07_TEST_RID_R1", rid)
    fake_group(monkeypatch, tmp_path, FAKE_LONG)
    code, text = run_tool("start", "l3_b524288", "--units-now", "300")
    assert code == 0, text
    pid = pid_of(text)
    local = C.supervisor_root() / rid / "ledger.json"
    t0 = time.time()
    while not (local.exists() and json.loads(local.read_text())["status"] == "running"):
        assert time.time() - t0 < 60, "the ledger did not open"
        time.sleep(0.1)
    code, out = run_tool("stop", "--run-id", rid)
    assert code == 0 and "the group stops for a talk (todo4.md 止める条件 1)" in out
    spec = wait_ended(pid, timeout=120)
    led = json.loads(TC.ledger_path(env.drive, rid).read_text())
    assert led["status"] == "stopped_by_user" and len(led["stop_requests_accepted"]) == 1
    assert spec["process_end"] is None


def test_11_d_the_supervisor_never_reads_the_drive_api():
    tree = ast.parse((EXP / "todo4_run.py").read_text())
    sup = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Supervisor")
    names = {n.id for n in ast.walk(sup) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(sup)
                                                                         if isinstance(n, ast.Attribute)}
    for bad in ("api_service", "drive_quota", "api_folder", "api_list", "trash_step", "quota_reading",
                "drive_api_folder", "googleapiclient"):
        assert bad not in names, bad
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    sv = [n for n in ast.walk(main) if isinstance(n, ast.If) and "supervise" in ast.unparse(n.test)]
    assert len(sv) == 1 and ast.unparse(sv[0].body[0]) == "return Supervisor(args.process).run()"


# ============================================================================= item 14: the summary

def run_on_drive(drive, rid, *, gid, role="point", point=4, deterministic=False, wandb="ok", status="complete"):
    folder = Path(drive) / rid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(dict(deterministic=dict(enabled=deterministic))))
    (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status=status)))
    sup = folder / "supervisor"
    sup.mkdir(exist_ok=True)
    (sup / "mirror_log_p1.jsonl").write_text(json.dumps(dict(file="val.jsonl", result="ok")) + "\n")
    put_ledger(drive, rid, status, group_id=gid, role=role, point=point, wandb_status=wandb,
               resumes=[dict(select=dict(chosen="b"))])


def summary_records(env):
    """Production finished by hand: every group of the three lines done (rule 13 adds nothing), the decisions
    written by decide, one start per group with its cost row and Drive reading, a run of line 3/524,288 with its
    ledger, a trash reading that found nothing, a drivecheck that matched and W&B ok."""
    for line in I4.LINE_ORDER:
        for b in I4.BASE_BATCHES:
            aux = aux_runs(NO_ADD[b]) if (line, b) in I4.AUX_ALWAYS else []
            fc = FC_PASS if (line, b) == I4.FIRST_CHECK_GROUP else None
            plan = [dict(kind="process_start", process=f"g{line}{b}", at="t", runtime_id="r"),
                    dict(kind="run", run_id=rid_of(3, 524288, 4), process=f"g{line}{b}",
                         drive_estimate=dict(usage=0, copied=0, estimate=0, limit=350 * GB, run_ids=[]))
                    if (line, b) == I4.FIRST_CHECK_GROUP else dict(kind="stop", process=f"g{line}{b}"),
                    dict(kind="process_end", process=f"g{line}{b}", ended_by="stop", exit_code=0)]
            put_group(env.drive, (line, b), "done", result(S_WALK, s1=NO_ADD[b], s2=NO_ADD[b], aux=aux,
                                                            first_check=fc), plan=plan)
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.decide(env.drive) == 0
    sess = session_now(env)
    t = sess["readings"][-1]["epoch"]
    units = Decimal("300")
    for k, line_b in enumerate([(line, b) for line in I4.LINE_ORDER for b in I4.BASE_BATCHES]):
        gid = I4.group_id(*line_b)
        sess["readings"].append(dict(kind="group_start", units=str(units), at=f"t{k}", epoch=t + 1 + k, group_id=gid,
                                     process_id=f"p{k}"))
        sess["items"].append(dict(item=f"start {gid}", group_id=gid, process_id=f"p{k}", at=f"2026-12-26T1{k:02d}",
                                  cost_check=dict(rows=[dict(kind="group", line=line_b[0], batch=line_b[1],
                                                             counted="2")]),
                                  drive=dict(usage=1000 + k, read_at=f"t{k}")))
        units -= 2
    sess["readings"].append(dict(kind="units", units=str(units), at="tz", epoch=t + 100))
    TC.save_session(env.drive, sess)
    rid = rid_of(3, 524288, 4)
    run_on_drive(env.drive, rid, gid=I4.group_id(3, 524288))
    tr = M.trash_dir(env.drive)
    tr.mkdir(parents=True)
    (tr / "trash_20261226T000000Z.json").write_text(json.dumps(dict(run_id=rid, found=0, usage_in_drive_trash={})))
    for role in ("setup", "drivecheck"):
        for folder, rec in M.records(env.drive, role):
            TC.drive_write(folder / "record.json", C.json_text(dict(rec, wandb_status="ok")))
    folder, k = M.new_record_folder(env.drive, "drivecheck", "cpu")
    TC.drive_write(folder / "record.json", C.json_text(dict(
        record_id=folder.name, role="drivecheck", status="complete", at="2026-12-27T00:00:00Z", runs=[rid],
        runs_checked=[rid], runs_not_checkable=[], files=[dict(run_id=rid, file="val.jsonl", result="match")],
        per_run={rid: dict(files=1, match=True)}, checked_all_match=True, wandb_status="ok")))
    return rid


def check_now(drive):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert K.main(["--drive", str(drive)]) == 0
    base = re.search(r"^written: (\S+)\.json and ", out.getvalue(), re.M).group(1)
    return json.loads(Path(base + ".json").read_text()), Path(base + ".md").read_text(), out.getvalue()


def test_14_a_the_summary_of_a_finished_production(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = summary_records(env)
    res, md, out = check_now(env.drive)
    assert res["all_passed"] is True, json.dumps(res["criteria"], indent=1)
    assert sorted(res["criteria"]) == ["1", "2", "3", "4", "5"]
    assert res["criteria"]["1"] == dict(passed=True, not_done=[], unreached=[])
    assert all(d["same"] is True for d in res["decisions"].values() if d["due"])
    assert [n for n, d in res["decisions"].items() if d["written"]] == ["first_check", "aux_rule", "stopping_check",
                                                                        "rule13_l3", "rule13_l2", "rule13_l1"]
    assert res["first_check"]["ratio"] == "1" and res["first_check"]["passed"] is True
    assert res["runs"][rid]["deterministic"] == {"config.json": False} and res["runs"][rid]["resumes"] == ["b"]
    assert res["runs"][rid]["drive_estimates"] == [dict(kind="run", usage=0, copied=0, estimate=0, limit=350 * GB,
                                                        run_ids=[])]
    u = res["units"]
    assert u["used"] == "24" and u["limit"] == "340" and u["passed"] is True
    assert u["groups"][I4.group_id(3, 524288)] == dict(estimate_at_first_start="2", first_start_at="2026-12-26T100",
                                                       starts=1, actual="2")
    assert res["criteria"]["4"]["passed"] is True and res["trash"][0]["found"] == 0
    assert [p["ended_by"] for p in res["groups"]["l3_b524288"]["processes"]] == ["stop"]
    assert res["reference_65536"]["stage2"] == K.UNREADABLE and "FileNotFoundError" in res["reference_65536"][
        "stage2_error"]
    assert [p["point"] for p in res["reference_65536"]["points"]] == [4, 5]
    assert "# exp07 TODO4 まとめ" in md and "- すべて満たす: True" in md and "$S_2$" in md and "\u2014" not in md
    assert "| l3_b524288 | yes | done | - | 3 (900) | 900 |" in md
    # a second summary never overwrites the first
    res2, _, out2 = check_now(env.drive)
    assert len(list((Path(env.drive) / "check").glob("todo4_*.json"))) == 2


def test_14_b_each_criterion_fails_on_its_own(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = summary_records(env)
    # 2: a written decision that is not the value computed again
    path = M.decision_path(env.drive, "rule13_l2")
    raw = path.read_text()
    rec = json.loads(raw)
    rec["value"]["added"] = [32768]
    path.write_text(json.dumps(rec))
    res, _, _ = check_now(env.drive)
    assert res["criteria"]["2"] == dict(passed=False, bad=["rule13_l2: not the value computed again"])
    assert res["criteria"]["1"]["passed"] is False  # line 2's 32,768 is planned now and not started
    path.write_text(raw)
    # 3: a config in the deterministic mode
    (Path(env.drive) / rid / "config.json").write_text(json.dumps(dict(deterministic=dict(enabled=True))))
    res, _, _ = check_now(env.drive)
    assert res["criteria"]["3"]["passed"] is False and res["criteria"]["3"]["marked"] == [
        f"{rid}: config.json deterministic.enabled True"]
    (Path(env.drive) / rid / "config.json").write_text(json.dumps(dict(deterministic=dict(enabled=False))))
    # 4: a Drive reading at the limit; a trash reading that found a file
    tr = M.trash_dir(env.drive) / "trash_20261226T000001Z.json"
    tr.write_text(json.dumps(dict(run_id=rid, found=1)))
    res, _, _ = check_now(env.drive)
    assert res["criteria"]["4"]["passed"] is False and res["criteria"]["4"]["trash_found"] == [
        "trash_20261226T000001Z.json: 1"]
    tr.unlink()
    # 5: a run not on W&B
    led = json.loads(TC.ledger_path(env.drive, rid).read_text())
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(dict(led, wandb_status="failed")))
    res, _, _ = check_now(env.drive)
    assert res["criteria"]["5"]["passed"] is False and res["criteria"]["5"]["wandb_missing"] == [rid]
    assert [k for k, v in res["criteria"].items() if not v["passed"]] == ["5"]
    # 1: a group not done; a process without its process_end row is reported as ない
    gdir = M.group_dir(env.drive, I4.group_id(1, 131072))
    st = json.loads((gdir / "state.json").read_text())
    (gdir / "state.json").write_text(json.dumps(dict(st, state="ask")))
    with open(gdir / "plan.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="process_start", process="gx", at="t2", runtime_id="r")) + "\n")
    res, md, _ = check_now(env.drive)
    assert res["criteria"]["1"]["not_done"] == ["l1_b131072: ask"]
    assert [p["ended_by"] for p in res["groups"]["l1_b131072"]["processes"]] == ["stop", "ない"]


def test_14_c_units_over_340_only_by_the_last_groups_excess(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    summary_records(env)
    sess = session_now(env)
    t = sess["readings"][-1]["epoch"]
    # 316 more units after the last group's start: 340 + 0 over, all of it the last group's (actual 318 vs 2)
    sess["readings"].append(dict(kind="units", units=str(Decimal(sess["readings"][-1]["units"]) - 316), at="ty",
                                 epoch=t + 1))
    TC.save_session(env.drive, sess)
    res, _, _ = check_now(env.drive)
    u = res["units"]
    assert u["used"] == "340" and u["passed"] is True
    sess["readings"][-1]["units"] = str(Decimal(sess["readings"][-1]["units"]) - 10)
    TC.save_session(env.drive, sess)
    res, _, _ = check_now(env.drive)
    u = res["units"]
    assert u["used"] == "350" and u["last_group"] == I4.group_id(1, 131072) and u["last_actual_over_estimate"] == "326"
    assert u["passed"] is True  # 10 over, the last group's actual 328 minus its 2
    # an earlier group's excess is not the last group's
    sess["items"][0]["cost_check"]["rows"][0]["counted"] = "2"
    sess["items"][-1]["cost_check"]["rows"][0]["counted"] = "325"
    TC.save_session(env.drive, sess)
    res, _, _ = check_now(env.drive)
    assert res["units"]["last_actual_over_estimate"] == "3" and res["units"]["passed"] is False
    assert res["criteria"]["4"]["passed"] is False


def test_14_d_the_reference_of_stage_2s_65536_run(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    summary_records(env)
    folder = TC.exp07_drive() / "todo2" / "exp07-todo2-ewa65k_t_a1"
    folder.mkdir(parents=True)
    rows = [dict(step=0, kinds=["initial"], versions={"raw": dict(loss=10.0), "ewa0.9:restore": None}),
            dict(step=100, kinds=["grid"], versions={"raw": dict(loss=4.0), "ewa0.9:restore": dict(loss=4.1)}),
            dict(step=150, kinds=["extra"], versions={"raw": dict(loss=3.0), "ewa0.9:restore": dict(loss=3.0)}),
            dict(step=200, kinds=["grid"], versions={"raw": dict(loss=3.8), "ewa0.9:restore": dict(loss=3.9)})]
    (folder / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res, md, _ = check_now(env.drive)
    ref = res["reference_65536"]["stage2"]
    assert ref["run_id"] == "exp07-todo2-ewa65k_t_a1" and ref["L_star"] == float(L_STAR)
    assert set(ref["crossing"]) == {"raw", "ewa0.9:restore"} and ref["crossing"]["raw"] is not None
    assert ref["crossing"] == {v: K.crossing_step(sorted((r["step"], r["versions"][v]["loss"]) for r in rows
                                                         if "extra" not in r["kinds"] and r["versions"].get(v)),
                                                  float(L_STAR)) for v in ("raw", "ewa0.9:restore")}
    assert "段2の65,536のrunが$L^*$を横切った位置" in md and res["all_passed"] is True


# ============================================================================= item 15: W&B

class FakeRun:
    def __init__(self, kw):
        self.kw, self.step, self.logged = kw, 0, []
        self.summary = {}
        self.url = f"https://wandb.ai/{kw['entity']}/{kw['project']}/runs/{kw['id']}"

    def log(self, row, step):
        self.logged.append((step, row))

    def finish(self):
        pass


def test_15_a_the_upload_writes_drives_and_the_local_ledger_and_never_twice(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    inits = []
    monkeypatch.setattr(U, "wandb_init", lambda **kw: inits.append(FakeRun(kw)) or inits[-1])
    rid = rid_of(3, 524288, 4)
    led = put_ledger(env.drive, rid, "complete", role="point", wandb_status="not_attempted", test_mode=True)
    local = C.supervisor_root() / rid / "ledger.json"
    C.write_checked(local, C.json_text(led))
    (env.drive / rid / "train_loss.jsonl").write_text(json.dumps(dict(step=1, train_loss=9.0, lr_mult=1.0)) + "\n")
    (env.drive / rid / "val.jsonl").write_text(json.dumps(dict(step=0, subset_m=4, kinds=["initial"], seconds=1.0,
                                                              versions={"raw": dict(loss=10.0)})) + "\n")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert U.main(["--drive", str(env.drive)]) == 0
    assert [(r.kw["id"], r.kw["job_type"], r.kw["group"]) for r in inits] == [
        (rid, "point", "exp07-todo4"), (env.setup["record_id"], "setup", "exp07-todo4")]
    assert all(r.kw["entity"] == "hasegawa01-allegheny-college" and r.kw["project"] == "soap-cbs" for r in inits)
    assert TC.ledger_path(env.drive, rid).read_bytes() == local.read_bytes()
    now = json.loads(local.read_text())
    assert now["wandb_status"] == "ok" and now["wandb_url"] == inits[0].url
    assert inits[0].logged[0][0] == 0 and "val/" in json.dumps(inits[0].logged)
    rec = json.loads((env.drive / env.setup["record_id"] / "record.json").read_text())
    assert rec["wandb_status"] == "ok"
    # again: nothing is uploaded twice
    with contextlib.redirect_stdout(io.StringIO()):
        assert U.main(["--drive", str(env.drive)]) == 0
    assert len(inits) == 2


def test_15_b_a_running_run_stops_the_upload_and_a_failure_is_recorded(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid, rid2 = rid_of(3, 524288, 4), rid_of(3, 524288, 5)
    put_ledger(env.drive, rid, "running", role="point", test_mode=True)
    monkeypatch.setattr(U, "wandb_init", lambda **kw: pytest.fail("nothing is uploaded while a run runs"))
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert U.main(["--drive", str(env.drive)]) == 2
    assert "runs still running" in err.getvalue()
    put_ledger(env.drive, rid, "complete", role="point", test_mode=True)
    put_ledger(env.drive, rid2, "complete", role="point", test_mode=True)

    def fail(**kw):
        raise RuntimeError("no network (a test)")
    monkeypatch.setattr(U, "wandb_init", fail)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert U.main(["--drive", str(env.drive)]) == 1
    led = json.loads(TC.ledger_path(env.drive, rid).read_text())
    assert led["wandb_status"] == "failed" and led["wandb_error"] == "RuntimeError: no network (a test)"
    assert led["status"] == "complete"
    # a test record is not uploaded outside the test mode
    monkeypatch.setattr(U, "wandb_init", lambda **kw: pytest.fail("a test record is not uploaded"))
    monkeypatch.delenv("EXP07_TEST")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert U.upload_run(env.drive, rid) == 2
    assert f"{rid}: a test record; not uploaded" in err.getvalue()
