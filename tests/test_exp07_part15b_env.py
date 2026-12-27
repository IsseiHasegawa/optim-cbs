"""exp07 part 15b (commit 35, the request of 2026-12-26, sec. 8.1): the test environment the part 15b tests share, and
the tests of sessions (item 1) and the cost checks (item 2). CPU only, no GPU, no network, nothing uploaded.

The tools run as on Colab in EXP07_TEST mode under the test's tmp_path/content: a mounted Drive, a boot id, a fake
nvidia-smi, the probe replaced in this process, the Drive API's storageQuota replaced by a made-up reading, and the
part 15a world (made-up production records) under MyDrive/optim-cbs/exp07/todo4/. The cost table and production's
summary are made up and written where todo5 reads them (the cost table's SHA-256 in EXP07_TEST_TODO4_INPUT_FILES).
The children todo5_run starts run through EXP07_TORCH_PYTHON, a wrapper that runs them on the CPU at small sizes, or
a made-up child the test names (EXP07_TEST_FAKE_<TOOL>): Figure A's analysis copied from one real output made per
module, F16 writing the part 15a world's made-up estimates, figb_estimate writing the first check's third estimate.
Every number is made up (no value of stages 2 and 3, of production or of todo5).
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test, full_float32, process_state)
from test_exp07_part15a_world import (FA, FB, FE, I5, T, build_world, use_target, write_estimates,  # noqa: E402
                                      write_json)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TESTS = Path(__file__).resolve().parent
QUICK = os.environ.get("EXP07_QUICK") == "1"
SLOW = pytest.mark.skipif(QUICK, reason="EXP07_QUICK=1 skips the slow tests")
A100 = "NVIDIA A100-SXM4-40GB"
READ_AT = "2026-12-26T09:00:00-05:00"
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


R5 = _load("todo5_run", "exp07_todo5_run_tool")
TC, C, M4, I4, R1 = R5.TC, R5.C, R5.M4, R5.I4, R5.R1

# made-up cost numbers, chosen so that none of them looks like another number on the screen
FIGB_MAIN, FIGB_LINE3, PREP, RATE = 2.4375, 1.3125, 0.6875, 7.8125
COST_NUMBERS = ("2.4375", "1.3125", "0.6875", "7.8125")


# ----------------------------------------------------------------------------- the made-up inputs

def cost_obj(**figb):
    """A made-up cost table of todo4_items.read_cost_table's form (tests/test_exp07_part14b.py's, its numbers
    changed)."""
    base = {32768: 9, 65536: 6, 131072: 5, 262144: 4, 524288: 3, 1048576: 8}
    groups = []
    for b, u in base.items():
        for line, variant, k in ((3, "eight", 1), (2, "eight", 1), (2, "adaptive", 0.5), (1, "eight", 2),
                                 (1, "adaptive", 1)):
            groups.append(dict(line=line, batch=b, variant=variant, units=u * k, runs=10 if variant == "eight" else 5))
    aux = [dict(line=line, batch=b, units={3: 1, 2: 0.5, 1: 1.5}[line], runs=2) for line in (1, 2, 3) for b in base]
    fb = dict(main_262144=FIGB_MAIN, line3_65536_seed2=FIGB_LINE3)
    fb.update(figb)
    return dict(schema="exp07_todo4_cost_table/v1", made="2026-12-25", scenario="central", unit_rate_per_hour=RATE,
                groups=groups, aux=aux, aux_always=[[3, 1048576], [3, 65536], [3, 524288]],
                figB_estimates=[dict(name=k, units=v) for k, v in fb.items()],
                session_prep=dict(units_per_session=PREP, expected_sessions=10, hours_per_session_assumed=3),
                outside_sessions_units_per_session=0.1, notes=["not read"])


def write_cost_table(mp, root, obj):
    path = Path(root) / I4.INPUT_FILES["cost_table"]["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    spec = dict(cost_table=dict(path=I4.INPUT_FILES["cost_table"]["path"],
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    mp.setenv("EXP07_TEST_TODO4_INPUT_FILES", json.dumps(spec))
    return path


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def put_reserved():
    """A real reserved file and reserved_files.json (local and on Drive), enough for 16 probe sequences of 64."""
    toks = np.random.default_rng(5).integers(0, T.VOCAB_SIZE, size=64 * 40 + 9)
    write_shard(TC.reserved_dir() / RESERVED, toks)
    doc = C.json_text({"train_files": ["fineweb_train_000001.bin", "fineweb_train_000002.bin"], "reserved": [
        {"name": RESERVED, "sha256": C.sha256_file(TC.reserved_dir() / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]})
    C.write_checked(TC.reserved_json_local(), doc)
    TC.drive_write(TC.data_drive() / "reserved_files.json", doc)


# ----------------------------------------------------------------------------- the children's stand-ins

TORCH_PY = r'''import importlib.util, json, os, sys
from pathlib import Path
args = [a for a in sys.argv[1:] if a != "-u"]
script, rest = Path(args[0]), args[1:]
name = script.stem
fake = os.environ.get("EXP07_TEST_FAKE_" + name.upper())
if fake and not (name == "todo5_estimate" and rest[:1] == ["compare"]):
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
I5 = load("todo5_items", "exp07_todo5_items")
if os.environ.get("EXP07_TEST_TARGET_FILE"):
    I5.TARGET_FILE = json.loads(os.environ["EXP07_TEST_TARGET_FILE"])
if name in ("todo5_estimate", "figb_estimate"):
    import torch
    FE = load("figb_estimate", "exp07_figb_estimate")
    FE.MBS_CHOICES = (1, 8, 32)
    if "--probe-mbs" in rest:
        rest[rest.index("--probe-mbs") + 1] = "1"
    mod = FE if name == "figb_estimate" else load("todo5_estimate", "exp07_todo5_estimate")
    sys.exit(mod.main(rest, n=int(os.environ.get("EXP07_TEST_PROBE_N", "16")),
                      seq_len=int(os.environ.get("EXP07_TEST_PROBE_SEQ_LEN", "64")), compile_on=False,
                      device=torch.device("cpu")))
sys.exit(load(name, "exp07_" + name).main(rest))
'''

# Figure A's analysis: a copy of the module's real output; EXP07_TEST_FIGA_MODE fail or differ (the second run)
FAKE_FIGA = r'''import json, os, shutil, sys
from pathlib import Path
out = Path(rest[rest.index("--out") + 1])
mode = os.environ.get("EXP07_TEST_FIGA_MODE", "copy")
if out.exists() or mode == "fail":
    print("ERROR: made-up failure", file=sys.stderr)
    EXIT = 1
else:
    shutil.copytree(os.environ["EXP07_TEST_FIGA_TEMPLATE"], out)
    if mode == "differ" and "_rerun_" in str(out):
        man = json.loads((out / "manifest.json").read_text())
        p = out / sorted(man["outputs"])[0]
        p.write_bytes(p.read_bytes() + b" ")
    EXIT = 0
'''

# F16's stand-in: its process record and, at each point, the part 15a world's made-up estimate (real composites).
# EXP07_TEST_EST_MODE (JSON): fail {"at": row, "times": n} raises at that row the first n times (counted over
# processes in EXP07_TEST_EST_MARKERS), kill the same with SIGKILL, sha_mismatch: row, sleep: seconds per row.
FAKE_F16 = r'''import hashlib, json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["EXP07_TEST_TESTS_DIR"])
def arg(n):
    return rest[rest.index(n) + 1]
plan_path, record = Path(arg("--plan")), Path(arg("--record"))
mode = json.loads(os.environ.get("EXP07_TEST_EST_MODE") or "{}")
markers = Path(os.environ["EXP07_TEST_EST_MARKERS"])
markers.mkdir(parents=True, exist_ok=True)
plan = json.loads(plan_path.read_text())
t0 = time.time()
rec = dict(format="exp07-todo5-estimate-process-1", status="running", plan=plan_path.name,
           plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(), started_at="2026-12-26T12:00:00Z",
           probe_mbs=int(arg("--probe-mbs")), prep_seconds=0.25, rows=[],
           counts=dict(estimated=0, skipped_done=0, nonfinite_weights=0, failed=0), n_rows=len(plan["rows"]),
           seconds_total=None, exception_type=None, exception_text=None, exception_where=None)
def save():
    rec["seconds_total"] = time.time() - t0
    tmp = record.with_name(record.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, record)
def bump(kind, i):
    m = markers / f"{kind}_{i}"
    n = int(m.read_text()) if m.exists() else 0
    m.write_text(str(n + 1))
    return n
def done(prefix):
    sf = prefix.with_name(prefix.name + ".sha256.json")
    if not sf.exists():
        return False
    shas = json.loads(sf.read_text())
    return all((prefix.parent / n).is_file() and hashlib.sha256((prefix.parent / n).read_bytes()).hexdigest() == s
               for n, s in shas.items())
save()
from test_exp07_part15a_world import FE, fake_materials, write_estimate
current = None
try:
    for i, row in enumerate(plan["rows"], start=1):
        prefix = Path(row["out_prefix"])
        current = dict(index=i, run_id=row["run_id"], step=row["step"], prefix=str(prefix), status=None,
                       seconds=None, gpu_memory=None)
        if mode.get("sha_mismatch") == i:
            raise ValueError(f"{row['run_id']} step {row['step']}: x.pt's SHA-256 is not the plan's ckpt_sha256; "
                             "nothing estimated")
        for kind in ("fail", "kill"):
            f = mode.get(kind)
            if f and f["at"] == i and bump(kind, f"{row['run_id']}_{row['step']}") < f.get("times", 1):
                if kind == "kill":
                    os.kill(os.getpid(), signal.SIGKILL)
                raise RuntimeError("a made-up failure")
        time.sleep(mode.get("sleep", 0))
        if done(prefix):
            status = "skipped_done"
        else:
            rd = Path(row["val_jsonl"]).parent
            cfg = json.loads((rd / "config.json").read_text())["run"]
            seed = int(hashlib.sha256(f"{row['run_id']} {row['step']}".encode()).hexdigest()[:8], 16)
            mats = fake_materials(cfg["polar"], cfg["mu"], row["step"], cfg["batch_tokens"], row["run_id"], seed=seed)
            point = dict(run_id=row["run_id"], step=row["step"], tokens=row["tokens"], ckpt_sha256=row["ckpt_sha256"],
                         K=row["step"] + 1, kappa_w=FE.kappa_w(cfg["mu"], row["step"] + 1),
                         val_raw=FE.val_losses(rd / "val.jsonl", row["step"]), role=row["role"], kinds=row["kinds"],
                         seconds_total=0.5)
            write_estimate(prefix, mats, point)
            status = "estimated"
        current.update(status=status, seconds=0.5, gpu_memory=dict(max_allocated=4096, max_reserved=8192))
        rec["rows"].append(current)
        rec["counts"][status] += 1
        current = None
        save()
    rec["status"] = "complete"
    save()
    EXIT = 0
except Exception as e:
    if current is not None:
        current["status"] = "failed"
        rec["rows"].append(current)
        rec["counts"]["failed"] += 1
    rec.update(status="failed", exception_type=type(e).__name__, exception_text=str(e),
               exception_where="fake_f16.py:1 <module>")
    save()
    print(f"failed: see {record.name}", file=sys.stderr)
    EXIT = 1
'''

# figb_estimate's stand-in for the first check: the third estimate is the first one's .json, its ceiling's seq times
# EXP07_TEST_FE_SCALE (1 by default)
FAKE_FE = r'''import hashlib, json, os, sys
from pathlib import Path
out = Path(rest[rest.index("--out") + 1])
folder = out.parents[2]
a = folder / "a" / out.parent.name / (out.name + ".json")
doc = json.loads(a.read_text())
doc["composites"]["ceiling"]["seq"] = doc["composites"]["ceiling"]["seq"] * float(os.environ.get("EXP07_TEST_FE_SCALE",
                                                                                                  "1"))
doc["point"]["seconds_total"] = 0.75
js, pt = out.with_name(out.name + ".json"), out.with_name(out.name + ".pt")
js.write_text(json.dumps(doc, indent=1) + "\n")
pt.write_bytes(b"made-up materials\n")
EXIT = 0
'''


# ----------------------------------------------------------------------------- shared made-up outputs

_SHARED = {}


@pytest.fixture(scope="session")
def figa_template(tmp_path_factory):
    """todo5_figa's real output on the part 15a world, made once per session: Figure A's stand-in child copies it
    (the world is the same bytes in every test)."""
    if "figa" not in _SHARED:
        base = tmp_path_factory.mktemp("figa_template")
        # pytest sets a session fixture up before the module's and the test's autouse fixtures, and todo5_figa calls
        # train_exp07's functions in this process, so this one sets full float32 and gives the process state back itself
        with full_float32(), process_state():
            w = build_world(base / "drive")
            with pytest.MonkeyPatch.context() as mp:
                use_target(mp, w)
                out = base / "out"
                with contextlib.redirect_stdout(io.StringIO()):
                    assert FA.main(["--root", str(w.root), "--out", str(out)]) == 0
        _SHARED["figa"] = out
    return _SHARED["figa"]


@pytest.fixture(scope="session")
def small_run(tmp_path_factory):
    """A real run of part 15a's small model (tests/test_exp07_part15a_estimate.py's way: line 3, ns5, beta 0.95,
    128 tokens a step, 2 steps, checkpoints at steps 1 and 2), trained once per session under the run id of the part
    15a world's required run (1), so that the first check estimates it on the CPU."""
    if "run" not in _SHARED:
        from test_exp07_part15a_estimate import make_data, run_spec, train
        base = tmp_path_factory.mktemp("small_run")
        data = make_data(base, [800, 800])
        rid = "run_l3_b262144_p4_s2"
        # pytest sets a session fixture up before the module's and the test's autouse fixtures, so this one sets full
        # float32 itself (an earlier test file can leave TF32 on) and gives the process state back as it found it
        with full_float32(), process_state():
            train([run_spec(rid, data, polar="ns5", mu=0.95, batch_tokens=128, max_steps=2, seed=2)], base / "todo4")
        _SHARED["run"] = base / "todo4" / rid
    return _SHARED["run"]


def put_small_run(ns, run_dir):
    """The small real run in place of the world's required run (1), its mirror_log.jsonl as the supervisor writes it."""
    import shutil
    dst = ns.todo4 / run_dir.name
    shutil.rmtree(dst)
    shutil.copytree(run_dir, dst)
    rows = C.read_jsonl(dst / "ckpt_index.jsonl")
    with open(dst / "mirror_log.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(dict(file=row["file"], step=row["step"], size=row["size"], sha256=row["sha256"],
                                    seconds=0.0, result="ok")) + "\n")
    return dst


# ----------------------------------------------------------------------------- the environment of a test

def env5(mp, tmp_path, *, gpu=A100, boot="boot-1", usage=2000, session=True, units="300", appendix=False,
         figa_template=None, prod_summary=True):
    """EXP07_TEST mode under tmp_path/content with the part 15a world, the made-up cost table and production summary
    and, with session, an open todo5 session of this runtime."""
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
    fakes = {}
    for name, text in (("figa", FAKE_FIGA), ("f16", FAKE_F16), ("fe", FAKE_FE)):
        fakes[name] = bin_ / f"fake_{name}.py"
        fakes[name].write_text(text)
    for f in (smi, wrapper):
        f.chmod(0o755)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_FAKE_GPU=gpu, EXP07_TORCH_PYTHON=str(wrapper), EXP07_TEST_SMI_S="0.2",
               EXP07_TEST_HEARTBEAT_S="0.3", EXP07_TEST_POLL_S="0.1", EXP07_TEST_WATCH_S="0.3",
               EXP07_TEST_START_WAIT_S="90", EXP07_TEST_KILL_GRACE_S="5", EXP07_TEST_DRIVE_TIMEOUT_S="30",
               EXP07_TEST_PROBE_N="16", EXP07_TEST_PROBE_SEQ_LEN="64", EXP07_TEST_TESTS_DIR=str(TESTS),
               EXP07_TEST_EST_MARKERS=str(tmp_path / "markers"), PYTHONDONTWRITEBYTECODE="1")
    for k, v in env.items():
        mp.setenv(k, v)
    for k in ("EXP07_TEST_FAKE_TODO5_FIGA", "EXP07_TEST_FAKE_TODO5_FIGB", "EXP07_TEST_FAKE_TODO5_ESTIMATE",
              "EXP07_TEST_FAKE_FIGB_ESTIMATE", "EXP07_TEST_EST_MODE", "EXP07_TEST_FIGA_MODE", "EXP07_TEST_FE_SCALE",
              "EXP07_TEST_FIGA_TEMPLATE"):
        mp.delenv(k, raising=False)
    ns = SimpleNamespace(tmp=tmp_path, content=content, boot=bootf, bin=bin_, fakes=fakes, usage=usage,
                         quota_error=None, probe=dict(gpu_name=gpu, gpu_kind=C.gpu_kind(gpu), torch=TC.EXPECT_TORCH,
                                                      cuda_available=bool(gpu), failures=[]))

    def quota():
        if ns.quota_error:
            raise C.ToolError(ns.quota_error)
        return dict(usage=str(ns.usage), usageInDrive=str(ns.usage), usageInDriveTrash="0", limit=str(5000 * GB))
    mp.setattr(M4, "drive_quota", quota)
    mp.setattr(R5, "probe", lambda: dict(ns.probe))
    mp.setattr(R5, "setup_data", lambda rec: rec["steps"].append("setup_data: the test's stand-in"))
    R5._SHA_CACHE.clear()
    mp.setattr(R5, "SHA_CACHE_ON", True)
    ns.root = TC.exp07_drive()
    ns.world = build_world(ns.root)
    use_target(mp, ns.world)
    mp.setenv("EXP07_TEST_TARGET_FILE", json.dumps(ns.world.target))
    ns.todo4 = ns.root / "todo4"
    ns.t5 = ns.root / "todo5"
    ns.cost_path = write_cost_table(mp, ns.root, cost_obj())
    if prod_summary:
        write_json(ns.todo4 / "check" / "todo4_20261226T000000Z.json", dict(all_passed=True, made_at="made up"))
    put_reserved()
    if figa_template is not None:
        mp.setenv("EXP07_TEST_FIGA_TEMPLATE", str(figa_template))
        mp.setenv("EXP07_TEST_FAKE_TODO5_FIGA", str(fakes["figa"]))
    ns.session = R5.session_begin(ns.root, ns.t5, units, READ_AT) if session else None
    return ns


def set_gpu(mp, ns, gpu):
    """Another kind of runtime in the same test: the fake nvidia-smi's GPU and the probe's."""
    mp.setenv("EXP07_FAKE_GPU", gpu)
    ns.probe.update(gpu_name=gpu or None, gpu_kind=C.gpu_kind(gpu), cuda_available=bool(gpu))


def run5(*args):
    """todo5_run.main in this process, its output caught: (exit code, stdout + stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = R5.main(list(args))
    return code, out.getvalue() + err.getvalue()


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **kw)


def session_now(ns):
    return R5.current_session(ns.t5)


def put_setup(ns, role):
    """This runtime's setup record of role (a100 or cpu) as setup writes it when it passes (with the local files an
    A100 runtime's checks look for)."""
    folder = R5.new_folder(R5.setup_root(ns.t5), prefix=f"{role}_")
    rec = dict(record_id=folder.name, role=role, experiment="exp07", group=R5.GROUP, status="complete",
               started_at=C.iso(), ended_at=C.iso(), runtime_id=C.runtime_id(), boot_id=C.boot_id(),
               session_id=ns.session["session_id"] if ns.session else None, test_mode=True, commit=TC.commit(),
               steps=["made up"], notes=[], versions=dict(numpy="1.0", matplotlib="1.0", torch="1.0"))
    TC.drive_write(folder / "record.json", C.json_text(rec), create=True)
    if role == "a100":
        R1.probe_seqs_file()  # the real probe_seqs.json of the small reserved file, local and on Drive
    time.sleep(1.05)  # the next record's name carries a later second
    return rec


def put_figa(ns):
    """A Figure A analysis that exists: out/ with a manifest and an output, and run_record.json (made up)."""
    folder = R5.new_folder(R5.figa_root(ns.t5))
    out = folder / "out"
    out.mkdir()
    (out / "figA_lines.json").write_text('{"made": "up"}\n')
    man = dict(format="exp07-todo5-figA-1", tool={}, outputs={"figA_lines.json": C.sha256_file(out / "figA_lines.json")})
    C.write_checked(out / "manifest.json", C.json_text(man))
    write_json(folder / "run_record.json", dict(exit_code=0, comparison=dict(same=True), started_at=C.iso(),
                                                manifest_sha256=C.sha256_file(out / "manifest.json"),
                                                boot_id="boot-other", versions={}))
    return folder


def put_first_check(ns, passed=True):
    folder = R5.new_folder(R5.first_root(ns.t5))
    write_json(folder / "record.json", dict(passed=passed, boot_id="boot-other", files={}, seconds={}))
    return folder


def required(ns):
    return I5.required_runs(I5.read_groups(ns.root))


def appendix(ns):
    return I5.appendix_runs(I5.read_groups(ns.root))["rows"]


def finish(ns, runs):
    """The runs' estimates written as F16 writes them (made up), without a process."""
    write_estimates(ns.world, R5.estimates_root(ns.t5), runs)


def wait_ended(pid, timeout=300):
    pdir = R5.local_pdir(pid)
    t0 = time.time()
    while time.time() - t0 < timeout:
        spec = json.loads((pdir / "process.json").read_text())
        if spec["status"] == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo5_run"):
            return json.loads((pdir / "supervisor.json").read_text())
        time.sleep(0.2)
    raise AssertionError(f"process {pid} did not end: {(pdir / 'supervisor.log').read_text()[-3000:]}")


def pid_of(text):
    m = re.search(r"^process: (\S+)（", text, re.M)
    assert m, text
    return m.group(1)


def items(ns):
    return session_now(ns)["items"]


def flags_of(ns, kind=None):
    return [f for _, f in R5.flags(ns.t5) if kind is None or f["kind"] == kind]


def cost_records(ns):
    folder = R5.cost_root(ns.t5)
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []


def prod_session(ns, start, end, *, closed=True):
    """A production session (todo4/sessions/) with its first and last readings."""
    sid = f"2026122{len(TC.sessions(ns.todo4))}T000000Z"
    sess = dict(session_id=sid, runtime_id="prod", boot_id="boot-prod", readings=[
        dict(kind="start", units=str(start), at="2026-12-25T00:00:00Z", epoch=1.0),
        dict(kind="end", units=str(end), at="2026-12-25T01:00:00Z", epoch=2.0)], purchases=[], items=[],
        closed=closed)
    TC.drive_write(TC.session_path(ns.todo4, sid), C.json_text(sess), create=True)
    return sess


# ----------------------------------------------------------------------------- 1. sessions

def test_1_begin_refuses_while_a_todo5_or_a_production_session_is_open(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    code, out = run5("session", "begin", "--units", "290", "--read-at", READ_AT)
    assert code == 1 and "todo5 sessions still open" in out
    assert run5("session", "end", "--units", "280")[0] == 0
    prod_session(ns, 300, 290, closed=False)
    code, out = run5("session", "begin", "--units", "270", "--read-at", READ_AT)
    assert code == R5.EXIT_REFUSED and "production (todo4) sessions are open" in out
    assert TC.open_sessions(ns.t5) == []


def test_1_a_session_records_appendix_and_the_runtime_kind(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    assert ns.session["appendix"] is False and ns.session["runtime_kind"] == "A100"
    quiet(R5.session_end, ns.t5, "295")
    monkeypatch.setenv("EXP07_FAKE_GPU", "")
    s = R5.session_begin(ns.root, ns.t5, "294", READ_AT)
    assert s["runtime_kind"] == "CPU" and s["gpu_name"] is None
    quiet(R5.session_end, ns.t5, "293")
    monkeypatch.setenv("EXP07_FAKE_GPU", A100)
    d = R5.processes_root(ns.t5) / "20261226T000000Z"  # the appendix side's mean: a process record's estimated point
    write_json(d / "process_record_a1.json", dict(rows=[dict(status="estimated", seconds=10.0)]))
    code, out = run5("session", "begin", "--units", "290", "--read-at", READ_AT, "--appendix")
    assert code == 0 and "appendix session" in out, out
    s = session_now(ns)
    assert s["appendix"] is True and s["items"][0]["item"] == "session begin --appendix"
    assert s["items"][0]["cost"]["appendix"]["prep_counted"] is True


def test_1_used_so_far_splits_appendix_and_other_sessions(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path, units="300")
    quiet(R5.session_end, ns.t5, "296")
    R5.session_begin(ns.root, ns.t5, "296", READ_AT)
    sess = session_now(ns)
    sess["appendix"] = True  # made an appendix session by hand (its cost check is tested below)
    TC.save_session(ns.t5, sess)
    quiet(R5.session_end, ns.t5, "290")
    st = R5.State(ns.root, ns.t5)
    table, obj, _ = R5.cost_table(ns.root)
    req = R5.required_cost(st, table)
    assert Decimal(req["todo5_used"]) == 4  # 300 - 296; the appendix session's 6 is not on the required side
    app = R5.appendix_cost(st, table, obj, prep=False)
    assert Decimal(app["appendix_used"]) == 6


# ----------------------------------------------------------------------------- 2. the cost checks

def reading(kind, units, epoch, **kw):
    return dict(kind=kind, units=str(units), at=f"t{epoch}", epoch=float(epoch), **kw)


def test_2_row_units_cuts_at_the_three_kinds_and_adds_purchases():
    s = dict(session_id="s", readings=[
        reading("start", 100, 1), reading("units", 99, 2),
        reading("estimate_start", 99, 3, row="main_262144", process_id="p1"),
        reading("units", 95, 4),
        reading("first_check_start", 94, 5, folder="first_check/x"),
        reading("estimate_start", 92, 6, row="line3_65536_seed2", process_id="p2"),
        reading("analysis_start", 90, 7, analysis="figB_line3", folder="figB/y"),
        reading("estimate_start", 89, 8, row="main_262144", process_id="p3"),
        reading("end", 86, 9)], purchases=[dict(units_added="10", epoch=8.5), dict(units_added="7", epoch=2.5)])
    got = R5.row_units([s])
    assert got["rows"] == {"main_262144": str(Decimal(99 - 94) + Decimal(89 - 86 + 10)), "line3_65536_seed2": "2"}
    kinds = [(iv["kind"], iv["row"], iv["end_kind"], iv["units"]) for iv in got["intervals"]]
    assert kinds == [("estimate_start", "main_262144", "first_check_start", "5"),
                     ("first_check_start", None, "estimate_start", "2"),
                     ("estimate_start", "line3_65536_seed2", "analysis_start", "2"),
                     ("analysis_start", None, "estimate_start", "1"),
                     ("estimate_start", "main_262144", "end", "13")]
    # the purchase before the first cut goes to no interval; without an end reading the last reading ends it
    s2 = dict(session_id="t", readings=[reading("estimate_start", 50, 1, row="main_262144"), reading("units", 47, 2)],
              purchases=[])
    assert R5.row_units([s2])["intervals"][0]["end_kind"] == "last"


def test_2_done_rows_count_nothing_and_there_is_no_preparation(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    st = R5.State(ns.root, ns.t5)
    table, _, _ = R5.cost_table(ns.root)
    req = R5.required_cost(st, table)
    assert Decimal(req["remaining"]) == Decimal(str(FIGB_MAIN)) + Decimal(str(FIGB_LINE3))
    finish(ns, [r for r in required(ns) if r["index"] == 2])  # the line3_65536_seed2 row done
    req = R5.required_cost(R5.State(ns.root, ns.t5), table)
    assert Decimal(req["remaining"]) == Decimal(str(FIGB_MAIN))
    assert [r["done"] for r in req["rows"]] == [False, True]
    assert "session_prep" not in json.dumps(req)


def test_2_a_required_side_over_340_refuses_start_figa_and_figb(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    prod_session(ns, 400, 61)  # production used 339: over 340 with todo5's units, even with every row done
    monkeypatch.setenv("EXP07_FAKE_GPU", "")
    quiet(R5.session_end, ns.t5, "300")
    ns.session = R5.session_begin(ns.root, ns.t5, "300", READ_AT)
    put_setup(ns, "cpu")
    code, out = run5("figa", "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "required side is not ok" in out and "上限を超える" in out
    assert not R5.figa_root(ns.t5).exists()
    it = items(ns)[-1]
    assert it["refused"] == "cost" and "required side is not ok" in it["reason"]
    put_figa(ns)
    finish(ns, required(ns))
    code, out = run5("figb", "--scope", "all", "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "required side is not ok" in out
    quiet(R5.session_end, ns.t5, "297")
    monkeypatch.setenv("EXP07_FAKE_GPU", A100)
    ns.session = R5.session_begin(ns.root, ns.t5, "297", READ_AT)
    put_setup(ns, "a100")
    put_first_check(ns)
    for p in R5.estimates_root(ns.t5).glob("run_l3_b262144_p4_s2/*"):  # run (1) not done again
        p.unlink()
    code, out = run5("start", "l3_b262144_s2", "--units-now", "296")
    assert code == R5.EXIT_REFUSED and "required side is not ok" in out, out
    assert items(ns)[-1]["refused"] == "7"
    assert not R5.processes_root(ns.t5).exists()


def test_2_the_appendix_side(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    st = R5.State(ns.root, ns.t5)
    table, obj, _ = R5.cost_table(ns.root)
    app = R5.appendix_cost(st, table, obj, prep=True)
    assert app["determined"] is False and app["ok"] is False  # no estimated point for the mean yet
    # the first check's seconds are not in processes/; two processes' estimated points make the mean
    put_first_check(ns)
    for pid, secs in (("20261226T000001Z", [10.0, 20.0]), ("20261226T000002Z", [30.0])):
        write_json(R5.processes_root(ns.t5) / pid / "process_record_a1.json", dict(rows=[
            dict(status="estimated", seconds=s) for s in secs] + [dict(status="skipped_done", seconds=99.0)]))
    app = R5.appendix_cost(R5.State(ns.root, ns.t5), table, obj, prep=True)
    n_left = sum(len(I5.run_checkpoints(I5.run_dir(ns.root, r["run_id"]))["included"]) for r in appendix(ns))
    want = Decimal(n_left) * Decimal(20) * Decimal(str(RATE)) / Decimal(3600) + Decimal(str(PREP))
    assert app["determined"] and Decimal(app["remaining"]) == want and app["points_left"] == n_left
    assert Decimal(R5.appendix_cost(R5.State(ns.root, ns.t5), table, obj, prep=False)["remaining"]) == \
        want - Decimal(str(PREP))


def test_2_an_appendix_side_over_50_refuses_begin_appendix_and_an_appendix_start(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    finish(ns, required(ns))
    write_json(R5.processes_root(ns.t5) / "20261226T000001Z" / "process_record_a1.json",
               dict(rows=[dict(status="estimated", seconds=36000.0)]))  # 10 h a point: far over 50
    quiet(R5.session_end, ns.t5, "299")
    code, out = run5("session", "begin", "--units", "298", "--read-at", READ_AT, "--appendix")
    assert code == R5.EXIT_REFUSED and "appendix side" in out and "付録の側" in out
    assert TC.open_sessions(ns.t5) == []
    recs = cost_records(ns)
    assert recs[-1]["item"] == "session begin --appendix" and recs[-1]["appendix"]["ok"] is False
    # an appendix session opened when the mean was small, then the start's check is over 50
    write_json(R5.processes_root(ns.t5) / "20261226T000001Z" / "process_record_a1.json",
               dict(rows=[dict(status="estimated", seconds=1.0)]))
    assert run5("session", "begin", "--units", "297", "--read-at", READ_AT, "--appendix")[0] == 0
    ns.session = session_now(ns)
    put_setup(ns, "a100")
    put_figa(ns)
    put_first_check(ns)
    write_json(R5.processes_root(ns.t5) / "20261226T000001Z" / "process_record_a1.json",
               dict(rows=[dict(status="estimated", seconds=36000.0)]))
    first = appendix(ns)[0]
    code, out = run5("start", first["run_id"], "--units-now", "296")
    assert code == R5.EXIT_REFUSED and "appendix side is not ok" in out, out
    assert cost_records(ns)[-1]["appendix"]["prep_counted"] is False


def test_2_every_check_writes_its_record_and_the_session_item(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    run5("next")
    ns.quota_error = "made-up quota failure"
    run5("next")
    recs = cost_records(ns)
    assert len(recs) == 2
    a, b = recs
    assert a["drive"]["readable"] is True and a["drive"]["usage"] == 2000 and a["required"]["total"]
    assert b["drive"]["readable"] is False and "made-up quota failure" in b["drive"]["error"]
    its = [i for i in items(ns) if i.get("cost_record")]
    assert [i["cost"] for i in its] == recs
    for r in recs:
        for k in ("production_used", "todo5_used", "rows", "remaining", "total", "limit", "ok"):
            assert k in r["required"]


def test_2_setup_fails_when_the_cost_tables_sha256_is_not_the_one_production_used(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    ns.cost_path.write_text(ns.cost_path.read_text().replace('"scenario": "central"', '"scenario": "other"'))
    code, out = run5("setup")
    assert code == 1 and "不合格" in out and "SHA-256 is not todo4_items.INPUT_FILES's" in out
    rec = R5.setup_records(ns.t5)[-1]
    assert rec["status"] == "failed" and R5.this_setup(ns.t5, "a100") is None
