"""exp07 part 13a (the part 13 request of 2026-12-24, sec. 2.12): todo3's Colab tool (todo3_run.py and its
supervisor) and statecheck's entry (todo3_statecheck_entry.py). CPU only, no GPU, no network, compile off; the Drive
API is a stand-in over the test's Drive folder (FakeDrive), and nothing is uploaded.

The supervisor runs as on Colab, as its own process, with a fake torchrun (train_exp07.py, or the statecheck entry,
in-process at seq_len 64), a fake nvidia-smi and a fake torch probe, as stage 2's tests do (this file keeps its own
copy: it imports no other part's test file). The runs keep their stage-3 names and keys but are made small by
EXP07_TEST_TODO3_SHRINK: B = 64 tokens, target runs of 6 steps, statecheck runs of 9 steps with slots after steps 2, 4
and 6 (a, b, a) and r stopped after step 7, so the shape "a, b, a, stop after the third, resume from a" is todo3.md's;
one EWA tau (0.9) with 0.9995 added, so three versions. The Drive API's waits are shortened in test mode; criterion 3
keeps its 600 s. A resume state of #37's full-size model is about 0.7 GB, so the fixtures delete the large .pt files
when they end. Tests that train are SLOW (skipped with EXP07_QUICK=1).
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


M = _load("todo3_run", "exp07_todo3_run_tool")
TC, C, I, RU, I2 = M.TC, M.C, M.I, M.RU, M.I2
E = _load("todo3_statecheck_entry", "exp07_todo3_statecheck_entry")
T = _load("train_exp07", "exp07_train")
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
A100, L4 = "NVIDIA A100-SXM4-40GB", "NVIDIA L4"
SHRINK = dict(batch_tokens=SEQ, microbatch_seqs=1, val_microbatch_seqs=1, steps=6, statecheck_steps=9,
              state_at=[2, 4, 6], kill_after=7, extra_raw=[3, 4])
TAUS = [0.9]
PATCH = "I.EWA_TAUS_BASE = [0.9]\n"
V3 = ["raw", "ewa0.9:keep", "ewa0.9995:keep"]
CENTERS = {3: 0.02546, 2: 0.036, 1: 0.05091}
BIG = 1 << 20  # a .pt file larger than this is a state, deleted when a fixture ends


# ----------------------------------------------------------------------------- the Drive API's stand-in

class _Req:
    def __init__(self, fn):
        self.fn = fn

    def execute(self):
        return self.fn()


class FakeDrive:
    """files().list and about().get over the test's My Drive folder: ids are paths relative to it ("root" is it).
    stale_reads: the next reads of a folder's files (trashed = false) give a wrong md5; extra: files not on disk added
    to a folder's listing (by its id); size: a size given instead of a file's (by id and name); trash: trashed files
    (each with its parent's id); page: the page size."""

    def __init__(self, root):
        self.root = Path(root)
        self.stale_reads = 0
        self.extra, self.size, self.trash = {}, {}, []
        self.page = 1000
        self.quota = dict(usageInDrive="1000", usage="1000", limit="5000000000000", usageInDriveTrash="0")
        self.queries = []
        self._md5 = {}

    def path(self, fid):
        return self.root if fid == "root" else self.root / fid

    def rel(self, p):
        return Path(p).relative_to(self.root).as_posix()

    def md5(self, p):
        st = p.stat()
        key = (str(p), st.st_size, st.st_mtime_ns)
        if key not in self._md5:
            self._md5[key] = M.md5_file(p)
        return self._md5[key]

    def files(self):
        return self

    def about(self):
        return self

    def get(self, fields=None):
        return _Req(lambda: dict(storageQuota=dict(self.quota)))

    def list(self, q, fields=None, pageToken=None, pageSize=1000):
        self.queries.append(q)
        return _Req(lambda: self._list(q, pageToken))

    def _list(self, q, token):
        m = re.fullmatch(r"'([^']*)' in parents and name = '([^']*)' and mimeType = '[^']*' and trashed = false", q)
        if m:
            p = self.path(m.group(1)) / m.group(2)
            return dict(files=[dict(id=self.rel(p))] if p.is_dir() else [])
        m = re.fullmatch(r"'([^']*)' in parents and trashed = (true|false)", q)
        assert m, q
        parent, trashed = m.group(1), m.group(2) == "true"
        if trashed:
            found = [dict(id=f"trash-{i}", name=t["name"], size=str(t["size"]), trashedTime=t["trashedTime"],
                          parents=[t["parent"]]) for i, t in enumerate(self.trash) if t["parent"] == parent]
        else:
            folder = self.path(parent)
            stale = self.stale_reads > 0
            if stale:
                self.stale_reads -= 1
            found = []
            for f in sorted(folder.iterdir()) if folder.is_dir() else []:
                if f.is_file():
                    size = self.size.get((parent, f.name), f.stat().st_size)
                    found.append(dict(id=self.rel(f), name=f.name, size=str(size), parents=[parent],
                                      md5Checksum="0" * 32 if stale else self.md5(f)))
            found += [dict(e, parents=[parent]) for e in self.extra.get(parent, [])]
        start = int(token or 0)
        out = dict(files=found[start:start + self.page])
        if start + self.page < len(found):
            out["nextPageToken"] = str(start + self.page)
        return out


# ----------------------------------------------------------------------------- the environment of a test

def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def summary(*, passed=True, marks=None, mode="deterministic", mult=0.5, radius="keep", add=True, chosen=None,
            units_used="30", **change):
    """A made-up stage-2 summary of exp07_todo2_check.summarize's form (tests/test_exp07_part12b.py's, copied)."""
    marks = marks or {}
    s = dict(made_at="2026-12-25T01:00:00Z", all_passed=passed, units_used=units_used,
             done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]),
             after_sweeps=dict(
                 rule_E=dict(deltas={}, mean="0.001", radius=radius),
                 recentered={str(line): dict(center=c, mark=marks.get(line), parabola=None, best=c)
                             for line, c in CENTERS.items()},
                 rule_G=dict(radius=radius, runs=[], top_version="ewa0.9:keep", add_09995=add)),
             rule_F=dict(value=dict(mult=mult)), rule_H=dict(value=dict(mode=mode)),
             polar=dict(record="exp07-todo2-polar_a100_a1", chosen=chosen, reason="fastest"),
             postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", passed=True)])
    s.update(change)
    return s


def put_summary(name, obj):
    path = M.todo2_drive() / "check" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    return path


def put_stage2_sessions(used):
    """Stage 2's sessions on todo2/sessions/ using `used` units in all."""
    folder = TC.sessions_dir(M.todo2_drive())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "20261224T090000Z.json").write_text(json.dumps(dict(
        session_id="20261224T090000Z", closed=True, purchases=[],
        readings=[dict(kind="start", units="200", epoch=1.0), dict(kind="end", units=str(200 - used), epoch=2.0)])))


def put_setup_record(env, **change):
    summ = M.choose_summary()
    folder, k = M.new_record_folder(env.drive, "setup", "a100")
    rec = json.loads(json.dumps(dict(
        record_id=folder.name, role="setup", gpu="a100", attempt=k, experiment="exp07", status="complete",
        runtime_id=C.runtime_id(), boot_id=env.boot_name, test_mode=True, test4=dict(passed=True),
        drive_usage_bytes=int(env.fake.quota["usageInDrive"]), storage_quota=dict(env.fake.quota),
        stage2=dict(file=summ["file"], sha256=summ["sha256"], values=summ["values"],
                    sources=summ["values"]["sources"], marked=summ["values"]["marked"],
                    versions=summ["values"]["versions"]))))
    rec.update(change)
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return rec


def apply_env(mp, ns):
    """The test mode's environment and stand-ins (also for a test that reuses a module fixture's folders)."""
    for k, v in ns.env.items():
        mp.setenv(k, v)
    mp.setattr(I, "EWA_TAUS_BASE", list(TAUS))
    mp.setattr(M, "api_service", lambda: ns.fake)


def fake_env(mp, tmp_path, *, gpu=A100, boot="boot-a100", stage2_used=30, setup=True, marks=None,
             mode="deterministic"):
    """EXP07_TEST mode under tmp_path/content: a mounted Drive, a boot id, fast intervals, fake nvidia-smi, torch probe
    and torchrun, small training data and setup's files, stage 2's summary and sessions, an open session of this
    runtime, this runtime's complete setup record, and the Drive API's stand-in."""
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
    torchrun.write_text(f"#!{sys.executable}\n" + f'''import importlib.util, os, sys, time
args = [a for a in sys.argv[1:] if a not in ("--standalone", "--nproc_per_node=1")]
script, rest = args[0], args[1:]
def load(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
T = load("{EXP / 'train_exp07.py'}", "exp07_train")
T.GRID_T0 = int(os.environ["EXP07_TEST_GRID_T0"])
if os.environ.get("EXP07_TEST_CLOCK_X"):  # the 30-minute rule: a faster clock for --state-every-minutes
    x, t0 = float(os.environ["EXP07_TEST_CLOCK_X"]), time.monotonic()
    T._state_clock = lambda: t0 + (time.monotonic() - t0) * x
kw = dict(seq_len={SEQ}, val_class_seqs={VCS}, restore_check="always")
if script.endswith("train_exp07.py"):
    T.main(rest, **kw)
    sys.exit(0)
entry = load(script, "exp07_todo3_entry_main")
sys.exit(entry.main(rest, **kw))
''')
    for f in (smi, probe, torchrun):
        f.chmod(0o755)
    patch_file = tmp_path / "patch.py"
    patch_file.write_text(PATCH)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_PYTHON_FOR_PROBE=str(probe), EXP07_TORCHRUN=str(torchrun), EXP07_FAKE_GPU=gpu,
               EXP07_TEST_NO_COMPILE="1", EXP07_TEST_GRID_T0="64", EXP07_TEST_SMI_S="0.2",
               EXP07_TEST_HEARTBEAT_S="0.5", EXP07_TEST_POLL_S="0.1", EXP07_TEST_WATCH_S="0.3",
               EXP07_TEST_START_WAIT_S="90", EXP07_TEST_KILL_GRACE_S="5", EXP07_TEST_DRIVE_TIMEOUT_S="30",
               EXP07_TEST_TODO3_SHRINK=json.dumps(SHRINK), EXP07_TEST_TODO3_PATCH=str(patch_file),
               EXP07_TEST_WAIT_EVERY_S="0.05", EXP07_TEST_WAIT_MAX_S="30", EXP07_TEST_BLANK_EVERY_S="0.05",
               EXP07_TEST_BLANK_MAX_S="5")
    mp.delenv("EXP07_TEST_CLOCK_X", raising=False)
    ns = SimpleNamespace(env=env, content=content, boot=bootf, boot_name=boot, bin=bin_, torchrun=torchrun,
                         fake=FakeDrive(content / "drive" / "MyDrive"))
    apply_env(mp, ns)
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
    put_summary("todo2_20261224T213000Z.json", summary(marks=marks, mode=mode))
    put_stage2_sessions(stage2_used)
    ns.session = M.session_begin(ns.drive, "100", "2026-12-25T09:00:00-05:00")
    if setup:
        ns.setup = put_setup_record(ns)
    return ns


def run_tool(*args):
    """todo3_run.main in this process, its output caught: (exit code, stdout + stderr)."""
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
        if spec["status"] == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo3_run"):
            return spec
        time.sleep(0.3)
    raise AssertionError(f"process {pid} did not end: {(pdir / 'supervisor.log').read_text()[-3000:]}")


def start_and_wait(item, units="99"):
    code, text = run_tool("start", item, "--units-now", units)
    assert code == 0, text
    pid = pid_of(text)
    return pid, wait_ended(pid), text


def ledger(drive, rid):
    return json.loads(TC.ledger_path(drive, rid).read_text())


def nothing_started():
    root = C.supervisor_root()
    return not root.is_dir() or not list(root.glob("process_*"))


def log_of(pid):
    return (C.supervisor_root() / f"process_{pid}" / "supervisor.log").read_text()


def drop_big_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file() and f.stat().st_size > BIG:
            f.unlink()


def sc_rid(tag, att=1):
    return I.run_id(M.sc_unit(tag), att)


def target_rid(line, att=1):
    return I.run_id(I.unit_name("target", line, CENTERS[line]), att)


REQ = {k: "x" for k in TC.REQUIRED_AT_START}


def put_ledger(drive, rid, status, **extra):
    led = dict(REQ, run_id=rid, status=status, heartbeats=[], segments=[dict(process_id="p0", boot_id="boot-lost")],
               wandb_status="not_attempted", wandb_url=None)
    led.update(extra)
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(led))
    return led


def put_sc_record(drive, criteria, kind="judge"):
    folder, k = M.new_record_folder(drive, "statecheck", "a100")
    rec = dict(record_id=folder.name, role="statecheck", kind=kind, gpu="a100", attempt=k, experiment="exp07",
               status="complete", criteria={str(n): v for n, v in criteria.items()},
               run_ids=dict(u=sc_rid("u"), r=sc_rid("r")), details={})
    TC.drive_write(folder / "record.json", C.json_text(rec))
    return folder


def put_complete_end(drive, rid):
    folder = Path(drive) / rid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status="complete")))


# ----------------------------------------------------------------------------- test 1: what start refuses

def test_01_a_refuses_over_the_cap_and_writes_the_table_into_the_session(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path, stage2_used=56)  # 56 + 0 + 2.12 + 3.08 + 3.08 + 6.44 = 70.72
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and nothing_started()
    assert "units used: stage 2 56, stage 3 1" in out and "= 71.72 (stop above 70)" in out and "over 70" in out
    for name in ("statecheck（2本） 2.12", "線3のrun 3.08", "線2のrun 3.08", "線1のrun（今のpolar） 6.44",
                 "準備（セッション1つ） 0"):
        assert name in out, name
    sess = json.loads(TC.session_path(env.drive, env.session["session_id"]).read_text())
    assert sess["items"][-1]["refused"] == "cost" and sess["items"][-1]["cost_check"]["ok"] is False
    assert sess["items"][-1]["cost_check"]["total"] == "71.72"
    code, out = run_tool("start", "trash", "--units-now", "100")
    assert code == M.EXIT_REFUSED and "run `todo3_run.py trash`" in out


def test_01_b_refuses_unmet_prerequisites_and_no_setup_here(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    code, out = run_tool("start", "target3", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "target3 waits until statecheck met its criteria 1 to 4" in out
    put_sc_record(env.drive, {1: True, 2: True, 3: False, 4: True})
    code, out = run_tool("start", "target3", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "target3 waits until statecheck met its criteria 1 to 4" in out
    code, out = run_tool("start", "target2", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "target2 waits until trash met statecheck's criterion 5" in out
    code, out = run_tool("start", "target1", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "target1 waits until target2 is complete" in out
    assert nothing_started()
    # setup in this runtime: another runtime's record does not count
    for f in env.drive.glob(f"{I.PREFIX}setup_*"):
        rec = json.loads((f / "record.json").read_text())
        TC.drive_write(f / "record.json", C.json_text(dict(rec, runtime_id="another-runtime")))
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "no complete setup record of this runtime" in out and nothing_started()


def test_01_c_refuses_a_gpu_other_than_the_a100(monkeypatch, tmp_path):
    fake_env(monkeypatch, tmp_path, gpu=L4, boot="boot-l4")
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "stage 3 runs on the A100 only" in out and nothing_started()
    code, out = run_tool("setup")
    assert code == M.EXIT_REFUSED and "setup runs on the A100 runtime only" in out


def test_01_d_refuses_endings_that_stop_for_a_talk(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    for status in M.ASK_STATUSES + ("running",):
        rid = sc_rid("u")
        put_ledger(env.drive, rid, status)
        code, out = run_tool("start", "statecheck", "--units-now", "99")
        assert code == M.EXIT_REFUSED and rid in out and nothing_started(), status
        assert ("stops for a talk" in out) and (status in out)
    put_ledger(env.drive, sc_rid("u"), "interrupted")  # an interrupted run is run again, not a talk
    put_ledger(env.drive, target_rid(3), "nonfinite")  # a target run's nonfinite stops stage 3 too
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and f"{target_rid(3)} ended nonfinite" in out


def test_01_e_refuses_drive_usage_over_the_limit(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    env.fake.quota["usageInDrive"] = str(I.DRIVE_STOP_BYTES + 1)
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and f"is over {I.DRIVE_STOP_BYTES}" in out and nothing_started()


def test_01_f_refuses_a_summary_other_than_setups(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    put_summary("todo2_20261225T000000Z.json", summary(mult=2.0))  # newer, passing: chosen now, not setup's
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "todo2_20261225T000000Z.json" in out and "run setup again" in out
    assert env.setup["stage2"]["file"] in out and nothing_started()
    # the same name with other bytes is refused as well
    (M.todo2_drive() / "check" / "todo2_20261225T000000Z.json").unlink()
    put_summary(env.setup["stage2"]["file"], summary(units_used="31"))
    code, out = run_tool("start", "statecheck", "--units-now", "99")
    assert code == M.EXIT_REFUSED and "run setup again" in out and nothing_started()


# ----------------------------------------------------------------------------- test 2: setup and stage 2's summary

def setup_stub(rec):
    rec["steps"].append(dict(step="data (stand-in)"))
    rec["test4"] = dict(passed=True)


def test_02_a_setup_chooses_the_newest_passing_summary(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    monkeypatch.setattr(M, "setup_data", setup_stub)
    put_summary("todo2_20261224T100000Z.json", summary(mult=1.0))  # older, passing
    newest_pass = put_summary("todo2_20261224T230000Z.json", summary(marks={2: "端", 1: "隣の発散"}))
    put_summary("todo2_20261225T010000Z.json", summary(passed=False))  # newer, failed
    put_summary("todo2_20261225T020000Z_2.json", summary(mult=2.0))  # another form: never taken
    code, out = run_tool("setup")
    assert code == 0, out
    rec = M.records(env.drive, "setup")[-1][1]
    assert rec["status"] == "complete" and rec["runtime_id"] == C.runtime_id()
    st2 = rec["stage2"]
    assert st2["file"] == "todo2_20261224T230000Z.json"
    assert st2["sha256"] == hashlib.sha256(newest_pass.read_bytes()).hexdigest()
    assert st2["sources"]["aux_mult"] == "rule_F.value.mult" and st2["sources"]["center_3"] == \
        "after_sweeps.recentered.3.center"
    assert st2["marked"] == [dict(line=2, mark="端"), dict(line=1, mark="隣の発散")]
    assert st2["versions"] == V3 and st2["values"]["aux_mult"] == 0.5
    assert rec["stage2_units"] == dict(sessions="30", summary_units_used="30", used_for_the_stop="sessions")
    assert rec["storage_quota"]["usageInDriveTrash"] == "0" and rec["drive_usage_bytes"] == 1000
    assert st2["sha256"] in out and "line 3: LR 0.02546" in out and "aux multiplier 0.5" in out
    assert M.MARKED_NOTE + ": line 2 (端), line 1 (隣の発散)" in out
    assert M.setup_problems(env.drive) == []


def test_02_b_setup_fails_without_a_usable_summary(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path, setup=False)
    monkeypatch.setattr(M, "setup_data", setup_stub)
    s = summary()
    del s["rule_F"]
    put_summary("todo2_20261225T000000Z.json", s)  # the newest passing one lacks a value
    code, out = run_tool("setup")
    rec = M.records(env.drive, "setup")[-1][1]
    assert code == 1 and rec["status"] == "failed" and "the summary has no rule_F" in rec["error"]
    put_summary("todo2_20261225T000000Z.json", summary(rule_H=dict(value=dict(mode="fast"))))  # of another form
    code, out = run_tool("setup")
    rec = M.records(env.drive, "setup")[-1][1]
    assert code == 1 and rec["status"] == "failed" and "rule H's mode 'fast'" in rec["error"]
    for p in (M.todo2_drive() / "check").glob("*.json"):
        p.unlink()
    put_summary("todo2_20261225T000000Z.json", summary(passed=False))
    code, out = run_tool("setup")
    rec = M.records(env.drive, "setup")[-1][1]
    assert code == 1 and rec["status"] == "failed" and "no passing stage-2 summary" in rec["error"]
    assert M.setup_problems(env.drive) == ["no complete setup record of this runtime"]
    env.fake.quota["usageInDrive"] = str(I.DRIVE_STOP_BYTES + 1)
    put_summary("todo2_20261225T030000Z.json", summary())
    code, out = run_tool("setup")
    rec = M.records(env.drive, "setup")[-1][1]
    assert code == 1 and rec["status"] == "failed" and "段3を始める条件4" in rec["error"]


# ----------------------------------------------------------------------------- the statecheck flow (tests 3, 4, 8)

@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """The statecheck as on Colab: phase 1, phase 2 refused before the wait, the one wait of (r)'s attempt (matched on
    its third read), a second wait refused before the Drive API is read, phase 2, the judge."""
    if QUICK:
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    tmp = tmp_path_factory.mktemp("flow")
    mp = pytest.MonkeyPatch()
    out = SimpleNamespace()
    try:
        env = fake_env(mp, tmp)
        out.env = env
        u, r = sc_rid("u"), sc_rid("r")
        out.p1_pid, out.p1_spec, out.p1_text = start_and_wait("statecheck")
        out.p1_log = log_of(out.p1_pid)
        out.u1, out.r1 = ledger(env.drive, u), ledger(env.drive, r)
        killed = TC.killed_root() / r
        out.killed_files = sorted(p.name for p in (killed / "resume").iterdir()) if killed.is_dir() else None
        out.local_r_after_kill = (C.runs_root() / r).exists()
        out.r_drive_slots = M.slots_on_drive(env.drive, r)
        out.refused = run_tool("start", "statecheck", "--units-now", "98")  # no wait yet
        env.fake.stale_reads = 2  # the one wait matches on its third read
        out.wait = run_tool("statecheck-wait")
        out.waits = M.wait_results(env.drive, r)
        calls, queries = [], len(env.fake.queries)
        mp.setattr(M, "api_service", lambda: calls.append(1) or env.fake)
        out.wait_again = run_tool("statecheck-wait")
        out.wait_again_reads = (len(calls), len(env.fake.queries) - queries)
        mp.setattr(M, "api_service", lambda: env.fake)
        out.waits_after = M.wait_results(env.drive, r)
        out.p2_pid, out.p2_spec, out.p2_text = start_and_wait("statecheck", "97")
        out.r2 = ledger(env.drive, r)
        out.again = run_tool("start", "statecheck", "--units-now", "96")
        out.judge = run_tool("statecheck-judge")
        out.judge_rec = M.records(env.drive, "statecheck")[-1][1]
        out.finish = run_tool("finish-check")
        drop_big_pt(TC.killed_root())
    finally:
        mp.undo()
    yield out
    drop_big_pt(tmp)


@SLOW
def test_03_a_phase_1_runs_u_then_stops_r_and_moves_its_folder(flow):
    u, r = sc_rid("u"), sc_rid("r")
    assert "phase 1" in flow.p1_text and f"runs: {u} (from scratch)" in flow.p1_text
    assert [c["entry"] for c in flow.p1_spec["commands"]] == ["train", "statecheck_kill"]
    kill_cmd = flow.p1_spec["commands"][1]["command"]
    assert kill_cmd[3] == str(M.ENTRY) and kill_cmd[4:14] == [
        "--stop-run", r, "--marker", str(flow.env.content / "exp07_supervisor" / f"process_{flow.p1_pid}" / "kill_r.json"),
        "--stop-after", "7", "--state-step", "6", "--slot", "a"]
    targv = kill_cmd[kill_cmd.index("--") + 1:]
    assert targv[targv.index("--state-at-steps") + 1] == "2,4,6" and "--deterministic" in targv
    assert targv[targv.index("--mirror-dir") + 1] == str(flow.env.drive)
    assert flow.u1["status"] == "complete" and flow.u1["settings_sha256_matches"] is True
    assert flow.r1["status"] == M.KILLED and flow.r1["kill"]["after_step"] == 7
    assert flow.r1["kill"]["state_step"] == 6 and flow.r1["kill"]["slot"] == "a"
    assert flow.r1["kill"]["mirror_row"]["mode"] == "inplace" and flow.r1["kill"]["mirror_row"]["result"] == "ok"
    assert flow.r1["exit_code"] != 0 and flow.p1_spec["halted"] is None
    assert flow.local_r_after_kill is False and flow.killed_files == ["state_a.pt", "state_b.pt"]
    assert set(flow.r_drive_slots) == {"a", "b"} and not any(v["blank"] for v in flow.r_drive_slots.values())
    for led in (flow.u1, flow.r1):  # stage 2's summary and the values the runs use
        assert led["stage2_summary"] == dict(file=flow.env.setup["stage2"]["file"],
                                             sha256=flow.env.setup["stage2"]["sha256"])
        assert led["stage2_values_used"] == dict(radius="keep", add_09995=True)
        assert led["stage2_sources"] == dict(radius="after_sweeps.rule_E.radius",
                                             add_09995="after_sweeps.rule_G.add_09995")
        assert led["cost_check"]["ok"] is True and led["drive_usage_bytes"] == 1000


@SLOW
def test_03_b_one_wait_matches_and_a_second_is_refused_unread(flow):
    r = sc_rid("r")
    code, text = flow.refused
    assert code == M.EXIT_REFUSED
    assert "the first statecheck-wait result of this attempt is None, not matched true" in text
    code, text = flow.wait
    assert code == 0 and "matched True" in text
    (w,) = flow.waits
    assert w["matched"] is True and w["reads"] == 3 and w["run_id"] == r and w["attempt"] == 1
    assert w["local"]["state_a.pt"]["md5"] == w["drive_last"]["files"]["state_a.pt"]["md5"]
    assert re.fullmatch(rf"wait_{re.escape(r)}_\d{{8}}T\d{{6}}Z\.json", w["file"])
    # reported only: the seconds from the kill (the entry's marker, in the ledger) to the wait's start
    assert w["kill_epoch"] == flow.r1["kill"]["epoch"] and isinstance(w["since_kill_at_start_s"], float)
    assert 0 <= w["since_kill_at_start_s"] and w["kill_epoch"] + w["since_kill_at_start_s"] <= w["epoch"]
    # a second wait of the attempt: refused, the Drive API never read, no new result
    code, text = flow.wait_again
    assert code == M.EXIT_REFUSED and flow.wait_again_reads == (0, 0) and flow.waits_after == flow.waits
    assert f"{w['file']} (matched True, " in text
    assert "statecheck-waitは(r)を止めるごとに1回（todo3.md）。matched Falseなら相談する" in text


@SLOW
def test_03_c_phase_2_resumes_r_from_slot_a_on_drive(flow):
    r = sc_rid("r")
    assert "phase 2" in flow.p2_text and "resumed from Drive's slots" in flow.p2_text
    cmd = flow.p2_spec["commands"][0]
    targv = cmd["command"][cmd["command"].index(str(M.TRAIN)) + 1:]
    assert targv[targv.index("--resume-from-slots") + 1] == str(flow.env.drive / r / "resume")
    assert flow.r2["status"] == "complete" and len(flow.r2["segments"]) == 2
    assert flow.r2["segments"][0]["status"] == M.KILLED and flow.r2["kill"] == flow.r1["kill"]
    assert flow.r2["resumes"][0]["reopened_from"] == M.KILLED and flow.r2["resumes"][0]["select"]["chosen"] == "a"
    res = json.loads((flow.env.drive / r / "config.resume1.json").read_text())["resume"]
    assert (res["slot"], res["step"], res["records_from"]["kind"]) == ("a", 6, "mirror")
    slots = {s["slot"]: s for s in res["slots"]}
    assert (slots["a"]["step"], slots["a"]["ok"], slots["b"]["step"], slots["b"]["ok"]) == (6, True, 4, True)
    code, text = flow.again
    assert code == 0 and "nothing to start" in text and "statecheck-judge" in text


@SLOW
def test_03_d_the_judge_passes_criteria_1_to_4(flow):
    code, text = flow.judge
    rec = flow.judge_rec
    assert code == 0, text
    assert rec["kind"] == "judge" and rec["criteria"] == {"1": True, "2": True, "3": True, "4": True, "5": None}
    (w,) = flow.waits
    assert rec["details"]["3"] == dict(file=w["file"], matched=True, seconds=w["seconds"], limit_s=600, results=1,
                                       kill_epoch=w["kill_epoch"], since_kill_at_start_s=w["since_kill_at_start_s"])
    assert rec["record_id"] == "exp07-todo3-statecheck_a100_a1" and rec["passed_1to4"] is True
    assert rec["details"]["1"]["losses_u"] == rec["details"]["1"]["losses_r"] and \
        sorted(rec["details"]["1"]["losses_u"]) == sorted(V3)
    assert rec["details"]["4"]["size_wanted"] == 26 == len(T.SLOT_BLANK) == len(M.SLOT_BLANK)
    assert M.SLOT_BLANK == T.SLOT_BLANK
    for o in rec["details"]["4"]["order"].values():
        assert o["ok"] and min(o["end_rows"]) < min(o["blank_rows"])
    assert rec["det_report"]["run_id"] is None and rec["det_report"]["same_as_u"] is False  # no stage-2 det here
    assert f"{sc_rid('r')}/val.jsonl" in rec["files"] and M.TALK_SC not in text
    code, text = flow.finish
    assert code == 0 and text.strip().endswith("OK"), text


def copy_drive(flow, name):
    dst = flow.env.drive.parent / name
    shutil.copytree(flow.env.drive, dst)
    return dst


@SLOW
def test_03_e_a_changed_final_val_makes_criterion_1_false(flow, monkeypatch):
    apply_env(monkeypatch, flow.env)
    drive = copy_drive(flow, "todo3_tamper_val")
    val = drive / sc_rid("r") / "val.jsonl"
    rows = [json.loads(x) for x in val.read_text().splitlines()]
    last = rows[-1]
    assert "final" in last["kinds"] and last["step"] == 9
    last["versions"]["raw"]["loss"] += 1e-7
    val.write_text("".join(json.dumps(x) + "\n" for x in rows))
    code, text = run_tool("statecheck-judge", "--drive", str(drive))
    rec = M.records(drive, "statecheck")[-1][1]
    assert code == 1 and M.TALK_SC in text
    assert rec["criteria"]["1"] is False and rec["details"]["1"]["sha_equal"] is True
    assert [rec["criteria"][n] for n in "234"] == [True, True, True]


@SLOW
def test_03_f_a_slot_size_on_drive_other_than_26_makes_criterion_4_false(flow, monkeypatch):
    apply_env(monkeypatch, flow.env)
    monkeypatch.setenv("EXP07_TEST_BLANK_MAX_S", "0.3")
    drive = copy_drive(flow, "todo3_tamper_size")
    fid = flow.env.fake.rel(drive / sc_rid("u") / "resume")
    flow.env.fake.size[(fid, "state_b.pt")] = 27
    try:
        code, text = run_tool("statecheck-judge", "--drive", str(drive))
    finally:
        flow.env.fake.size.clear()
    rec = M.records(drive, "statecheck")[-1][1]
    assert code == 1 and M.TALK_SC in text
    assert rec["criteria"]["4"] is False and rec["details"]["4"]["sizes_ok"] is False
    assert rec["details"]["4"]["seconds"] >= 0.3 and rec["details"]["4"]["reads"] >= 2
    assert [rec["criteria"][n] for n in "123"] == [True, True, True]


def test_03_g_the_entry_stops_only_after_the_slots_ok_copy(tmp_path):
    run_dir = tmp_path / "rid_r"
    run_dir.mkdir()
    log = run_dir / "mirror_log.jsonl"
    fake_t = SimpleNamespace(_logfile=str(run_dir / "log.txt"), ToolError=RuntimeError)
    killed = []
    marker = tmp_path / "kill.json"
    hook = E.make_hook(fake_t, "rid_r", marker, 50, 45, "a", wait_s=0.3, kill=lambda: killed.append(1))
    hook("step", 49)
    hook("val", 50)
    assert not killed and not marker.exists()
    with pytest.raises(RuntimeError, match="no copy of slot a of step 45"):
        hook("step", 50)
    rows = [dict(file="resume/state_a.pt", step=45, result="ok"),  # no mode: not a slot's copy
            dict(file="resume/state_b.pt", step=45, mode="inplace", result="ok"),
            dict(file="resume/state_a.pt", step=30, mode="inplace", result="ok")]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(RuntimeError):
        hook("step", 50)
    log.write_text(log.read_text() + json.dumps(dict(file="resume/state_a.pt", step=45, mode="inplace",
                                                     result="sha256_mismatch")) + "\n")
    hook("step", 50)  # not ok: returns, the mirror's error ends the run
    assert not killed and not marker.exists()
    log.write_text(json.dumps(dict(file="resume/state_a.pt", step=45, mode="inplace", result="ok")) + "\n")
    hook("step", 50)
    assert killed == [1] and json.loads(marker.read_text())["slot"] == "a"
    other = E.make_hook(SimpleNamespace(_logfile=str(tmp_path / "u" / "log.txt"), ToolError=RuntimeError), "rid_r",
                        tmp_path / "k2.json", 50, 45, "a", wait_s=0.1, kill=lambda: killed.append(2))
    other("step", 50)  # another run of the process is never stopped
    assert killed == [1]
    with pytest.raises(ValueError):
        E.make_hook(fake_t, "rid_r", marker, 50, 45, "c")


def killed_r(env, *, kill_epoch=None):
    """Made-up records of phase 1's end: (u) complete, (r) killed_for_statecheck (with the entry's marker as its
    ledger's kill when kill_epoch is given), (r)'s moved folder with its two slots, and the same two on Drive."""
    u, r = sc_rid("u"), sc_rid("r")
    put_ledger(env.drive, u, "complete")
    put_complete_end(env.drive, u)
    put_ledger(env.drive, r, M.KILLED, **({} if kill_epoch is None else dict(kill=dict(
        run_id=r, after_step=7, state_step=6, slot="a", epoch=kill_epoch))))
    for name, fill in (("state_a.pt", b"a"), ("state_b.pt", b"b")):
        for root in (TC.killed_root(), env.drive):
            (root / r / "resume").mkdir(parents=True, exist_ok=True)
            (root / r / "resume" / name).write_bytes(fill * 4096)
    return r


TALK_WAIT = "statecheck-waitは(r)を止めるごとに1回（todo3.md）。matched Falseなら相談する"


def test_03_h_a_wait_that_times_out_refuses_phase_2_and_a_second_wait_unread(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    kill_epoch = time.time() - 5
    r = killed_r(env, kill_epoch=kill_epoch)
    monkeypatch.setenv("EXP07_TEST_WAIT_MAX_S", "0.4")
    env.fake.stale_reads = 10 ** 6
    code, text = run_tool("statecheck-wait")
    assert code == 1 and "matched False" in text
    (w,) = M.wait_results(env.drive, r)
    assert w["matched"] is False and w["reads"] >= 2 and w["seconds"] >= 0.4
    assert w["kill_epoch"] == kill_epoch and w["since_kill_at_start_s"] >= 5
    code, text = run_tool("start", "statecheck", "--units-now", "98")
    assert code == M.EXIT_REFUSED and "the first statecheck-wait result of this attempt is False, not matched true" \
        in text and nothing_started()
    # the second wait: refused before the Drive API is read, even with Drive's slots now readable
    env.fake.stale_reads = 0
    calls, queries = [], len(env.fake.queries)
    monkeypatch.setattr(M, "api_service", lambda: calls.append(1) or env.fake)
    code, text = run_tool("statecheck-wait")
    assert code == M.EXIT_REFUSED and calls == [] and len(env.fake.queries) == queries
    assert f"{r} already has a statecheck-wait result: {w['file']} (matched False, " in text and TALK_WAIT in text
    assert M.wait_results(env.drive, r) == [w]
    code, text = run_tool("start", "statecheck", "--units-now", "97")
    assert code == M.EXIT_REFUSED and "is False, not matched true" in text and nothing_started()


def test_03_i_a_duplicate_name_on_drive_is_not_matched_and_refuses_phase_2(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    r = killed_r(env)  # no kill in the ledger: the reported seconds are null
    monkeypatch.setenv("EXP07_TEST_WAIT_MAX_S", "0.4")
    env.fake.extra[env.fake.rel(env.drive / r / "resume")] = [dict(id="dup", name="state_a.pt", size="1",
                                                                   md5Checksum="1" * 32)]
    code, text = run_tool("statecheck-wait")
    assert code == 1 and "matched False" in text
    (w,) = M.wait_results(env.drive, r)
    assert w["matched"] is False and w["drive_last"]["files"]["state_a.pt"]["count"] == 2
    assert w["drive_last"]["files"]["state_b.pt"]["count"] == 1 and w["reads"] >= 2
    assert w["kill_epoch"] is None and w["since_kill_at_start_s"] is None
    code, text = run_tool("start", "statecheck", "--units-now", "98")
    assert code == M.EXIT_REFUSED and "is False, not matched true" in text and nothing_started()


def put_wait(drive, rid, name, **fields):
    folder = M.statecheck_dir(drive)
    folder.mkdir(parents=True, exist_ok=True)
    rec = dict(run_id=rid, attempt=1, file=name, **fields)
    (folder / name).write_text(json.dumps(rec))
    return rec


def test_03_j_phase_2_and_criterion_3_use_the_attempts_first_wait(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setenv("EXP07_TEST_BLANK_MAX_S", "0.3")
    u, r = sc_rid("u"), killed_r(env, kill_epoch=990.0)
    # the first by epoch, though its name sorts after the other's
    first = put_wait(env.drive, r, f"wait_{r}_20261225T160000Z.json", matched=False, seconds=600.1, reads=60,
                     epoch=1000.0, kill_epoch=990.0, since_kill_at_start_s=10.0)
    put_wait(env.drive, r, f"wait_{r}_20261225T150000Z.json", matched=True, seconds=2.0, reads=2, epoch=2000.0,
             kill_epoch=990.0, since_kill_at_start_s=1008.0)
    assert M.first_wait(env.drive, r) == first
    code, text = run_tool("start", "statecheck", "--units-now", "98")
    assert code == M.EXIT_REFUSED and "is False, not matched true" in text and nothing_started()
    code, text = run_tool("statecheck-wait")
    assert code == M.EXIT_REFUSED and first["file"] in text and TALK_WAIT in text
    # the judge, with (u) and (r) complete (made-up records)
    for rid in (u, r):
        put_ledger(env.drive, rid, "complete")
        (env.drive / rid / "end.json").write_text(json.dumps(dict(run_id=rid, status="complete",
                                                                  final_params_sha256="f" * 64)))
        (env.drive / rid / "val.jsonl").write_text(json.dumps(dict(step=M.sc_steps(), kinds=["final"],
                                                                   versions={"raw": dict(loss=3.5)})) + "\n")
    code, text = run_tool("statecheck-judge")
    rec = M.records(env.drive, "statecheck")[-1][1]
    assert code == 1 and M.TALK_SC in text and rec["kind"] == "judge"
    assert rec["criteria"]["1"] is True and rec["criteria"]["3"] is False
    assert rec["details"]["3"] == dict(file=first["file"], matched=False, seconds=600.1, limit_s=600, results=2,
                                       kill_epoch=990.0, since_kill_at_start_s=10.0)
    assert f"statecheck/{first['file']}" in rec["files"]
    assert "since_kill_at_start_s" in text.split("criterion 3:")[1].splitlines()[0]


# ----------------------------------------------------------------------------- test 4: trash

def trash_setup(flow, monkeypatch, name):
    apply_env(monkeypatch, flow.env)
    drive = copy_drive(flow, name)
    put_complete_end(drive, target_rid(3))
    put_ledger(drive, target_rid(3), "complete")
    return drive


def trashed(fake, drive, rid, name, sub="resume"):
    fake.trash.append(dict(parent=fake.rel(drive / rid / sub if sub else drive / rid), name=name, size=123,
                           trashedTime="2026-12-25T10:00:00.000Z"))


@SLOW
def test_04_a_trash_passes_with_none_and_copies_criteria_1_to_4(flow, monkeypatch):
    drive = trash_setup(flow, monkeypatch, "todo3_trash_none")
    fake = flow.env.fake
    old = drive / "exp07-todo3-statecheck_a100_a1" / "record.json"
    before = old.read_bytes()
    trashed(fake, drive, target_rid(3), "state_a.pt")  # another folder's trash is not counted
    trashed(fake, drive, sc_rid("r"), "state_a.pt", sub=None)  # the run folder itself is not resume/
    fake.quota["usageInDriveTrash"] = "5000"
    try:
        code, text = run_tool("trash", "--drive", str(drive))
    finally:
        fake.trash.clear()
        fake.quota["usageInDriveTrash"] = "0"
    assert code == 0, text
    assert "criterion 5: True (0 trashed files" in text and M.TALK_TRASH not in text
    assert old.read_bytes() == before
    folder, rec = M.last_statecheck(drive)
    assert folder.name == "exp07-todo3-statecheck_a100_a2" and rec["kind"] == "trash"
    assert rec["criteria"] == {"1": True, "2": True, "3": True, "4": True, "5": True}
    assert rec["copied_from"] == dict(record_id="exp07-todo3-statecheck_a100_a1",
                                      record_sha256=hashlib.sha256(before).hexdigest())
    assert rec["usage_in_drive_trash"]["diff"] == 5000 and rec["usage_in_drive_trash"]["setup"] == "0"
    assert set(rec["details"]["5"]["folders"]) == {sc_rid("u"), sc_rid("r")}


@SLOW
def test_04_b_trash_fails_with_one_file_of_any_name_every_page_and_every_attempt(flow, monkeypatch):
    drive = trash_setup(flow, monkeypatch, "todo3_trash_one")
    fake = flow.env.fake
    trashed(fake, drive, sc_rid("r"), "whatever.bin")
    try:
        code, text = run_tool("trash", "--drive", str(drive))
    finally:
        fake.trash.clear()
    rec = M.last_statecheck(drive)[1]
    assert code == 1 and M.TALK_TRASH in text and "criterion 5: False (1 trashed" in text
    assert rec["criteria"]["5"] is False and rec["details"]["5"]["trashed"][0]["name"] == "whatever.bin"
    assert rec["details"]["5"]["trashed"][0]["run_id"] == sc_rid("r") and rec["details"]["5"]["count"] == 1
    # an attempt the judge did not use counts too, and every page is read
    extra = drive / sc_rid("u", 2) / "resume"
    extra.mkdir(parents=True)
    fake.page = 1
    for n in ("a.tmp", "state_b.pt", "x"):
        trashed(fake, drive, sc_rid("u", 2), n)
    try:
        code, text = run_tool("trash", "--drive", str(drive))
    finally:
        fake.trash.clear()
        fake.page = 1000
    rec = M.last_statecheck(drive)[1]
    assert code == 1 and rec["details"]["5"]["count"] == 3
    assert rec["copied_from"]["record_id"] == "exp07-todo3-statecheck_a100_a2"  # copied from the last record
    assert rec["criteria"]["1"] is True and rec["criteria"]["5"] is False


def test_04_c_trash_waits_for_target3_and_criteria_1_to_4(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    code, out = run_tool("trash")
    assert code == M.EXIT_REFUSED and "trash waits until target3 is complete" in out
    put_complete_end(env.drive, target_rid(3))
    put_ledger(env.drive, target_rid(3), "complete")
    code, out = run_tool("trash")
    assert code == M.EXIT_REFUSED and "criteria 1 to 4" in out
    put_sc_record(env.drive, {1: True, 2: True, 3: True, 4: False})
    code, out = run_tool("trash")
    assert code == M.EXIT_REFUSED and "criteria 1 to 4" in out


# ----------------------------------------------------------------------------- test 5: target runs

def target_ready(env):
    put_sc_record(env.drive, {1: True, 2: True, 3: True, 4: True})


def partial_target(env, *, kill_after=5, states="2,4"):
    """Line 3's target attempt 1 stopped after step kill_after (a lost runtime): its keys as start makes them, slots
    a and b after steps 2 and 4 on Drive's mirror, its local folder gone and its ledger interrupted."""
    plan = M.target_plan(env.drive, "target3", M.choose_summary()["values"])
    run = plan["commands"][0]["runs"][0]["run"]
    rid = run["run_id"]
    runs_file = env.content / "partial_runs.json"
    runs_file.write_text(json.dumps([run]))
    marker = env.content / "partial_kill.json"
    cmd = [str(env.torchrun), "--standalone", "--nproc_per_node=1", str(M.ENTRY), "--stop-run", rid, "--marker",
           str(marker), "--stop-after", str(kill_after), "--state-step", states.split(",")[-1], "--slot",
           "ab"[len(states.split(",")) - 1], "--", "--runs", str(runs_file), "--out-dir", str(C.runs_root()),
           "--resume-every", "none", "--state-at-steps", states, "--on-nonfinite", "stop_process", "--mirror-dir",
           str(env.drive), "--no-compile"]
    res = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True, timeout=900)
    assert marker.exists(), res.stdout[-3000:] + res.stderr[-3000:]
    shutil.rmtree(C.runs_root() / rid)
    put_ledger(env.drive, rid, "interrupted", role="target", optimizer_config_hash=M.settings_sha256(run))
    return rid, run


@SLOW
def test_05_a_keys_arguments_ledger_and_the_30_minute_rule(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path, mode="normal")
    target_ready(env)
    monkeypatch.setenv("EXP07_TEST_CLOCK_X", "100000")  # 30 minutes of the run's clock pass in 18 ms
    pid, spec, text = start_and_wait("target3")
    rid = target_rid(3)
    led = ledger(env.drive, rid)
    assert led["status"] == "complete" and spec["halted"] is None and led["settings_sha256_matches"] is True
    want = I.target_keys(3, 1, lr=CENTERS[3], aux_mult=0.5, radius="keep", add_09995=True,
                         data_dir=str(TC.data_dir()), reserved_files=str(TC.reserved_json_local()))
    runs = json.loads(Path(spec["commands"][0]["runs_file"]).read_text())
    assert runs == [M.shrink(want["run"], "target")] and runs[0]["ewa_taus"] == [0.9, 0.9995]
    pargs = I.process_args("target", mirror_dir=env.drive, mode="normal")
    assert led["process_args"] == pargs and "--deterministic" not in pargs
    cmdline = spec["commands"][0]["command"]
    assert cmdline[cmdline.index(str(M.TRAIN)) + 1:] == ["--runs", spec["commands"][0]["runs_file"], "--out-dir",
                                                         str(C.runs_root())] + pargs + ["--no-compile"]
    assert led["stage2_summary"]["file"] == env.setup["stage2"]["file"]
    assert led["stage2_values_used"] == dict(center=CENTERS[3], aux_mult=0.5, radius="keep", add_09995=True,
                                             mode="normal", mark=None)
    assert led["stage2_sources"]["center"] == "after_sweeps.recentered.3.center"
    assert led["stage2_sources"]["mode"] == "rule_H.value.mode" and led["stage2_marked"] == []
    assert led["method"] == "muonh_l8_d384_ns5_mu0950" and led["role"] == "target" and led["item"] == "target3"
    assert led["estimated_gpu_hours"] == round(3.08 / I2.A100_UNITS_PER_HOUR, 4)
    assert led["cost_check"]["ok"] is True and led["wandb_status"] == "not_attempted"
    rows = [json.loads(x) for x in (env.drive / rid / "state_index.jsonl").read_text().splitlines()]
    minutes = [r for r in rows if r.get("trigger") == "minutes"]
    assert minutes and [r["slot"] for r in minutes][:2] == ["a", "b"]
    assert all(0 < r["step"] < 6 for r in minutes) and rows[-1]["kind"] == "blank"
    assert M.slots_on_drive(env.drive, rid) == dict(a=dict(size=26, blank=True), b=dict(size=26, blank=True))
    code, out = run_tool("start", "target3", "--units-now", "90")
    assert code == 0 and "nothing to start: target3 is complete" in out
    drop_big_pt(tmp_path)


@SLOW
def test_05_b_an_interrupted_run_resumes_in_the_same_attempt(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    target_ready(env)
    rid, _ = partial_target(env)
    pid, spec, text = start_and_wait("target3")
    assert "resumed from Drive's slots" in text and f"if the resume is refused: {target_rid(3, 2)}" in text
    led = ledger(env.drive, rid)
    assert led["status"] == "complete" and len(led["segments"]) == 2
    assert led["resumes"][0]["reopened_from"] == "interrupted" and led["resumes"][0]["select"]["chosen"] == "b"
    res = json.loads((env.drive / rid / "config.resume1.json").read_text())["resume"]
    assert (res["slot"], res["step"], res["records_from"]["kind"]) == ("b", 4, "mirror")
    assert [c["run_ids"] for c in spec["commands"]] == [[rid]] and not (env.drive / target_rid(3, 2)).exists()
    drop_big_pt(tmp_path)


@SLOW
def test_05_c_both_slots_broken_records_resume_refused_and_runs_the_next_attempt(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    target_ready(env)
    rid, _ = partial_target(env)
    for s in ("a", "b"):
        p = env.drive / rid / "resume" / f"state_{s}.pt"
        with open(p, "r+b") as f:
            f.seek(p.stat().st_size // 2)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 0xFF]))
    pid, spec, text = start_and_wait("target3")
    old = ledger(env.drive, rid)
    assert old["status"] == "interrupted" and len(old["resume_refused"]) == 1
    sel = old["resume_refused"][0]["select"]
    assert sel["chosen"] is None and sel["run_id"] == rid and [s["ok"] for s in sel["slots"]] == [False, False]
    new = ledger(env.drive, target_rid(3, 2))
    assert new["status"] == "complete" and new["attempt"] == 2 and new["retry_of"] == rid
    assert [c["run_ids"] for c in spec["commands"]] == [[rid], [target_rid(3, 2)]] and spec["halted"] is None
    assert spec["commands"][1]["fallback_of"] == 0
    drop_big_pt(tmp_path)


@SLOW
def test_05_d_no_slot_runs_the_next_attempt_from_scratch(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    target_ready(env)
    rid = target_rid(3)
    put_ledger(env.drive, rid, "interrupted")
    (env.drive / rid / "resume").mkdir(parents=True)
    (env.drive / rid / "resume" / "state_a.pt").write_bytes(M.SLOT_BLANK)  # a blanked slot is no slot
    plan = M.target_plan(env.drive, "target3", M.choose_summary()["values"])
    assert [c["entry"] for c in plan["commands"]] == ["train"]
    assert plan["commands"][0]["runs"][0]["run"]["run_id"] == target_rid(3, 2)
    pid, spec, text = start_and_wait("target3")
    assert ledger(env.drive, target_rid(3, 2))["status"] == "complete" and ledger(env.drive, rid)["status"] == \
        "interrupted"
    drop_big_pt(tmp_path)


# ----------------------------------------------------------------------------- test 6: decisions

def loss_at(step, line, i):
    return 3.4 + 0.05 * (3 - line) + 6.5 * math.exp(-step / 90) + 0.002 * i


def put_target_records(drive, *, versions=V3):
    """The three complete target runs as Drive holds them: val rows on the subset's grid at todo3's real steps, the
    whole val at 514 to 726 (raw) and 763 (every version) with class sums, config.json and end.json."""
    for line in (3, 2, 1):
        rid = target_rid(line)
        folder = drive / rid
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for s in (0,) + I.COARSE_STEPS + (I.STEPS,):
            kinds = ["final"] if s == I.STEPS else (["initial"] if s == 0 else ["grid"])
            rows.append(dict(step=s, kinds=kinds, subset_m=4, train_time_s=0.5 * s * (1.2 if line == 1 else 1),
                             versions={v: dict(loss=loss_at(s, line, i)) for i, v in enumerate(versions)}))
        for s in I.FULL_RAW_STEPS + (I.STEPS,):
            vs = versions if s == I.STEPS else ["raw"]
            rows.append(dict(step=s, kinds=["extra"], subset_m=1, versions={v: dict(
                loss=loss_at(s, line, i), class_sums=[(loss_at(s, line, i) + 0.0001 * r) * 1280 * 1024
                                                      for r in range(8)]) for i, v in enumerate(vs)}))
        (folder / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "config.json").write_text(json.dumps(dict(ewa=dict(versions=versions), val=dict(class_seqs=1280),
                                                            model=dict(seq_len=1024))))
        (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status="complete")))
        put_ledger(drive, rid, "complete")


def test_06_a_decisions_writes_each_file_once_then_says_same(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path, marks={3: "端"})
    code, out = run_tool("decisions")
    assert code == 0 and "rules T, E and C wait" in out and "next: statecheck" in out
    put_target_records(env.drive)
    code, out = run_tool("decisions")
    assert code == 0, out
    assert "decisions/target.json: written" in out and "decisions/common_tokens.json: written" in out
    t = json.loads((env.drive / "decisions" / "target.json").read_text())
    ct = json.loads((env.drive / "decisions" / "common_tokens.json").read_text())
    assert t["value"]["line"] == 1 and t["value"]["L_star"] == str(
        Decimal(repr(loss_at(763, 1, 0))) + Decimal("0.01"))
    assert t["inputs"]["versions"] == V3 and t["inputs"]["summary"]["file"] == "todo2_20261224T213000Z.json"
    assert set(t["inputs"]["runs"]) == {"1", "2", "3"} and t["inputs"]["runs"]["3"]["run_id"] == target_rid(3)
    assert t["inputs"]["runs"]["3"]["files"]["val.jsonl"] == hashlib.sha256(
        (env.drive / target_rid(3) / "val.jsonl").read_bytes()).hexdigest()
    assert set(ct["value"]) == {"E", "C"} and ct["value"]["C"]["T_c"] == I.B * ct["value"]["C"]["steps"]
    assert f"L* = {t['value']['L_star']} (line 1)" in out and f"T_c = {ct['value']['C']['T_c']}" in out
    assert "rule F: reference" in out and M.MARKED_NOTE + ": line 3 (端)" in out
    before = {n: (env.drive / "decisions" / n).read_bytes() for n in ("target.json", "common_tokens.json")}
    code, out = run_tool("decisions")
    assert "decisions/target.json: same" in out and "decisions/common_tokens.json: same" in out
    assert before == {n: (env.drive / "decisions" / n).read_bytes() for n in before}
    # a value that the records no longer give is "differs", and the file stays
    stored = json.loads(before["target.json"])
    stored["value"]["L_star"] = "9.99"
    (env.drive / "decisions" / "target.json").write_text(json.dumps(stored))
    code, out = run_tool("decisions")
    assert "decisions/target.json: differs" in out


def test_06_b_rule_c_valueerror_leaves_common_tokens_unwritten(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    put_target_records(env.drive)

    def refuse(e):
        raise ValueError("ceil(1.25 x 800.0) = 1000 steps is over 954")
    monkeypatch.setattr(RU, "common_tokens", refuse)
    code, out = run_tool("decisions")
    assert code == 0 and "decisions/target.json: written" in out
    assert "rule C: ceil(1.25 x 800.0) = 1000 steps is over 954: decisions/common_tokens.json is not written" in out
    assert (env.drive / "decisions" / "target.json").exists()
    assert not (env.drive / "decisions" / "common_tokens.json").exists()


def test_06_c_versions_other_than_the_summarys_are_refused(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    put_target_records(env.drive, versions=["raw", "ewa0.9:keep"])
    code, out = run_tool("decisions")
    assert code == 1 and "not the summary's" in out and not (env.drive / "decisions").exists()


# ----------------------------------------------------------------------------- test 7: finish-check and repush

def local_ledger(rid, led):
    p = C.supervisor_root() / rid / "ledger.json"
    C.write_checked(p, C.json_text(led))
    return p


def test_07_a_finish_check_and_repush_leave_drives_wandb_fields(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    rid = sc_rid("u")
    mine = dict(REQ, run_id=rid, status="complete", wandb_status="not_attempted", wandb_url=None, note="a")
    local = local_ledger(rid, mine)
    theirs = dict(mine, wandb_status="ok", wandb_url="https://wandb.ai/x/y/runs/z", wandb_error=None)
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(theirs))
    code, out = run_tool("finish-check")
    assert code == 0 and out.strip() == "OK"
    M.repush(env.drive)
    assert ledger(env.drive, rid) == theirs and json.loads(local.read_text()) == mine
    # other fields differ: NOT OK, and the repush writes the local ledger with Drive's W&B fields
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(dict(theirs, note="b")))
    code, out = run_tool("finish-check")
    assert code == 1 and f"NOT OK: {rid}: Drive's ledger is not the local one" in out
    M.repush(env.drive)
    want = dict(mine, wandb_status="ok", wandb_url="https://wandb.ai/x/y/runs/z", wandb_error=None)
    assert ledger(env.drive, rid) == want and json.loads(local.read_text()) == want
    assert TC.ledger_path(env.drive, rid).read_bytes() == local.read_bytes()
    code, out = run_tool("finish-check")
    assert code == 0
    # no ledger on Drive: the local one is written
    rid2 = sc_rid("r")
    local_ledger(rid2, dict(mine, run_id=rid2))
    code, out = run_tool("finish-check")
    assert code == 1 and f"{rid2}: Drive's ledger is not the local one" in out
    M.repush(env.drive)
    assert ledger(env.drive, rid2) == dict(mine, run_id=rid2)
    # a running ledger is not OK and is not copied
    local_ledger(rid2, dict(mine, run_id=rid2, status="running"))
    code, out = run_tool("finish-check")
    assert code == 1 and f"{rid2}: its ledger is still running" in out


def test_07_b_a_blank_row_that_failed_is_a_note(monkeypatch, tmp_path):
    fake_env(monkeypatch, tmp_path)
    rid = sc_rid("u")
    folder = C.runs_root() / rid
    folder.mkdir(parents=True)
    rows = [dict(file="end.json", step=9, result="ok", sha256="e"),
            dict(file="resume/state_a.pt", step=9, mode="blank", result="ok"),
            dict(file="resume/state_b.pt", step=9, mode="blank", result="error: OSError('no space')")]
    (folder / "mirror_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, out = run_tool("finish-check")
    assert code == 0 and "NOTE: " in out and "resume/state_b.pt" in out and out.strip().endswith("OK")
    killed = TC.killed_root() / sc_rid("r")  # the moved folder's copies count too
    killed.mkdir(parents=True)
    (killed / "mirror_log.jsonl").write_text(json.dumps(dict(file="val.jsonl", step=7, result="sha256_mismatch"))
                                             + "\n")
    code, out = run_tool("finish-check")
    assert code == 1 and f"NOT OK: {sc_rid('r')}: copy not ok: val.jsonl" in out


# ----------------------------------------------------------------------------- test 8: drivecheck

@SLOW
def test_08_drivecheck_matches_every_file_of_both_statecheck_runs(flow, monkeypatch, tmp_path):
    apply_env(monkeypatch, flow.env)
    code, out = run_tool("drivecheck")  # from the A100's own boot id: nothing can be checked
    rec = M.records(flow.env.drive, "drivecheck")[-1][1]
    assert code == 1 and rec["runs_checked"] == [] and sorted(rec["runs_not_checkable"]) == sorted(
        [sc_rid("u"), sc_rid("r")])
    other = tmp_path / "boot_cpu"
    other.write_text("boot-cpu\n")
    monkeypatch.setenv("EXP07_BOOT_ID_FILE", str(other))
    monkeypatch.setenv("EXP07_FAKE_GPU", "")
    code, out = run_tool("drivecheck")
    rec = M.records(flow.env.drive, "drivecheck")[-1][1]
    assert code == 0, out
    assert rec["record_id"].startswith("exp07-todo3-drivecheck_cpu_a") and rec["status"] == "complete"
    assert sorted(rec["runs_checked"]) == sorted([sc_rid("u"), sc_rid("r")]) and rec["every_run_checked"]
    assert rec["checked_all_match"] is True and rec["counts"]["mismatch"] == rec["counts"]["missing"] == 0
    assert all(v["match"] and v["files"] > 0 for v in rec["per_run"].values())
    names = {f["file"] for f in rec["files"] if f["run_id"] == sc_rid("r")}
    assert {"config.resume1.json", "val.jsonl", "end.json", "resume/state_a.pt"} <= names


from decimal import Decimal  # noqa: E402  (test 6's L* is checked in decimals)
