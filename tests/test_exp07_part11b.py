"""exp07 part 11b (the request of 2026-12-24, sec. 3.6, and the answers of the same day): todo2's Colab tool
(todo2_run.py and its supervisor), its summary (exp07_todo2_check.py), its W&B upload (todo2_upload_wandb.py), the
notebook and the README. CPU only, no GPU, no network, compile off; nothing is uploaded (the upload functions are
replaced).

The supervisor runs as on Colab, as its own process, with a fake torchrun (train_exp07.py, or todo2_run.py's sweep
entry, in-process at seq_len 64), a fake nvidia-smi and a fake torch probe, as stage 1's tests do (this file keeps its
own copy: it imports no other part's test file but the README's undos of tests/test_exp07_todo4_results.py,
test_exp07_part16.py, test_exp07_part15b_docs.py,
test_exp07_todo5.py, test_exp07_part14b_docs.py, test_exp07_todo4.py, test_exp07_stage3_results.py, test_exp07_part13b.py and
test_exp07_stage2_results.py). The runs
keep their stage-2 names and keys but are made small by EXP07_TEST_TODO2_SHRINK (B = 64 tokens, 4 steps, det 14 steps,
one EWA tau); EXP07_TEST_TODO2_PATCH gives the tool's processes the same small version set (raw and tau 0.9 with both
radii) and, where a test says so, a stand-in rule.
Tests that train are SLOW (skipped with EXP07_QUICK=1).

undo_part11_readme gives back part 10's README (commit 18) from today's; the README tests of parts 6, 7, 9 and 10
import it and undo part 11 first.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# stage 2's results (the README's status and todo2 line) undone first in test 7 b
from test_exp07_stage2_results import undo_stage2_readme  # noqa: E402
# part 13 (the README's status, todo3 line and part 12 and 13 tools) undone first in the README's test
from test_exp07_part13b import undo_part13_readme  # noqa: E402
# stage 3's results (the README's status line and todo3 line) undone first in the README's test
from test_exp07_stage3_results import undo_stage3_readme  # noqa: E402
# todo4 (the README's precedence note and todo4 line) undone first in the README's test
from test_exp07_todo4 import undo_todo4_readme  # noqa: E402
# part 14b (README line 8 and the tools of parts 14a and 14b) undone first in the README's test
from test_exp07_part14b_docs import undo_part14b_readme  # noqa: E402
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("todo2_run", "exp07_todo2_run_tool")
TC, C, I, R, R1 = M.TC, M.C, M.I, M.R, M.R1
I1 = TC.I
K = _load("exp07_todo2_check", "exp07_todo2_check_tool")
U = _load("todo2_upload_wandb", "exp07_todo2_upload_tool")
U1 = U.U1
T = _load("train_exp07", "exp07_train")
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
A100, L4 = "NVIDIA A100-SXM4-40GB", "NVIDIA L4"
SHRINK = dict(batch_tokens=SEQ, microbatch_seqs=1, val_microbatch_seqs=1, steps=4, det_steps=14, mid=2, ewa_taus=[0.9])
TAUS = [0.9]
SMALL_V = R.version_names(TAUS, I.EWA_RADIUS)  # raw, ewa0.9:keep, ewa0.9:restore
PATCH_BASE = "TAUS = [0.9]\nI.EWA_TAUS = TAUS\nR.V15 = R.version_names(TAUS, I.EWA_RADIUS)\n"
GRID3 = I.GRIDS[3]
DUMP_SHAPES = ((16, 16), (16, 16), (32, 16), (32, 16), (16, 32), (16, 32))

README = EXP / "README.md"
README_SHA256 = "a41a202789b4b6ccbced2b1de5be5521ef642929a4399af3f5a28ca2eae78699"  # the request, sec. 3.5
README_PART10_SHA256 = "0d5126a46978b8747f34492728f09eeedccea307ccf3f2fdd1df5d366dac71bb"  # commit 18
TOOLS11 = (
    "\n"
    "## Tools (part 11)\n"
    "- `todo2_items.py`: todo2's runs (keys, run ids, the LR grids, the process flags), items, prerequisites, GPU"
    " rules and cost rows.\n"
    "- `todo2_rules.py`: todo2's rules A to H as pure functions (scores, the edge and divergence runs, the parabola's"
    " center, the radius, the auxiliary multiplier, the top tau, the mode).\n"
    "- `todo2_run.py`: the Colab tool of todo2 (probe, session, setup, polar, start, watch, stop, classify, postcheck,"
    " drivecheck, decisions, finish-check, close-todo1-drivecheck) and its detached supervisor.\n"
    "- `exp07_todo2_check.py`: todo2's summary (runs, rules, decisions, tests, pass criteria, units) from the records on"
    " Drive.\n"
    "- `todo2_upload_wandb.py`: uploads todo2's runs and records to W&B (group `exp07-todo2`).\n"
    "- `notebooks/todo2_colab.ipynb`: the Colab notebook of todo2's sessions.\n"
)


def undo_part11_readme(text):
    """Part 10's README (commit 18) from today's: the blank line and the seven lines of part 11 taken off its end."""
    assert text.count(TOOLS11) == 1 and text.endswith(TOOLS11)
    return text[:-len(TOOLS11)]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- the environment of a test

def write_shard(path, toks, header_tokens=None):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks) if header_tokens is None else header_tokens
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def fake_env(monkeypatch, tmp_path, *, gpu=A100, boot="boot-a100", patch="", usage=1000, units_start="100"):
    """EXP07_TEST mode under tmp_path/content: a mounted Drive, a boot id, fast intervals, fake nvidia-smi, torch probe
    and torchrun, small training data and setup's files, a complete setup record of this machine, an open session, the
    small runs and version set, and Drive's usage read by a stand-in."""
    content = tmp_path / "content"
    (content / "drive").mkdir(parents=True, exist_ok=True)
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
    torchrun.write_text(f"#!{sys.executable}\n" + f'''import importlib.util, os, sys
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
kw = dict(seq_len={SEQ}, val_class_seqs={VCS}, restore_check="always")
if script.endswith("train_exp07.py"):
    T.main(rest, **kw)
    sys.exit(0)
entry = load(script, "exp07_todo2_entry_main")
sys.exit(entry.main(rest, **kw))
''')
    # todo2_polar.py's processes: svd_cpu sizes its pool by os.sched_getaffinity (Linux, as on Colab), which the Mac
    # has not; given here as every CPU, as tests/test_exp07_part10.py's affinity fixture does in-process
    torch_py = bin_ / "torch_python"
    torch_py.write_text(f"#!{sys.executable}\n" + '''import os, runpy, sys
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count()))
args = sys.argv[1:]
if args[:1] == ["-u"]:
    args = args[1:]
sys.argv = args
runpy.run_path(args[0], run_name="__main__")
''')
    for f in (smi, probe, torchrun, torch_py):
        f.chmod(0o755)
    patch_file = tmp_path / "patch.py"
    patch_file.write_text(PATCH_BASE + patch)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_PYTHON_FOR_PROBE=str(probe), EXP07_TORCHRUN=str(torchrun), EXP07_FAKE_GPU=gpu,
               EXP07_TORCH_PYTHON=str(torch_py), EXP07_TEST_NO_COMPILE="1", EXP07_TEST_GRID_T0="64",
               EXP07_TEST_SMI_S="0.2", EXP07_TEST_HEARTBEAT_S="0.5", EXP07_TEST_POLL_S="0.1",
               EXP07_TEST_WATCH_S="0.3", EXP07_TEST_START_WAIT_S="90", EXP07_TEST_KILL_GRACE_S="5",
               EXP07_TEST_DRIVE_TIMEOUT_S="30", EXP07_TEST_TODO2_SHRINK=json.dumps(SHRINK),
               EXP07_TEST_TODO2_PATCH=str(patch_file))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("EXP07_TEST_POLAR_TOOL", raising=False)
    monkeypatch.delenv("EXP07_TEST_DUMP_PREFIX", raising=False)
    monkeypatch.setattr(I, "EWA_TAUS", list(TAUS))  # the same small version set in this process
    monkeypatch.setattr(R, "V15", list(SMALL_V))
    quota = dict(usageInDrive=str(usage), usage=str(usage), limit="5000000000000", usageInDriveTrash="0")
    monkeypatch.setattr(M, "drive_quota", lambda: dict(quota))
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
    drive = M.default_drive()
    kind = C.gpu_kind(gpu)
    folder, k = M.new_record_folder(drive, "setup", kind)
    TC.drive_write(folder / "record.json", C.json_text(dict(
        record_id=folder.name, role="setup", gpu=kind, attempt=k, experiment="exp07", status="complete",
        boot_id=boot, test_mode=True, test4=dict(passed=True), drive_usage_bytes=usage)))
    sess = M.session_begin(drive, units_start, "2026-12-25T09:00:00-05:00")
    return SimpleNamespace(content=content, drive=drive, boot=bootf, bin=bin_, session=sess, patch=patch_file,
                           quota=quota, names=names)


def write(path, obj):
    TC.drive_write(path, C.json_text(obj))


def rows_of(losses, max_steps, mid):
    """val.jsonl rows: step 0, the extra val at mid (subset 4) and the final row, each with the small version set."""
    def versions(x):
        return {v: dict(loss=x + 0.01 * i) for i, v in enumerate(SMALL_V)}
    return [dict(step=0, kinds=["initial"], subset_m=4, versions=versions(losses + 5)),
            dict(step=mid, kinds=["extra"], subset_m=4, versions=versions(losses + 1)),
            dict(step=max_steps, kinds=["final"], subset_m=4, versions=versions(losses))]


def put_run(drive, unit, status="complete", *, attempt=1, loss=4.0, max_steps=4, mid=2, ledger=None, end=True,
            dump_step=None, timing=None, config=None):
    """A stage-2 run's Drive folder as the tools read it: config.json (run's max_steps, LR, extra val, dump step),
    end.json (unless end is False), val.jsonl, timing.jsonl (given), and its supervisor ledger."""
    rid = I.run_id(unit, attempt)
    folder = Path(drive) / rid
    folder.mkdir(parents=True, exist_ok=True)
    cfg = config or dict(run=dict(max_steps=max_steps, lr_ref=I.lr_of(unit), dump_step=dump_step,
                                  extra_val=[dict(step=mid, subset_m=4, versions="all")]),
                         data=dict(order=[1, 2], tokens=[20000, 20000], reserved_files_sha256="r" * 64),
                         init_params_sha256="i" * 64)
    (folder / "config.json").write_text(json.dumps(cfg))
    if end:
        (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status=status, steps=max_steps)))
        if status == "complete":
            (folder / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_of(loss, max_steps, mid)))
    if timing is not None:
        (folder / "timing.jsonl").write_text("".join(json.dumps(dict(step=s, step_s=t)) + "\n" for s, t in timing))
    led = dict(run_id=rid, status=status, role=I.role_of(unit), heartbeats=[], segments=[], wandb_status=None,
               boot_id="boot-other")
    led.update(ledger or {})
    write(TC.ledger_path(drive, rid), led)
    return rid


def put_decision(drive, name, value, **extra):
    write(M.decision_path(drive, name), dict(extra, name=name, value=value, decided_at="2026-12-25T00:00:00Z"))


def put_polar(drive, chosen=None, names=("current",), raised=()):
    folder, k = M.new_record_folder(drive, "polar", "a100")
    rec = dict(record_id=folder.name, role="polar", gpu="a100", attempt=k, experiment="exp07", status="complete",
               test_mode=True, boot_id="boot-other",
               choice=dict(polar_impl=chosen), detcall_impls=[n for n in names if n != "current"],
               parts=dict(measure=dict(status="complete", result=dict(methods=[dict(name="current")])),
                          detcall=dict(status="complete", result=dict(methods=[
                              dict(name=n, raised=n in raised) for n in names]))))
    write(folder / "record.json", rec)
    return folder


def det_unit(tag):
    return I.unit_name("det", 3, I.B_BIG, I.DET_LR, "a100", tag)


def sweep_unit(item, lr, gpu="a100"):
    return I.unit_name("sweep", I.SWEEP_LINE[item], I.B_BIG, lr, gpu, I.SWEEP_TAG[item])


def put_det_done(drive, mode="normal"):
    timing = [(s, 0.1) for s in range(1, 15)]
    for tag in ("norm", "det"):
        put_run(drive, det_unit(tag), max_steps=14, timing=timing)
    put_decision(drive, "test2", dict(passed=True, init_params_same=True, manifest_same=True, data_same=True,
                                      data=dict(order=True, tokens=True, reserved_files_sha256=True)))
    put_decision(drive, "rule_H", dict(mode=mode, ratio_ok=mode == "deterministic", method="current",
                                       method_raised=False))


def put_sweep_done(drive, item, losses, gpu="a100"):
    """A done sweep: its four grid points complete with the given final losses (by the grid's order of LRs)."""
    grid = I.GRIDS[I.SWEEP_LINE[item]]
    return {lr: put_run(drive, sweep_unit(item, lr, gpu), loss=x) for lr, x in zip(grid, losses)}


def start(capsys, item, units="99", *extra):
    code = M.main(["start", item, "--units-now", units, *extra])
    out = capsys.readouterr()
    return code, out.out + out.err


def pid_of(text):
    m = re.search(r"^process: (\S+) ", text, re.M)
    assert m, text
    return m.group(1)


def wait_ended(pid, timeout=900):
    pdir = C.supervisor_root() / f"process_{pid}"
    t0 = time.time()
    while time.time() - t0 < timeout:
        spec = json.loads((pdir / "process.json").read_text())
        if spec["status"] == "ended" and not C.alive_here(spec.get("supervisor_pid"), "todo2_run"):
            return spec
        time.sleep(0.3)
    raise AssertionError(f"process {pid} did not end: {(pdir / 'supervisor.log').read_text()[-3000:]}")


def ledger(drive, rid):
    return json.loads(TC.ledger_path(drive, rid).read_text())


def started_runs(spec):
    return [r for c in spec["commands"] for r in c["run_ids"]]


def nothing_started():
    root = C.supervisor_root()
    return not root.is_dir() or not list(root.glob("process_*"))


def log_of(pid):
    return (C.supervisor_root() / f"process_{pid}" / "supervisor.log").read_text()


def write_dump(path, *, polar="ns5", mu=0.95, polar_impl=None, seed=11, step=109):
    """A small train_exp07-like dump (tests/test_exp07_part10.py's form)."""
    g = torch.Generator().manual_seed(seed)
    names = [f"blocks.{i}.w" for i in range(len(DUMP_SHAPES))]
    obj = dict(step=step, batch_start_token=(step - 1) * 64, batch_tokens=64, mu=mu, polar=polar, names=names)
    for key in ("W_prev", "M_prev", "G_raw", "C", "M"):
        obj[key] = {n: torch.randn(*s, generator=g) for n, s in zip(names, DUMP_SHAPES)}
    if polar_impl is not None:
        obj["polar_impl"] = polar_impl
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_stage1(env, *, config=None, dump=False, manifest_hash=None):
    """Stage 1's gpucheck seed 1 (A100) on todo1/'s Drive: end.json complete, its config.json and dump_step109.pt with
    the ok rows of its mirror log, and its ledger's data_manifest_hash."""
    drive1 = M.todo1_drive()
    unit = I1.unit_name("gpucheck", 3, I1.B_BIG, 1, "a100")
    rid = I1.run_id(unit, 1)
    folder = drive1 / rid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "end.json").write_text(json.dumps(dict(run_id=rid, status="complete")))
    rows = []
    if config is not None:
        (folder / "config.json").write_text(json.dumps(config))
        rows.append(dict(file="config.json", result="ok", sha256=C.sha256_file(folder / "config.json")))
    out = None
    if dump:
        h = write_dump(folder / f"dump_step{I1.DUMP_STEP}.pt")
        rows.append(dict(file=f"dump_step{I1.DUMP_STEP}.pt", result="ok", sha256=h))
        out = h
    sup = folder / "supervisor"
    sup.mkdir(parents=True, exist_ok=True)
    (sup / "mirror_log_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(TC.ledger_path(drive1, rid), dict(run_id=rid, status="complete", data_manifest_hash=manifest_hash or (
        C.sha256_file(TC.data_root() / "manifest.json"))))
    return SimpleNamespace(rid=rid, folder=folder, dump_sha256=out)


def norm_config(tmp_path):
    """The config.json a norm run of this test environment writes (seed 1, its data and reserved_files.json), from a
    1-step run in this process: stage 1's gpucheck config for test 2."""
    entry = I.det_units("a100", str(TC.data_dir()), str(TC.reserved_json_local()))[0]
    run = dict(M.shrink(dict(entry["run"])), max_steps=1, run_id="exp07-todo2-cfgprobe_a1")
    runs = tmp_path / "cfgprobe_runs.json"
    runs.write_text(json.dumps([run]))
    try:
        T.main(["--runs", str(runs), "--out-dir", str(tmp_path / "cfgprobe"), "--on-nonfinite", "stop_process",
                "--resume-every", "none", "--no-compile"], seq_len=SEQ, val_class_seqs=VCS, restore_check="always")
    except SystemExit as e:
        assert e.code in (0, None)
    return json.loads((tmp_path / "cfgprobe" / run["run_id"] / "config.json").read_text())


def calls_patch(log):
    """A stand-in for rules B and C that adds one point (0.144, B上) on its first call and then ends the line by rule
    D (todo2_rules.decide_center), logging each call's LRs and n_added."""
    return f'''
import json as _json
def _sweep_next(points, n_added, extra_max=None):
    with open({str(log)!r}, "a") as f:
        f.write(_json.dumps(dict(lrs=sorted(p["lr"] for p in points), n_added=n_added)) + "\\n")
    if n_added == 0:
        best = R.best_point(points)
        return dict(kind="add", lr=0.144, raw_lr=0.144, reason="B上", best=best, lower=None, upper=None)
    return dict(kind="done", **R.decide_center(points))
R.sweep_next = _sweep_next
'''


DONE_PATCH = '''
def _sweep_next(points, n_added, extra_max=None):
    return dict(kind="done", **R.decide_center(points))
R.sweep_next = _sweep_next
'''


def apply_patch(monkeypatch, text):
    """The same stand-in in this process (start's checks and plan read the rules here)."""
    ns = dict(M=M, R=R, I=I, C=C, TC=TC)
    saved = R.sweep_next
    exec(compile(text, "patch", "exec"), ns)
    new = R.sweep_next
    R.sweep_next = saved
    monkeypatch.setattr(R, "sweep_next", new)


# ----------------------------------------------------------------------------- test 1: what start refuses

def test_01_a_refuses_over_the_cap_and_shows_the_rows(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    code, out = start(capsys, "polar", "75")  # used 25 + 33.9 - 2.1 (one session begun) > 48.9
    assert code == M.EXIT_REFUSED and nothing_started()
    assert "units used by stage 2's sessions: 25" in out and "over 48.9" in out
    for name in ("準備（2セッション） (2.1)", "線1のpolarの測定 (2.0)", "線1の掃引（今のpolar） (11.6)", "compile"):
        assert name in out, name
    assert "used + remaining = 56.8" in out
    code, out = start(capsys, "polar", "80")  # 20 + 31.8 = 51.8: still over
    assert code == M.EXIT_REFUSED and "used + remaining = 51.8" in out
    sess = json.loads(TC.session_path(env.drive, env.session["session_id"]).read_text())
    assert [r["units"] for r in sess["readings"]] == ["100", "75", "80"]  # each start's reading is kept


def test_01_b_refuses_unmet_prerequisites(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    code, out = start(capsys, "det")
    assert code == M.EXIT_REFUSED and "det waits until polar is complete" in out and nothing_started()
    code, out = start(capsys, "sweep3")
    assert code == M.EXIT_REFUSED and "sweep3 waits until det is complete" in out
    code, out = start(capsys, "sweep1cur")
    assert code == M.EXIT_REFUSED and "sweep1cur waits until postcheck did not pass" in out
    put_polar(env.drive, chosen=None)
    code, out = start(capsys, "postcheck")
    assert code == M.EXIT_REFUSED and "postcheck waits until sweep1 is done" in out \
        and "postcheck waits until polar chose a method" in out
    # setup in this runtime: without this machine's setup record nothing starts
    for f in env.drive.glob(f"{I.PREFIX}setup_*"):
        rec = json.loads((f / "record.json").read_text())
        write(f / "record.json", dict(rec, boot_id="another-machine"))
    code, out = start(capsys, "det")
    assert code == M.EXIT_REFUSED and "no complete setup record of this machine" in out and nothing_started()


def test_01_c_refuses_gpu_kinds(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path, gpu=L4, boot="boot-l4")
    put_polar(env.drive, chosen="svd_batched")
    put_det_done(env.drive)
    put_sweep_done(env.drive, "sweep3", [50.0, 40.0, 45.0, 48.0])
    put_decision(env.drive, "rule_F", dict(mult=1.0))
    for m in I.AUX_MULTS:
        put_run(env.drive, I.unit_name("aux", 3, I.B_BIG, 0.018, "a100", I.AUX_TAGS[m]))
    code, out = start(capsys, "sweep1", "99", "--gpu-fallback-l4")  # line 1 runs on the A100 only
    assert code == M.EXIT_REFUSED and "sweep1 runs on the A100 only" in out and nothing_started()
    code, out = start(capsys, "sweep2")  # the L4 only with --gpu-fallback-l4
    assert code == M.EXIT_REFUSED and "--gpu-fallback-l4" in out and nothing_started()
    code, out = start(capsys, "ewa65k")
    assert code == M.EXIT_REFUSED and "--gpu-fallback-l4" in out
    # aux's group (sweep3 and aux) ran on the A100: the L4 is refused even with the flag
    for p in env.drive.glob(f"{I.PREFIX}aux_*"):
        shutil.rmtree(p)
    code, out = start(capsys, "aux", "99", "--gpu-fallback-l4")
    assert code == M.EXIT_REFUSED and "a group never mixes kinds" in out and "ran on a100" in out and nothing_started()


def test_01_d_refuses_endings_that_stop_for_a_talk(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive, chosen=None)
    put_det_done(env.drive)
    put_run(env.drive, sweep_unit("sweep3", 0.018), status="nonfinite")  # rule C's result: no talk
    assert M.ask_problems(env.drive) == []
    put_run(env.drive, sweep_unit("sweep3", 0.036), status="exception")
    code, out = start(capsys, "sweep3")
    assert code == M.EXIT_REFUSED and "stage 2 stops for a talk" in out and "ended exception" in out
    assert nothing_started()
    # det's det run's exception stops too (the request: the stop rule first)
    env2 = fake_env(monkeypatch, tmp_path / "b")
    put_polar(env2.drive)
    put_run(env2.drive, det_unit("norm"), max_steps=14)
    put_run(env2.drive, det_unit("det"), status="exception", max_steps=14)
    assert any("ended exception" in p for p in M.ask_problems(env2.drive))
    # ewa65k's nonfinite stops (stop_process there), as do stopped_by_user and tool_error
    for status in ("nonfinite", "stopped_by_user", "tool_error", "oom", "data_exhausted"):
        env3 = fake_env(monkeypatch, tmp_path / status)
        put_run(env3.drive, I.unit_name("ewa65k", 3, I.B_SMALL, 0.02, "a100"), status=status)
        assert any(f"ended {status}" in p for p in M.ask_problems(env3.drive)), status
    # a sweep whose points all diverged stops for a talk
    env4 = fake_env(monkeypatch, tmp_path / "alldiv")
    put_polar(env4.drive)
    put_det_done(env4.drive)
    for lr in GRID3:
        put_run(env4.drive, sweep_unit("sweep3", lr), status="nonfinite")
    for lr in (0.0045, 0.144):
        put_run(env4.drive, sweep_unit("sweep3", lr), status="nonfinite")
    code, out = start(capsys, "aux")
    assert code == M.EXIT_REFUSED and "every point diverged" in out and nothing_started()


def test_01_e_refuses_drive_usage_over_the_limit(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path, usage=I.DRIVE_STOP_BYTES + 1)
    code, out = start(capsys, "polar")
    assert code == M.EXIT_REFUSED and f"usageInDrive {I.DRIVE_STOP_BYTES + 1} bytes is over" in out
    assert nothing_started()
    # setup reads it first and fails its record
    monkeypatch.setattr(M, "probe", lambda: dict(failures=[], gpu_kind="a100", gpu_name=A100))
    rec = M.setup(env.drive)
    assert rec["status"] == "failed" and "usageInDrive" in rec["error"]
    assert rec["drive_usage_bytes"] == I.DRIVE_STOP_BYTES + 1 and rec["storage_quota"]["usageInDrive"]
    assert rec["record_id"].startswith(f"{I.PREFIX}setup_a100_a")
    # at the limit it goes on (and the read is in the ledger of the runs it starts: test 2)
    env.quota["usageInDrive"] = str(I.DRIVE_STOP_BYTES)
    assert M.drive_bytes(M.drive_quota()) == I.DRIVE_STOP_BYTES


def test_01_f_refuses_test2_failed_or_data_differing(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive)
    put_det_done(env.drive)
    put_decision(env.drive, "test2", dict(passed=False, init_params_same=False, manifest_same=True, data_same=True,
                                          data=dict(order=True, tokens=True, reserved_files_sha256=True)))
    code, out = start(capsys, "sweep3")
    assert code == M.EXIT_REFUSED and "test 2 did not pass" in out and nothing_started()
    put_decision(env.drive, "test2", dict(passed=True, init_params_same=True, manifest_same=True, data_same=False,
                                          data=dict(order=False, tokens=True, reserved_files_sha256=True)))
    code, out = start(capsys, "sweep3")
    assert code == M.EXIT_REFUSED and "the data differ from stage 1's" in out and nothing_started()


def test_01_g_the_estimate_counts_the_extra_runs_rules_b_and_c_give(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive)
    put_det_done(env.drive)
    # the grid done, best at the upper edge (0.072): rule B adds 0.144, which start's estimate counts (1.25)
    put_sweep_done(env.drive, "sweep3", [4.0, 3.9, 3.8, 3.7])
    cost = M.cost_report(env.drive)
    assert ("足すrun（sweep3）×1", Decimal("1.25")) in cost["rows"] and cost["extras"] == [("sweep3", 1, [0.144])]
    assert "線3の掃引" in [n for n, _ in cost["rows"]]  # the item's row stays whole until it is done
    # with it, used 20 + 28.7 + 1.25 = 49.95 is over 48.9 (48.7 without it)
    code, out = start(capsys, "sweep3", "80")
    assert code == M.EXIT_REFUSED and "足すrun（sweep3）×1 (1.25)" in out and nothing_started()
    assert "used + remaining = 49.95" in out


# ----------------------------------------------------------------------------- test 2: a sweep's flow

@SLOW
def test_02_a_sweep_runs_the_grid_in_order_then_the_rule_bc_run(monkeypatch, tmp_path, capsys):
    log = tmp_path / "calls.jsonl"
    env = fake_env(monkeypatch, tmp_path, patch=calls_patch(log))
    apply_patch(monkeypatch, calls_patch(tmp_path / "calls_here.jsonl"))
    put_polar(env.drive)
    put_det_done(env.drive)
    code, out = start(capsys, "sweep3")
    assert code == 0, out
    assert "used + remaining = " in out and f"Drive usageInDrive: 1000 bytes" in out
    pid = pid_of(out)
    spec = wait_ended(pid)
    assert spec["error"] is None and spec["halted"] is None, log_of(pid)
    rids = started_runs(spec)
    want = [I.run_id(sweep_unit("sweep3", GRID3[k]), 1) for k in I.GRID_ORDER] + \
        [I.run_id(sweep_unit("sweep3", 0.144), 1)]
    assert rids == want  # 0.018, 0.036, 0.009, 0.072, then the added 0.144
    starts = [ledger(env.drive, r)["start_epoch"] for r in rids]
    assert starts == sorted(starts)
    for r in rids:
        led = ledger(env.drive, r)
        assert led["status"] == "complete" and led["settings_sha256_matches"] is True
        assert led["inputs"]["mode"]["value"] == "normal"
        assert led["inputs"]["mode"]["source"]["file"] == "decisions/rule_H.json"
        assert led["on_nonfinite"] == "next_run" and led["deterministic"] is False
        assert led["drive_usage_bytes"] == 1000 and led["drive_stop_bytes"] == I.DRIVE_STOP_BYTES
        assert led["aux_mult"] == 1.0 and led["item"] == "sweep3"
        TC.check_required(led)
    extra = ledger(env.drive, rids[-1])
    assert extra["sweep_why"] == "extra" and extra["sweep_reason"] == "B上" and extra["lr_ref"] == 0.144
    assert extra["cost_check"]["over"] is False and extra["cost_check"]["rows"][-1][1] == "1.25"
    assert extra["estimated_gpu_hours"] == round(1.25 / 9.59, 4)
    assert ledger(env.drive, rids[0])["sweep_why"] == "grid" and ledger(env.drive, rids[0])["cost_check"] is None
    # the planner called rules B and C after the grid and after the added run
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    assert calls[0] == dict(lrs=sorted(GRID3), n_added=0)
    assert dict(lrs=sorted(GRID3 + (0.144,)), n_added=1) in calls[1:]
    decided = [json.loads(x) for x in (C.supervisor_root() / f"process_{pid}" / "decided_0.jsonl").read_text()
               .splitlines()]
    assert [d["kind"] for d in decided] == ["run", "run", "run", "run", "done"]
    assert decided[3]["meta"]["sweep_reason"] == "B上"
    # rule D's decision, once, with its inputs
    dec = M.read_decision(env.drive, "sweep3")
    assert dec["kind"] == "sweep_center" and dec["value"]["extras"] == [dict(lr=0.144, run_id=rids[-1], reason="B上")]
    assert {p["run_id"] for p in dec["value"]["points"]} == set(rids)
    # watch: no loss, the added run's LR and reason
    M.watch(pid, env.drive)
    shown = capsys.readouterr().out
    assert "(added: LR 0.144, B上)" in shown and "the process has ended" in shown
    assert "loss" not in shown.lower()
    assert "sweep3: center" in shown
    # nothing more to start
    code, out = start(capsys, "sweep3")
    assert code == 0 and "nothing to start: sweep3 is done" in out


@SLOW
def test_02_b_start_after_a_cut_skips_complete_and_runs_interrupted_again(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path, patch=DONE_PATCH)
    apply_patch(monkeypatch, DONE_PATCH)
    put_polar(env.drive)
    put_det_done(env.drive)
    put_run(env.drive, sweep_unit("sweep3", 0.018), loss=3.5)  # grid's 1st in order: complete
    cut = put_run(env.drive, sweep_unit("sweep3", 0.036), status="interrupted", end=False)  # 2nd: interrupted
    put_run(env.drive, sweep_unit("sweep3", 0.072), status="nonfinite")  # 4th: rule C's result, kept
    code, out = start(capsys, "sweep3")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert spec["error"] is None and spec["halted"] is None
    rids = started_runs(spec)
    assert rids == [I.run_id(sweep_unit("sweep3", 0.036), 2), I.run_id(sweep_unit("sweep3", 0.009), 1)]
    assert ledger(env.drive, rids[0])["retry_of"] == cut and ledger(env.drive, rids[0])["attempt"] == 2
    assert ledger(env.drive, rids[1])["retry_of"] is None
    dec = M.read_decision(env.drive, "sweep3")
    assert dec["value"]["extras"] == []  # the stand-in added none
    statuses = {p["lr"]: p["status"] for p in dec["value"]["points"]}
    assert statuses == {0.009: "complete", 0.018: "complete", 0.036: "complete", 0.072: "nonfinite"}


@SLOW
def test_02_c_the_process_stops_before_an_extra_run_over_48_9(monkeypatch, tmp_path, capsys):
    log = tmp_path / "calls.jsonl"
    env = fake_env(monkeypatch, tmp_path, patch=calls_patch(log))
    apply_patch(monkeypatch, calls_patch(log))
    put_polar(env.drive)
    put_det_done(env.drive)
    for lr, x in ((0.018, 3.5), (0.036, 3.6), (0.009, 3.9)):
        put_run(env.drive, sweep_unit("sweep3", lr), loss=x)
    # start: used 19.5 + rows 28.7 = 48.2 <= 48.9; the extra run's 1.25 makes it 49.45
    code, out = start(capsys, "sweep3", "80.5")
    assert code == 0 and "used + remaining = 48.2" in out, out
    pid = pid_of(out)
    spec = wait_ended(pid)
    rids = started_runs(spec)
    assert rids == [I.run_id(sweep_unit("sweep3", 0.072), 1)]  # the grid's last point, and no extra run
    assert spec["cap_stop"]["kind"] == "cap_stop" and spec["cap_stop"]["lr"] == 0.144
    check = spec["cap_stop"]["check"]
    assert check["over"] is True and check["total"] == "49.45" and check["used"] == "19.5"
    assert check["rows"][-1] == ["足すrun（sweep3、これから始める1本、LR 0.144）", "1.25"]
    stops = list(M.decisions_dir(env.drive).glob(f"cap_stop_sweep3_{pid}.json"))
    assert len(stops) == 1 and json.loads(stops[0].read_text())["reason"] == "B上"
    led = ledger(env.drive, rids[0])
    assert led["status"] == "complete" and led["cap_stop_after"]["lr"] == 0.144
    assert M.read_decision(env.drive, "sweep3") is None  # not done
    M.watch(pid, env.drive)
    assert "stopped before the extra run at LR 0.144" in capsys.readouterr().out
    # the next start counts that run in its estimate and stops with the table
    code, out = start(capsys, "sweep3", "80.5")
    assert code == M.EXIT_REFUSED and "足すrun（sweep3）×1 (1.25)" in out and "over 48.9" in out


def test_02_d_cap_check_over_and_not_over_with_stand_in_costs(monkeypatch):
    """The answer of 2026-12-24 with the cost values replaced: start's reading and estimate, the extra runs this
    process decided and the one about to start; 48.9 itself goes on."""
    cap = dict(used="20", rows=[["線3の掃引", "5.0"], ["線2の掃引", "5.0"]], pending_lrs=[])
    monkeypatch.setattr(I, "EXTRA_COST", dict(I.EXTRA_COST, sweep3=18.9))
    c = M.cap_check(cap, "sweep3", 0.144, [])
    assert c["total"] == "48.9" and c["over"] is False  # 20 + 10 + 18.9
    c = M.cap_check(cap, "sweep3", 0.0045, [0.144])  # one decided here before: 20 + 10 + 18.9 x 2
    assert c["over"] is True and c["total"] == "67.8"
    assert c["rows"][-2:] == [["足すrun（sweep3、このprocessで決めたもの）×1", "18.9"],
                              ["足すrun（sweep3、これから始める1本、LR 0.0045）", "18.9"]]
    monkeypatch.setattr(I, "EXTRA_COST", dict(I.EXTRA_COST, sweep3=19.0))
    assert M.cap_check(cap, "sweep3", 0.144, [])["over"] is True  # 49.0
    # an extra run already in start's estimate is not counted twice
    cap2 = dict(cap, rows=cap["rows"] + [["足すrun（sweep3）×1", "19.0"]], pending_lrs=[0.144])
    c = M.cap_check(cap2, "sweep3", 0.144, [])
    assert c["total"] == "49.0" and len(c["rows"]) == 3
    # the real values: line 1 2.9, lines 2 and 3 1.25
    monkeypatch.undo()
    assert M.cap_check(cap, "sweep1", 0.288, [])["rows"][-1][1] == "2.9"
    assert M.cap_check(cap, "sweep2", 0.288, [])["rows"][-1][1] == "1.25"


# ----------------------------------------------------------------------------- test 3: det, aux, later runs

@SLOW
def test_03_a_det_records_test2_and_rule_h(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive, chosen=None)
    put_stage1(env, config=norm_config(tmp_path))
    code, out = start(capsys, "det")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert spec["error"] is None and spec["halted"] is None, log_of(pid_of(out))
    norm, det = started_runs(spec)
    assert norm == I.run_id(det_unit("norm"), 1) and det == I.run_id(det_unit("det"), 1)
    assert [c["flags"]["deterministic"] for c in spec["commands"]] == [False, True]
    assert json.loads((env.drive / det / "config.json").read_text())["deterministic"]["enabled"] is True
    assert json.loads((env.drive / norm / "config.json").read_text())["deterministic"]["enabled"] is False
    t2 = M.read_decision(env.drive, "test2")
    assert t2["value"] == dict(passed=True, init_params_same=True, manifest_same=True, data_same=True,
                               data=dict(order=True, tokens=True, reserved_files_sha256=True))
    assert t2["stage1"]["run_id"].startswith("exp07-todo1-gpucheck_") and t2["stage2"]["run_id"] == norm
    h = M.read_decision(env.drive, "rule_H")
    assert h["value"]["mode"] in ("normal", "deterministic") and h["value"]["method"] == "current"
    assert h["value"]["ratio_ok"] == (Decimal(repr(h["t_det"])) <= Decimal("1.03") * Decimal(repr(h["t_norm"])))
    assert h["inputs"]["norm"]["run_id"] == norm and h["inputs"]["polar"].startswith(f"{I.PREFIX}polar_a100_a")
    for r in (norm, det):
        led = ledger(env.drive, r)
        assert led["status"] == "complete" and led["max_steps"] == 14 and led["role"] == "det"
        assert led["method"] == "muonh_l8_d384_ns5_mu0950" and led["experiment"] == "exp07"


@SLOW
def test_03_b_a_failed_test2_starts_no_det_run(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive, chosen=None)
    cfg = dict(init_params_sha256="0" * 64, data=dict(order=[9], tokens=[1], reserved_files_sha256="x"))
    put_stage1(env, config=cfg)
    code, out = start(capsys, "det")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert "test 2 did not pass or the data differ" in spec["halted"]
    assert ledger(env.drive, I.run_id(det_unit("norm"), 1))["status"] == "complete"
    assert not (env.drive / I.run_id(det_unit("det"), 1)).exists()  # det's det run never started
    assert "exit_code" not in spec["commands"][1]
    t2 = M.read_decision(env.drive, "test2")
    assert t2["value"]["passed"] is False and t2["value"]["data_same"] is False
    assert M.read_decision(env.drive, "rule_H") is None
    code, out = start(capsys, "det")
    assert code == M.EXIT_REFUSED and "test 2 did not pass" in out


@SLOW
def test_03_c_aux_records_rule_f_and_the_later_runs_take_the_decided_values(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive)
    put_det_done(env.drive)
    # line 3 done by the rules (best 0.018 between finite neighbours); its losses are above any small run's
    put_sweep_done(env.drive, "sweep3", [50.0, 40.0, 45.0, 48.0])
    code, out = start(capsys, "aux")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert spec["error"] is None and spec["halted"] is None, log_of(pid_of(out))
    s3 = M.read_decision(env.drive, "sweep3")
    assert s3["value"]["best"]["lr"] == 0.018 and s3["value"]["mark"] is None
    rids = started_runs(spec)
    assert rids == [I.run_id(I.unit_name("aux", 3, I.B_BIG, 0.018, "a100", t), 1) for t in ("aux0p5", "aux2")]
    for r, m in zip(rids, (0.5, 2.0)):
        led = ledger(env.drive, r)
        assert led["aux_mult"] == m and led["lr_ref"] == 0.018
        assert led["inputs"]["lr_ref"]["source"]["file"] == "decisions/sweep3.json"
    f = M.read_decision(env.drive, "rule_F")
    assert f["value"]["mult"] in (0.5, 2.0)  # a small run's loss is below line 3's fake 40
    info = dict(gpu_kind="a100")
    plan = M.plan_item("sweep2", env.drive, info)
    run = plan["commands"][0]["runs"][0]
    assert run["run"]["aux_mult"] == f["value"]["mult"] and run["run"]["lr_ref"] == I.GRIDS[2][I.GRID_ORDER[0]]
    assert plan["inputs"]["aux_mult"]["value"] == f["value"]["mult"]
    assert plan["inputs"]["aux_mult"]["source"]["file"] == "decisions/rule_F.json"
    plan = M.plan_item("ewa65k", env.drive, info)
    run = plan["commands"][0]["runs"][0]["run"]
    assert run["lr_ref"] == s3["value"]["center"] and run["aux_mult"] == f["value"]["mult"]
    assert run["batch_tokens"] == SEQ and plan["inputs"]["lr_ref"]["rule"] == "line 3's center (rule D, V15)"
    assert I.lr_of(plan["commands"][0]["runs"][0]["meta"]["unit"]) == float(f"{s3['value']['center']:.4g}")


# ----------------------------------------------------------------------------- test 4: polar and postcheck

@SLOW
def test_04_a_polar_runs_measure_then_detcall_in_child_processes(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    s1 = put_stage1(env, dump=True)
    monkeypatch.setenv("EXP07_TEST_DUMP_PREFIX", "ffffffff")
    code, out = start(capsys, "polar")
    assert code == M.EXIT_REFUSED and "todo2.md 段2を始める条件 4" in out and nothing_started()
    monkeypatch.setenv("EXP07_TEST_DUMP_PREFIX", s1.dump_sha256[:8])
    code, out = start(capsys, "polar")
    assert code == 0, out
    pid = pid_of(out)
    spec = wait_ended(pid)
    assert spec["error"] is None and spec["halted"] is None, log_of(pid)
    rec = json.loads((Path(spec["record"]) / "record.json").read_text())
    assert rec["record_id"] == f"{I.PREFIX}polar_a100_a1" and rec["status"] == "complete"
    assert rec["dump"]["sha256"] == s1.dump_sha256 and rec["dump"]["run_id"] == s1.rid
    meas, det = rec["parts"]["measure"], rec["parts"]["detcall"]
    assert meas["status"] == det["status"] == "complete" and meas["file"] == "measure.json"
    assert (Path(spec["record"]) / "measure.json").exists() and (Path(spec["record"]) / "detcall.json").exists()
    ok = [m["name"] for m in meas["result"]["methods"][1:] if m["accept2"] and m["accept3"]]
    assert rec["detcall_impls"] == ok and rec["detcall_impls_omitted"] is (not ok)
    cmd = spec["commands"][1]["command"]
    assert cmd[2].endswith("todo2_polar.py") and cmd[3] == "detcall"
    assert ("--impls" in cmd) == bool(ok)
    assert det["result"]["deterministic"]["deterministic_algorithms"] is True
    assert [m["name"] for m in det["result"]["methods"]] == ["current"] + ok
    assert rec["choice"] == meas["result"]["choice"]
    M.watch(pid, env.drive)
    assert "chosen polar_impl:" in capsys.readouterr().out
    code, out = start(capsys, "polar")
    assert code == 0 and "nothing to start: polar is done" in out


def stand_in_tool(tmp_path, *, measure_ok, postcheck_passed=None):
    """A stand-in for todo2_polar.py's measure (every candidate meets 2 and 3, or none) and, when postcheck_passed is
    given, its postcheck; detcall (and postcheck otherwise) runs the real todo2_polar.py with the same arguments."""
    p = tmp_path / "polar_stand_in.py"
    p.write_text(f'''import json, runpy, sys
args = sys.argv[1:]
cmd = args[0]
out = args[args.index("--out") + 1]
with open({str(tmp_path / "argv.jsonl")!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
if cmd == "detcall" or (cmd == "postcheck" and {postcheck_passed!r} is None):
    sys.argv = [{str(EXP / "todo2_polar.py")!r}] + args
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
if cmd == "measure":
    ok = {measure_ok!r}
    methods = [dict(name="current", accept2=True, accept3=True, median_s=1.0)] + [
        dict(name=n, accept2=ok, accept3=ok, median_s=0.5) for n in ("svd_batched", "qdwh")]
    res = dict(methods=methods, choice=dict(polar_impl="svd_batched" if ok else None))
else:
    res = dict(passed={postcheck_passed!r}, failed2=0 if {postcheck_passed!r} else 3, failed3=0)
json.dump(res, open(out, "w"))
''')
    return p


def test_04_b_detcall_is_called_without_impls_when_no_candidate_met_2_and_3(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    s1 = put_stage1(env, dump=True)
    monkeypatch.setenv("EXP07_TEST_DUMP_PREFIX", s1.dump_sha256[:8])
    monkeypatch.setenv("EXP07_TEST_POLAR_TOOL", str(stand_in_tool(tmp_path, measure_ok=False)))
    code, out = start(capsys, "polar")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert spec["error"] is None and spec["halted"] is None, log_of(pid_of(out))
    rec = json.loads((Path(spec["record"]) / "record.json").read_text())
    assert rec["status"] == "complete" and rec["detcall_impls"] == [] and rec["detcall_impls_omitted"] is True
    assert "--impls omitted" in rec["detcall_note"] and rec["choice"]["polar_impl"] is None
    argv = [json.loads(x) for x in (tmp_path / "argv.jsonl").read_text().splitlines()]
    assert [a[0] for a in argv] == ["measure", "detcall"] and "--impls" not in argv[1]
    det = rec["parts"]["detcall"]["result"]  # the real todo2_polar.py detcall, with --impls omitted
    assert [m["name"] for m in det["methods"]] == ["current"] and "--impls" not in det["argv"]
    assert det["methods"][0]["raised"] is False and det["deterministic"]["deterministic_algorithms"] is True


def put_sweep1_with_dumps(env, impl):
    """line 1's sweep done by the rules (best 0.036 between finite neighbours): its four grid runs complete with
    dump_step4.pt (polar svd, mu 0, polar_impl) and its ok copy rows, and an added point that diverged."""
    out = []
    for lr, x in zip(I.GRIDS[1], (4.0, 3.9, 3.8, 3.95)):
        rid = put_run(env.drive, sweep_unit("sweep1", lr), dump_step=4, loss=x)
        h = write_dump(env.drive / rid / "dump_step4.pt", polar="svd", mu=0.0, polar_impl=impl, step=4)
        sup = env.drive / rid / "supervisor"
        (sup / "mirror_log_1.jsonl").write_text(json.dumps(dict(file="dump_step4.pt", result="ok", sha256=h)) + "\n")
        out.append(rid)
    return out


@SLOW
def test_04_c_postcheck_runs_the_tool_on_every_dump_of_line_1(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive, chosen="svd_batched", names=("current", "svd_batched"))
    put_det_done(env.drive)
    rids = put_sweep1_with_dumps(env, "svd_batched")
    put_run(env.drive, sweep_unit("sweep1", 0.009), status="nonfinite")  # no last step: not checked
    assert M.item_done(env.drive, "sweep1")
    code, out = start(capsys, "postcheck")
    assert code == 0, out
    spec = wait_ended(pid_of(out))
    assert spec["error"] is None and spec["halted"] is None, log_of(pid_of(out))
    rec = json.loads((Path(spec["record"]) / "record.json").read_text())
    assert rec["record_id"] == f"{I.PREFIX}postcheck_a100_a1" and rec["status"] == "complete"
    assert [t["run_id"] for t in rec["targets"]] == rids and rec["polar_impl"] == "svd_batched"
    assert set(rec["parts"]) == set(rids) and all(rec["parts"][r]["passed"] is True for r in rids)
    assert rec["passed"] is True and "next" not in rec
    for c in spec["commands"]:
        assert c["command"][3] == "postcheck" and c["command"][c["command"].index("--impl") + 1] == "svd_batched"


def test_04_d_a_postcheck_that_fails_says_to_run_line_1_again(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive, chosen="svd_batched", names=("current", "svd_batched"))
    put_det_done(env.drive)
    put_sweep1_with_dumps(env, "svd_batched")
    monkeypatch.setenv("EXP07_TEST_POLAR_TOOL", str(stand_in_tool(tmp_path, measure_ok=True, postcheck_passed=False)))
    code, out = start(capsys, "postcheck")
    assert code == 0, out
    pid = pid_of(out)
    spec = wait_ended(pid)
    rec = json.loads((Path(spec["record"]) / "record.json").read_text())
    assert rec["status"] == "complete" and rec["passed"] is False
    assert rec["next"] == "線1の掃引を今の方法でやり直す（sweep1cur、約11.6ユニット）"
    M.watch(pid, env.drive)
    assert "postcheck passed: False; 線1の掃引を今の方法でやり直す（sweep1cur、約11.6ユニット）" in capsys.readouterr().out
    # sweep1cur may now start (its row joins the estimate)
    assert M.facts(env.drive)["postcheck_failed"] is True
    assert ("線1の掃引のやり直し（今のpolar）", Decimal("11.6")) in M.cost_report(env.drive)["rows"]


# ----------------------------------------------------------------------------- test 5: close-todo1-drivecheck

class FakeRun:
    def __init__(self, calls, kw):
        self.calls, self.kw, self.step, self.url = calls, kw, 0, f"https://wandb.ai/x/{kw['id']}"
        self.summary = {}

    def log(self, row, step):
        self.calls.append(("log", step))

    def finish(self):
        self.calls.append(("finish", self.kw["id"]))


def test_05_close_todo1_drivecheck_once(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))  # the tool sets it; put back after the test
    calls = []
    monkeypatch.setattr(U1, "wandb_init", lambda **kw: (calls.append(("init", kw)), FakeRun(calls, kw))[1])
    folder = M.todo1_drive() / M.TODO1_DRIVECHECK
    rec0 = dict(record_id=M.TODO1_DRIVECHECK, role="drivecheck", gpu="a100", attempt=1, experiment="exp07", parts={},
                status="running", test_mode=True, drive_usage=[dict(when="gpucheck_before", storage_quota={})])
    folder.mkdir(parents=True)
    raw = C.json_text(rec0)
    (folder / "record.json").write_text(raw)
    assert M.main(["close-todo1-drivecheck"]) == 0
    assert (folder / "record.before_close.json").read_text() == raw
    rec = json.loads((folder / "record.json").read_text())
    assert rec["status"] == "complete" and rec["closed_by"]["note"] == "usage-only record closed in stage 2"
    assert rec["closed_by"]["commit"] == TC.commit() and rec["closed_by"]["at"]
    rest = {k: v for k, v in rec.items() if k not in ("status", "closed_by", "wandb_status", "wandb_url", "wandb_error")}
    assert rest == {k: v for k, v in rec0.items() if k != "status"}  # nothing else changed
    assert rec["wandb_status"] == "ok" and calls[0][1]["group"] == "exp07-todo1"
    assert calls[0][1]["id"] == M.TODO1_DRIVECHECK and calls[0][1]["job_type"] == "drivecheck"
    after = (folder / "record.json").read_bytes()
    before_close = (folder / "record.before_close.json").read_bytes()
    capsys.readouterr()
    assert M.main(["close-todo1-drivecheck"]) == 0  # the second time does nothing
    assert "closed already" in capsys.readouterr().out
    assert (folder / "record.json").read_bytes() == after
    assert (folder / "record.before_close.json").read_bytes() == before_close
    assert len([c for c in calls if c[0] == "init"]) == 1
    # a record that is not usage-only is refused
    write(folder / "record.json", dict(rec0, parts=dict(drivecheck=dict(status="complete"))))
    (folder / "record.before_close.json").unlink()
    assert M.main(["close-todo1-drivecheck"]) == M.EXIT_REFUSED
    assert not (folder / "record.before_close.json").exists()


# ----------------------------------------------------------------------------- test 6: the summary

def full_stage2(env, *, wandb="ok"):
    """Every record of a finished stage 2 (fake values): polar chose a method and postcheck passed; the three lines
    done by the rules; aux, ewa65k, decisions, a closed session and a drivecheck record of every run."""
    d = env.drive
    put_polar(d, chosen="svd_batched", names=("current", "svd_batched"))
    put_det_done(d)
    M.decision_path(d, "rule_H").unlink()  # rule H from the det runs' records, as the supervisor does
    put_sweep_done(d, "sweep3", [4.0, 3.5, 3.6, 3.9])
    put_sweep_done(d, "sweep2", [4.2, 3.7, 3.8, 4.1])
    put_sweep_done(d, "sweep1", [4.3, 3.8, 3.9, 4.2])
    for m, x in ((0.5, 3.6), (2.0, 3.55)):
        put_run(d, I.unit_name("aux", 3, I.B_BIG, 0.018, "a100", I.AUX_TAGS[m]), loss=x)
    put_run(d, I.unit_name("ewa65k", 3, I.B_SMALL, 0.02, "a100"), loss=3.4)
    folder, k = M.new_record_folder(d, "postcheck", "a100")
    write(folder / "record.json", dict(record_id=folder.name, role="postcheck", status="complete", passed=True,
                                       parts={}, polar_impl="svd_batched"))
    M.ensure_decisions(d)
    runs = M.stage2_runs(d)
    for rid in runs:
        led = ledger(d, rid)
        write(TC.ledger_path(d, rid), dict(led, wandb_status=wandb))
    for role in I.RECORD_ROLES:
        for f, rec in M.records(d, role):
            write(f / "record.json", dict(rec, wandb_status=wandb))
    folder, k = M.new_record_folder(d, "drivecheck", "cpu")
    write(folder / "record.json", dict(record_id=folder.name, role="drivecheck", status="complete", files=[],
                                       per_run={r: dict(files=1, match=True) for r in runs}, wandb_status=wandb))
    M.session_end(d, "70")
    return runs


def test_06_summary_writes_the_records_and_judges_the_criteria(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(M, "test2_decision", lambda drive, runs_root=None, write=True: M.read_decision(drive, "test2"))
    full_stage2(env)
    res = K.summarize(env.drive)
    assert res["done"] == sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"])
    assert res["lines"]["3"]["decision"]["best"]["lr"] == 0.018 and res["lines"]["3"]["recomputed_same"] is True
    assert res["rule_F"]["value"] == dict(mult=1.0) and res["rule_F"]["recomputed_same"] is True
    a = res["after_sweeps"]
    assert len(a["rule_E"]["deltas"]) == 4 and a["rule_E"]["radius"] in ("keep", "restore")
    assert set(a["recentered"]) == {1, 2, 3} and "add_09995" in a["rule_G"]
    assert res["units_used"] == "30" and res["sessions"][0]["per_hour"]["units_per_hour"] is not None
    assert res["criteria"]["4"]["passed"] is True
    assert all(v["passed"] for v in res["criteria"].values()), res["criteria"]
    assert res["all_passed"] is True
    assert K.main(["--drive", str(env.drive)]) == 0
    out = capsys.readouterr().out
    assert "# exp07 TODO2 まとめ" in out and "written:" in out
    written = sorted((env.drive / "check").glob("todo2_*.json"))
    assert len(written) == 1 and written[0].with_suffix(".md").exists()
    assert K.main(["--drive", str(env.drive)]) == 0  # a second summary never writes over the first
    assert len(sorted((env.drive / "check").glob("todo2_*.json"))) == 2


def test_06_b_summary_fails_criteria_it_should(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(M, "test2_decision", lambda drive, runs_root=None, write=True: M.read_decision(drive, "test2"))
    runs = full_stage2(env, wandb="failed")
    res = K.summarize(env.drive)
    assert res["criteria"]["5"]["passed"] is False and runs[0] in res["criteria"]["5"]["wandb_missing"]
    assert res["all_passed"] is False
    # over 48.9 units fails criterion 4; a run that ended exception fails criterion 1
    sess = TC.sessions(env.drive)[0]
    sess["purchases"].append(dict(units_added="20", at="x", epoch=1.0))
    TC.save_session(env.drive, sess)
    put_run(env.drive, I.unit_name("ewa65k", 3, I.B_SMALL, 0.02, "a100"), attempt=2, status="exception")
    res = K.summarize(env.drive)
    assert res["criteria"]["4"]["passed"] is False and res["criteria"]["4"]["used"] == "50"
    assert res["criteria"]["1"]["passed"] is False
    # a decision that differs from the records is shown as not the same (criterion 2)
    s3 = M.read_decision(env.drive, "sweep3")
    write(M.decision_path(env.drive, "sweep3"), dict(s3, value=dict(s3["value"], center=0.5)))
    res = K.summarize(env.drive)
    assert res["lines"]["3"]["recomputed_same"] is False and res["criteria"]["2"]["passed"] is False


# ----------------------------------------------------------------------------- test 7: the notebook and README

def notebook():
    return json.loads((EXP / "notebooks" / "todo2_colab.ipynb").read_text(encoding="utf-8"))


SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-25T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", STOP_RUN_ID="exp07-todo2-x_a1", CLASSIFY_RUN_ID="exp07-todo2-x_a1",
              OLD_SESSION="20261225T140000Z", ITEM="sweep3")


def tool_commands(src):
    """The todo2_run.py arguments of a code cell: its `!python -u .../todo2_run.py ...` lines and its subprocess
    lists [..., ".../todo2_run.py", "<command>"]."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo2_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo2_run\.py", "([\w-]+)"\]', line)
        if m:
            out.append([m.group(1)])
    return out


def test_07_a_notebook_is_valid_and_its_commands_parse():
    nb = notebook()
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "A100"
    cmds = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        src = "".join(c["source"])
        assert "\u2014" not in src  # no em dash
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            for args in tool_commands(src):
                M.parse(args)  # argparse exits on a bad command
                cmds.append(args)
    starts = [a[1] for a in cmds if a[0] == "start"]
    assert starts[:8] == ["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]
    assert "sweep1cur" in starts and ["start", "sweep3", "--units-now", "90", "--gpu-fallback-l4"] in cmds
    names = [a[0] for a in cmds]
    for want in ("probe", "session", "setup", "watch", "decisions", "finish-check", "stop", "classify", "drivecheck",
                 "close-todo1-drivecheck"):
        assert want in names, want
    sessions = [a[1] for a in cmds if a[0] == "session"]
    assert sessions == ["begin", "end", "units", "purchase", "end"]
    assert ["session", "end", "--units", "80", "--session", "20261225T140000Z", "--from-other-runtime"] not in cmds
    assert ["session", "end", "--units", "90", "--session", "20261225T140000Z", "--from-other-runtime"] in cmds
    text = ["".join(c["source"]) for c in nb["cells"]]
    code = [t for t, c in zip(text, nb["cells"]) if c["cell_type"] == "code"]
    # the unmount and the runtime's end only after finish-check says OK
    for t in code:
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            assert "if FINISH_OK:" in t or 'splitlines()[-1:] == ["OK"]:' in t, t
    assert any("auth.authenticate_user()" in t for t in code)
    assert any("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in code)
    assert any("wandb==0.30.0" in t for t in code)
    assert any("exp07_todo2_check.py" in t for t in code) and any("todo2_upload_wandb.py" in t for t in code)
    assert any("session end --from-other-runtime" in t for t in text if "見ていなくてよいとき" in t)


def test_07_b_readme_has_part_11_after_its_last_line():
    text = undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(README.read_text(encoding="utf-8"))))))))))  # part 11's checks below
    assert sha(text) == README_SHA256 and len(text.splitlines()) == 46
    before = undo_part11_readme(text)
    assert sha(before) == README_PART10_SHA256 and len(before.splitlines()) == 38


# ----------------------------------------------------------------------------- test 8: sessions, finish-check, drivecheck

def test_08_a_session_end_writes_units_per_hour_and_the_gpu(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    assert env.session["gpu_kind"] == "a100" and env.session["gpu_name"] == A100
    s = M.session_end(env.drive, "90.5")
    ph = s["per_hour"]
    assert ph["units"] == "9.5" and ph["gpu_kind"] == "a100" and ph["connected_s"] > 0
    assert Decimal(ph["units_per_hour"]) == (Decimal("9.5") / (Decimal(repr(float(ph["connected_s"]))) / 3600)) \
        .quantize(Decimal("0.0001"))
    # a session closed from another runtime: no connected time, so no units per hour
    env2 = fake_env(monkeypatch, tmp_path / "b")
    sid = env2.session["session_id"]
    (tmp_path / "b" / "boot_id").write_text("another-vm\n")
    monkeypatch.setattr(C, "runtime_id", lambda create=False: "rt-new")
    s = M.session_end(env2.drive, "95", sid, other=True)
    assert s["per_hour"]["units_per_hour"] is None and "another runtime" in s["per_hour"]["note"]


def test_08_b_finish_check_and_drivecheck(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    assert M.finish_check(env.drive) == 0 and capsys.readouterr().out.strip().endswith("OK")
    rid = I.run_id(sweep_unit("sweep3", 0.018), 1)
    local = C.supervisor_root() / rid
    local.mkdir(parents=True)
    led = dict(run_id=rid, status="running")
    (local / "ledger.json").write_text(C.json_text(led))
    assert M.finish_check(env.drive) == 1
    out = capsys.readouterr().out
    assert "its ledger is still running" in out and "Drive's ledger is not the local one" in out
    (local / "ledger.json").write_text(C.json_text(dict(led, status="complete")))
    write(TC.ledger_path(env.drive, rid), dict(led, status="complete"))
    run_dir = C.runs_root() / rid
    run_dir.mkdir(parents=True)
    (run_dir / "mirror_log.jsonl").write_text(json.dumps(dict(file="val.jsonl", result="failed")) + "\n")
    assert M.finish_check(env.drive) == 1 and "copies not ok: ['val.jsonl']" in capsys.readouterr().out
    (run_dir / "mirror_log.jsonl").write_text(json.dumps(dict(file="val.jsonl", result="ok")) + "\n")
    assert M.finish_check(env.drive) == 0
    # drivecheck: the run written from this boot id is listed as not checkable; another is checked
    env = fake_env(monkeypatch, tmp_path / "dc")
    d = env.drive
    mine = put_run(d, sweep_unit("sweep3", 0.036), ledger=dict(boot_id=env.boot.read_text().strip()))
    other = put_run(d, sweep_unit("sweep3", 0.009))
    for r in (mine, other):
        (d / r / "supervisor" / "mirror_log_1.jsonl").write_text(json.dumps(dict(
            file="end.json", result="ok", sha256=C.sha256_file(d / r / "end.json"))) + "\n")
    capsys.readouterr()
    assert M.drivecheck(d) == 0
    rec = json.loads(sorted(d.glob(f"{I.PREFIX}drivecheck_*"))[0].joinpath("record.json").read_text())
    assert rec["status"] == "complete" and rec["gpu"] == "a100"
    assert mine in rec["runs_not_checkable"] and other in rec["runs_checked"] and mine not in rec["runs_checked"]
    assert rec["per_run"][other] == dict(files=1, match=True) and rec["checked_all_match"] is True
    assert rec["every_run_checked"] is False
    (d / other / "end.json").write_text("{}")
    assert M.drivecheck(d) == 1


def test_08_c_decisions_writes_nothing(monkeypatch, tmp_path, capsys):
    env = fake_env(monkeypatch, tmp_path)
    put_polar(env.drive)
    put_det_done(env.drive)
    put_sweep_done(env.drive, "sweep3", [4.0, 3.5, 3.6, 3.9])
    before = sorted(p.name for p in env.drive.rglob("*"))
    assert M.main(["decisions"]) == 0
    out = capsys.readouterr().out
    assert sorted(p.name for p in env.drive.rglob("*")) == before
    assert "sweep3:" in out and '"written": false' in out and "may_start:" in out and '"aux"' in out
