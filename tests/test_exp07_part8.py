"""exp07 part 8 (the request of 2026-12-23): figb_estimate's reset of the CUDA peak memory statistics only once CUDA
is initialized (part 8a), its largest GPU memory None before CUDA is initialized (part 8b), and where a time mode's
exception was raised in the time record and in esttime's record (part 8c). CPU only: a torch.device("cuda", 0) object
needs no GPU, and the CUDA functions are replaced by recorders.
"""
import ast
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 4a's small estimate inputs; part 4b's fake Colab VM, its records in todo1_run's form and its small gpucheck run
import test_exp07_part4a as P4A  # noqa: E402
import test_exp07_part4b as P4B  # noqa: E402
from test_exp07_part4b import gc_run  # noqa: E402,F401

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
CPU = torch.device("cpu")
CUDA0 = torch.device("cuda", 0)
SEQ = 64
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _load("figb_estimate", "exp07_figb_estimate")
T, FP = FE.T, FE.FP
R, K, TC, C = P4B.R, P4B.K, P4B.TC, P4B.C


class Stop(Exception):
    pass


def cuda_recorders(monkeypatch, initialized):
    """torch.cuda.is_initialized answers `initialized`; torch.cuda.reset_peak_memory_stats only records its device."""
    resets = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: resets.append(device))
    return resets


# ----------------------------------------------------------------------------- part 8a

def test_8a_1_reset_cuda_peak_resets_only_an_initialized_cuda(monkeypatch):
    resets = cuda_recorders(monkeypatch, True)
    FE.reset_cuda_peak(CPU)
    assert resets == []
    resets = cuda_recorders(monkeypatch, False)
    FE.reset_cuda_peak(CUDA0)
    assert resets == []
    resets = cuda_recorders(monkeypatch, True)
    FE.reset_cuda_peak(CUDA0)
    assert resets == [CUDA0]


@pytest.mark.parametrize("device", [CPU, CUDA0], ids=["cpu", "cuda0"])
def test_8a_2_run_resets_after_the_precision_check_and_before_the_checkpoint(monkeypatch, device):
    calls = []
    real_check = T.check_float32_precision

    def check():
        calls.append("precision")
        return real_check()

    def load(path):
        calls.append(("load_ckpt", path))
        raise Stop
    monkeypatch.setattr(T, "check_float32_precision", check)
    monkeypatch.setattr(FE, "reset_cuda_peak", lambda d: calls.append(("reset_cuda_peak", d)))
    monkeypatch.setattr(FE, "load_ckpt", load)
    with pytest.raises(Stop):
        FE.run("ckpt.pt", "probe_seqs.json", "reserved", "reserved_files.json", b_mb=8, device=device)
    assert calls == ["precision", ("reset_cuda_peak", device), ("load_ckpt", "ckpt.pt")]
    assert calls[1][1] is device


def cuda_reset_calls():
    """(file name, innermost function) of every call in the exp07 folder's *.py whose callee starts with
    torch.cuda.reset_ (docstrings and comments are not calls)."""
    out = []

    def visit(node, func, name):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
            if isinstance(child, ast.Call) and ast.unparse(child.func).startswith("torch.cuda.reset_"):
                out.append((name, inner))
            visit(child, inner, name)
    for path in sorted(EXP.glob("*.py")):
        visit(ast.parse(path.read_text(), filename=str(path)), None, path.name)
    return out


def test_8a_3_the_only_cuda_resets_are_reset_cuda_peaks_and_train_one_runs():
    assert sorted(cuda_reset_calls()) == [("figb_estimate.py", "reset_cuda_peak"), ("todo6_train.py", "train_run"),
                                          ("train_exp07.py", "train_one_run")]
    # the counting sees calls only: both files also name the function in text
    for name in ("figb_estimate.py", "train_exp07.py"):
        assert (EXP / name).read_text().count("torch.cuda.reset_peak_memory_stats") > 1


# ----------------------------------------------------------------------------- part 8b

def memory_recorders(monkeypatch, initialized):
    """torch.cuda.is_initialized answers `initialized`; the two largest-memory functions record their device and
    answer 3 GiB and 4 GiB."""
    calls = []

    def allocated(device=None):
        calls.append(("allocated", device))
        return 3 * 2 ** 30

    def reserved(device=None):
        calls.append(("reserved", device))
        return 4 * 2 ** 30
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", reserved)
    return calls


def test_8b_1_gpu_memory_is_none_unless_cuda_is_initialized(monkeypatch):
    calls = memory_recorders(monkeypatch, True)
    assert FE.gpu_memory(None) is None and FE.gpu_memory(CPU) is None and calls == []
    calls = memory_recorders(monkeypatch, False)
    assert FE.gpu_memory(CUDA0) is None and calls == []
    calls = memory_recorders(monkeypatch, True)
    assert FE.gpu_memory(CUDA0) == dict(max_allocated=3 * 2 ** 30, max_reserved=4 * 2 ** 30)
    assert calls == [("allocated", CUDA0), ("reserved", CUDA0)]


def time_args(tmp_path):
    """The time command's arguments; the files need not exist when time_mode or load_ckpt is replaced."""
    return FE.parse(["time", "--ckpt", str(tmp_path / "ckpt.pt"), "--probe-seqs", str(tmp_path / "probe_seqs.json"),
                     "--reserved-dir", str(tmp_path / "reserved"), "--reserved-json",
                     str(tmp_path / "reserved_files.json"), "--probe-mbs", "8", "--out-record",
                     str(tmp_path / "time_record.json")])


@pytest.mark.parametrize("initialized", [False, True], ids=["before_init", "after_init"])
def test_8b_2_a_failed_time_records_memory_only_once_cuda_is_initialized(monkeypatch, tmp_path, capsys, initialized):
    calls = memory_recorders(monkeypatch, initialized)

    def failing(*args, **kw):
        raise RuntimeError("stopped here")
    monkeypatch.setattr(FE, "time_mode", failing)
    assert FE.time_command(time_args(tmp_path), n=8, seq_len=64, compile_on=False, device=CUDA0) == 1
    cap = capsys.readouterr()
    lines = cap.out.strip().splitlines()
    assert cap.err == "" and len(lines) == 4 and lines[0] == "status: failed"
    rec = json.loads((tmp_path / "time_record.json").read_text())
    assert tuple(rec) == FE.TIME_RECORD_KEYS and rec["status"] == "failed" and rec["exception_type"] == "RuntimeError"
    if initialized:
        assert rec["gpu_memory"] == dict(max_allocated=3 * 2 ** 30, max_reserved=4 * 2 ** 30)
        assert lines[3] == f"max_gpu_memory_allocated_bytes: {3 * 2 ** 30}"
    else:
        assert rec["gpu_memory"] is None and calls == []
        assert lines[3] == "max_gpu_memory_allocated_bytes: -"


def test_8b_3_the_summary_shows_no_memory_as_a_dash(tmp_path, monkeypatch):
    """An esttime record whose time.gpu_memory is None (a failure before CUDA is initialized, as esttime_p8_a1):
    the summary's line of measure 7 shows "-" for the largest allocated memory."""
    env = P4B.fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(K, "safe_commit", lambda: "test")
    P4B.measures_6_8_9(env)
    folder, _ = TC.new_record_folder(env.drive, "esttime", "p8")
    rec = dict.fromkeys(R.ESTTIME_KEYS)
    rec.update(record_id=folder.name, role="esttime", gpu="p8", status="failed", exception_type="RuntimeError",
               time=dict(stages={}, seconds_total=0.17, gpu_memory=None, settings=None, material_bytes=None,
                         materials_finite=None))
    TC.drive_write(folder / "record.json", C.json_text(rec))
    res = K.summarize(env.drive)
    assert res["esttime"]["p8"]["gpu_memory"] is None
    assert "- p8: failed, 合計 0.17 s, 最大allocated - MiB; 段階 {}; 例外 RuntimeError" in K.markdown(res).splitlines()


# ----------------------------------------------------------------------------- part 8c

@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Part 4a's test 8 inputs: N = 8 sequences, B = 64 tokens (b_B = 1), a checkpoint of train_exp07's form."""
    root = tmp_path_factory.mktemp("small8")
    res = P4A.reserved_files(root, SEQ * 20 + 3)
    ckpt = P4A.fake_ckpt(root / "in" / "ckpt.pt")
    probe = root / "in" / "probe_seqs.json"
    probe.write_text(FP.record_text(FP.make_record(res.dir, res.json, n=8, seq_len=SEQ)))
    yield SimpleNamespace(root=root, res=res, ckpt=ckpt, probe=probe)
    P4A.drop_pt(root)


def where_parts(where):
    """[(file name, line, function)] of exception_where's elements."""
    out = []
    for x in where:
        place, func = x.split(" ")
        name, line = place.rsplit(":", 1)
        out.append((name, int(line), func))
    return out


def in_function(mod, func, line):
    lines, start = inspect.getsourcelines(getattr(mod, func))
    return start <= line < start + len(lines)


def test_8c_1_a_time_exception_keeps_where_it_was_raised(small, tmp_path):
    rec_path = tmp_path / "r.json"
    args = FE.parse(P4A.time_argv(small, rec_path))
    args.probe_mbs = 2  # R = 4: settings_of refuses it
    assert FE.time_command(args, n=8, seq_len=SEQ, compile_on=False, device=CPU) == 1
    rec = json.loads(rec_path.read_text())
    assert tuple(rec) == FE.TIME_RECORD_KEYS and FE.TIME_RECORD_KEYS[-1] == "exception_where"
    assert rec["exception_type"] == "ValueError" and rec["exception_text"].startswith("N 8 with b_mb 2: R must be")
    where = rec["exception_where"]
    assert isinstance(where, list) and where[0].endswith(" time_command")
    assert where[-1].startswith("figb_estimate.py:") and where[-1].endswith(" settings_of")
    assert not any(re.search(r"\d\.\d", x) for x in where)
    parts = where_parts(where)
    assert [(name, func) for name, _, func in parts] == [
        ("figb_estimate.py", func) for func in ("time_command", "time_mode", "run", "settings_of")]
    assert all(in_function(FE, func, line) for _, line, func in parts)


def test_8c_2_an_exception_outside_exp07_keeps_its_last_frames(monkeypatch, tmp_path):
    def load(path):
        return json.loads("{")  # raised inside the standard library's json
    monkeypatch.setattr(FE, "load_ckpt", load)
    assert FE.time_command(time_args(tmp_path), n=8, seq_len=SEQ, compile_on=False, device=CPU) == 1
    rec = json.loads((tmp_path / "time_record.json").read_text())
    assert rec["exception_type"] == "JSONDecodeError"
    where = rec["exception_where"]
    parts = where_parts(where)
    assert any(x.startswith("figb_estimate.py:") and x.endswith(" run") for x in where)
    assert [func for name, _, func in parts if name == "figb_estimate.py"] == ["time_command", "time_mode", "run"]
    json_files = {p.name for p in Path(json.__file__).parent.glob("*.py")}
    others = [name for name, _, _ in parts if name != "figb_estimate.py"]
    assert len(others) == FE.WHERE_LAST and set(others) <= json_files
    assert where[-1].startswith(Path(json.decoder.__file__).name + ":")
    # the replaced load_ckpt's frame (this file) is neither in exp07's folder nor one of the last three
    assert not any(x.startswith(Path(__file__).name + ":") for x in where)
    assert not any(re.search(r"\d\.\d", x) for x in where)


def test_8c_3_a_complete_time_has_no_exception_where(monkeypatch, tmp_path, capsys):
    out = dict(stages={s: 0.5 for s in FE.STAGES}, seconds_total=5.0, gpu_memory=None,
               settings=dict(n=8, b_mb=8, R=1, b_B=1, n_blocks=8, n_matrices=48, compiled=False),
               material_bytes=dict(total=1), materials_finite=True)
    assert tuple(out) == FE.TIME_KEYS
    monkeypatch.setattr(FE, "time_mode", lambda *args, **kw: dict(out))
    assert FE.time_command(time_args(tmp_path), n=8, seq_len=SEQ, compile_on=False, device=CPU) == 0
    rec = json.loads((tmp_path / "time_record.json").read_text())
    assert tuple(rec) == FE.TIME_RECORD_KEYS and rec["status"] == "complete"
    assert rec["exception_type"] is None and rec["exception_text"] is None and rec["exception_where"] is None
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and lines[0] == "status: complete"


WHERE = ["figb_estimate.py:11 time_command", "figb_estimate.py:22 time_mode", "figb_estimate.py:33 run",
         "linalg_stand_in.py:44 svd"]  # exception_where's form, made-up places


def fake_child(monkeypatch, write):
    """subprocess.run as esttime calls it: figb_estimate.py's child is replaced by write(the --out-record path), which
    returns the exit code; any other command runs for real. Returns the child calls' keywords."""
    real = subprocess.run
    calls = []

    def run(cmd, *args, **kw):
        if str(R.FIGB) not in [str(x) for x in cmd]:
            return real(cmd, *args, **kw)
        calls.append(kw)
        return subprocess.CompletedProcess(cmd, write(Path(cmd[cmd.index("--out-record") + 1])))
    monkeypatch.setattr(R.subprocess, "run", run)
    return calls


def child_record(path, where):
    rec = dict.fromkeys(FE.TIME_RECORD_KEYS)
    rec.update(status="failed", stages={}, seconds_total=0.1, exception_type="RuntimeError",
               exception_text="a text", exception_where=where)
    path.write_text(json.dumps(rec))
    return 1


def test_8c_4_esttime_copies_exception_where(tmp_path, monkeypatch, capsys):
    keys = list(R.ESTTIME_KEYS)
    assert keys[keys.index("exception_text") + 1] == "exception_where"
    env = P4B.fake_env(monkeypatch, tmp_path)
    P4B.install_inputs(env, P4B.make_inputs(tmp_path / "inputs"))
    folder, _, _ = P4B.fake_gpucheck(env)
    # start's checks read Drive's config.json for the warmup check's batch (part 7, todo1_items.run_batch); esttime
    # reads only ckpt_last, whose bytes and hashes stay fake_gpucheck's
    (folder / "config.json").write_text(json.dumps(dict(run=dict(batch_tokens=R.I.B_BIG))))
    P4B.session(env)
    capsys.readouterr()
    # the child's record: its exception_where copied, the screen still its four lines, the child's screen discarded
    calls = fake_child(monkeypatch, lambda out: child_record(out, WHERE))
    assert R.esttime(env.drive, 8, "25") == 1
    assert capsys.readouterr().out.strip().splitlines() == [
        "esttime p8: failed", "seconds_total: 0.100", "seconds_first_microbatch: -",
        "max_gpu_memory_allocated_bytes: -"]
    assert len(calls) == 1 and calls[0]["stdout"] == calls[0]["stderr"] == subprocess.DEVNULL
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["record_id"] == "exp07-todo1-esttime_p8_a1"
    assert rec["exception_type"] == "RuntimeError" and rec["exception_where"] == WHERE
    # no record from the child
    fake_child(monkeypatch, lambda out: 1)
    assert R.esttime(env.drive, 8, "25") == 1
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["record_id"] == "exp07-todo1-esttime_p8_a2"
    assert rec["exception_type"] == "no_record" and rec["exception_where"] is None
    # a child record that is not JSON: the tool's own ValueError
    fake_child(monkeypatch, lambda out: out.write_text("{") and 1)
    assert R.esttime(env.drive, 8, "25") == 1
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["record_id"] == "exp07-todo1-esttime_p8_a3"
    assert rec["status"] == "failed" and rec["exception_type"] == "JSONDecodeError" and rec["exception_where"] is None
    # Drive's probe_seqs.json differs: tool_error, no child
    shared = TC.data_drive() / "probe_seqs.json"
    shared.write_text(shared.read_text() + " ")
    calls = fake_child(monkeypatch, lambda out: pytest.fail("the child ran"))
    assert R.esttime(env.drive, 8, "25") == 1
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["record_id"] == "exp07-todo1-esttime_p8_a4"
    assert rec["status"] == "tool_error" and rec["exception_where"] is None and calls == []


@SLOW
def test_8c_5_esttime_through_the_real_child(gc_run, tmp_path, monkeypatch, capsys):
    """Part 4b's test 12's tools: p32 fails in the child (N 64 with b_mb 32 gives R = 2), p8 is complete."""
    env = P4B.fake_env(monkeypatch, tmp_path)
    P4B.install_inputs(env, gc_run.inputs)
    P4B.install_run(env, gc_run)
    P4B.session(env)
    capsys.readouterr()
    assert R.esttime(env.drive, 32, "25") == 1
    rec = TC.latest_record(env.drive, "esttime", "p32")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["exception_type"] == "ValueError"
    where = rec["exception_where"]
    assert where[0].endswith(" time_command") and where[-1].startswith("figb_estimate.py:")
    assert where[-1].endswith(" settings_of")
    assert [func for _, _, func in where_parts(where)] == ["time_command", "time_mode", "run", "settings_of"]
    assert R.esttime(env.drive, 8, "25") == 0
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["status"] == "complete" and rec["exception_where"] is None
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "esttime p32: failed" and lines[4] == "esttime p8: complete" and len(lines) == 8
