"""exp07 part 8 (the request of 2026-12-23): figb_estimate's reset of the CUDA peak memory statistics only once CUDA
is initialized (part 8a), its largest GPU memory None before CUDA is initialized (part 8b), and where a time mode's
exception was raised in the time record and in esttime's record (part 8c). CPU only: a torch.device("cuda", 0) object
needs no GPU, and the CUDA functions are replaced by recorders.
"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 4b's fake Colab VM and its records in todo1_run's form (the summary reads them)
import test_exp07_part4b as P4B  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
CPU = torch.device("cpu")
CUDA0 = torch.device("cuda", 0)


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _load("figb_estimate", "exp07_figb_estimate")
T = FE.T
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
    assert sorted(cuda_reset_calls()) == [("figb_estimate.py", "reset_cuda_peak"), ("train_exp07.py", "train_one_run")]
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
