"""exp07 part 8 (the request of 2026-12-23): figb_estimate's reset of the CUDA peak memory statistics only once CUDA
is initialized (part 8a), its largest GPU memory None before CUDA is initialized (part 8b), and where a time mode's
exception was raised in the time record and in esttime's record (part 8c). CPU only: a torch.device("cuda", 0) object
needs no GPU, and the CUDA functions are replaced by recorders.
"""
import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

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
