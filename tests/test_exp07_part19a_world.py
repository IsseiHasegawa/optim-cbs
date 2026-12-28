"""exp07 part 19a (the request of 2026-12-27, sec. 8.1): the shared made-up world of the part 19a tests: the modules,
small data (seq_len 64, 2 val sequences per class, one sequence a step at B0), a small probe file, Figure C's specs at
the tests' sizes, and the ways to run todo6_train in this process or in a child process (for --die-at and the
estimator child). Made-up values only. This file imports no other part's test file.

The sizes: train_exp07.GRID_T0 is GRID_T0 (400 tokens) and todo6_rules.B0 and STEP_BATCH are SEQ (64 tokens), so the
decision points T_4j (j = 1, 2, 3) fall at 566, 800 and 1,131 tokens: step 9 at B = 64, and with the batches 128 and 192
after the first two decisions, steps 11 and 13. The probe has 16 sequences in microbatches of 1, so B = 64, 128 and 192
tokens all make 8 blocks (figb_estimate.settings_of).
"""
import contextlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test, full_float32, process_state)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
CPU = torch.device("cpu")
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
FP = _load("figb_probe", "exp07_figb_probe")
FB = _load("todo5_figb", "exp07_todo5_figb")
TE = _load("todo5_estimate", "exp07_todo5_estimate")
RU = _load("todo6_rules", "exp07_todo6_rules")
TR = _load("todo6_train", "exp07_todo6_train")
ES = _load("todo6_estimate", "exp07_todo6_estimate")

SEQ, VCS = 64, 2
GRID_T0 = 400
B0 = SEQ
N_PROBE = 16
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
RESERVED = "fineweb_train_000018.bin"
LR_FIT = dict(alpha=math.log(0.018) - 0.1 * math.log(65536), gamma=0.1)  # made up
TARGET = 1.0  # made up: never reached by the small runs
VERSIONS = ["raw", "ewa0.9:keep"]


# ----------------------------------------------------------------------------- data (part 15a's helpers, copied)

def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes=(3000, 3000), *, seed=0):
    """Random tokens in root/train, a reserved file outside it (for the probe) and reserved_files.json."""
    data = root / "train"
    data.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(data / names[-1], rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(data / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    rd = root / "reserved"
    rd.mkdir()
    write_shard(rd / RESERVED, np.random.default_rng(5).integers(0, T.VOCAB_SIZE, size=64 * 40 + 9))
    js = root / "reserved_files.json"
    js.write_text(json.dumps({"train_files": names, "reserved": [
        {"name": RESERVED, "sha256": C.sha256_file(rd / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]}))
    probe = root / "probe_seqs_16.json"
    probe.write_text(FP.record_text(FP.make_record(rd, js, n=N_PROBE, seq_len=SEQ)))
    return SimpleNamespace(dir=data, json=js, reserved_dir=rd, probe=probe, root=root)


# ----------------------------------------------------------------------------- specs

def spec(data, arm="adapt", seed=1, attempt=1, **kw):
    s = dict(format=TR.SPEC_FORMAT, run_id=f"exp07-todo6-l3_{arm}_s{seed}_a100_a{attempt}", name=f"l3_{arm}_s{seed}",
             arm=arm, seed=seed, attempt=attempt, B0=B0, batch_step=B0, B_cap=3 * B0, token_cap=100_000,
             lr_fit=dict(LR_FIT), aux_mult=1.0, c3=1.0 if arm == "adapt" else None,
             c_r=0.05 if arm == "ramp" else None, mu=0.95, polar="ns5", microbatch_seqs=1, data_dir=str(data.dir),
             reserved_files=str(data.json), ewa_taus=[0.9], ewa_radius=["keep"], warmup_steps=0, val_subset_m=8,
             val_microbatch_seqs=1, target_loss=TARGET, fine_margin=0.3, stop_versions=list(VERSIONS),
             probe=dict(probe_seqs=str(data.probe), reserved_dir=str(data.reserved_dir), reserved_json=str(data.json),
                        probe_mbs=1),
             test=None)
    s.update(kw)
    return s


def write_spec(path, s):
    Path(path).write_text(json.dumps(s))
    return path


@contextlib.contextmanager
def small_sizes():
    """The grid and the batch step of the tests (as the existing tests patch GRID_T0), b_mb 1 allowed."""
    old = (T.GRID_T0, RU.B0, RU.STEP_BATCH, FE.MBS_CHOICES)
    T.GRID_T0, RU.B0, RU.STEP_BATCH, FE.MBS_CHOICES = GRID_T0, B0, B0, (1, 8, 32)
    try:
        yield
    finally:
        T.GRID_T0, RU.B0, RU.STEP_BATCH, FE.MBS_CHOICES = old


# the child processes: the same sizes, then a module's main with the tests' keywords
CHILD = """
import importlib.util, sys
from pathlib import Path
EXP = Path({exp!r})
def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{{name}}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
import torch
torch.set_float32_matmul_precision("highest")
T = _load("train_exp07", "exp07_train")
FE = _load("figb_estimate", "exp07_figb_estimate")
RU = _load("todo6_rules", "exp07_todo6_rules")
T.GRID_T0, RU.B0, RU.STEP_BATCH, FE.MBS_CHOICES = {grid}, {b0}, {b0}, (1, 8, 32)
{extra}
"""


def child_code(body, extra=""):
    return CHILD.format(exp=str(EXP), grid=GRID_T0, b0=B0, extra=extra) + body


ESTIMATE_CHILD = child_code("""
ES = _load("todo6_estimate", "exp07_todo6_estimate")
sys.exit(ES.main(sys.argv[1:], n={n}, seq_len={seq}, compile_on=False, device=torch.device("cpu")))
""".format(n=N_PROBE, seq=SEQ))

TRAIN_CHILD = child_code("""
TR = _load("todo6_train", "exp07_todo6_train")
TR.estimator_command = lambda spec, log, compile_on: [sys.executable, "-c", {est!r}] + \\
    TR.estimator_command_args(spec, log)
sys.exit(TR.main(sys.argv[1:], seq_len={seq}, val_class_seqs={vcs}, restore_check="always"))
""".format(est=ESTIMATE_CHILD, seq=SEQ, vcs=VCS))


PRESENT_CHILD = child_code("""
T.main(sys.argv[1:], seq_len={seq}, val_class_seqs={vcs}, restore_check="always")
sys.exit(0)
""".format(seq=SEQ, vcs=VCS))

FIGB_CHILD = child_code("""
sys.exit(FE.main(sys.argv[1:], n={n}, seq_len={seq}, compile_on=False, device=torch.device("cpu")))
""".format(n=N_PROBE, seq=SEQ))

GT_CHILDREN = dict(train_exp07=PRESENT_CHILD, todo6_train=TRAIN_CHILD, figb_estimate=FIGB_CHILD)


def gputest_child(kind, argv, compile_on, extra=None):
    """todo6_gputest's children at the tests' sizes; extra (kind -> code) is run in the child before its main (a
    made-up difference)."""
    code = GT_CHILDREN[kind]
    if extra and kind in extra:
        mark = "\nT.main(" if kind == "train_exp07" else "\nsys.exit("
        i = code.rindex(mark)
        code = code[:i] + "\n" + extra[kind] + code[i:]
    flag = [] if compile_on or kind == "figb_estimate" else ["--no-compile"]
    return [sys.executable, "-c", code] + list(argv) + flag


def estimator_cmd(spec_, log, compile_on):
    """todo6_train's child command at the tests' sizes (todo6_estimate.main with small keywords)."""
    return [sys.executable, "-c", ESTIMATE_CHILD] + TR.estimator_command_args(spec_, log)


def run_args(spec_path, out, mirror, plog, *extra):
    return ["run", "--spec", str(spec_path), "--out-dir", str(out), "--mirror-dir", str(mirror), "--process-log",
            str(plog), "--state-every-minutes", "1000000", "--no-compile", *extra]


def run_here(args, hook=None, estimator=None):
    """todo6_train.main in this process at the tests' sizes (the estimator child at the tests' sizes too, or the
    command estimator gives)."""
    with small_sizes(), full_float32(), process_state():
        old = TR.estimator_command
        TR.estimator_command = estimator or estimator_cmd
        try:
            return TR.main(args, seq_len=SEQ, val_class_seqs=VCS, restore_check="always", hook=hook)
        finally:
            TR.estimator_command = old


def screen_of(fn, *a, **k):
    """fn's return value and everything it printed to the stdout."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue()


def state_meta(path):
    """A resume state's meta, read without loading its tensors."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["meta"]


def plog_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def run_child(args, timeout=1800):
    """todo6_train.main in a child process (--die-at ends a process with os._exit)."""
    p = subprocess.run([sys.executable, "-c", TRAIN_CHILD] + list(args), capture_output=True, text=True,
                       timeout=timeout)
    return p


def rows(path):
    return T.read_jsonl(path)


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def same(a, b, path="."):
    """a and b bit for bit (part 15a's helper, copied)."""
    assert type(a) is type(b), (path, type(a), type(b))
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if a.is_floating_point():
            iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
                  torch.bfloat16: torch.int16}[a.dtype]
            assert torch.equal(a.contiguous().view(iv), b.contiguous().view(iv)), path
        else:
            assert torch.equal(a, b), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        assert a == b or (math.isnan(a) and math.isnan(b)), path
        assert math.copysign(1.0, a) == math.copysign(1.0, b), path
    else:
        assert a == b, path
