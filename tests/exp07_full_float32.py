"""Full float32 matmuls for exp07's tests (the answer of 2026-12-22).

train_exp07.check_float32_precision refuses a run unless torch.get_float32_matmul_precision() is "highest" and
torch.backends.cuda.matmul.allow_tf32 is off. Tests that run earlier in the same pytest process leave TF32 on
(tests/test_evaluation.py and tests/test_diagnostics.py train with scripts/train.py in-process, which sets
allow_tf32 = not deterministic), so every exp07 test file takes these two autouse fixtures: one for the module (its
module-scoped fixtures train too) and one for each test. Each saves what the check reads (the same functions and
attributes), sets full float32 and puts the saved values back afterwards.

torch 2.14 keeps these settings twice: the legacy ones (set_float32_matmul_precision, allow_tf32) and the newer
fp32_precision tree, from which the legacy getters are derived, and it refuses to read a mix it cannot reconcile.
So the values are put back with the legacy setters first (the precision always; each allow_tf32 only where it
differs, since setting it again after "medium" makes such a mix), and then the two fp32_precision leaves that
set_float32_matmul_precision writes (cuda.matmul and mkldnn.matmul) are set back where they still differ, which
restores a fresh process's "none" as well. A restore that does not give back every saved value, or the whole tree,
raises.

The second pair of fixtures (the second answer of 2026-12-22) does the same for the rest of the process's state that
exp07 records or changes: CUBLAS_WORKSPACE_CONFIG (unset before; train_exp07 records it in config.json, and
scripts/check_correctness.py, scripts/train.py --deterministic and train_exp07 --deterministic set it in the process
and leave it), deterministic algorithms and their warn_only flag (off before; --deterministic turns them on and
leaves them) and torch's CPU random state (train_exp07 seeds it at each run's start; kept, so the exp07 files leave
it to the later tests as they found it). Afterwards each is put back as it was found, and a restore that does not
give back every saved value raises.
"""
import contextlib
import os

import pytest
import torch

LEAVES = ("cuda.matmul", "mkldnn.matmul")  # the leaves set_float32_matmul_precision writes


def read():
    """What train_exp07.check_float32_precision reads, under its names."""
    b = torch.backends
    return dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_tf32=bool(b.cuda.matmul.allow_tf32),
                cuda_matmul_fp32_precision=getattr(b.cuda.matmul, "fp32_precision", None),
                cudnn_allow_tf32=bool(b.cudnn.allow_tf32))


def _nodes():
    b = torch.backends
    out = {"": b, "cuda.matmul": b.cuda.matmul, "cudnn": b.cudnn, "mkldnn": b.mkldnn}
    for parent in ("cudnn", "mkldnn"):
        for child in ("conv", "rnn", "matmul"):
            node = getattr(out[parent], child, None)
            if node is not None and hasattr(node, "fp32_precision"):
                out[f"{parent}.{child}"] = node
    return {k: n for k, n in out.items() if hasattr(n, "fp32_precision")}


def tree():
    """The fp32_precision tree (empty on a torch without it)."""
    return {k: n.fp32_precision for k, n in _nodes().items()}


def restore(before, before_tree):
    b = torch.backends
    torch.set_float32_matmul_precision(before["float32_matmul_precision"])
    if bool(b.cuda.matmul.allow_tf32) != before["cuda_matmul_allow_tf32"]:
        b.cuda.matmul.allow_tf32 = before["cuda_matmul_allow_tf32"]
    if bool(b.cudnn.allow_tf32) != before["cudnn_allow_tf32"]:
        b.cudnn.allow_tf32 = before["cudnn_allow_tf32"]
    nodes = _nodes()
    for leaf in LEAVES:
        if leaf in nodes and nodes[leaf].fp32_precision != before_tree[leaf]:
            nodes[leaf].fp32_precision = before_tree[leaf]
    after, after_tree = read(), tree()
    if after != before or after_tree != before_tree:
        raise RuntimeError(f"the float32 settings did not come back: {after} {after_tree}, not {before} "
                           f"{before_tree}")


@contextlib.contextmanager
def full_float32():
    before, before_tree = read(), tree()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    now = read()
    if now["float32_matmul_precision"] != "highest" or now["cuda_matmul_allow_tf32"]:
        raise RuntimeError(f"full float32 could not be set: {now}")
    try:
        yield before
    finally:
        restore(before, before_tree)


@pytest.fixture(scope="module", autouse=True)
def exp07_full_float32_module():
    with full_float32():
        yield


@pytest.fixture(autouse=True)
def exp07_full_float32_test():
    with full_float32():
        yield


ENV_UNSET = ("CUBLAS_WORKSPACE_CONFIG",)


def read_process():
    """The process's state that the second pair of fixtures sets and puts back (the random state as its bytes)."""
    return dict(env={k: os.environ.get(k) for k in ENV_UNSET},
                deterministic=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cpu_rng=bytes(torch.get_rng_state().numpy()))


@contextlib.contextmanager
def process_state():
    before = read_process()
    for k in ENV_UNSET:
        os.environ.pop(k, None)
    torch.use_deterministic_algorithms(False)
    try:
        yield before
    finally:
        for k, v in before["env"].items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        torch.use_deterministic_algorithms(before["deterministic"], warn_only=before["deterministic_warn_only"])
        torch.set_rng_state(torch.frombuffer(bytearray(before["cpu_rng"]), dtype=torch.uint8))
        after = read_process()
        if after != before:
            raise RuntimeError("the process state did not come back: " + str(
                {k: (after[k], before[k]) for k in before if k != "cpu_rng" and after[k] != before[k]})
                + (" (and torch's CPU random state)" if after["cpu_rng"] != before["cpu_rng"] else ""))


@pytest.fixture(scope="module", autouse=True)
def exp07_process_state_module():
    with process_state():
        yield


@pytest.fixture(autouse=True)
def exp07_process_state_test():
    with process_state():
        yield
