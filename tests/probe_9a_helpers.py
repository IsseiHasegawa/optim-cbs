"""Shared pieces of the spec 9-1 tests (not a test module): the modules, a train.bin with the real pool positions, a tiny
model, and checkpoints written by train.py itself."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp02_probe"
sys.path.insert(0, str(EXP))
import probe_core as C  # noqa: E402
import probe_9a as P  # noqa: E402
import probe_9a_runs as RUNS  # noqa: E402
import probe_9a_analysis as AN  # noqa: E402

T = C.T
SEQ_LEN = 16
N_SEQ = 6_835_938  # F11: the real number of sequences, so that the pool sits at its real positions (P_END and on)
TINY = ["--n-layer", "4", "--d-model", "16", "--n-head", "2", "--d-ff", "32", "--vocab", "64", "--seq-len",
        str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
METHODS = ("adamw", "soap", "muon", "klsoap")
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME", "SLURM_JOB_NAME")
B_RUN, MICRO = 8, 4  # the tiny runs: two micro-batches per update, as the R1 runs (64, 32)
S_TARGET, WARMUP, DECAY_FRAC, FINAL = 20, 4, "0.25", "0.1"  # S = 20, K = 5: warmup 1-4, decay 16-20
U = dict(warmup=2, constant=10, decay=16)  # checkpoints; u = 10 is a refresh step for SOAP and KL-SOAP (F9)
MAX_STEPS = 18
CLIP = "0.05"  # fires at these checkpoints


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_data(path, n_seq=N_SEQ, sparse=False):
    """train.bin of n_seq sequences of 16 tokens (random, below 64), dev.bin, manifest.json. sparse: a file of zeros
    of the right size, never written (for the checks that read only the size)."""
    path.mkdir(parents=True, exist_ok=True)
    n_tok = n_seq * SEQ_LEN + 1
    if sparse:
        with open(path / "train.bin", "wb") as f:
            f.truncate(2 * n_tok)
    else:
        np.random.default_rng(0).integers(0, 64, n_tok, dtype=np.uint16).tofile(path / "train.bin")
    np.random.default_rng(1).integers(0, 64, 40 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def tiny_params():
    return sum(p.numel() for p in T.GPT(64, 16, 4, 2, 32, SEQ_LEN).parameters())


def ot_for(s_target=S_TARGET, b=B_RUN):
    """--horizon-ot giving S = s_target updates for the tiny model (train.horizon_steps)."""
    n = tiny_params()
    for digits in range(4, 12):
        ot = f"{s_target * b * SEQ_LEN / (20 * n):.{digits}g}"
        if T.horizon_steps(n, b, SEQ_LEN, float(ot), float(DECAY_FRAC))[0] == s_target:
            return ot
    raise AssertionError("no OT gives S")


def env():
    e = {k: v for k, v in os.environ.items() if k not in SLURM_VARS and not k.startswith(("TORCH", "CUBLAS"))}
    e["TORCH_COMPILE_DISABLE"] = "1"  # eager kl_opt.py in the train.py subprocesses (it cannot compile on this Mac)
    return e


def train(data, out, method, tag, *extra, deterministic=False, clip=None, resume=None, max_steps=MAX_STEPS,
          save_every=2, cwd=None):
    """One train.py run (role test) as a subprocess; returns its run directory."""
    argv = [sys.executable, str(REPO / "scripts" / "train.py"), "--experiment", "exp02", "--wandb-group", "exp02-t",
            "--role", "test", "--seed", "7", "--seed-role", "test", "--horizon-ot", ot_for(), "--est-gpu-hours",
            "0.01", "--cap-gpu-hours", "1", "--global-batch", str(B_RUN), "--micro-batch", str(MICRO), "--lr",
            "1e-2", "--eval-seqs", "8", "--warmup-steps", str(WARMUP), "--decay-frac", DECAY_FRAC, "--final-lr-frac",
            FINAL, "--data-dir", str(data), "--ledger-dir", str(out / "ledger"), "--ckpt-dir", str(out / "ckpt"),
            "--no-wandb", "--no-data-in-memory", "--max-steps", str(max_steps), "--save-every", str(save_every),
            "--optimizer", method, "--run-tag", tag, *TINY, *extra]
    if deterministic:
        argv.append("--deterministic")
    if clip is not None:
        argv += ["--clip-norm", clip]
    if resume is not None:
        argv += ["--resume", str(resume), "--save-final"]
    e = env()
    if deterministic:
        e["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    res = subprocess.run(argv, capture_output=True, text=True, env=e, cwd=cwd or out)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    rid = json.loads(res.stdout[res.stdout.index("{\n"):])["run_id"]
    return out / "ckpt" / rid


def ckpt(run_dir, u):
    return run_dir / f"step_{u:07d}.pt"


class PoolStream:
    """A TokenStream of the test data that records every sequence id it reads."""

    def __init__(self, data, seed=7, in_memory=False):
        self.s = T.TokenStream(data / "train.bin", SEQ_LEN, seed, in_memory=in_memory)
        self.order, self.n_seq, self.read = self.s.order, self.s.n_seq, []

    def gather(self, idx):
        self.read.extend(int(i) for i in idx)
        return self.s.gather(idx)


_CACHE = {}


def shared(factory, key, make):
    """One value per test session for every test module (the helpers module is imported once)."""
    if key not in _CACHE:
        _CACHE[key] = make(factory.mktemp(key))
    return _CACHE[key]


def make_runs(data, out):
    """{(method, kind): run directory}: kind nd (the run's mode), clip (clipping fires), det (--deterministic; AdamW and
    KL-SOAP). Each saves every 2 updates up to 18."""
    runs = {}
    for m in METHODS:
        runs[(m, "nd")] = train(data, out, m, "nd")
        runs[(m, "clip")] = train(data, out, m, "clip", clip=CLIP)
    for m in ("adamw", "klsoap"):
        runs[(m, "det")] = train(data, out, m, "det", deterministic=True)
    return runs


# the fields that probe_9a_analysis.py --costs-only must not write (spec 9-1 sec. 16 J4)
FORBIDDEN = {"analysis", "curves", "D", "D_ref", "D_half", "R", "se_R", "se_R_diff", "B90_bracket", "outcome",
             "residual_noise", "ratio_ref_half", "se_ratio_ref_half", "reference_stable", "D_q", "R_q", "quadratic",
             "by_kind", "split_product", "plain_square", "e", "a", "uhu_negative", "D_inf_extrapolated", "B_n",
             "c_hat", "c_index", "below_noise_floor", "figures", "mean_se", "small_E_mean_se", "value", "D_act",
             "D_M_act", "D_inf"}
CLASSES = {"dinf_not_positive", "zero_signal", "reference_unstable", "non_monotone", "all_above", "all_below",
           "crossing", "above_then_below"}
# the plain values that --costs-only writes only as <name>_over_dinf, and bf16 - fp32 over all probes (sec. 17 K1)
UNDIVIDED = {"sd_between_probes", "se_at_64", "se_at_128", "se", "mean", "sd", "se_over_E", "paired_se_over_E_median",
             "bf16_minus_fp32_all_probes"}


def walk(obj, keys, strings):
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            walk(v, keys, strings)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, keys, strings)
    elif isinstance(obj, str):
        strings.add(obj)
    return keys, strings


def undivided_in(obj, path=()):
    """The path of every plain-value field (UNDIVIDED) in obj. The section se_over_E of a checkpoint's costs (README
    rule 2, a dict of cells by target and precision) is a name, not a value; big_E's se_over_E is a value."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            section = k == "se_over_E" and isinstance(v, dict) and path[-1:] in ((), ("costs",))
            if k in UNDIVIDED and not section:
                found.append(".".join(map(str, path + (k,))))
            found += undivided_in(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += undivided_in(v, path + (i,))
    return found


def forbidden_in(obj):
    """Every forbidden key (sec. 16 J4) found anywhere in obj, every outcome class among its strings, and the path of
    every plain-value field (sec. 17 K1)."""
    keys, strings = walk(obj, set(), set())
    return (sorted(k for k in keys if k in FORBIDDEN or k.startswith("agreement")) + sorted(strings & CLASSES)
            + undivided_in(obj))


def numbers(obj):
    """Every numeric leaf of obj (booleans are not numbers here)."""
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in numbers(v)]
    return [float(obj)] if isinstance(obj, (int, float)) and not isinstance(obj, bool) else []


def giving(values, targets, rel=1e-9):
    """Every leaf within rel of a target d, and every ordered pair of distinct leaves (a, b) with a / b within rel of d
    (so b / a is looked at too); zeros are left out (sec. 17 K1: no two values of --costs-only give D-infinity)."""
    v = np.array(sorted({x for x in values if x != 0 and np.isfinite(x)}))
    hits = []
    for d in targets:
        hits += [(float(x), None, d) for x in v if abs(x - d) <= rel * abs(d)]
        for i in range(0, len(v), 256):
            close = np.abs(v[i:i + 256, None] / v[None, :] - d) <= rel * abs(d)
            hits += [(float(v[i + a]), float(v[b]), d) for a, b in zip(*np.nonzero(close)) if i + a != b]
    return hits


def forbidden_on_screen(captured):
    """The forbidden quantities named anywhere in the printed text (stdout and stderr)."""
    text = captured.out + captured.err
    return sorted(w for w in CLASSES | {"D_act", "D^M", "R(B)", "B90", "D_q", "R_q", "D(B_ref)", "agreement", "curves"}
                  if w in text)
