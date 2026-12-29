"""exp07 TODO7 (Figure D; todo/todo7.md, approved 2026-12-27; the part 20a request of 2026-12-29, sec. 3.1 to 3.4): the
rules a piece's computation uses, and nothing that decides. Part 21a's measurement process reads this file, so it is
kept apart from the decisions (todo7_rules), the records and the planner (todo7_records), and it loads no other file
of Figure D.

  - The arms (sec. 3.1): beta0, beta0.5, beta0.8, beta0.9, beta0.95, beta0.98, beta0.99 (Nesterov momentum with K
    delayed batches, K the least with kappa_{beta,K} / kappa_{beta,inf} <= 1.05) and control (31 equal weights).
    kappa is figb_estimate.kappa_nes(beta, K) (1 for beta 0, 1/31 for control).
  - state_weights (sec. 3.2): the weights of the delayed batch gradients, lag 0 the newest.
  - batch_indices (sec. 3.3): numpy.random.default_rng([9100, q, s, b, h]) draws integers(0, 8192, size=b) for lag
    0, 1, ...; the rows of the first K lags do not depend on n_lags. The trial and the grid version are not seeds.
  - resample_indices (sec. 3.3): numpy.random.default_rng([9200, q, b, r]) draws, in this order and with
    replacement, the 96-history choose half (1..48, 48 of them), its read half (49..96, 48), the 48-history choose
    half (1..24, 24), its read half (49..72, 24) and version (ii)'s 16 (1..16, 16).
  - kurtosis_directions (sec. 3.3): numpy.random.default_rng(9300) draws standard_normal(shape) for each matrix in
    figb_estimate.expected_muonh()'s order; all of them are divided by the Frobenius norm of the 48 together.
  - microbatches (sec. 3.4): floor(b / 64) microbatches of 64, then b mod 64 in powers of two, largest first; the
    drawn sequences are cut from the front in this order.

Invalid arguments raise ValueError (they are a caller's error, not a stop of the measurement).
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _load("figb_estimate", "exp07_figb_estimate")

N_POP = 8192  # the population: the 8,192 probe sequences (figb_probe.PROBE_N)
SEQ_TOKENS = 1024
B_MAX = 32768  # the largest batch of a point, in sequences
MB = 64  # the microbatch of the gradients and of the population's forward pass
SEED_BATCH, SEED_RESAMPLE, SEED_KURTOSIS = 9100, 9200, 9300
STAGES = {1: "one-sequence gradients", 2: "version (ii)'s search", 3: "version (i)'s search",
          4: "the main measurement"}
POINTS = {1: "P1", 2: "P2"}  # q

# sec. 3.1: (name, beta, K); control's beta is None (31 equal weights)
_ARMS = (("beta0", 0.0, 1), ("beta0.5", 0.5, 5), ("beta0.8", 0.8, 16), ("beta0.9", 0.9, 35),
         ("beta0.95", 0.95, 72), ("beta0.98", 0.98, 183), ("beta0.99", 0.99, 369), ("control", None, 31))
ARMS = tuple(a for a, _, _ in _ARMS)
BETA = {a: beta for a, beta, _ in _ARMS}
K_OF = {a: K for a, _, K in _ARMS}


def kappa_of(arm):
    """kappa_{beta,K}: 1 for beta 0, 1/31 for control, figb_estimate.kappa_nes otherwise."""
    if arm not in BETA:
        raise ValueError(f"unknown arm {arm}")
    if arm == "control":
        return 1.0 / K_OF[arm]
    if BETA[arm] == 0.0:
        return 1.0
    return FE.kappa_nes(BETA[arm], K_OF[arm])


KAPPA = {a: kappa_of(a) for a in ARMS}


def arm_table():
    """The arms as rows (name, beta, K, kappa), in sec. 3.1's order."""
    return [dict(arm=a, beta=BETA[a], K=K_OF[a], kappa=KAPPA[a]) for a in ARMS]


# ----------------------------------------------------------------------------- sec. 3.2: the state's weights

def state_weights(arm):
    """The weights w_k of the delayed batch gradients (k the lag, 0 the newest), float64 of length K: Nesterov's
    w_0 = 1 - beta^2, w_k = (1 - beta) beta^(k + 1); [1] for beta 0; 31 times 1/31 for control."""
    if arm not in K_OF:
        raise ValueError(f"unknown arm {arm}")
    K = K_OF[arm]
    if arm == "control":
        return np.full(K, 1.0 / K, dtype=np.float64)
    beta = BETA[arm]
    if beta == 0.0:
        return np.ones(1, dtype=np.float64)
    w = np.empty(K, dtype=np.float64)
    w[0] = 1.0 - beta * beta
    for k in range(1, K):
        w[k] = (1.0 - beta) * beta ** (k + 1)
    return w


# ----------------------------------------------------------------------------- sec. 3.3: the random numbers

def _positive_int(x, what):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{what} must be a positive integer")
    return int(x)


def batch_indices(q, s, b, h, n_lags):
    """The probe rows (0..8191) of history h at batch b, stage s, point q: an int64 array of shape (n_lags, b), row k
    the lag-k batch."""
    q, s, b, h, n_lags = (_positive_int(x, w) for x, w in ((q, "q"), (s, "s"), (b, "b"), (h, "h"),
                                                            (n_lags, "n_lags")))
    if q not in POINTS or s not in STAGES:
        raise ValueError("q must be 1 or 2 and s one of 1 to 4")
    rng = np.random.default_rng([SEED_BATCH, q, s, b, h])
    out = np.empty((n_lags, b), dtype=np.int64)
    for k in range(n_lags):
        out[k] = rng.integers(0, N_POP, size=b)
    return out


RESAMPLE_PARTS = (("choose96", 1, 49, 48), ("read96", 49, 97, 48), ("choose48", 1, 25, 24), ("read48", 49, 73, 24),
                  ("v2_16", 1, 17, 16))  # (name, low, high (exclusive), size), drawn in this order


def resample_indices(q, b, r):
    """Resample r (1..2000) at batch b of point q: the history numbers of RESAMPLE_PARTS (int64 arrays)."""
    q, b, r = (_positive_int(x, w) for x, w in ((q, "q"), (b, "b"), (r, "r")))
    rng = np.random.default_rng([SEED_RESAMPLE, q, b, r])
    return {name: rng.integers(lo, hi, size=n) for name, lo, hi, n in RESAMPLE_PARTS}


def kurtosis_directions(shapes=None):
    """The fixed random direction: {name: float64 array}, drawn matrix by matrix in the order of shapes (a list of
    (name, shape); figb_estimate.expected_muonh() when None) and divided by the Frobenius norm of all of them
    together (the square root of the sum of every element's square)."""
    shapes = FE.expected_muonh() if shapes is None else list(shapes)
    rng = np.random.default_rng(SEED_KURTOSIS)
    out = {}
    for name, shape in shapes:
        out[name] = rng.standard_normal(tuple(shape))
    total = math.sqrt(sum(float(np.square(x).sum()) for x in out.values()))
    for name in out:
        out[name] /= total
    return out


# ----------------------------------------------------------------------------- sec. 3.4: the microbatches

def microbatches(b):
    """The microbatch sizes of a batch of b sequences, in the order the drawn sequences are cut: [64] * (b // 64),
    then b % 64 as powers of two, largest first (37 -> [32, 4, 1]; 0 -> [])."""
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 0:
        raise ValueError("b must be a non-negative integer")
    b = int(b)
    out = [MB] * (b // MB)
    rest = b % MB
    size = MB // 2
    while rest:
        if rest >= size:
            out.append(size)
            rest -= size
        size //= 2
    return out
