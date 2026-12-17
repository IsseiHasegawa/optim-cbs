"""The measuring parts of exp05 TODO1 (todo/todo1.md holds every rule): the one-step critical batch size (CBS) of the
small MLP at frozen weights, and its three estimates.

Used as they are from reference/muon_onestep_reference.py: the model, the per-sample gradients (Checkpoint),
Newton-Schulz, kappa, the momentum weights, the best noise-free progress and the progress of one step.
Written here: the three seeds, the estimates with MuonH's own weights, the draws, the search for the two batches
around 90%, the shifts of the step-size range, the interpolation and the resampling.

search() takes the function that measures one batch from outside, so that the tests can give it made-up numbers.
Batches lie on a grid of half octaves, batch(k) = round(2^(k/2)): k = 14 is 128, k + 2 is twice the batch.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "reference"))
import muon_onestep_reference as ref  # noqa: E402

BLOCKS, N = ref.BLOCKS, ref.N
SEEDS, STEPS, BETAS = (0, 10, 20), (0, 5, 15, 40, 100, 300), (0.0, 0.8, 0.9, 0.95, 0.975)
FORMULAS = ("muonh", "muon", "euclidean")
METHODS = ("muonh", "muon")
HISTORY = 200
DRAW_BASE = 20261216                            # becomes 20261217 if a mistake in the code is found later (todo1.md)
LEVEL = 0.9
REL_STEPS = {"muon": (.7, .85, 1., 1.15, 1.35), "muonh": (.7, .85, 1., 1.2, 1.4)}
DRAWS, REDO_DRAWS = 192, 384
BOOT = 500
SHIFT = {"low": 0.7, "high": 1.35}
MAX_SHIFTS, MAX_OUTER = 3, 3
NOT_CROSSED_MAX = 0.025
HALF_WIDTH_MAX = 0.10
K_MIN, K_START, K_MAX = 2, 14, 28               # batches 2, 128 and 16,384
FINE = 400                                      # points of the cubic's grid, as in the reference's share_of_best
SPECTRUM_DRAWS = 8                              # draws per batch whose averaged gradient's singular values are kept


class Stopped(Exception):
    """A stop rule of todo1.md was met: stop and consult."""


# ------------------------------------------------------------------------------ data and checkpoints of one seed
def make_data(seed):
    """ref.make_data with the seed as an argument (data seed = seed + 1)."""
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(N, 64, generator=g)
    t1 = torch.randn(512, 64, generator=g) / 8 * 1.5
    t2 = torch.randn(512, 512, generator=g) / math.sqrt(512) * 1.5
    t3 = torch.randn(16, 512, generator=g) / math.sqrt(512) * 3.0
    y = (F.gelu(F.gelu(x @ t1.T) @ t2.T) @ t3.T).argmax(1)
    flip = torch.rand(N, generator=g) < 0.1
    y[flip] = torch.randint(16, (int(flip.sum()),), generator=g)
    return x, y


def train(seed, x, y, stops=STEPS):
    """ref.train with the seed as an argument (initial weights seed + 2, sampling seed + 3)."""
    g = torch.Generator().manual_seed(seed + 2)
    w = {"W1": torch.randn(256, 64, generator=g) / 8, "W2": torch.randn(256, 256, generator=g) / 16,
         "W3": torch.randn(16, 256, generator=g) / 16}
    w = {k: v.requires_grad_(True) for k, v in w.items()}
    opt = torch.optim.AdamW([w[b] for b in BLOCKS], lr=1e-3, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed + 3)

    def copy():
        return {k: v.detach().clone() for k, v in w.items()}
    out = {0: copy()}
    for s in range(1, max(stops) + 1):
        i = torch.randint(N, (128,), generator=g)
        opt.zero_grad()
        F.cross_entropy(ref.forward(w, x[i]), y[i]).backward()
        opt.step()
        if s in stops:
            out[s] = copy()
    return out


# ------------------------------------------------------------------------------ the three estimates
def estimates(ck):
    """todo1.md "推定値の式" without kappa: {"muonh", "muon", "euclidean"}. MuonH's weight is |W_l|_F / sqrt(r_l), not
    the c_l of the reference."""
    def root_trace(c):
        return float(torch.linalg.eigvalsh(c).clamp_min(0).sqrt().sum())

    def nuclear(m):
        return float(torch.linalg.svdvals(m).sum())
    noise, signal, var, sq = {"muonh": 0.0, "muon": 0.0}, {"muonh": 0.0, "muon": 0.0}, 0.0, 0.0
    for b in BLOCKS:
        d, a, g, w = ck._de[b], ck._ac[b], ck.grad64[b], ck.w[b].double()
        left = (d * (a ** 2).sum(1, keepdim=True)).T @ d / N - g @ g.T
        right = (a * (d ** 2).sum(1, keepdim=True)).T @ a / N - g.T @ g
        nu = min(root_trace(left), root_trace(right))
        what = w / w.norm()
        c = math.sqrt(max(1, g.shape[0] / g.shape[1]))
        wl = float(w.norm()) / math.sqrt(min(g.shape))
        noise["muon"] += c * nu
        signal["muon"] += c * nuclear(g)
        noise["muonh"] += wl * nu
        signal["muonh"] += wl * (nuclear(g) - abs(float((what * g).sum())) * nuclear(what))
        var += float(torch.trace(left))
        sq += float((g ** 2).sum())
    if signal["muonh"] <= 0:                    # squaring would hide it; the formula is then infinite (muonh.tex)
        raise Stopped(f"the signal of the MuonH formula is not positive: {signal['muonh']}")
    return {"muonh": (noise["muonh"] / signal["muonh"]) ** 2, "muon": (noise["muon"] / signal["muon"]) ** 2,
            "euclidean": var / sq}


def spectrum(matrices):
    """Singular values of each matrix divided by its Frobenius norm: what Newton-Schulz is given."""
    return {b: (torch.linalg.svdvals(matrices[b]) / matrices[b].norm()).cpu().numpy() for b in BLOCKS}


# ------------------------------------------------------------------------------ the draws
def seed64(*key):
    """One 64-bit number from a list of integers (numpy's SeedSequence)."""
    return int(np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0])


def draw_seed(seed, step, beta, batch, retry):
    """todo1.md "測り方" 4. The method is not part of it: Muon and MuonH get the same draws."""
    return seed64(DRAW_BASE, seed, step, round(beta * 1000), batch, retry)


def averaged_gradient(ck, beta, history, batch, gen, dtype=torch.float32):
    """Momentum-averaged gradient of `history` independent batches (with replacement), all at these weights. In single
    precision it is the reference's averaged_gradient; double precision is for the test against the optimizer."""
    q = ref.momentum_weights(beta, history)
    return grouped_sum(ck, torch.randint(N, (len(q), batch), generator=gen), q, dtype)


def grouped_sum(ck, idx, q, dtype):
    batch = idx.shape[1]
    de, ac = (ck._de, ck._ac) if dtype == torch.float64 else (ck.de, ck.ac)
    c = torch.zeros(N, dtype=dtype).index_add_(0, idx.reshape(-1),
                                               torch.from_numpy(np.repeat(q / batch, batch)).to(dtype))
    return {b: (de[b] * c[:, None]).T @ ac[b] for b in BLOCKS}


def optimizer_gradient(ck, beta, idx):
    """The same average as Muon's optimizer makes it, batch after batch in double precision (muon_update's momentum
    buffer and Nesterov combination, the oldest batch first), divided by the sum of its weights."""
    from muon import muon_update
    out = {}
    for b in BLOCKS:
        buf = torch.zeros_like(ck.grad64[b])
        for i in reversed(range(len(idx))):     # idx[0] is the current batch
            g = ck._de[b][idx[i]].T @ ck._ac[b][idx[i]] / idx.shape[1]
            muon_update(g, buf, beta=beta, ns_steps=0, nesterov=True)  # leaves the combined gradient in g
        out[b] = g / (1 - beta ** (len(idx) + 1))
    return out


def weights_after_step(ck, u, eta, method):
    """The weights one step leads to, taken from the reference's progress() where it hands them to loss()."""
    seen = []
    ck.loss = lambda w: (seen.append(w), 0.0)[1]
    try:
        ck.progress(u, eta, method)
    finally:
        del ck.loss
    return seen[-1]


def one_draw(ck, method, beta, history, batch, rel, eta_inf, gen):
    """(progress at each step size, averaged gradient) of one draw of the past gradients and the current batch."""
    m = averaged_gradient(ck, beta, history, batch, gen)
    u = ref.newton_schulz(m)
    return [ck.progress(u, eta_inf * k, method) for k in rel], m


def boot_rng(seed, step, beta, method):
    """The resampling's random numbers of one condition, as a function of (batch, retry): independent between
    conditions, batches and repeats."""
    def of(batch, retry):
        return np.random.default_rng(np.random.SeedSequence(
            [DRAW_BASE, seed, step, round(beta * 1000), batch, retry, 1 + METHODS.index(method), BOOT]))
    return of


class Meter:
    """Measures one condition (seed, step, beta, method) of a checkpoint."""

    def __init__(self, ck, seed, step, beta, method, history=HISTORY):
        self.ck, self.seed, self.step, self.beta, self.method, self.history = ck, seed, step, beta, method, history
        self.eta_inf, self.best = ck.noise_free(method)
        u = ref.newton_schulz({b: ck.grad64[b].float() for b in BLOCKS})
        direct = ck.progress(u, self.eta_inf, method)
        if not (math.isfinite(self.eta_inf) and math.isfinite(self.best) and self.best > 0 and self.eta_inf > 0):
            raise Stopped(f"the best noise-free progress is not a positive number: step size {self.eta_inf}, "
                          f"progress {self.best}")
        if abs(direct / self.best - 1) > 0.01:  # the 100% is read from a parabola; it must be what the step gives
            raise Stopped(f"the best noise-free progress {self.best:.6g} is not what its step size {self.eta_inf:.4g} "
                          f"gives ({direct:.6g})")

    def __call__(self, batch, rel, draws, retry):
        """(progress[draw, step size], normalised singular values of the first averaged gradients)"""
        gen = torch.Generator().manual_seed(draw_seed(self.seed, self.step, self.beta, batch, retry))
        raw, spectra = np.zeros((draws, len(rel))), {b: [] for b in BLOCKS}
        for d in range(draws):
            raw[d], m = one_draw(self.ck, self.method, self.beta, self.history, batch, rel, self.eta_inf, gen)
            if d < SPECTRUM_DRAWS:
                for b, v in spectrum(m).items():
                    spectra[b].append(v)
        return raw, {b: np.array(v, dtype=np.float32) for b, v in spectra.items()}


# ------------------------------------------------------------------------------ from progress to a batch size
def batch_at(k):
    return round(2 ** (k / 2))


def cubic(rel):
    """(fine grid, matrix): matrix @ progress = the least-squares cubic on the fine grid."""
    k = np.asarray(rel, dtype=float)
    fine, mid, half = np.linspace(k[0], k[-1], FINE), (k[0] + k[-1]) / 2, (k[-1] - k[0]) / 2
    return fine, np.vander((fine - mid) / half, 4) @ np.linalg.pinv(np.vander((k - mid) / half, 4))


def point_share(raw, rel, best):
    """(share of the best progress, the two chosen step sizes, the ends they lie on). The step size is chosen on the
    even draws and read on the odd ones, then the other way round (the reference's share_of_best)."""
    fine, m = cubic(rel)
    even, odd = m @ raw[0::2].mean(0), m @ raw[1::2].mean(0)
    picks = [int(even.argmax()), int(odd.argmax())]
    share = float((odd[picks[0]] + even[picks[1]]) / 2 / best)
    ends = {"low" if p == 0 else "high" for p in picks if p in (0, FINE - 1)}
    return share, [float(fine[p]) for p in picks], ends


def boot_share(raw, rel, best, rng, boot=BOOT):
    """The share in `boot` resamples: each half is resampled within itself and the step size is chosen again."""
    _, m = cubic(rel)
    half = len(raw) // 2
    even = raw[0::2][rng.integers(0, half, (boot, half))].mean(1) @ m.T
    odd = raw[1::2][rng.integers(0, half, (boot, half))].mean(1) @ m.T
    rows = np.arange(boot)
    return (odd[rows, even.argmax(1)] + even[rows, odd.argmax(1)]) / 2 / best


def crossing(batches, shares, level=LEVEL):
    """The batch at which the share first reaches `level` from below, by a straight line in log batch; shares may have
    one row per resample. 0 if the smallest batch is already there, infinity if no batch is."""
    s, lb = np.atleast_2d(np.asarray(shares, dtype=float)), np.log(np.asarray(batches, dtype=float))
    out = np.full(len(s), np.inf)
    for j, row in enumerate(s):
        i = int((row >= level).argmax())
        if row[0] >= level:
            out[j] = 0.0
        elif row[i] >= level:
            out[j] = math.exp(lb[i - 1] + (level - row[i - 1]) / (row[i] - row[i - 1]) * (lb[i] - lb[i - 1]))
    return out if np.ndim(shares) > 1 else float(out[0])


def percentile(values, q):
    """numpy's linear percentile, without the difference of two infinities."""
    v = np.sort(np.asarray(values, dtype=float))
    pos = q / 100 * (len(v) - 1)
    i = math.floor(pos)
    if pos == i or v[i] == v[i + 1]:
        return float(v[i])
    return float(v[i] + (v[i + 1] - v[i]) * (pos - i))


def interval(values):
    return percentile(values, 2.5), percentile(values, 97.5)


def half_width(ci):
    """exp((ln upper - ln lower) / 2) - 1 (todo1.md "測り方" 7); infinite if an end is 0 or infinite."""
    lo, hi = ci
    return math.exp((math.log(hi) - math.log(lo)) / 2) - 1 if 0 < lo and hi < math.inf else math.inf


# ------------------------------------------------------------------------------ the search of one condition
class Search:
    """todo1.md "測り方" 2, 5 to 7 and the details 2 to 4 for one condition.

    measure(batch, rel, draws, retry) -> (progress[draw, step size], extra arrays); best is the noise-free progress,
    rel0 the five step sizes relative to its step size, boot_rng(batch, retry) the resampling's random numbers.
    attempts holds every measurement in order; the last one of a batch is the one that counts.
    """

    def __init__(self, measure, best, rel0, boot_rng):
        self.measure, self.best, self.rel0, self.boot_rng = measure, best, tuple(rel0), boot_rng
        self.attempts, self.outer, self.bad = [], 0, None

    # ---- measurements
    def last(self, k):
        return next(a for a in reversed(self.attempts) if a["k"] == k)

    def ks(self):
        return sorted({a["k"] for a in self.attempts})

    def add(self, k, draws, reason, rel=None):
        if not K_MIN <= k <= K_MAX:
            raise Stopped(f"90% is not crossed inside the range of batches {batch_at(K_MIN)} to {batch_at(K_MAX)} "
                          f"(asked for batch {batch_at(k)}, {reason})")
        old = [a for a in self.attempts if a["k"] == k]
        rel = tuple(rel or (old[-1]["rel"] if old else self.rel0))
        t0 = time.time()
        raw, extra = self.measure(batch_at(k), rel, draws, len(old))
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (draws, len(rel)):
            raise ValueError(f"progress of shape {raw.shape}, expected {(draws, len(rel))}")
        if not np.isfinite(raw).all():
            self.bad = dict(raw=raw, batch=batch_at(k), retry=len(old))
            raise Stopped(f"the progress at batch {batch_at(k)} is NaN or infinite")
        self.attempts.append(self.read(dict(k=k, batch=batch_at(k), retry=len(old), draws=draws, rel=rel, reason=reason,
                                            seconds=time.time() - t0, raw=raw, extra=extra)))

    def read(self, a):
        """The numbers of one measurement that the search uses."""
        a["share"], a["picks"], a["ends"] = point_share(a["raw"], a["rel"], self.best)
        a["boot"] = boot_share(a["raw"], a["rel"], self.best, self.boot_rng(a["batch"], a["retry"]))
        if not (math.isfinite(a["share"]) and np.isfinite(a["boot"]).all()):
            raise Stopped(f"the share of the best progress at batch {a['batch']} is NaN or infinite")
        return a

    # ---- the rules
    def settle(self, draws):
        """Measures until 90% is crossed between two neighbours at most sqrt(2) apart, whose step sizes lie inside their
        range, and at most 2.5% of the resamples do not cross."""
        while True:
            ks = self.ks()
            s = [self.last(k)["share"] for k in ks]
            if s[0] >= LEVEL:
                self.add(max(ks[0] - 2, K_MIN) if ks[0] > K_MIN else K_MIN - 2, draws, "half")
                continue
            if max(s) < LEVEL:
                self.add(min(ks[-1] + 2, K_MAX) if ks[-1] < K_MAX else K_MAX + 2, draws, "double")
                continue
            i = next(j for j, v in enumerate(s) if v >= LEVEL)
            lo, hi = ks[i - 1], ks[i]
            if hi - lo > 1:
                self.add(lo + 1, draws, "between")
                continue
            at_end = [k for k in (lo, hi) if self.last(k)["ends"]]
            if at_end:
                self.shift(at_end[0], draws)
                continue
            boot = self.resamples()
            below, above = int((boot == 0).sum()), int(np.isinf(boot).sum())
            if (below + above) / len(boot) > NOT_CROSSED_MAX:
                if self.outer == MAX_OUTER:
                    raise Stopped(f"{below + above} of {len(boot)} resamples do not cross 90% after {MAX_OUTER} outer "
                                  f"points (batches {[batch_at(k) for k in ks]})")
                self.add(ks[-1] + 1 if above >= below else ks[0] - 1, draws, "outer")
                self.outer += 1
                continue
            return

    def shift(self, k, draws):
        a = self.last(k)
        if len(a["ends"]) > 1:
            raise Stopped(f"batch {a['batch']}: the two halves choose opposite ends of the step-size range")
        if sum(x["k"] == k and x["reason"].startswith("range") for x in self.attempts) == MAX_SHIFTS:
            raise Stopped(f"batch {a['batch']}: the step size is at an end of its range after {MAX_SHIFTS} shifts")
        end = next(iter(a["ends"]))
        self.add(k, draws, f"range {end}", [r * SHIFT[end] for r in a["rel"]])

    def run(self, draws=DRAWS):
        if not self.attempts:
            self.add(K_START, draws, "start")
        self.settle(draws)
        return self.result()

    def redo(self):
        """Criterion 8: every batch of the condition once more with 384 draws."""
        for k in self.ks():
            self.add(k, REDO_DRAWS, "384 draws")
        self.settle(REDO_DRAWS)
        return self.result()

    # ---- the result
    def resamples(self):
        ks = self.ks()
        return crossing([batch_at(k) for k in ks], np.array([self.last(k)["boot"] for k in ks]).T)

    def result(self):
        ks = self.ks()
        last = [self.last(k) for k in ks]
        batches, shares, boot = [a["batch"] for a in last], [a["share"] for a in last], self.resamples()
        measured = crossing(batches, shares)
        i = next(j for j, v in enumerate(shares) if v >= LEVEL)
        ci = interval(boot)
        return dict(measured=measured, ci=list(ci), half_width=half_width(ci), batches=batches, shares=shares,
                    draws=[a["draws"] for a in last], between=batches[i - 1:i + 1],
                    picks={str(a["batch"]): a["picks"] for a in last[i - 1:i + 1]},
                    inside=not (last[i - 1]["ends"] or last[i]["ends"]),
                    resamples_below=int((boot == 0).sum()), resamples_above=int(np.isinf(boot).sum()),
                    outer_points=self.outer, redone=any(a["reason"] == "384 draws" for a in self.attempts),
                    repeats=[dict(batch=a["batch"], retry=a["retry"], reason=a["reason"], draws=a["draws"])
                             for a in self.attempts if a["retry"] > 0]), boot

    # ---- keeping and reading back
    def arrays(self):
        """Everything measured, for one npz file."""
        out = dict(best=np.array(self.best), rel0=np.array(self.rel0), outer=np.array(self.outer),
                   k=np.array([a["k"] for a in self.attempts]), retry=np.array([a["retry"] for a in self.attempts]),
                   reason=np.array([a["reason"] for a in self.attempts]),
                   seconds=np.array([a["seconds"] for a in self.attempts]))
        for i, a in enumerate(self.attempts):
            out[f"raw{i}"], out[f"rel{i}"] = a["raw"], np.array(a["rel"])
            for name, v in (a["extra"] or {}).items():
                out[f"spectrum{i}_{name}"] = v
        if self.bad:
            out.update({f"bad_{name}": np.array(v) for name, v in self.bad.items()})
        return out

    @classmethod
    def load(cls, z, measure, boot_rng):
        """The search as it stood, from arrays(); shares and resamples are computed again from the raw progress."""
        self = cls(measure, float(z["best"]), [float(r) for r in z["rel0"]], boot_rng)
        for i, k in enumerate(z["k"]):
            raw = z[f"raw{i}"]
            extra = {b: z[f"spectrum{i}_{b}"] for b in BLOCKS if f"spectrum{i}_{b}" in z}
            self.attempts.append(self.read(dict(
                k=int(k), batch=batch_at(int(k)), retry=int(z["retry"][i]), draws=len(raw),
                rel=tuple(float(r) for r in z[f"rel{i}"]), reason=str(z["reason"][i]),
                seconds=float(z["seconds"][i]), raw=raw, extra=extra)))
        self.outer = int(z["outer"])
        return self
