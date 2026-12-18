"""exp05 TODO2: reference of the new way of measuring the one-step critical batch size (CBS); the rules are in todo2.md.

The one-step CBS is the batch at which one MuonH step at frozen weights reaches 90% of the best noise-free progress. The
way of TODO1 needs the true gradient, the loss on all data and 200 past batches for every draw. This one uses only what
is also at hand on a language model: gradients and losses of samples.

One set = a small complete measurement that gives one value of the CBS:
  1. 64 chunk gradients of c points each. Their mean stands in for the true gradient, their differences for the noise.
     The mean still holds noise of its own, 1/64 of one chunk's (about a tenth of the noise at the 90% batch).
  2. A draw = mean +- s x (random mixture of the differences), s^2 = c kappa / B - 1/64: with the noise that the mean
     holds, the noise of batch B. Always a pair of opposite signs, 16 pairs, the same mixtures for every batch B.
  3. The loss change is read on 4,096 other points; its first-order part is taken from the chunk mean of the set before.
  4. The 100%: the best progress along the chunk mean, raised by what it loses when its own noise is added once more.
  5. The batch at which the progress crosses 90% of the 100%.
Set 0 only finds the place; its value is dropped. 12 sets give the spread s of ln CBS, then n = max(12, ceil((t s /
ln 1.1)^2)) sets are made in all, at most 80 (Stein 1945). CBS = geometric mean, 95% interval = +- t s / sqrt(n) in ln.

Works on any 3-layer GELU net without biases: weights w = [W1, W2, W3], data x, labels y (classes).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

CHUNKS, PAIRS, EVAL, RATIO = 64, 16, 4096, 10
FIRST, MOST, TARGET, LEVEL = 12, 80, math.log(1.1), .9
T975 = 2.2009851600916                           # Student's t, 97.5%, FIRST - 1 = 11 degrees of freedom
T14, T13 = 2.1447866879169, 2.1603686564611      # the same for the 15 conditions (criteria 2 and 4)
GROWTH = 6.2                                     # growth of the estimate on the Track 3 model, steps 407 to 2438
REL = (.7, .85, 1., 1.2, 1.4)                    # step sizes, relative to the best one of the chunk mean
SHIFT, MAX_SHIFTS = {"low": .7, "high": 1.35}, 3
REACH = (-8, 6)                                  # half octaves around the middle batch B0 that a set may measure
FINE = 400


class Stopped(Exception):
    """A stop rule of todo2.md was met."""


def kappa(beta=.95, past=200):
    """Sum of squared weights that Nesterov momentum gives to `past` independent batches, weights scaled to sum 1."""
    buf, w = np.zeros(past), np.zeros(past)
    for t in range(past):
        g = np.zeros(past)
        g[t] = 1
        buf = beta * buf + (1 - beta) * g
        w = beta * buf + (1 - beta) * g
    w /= w.sum()
    return float((w ** 2).sum())


def batch_at(k):
    return round(2 ** (k / 2))


def grid_of(batch):
    return round(2 * math.log2(batch))


def chunk_size(k, kap):
    """Points per chunk: the 64 chunks together hold RATIO x batch / kappa points."""
    return math.ceil(RATIO * batch_at(k) / kap / CHUNKS)


def cubic(rel):
    k = np.asarray(rel, dtype=float)
    fine, mid, half = np.linspace(k[0], k[-1], FINE), (k[0] + k[-1]) / 2, (k[-1] - k[0]) / 2
    return np.vander((fine - mid) / half, 4) @ np.linalg.pinv(np.vander((k - mid) / half, 4))


class Problem:
    def __init__(self, w, x, y):
        self.w, self.x, self.y, self.n = [v.detach() for v in w], x, y, len(x)

    @staticmethod
    def net(w, x):
        return F.linear(F.gelu(F.linear(F.gelu(F.linear(x, w[0])), w[1])), w[2])

    def grad(self, idx):
        """Mean gradient of the points idx (repeats allowed)."""
        w = [v.clone().requires_grad_(True) for v in self.w]
        return torch.autograd.grad(F.cross_entropy(self.net(w, self.x[idx]), self.y[idx]), w)

    def sample(self, n, gen):
        return torch.randint(self.n, (n,), generator=gen)


def direction(m, steps=5):
    """Newton-Schulz as in Muon, on the wide side."""
    m = m / m.norm()
    t = m.shape[0] > m.shape[1]
    m = m.T if t else m
    for _ in range(steps):
        s = m @ m.T
        m = 3.4445 * m - 4.7750 * s @ m + 2.0315 * s @ (s @ m)
    return m.T if t else m


def muonh_step(w, u, eta):
    """Every matrix moves by eta times its norm along the unit direction, then back to its norm."""
    out = []
    for v, d in zip(w, u):
        q = v - eta * v.norm() * d / d.norm()
        out.append(q * v.norm() / q.norm())
    return out


class Progress:
    """Loss decrease of a step on EVAL points of its own. The loss change on those points is split in its first-order
    part, -<their gradient, step>, and the rest. Only the rest is kept; the first-order part is taken from `far`, the
    mean gradient of many other points."""

    def __init__(self, p, far, gen):
        i = p.sample(EVAL, gen)
        self.p, self.x, self.y = p, p.x[i], p.y[i]
        self.shift = [a - b for a, b in zip(p.grad(i), far)]
        self.l0 = self.loss(p.w)

    @torch.no_grad()
    def loss(self, w):
        return float(F.cross_entropy(self.p.net(w, self.x), self.y))

    def __call__(self, w):
        return self.l0 - self.loss(w) + sum(float((s * (a - b)).sum()) for s, a, b in zip(self.shift, w, self.p.w))


def best_step(progress, w, u, low=.004, high=1.6):
    """Best step size of a direction and its progress: a grid of 32, then golden section."""
    f = lambda t: progress(muonh_step(w, u, math.exp(t)))
    ts = np.linspace(math.log(low), math.log(high), 32)
    i = int(np.argmax([f(t) for t in ts]))
    if i in (0, len(ts) - 1):
        raise Stopped("the best step size lies at an end of .004 to 1.6")
    lo, hi, g = ts[i - 1], ts[i + 1], (math.sqrt(5) - 1) / 2
    for _ in range(16):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, b) if f(a) > f(b) else (a, hi)
    t = (lo + hi) / 2
    return math.exp(t), f(t)


def share_of(raw, rel, best):
    """raw[pair, step size]: the step size is chosen on one half of the pairs and read on the other, then the other way
    round (as in TODO1). Also the ends of the range that a half has chosen."""
    m = cubic(rel)
    even, odd = m @ raw[0::2].mean(0), m @ raw[1::2].mean(0)
    i, j = int(even.argmax()), int(odd.argmax())
    return float((odd[i] + even[j]) / 2 / best), {"low" if q == 0 else "high" for q in (i, j) if q in (0, FINE - 1)}


def crossing(batches, shares):
    """(batch at 90%, index of the point above) by a straight line in log batch between the two neighbours, at the first
    point that reaches 90% from below; None if there is none."""
    s = np.array(shares)
    if s[0] >= LEVEL or s.max() < LEVEL:
        return None, None
    i = int((s >= LEVEL).argmax())
    a, b = math.log(batches[i - 1]), math.log(batches[i])
    return math.exp(a + (LEVEL - s[i - 1]) / (s[i] - s[i - 1]) * (b - a)), i


def one_set(p, k0, c, far, gen, kap, rel=REL):
    """One set around grid index k0: three batches sqrt(2) apart, then one more at a time on the outside until 90% is
    crossed. Returns its CBS, the chunk mean (the next set's `far`) and what is recorded."""
    g = [p.grad(p.sample(c, gen)) for _ in range(CHUNKS)]
    g = [torch.stack([q[l] for q in g]) for l in range(len(p.w))]
    mean = [v.mean(0) for v in g]
    progress = Progress(p, mean if far is None else far, gen)
    eta, best = best_step(progress, p.w, [direction(v) for v in mean])
    if not (math.isfinite(best) and best > 0):
        raise Stopped(f"the best progress of the chunk mean is {best}")
    z = torch.randn(PAIRS, CHUNKS, generator=gen)
    z = z - z.mean(1, keepdim=True)
    z = z / z.norm(dim=1, keepdim=True)                                # sum 0, sum of squares 1
    noise = [torch.tensordot(z, v, 1) for v in g]                      # covariance: that of one chunk's mean gradient

    def pairs_at(s):
        """progress[pair, step size], the mean of mean + s x mixture and mean - s x mixture"""
        raw = np.zeros((PAIRS, len(rel)))
        for i in range(PAIRS):
            for sign in (1, -1):
                u = [direction(m + sign * s * e[i]) for m, e in zip(mean, noise)]
                raw[i] += [progress(muonh_step(p.w, u, eta * r)) / 2 for r in rel]
        if not np.isfinite(raw).all():
            raise Stopped("a progress is NaN or infinite")
        return raw
    again = pairs_at(math.sqrt(1 / CHUNKS))                            # the noise that the mean holds, once more
    full = best * (2 - share_of(again, rel, best)[0])                  # the 100%: without that noise
    raws, read = {}, {}

    def at(k):
        raws[k] = pairs_at(math.sqrt(c * kap / batch_at(k) - 1 / CHUNKS))
        read[k] = share_of(raws[k], rel, full)
    for k in (k0 - 1, k0, k0 + 1):
        at(k)
    while True:
        ks = sorted(read)
        b, i = crossing([batch_at(k) for k in ks], [read[k][0] for k in ks])
        if b is not None:
            break
        k = ks[0] - 1 if read[ks[0]][0] >= LEVEL else ks[-1] + 1
        if not REACH[0] <= k - k0 <= REACH[1]:
            raise Stopped(f"90% is not crossed between batch {batch_at(ks[0])} and {batch_at(ks[-1])}")
        at(k)
    # a side value, without the two corrections: the noise of the mean is not counted, the 100% is `best`
    plain = crossing([1 / (1 / batch_at(k) - 1 / (CHUNKS * c * kap)) for k in ks],
                     [share_of(raws[k], rel, best)[0] for k in ks])[0]
    return b, mean, dict(ks=ks, shares=[read[k][0] for k in ks], ends=read[ks[i - 1]][1] | read[ks[i]][1], best=best,
                         full=full, eta=eta, again=again, raw=[raws[k] for k in ks], plain=plain)


def measure(p, start, gen_of, kap):
    """The whole rule for one condition. start: the batch where the search begins (3 x the MuonH estimate, kappa
    included); gen_of(set, retry) -> its random numbers."""
    rel = REL
    for retry in range(MAX_SHIFTS + 1):                                # set 0: the place and the range of step sizes
        k = grid_of(start)
        b, far, note = one_set(p, k, chunk_size(k, kap), None, gen_of(0, retry), kap, rel)
        if not note["ends"]:
            break
        if len(note["ends"]) > 1 or retry == MAX_SHIFTS:
            raise Stopped(f"the step size lies at an end of its range {rel}")
        rel = tuple(r * SHIFT[next(iter(note["ends"]))] for r in rel)
    k0 = grid_of(b)
    c, values, notes = chunk_size(k0, kap), [], []

    def more(n):
        nonlocal far
        while len(values) < n:
            b, far, note = one_set(p, k0, c, far, gen_of(len(values) + 1, 0), kap, rel)
            values.append(math.log(b))
            notes.append(note)
    more(FIRST)
    s = float(np.std(values, ddof=1))
    need = max(FIRST, math.ceil((T975 * s / TARGET) ** 2))
    more(min(need, MOST))
    n, three = len(values), (k0 - 1, k0, k0 + 1)
    # two side values, None where 90% is not crossed: (a) without the corrections for the noise that the mean holds,
    # (b) read from the shares averaged over all sets, at the three batches that every set has
    plain = [q["plain"] for q in notes]
    shares = [np.mean([q["shares"][q["ks"].index(k)] for q in notes]) for k in three]
    return dict(cbs=math.exp(np.mean(values)), half_width=math.expm1(T975 * s / math.sqrt(n)), spread=s, need=need, sets=n,
                chunk=c, center=batch_at(k0), rel=rel, values=values, at_end=sum(bool(q["ends"]) for q in notes),
                side_a=None if None in plain else math.exp(np.mean(np.log(plain))),
                side_b=crossing([batch_at(k) for k in three], shares)[0]), notes


def judge(new, old):
    """The four criteria for the 15 conditions. new: results of measure(), None where a stop rule was met; old: TODO1's
    CBS in the same order."""
    if any(r is None for r in new):
        return dict(passed=False, stopped=sum(r is None for r in new))
    n, x = len(new), np.log(old)
    d = np.log([r["cbs"] for r in new]) - x
    mean, e = d.mean(), T14 * d.std(ddof=1) / math.sqrt(n)
    slope = float(((x - x.mean()) * (d - mean)).sum() / ((x - x.mean()) ** 2).sum())
    rest = d - mean - slope * (x - x.mean())
    f = T13 * math.sqrt((rest ** 2).sum() / (n - 2) / ((x - x.mean()) ** 2).sum())
    grow, g = slope * math.log(GROWTH), f * math.log(GROWTH)
    one = all(r["need"] <= MOST for r in new)
    two = bool(-TARGET < mean - e and mean + e < TARGET)
    three = bool((np.abs(d) <= math.log(1.25)).all())
    four = bool(-math.log(1.15) < grow - g and grow + g < math.log(1.15))
    return dict(precision=one, average=two, each=three, growth=four, passed=one and two and three and four,
                mean=[math.exp(v) for v in (mean, mean - e, mean + e)], worst=[math.exp(d.min()), math.exp(d.max())],
                growth_error=[math.exp(v) for v in (grow, grow - g, grow + g)])
