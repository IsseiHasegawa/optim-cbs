"""The measuring parts of exp05 TODO2 (todo/todo2.md "測り方" and the details added after the approval hold every rule):
the one-step critical batch size (CBS) of MuonH at frozen weights, from gradients and losses of samples only.

Nothing here runs over all the data: no true gradient, no loss on every point. The weights, the data, the labels and the
random numbers come in as arguments, so that the same code measures TODO1's MLP and the rehearsal's problem.

Written from the text of todo2.md, apart from reference/todo2_reference.py: test 1 compares the two with the same random
numbers, so a mistake has to be made twice to stay hidden. Do not import that file here.

Used as they are from TODO1: Newton-Schulz, kappa, the batch grid, the cubic with its two halves (point_share), the
straight line in log batch (crossing) and the seeds of the random numbers (seed64).

Three layers:
    measure_set   one set on a network: chunks, center, mixtures, pairs, progress
    read_set      steps 6 to 8 of a set, on whatever progress functions it is given
    next_set      what one condition measures next, as a function of the sets it has
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import onestep_cbs as O

DRAW_BASE = 20261218                            # becomes 20261219 if a mistake in the code is found later (todo2.md)
KAPPA = O.ref.kappa(0.95, O.HISTORY)
CHUNKS, MIXTURES, LOSS_POINTS, DATA_FACTOR = 64, 16, 4096, 10
REL = O.REL_STEPS["muonh"]
SEARCH, SEARCH_POINTS, SHRINKS = (0.004, 1.6), 32, 16
LOWEST, HIGHEST = -8, 6                         # half octaves from the middle batch that a set may reach
FIRST, MOST = 12, 80
TARGET = math.log(1.1)
T11 = 2.2009851600916                           # 97.5% point of Student's t, 11 degrees of freedom ("2.201" in the text)
START_FACTOR = 3
GOLDEN = (math.sqrt(5) - 1) / 2


class Stopped(Exception):
    """A stop rule of todo2.md was met: this condition gives no value. `rule` names the rule without any measured number
    (for the screen), str() adds the numbers (for the record), `partial` holds what the set had measured."""

    def __init__(self, rule, numbers=""):
        super().__init__(f"{rule}: {numbers}" if numbers else rule)
        self.rule, self.partial = rule, {}


# ------------------------------------------------------------------------------ the network, seen through samples
class Net:
    """Frozen weights of a GELU network without biases (three matrices), its data points and their labels."""

    def __init__(self, weights, x, y):
        self.w, self.x, self.y = [w.detach().float() for w in weights], x.float(), y

    def draw(self, count, gen):
        """`count` points at random, with repeats."""
        return torch.randint(len(self.x), (count,), generator=gen)

    @torch.no_grad()
    def loss(self, weights, x, y):
        for w in weights[:-1]:
            x = F.gelu(x @ w.T)
        return float(F.cross_entropy(x @ weights[-1].T, y))

    @torch.no_grad()
    def mean_gradient(self, points):
        """Gradient of the mean loss over these points, by back-propagation written out."""
        inputs, sums = [self.x[points]], []
        for w in self.w:
            sums.append(inputs[-1] @ w.T)
            inputs.append(F.gelu(sums[-1]))
        back = torch.softmax(sums[-1], 1)
        back[torch.arange(len(points)), self.y[points]] -= 1
        back /= len(points)
        grads = [back.T @ inputs[-2]]
        for layer in range(len(self.w) - 2, -1, -1):
            z = sums[layer]
            slope = torch.special.ndtr(z) + z * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            back = (back @ self.w[layer + 1]) * slope
            grads.insert(0, back.T @ inputs[layer])
        return grads


def directions(grads):
    """The Newton-Schulz direction of every matrix, at Frobenius norm 1 (MuonH only uses where it points)."""
    u = O.ref.newton_schulz(dict(zip(O.BLOCKS, grads)))
    return [u[b] / u[b].norm() for b in O.BLOCKS]


def muonh_step(weights, units, size):
    """Every matrix moves by `size` times its own norm, then goes back to that norm."""
    out = []
    for w, u in zip(weights, units):
        norm = w.norm()
        v = w - size * norm * u
        out.append(v * (norm / v.norm()))
    return out


class Progress:
    """How much a step lowers the loss on the given points. The part of the loss change that is gradient times movement
    is not taken from these points, whose own gradient depends on which points they are, but from `center`."""

    def __init__(self, net, points, center):
        self.net, self.x, self.y = net, net.x[points], net.y[points]
        self.excess = [own - c for own, c in zip(net.mean_gradient(points), center)]
        self.before = net.loss(net.w, self.x, self.y)

    def __call__(self, weights):
        linear = sum(float((e * (new - old)).sum()) for e, new, old in zip(self.excess, weights, self.net.w))
        return self.before - self.net.loss(weights, self.x, self.y) + linear


# ------------------------------------------------------------------------------ chunks, center, mixtures, pairs
def grid_index(batch):
    return round(2 * math.log2(batch))


def chunk_points(k, kappa=KAPPA):
    """Points of one chunk for the middle batch with grid index k."""
    return math.ceil(DATA_FACTOR * O.batch_at(k) / kappa / CHUNKS)


def mixing_weights(count, gen):
    """`count` rows of 64 weights that sum to 0 and whose squares sum to 1."""
    z = torch.randn(count, CHUNKS, generator=gen)
    z = z - z.mean(1, keepdim=True)
    return z / z.norm(dim=1, keepdim=True)


def mixed(z, chunks):
    """For every matrix, one mixture of the 64 chunk gradients per row of z: noise as large as that of one chunk."""
    return [(z @ c.flatten(1)).reshape(len(z), *c.shape[1:]) for c in chunks]


def pair(center, noise, i, times):
    """The center with `times` mixture i added, and with it taken away."""
    return [[c + sign * times * e[i] for c, e in zip(center, noise)] for sign in (1, -1)]


def amplitude(batch, c, kappa=KAPPA):
    """What a mixture is multiplied by: with the noise the center holds, the noise of 200 averaged batches of `batch`."""
    return math.sqrt(c * kappa / batch - 1 / CHUNKS)


def measure_set(net, k0, c, rel, center, gen, kappa=KAPPA):
    """One set around the batch with grid index k0, with chunks of c points. `center` is that of the set before, None for
    set 0, which uses its own. Returns its record, with this set's own center under "center"."""
    chunks = [net.mean_gradient(net.draw(c, gen)) for _ in range(CHUNKS)]
    chunks = [torch.stack(g) for g in zip(*chunks)]
    own = [g.mean(0) for g in chunks]
    progress = Progress(net, net.draw(LOSS_POINTS, gen), own if center is None else center)
    noise = mixed(mixing_weights(MIXTURES, gen), chunks)
    ahead = directions(own)

    def along(size):
        return progress(muonh_step(net.w, ahead, size))

    def pairs(times, sizes):
        out = np.zeros((MIXTURES, len(sizes)))
        for i in range(MIXTURES):
            for grads in pair(own, noise, i, times):
                units = directions(grads)
                out[i] += [progress(muonh_step(net.w, units, s)) / 2 for s in sizes]
        return out
    return dict(read_set(along, pairs, k0, c, rel, kappa), center=own)


# ------------------------------------------------------------------------------ steps 6 to 8 of a set
def finite(values):
    if not np.isfinite(values).all():
        raise Stopped("a progress is NaN or infinite")
    return values


def best_along(along):
    """(step size, progress) of the best step: 32 sizes evenly spaced in log, then a golden section in log between the
    two neighbours of the best one."""
    def f(t):
        return finite(along(math.exp(t)))
    ts = np.linspace(math.log(SEARCH[0]), math.log(SEARCH[1]), SEARCH_POINTS)
    i = int(np.argmax([f(t) for t in ts]))
    if i in (0, SEARCH_POINTS - 1):
        raise Stopped("the best step size along the center is an end of the searched range", f"{math.exp(ts[i]):.4g}")
    low, high = ts[i - 1], ts[i + 1]
    a, b = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
    fa, fb = f(a), f(b)
    for _ in range(SHRINKS):
        if fa > fb:
            high, b, fb = b, a, fa
            a = high - GOLDEN * (high - low)
            fa = f(a)
        else:
            low, a, fa = a, b, fb
            b = low + GOLDEN * (high - low)
            fb = f(b)
    size = math.exp((low + high) / 2)
    return size, finite(along(size))


def read_set(along, pairs, k0, c, rel, kappa=KAPPA):
    """The 100%, the shares and the 90% batch of one set. along(size): progress of a step along the center;
    pairs(times, sizes): progress[mixture, size], the mean of the two steps of each pair. In the record, `best` is the P
    of todo2.md, `kept` its q and `full` the 100% value."""
    out = dict(k0=k0, middle_batch=O.batch_at(k0), chunk_points=c, rel=list(rel), k=[], batches=[], shares=[], picks=[],
               range_ends=[], raw=[])
    try:
        size, best = best_along(along)
        out.update(step_size=size, best=best)
        if not best > 0:
            raise Stopped("the best progress along the center is not positive", f"{best:.6g}")
        sizes = [size * r for r in rel]
        out["raw_twice_the_center_noise"] = again = np.asarray(pairs(math.sqrt(1 / CHUNKS), sizes))
        kept = O.point_share(finite(again), rel, best)[0]
        out.update(kept=kept, full=best * (2 - kept))
        if not (math.isfinite(out["full"]) and out["full"] > 0):
            raise Stopped("the 100% value is not positive", f"{out['full']:.6g}")

        def at(k):
            raw = np.asarray(pairs(amplitude(O.batch_at(k), c, kappa), sizes))
            i = 0 if out["k"] and k < out["k"][0] else len(out["k"])
            out["k"].insert(i, k)
            out["batches"].insert(i, O.batch_at(k))
            out["raw"].insert(i, raw)
            share, picks, ends = O.point_share(finite(raw), rel, out["full"])
            out["shares"].insert(i, share)
            out["picks"].insert(i, picks)
            out["range_ends"].insert(i, sorted(ends))
        for k in (k0 - 1, k0, k0 + 1):
            at(k)
        while True:
            cbs = O.crossing(out["batches"], out["shares"])     # 0: already there at the smallest; infinite: nowhere
            if 0 < cbs < math.inf:
                break
            k = out["k"][0] - 1 if cbs == 0 else out["k"][-1] + 1
            if not LOWEST <= k - k0 <= HIGHEST:
                raise Stopped("90% is not crossed inside the range of batches",
                              f"{out['batches'][0]} to {out['batches'][-1]}")
            at(k)
    except Stopped as e:
        e.partial = out
        raise
    above = next(i for i, s in enumerate(out["shares"]) if s >= O.LEVEL)
    out.update(cbs=cbs, between=out["batches"][above - 1:above + 1],
               ends=sorted({*out["range_ends"][above - 1], *out["range_ends"][above]}),
               cbs_uncorrected=uncorrected(out, kappa))
    return out


def crossed(batches, shares):
    """The 90% batch, None where the batches do not cross it."""
    b = O.crossing(batches, shares)
    return b if 0 < b < math.inf else None


def uncorrected(out, kappa=KAPPA):
    """Side value (a): the same draws read without the two corrections for the noise the center holds. The batch is then
    the one whose noise the mixture alone has, and the 100% is the best progress along the center."""
    batches = [1 / (1 / b - 1 / (CHUNKS * out["chunk_points"] * kappa)) for b in out["batches"]]
    return crossed(batches, [s * out["full"] / out["best"] for s in out["shares"]])


# ------------------------------------------------------------------------------ one condition
def next_set(sets, start, kappa=KAPPA):
    """The arguments of the next set, or None when the condition is finished. `sets` are the records so far, in order;
    `start` is three times TODO1's estimate. Only the records count, so a measurement that was interrupted goes on as if
    it had not been."""
    def plan(number, retry, k0, rel, center):
        return dict(set=number, retry=retry, k0=k0, c=chunk_points(k0, kappa), rel=tuple(rel), center=center)
    if not sets:
        return plan(0, 0, grid_index(start), REL, None)
    place = [s for s in sets if s["set"] == 0][-1]
    if place["ends"]:
        if len(place["ends"]) > 1:
            raise Stopped("set 0 chose both ends of the range of step sizes")
        if place["retry"] == O.MAX_SHIFTS:
            raise Stopped(f"set 0 chose an end of the range of step sizes after {O.MAX_SHIFTS} shifts",
                          f"{place['ends'][0]} end of {place['rel']}")
        shift = O.SHIFT[place["ends"][0]]
        return plan(0, place["retry"] + 1, place["k0"], [r * shift for r in place["rel"]], None)
    values = [s["cbs"] for s in sets if s["set"] > 0]
    if len(values) >= FIRST and len(values) >= min(sets_needed(first_spread(values)), MOST):
        return None
    return plan(len(values) + 1, 0, grid_index(place["cbs"]), place["rel"], sets[-1]["center"])


def first_spread(values):
    """Standard deviation of ln CBS over the first 12 sets; later sets do not change it (Stein 1945)."""
    return float(np.log(values[:FIRST]).std(ddof=1))


def sets_needed(spread):
    return max(FIRST, math.ceil((T11 * spread / TARGET) ** 2))


def result(sets):
    """The value of a finished condition, its 95% interval and the two side values."""
    used = [s for s in sets if s["set"] > 0]
    values = [s["cbs"] for s in used]
    spread, n = first_spread(values), len(values)
    cbs, half = math.exp(np.log(values).mean()), T11 * spread / math.sqrt(n)
    plain = [s["cbs_uncorrected"] for s in used if s["cbs_uncorrected"] is not None]
    k0 = used[0]["k0"]
    three = [k0 - 1, k0, k0 + 1]
    shares = np.mean([[s["shares"][s["k"].index(k)] for k in three] for s in used], axis=0)
    return dict(cbs=cbs, ci=[cbs * math.exp(-half), cbs * math.exp(half)], half_width=math.expm1(half), spread=spread,
                needed=sets_needed(spread), sets=n, middle_batch=O.batch_at(k0), chunk_points=used[0]["chunk_points"],
                rel=used[0]["rel"], sets_at_an_end=sum(bool(s["ends"]) for s in used),
                side_a=math.exp(np.log(plain).mean()) if len(plain) == n else None, side_a_sets=len(plain),
                side_b=crossed([O.batch_at(k) for k in three], shares))


def generator(seed, step, number, retry):
    """The random numbers of one set of one condition."""
    return torch.Generator().manual_seed(O.seed64(DRAW_BASE, seed, step, number, retry))


def measurer(net, gen_of):
    """plan -> record, for the sets of one condition; gen_of(set, retry) gives the random numbers."""
    def one_set(plan):
        return measure_set(net, plan["k0"], plan["c"], plan["rel"], plan["center"], gen_of(plan["set"], plan["retry"]))
    return one_set
