"""Reference code for the one-step check of the v2 Muon formula (written 2026-12-16 in the chat).

It puts the measuring code used on 2026-12-16 into one file. It is a reference for the plan and for the
code that will be written in the repository; it is not the experiment itself.

  python muon_onestep_reference.py check    rebuild the small model, recompute the estimates, and measure again
                                            only the three conditions already measured on 2026-12-16
  python muon_onestep_reference.py design   print the estimates at training steps 5, 40 and 300 (no measurement)

Needs: Python 3.10+, torch, numpy. CPU only. step5_weights.npz must be in the same folder for "check".

Terms
  estimate       batch size at which the noise of the gradient equals its signal (the noise scale)
  kappa(beta)    momentum correction: how much averaging past gradients lowers the noise variance
  measured       batch size at which one step reaches 90% of the best noise-free progress
  multiplier     measured / (kappa x estimate)   accounting for momentum
                 measured / estimate             ignoring momentum
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BLOCKS = ("W1", "W2", "W3")
N = 16384                                       # number of data points = the whole population
BETAS = (0.0, 0.8, 0.9, 0.95, 0.975)
STEPS = (5, 40, 300)


# ---------------------------------------------------------------- data, model, training (rules of the v2 script)
def make_data():
    """Seed 1: 16,384 points of dimension 64, 16 classes from a random teacher network, 10% random labels."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(N, 64, generator=g)
    t1 = torch.randn(512, 64, generator=g) / 8 * 1.5
    t2 = torch.randn(512, 512, generator=g) / math.sqrt(512) * 1.5
    t3 = torch.randn(16, 512, generator=g) / math.sqrt(512) * 3.0
    y = (F.gelu(F.gelu(x @ t1.T) @ t2.T) @ t3.T).argmax(1)
    flip = torch.rand(N, generator=g) < 0.1
    y[flip] = torch.randint(16, (int(flip.sum()),), generator=g)
    return x, y


def forward(w, x):
    return F.gelu(F.gelu(x @ w["W1"].T) @ w["W2"].T) @ w["W3"].T


def train(x, y, stops):
    """Init seed 2; AdamW, learning rate 1e-3, no weight decay, batch 128, sampling seed 3. Returns the weights at `stops`."""
    g = torch.Generator().manual_seed(2)
    w = {"W1": torch.randn(256, 64, generator=g) / 8, "W2": torch.randn(256, 256, generator=g) / 16,
         "W3": torch.randn(16, 256, generator=g) / 16}
    w = {k: v.requires_grad_(True) for k, v in w.items()}
    opt = torch.optim.AdamW([w[b] for b in BLOCKS], lr=1e-3, weight_decay=0.0)
    g = torch.Generator().manual_seed(3)
    copy = lambda: {k: v.detach().clone() for k, v in w.items()}
    out = {0: copy()}
    for s in range(1, max(stops) + 1):
        i = torch.randint(N, (128,), generator=g)
        opt.zero_grad()
        F.cross_entropy(forward(w, x[i]), y[i]).backward()
        opt.step()
        if s in stops:
            out[s] = copy()
    return out


# ---------------------------------------------------------------- momentum
def momentum_weights(beta, history):
    """Nesterov momentum: weight of the gradient k steps back (k = 0 is the current batch), scaled to sum to 1."""
    if beta == 0:
        return np.array([1.0])
    q = np.array([1 - beta ** 2] + [(1 - beta) * beta ** (k + 1) for k in range(1, history)])
    return q / q.sum()


def kappa(beta, history):
    return float((momentum_weights(beta, history) ** 2).sum())


# ---------------------------------------------------------------- the Muon direction
def newton_schulz(u):
    """Five Newton-Schulz steps on the Frobenius-normalised matrix, then the block weight c_l = sqrt(max(1, rows/cols))."""
    out = {}
    for b in BLOCKS:
        m = u[b] / (u[b].norm() + 1e-7)
        tall = m.shape[0] > m.shape[1]
        m = m.T if tall else m
        for _ in range(5):
            a = m @ m.T
            p = a @ m
            m = 3.4445 * m - 4.7750 * p + 2.0315 * (a @ p)
        out[b] = (m.T if tall else m) * math.sqrt(max(1, u[b].shape[0] / u[b].shape[1]))
    return out


class Checkpoint:
    """Everything that is needed at one set of fixed weights."""

    def __init__(self, w, x, y):
        self.w, self.x, self.y = {b: w[b].detach().float() for b in BLOCKS}, x, y
        # per-sample gradient of block b = outer product delta_i a_i^T (hand-written back-propagation, double precision)
        wd, xd = {b: self.w[b].double() for b in BLOCKS}, x.double()
        dgelu = lambda u: 0.5 * (1 + torch.erf(u / math.sqrt(2))) + u * torch.exp(-u * u / 2) / math.sqrt(2 * math.pi)
        z1 = xd @ wd["W1"].T
        h1 = F.gelu(z1)
        z2 = h1 @ wd["W2"].T
        h2 = F.gelu(z2)
        logits = h2 @ wd["W3"].T
        d3 = torch.softmax(logits, 1) - F.one_hot(y, 16).double()
        d2 = (d3 @ wd["W3"]) * dgelu(z2)
        d1 = (d2 @ wd["W2"]) * dgelu(z1)
        self._de, self._ac = {"W1": d1, "W2": d2, "W3": d3}, {"W1": xd, "W2": h1, "W3": h2}
        self.grad64 = {b: self._de[b].T @ self._ac[b] / N for b in BLOCKS}
        self.de, self.ac = ({b: v.float() for b, v in q.items()} for q in (self._de, self._ac))
        self.loss0 = self.loss(self.w)

    @torch.no_grad()
    def loss(self, w):
        return float(F.cross_entropy(forward(w, self.x), self.y))

    # ---- estimates
    def estimates(self, block_weights=True):
        """Noise scales: nuclear norm for Muon, the same without the radial part for MuonH, and Euclidean for comparison."""
        root_trace = lambda c: float(torch.linalg.eigvalsh(c).clamp_min(0).sqrt().sum())
        nuclear = lambda m: float(torch.linalg.svdvals(m).sum())
        noise = signal = radial = var = sq = 0.0
        for b in BLOCKS:
            d, a, g, w = self._de[b], self._ac[b], self.grad64[b], self.w[b].double()
            left = (d * (a ** 2).sum(1, keepdim=True)).T @ d / N - g @ g.T
            right = (a * (d ** 2).sum(1, keepdim=True)).T @ a / N - g.T @ g
            c = math.sqrt(max(1, g.shape[0] / g.shape[1])) if block_weights else 1.0
            what = w / w.norm()
            noise += c * min(root_trace(left), root_trace(right))
            signal += c * nuclear(g)
            radial += c * abs(float((what * g).sum())) * nuclear(what)
            var += float(torch.trace(left))
            sq += float((g ** 2).sum())
        return {"muon": (noise / signal) ** 2, "muonh": (noise / (signal - radial)) ** 2, "euclidean": var / sq}

    # ---- one step
    def averaged_gradient(self, beta, history, batch, gen):
        """Momentum-averaged gradient: `history` independent batches of `batch` points (with replacement), all at these weights.

        The sum over batches is grouped by data point, which gives the same matrix as adding the batch gradients one by one.
        """
        q = momentum_weights(beta, history)
        idx = torch.randint(N, (len(q), batch), generator=gen)
        c = torch.zeros(N).index_add_(0, idx.reshape(-1), torch.from_numpy(np.repeat(q / batch, batch)).float())
        return {b: (self.de[b] * c[:, None]).T @ self.ac[b] for b in BLOCKS}

    @torch.no_grad()
    def progress(self, u, eta, method):
        """Loss decrease of one step of size eta, on all 16,384 points."""
        if method == "muon":
            return self.loss0 - self.loss({b: self.w[b] - eta * u[b] for b in BLOCKS})
        w = {}                                  # MuonH (Hyperball): relative step, then back to the same Frobenius norm
        for b in BLOCKS:
            r = self.w[b].norm()
            v = self.w[b] - eta * r * u[b] / u[b].norm()
            w[b] = r * v / v.norm()
        return self.loss0 - self.loss(w)

    def noise_free(self, method):
        """Best step size and best progress with the full-data gradient (the 100% of the measurement)."""
        u = newton_schulz({b: self.grad64[b].float() for b in BLOCKS})
        grid = np.geomspace(1e-4, 1.0, 33)
        e0 = grid[int(np.argmax([self.progress(u, e, method) for e in grid]))]
        for width in (0.6, 0.25):               # two finer grids around the best point, then a parabola
            es = e0 * np.linspace(1 - width, 1 + width, 25)
            v = np.array([self.progress(u, e, method) for e in es])
            j = int(v.argmax())
            lo = min(max(j - 2, 0), len(es) - 5)
            c = np.polyfit(es[lo:lo + 5], v[lo:lo + 5], 2)
            e0 = float(-c[1] / 2 / c[0])
        return e0, float(np.polyval(c, e0))

    def measure(self, method, beta, history, batches, rel_steps, draws, seed, eta_inf):
        """progress[batch][draw, step size]; every draw takes a new history and a new current batch."""
        gen = torch.Generator().manual_seed(seed)
        out = {b: np.zeros((draws, len(rel_steps))) for b in batches}
        for d in range(draws):
            for b in batches:
                u = newton_schulz(self.averaged_gradient(beta, history, b, gen))
                out[b][d] = [self.progress(u, eta_inf * k, method) for k in rel_steps]
        return out


# ---------------------------------------------------------------- from the raw progress to the measured batch size
def share_of_best(arr, rel_steps, best, first, second):
    """Progress at the best step size / noise-free progress. Step chosen on one half of the draws, read on the other, swapped."""
    k, out = np.asarray(rel_steps), []
    fine = np.linspace(k[0], k[-1], 400)
    for s, e in ((first, second), (second, first)):
        pick = fine[np.polyval(np.polyfit(k, arr[s].mean(0), 3), fine).argmax()]
        out.append(np.polyval(np.polyfit(k, arr[e].mean(0), 3), pick))
    return float(np.mean(out) / best)


def crossing(batches, share, level=0.9):
    """Batch size where the share first reaches `level`, by a straight line in log batch size."""
    if share[0] >= level:
        return float(batches[0])                # already above at the smallest batch: measure smaller ones
    for i in range(1, len(batches)):
        if share[i] >= level:
            a, b = math.log(batches[i - 1]), math.log(batches[i])
            return math.exp(a + (level - share[i - 1]) / (share[i] - share[i - 1]) * (b - a))
    return float("nan")                         # not reached: measure larger ones


def summarize(raw, rel_steps, best, boot=500, seed=5):
    batches = sorted(raw)
    half = len(raw[batches[0]]) // 2
    even, odd = np.arange(half) * 2, np.arange(half) * 2 + 1
    share = [share_of_best(raw[b], rel_steps, best, even, odd) for b in batches]
    rng, bt = np.random.default_rng(seed), []
    for _ in range(boot):                       # the step size is chosen again in every resample
        bt.append(crossing(batches, [share_of_best(raw[b], rel_steps, best, rng.integers(0, half, half) * 2,
                                                   rng.integers(0, half, half) * 2 + 1) for b in batches]))
    lo, hi = np.nanpercentile(bt, [2.5, 97.5])
    return {"batches": batches, "share": share, "measured": crossing(batches, share), "ci": (float(lo), float(hi))}


# ---------------------------------------------------------------- commands
EXPECTED_LOSS = {0: 2.917, 5: 2.248, 15: 2.020, 40: 1.796, 100: 1.616, 300: 1.401}
EXPECTED_SCALE = {0: (590, 773, 40), 5: (1380, 2429, 130), 15: (2415, 5064, 256), 40: (5911, 7284, 1196),
                  100: (8602, 11366, 1277), 300: (13589, 19332, 2740)}
DONE = (("muon", 0.0, 1, (1024, 2048, 4096), (.7, .85, 1., 1.15, 1.35), 2415, (2127, 2678)),
        ("muon", 0.95, 20, (64, 128, 256), (.7, .85, 1., 1.15, 1.35), 141, (125, 157)),
        ("muonh", 0.95, 20, (64, 128, 256), (.7, .85, 1., 1.2, 1.4), 141, (124, 158)))


def check():
    t0, bad = time.time(), []

    def row(name, got, want, ok):
        bad.extend([] if ok else [name])
        print(f"{'ok ' if ok else 'BAD'} {name:58s} got {got}   2026-12-16: {want}", flush=True)

    print("torch", torch.__version__, "| threads", torch.get_num_threads())
    x, y = make_data()
    w = train(x, y, (5, 15, 40, 100, 300))
    ref = np.load(Path(__file__).with_name("step5_weights.npz"))
    gap = max(float(np.abs(w[5][b].numpy() - ref[b]).max()) for b in BLOCKS)
    row("step 5 weights against the draft's checkpoint (largest gap)", f"{gap:.1e}", "1.9e-05", gap < 1e-4)
    for s in EXPECTED_LOSS:
        ck = Checkpoint(w[s], x, y)
        e = ck.estimates()
        got, want = (e["muon"], e["muonh"], e["euclidean"]), EXPECTED_SCALE[s]
        row(f"step {s:3d}: loss", f"{ck.loss0:.3f}", EXPECTED_LOSS[s], abs(ck.loss0 - EXPECTED_LOSS[s]) < 2e-3)
        row(f"step {s:3d}: estimates (Muon, MuonH, Euclidean)", tuple(round(v) for v in got), want,
            all(abs(a / b - 1) < 0.02 for a, b in zip(got, want)))
    ck = Checkpoint({b: torch.from_numpy(ref[b]) for b in BLOCKS}, x, y)
    e = ck.estimates(block_weights=False)
    row("draft's checkpoint, no block weights (Muon, MuonH, Euclidean)", tuple(round(v, 1) for v in e.values()),
        "(1291.4, 2176.3, 130.3)", abs(e["muon"] / 1291.408 - 1) < 1e-6 and abs(e["muonh"] / 2176.324 - 1) < 1e-6)
    k = {b: round(kappa(b, 200), 4) for b in BETAS}
    row("momentum correction, history 200", list(k.values()), "[1.0, 0.1751, 0.0706, 0.0304, 0.014]",
        list(k.values()) == [1.0, 0.1751, 0.0706, 0.0304, 0.014])
    row("momentum correction, beta .95, history 20", round(kappa(.95, 20), 4), 0.0630, abs(kappa(.95, 20) - .0630) < 1e-4)
    # grouped sum = adding the batch gradients one by one
    q = momentum_weights(.95, 20)
    g1 = ck.averaged_gradient(.95, 20, 64, torch.Generator().manual_seed(0))
    idx = torch.randint(N, (20, 64), generator=torch.Generator().manual_seed(0))
    g2 = {b: sum(float(q[j]) * ck.de[b][idx[j]].T @ ck.ac[b][idx[j]] / 64 for j in range(20)) for b in BLOCKS}
    gap = max(float((g1[b] - g2[b]).abs().max() / g2[b].abs().max()) for b in BLOCKS)
    row("grouped sum against batch by batch (relative gap)", f"{gap:.0e}", "new test", gap < 1e-4)
    best = {m: ck.noise_free(m) for m in ("muon", "muonh")}
    row("best noise-free progress (Muon, MuonH)", tuple(round(best[m][1], 4) for m in best), "(0.3374, 0.3644)",
        abs(best["muon"][1] - .3374) < 3e-4 and abs(best["muonh"][1] - .3644) < 3e-4)
    est = ck.estimates()
    for m, beta, hist, batches, rel, want, ci in DONE:
        s = summarize(ck.measure(m, beta, hist, batches, rel, 96, 20261216, best[m][0]), rel, best[m][1])
        mult = s["measured"] / (kappa(beta, hist) * est[m])
        row(f"{m}, beta {beta}, history {hist}: measured batch size", f"{s['measured']:.0f} [{s['ci'][0]:.0f}, {s['ci'][1]:.0f}]",
            f"{want} [{ci[0]}, {ci[1]}]", s["ci"][0] <= ci[1] and ci[0] <= s["ci"][1])
        print(f"      share of the best {[round(v, 3) for v in s['share']]} at {s['batches']} | multiplier accounting for momentum {mult:.2f}, "
              f"ignoring momentum {s['measured'] / est[m]:.2f} | {time.time() - t0:.0f} s")
    print("ALL OK" if not bad else f"NOT OK: {bad}", f"| {time.time() - t0:.0f} s")
    return not bad


def design():
    x, y = make_data()
    w = train(x, y, STEPS)
    print("kappa (history 200):", {b: round(kappa(b, 200), 4) for b in BETAS})
    for s in STEPS:
        e = Checkpoint(w[s], x, y).estimates()
        print(f"step {s:3d} | estimate: Muon {e['muon']:.0f}, MuonH {e['muonh']:.0f}, Euclidean {e['euclidean']:.0f} | "
              f"Muon, kappa x estimate by beta: {[round(kappa(b, 200) * e['muon']) for b in BETAS]}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check":
        sys.exit(0 if check() else 1)
    elif command == "design":
        design()
    else:
        sys.exit(__doc__)
