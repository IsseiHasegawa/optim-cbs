"""exp05 TODO1: why two of the 36 conditions missed pass criterion 8 (2026-12-16, an exploration after the result).

Changes no record. Reads the checkpoints and the records of measurement 2, redraws the noise of one step at conditions
that are already measured, and writes a table and a figure:
  1. the direction in which the loss curves most at each checkpoint (largest eigenvalue of the Hessian, all 16,384 points)
  2. how much of the scatter of single draws the movement along that one direction explains
  3. how many draws a +-10% interval needs, with independent draws and with pairs of opposite noise (G + Z and G - Z)

Its output of 2026-12-17 (cloud CPU, torch 2.15.0) is results/todo1_why_scatter.csv and figures/todo1_why_it_failed.png.
A rerun draws the same noise and writes to logs/exp05_todo1_why/ (outside git). From the repository root, about 8 minutes
on 2 CPU cores (--quick takes 3 conditions):
  .venv/bin/python experiments/exp05_onestep_cbs/exp05_todo1_why_scatter.py [--draws 96] [--quick] [--out FOLDER]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CKPT, LOGS = HERE / "checkpoints", REPO / "logs/exp05_todo1"
NAMES, N, PAST, BETA = ("W1", "W2", "W3"), 16384, 200, .95
SEEDS, STEPS, METHODS = (0, 10, 20), (0, 5, 15, 40, 100, 300), ("muonh", "muon")


def data(seed):
    """16,384 normal points of dimension 64, labels of a random GELU teacher, 10% replaced by random ones."""
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(N, 64, generator=g)
    a = torch.randn(512, 64, generator=g) * 1.5 / 8
    b = torch.randn(512, 512, generator=g) / math.sqrt(512) * 1.5
    c = torch.randn(16, 512, generator=g) / math.sqrt(512) * 3.
    y = (F.gelu(F.gelu(x @ a.t()) @ b.t()) @ c.t()).argmax(dim=1)
    f = torch.rand(N, generator=g) < .1
    y[f] = torch.randint(16, (int(f.sum()),), generator=g)
    return x, y


def net(w, x):
    return F.linear(F.gelu(F.linear(F.gelu(F.linear(x, w[0])), w[1])), w[2])


def gradient(w, x, y, weight=None):
    """Gradient of the mean loss, or of the loss with a weight per data point."""
    w = [v.detach().requires_grad_(True) for v in w]
    e = F.cross_entropy(net(w, x), y, reduction="none")
    return torch.autograd.grad(e.mean() if weight is None else (e * weight).sum(), w)


@torch.no_grad()
def loss(w, x, y):
    return float(F.cross_entropy(net(w, x), y))


def direction(m):
    """Newton-Schulz, five steps, double precision, on the wide side."""
    m = m.double() / m.double().norm()
    t = m.shape[0] > m.shape[1]
    m = m.t() if t else m
    for _ in range(5):
        s = m @ m.t()
        m = 3.4445 * m - 4.7750 * s @ m + 2.0315 * s @ (s @ m)
    return m.t() if t else m


def move(w, u, eta, method):
    out = []
    for v, d in zip(w, u):
        v = v.double()
        if method == "muonh":               # every matrix moves by eta times its norm, then back to its norm
            q = v - eta * v.norm() * d / d.norm()
            out.append((q * v.norm() / q.norm()).float())
        else:
            out.append((v - eta * d * math.sqrt(max(1, v.shape[0] / v.shape[1]))).float())
    return out


def flat(t):
    return torch.cat([v.reshape(-1) for v in t])


def past_weights():
    """Nesterov weights of the 200 past batches, scaled to sum 1."""
    buf, w = np.zeros(PAST), np.zeros(PAST)
    for t in range(PAST):
        g = np.zeros(PAST)
        g[t] = 1
        buf = BETA * buf + (1 - BETA) * g
        w = BETA * buf + (1 - BETA) * g
    return torch.tensor(w / w.sum(), dtype=torch.float32)


def sharpest(w, x, y, k=45):
    """Largest eigenvalue of the Hessian and its direction (Lanczos with full reorthogonalisation)."""
    ws = [v.detach().clone().requires_grad_(True) for v in w]
    gf = flat(torch.autograd.grad(F.cross_entropy(net(ws, x), y), ws, create_graph=True))
    q = torch.randn(gf.numel(), generator=torch.Generator().manual_seed(0))
    basis, al, be = [q / q.norm()], [], []
    for j in range(k):
        r = flat(torch.autograd.grad(gf, ws, grad_outputs=basis[-1], retain_graph=True)).detach()
        a = float(r @ basis[-1])
        r = r - a * basis[-1] - (be[-1] * basis[-2] if j else 0)
        m = torch.stack(basis)
        for _ in range(2):
            r = r - m.T @ (m @ r)
        al.append(a)
        be.append(float(r.norm()))
        basis.append(r / be[-1])
    e, u = np.linalg.eigh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))
    return float(e[-1]), torch.tensor(u[:, -1].copy(), dtype=torch.float32) @ torch.stack(basis[:-1])


def condition(seed, step, method, draws, cache):
    rec = json.load(open(LOGS / f"exp05-todo1-main_s{seed}_a1/conditions/step{step:03d}_b0950_{method}.json"))
    r, eta, best = rec["result"], rec["noise_free"]["step_size"], rec["noise_free"]["progress"]
    batch = r["between"][1]
    if (seed, step) not in cache:
        x, y = data(seed)
        z = np.load(CKPT / f"s{seed:02d}_step{step:03d}.npz")
        w = [torch.from_numpy(z[k]) for k in NAMES]
        cache[seed, step] = (x, y, w, loss(w, x, y), gradient(w, x, y), *sharpest(w, x, y))
    x, y, w, l0, g0, lam, v = cache[seed, step]
    w0, past = flat(w), past_weights()

    def one(g):
        new = move(w, [direction(a) for a in g], eta, method)
        return (l0 - loss(new, x, y)) / best, float(v @ (flat(new) - w0))

    _, free = one(g0)
    gen, p, m, z = torch.Generator().manual_seed(9000 + seed * 10 + step), [], [], []
    for _ in range(draws):
        i = torch.randint(N, (PAST * batch,), generator=gen)
        om = torch.zeros(N).index_add_(0, i, (past / batch).repeat_interleave(batch))
        g = gradient(w, x, y, om)
        a, b = one(g), one([2 * q - s for q, s in zip(g0, g)])        # the same noise with the opposite sign
        p.append(a[0])
        z.append(a[1])
        m.append(b[0])
    p, m, z = np.array(p), np.array(m), np.array(z)
    c = z - z.mean()
    fit = np.polyval(np.polyfit(c, p, 2), c)
    gain = p.var(ddof=1) / 2 / ((p + m) / 2).var(ddof=1)
    need = r["draws"][0] * (math.log1p(r["half_width"]) / math.log(1.1)) ** 2
    d = (m - p) / 2
    row = dict(seed=seed, step=step, method=method, batch=batch, recorded_draws=r["draws"][0],
               recorded_half_width=r["half_width"], scatter_of_one_draw=p.std(ddof=1), largest_curvature=lam,
               movement_without_noise=free, movement_mean=z.mean(), movement_sd=z.std(ddof=1),
               explained_by_one_direction=1 - ((p - fit) ** 2).sum() / ((p - p.mean()) ** 2).sum(),
               loss_by_that_direction_share_of_best=.5 * lam * free ** 2 / best, variance_drop_with_pairs=gain,
               draws_needed_independent=need, draws_needed_pairs=max(2, need / gain),
               share_shift_with_pairs=d.mean(), share_shift_se=d.std(ddof=1) / math.sqrt(draws))
    print(f"seed {seed:2d} step {step:3d} {method:5s}: scatter {row['scatter_of_one_draw']:.3f}, one direction explains "
          f"{row['explained_by_one_direction']:.2f}; draws needed {need:.0f} alone, {row['draws_needed_pairs']:.0f} in pairs", flush=True)
    return row, z / free, p


def figure(rows, points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelsize": 9,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    bad, ref, pair = "#c2410c", "#6b6b6b", "#1f6fd6"
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=.36, left=.1, right=.985, top=.86, bottom=.185))
    for k, c, mk in (((20, 100, "muonh"), ref, "^"), ((20, 40, "muonh"), bad, "o")):
        if k in points:
            x, y = points[k]
            a.scatter(x, y, s=16, color=c, marker=mk, alpha=.75, linewidths=0, label=f"Seed 20, step {k[1]}" + (" (failed)" if k[1] == 40 else " (passed)"))
            if k[1] == 40:
                g = np.linspace(x.min(), x.max(), 80)
                a.plot(g, np.polyval(np.polyfit(x, y, 2), g), color=c, lw=1.4)
    a.legend(fontsize=7.5)
    a.set(xlabel="Movement along the sharpest direction\nof the loss (the step without noise = 1)", ylabel="Progress of one draw\n(share of the best)",
          title="One direction explains most of the scatter\nat the failed point")
    for r in rows:
        x = STEPS.index(r["step"]) + (SEEDS.index(r["seed"]) * 2 + METHODS.index(r["method"]) - 2.5) * .08
        failed = r["recorded_half_width"] > .1
        b.plot([x, x], [r["draws_needed_pairs"], r["draws_needed_independent"]], color="#d0d0d0", lw=.8, zorder=1)
        b.scatter(x, r["draws_needed_independent"], s=20, color=bad if failed else ref, linewidths=0, zorder=3)
        b.scatter(x, r["draws_needed_pairs"], s=18, color=pair, marker="s", linewidths=0, zorder=3)
    b.axhline(384, color="#222222", lw=1, ls=(0, (5, 3)))
    h = [plt.Line2D([], [], marker=m, ls="", color=c, ms=4.5, mew=0) for m, c in (("o", bad), ("o", ref), ("s", pair))]
    b.legend(h, ["independent draws, failed", "independent draws, the others", "pairs of opposite noise"], loc="upper left", fontsize=7.5)
    b.set_yscale("log")
    b.set_yticks([2, 10, 30, 100, 384, 1000], ["2", "10", "30", "100", "384", "1,000"])
    b.minorticks_off()
    b.set(ylim=(1.3, 9000), xlim=(-.45, 5.5), xlabel="Training step", ylabel="Draws needed for a ±10% interval",
          title="Draws needed, against the limit\nset in advance (384, dashed)")
    b.set_xticks(range(6), [str(s) for s in STEPS])
    fig.savefig(path, dpi=300)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--draws", type=int, default=96)
    q.add_argument("--quick", action="store_true")
    q.add_argument("--out", type=Path, default=REPO / "logs/exp05_todo1_why")
    o = q.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    keys = [(20, 40, "muonh"), (20, 40, "muon"), (20, 100, "muonh")] if o.quick else \
        [(s, t, m) for s in SEEDS for t in STEPS for m in METHODS]
    rows, points, cache = [], {}, {}
    for k in keys:
        row, x, y = condition(*k, o.draws, cache)
        rows.append(row)
        points[k] = (x, y)
    with open(o.out / "todo1_why_scatter.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    figure(rows, points, o.out / "todo1_why_it_failed.png")
    print("written:", o.out / "todo1_why_scatter.csv", "and todo1_why_it_failed.png")


if __name__ == "__main__":
    main()
