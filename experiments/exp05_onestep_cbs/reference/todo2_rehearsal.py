"""exp05 TODO2: rehearsal of the new way of measuring (todo2_reference.py) on a stand-in problem, made before anything is
measured on the MLP of TODO1. The stand-in is like that MLP (3 layers, GELU, AdamW, random teacher) but has another size
(48-192-192-12), other data (8,192 points) and other seeds, so that nothing about the 15 conditions of TODO2 is seen.

  python todo2_rehearsal.py conditions   3 seeds x steps 5, 15, 40, 100, 300, by the rules of todo2.md, and the judgement
  python todo2_rehearsal.py settings     what the spread of one set depends on, at two conditions with a large one

The tables of 2026-12-17 (cloud CPU, torch 2.15.0) are todo2_rehearsal_conditions.csv and todo2_rehearsal_settings.csv
beside this file; the second one was made before the corrections of steps 4 and 6 of todo2.md ("1セット"). A rerun writes to
logs/exp05_todo2/rehearsal/ (outside git), about 20 minutes each on 2 CPU cores.
"""
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import todo2_reference as new

OUT = Path(__file__).resolve().parents[3] / "logs/exp05_todo2/rehearsal"
SEEDS, STEPS, PAST, KAPPA = (11, 12, 13), (5, 15, 40, 100, 300), 200, new.kappa()


def stand_in(seed, n=8192, sizes=(48, 192, 192, 12)):
    """{step: Problem} of one training run: batch 96, AdamW 1e-3, 10% random labels."""
    g = torch.Generator().manual_seed(91000 + seed)
    x = torch.randn(n, 48, generator=g)
    t1 = torch.randn(384, 48, generator=g) / math.sqrt(48) * 1.5
    t2 = torch.randn(384, 384, generator=g) / math.sqrt(384) * 1.5
    t3 = torch.randn(12, 384, generator=g) / math.sqrt(384) * 3
    y = (F.gelu(F.gelu(x @ t1.T) @ t2.T) @ t3.T).argmax(1)
    flip = torch.rand(n, generator=g) < .1
    y[flip] = torch.randint(12, (int(flip.sum()),), generator=g)
    w = [(torch.randn(b, a, generator=g) / math.sqrt(a)).requires_grad_(True) for a, b in zip(sizes, sizes[1:])]
    opt, out = torch.optim.AdamW(w, lr=1e-3, weight_decay=0), {}
    for t in range(1, max(STEPS) + 1):
        i = torch.randint(n, (96,), generator=g)
        opt.zero_grad()
        F.cross_entropy(new.Problem.net(w, x[i]), y[i]).backward()
        opt.step()
        if t in STEPS:
            out[t] = new.Problem([v.detach().clone() for v in w], x, y)
    return out


def past_weights(beta=.95):
    buf, w = np.zeros(PAST), np.zeros(PAST)
    for t in range(PAST):
        g = np.zeros(PAST)
        g[t] = 1
        buf = beta * buf + (1 - beta) * g
        w = beta * buf + (1 - beta) * g
    return w / w.sum()


def right_value(p, near, gen, pairs=192, boot=300):
    """The CBS by TODO1's way (true gradient, loss on all data, 200 past batches drawn anew for every draw), every draw
    used in both signs. Returns it and its 95% interval."""
    every, w = torch.arange(p.n), past_weights()
    true = p.grad(every)

    @torch.no_grad()
    def gain(v):
        return l0 - float(F.cross_entropy(p.net(v, p.x), p.y))

    def weighted_gradient(c):
        v = [q.clone().requires_grad_(True) for q in p.w]
        return torch.autograd.grad((F.cross_entropy(p.net(v, p.x), p.y, reduction="none") * c).sum(), v)
    with torch.no_grad():
        l0 = float(F.cross_entropy(p.net(p.w, p.x), p.y))
    eta, best = new.best_step(gain, p.w, [new.direction(q) for q in true])
    raws = {}

    def at(k):
        b, raw = new.batch_at(k), np.zeros((pairs, len(new.REL)))
        each = torch.tensor(w / b, dtype=torch.float32).repeat_interleave(b)
        for d in range(pairs):
            m = weighted_gradient(torch.zeros(p.n).index_add_(0, torch.randint(p.n, (PAST * b,), generator=gen), each))
            for q in (m, [2 * a - c for a, c in zip(true, m)]):
                u = [new.direction(v) for v in q]
                raw[d] += [gain(new.muonh_step(p.w, u, eta * r)) / 2 for r in new.REL]
        raws[k] = raw
        return new.share_of(raw, new.REL, best)[0]
    k = new.grid_of(near)
    shares = {k: at(k)}
    while shares[k] >= .9:
        k -= 1
        shares[k] = at(k)
    while shares[k] < .9:
        k += 1
        if k not in shares:
            shares[k] = at(k)
    ks = sorted(shares)
    batches = [new.batch_at(q) for q in ks]
    rng, halves, out = np.random.default_rng(1), pairs // 2, []
    for _ in range(boot):
        s = []
        for q in ks:
            r = np.zeros_like(raws[q])
            r[0::2], r[1::2] = (raws[q][a::2][rng.integers(0, halves, halves)] for a in (0, 1))
            s.append(new.share_of(r, new.REL, best)[0])
        b = new.crossing(batches, s)[0]
        out.append(np.nan if b is None else b)
    return new.crossing(batches, [shares[q] for q in ks])[0], np.nanpercentile(out, [2.5, 97.5])


def muonh_estimate(p):
    """TODO1's estimate by the MuonH formula, kappa included (todo1.md), from the gradient of every point."""
    def slope(h):                                                      # derivative of GELU
        return .5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(-h * h / 2) / math.sqrt(2 * math.pi)

    def root_trace(m):
        return float(torch.linalg.eigvalsh(m).clamp_min(0).sqrt().sum())

    def nuclear(m):
        return float(torch.linalg.svdvals(m).sum())
    w, x = [v.double() for v in p.w], p.x.double()
    h1 = x @ w[0].T
    h2 = F.gelu(h1) @ w[1].T
    d3 = F.softmax(F.gelu(h2) @ w[2].T, 1)
    d3[torch.arange(p.n), p.y] -= 1
    d2 = d3 @ w[2] * slope(h2)
    d1 = d2 @ w[1] * slope(h1)
    noise = signal = 0.
    for v, d, a in zip(w, (d1, d2, d3), (x, F.gelu(h1), F.gelu(h2))):  # the gradient of one point is d a^T
        g = d.T @ a / p.n
        rows = (d * (a ** 2).sum(1, keepdim=True)).T @ d / p.n - g @ g.T
        cols = (a * (d ** 2).sum(1, keepdim=True)).T @ a / p.n - g.T @ g
        scale, unit = float(v.norm()) / math.sqrt(min(v.shape)), v / v.norm()
        noise += scale * min(root_trace(rows), root_trace(cols))
        signal += scale * (nuclear(g) - abs(float((unit * g).sum())) * nuclear(unit))
    return KAPPA * (noise / signal) ** 2


def seeds_of(seed, step):
    def gen(j, retry):
        key = np.random.SeedSequence([20991218, seed, step, j, retry]).generate_state(1, np.uint64)[0]
        return torch.Generator().manual_seed(int(key))
    return gen


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"todo2_rehearsal_{name}.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


NEAR = {11: (12, 16, 17, 20, 20), 12: (14, 16, 18, 20, 20), 13: (12, 14, 21, 21, 21)}     # where `right_value` begins


def conditions():
    rows, results, right = [], [], []
    for seed in SEEDS:
        for step, p in stand_in(seed).items():
            t0, estimate = time.time(), muonh_estimate(p)
            r, notes = new.measure(p, 3 * estimate, seeds_of(seed, step), KAPPA)
            t1, near = time.time(), new.batch_at(NEAR[seed][STEPS.index(step)])
            v, ci = right_value(p, near, torch.Generator().manual_seed(800 + 10 * seed + step))
            results.append(r)
            right.append(v)
            rows.append(row(seed, step, estimate, r, notes, v, ci, t1 - t0))
            print(rows[-1], flush=True)
            write("conditions", rows)
    print(new.judge(results, right))


def row(seed, step, estimate, r, notes, v, ci, seconds):
    """`plain` is the same sets read without the two corrections for the noise that the chunk mean holds."""
    plain = [math.log(q["plain"]) for q in notes if q["plain"]]
    return dict(seed=seed, step=step, right=round(v, 1), right_low=round(float(ci[0]), 1), right_high=round(float(ci[1]), 1),
                new=round(r["cbs"], 1), ratio=round(r["cbs"] / v, 4), half_width=round(r["half_width"], 4),
                spread=round(r["spread"], 4), sets=r["sets"], needed=r["need"], plain=round(math.exp(np.mean(plain)), 1),
                plain_ratio=round(math.exp(np.mean(plain)) / v, 4), plain_sets=len(plain), estimate=round(estimate, 1),
                seconds=round(seconds))


def settings(sets=24):
    plans = {"as planned": {}, "8 pairs": dict(PAIRS=8), "32 pairs": dict(PAIRS=32),
             "256 chunks, same data": dict(CHUNKS=256), "16,384 evaluation points": dict(EVAL=16384),
             "4 times the gradient data": dict(RATIO=40)}
    usual = {k: getattr(new, k) for k in ("PAIRS", "CHUNKS", "EVAL", "RATIO")}
    rows, run = [], stand_in(13)
    for step in (40, 100):
        p, right = run[step], {40: 1424.8, 100: 1458.6}[step]           # from `conditions`
        for i, (name, change) in enumerate(plans.items()):
            for k, v in {**usual, **change}.items():
                setattr(new, k, v)
            gen, k0, far, v, t0 = torch.Generator().manual_seed(100 * step + i), new.grid_of(right), None, [], time.time()
            c = new.chunk_size(k0, KAPPA)
            for j in range(sets + 1):                                  # set 0 only gives the next one its `far`
                b, far, _ = new.one_set(p, k0, c, far, gen, KAPPA)
                v.append(math.log(b / right))
            v = np.array(v[1:])
            rows.append(dict(seed=13, step=step, setting=name, sets=sets, shift=round(v.mean(), 4),
                             spread=round(v.std(ddof=1), 4), spread_error=round(v.std(ddof=1) / math.sqrt(2 * (sets - 1)), 4),
                             seconds_per_set=round((time.time() - t0) / (sets + 1), 1)))
            print(rows[-1], flush=True)
            write("settings", rows)


if __name__ == "__main__":
    {"conditions": conditions, "settings": settings}[sys.argv[1]]()
