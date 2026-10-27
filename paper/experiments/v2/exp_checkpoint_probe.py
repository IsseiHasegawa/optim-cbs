#!/usr/bin/env python3
"""Mac-mini checkpoint probe of the local batch response (v2 CBS theory test).

At a fixed mid-training checkpoint of a 3-matrix MLP (teacher-student, 16 classes) we
  (1) measure per-sample gradient statistics (diagonal variance, row/column covariances, rotated variance in the
      population SOAP basis, Hessian-weighted quantities via HVPs),
  (2) compute every GNS / CBS prediction of the v2 blueprint (Euclidean exact law, l1 bound and exact erf crossover,
      nuclear-norm bound with Nesterov-momentum factor, rotated-l1 bound), and
  (3) measure the true-loss optimised one-step progress Delta*(B) for SGD, sign, Signum, Muon (stateless and with
      Nesterov momentum), MuonH (Hyperball retraction, true loss after retraction) and two SOAP variants
      (population basis / basis learned from the batch-B history), with a deterministic shared step selected on one
      half of the batches and evaluated on the other half.

Everything is seeded; results go to results/probe_main.json, figures to overleaf/figures/v2/.
SOAP here is a minimal re-implementation of the fixed-basis recurrence (not the pinned author code), see
research/v2/EXPERIMENT_LOG.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import grad, vmap

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = ROOT / "overleaf" / "figures" / "v2"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# NS5 from the repository's Muon implementation (loaded by path so the package __init__ is not imported)
_spec = importlib.util.spec_from_file_location("muon_impl", ROOT / "code/cbs_emerging_opt/cbs_opt/optimizers/muon.py")
_muon = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_muon)
NS5 = _muon.zeropower_via_newtonschulz5

BLOCKS = ["W1", "W2", "W3"]
KAPPA = 0.9


# ----------------------------------------------------------------------------------------------------------- model
def forward(p, x):
    h = F.gelu(x @ p["W1"].T)
    h = F.gelu(h @ p["W2"].T)
    return h @ p["W3"].T


def loss_fn(p, x, y):
    return F.cross_entropy(forward(p, x), y)


def make_data(seed, n, d_in=64, n_cls=16, width=512, label_noise=0.1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_in, generator=g)
    T1 = torch.randn(width, d_in, generator=g) / math.sqrt(d_in) * 1.5
    T2 = torch.randn(width, width, generator=g) / math.sqrt(width) * 1.5
    T3 = torch.randn(n_cls, width, generator=g) / math.sqrt(width) * 3.0
    with torch.no_grad():
        logits = F.gelu(F.gelu(x @ T1.T) @ T2.T) @ T3.T
        y = logits.argmax(1)
        flip = torch.rand(n, generator=g) < label_noise
        y[flip] = torch.randint(n_cls, (int(flip.sum()),), generator=g)
    return x, y


def init_student(seed, d_in=64, width=256, n_cls=16):
    g = torch.Generator().manual_seed(seed)
    return {"W1": torch.randn(width, d_in, generator=g) / math.sqrt(d_in),
            "W2": torch.randn(width, width, generator=g) / math.sqrt(width),
            "W3": torch.randn(n_cls, width, generator=g) / math.sqrt(width)}


def train_to_checkpoint(p, x, y, steps, B, lr, seed, dev):
    params = {k: v.clone().to(dev).requires_grad_(True) for k, v in p.items()}
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    xd, yd = x.to(dev), y.to(dev)
    for t in range(steps):
        idx = torch.randint(len(x), (B,), generator=g).to(dev)
        loss = loss_fn(params, xd[idx], yd[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().cpu().clone() for k, v in params.items()}


# ------------------------------------------------------------------------------------------------- statistics (CPU)
def per_sample_stats(p, x, y, chunk=1024):
    """Streaming per-sample gradient statistics: mean, diag variance, uncentred E[GG^T], E[G^T G]."""
    n = len(x)
    S1 = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in p.items()}
    S2 = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in p.items()}
    GG = {k: torch.zeros(v.shape[0], v.shape[0], dtype=torch.float64) for k, v in p.items()}
    GTG = {k: torch.zeros(v.shape[1], v.shape[1], dtype=torch.float64) for k, v in p.items()}
    psg = vmap(grad(loss_fn), in_dims=(None, 0, 0))
    first = None
    for s in range(0, n, chunk):
        gs = psg(p, x[s:s + chunk].unsqueeze(1), y[s:s + chunk].unsqueeze(1))
        if first is None:
            first = {k: v[:64].clone() for k, v in gs.items()}
        for k, G in gs.items():
            G64 = G.double()
            S1[k] += G64.sum(0)
            S2[k] += (G64 ** 2).sum(0)
            GG[k] += torch.einsum("kij,klj->il", G64, G64)
            GTG[k] += torch.einsum("kij,kil->jl", G64, G64)
    g = {k: v / n for k, v in S1.items()}
    var = {k: (S2[k] / n - g[k] ** 2).clamp_min(0) for k in p}
    EGG = {k: GG[k] / n for k in p}
    EGTG = {k: GTG[k] / n for k in p}
    Crow = {k: EGG[k] - g[k] @ g[k].T for k in p}
    Ccol = {k: EGTG[k] - g[k].T @ g[k] for k in p}
    return g, var, EGG, EGTG, Crow, Ccol, first


def rotated_var(p, x, y, QL, QR, g, chunk=1024):
    n = len(x)
    S2 = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in p.items()}
    psg = vmap(grad(loss_fn), in_dims=(None, 0, 0))
    for s in range(0, n, chunk):
        gs = psg(p, x[s:s + chunk].unsqueeze(1), y[s:s + chunk].unsqueeze(1))
        for k, G in gs.items():
            Gr = QL[k].T.float() @ G @ QR[k].float()
            S2[k] += (Gr.double() ** 2).sum(0)
    out = {}
    for k in p:
        gr = QL[k].T @ g[k] @ QR[k]
        out[k] = (S2[k] / n - gr ** 2).clamp_min(0)
    return out


def psd_sqrt_trace(C):
    w = torch.linalg.eigvalsh(C).clamp_min(0)
    return float(w.sqrt().sum())


def hvp_factory(p, x, y):
    params = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    loss = loss_fn(params, x, y)
    gr = torch.autograd.grad(loss, list(params.values()), create_graph=True)

    def hvp(v):
        dot = sum((gi * vi).sum() for gi, vi in zip(gr, [v[k] for k in BLOCKS]))
        out = torch.autograd.grad(dot, list(params.values()), retain_graph=True)
        return {k: o.detach() for k, o in zip(BLOCKS, out)}
    return hvp


def quad(hvp, v):
    Hv = hvp(v)
    return float(sum((v[k] * Hv[k]).sum() for k in BLOCKS))


# ------------------------------------------------------------------------------------------------- filters / kappas
def filter_weights(kind, beta, K):
    """Weights c_k (k=0 current, k=K-1 oldest) of the applied linear filter after K updates from zero."""
    if kind == "ema":  # m <- beta m + (1-beta) g
        w = np.array([(1 - beta) * beta ** k for k in range(K)])
    elif kind == "nesterov":  # M <- beta M + (1-beta) g ; C = (1-beta) g + beta M
        w = np.array([(1 - beta) * beta ** k for k in range(K)])
        w = beta * w
        w[0] += (1 - beta)
    else:
        raise ValueError(kind)
    return w


def kappa_of(w):
    return float((w ** 2).sum() / w.sum() ** 2)


# --------------------------------------------------------------------------------------------------------- updates
def ema_hist(hist, beta, bias_correct=True):
    m = None
    for k, g in enumerate(hist):
        m = {b: (1 - beta) * g[b] for b in BLOCKS} if m is None else {b: beta * m[b] + (1 - beta) * g[b] for b in BLOCKS}
    if bias_correct:
        c = 1 - beta ** len(hist)
        m = {b: v / c for b, v in m.items()}
    return m


def nesterov_hist(hist, beta):
    M = {b: torch.zeros_like(hist[0][b]) for b in BLOCKS}
    for g in hist:
        M = {b: beta * M[b] + (1 - beta) * g[b] for b in BLOCKS}
    g = hist[-1]
    return {b: (1 - beta) * g[b] + beta * M[b] for b in BLOCKS}


def polar_ns(u):
    out = {}
    for b, G in u.items():
        O = NS5(G, 5, torch.float32)
        O = O * max(1, G.shape[0] / G.shape[1]) ** 0.5
        out[b] = O
    return out


def soap_moments(hist, QL, QR, beta1, beta2, eps):
    rh = [{b: QL[b].T @ g[b] @ QR[b] for b in BLOCKS} for g in hist]
    m = ema_hist(rh, beta1, True)
    v = ema_hist([{b: r[b] ** 2 for b in BLOCKS} for r in rh], beta2, True)
    ur = {b: m[b] / (v[b].sqrt() + eps) for b in BLOCKS}
    return {b: QL[b] @ ur[b] @ QR[b].T for b in BLOCKS}


def learned_basis(hist, beta_s):
    L = {b: torch.zeros(hist[0][b].shape[0], hist[0][b].shape[0], device=hist[0][b].device) for b in BLOCKS}
    R = {b: torch.zeros(hist[0][b].shape[1], hist[0][b].shape[1], device=hist[0][b].device) for b in BLOCKS}
    for g in hist:
        for b in BLOCKS:
            L[b] = beta_s * L[b] + (1 - beta_s) * g[b] @ g[b].T
            R[b] = beta_s * R[b] + (1 - beta_s) * g[b].T @ g[b]
    QL = {b: torch.linalg.eigh(L[b].cpu()).eigenvectors.to(hist[0][b].device) for b in BLOCKS}
    QR = {b: torch.linalg.eigh(R[b].cpu()).eigenvectors.to(hist[0][b].device) for b in BLOCKS}
    return QL, QR


def directions(hist, cfg, QLpop, QRpop):
    g = hist[-1]
    out = {"sgd": g, "sign": {b: torch.sign(g[b]) for b in BLOCKS}}
    m = ema_hist(hist, cfg["beta_signum"], False)
    out["signum"] = {b: torch.sign(m[b]) for b in BLOCKS}
    out["muon0"] = polar_ns(g)
    C = nesterov_hist(hist, cfg["beta_muon"])
    out["muon"] = polar_ns(C)
    out["muonh"] = out["muon"]
    out["soap_fixedQ"] = soap_moments(hist, QLpop, QRpop, cfg["beta1"], cfg["beta2"], cfg["eps"])
    QL, QR = learned_basis(hist, cfg["beta_shampoo"])
    out["soap_learnedQ"] = soap_moments(hist, QL, QR, cfg["beta1"], cfg["beta2"], cfg["eps"])
    return out


def reference_directions(g, QLpop, QRpop, eps):
    s = {b: torch.sign(g[b]) for b in BLOCKS}
    pol = polar_ns(g)
    gr = {b: QLpop[b].T @ g[b] @ QRpop[b] for b in BLOCKS}
    soap = {b: QLpop[b] @ (gr[b] / (gr[b].abs() + eps)) @ QRpop[b].T for b in BLOCKS}
    return {"sgd": g, "sign": s, "signum": s, "muon0": pol, "muon": pol, "muonh": pol,
            "soap_fixedQ": soap, "soap_learnedQ": soap}


HYPERBALL = {"muonh"}


def apply_step(p, u, eta, hyper):
    if not hyper:
        return {b: p[b] - eta * u[b] for b in BLOCKS}
    out = {}
    for b in BLOCKS:
        R = p[b].norm()
        uh = u[b] / u[b].norm()
        Wt = p[b] - eta * R * uh
        out[b] = R * Wt / Wt.norm()
    return out


# ------------------------------------------------------------------------------------------------------- probing
class Prober:
    def __init__(self, p, x, y, dev):
        self.p = {b: p[b].to(dev) for b in BLOCKS}
        self.x, self.y = x.to(dev), y.to(dev)
        with torch.no_grad():
            self.L0 = float(loss_fn(self.p, self.x, self.y))

    @torch.no_grad()
    def decrease(self, u, eta, hyper):
        q = apply_step(self.p, u, eta, hyper)
        return self.L0 - float(loss_fn(q, self.x, self.y))

    def batch_grad(self, idx):
        params = {b: self.p[b].clone().requires_grad_(True) for b in BLOCKS}
        loss = loss_fn(params, self.x[idx], self.y[idx])
        gr = torch.autograd.grad(loss, list(params.values()))
        return {b: g.detach() for b, g in zip(BLOCKS, gr)}


def refine_parabola(etas, vals):
    j = int(np.argmax(vals))
    if 0 < j < len(etas) - 1:
        l = np.log(etas[j - 1:j + 2]); v = np.array(vals[j - 1:j + 2])
        denom = (l[0] - l[1]) * (l[0] - l[2]) * (l[1] - l[2])
        A = (l[2] * (v[1] - v[0]) + l[1] * (v[0] - v[2]) + l[0] * (v[2] - v[1])) / denom
        Bc = (l[2] ** 2 * (v[0] - v[1]) + l[1] ** 2 * (v[2] - v[0]) + l[0] ** 2 * (v[1] - v[2])) / denom
        if A < 0:
            lr = -Bc / (2 * A)
            if l[0] <= lr <= l[2]:
                return float(np.exp(lr))
    return float(etas[j])


def search_reference(prober, u, hyper):
    etas = np.logspace(-6, 2, 49)
    vals = [prober.decrease(u, float(e), hyper) for e in etas]
    er = refine_parabola(etas, vals)
    vr = prober.decrease(u, er, hyper)
    j = int(np.argmax(vals))
    if vr >= vals[j]:
        return er, vr, (etas.tolist(), vals)
    return float(etas[j]), float(vals[j]), (etas.tolist(), vals)


def first_crossing(Bs, R, level):
    Bs = np.asarray(Bs, float); R = np.asarray(R, float)
    if R[0] >= level:
        return float(Bs[0]), "<=Bmin"
    for i in range(1, len(Bs)):
        if R[i] >= level:
            lb0, lb1 = np.log(Bs[i - 1]), np.log(Bs[i])
            t = (level - R[i - 1]) / (R[i] - R[i - 1])
            return float(np.exp(lb0 + t * (lb1 - lb0))), "interp"
    return float("nan"), ">Bmax"


# ---------------------------------------------------------------------------------------------------- predictions
def erf_curve(mu, sig, B):
    mu = np.abs(mu); z = np.sqrt(B / 2.0) * mu / np.maximum(sig, 1e-30)
    from scipy.special import erf
    return float((mu * erf(z)).sum() / mu.sum()) ** 2


def erf_crossing(mu, sig, level=KAPPA):
    lo, hi = 1e-4, 1e12
    if erf_curve(mu, sig, lo) >= level:
        return lo
    if erf_curve(mu, sig, hi) < level:
        return float("inf")
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if erf_curve(mu, sig, mid) >= level:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def bound_curve(gns, B):
    return float(max(0.0, 1 - math.sqrt(gns / B))) ** 2


def euclid_curve(gns, B):
    return 1.0 / (1.0 + gns / B)


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=16384)
    ap.add_argument("--train_steps", type=int, default=300)
    ap.add_argument("--n_batches", type=int, default=48)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--n_eta", type=int, default=14)
    ap.add_argument("--B_grid", type=str, default="1,2,4,8,16,32,64,128,256,512,1024,4096")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tag", type=str, default="main")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(8)
    t_start = time.time()
    cfg = dict(beta_signum=0.9, beta_muon=0.95, beta1=0.9, beta2=0.98, beta_shampoo=0.95, eps=1e-8, K=args.K,
               n_batches=args.n_batches, n_eta=args.n_eta, seed=args.seed, n_train=args.n_train,
               train_steps=args.train_steps, train_B=128, train_lr=1e-3, device=args.device, kappa=KAPPA,
               B_grid=[int(b) for b in args.B_grid.split(",")])
    dev = args.device

    # ---- data, checkpoint
    x, y = make_data(args.seed + 1, args.n_train)
    p0 = init_student(args.seed + 2)
    with torch.no_grad():
        L_init = float(loss_fn(p0, x, y))
    p = train_to_checkpoint(p0, x, y, args.train_steps, 128, 1e-3, args.seed + 3, dev)
    with torch.no_grad():
        L_ckpt = float(loss_fn(p, x, y))
        acc = float((forward(p, x).argmax(1) == y).float().mean())
    torch.save({"params": p, "cfg": cfg}, RES / f"probe_{args.tag}_checkpoint.pt")
    print(f"[ckpt] loss init {L_init:.4f} -> ckpt {L_ckpt:.4f}, train acc {acc:.3f}  ({time.time()-t_start:.0f}s)")

    # ---- per-sample statistics
    g, var, EGG, EGTG, Crow, Ccol, first = per_sample_stats(p, x, y)
    QLpop = {b: torch.linalg.eigh(EGG[b]).eigenvectors for b in BLOCKS}
    QRpop = {b: torch.linalg.eigh(EGTG[b]).eigenvectors for b in BLOCKS}
    varQ = rotated_var(p, x, y, QLpop, QRpop, g)
    gQ = {b: QLpop[b].T @ g[b] @ QRpop[b] for b in BLOCKS}
    print(f"[stats] per-sample statistics done ({time.time()-t_start:.0f}s)")

    # Hessian quantities (CPU, full data)
    hvp = hvp_factory({b: p[b] for b in BLOCKS}, x, y)
    gf = {b: g[b].float() for b in BLOCKS}
    gHg = quad(hvp, gf)
    s_dir = {b: torch.sign(gf[b]) for b in BLOCKS}
    sHs = quad(hvp, s_dir)
    pol = polar_ns(gf)
    pHp = quad(hvp, pol)
    gQs = {b: QLpop[b].float() @ torch.sign(gQ[b].float()) @ QRpop[b].float().T for b in BLOCKS}
    qHq = quad(hvp, gQs)
    trHS = []
    for i in range(64):
        v = {b: first[b][i] - gf[b] for b in BLOCKS}
        trHS.append(quad(hvp, v))
    trHS = np.array(trHS)
    print(f"[hess] gHg {gHg:.4g} sHs {sHs:.4g} pHp {pHp:.4g} tr(HS) {trHS.mean():.4g}±{trHS.std(ddof=1)/8:.2g} ({time.time()-t_start:.0f}s)")

    # ---- scalar statistics and predictions
    stats = {}
    tot = dict(trS=0.0, g2=0.0, g1=0.0, s1=0.0, gS1=0.0, nuS1=0.0, gQ1=0.0, sQ1=0.0, radial_gain=0.0)
    for b in BLOCKS:
        G = g[b]; sv = torch.linalg.svdvals(G)
        W = p[b].double(); what = W / W.norm()
        st = dict(shape=list(G.shape), trSigma=float(var[b].sum()), g2sq=float((G ** 2).sum()), g1=float(G.abs().sum()),
                  sigma1=float(var[b].sqrt().sum()), gS1=float(sv.sum()), trCrow_half=psd_sqrt_trace(Crow[b]),
                  trCcol_half=psd_sqrt_trace(Ccol[b]), gQ1=float(gQ[b].abs().sum()), sigmaQ1=float(varQ[b].sqrt().sum()),
                  tr_Sigma_half_full=None, radial=float((what * G).sum()), what_S1=float(torch.linalg.svdvals(what).sum()),
                  Wnorm=float(W.norm()))
        st["nu_S1"] = min(st["trCrow_half"], st["trCcol_half"])
        st["radial_gain"] = abs(st["radial"]) * st["what_S1"]
        stats[b] = st
        tot["trS"] += st["trSigma"]; tot["g2"] += st["g2sq"]; tot["g1"] += st["g1"]; tot["s1"] += st["sigma1"]
        tot["gS1"] += st["gS1"]; tot["nuS1"] += st["nu_S1"]; tot["gQ1"] += st["gQ1"]; tot["sQ1"] += st["sigmaQ1"]
        tot["radial_gain"] += st["radial_gain"]
    w_ema = filter_weights("ema", cfg["beta_signum"], args.K); k_ema = kappa_of(w_ema)
    w_nes = filter_weights("nesterov", cfg["beta_muon"], args.K); k_nes = kappa_of(w_nes)
    w_b1 = filter_weights("ema", cfg["beta1"], args.K); k_b1 = kappa_of(w_b1)
    b = cfg["beta_signum"]; k_ema_closed = (1 - b) / (1 + b) * (1 - b ** (2 * args.K)) / (1 - b ** args.K) ** 2
    assert abs(k_ema - k_ema_closed) < 1e-12, (k_ema, k_ema_closed)
    bn = cfg["beta_muon"]; k_nes_stat = (1 - bn ** 2) ** 2 + (1 - bn) * bn ** 4 / (1 + bn)
    gns = {
        "l2": tot["trS"] / tot["g2"], "l2_H": float(trHS.mean() / gHg),
        "l1": tot["s1"] ** 2 / tot["g1"] ** 2, "S1": tot["nuS1"] ** 2 / tot["gS1"] ** 2,
        "Q1": tot["sQ1"] ** 2 / tot["gQ1"] ** 2,
        "S1_muonh": tot["nuS1"] ** 2 / max(tot["gS1"] - tot["radial_gain"], 1e-30) ** 2,
    }
    cb = 1.0 / (1 - math.sqrt(KAPPA)) ** 2
    ce = KAPPA / (1 - KAPPA)
    mu_all = torch.cat([g[b].flatten() for b in BLOCKS]).numpy(); sig_all = torch.cat([var[b].sqrt().flatten() for b in BLOCKS]).numpy()
    muQ_all = torch.cat([gQ[b].flatten() for b in BLOCKS]).numpy(); sigQ_all = torch.cat([varQ[b].sqrt().flatten() for b in BLOCKS]).numpy()
    gauss = 2 / math.pi
    pred = {
        "sgd": {"B90_euclid_HI": ce * gns["l2"], "B90_euclid_H": ce * gns["l2_H"]},
        "sign": {"B90_bound": cb * gns["l1"], "B90_bound_gauss": cb * gauss * gns["l1"], "B90_erf": erf_crossing(mu_all, sig_all)},
        "signum": {"B90_bound": cb * k_ema * gns["l1"], "B90_bound_gauss": cb * gauss * k_ema * gns["l1"],
                   "B90_erf": erf_crossing(mu_all, math.sqrt(k_ema) * sig_all)},
        "muon0": {"B90_bound": cb * gns["S1"]},
        "muon": {"B90_bound": cb * k_nes * gns["S1"]},
        "muonh": {"B90_bound": cb * k_nes * gns["S1_muonh"], "B90_bound_muon": cb * k_nes * gns["S1"]},
        "soap_fixedQ": {"B90_bound": cb * k_b1 * gns["Q1"], "B90_bound_gauss": cb * gauss * k_b1 * gns["Q1"],
                        "B90_bound_stateless": cb * gns["Q1"], "B90_erf": erf_crossing(muQ_all, math.sqrt(k_b1) * sigQ_all),
                        "B90_erf_stateless": erf_crossing(muQ_all, sigQ_all)},
    }
    pred["soap_learnedQ"] = dict(pred["soap_fixedQ"])
    regime = {}
    for name, m_, s_ in [("raw", mu_all, sig_all), ("rotated", muQ_all, sigQ_all)]:
        for Bq in (64, 4096):
            snr = np.abs(m_) / np.maximum(s_ / math.sqrt(Bq), 1e-30)
            mask = snr > 3
            regime[f"{name}_B{Bq}"] = dict(frac_coords=float(mask.mean()), frac_l1_mass=float(np.abs(m_[mask]).sum() / np.abs(m_).sum()))
    quad_ref = {"sgd": tot["g2"] ** 2 / (2 * gHg), "sign": tot["g1"] ** 2 / (2 * sHs),
                "muon": float(sum((gf[b] * pol[b]).sum() for b in BLOCKS)) ** 2 / (2 * pHp),
                "soap_fixedQ": tot["gQ1"] ** 2 / (2 * qHq)}
    print(f"[pred] GNS {json.dumps({k: round(v, 4) for k, v in gns.items()})}; kappa ema {k_ema:.4f} nes {k_nes:.4f} (stat {k_nes_stat:.4f}) b1 {k_b1:.4f}")
    print("[pred] " + json.dumps({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in pred.items()}))

    # ---- probing
    prober = Prober(p, x, y, dev)
    QLd = {b: QLpop[b].float().to(dev) for b in BLOCKS}; QRd = {b: QRpop[b].float().to(dev) for b in BLOCKS}
    gd = {b: g[b].float().to(dev) for b in BLOCKS}
    refs = reference_directions(gd, QLd, QRd, cfg["eps"])
    opts = list(refs.keys())
    ref = {}
    for o in opts:
        e, v, curve = search_reference(prober, refs[o], o in HYPERBALL)
        ref[o] = {"eta": e, "Delta_inf": v, "coarse_curve": curve}
        print(f"[ref] {o:13s} eta*={e:.3e} Delta_inf={v:.5f}")
    Bs = cfg["B_grid"]; nB = args.n_batches; nsel = nB // 2
    raw = {o: {} for o in opts}
    gen = torch.Generator().manual_seed(args.seed + 100)
    for B in Bs:
        tB = time.time()
        grids = {o: np.logspace(np.log10(ref[o]["eta"] / 3000), np.log10(ref[o]["eta"] * 3), args.n_eta) for o in opts}
        dl = {o: np.zeros((nB, args.n_eta + 1)) for o in opts}
        dirs_all = []
        for bi in range(nB):
            hist = []
            for k in range(args.K):
                idx = torch.randint(args.n_train, (B,), generator=gen).to(dev)
                hist.append(prober.batch_grad(idx))
            d = directions(hist, cfg, QLd, QRd)
            dirs_all.append(d)
            for o in opts:
                for j, e in enumerate(grids[o]):
                    dl[o][bi, j] = prober.decrease(d[o], float(e), o in HYPERBALL)
        for o in opts:
            sel_mean = dl[o][:nsel, :args.n_eta].mean(0)
            er = refine_parabola(grids[o], sel_mean)
            for bi in range(nB):
                dl[o][bi, args.n_eta] = prober.decrease(dirs_all[bi][o], er, o in HYPERBALL)
            etas = np.append(grids[o], er)
            sel = dl[o][:nsel].mean(0); jsel = int(np.argmax(sel))
            raw[o][B] = {"etas": etas.tolist(), "dl": dl[o].tolist(), "j_sel": jsel, "eta_sel": float(etas[jsel]),
                         "Delta_sel": float(sel[jsel]), "Delta_eval": float(dl[o][nsel:, jsel].mean()),
                         "Delta_eval_se": float(dl[o][nsel:, jsel].std(ddof=1) / math.sqrt(nB - nsel))}
        print(f"[probe] B={B:5d} done in {time.time()-tB:.1f}s; R_eval " + " ".join(f"{o}={raw[o][B]['Delta_eval']/ref[o]['Delta_inf']:.3f}" for o in opts))

    # ---- summaries, bootstrap
    rng = np.random.default_rng(args.seed + 7)
    summary = {}
    for o in opts:
        Dinf = ref[o]["Delta_inf"]
        R_eval = [raw[o][B]["Delta_eval"] / Dinf for B in Bs]
        R_sel = [raw[o][B]["Delta_sel"] / Dinf for B in Bs]
        b90, how = first_crossing(Bs, R_eval, KAPPA)
        boots = []
        lo_b, hi_b = [], []
        Rb = np.zeros((300, len(Bs)))
        for r in range(300):
            Rr = []
            for i, B in enumerate(Bs):
                col = np.array(raw[o][B]["dl"])[nsel:, raw[o][B]["j_sel"]]
                Rr.append(col[rng.integers(0, len(col), len(col))].mean() / Dinf)
            Rb[r] = Rr
            boots.append(first_crossing(Bs, Rr, KAPPA)[0])
        boots = np.array(boots)
        fin = boots[np.isfinite(boots)]
        summary[o] = {"B_grid": Bs, "R_eval": R_eval, "R_sel": R_sel, "R_ci_lo": np.percentile(Rb, 2.5, 0).tolist(),
                      "R_ci_hi": np.percentile(Rb, 97.5, 0).tolist(), "B90": b90, "B90_how": how,
                      "B90_ci": [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))] if len(fin) > 10 else None,
                      "B90_boot_frac_beyond_grid": float(1 - len(fin) / len(boots)), "eta_sel": [raw[o][B]["eta_sel"] for B in Bs],
                      "Delta_eval": [raw[o][B]["Delta_eval"] for B in Bs], "Delta_eval_se": [raw[o][B]["Delta_eval_se"] for B in Bs],
                      "Delta_inf": Dinf, "eta_inf": ref[o]["eta"], "predictions": pred[o]}
    out = {"config": cfg, "runtime_s": time.time() - t_start, "checkpoint": {"loss_init": L_init, "loss_ckpt": L_ckpt, "train_acc": acc},
           "block_stats": stats, "totals": tot, "hessian": {"gHg": gHg, "sHs": sHs, "pHp": pHp, "qHq": qHq, "trHSigma_mean": float(trHS.mean()),
                                                              "trHSigma_se": float(trHS.std(ddof=1) / 8), "n_hvp": 64},
           "quadratic_model_Delta_inf": quad_ref, "gns": gns, "kappas": {"ema_signum_K": k_ema, "nesterov_muon_K": k_nes,
                                                                         "nesterov_muon_stationary": k_nes_stat, "ema_beta1_K": k_b1},
           "cbs_constants": {"nonEuclid_(1-sqrt kappa)^-2": cb, "euclid_kappa/(1-kappa)": ce, "gauss_factor": gauss},
           "regime_split": regime, "predictions": pred, "summary": summary, "raw": {o: {str(B): raw[o][B] for B in Bs} for o in opts}}
    (RES / f"probe_{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(f"[done] wrote results/probe_{args.tag}.json in {time.time()-t_start:.0f}s")

    # ---- table
    rows = []
    for o in opts:
        s = summary[o]; pr = pred[o]
        rows.append((o, s["B90"], s["B90_how"], s["B90_ci"], {k: round(v, 2) for k, v in pr.items()}))
    print("\nOptimizer      B90_meas   how      CI                 predictions")
    for r in rows:
        print(f"{r[0]:13s} {r[1]:9.2f} {r[2]:8s} {str(r[3]):20s} {r[4]}")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Bf = np.logspace(0, np.log10(max(Bs)), 200)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for ax, o in zip(axes.flat, opts):
        s = summary[o]
        ax.fill_between(Bs, s["R_ci_lo"], s["R_ci_hi"], alpha=.25, color="C0")
        ax.plot(Bs, s["R_eval"], "o-", color="C0", label="measured (held-out $\\eta$)")
        ax.plot(Bs, s["R_sel"], "x--", color="C0", alpha=.5, label="measured (in-sample $\\eta$)")
        if o == "sgd":
            ax.plot(Bf, [euclid_curve(gns["l2"], B) for B in Bf], "-", color="C1", label="exact law, $H=I$")
            ax.plot(Bf, [euclid_curve(gns["l2_H"], B) for B in Bf], "-", color="C3", label="exact law, HVP $H$")
        elif o in ("sign", "signum"):
            kk = 1.0 if o == "sign" else k_ema
            ax.plot(Bf, [bound_curve(kk * gns["l1"], B) for B in Bf], "-", color="C1", label="bound $\\|\\sigma\\|_1$")
            ax.plot(Bf, [bound_curve(gauss * kk * gns["l1"], B) for B in Bf], "--", color="C1", label="bound, Gaussian")
            ax.plot(Bf, [erf_curve(mu_all, math.sqrt(kk) * sig_all, B) for B in Bf], "-", color="C3", label="exact erf (diag $H$)")
        elif o in ("muon0", "muon", "muonh"):
            kk = 1.0 if o == "muon0" else k_nes
            gg = gns["S1_muonh"] if o == "muonh" else gns["S1"]
            ax.plot(Bf, [bound_curve(kk * gg, B) for B in Bf], "-", color="C1", label="nuclear bound")
        else:
            ax.plot(Bf, [bound_curve(k_b1 * gns["Q1"], B) for B in Bf], "-", color="C1", label="rotated-$\\ell_1$ bound")
            ax.plot(Bf, [erf_curve(muQ_all, math.sqrt(k_b1) * sigQ_all, B) for B in Bf], "-", color="C3", label="exact erf (rotated, diag $H$)")
        ax.axhline(KAPPA, color="gray", lw=.8, ls=":")
        ax.set_xscale("log"); ax.set_title(o); ax.set_xlabel("batch size $B$"); ax.set_ylim(-0.1, 1.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0, 0].set_ylabel("$R(B)=\\Delta^*(B)/\\Delta^*(\\infty)$"); axes[1, 0].set_ylabel("$R(B)$")
    fig.suptitle("Local batch response at a fixed MLP checkpoint: measured vs. v2 predictions")
    fig.tight_layout(); fig.savefig(FIG / f"probe_R_curves_{args.tag}.pdf"); fig.savefig(FIG / f"probe_R_curves_{args.tag}.png", dpi=130)

    fig, ax = plt.subplots(figsize=(10, 4))
    xs = np.arange(len(opts)); w = 0.18
    meas = [summary[o]["B90"] if np.isfinite(summary[o]["B90"]) else max(Bs) * 2 for o in opts]
    ax.bar(xs - 1.5 * w, meas, w, label="measured $B_{90}^{loc}$", color="C0")
    keys = [("B90_bound", "bound-based (matching GNS)"), ("B90_bound_gauss", "bound, Gaussian factor"), ("B90_erf", "exact erf crossover")]
    for i, (k, lab) in enumerate(keys):
        vals = [pred[o].get(k, pred[o].get("B90_euclid_H" if k == "B90_bound" else "zz", np.nan)) for o in opts]
        ax.bar(xs + (i - 0.5) * w, vals, w, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(opts, rotation=20); ax.set_yscale("log"); ax.set_ylabel("$B_{90}$"); ax.legend(fontsize=8)
    ax.set_title("Measured first 90% crossing vs. predictions (SGD: Euclidean exact law with HVP Hessian)")
    fig.tight_layout(); fig.savefig(FIG / f"probe_B90_bars_{args.tag}.pdf"); fig.savefig(FIG / f"probe_B90_bars_{args.tag}.png", dpi=130)
    print("[fig] saved")


if __name__ == "__main__":
    main()
