"""Spec 13-1 sec. 10: the shared CBS estimators (scripts/track3_cbs_estimators.py) against hand computations, known
covariances, the Algorithm 1 rules, the collection inside a training loop (which must not change), the kappas, the
Newton-Schulz gains, the orientation, the eigenvalue check and the SHA-256 of the files that must not change.
CPU, float64, no GPU, no network."""
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cbs_estimators as E  # noqa: E402

F64 = torch.float64
SHAPES = [(3, 5), (6, 4)]  # the second has more rows than columns, so it is turned
TOL = 1e-12


def rel(a, b):
    return abs(a - b) / abs(b)


def mat_close(a, b, tol=TOL):
    return float((a - b).abs().max()) <= tol * float(b.abs().max())


def o(x):
    return x.mT if x.shape[0] > x.shape[1] else x


def nuc(x):
    return float(torch.linalg.svdvals(x).sum())


def polar_hand(x):
    U, _, Vh = torch.linalg.svd(x, full_matrices=False)
    return U @ Vh


def orthogonal(n, gen):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=F64))
    return q


def kl_states(shapes, gen, step=4, eps=1e-8, beta1=0.95):
    return [dict(Q=[orthogonal(m, gen), orthogonal(n, gen)],
                 exp_avg_sq=torch.rand(m, n, generator=gen, dtype=F64) + 0.1, step=step, eps=eps, beta1=beta1)
            for m, n in shapes]


def hand_inputs(seed=0, R=2):
    gen = torch.Generator().manual_seed(seed)
    mean = [torch.randn(s, generator=gen, dtype=F64) for s in SHAPES]
    groups = [[m + 0.3 * torch.randn(m.shape, generator=gen, dtype=F64) for m in mean] for _ in range(R)]
    weights = [torch.randn(s, generator=gen, dtype=F64) for s in SHAPES]
    return groups, weights, kl_states(SHAPES, gen)


def ns_like_36(G):
    """The body of zeropower_via_newtonschulz5 of #36 (third_party/modded_nanogpt/track3_36_muon.py)."""
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


# ----------------------------------------------------------------------------- 1. hand computation, R = 2

def test_hand_computation_r2():
    groups, weights, states = hand_inputs()
    R, b, beta, K = 2, 64, 0.95, 7
    B = R * b
    sums = E.MuonHSums.from_groups(groups, b, group_dtype=F64)
    est = E.muonh_estimates(sums, weights, beta, K)
    mats = est["matrices"]
    # kappa from the Nesterov weights (1 - beta^2, (1 - beta) beta^{k+1})
    w = [1 - beta ** 2] + [(1 - beta) * beta ** (k + 1) for k in range(1, K)]
    kappa = sum((x / sum(w)) ** 2 for x in w)
    N = Ns1 = 0.0
    D, DT, tr_sum, f2 = {d: 0.0 for d in E.DENOMS}, {d: 0.0 for d in E.DENOMS}, 0.0, 0.0
    for l, shape in enumerate(SHAPES):
        g0, g1 = o(groups[0][l]), o(groups[1][l])
        G = (g0 + g1) / 2
        C_row = (b / (R - 1)) * sum((g - G) @ (g - G).mT for g in (g0, g1))
        C_col = (b / (R - 1)) * sum((g - G).mT @ (g - G) for g in (g0, g1))
        G_m, C_row_m, C_col_m = E.covariances(sums, l)
        assert mat_close(G_m, G) and mat_close(C_row_m, C_row) and mat_close(C_col_m, C_col)
        # R = 2: C_row = (b/2) (g0 - g1)(g0 - g1)^T, so tr C_row^{1/2} = sqrt(b/2) |g0 - g1|_S1
        nu = math.sqrt(b / 2) * nuc(g0 - g1)
        D0 = nuc(G)
        Di = 0.5 * (float((g0 * polar_hand(g1)).sum()) + float((g1 * polar_hand(g0)).sum()))
        Dii = R * D0 - (R - 1) * (nuc(g1) + nuc(g0)) / 2  # leaving out g_k leaves the other group
        W = o(weights[l])
        w_hat = W / W.norm()
        ip, wn = float((w_hat * G).sum()), nuc(w_hat)
        c = math.sqrt(max(1, shape[0] / shape[1]))
        m = mats[l]
        assert m["transposed"] == (shape[0] > shape[1])
        for key, v in dict(nu=nu, rho_row=nu, D0=D0, Di=Di, Dii=Dii, ip=ip, wn=wn, c=c,
                           tr_row=float(C_row.trace()), frob_sq=float((G * G).sum())).items():
            assert rel(m[key], v) < TOL, (l, key, m[key], v)
        assert m["rho_col"] >= nu * (1 - TOL)  # the same spectrum; the rank-deficient side only rounds upward
        assert m["tr_rel_diff"] < TOL and not m["invalid"]
        N += c * nu
        Ns1 += nu
        for d, v in dict(D0=D0, Di=Di, Dii=Dii).items():
            D[d] += v
            DT[d] += c * (v - abs(ip) * wn)
        tr_sum += float(C_row.trace())
        f2 += float((G * G).sum())
    assert rel(est["N"], N) < TOL and rel(est["N_s1"], Ns1) < TOL and rel(est["kappa_w"], kappa) < TOL
    for d in E.DENOMS:
        assert DT[d] > 0
        e = est["muonh"][d]["t1"]
        assert rel(e["DT"], DT[d]) < TOL
        assert rel(e["b_core_seq"], N ** 2 / DT[d] ** 2) < TOL
        assert rel(e["b_muonh_seq"], kappa * N ** 2 / DT[d] ** 2) < TOL
        assert rel(e["b_muonh_tokens"], 1024 * kappa * N ** 2 / DT[d] ** 2) < TOL
        assert rel(est["muonh"][d]["t0"]["DT"], sum(m["c"] * m[d] for m in mats)) < TOL
        assert est["muonh"][d]["tba2"]["DT"] is None and est["muonh"][d]["tba2"]["note"] == "no Newton-Schulz record"
        assert rel(est["s1"][d]["b_s1_seq"], Ns1 ** 2 / D[d] ** 2) < TOL
    assert rel(est["simple"]["b_simple_seq"], tr_sum / f2) < TOL
    assert rel(est["simple"]["b_simple_corr_seq"], tr_sum / (f2 - tr_sum / B)) < TOL

    # KL-SOAP-H
    ks = E.KLSums.from_groups(groups, b, states)
    kest = E.klsoap_estimates(ks, states)
    num = sig = 0.0
    for l, st in enumerate(states):
        q_left, q_right = st["Q"]
        h0, h1 = (q_left.mT @ groups[j][l] @ q_right for j in (0, 1))
        hbar = (h0 + h1) / 2
        var = (b / (R - 1)) * ((h0 - hbar) ** 2 + (h1 - hbar) ** 2)
        d = st["exp_avg_sq"].sqrt() + st["eps"]
        n_l, s_l = float((var / d).sum()), float((hbar ** 2 / d).sum())
        assert rel(kest["matrices"][l]["num"], n_l) < TOL and rel(kest["matrices"][l]["sig"], s_l) < TOL
        assert rel(kest["matrices"][l]["num_I"], float((var / d ** 2).sum())) < TOL
        assert rel(kest["matrices"][l]["sig_E"], float((hbar ** 2).sum())) < TOL
        num += n_l
        sig += s_l
    Kk, beta1 = states[0]["step"] + 1, states[0]["beta1"]
    w1 = [(1 - beta1) * beta1 ** k for k in range(Kk)]
    kappa_1 = sum((x / sum(w1)) ** 2 for x in w1)
    pp = num / (sig - num / B)
    assert sig - num / B > 0
    v = kest["variants"]["P"]
    assert rel(v["b_ph_seq"], pp) < TOL and rel(v["k1_seq"], kappa_1 * pp) < TOL
    assert rel(kest["kappa_1"], kappa_1) < TOL and kest["K"] == Kk


def test_di_r2_is_the_mean_of_the_two_crossed_products():
    groups, weights, _ = hand_inputs(seed=3)
    est = E.muonh_estimates(E.MuonHSums.from_groups(groups, 64, group_dtype=F64), weights, 0.95, 3)
    for l in range(len(SHAPES)):
        g0, g1 = o(groups[0][l]), o(groups[1][l])
        a, b = float((g0 * polar_hand(g1)).sum()), float((g1 * polar_hand(g0)).sum())
        assert rel(est["matrices"][l]["Di"], (a + b) / 2) < TOL


def test_odd_r_and_no_jackknife_give_null_denominators():
    groups, weights, _ = hand_inputs(seed=4, R=3)
    est = E.muonh_estimates(E.MuonHSums.from_groups(groups, 64, jackknife=False), weights, 0.95, 3)
    assert all(m["Di"] is None and m["Dii"] is None for m in est["matrices"])
    assert est["muonh"]["Di"]["t1"]["b_muonh_seq"] is None and "R odd" in est["muonh"]["Di"]["t1"]["note"]
    assert est["s1"]["Dii"]["b_s1_seq"] is None and "jackknife off" in est["s1"]["Dii"]["note"]
    assert est["muonh"]["D0"]["t1"]["b_muonh_seq"] is not None
    tr = E.Alg1Tracker(E.MUONH_KEYS).update(E.alg1_terms("muonh", est), 1.0)
    assert tr["muonh_Di"]["status"] == "no_estimate" and tr["muonh_Di"]["reasons"][0].startswith("null: Di null")
    assert tr["muonh_D0"]["status"] == "ok"


# ----------------------------------------------------------------------------- 2. units

def draw_microbatch(G, Lr, Mc, gen, mb=64):
    """The gradient of a microbatch of the summed loss: the sum of mb per-sequence gradients G + Lr Z Mc^T."""
    Z = torch.randn(mb, *G.shape, generator=gen, dtype=F64)
    return (G + Lr @ Z @ Mc.mT).sum(0)


def unit_problem(seed):
    gen = torch.Generator().manual_seed(seed)
    m, n = 4, 6
    Lr = torch.randn(m, m, generator=gen, dtype=F64)
    Mc = torch.randn(n, n, generator=gen, dtype=F64)
    G = 0.05 * torch.randn(m, n, generator=gen, dtype=F64)
    st = kl_states([(m, n)], gen)
    return gen, G, Lr, Mc, st


def feed(collectors, p, R, G, Lr, Mc, gen):
    p.grad = None
    for i in range(R):
        g = draw_microbatch(G, Lr, Mc, gen)
        p.grad = g.clone() if p.grad is None else p.grad + g
        for c in collectors:
            c.after_microbatch(i)


def test_units_covariance_and_num_converge():
    gen, G, Lr, Mc, st = unit_problem(0)
    p = nn.Parameter(torch.zeros(G.shape, dtype=F64))
    R = 512
    cm = E.GroupCollector([p], R, method="muonh", jackknife=False)
    ck = E.GroupCollector([p], R, method="klsoap_h", klsoap_states=st)
    feed([cm, ck], p, R, G, Lr, Mc, gen)
    assert cm.check_complete() is None and ck.check_complete() is None
    sigma_row = float((Mc @ Mc.mT).trace()) * Lr @ Lr.mT  # per sequence
    sigma_col = float((Lr @ Lr.mT).trace()) * Mc @ Mc.mT
    _, C_row, C_col = E.covariances(cm.sums, 0)
    assert float((C_row - sigma_row).norm() / sigma_row.norm()) < 0.15
    assert float((C_col - sigma_col).norm() / sigma_col.norm()) < 0.15
    assert abs(float(C_row.trace()) / float(sigma_row.trace()) - 1) < 0.1
    q_left, q_right = st[0]["Q"]
    var_h = torch.outer((q_left.mT @ Lr @ Lr.mT @ q_left).diagonal(), (q_right.mT @ Mc @ Mc.mT @ q_right).diagonal())
    d = st[0]["exp_avg_sq"].sqrt() + st[0]["eps"]
    tr_p_sigma = float((var_h / d).sum())
    num = E.klsoap_estimates(ck.sums, st)["variants"]["P"]["num"]
    assert abs(num / tr_p_sigma - 1) < 0.1


def test_units_signal_term_is_unbiased_only_with_b_in_sequences():
    gen, G, Lr, Mc, st = unit_problem(1)
    p = nn.Parameter(torch.zeros(G.shape, dtype=F64))
    R, reps = 4, 400
    B = R * 64
    q_left, q_right = st[0]["Q"]
    d = st[0]["exp_avg_sq"].sqrt() + st[0]["eps"]
    target = float(((q_left.mT @ G @ q_right) ** 2 / d).sum())
    target_f = float((G * G).sum())
    W = torch.randn(G.shape, generator=gen, dtype=F64)
    m_seq, m_tok, m_groups, f_seq = [], [], [], []
    for _ in range(reps):
        cm = E.GroupCollector([p], R, method="muonh", group_dtype=F64)
        ck = E.GroupCollector([p], R, method="klsoap_h", klsoap_states=st)
        feed([cm, ck], p, R, G, Lr, Mc, gen)
        est = E.klsoap_estimates(ck.sums, st)
        assert est["B_seq"] == B
        v = est["variants"]["P"]
        m_seq.append(v["m"])
        m_tok.append(v["sig"] - v["num"] / (B * 1024))
        m_groups.append(v["sig"] - v["num"] / R)
        s = E.muonh_estimates(cm.sums, [W], 0.95, 10)["simple"]
        f_seq.append(s["grad_sq"] - s["tr_sigma"] / B)
    t = torch.tensor(m_seq, dtype=F64)
    se = float(t.std()) / math.sqrt(reps)
    assert abs(float(t.mean()) - target) < 4 * se
    assert abs(sum(m_tok) / reps - target) > 10 * se  # B in tokens: the bias tr / B stays
    assert abs(sum(m_groups) / reps - target) > 10 * se  # B as the number of groups
    tf = torch.tensor(f_seq, dtype=F64)
    assert abs(float(tf.mean()) - target_f) < 4 * float(tf.std()) / math.sqrt(reps)


# ----------------------------------------------------------------------------- 3. signal <= 0 and Algorithm 1

def test_tracker_rules():
    tr = E.Alg1Tracker(["x"], beta_n=0.9, beta_m=0.9, lr_floor=0.1)
    r = tr.update({"x": (1.0, -2.0, "signal <= 0: D^T = -1")}, 1.0)["x"]
    assert r["status"] == "no_estimate" and r["N"] is None and r["b_cand_seq"] is None
    assert r["reasons"][0].startswith("m <= 0")
    r = tr.update({"x": (2.0, 4.0, None)}, 1.0)["x"]  # the first valid point: N = n, M = m
    assert (r["status"], r["N"], r["M"], r["b_cand_seq"], r["b_cand_tokens"]) == ("ok", 2.0, 4.0, 0.5, 512.0)
    cases = [((4.0, -1.0, None), 1.0, None, "m <= 0"),
             ((4.0, 0.0, None), 1.0, None, "m <= 0"),
             ((4.0, math.nan, None), 1.0, None, "m <= 0"),
             ((4.0, math.inf, None), 1.0, None, "m <= 0"),
             ((4.0, 8.0, None), 0.05, None, "lr below floor"),
             ((4.0, 8.0, None), 1.0, "eigenvalue ratio below -1e-10: m3", "invalid: eigenvalue ratio"),
             ((math.nan, 8.0, None), 1.0, None, "n not finite"),
             ((math.inf, 8.0, None), 1.0, None, "n not finite")]
    for terms, lr, invalid, reason in cases:
        r = tr.update({"x": terms}, lr, invalid=invalid)["x"]
        assert r["status"] == "no_estimate" and r["reasons"] == [r["reasons"][0]], (terms, r)
        assert r["reasons"][0].startswith(reason), (terms, r["reasons"])
        assert (r["N"], r["M"], r["b_cand_seq"]) == (2.0, 4.0, 0.5)
    r = tr.update({"x": (4.0, 8.0, None)}, 1.0)["x"]
    assert rel(r["N"], 0.9 * 2 + 0.1 * 4) < TOL and rel(r["M"], 0.9 * 4 + 0.1 * 8) < TOL
    assert E.next_batch_size(10.0, 2.0, 1.0, 3) == 5 and E.next_batch_size(10.0, 2.0, 1.0, 9) == 9
    assert E.next_batch_size(10.0, 3.0, 2.0, 0) == 1


def make_toy_point(seed, scale_signal):
    gen = torch.Generator().manual_seed(seed)
    p = nn.Parameter(torch.randn(3, 5, generator=gen, dtype=F64))
    c = E.GroupCollector([p], 4, method="muonh", group_dtype=F64)
    mean = scale_signal * torch.randn(3, 5, generator=gen, dtype=F64)
    p.grad = None
    for i in range(4):
        g = 64 * mean + torch.randn(3, 5, generator=gen, dtype=F64)
        p.grad = g if p.grad is None else p.grad + g
        c.after_microbatch(i)
    return p, c


def test_record_point_no_signal_and_invalid_keep_the_ema(tmp_path):
    rec = E.CbsRecorder(tmp_path)
    tr = E.Alg1Tracker(E.MUONH_KEYS)
    p, c = make_toy_point(0, 1.0)
    row = rec.record_point(c, tr, step=5, tokens=123, lr_mult=1.0, weights=[p], beta=0.95, K=6)
    assert row["status"] == "ok" and all(a["status"] == "ok" for a in row["alg1"].values())
    before = {k: (tr.N[k], tr.M[k]) for k in tr.keys}
    # no signal for MuonH: W = U diag(s/|s| + 1/sqrt(r)) V^T of G = U diag(s) V^T gives
    # |<w, G>| |w|_S1 = (|G|_S1 + |s| sqrt(r)) / 2 > |G|_S1 (s not flat), so D^T < 0
    p2, c2 = make_toy_point(1, 0.0)
    U, S, Vh = torch.linalg.svd(c2.sums.sum_a[0] + c2.sums.sum_b[0], full_matrices=False)
    with torch.no_grad():
        p2.copy_(U @ torch.diag(S / S.norm() + 1 / math.sqrt(3)) @ Vh)
    row = rec.record_point(c2, tr, step=6, tokens=124, lr_mult=1.0, weights=[p2], beta=0.95, K=7)
    for d in E.DENOMS:
        a = row["alg1"][f"muonh_{d}"]
        assert a["status"] == "no_estimate" and a["reasons"][0].startswith("m <= 0") and "signal <= 0" in a["reasons"][0]
        assert (a["N"], a["M"]) == before[f"muonh_{d}"]
    # invalid: a negative eigenvalue below the threshold in the row covariance
    p3, c3 = make_toy_point(2, 1.0)
    _, C_row, _ = E.covariances(c3.sums, 0)
    c3.sums.S_row[0] -= 3 * float(C_row.trace()) / 64 * torch.eye(3, dtype=F64)
    before = {k: (tr.N[k], tr.M[k]) for k in tr.keys}
    row = rec.record_point(c3, tr, step=7, tokens=125, lr_mult=1.0, weights=[p3], beta=0.95, K=8)
    assert row["status"] == "invalid" and "eigenvalue ratio" in row["reason"]
    assert row["matrices"][0]["invalid"] and row["matrices"][0]["eig_ratio_row"] < E.NEG_EIG
    for k in tr.keys:
        a = row["alg1"][k]
        assert a["status"] == "no_estimate" and a["reasons"][0].startswith("invalid: eigenvalue ratio")
        assert (a["N"], a["M"]) == before[k]
    rec.close()
    lines = [json.loads(x) for x in (tmp_path / "cbs.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [5, 6, 7] and all(x["kind"] == "cbs" for x in lines)
    assert lines[2]["status"] == "invalid" and lines[2]["matrices"][0]["D0"] > 0  # the values are kept


def test_zero_weight_makes_the_point_invalid(tmp_path):
    p, c = make_toy_point(3, 1.0)
    with torch.no_grad():
        p.zero_()
    tr = E.Alg1Tracker(E.MUONH_KEYS)
    row = E.CbsRecorder(tmp_path).record_point(c, tr, step=0, tokens=0, lr_mult=1.0, weights=[p], beta=0.95, K=1)
    assert row["status"] == "invalid" and "|W|_F = 0.0" in row["reason"]
    assert all(tr.N[k] is None for k in tr.keys)


def test_recorder_never_overwrites(tmp_path):
    E.CbsRecorder(tmp_path).close()
    with pytest.raises(FileExistsError):
        E.CbsRecorder(tmp_path)


# ----------------------------------------------------------------------------- 4. collection in a training loop

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 12, bias=False)  # (12, 4): turned
        self.proj = nn.Linear(12, 4, bias=False)
        self.head = nn.Linear(4, 3, bias=False)  # trained, not estimated

    def forward(self, x, y):
        return F.cross_entropy(self.head(torch.tanh(self.proj(torch.tanh(self.fc(x))))), y, reduction="sum")


def toy_data(n_mb, seed=0, mb=64):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randn(mb, 4, generator=gen, dtype=F64), torch.randint(0, 3, (mb,), generator=gen))
            for _ in range(n_mb)]


def toy_model():
    torch.manual_seed(0)
    return Toy().to(F64)


@pytest.mark.parametrize("k", [1, 2])
def test_collector_matches_separate_gradients(k):
    model = toy_model()
    params = [model.fc.weight, model.proj.weight]
    data = toy_data(4)
    separate = [torch.autograd.grad(model(x, y), params) for x, y in data]
    c = E.GroupCollector(params, 4, k=k, method="muonh", group_dtype=F64)
    for i, (x, y) in enumerate(data):
        model(x, y).backward()
        c.after_microbatch(i)
    assert c.check_complete() is None and c.R == 4 // k and c.b == 64 * k
    for l in range(2):
        for j in range(c.R):
            want = o(sum(separate[i][l] for i in range(j * k, (j + 1) * k)))
            assert mat_close(c.sums.groups[l][j] * c.b, want)
    assert c.sums.shift[0].shape == (4, 12)


class ToyKLSOAP(torch.optim.Optimizer):
    """A stand-in with the state layout of KLSOAPH (Q, exp_avg_sq, step; the first step only creates the state)."""

    def __init__(self, params, lr=0.01, beta1=0.95, eps=1e-8):
        super().__init__(params, dict(lr=lr, beta1=beta1, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                g = p.grad
                if len(st) == 0:
                    st["step"] = 0
                    st["Q"] = [torch.eye(g.shape[0], dtype=g.dtype), torch.eye(g.shape[1], dtype=g.dtype)]
                    st["exp_avg_sq"] = torch.zeros_like(g)
                    continue
                st["step"] += 1
                h = st["Q"][0].mT @ g @ st["Q"][1]
                st["exp_avg_sq"].mul_(0.9).addcmul_(h, h, value=0.1)
                p.add_(st["Q"][0] @ (h / (st["exp_avg_sq"].sqrt() + group["eps"])) @ st["Q"][1].mT,
                       alpha=-group["lr"])
                st["Q"] = [torch.linalg.qr(st["Q"][0] + 0.1 * g @ g.mT)[0],
                           torch.linalg.qr(st["Q"][1] + 0.1 * g.mT @ g)[0]]


def train(method, hook, tmp_path=None, steps=3, n_mb=4, fail=None):
    model = toy_model()
    est_params = [model.fc.weight, model.proj.weight]
    if method == "muonh":
        opts = [torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)]
        tracker = E.Alg1Tracker(E.MUONH_KEYS)
    else:
        opts = [ToyKLSOAP(est_params), torch.optim.SGD([model.head.weight], lr=0.05)]
        tracker = E.Alg1Tracker(E.KLSOAP_KEYS)
    rec = E.CbsRecorder(tmp_path) if hook else None
    grads, rows = [], []
    for step in range(steps):
        data = toy_data(n_mb, seed=step)
        c = None
        if hook:
            st = E.klsoap_state_copies(opts, est_params) if method == "klsoap_h" else None
            c = E.GroupCollector(est_params, n_mb, method=method, klsoap_states=st, names=["fc", "proj"])
        for i, (x, y) in enumerate(data):
            model(x, y).backward()
            if hook:
                c.after_microbatch(i)
        if hook:
            kw = {}
            if method == "muonh":
                mom = [opts[0].state[p].get("momentum_buffer", torch.zeros_like(p)) for p in est_params]
                kw = dict(weights=est_params, beta=0.9, K=step + 1, ns_fn=ns_like_36,
                          ns_sources=[(p.grad, m) for p, m in zip(est_params, mom)])
            rows.append(rec.record_point(c, tracker, step=step, tokens=step * n_mb * 64, lr_mult=1.0, **kw))
        grads.append([p.grad.clone() for p in model.parameters()])
        for opt in opts:
            opt.step()
        model.zero_grad(set_to_none=True)
    states = [copy.deepcopy(opt.state_dict()) for opt in opts]
    return [p.detach().clone() for p in model.parameters()], grads, states, rows


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("method", ["muonh", "klsoap_h"])
def test_hook_does_not_change_training(method, tmp_path):
    p0, g0, s0, _ = train(method, hook=False)
    p1, g1, s1, rows = train(method, hook=True, tmp_path=tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert all(torch.equal(a, b) for ga, gb in zip(g0, g1) for a, b in zip(ga, gb))
    assert same_state(s0, s1)
    if method == "muonh":
        assert all(r["status"] == "ok" for r in rows) and len(rows[0]["ns"]) == 2
    else:
        assert rows[0]["status"] == "no_estimate" and rows[0]["reason"] == "optimizer state empty (first step)"
        assert all(a["reasons"][0] == "null: optimizer state empty" for a in rows[0]["alg1"].values())
        # step 2 of this toy has sig - num/B < 0 (no_estimate); the point here is that the hook changes nothing
        assert rows[1]["status"] == "ok" and rows[1]["K"] == 1 and rows[2]["K"] == 2
        assert all(r["status"] != "invalid" for r in rows)


def test_exception_in_the_estimate_is_recorded_and_training_goes_on(tmp_path, monkeypatch):
    p0, g0, _, _ = train("muonh", hook=False)

    def boom(*a, **kw):
        raise RuntimeError("boom in the estimate")
    monkeypatch.setattr(E, "muonh_estimates", boom)
    p1, g1, _, rows = train("muonh", hook=True, tmp_path=tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    for r in rows:
        assert r["status"] == "invalid" and r["reason"] == "estimate: RuntimeError: boom in the estimate"
        assert all(a["reasons"][0].startswith("invalid: estimate: RuntimeError") for a in r["alg1"].values())
    lines = [json.loads(x) for x in (tmp_path / "cbs.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and "boom" in lines[0]["reason"]


def test_exception_in_the_collector_is_recorded_and_training_goes_on(tmp_path, monkeypatch):
    p0, _, _, _ = train("muonh", hook=False)

    def boom(self, grads):
        raise MemoryError("no room for the groups")
    monkeypatch.setattr(E.MuonHSums, "add_group", boom)
    p1, _, _, rows = train("muonh", hook=True, tmp_path=tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert all(r["status"] == "invalid" and r["reason"].startswith("collector: MemoryError") for r in rows)


def test_collector_rejects_bad_grouping():
    p = nn.Parameter(torch.zeros(3, 5, dtype=F64))
    with pytest.raises(ValueError):
        E.GroupCollector([p], 2, k=2)  # R = 1
    with pytest.raises(ValueError):
        E.GroupCollector([p], 6, k=4)


# ----------------------------------------------------------------------------- 5. SHA-256 of the files that do not change

SHA = {
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
    "scripts/track3_gns_probe.py": "bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py": "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "third_party/modded_nanogpt/track3_12_muonw.py": "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e",
}


@pytest.mark.parametrize("path", sorted(SHA))
def test_sha256_unchanged(path):
    assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == SHA[path]


def test_module_imports_no_training_code():
    src = (REPO / "scripts" / "track3_cbs_estimators.py").read_text()
    imports = [x.split()[1] for x in src.splitlines() if x.startswith(("import ", "from "))]
    assert set(imports) <= {"json", "math", "time", "pathlib", "torch"}


# ----------------------------------------------------------------------------- 6. kappa

@pytest.mark.parametrize("beta", [0.5, 0.9, 0.95])
def test_kappa_against_the_weights(beta):
    for K in range(1, 80):
        w = [1 - beta ** 2] + [(1 - beta) * beta ** (k + 1) for k in range(1, K)]
        assert rel(E.kappa_nes(beta, K), sum((x / sum(w)) ** 2 for x in w)) < TOL
        w = [(1 - beta) * beta ** k for k in range(K)]
        assert rel(E.kappa_ema(beta, K), sum((x / sum(w)) ** 2 for x in w)) < TOL
    assert rel(E.kappa_nes(beta, 4000), E.kappa_nes_stationary(beta)) < TOL
    assert rel(E.kappa_ema(beta, 4000), E.kappa_ema_stationary(beta)) < TOL


def test_kappa_stationary_095():
    assert round(E.kappa_nes_stationary(0.95), 5) == 0.03039
    assert round(E.kappa_ema_stationary(0.95), 4) == 0.0256


# ----------------------------------------------------------------------------- 7. a, b and the Newton-Schulz input

def f_direct(s):
    x = s
    for _ in range(12):
        x = 2 * x - 1.5 * x ** 3 + 0.5 * x ** 5
    return x


@pytest.mark.parametrize("s_min", [1e-3, 2e-3, 1e-2, 0.1, 0.5, 1.0])
def test_ns_gain_above_1e3(s_min):
    a, b, note = E.ns_gain(s_min)
    assert note is None and 0.999 <= a <= 1.002 and 0.999 <= b <= 1.002 and a <= b


def test_ns_gain_at_1e4():
    a, b, note = E.ns_gain(1e-4)
    assert note is None and rel(a, f_direct(1e-4)) < TOL and b >= 1.0


def test_ns_gain_null_when_s_min_not_positive():
    assert E.ns_gain(0.0) == (None, None, "s_min<=0")
    assert E.ns_gain(-1e-9) == (None, None, "s_min<=0")
    assert E.ns_gain(math.nan) == (None, None, "s_min not finite")


def test_nesterov_input_is_the_two_lerps():
    gen = torch.Generator().manual_seed(0)
    g = torch.randn(6, 4, generator=gen)
    m = torch.randn(6, 4, generator=gen)
    g0, m0 = g.clone(), m.clone()
    mu = 0.95
    m_ref, g_ref = m.clone(), g.clone()
    m_ref.lerp_(g_ref, 1 - mu)
    want = g_ref.lerp_(m_ref, mu)
    got = E.nesterov_input(g, m, mu)
    assert torch.equal(got, want) and torch.equal(g, g0) and torch.equal(m, m0)
    g64, m64 = g.to(F64), m.to(F64)
    assert mat_close(E.nesterov_input(g64, m64, mu), (1 - mu) * g64 + mu * (mu * m64 + (1 - mu) * g64))


def test_ns_input_stats():
    gen = torch.Generator().manual_seed(1)
    C = torch.randn(12, 40, generator=gen)
    x = E.ns_input_stats(C, ns_like_36)
    s = torch.linalg.svdvals(C.float()).double() / float(C.float().norm())
    assert rel(x["s_min"], float(s.min())) < 1e-6 and x["note"] is None
    assert x["n_below_1e3"] == int((s < 1e-3).sum()) and x["n_nonpositive"] == 0
    ell = float(ns_like_36(C).float().norm())
    assert x["ell"] == ell and rel(x["ell_over_sqrt_r"], ell / math.sqrt(12)) < TOL
    assert rel(x["ba_sq"], (x["b"] / x["a"]) ** 2) < TOL and rel(x["ba_sq_rho_sq"], (x["b"] / x["a"]) ** 4) < TOL


def test_ns_input_stats_with_a_zero_singular_value():
    C = torch.zeros(3, 5)
    C[0, 0], C[1, 1] = 2.0, 1.0
    x = E.ns_input_stats(C, ns_like_36)
    assert x["s_min"] == 0.0 and (x["a"], x["b"], x["note"]) == (None, None, "s_min<=0")
    assert x["ba_sq"] is None and x["n_nonpositive"] == 1 and x["n_below_1e3"] == 1
    assert x["s_q001"] is not None and x["s_q01"] is not None and x["ell"] > 0


def test_tba2_variant_null_when_a_matrix_has_no_gain():
    groups, weights, _ = hand_inputs(seed=5)
    sums = E.MuonHSums.from_groups(groups, 64, group_dtype=F64)
    ok = [dict(a=0.99, b=1.01), dict(a=0.98, b=1.0)]
    est = E.muonh_estimates(sums, weights, 0.95, 3, ns=ok)
    t = [(1.01 / 0.99) ** 2, (1.0 / 0.98) ** 2]
    want = sum(m["c"] * (m["D0"] - tl * abs(m["ip"]) * m["wn"]) for m, tl in zip(est["matrices"], t))
    assert rel(est["muonh"]["D0"]["tba2"]["DT"], want) < TOL
    est = E.muonh_estimates(sums, weights, 0.95, 3, ns=[ok[0], dict(a=None, b=None)])
    assert est["muonh"]["D0"]["tba2"]["DT"] is None and "a or b null for m1" in est["muonh"]["D0"]["tba2"]["note"]


# ----------------------------------------------------------------------------- 8. orientation and c_l

def test_orientation_and_c():
    assert E.transposed((3072, 768)) and not E.transposed((768, 3072)) and not E.transposed((768, 768))
    assert E.scale_c((3072, 768)) == 2.0
    assert E.scale_c((768, 768)) == 1.0 and E.scale_c((768, 3072)) == 1.0
    g = torch.zeros(3072, 768)
    assert E.orient(g).shape == (768, 3072) and E.orient(g.mT).shape == (768, 3072)


# ----------------------------------------------------------------------------- 9. negative eigenvalues

@pytest.mark.parametrize("lo,invalid", [(-1.01e-10, True), (-1e-10, False), (-0.99e-10, False), (0.0, False)])
def test_negative_eigenvalue_threshold(lo, invalid):
    rho, ratio, bad = E.eig_check(torch.diag(torch.tensor([1.0, 0.25, lo], dtype=F64)))
    assert bad == invalid and rel(rho, 1.5) < 1e-6 and ratio == pytest.approx(lo, rel=TOL, abs=1e-30)


def test_negative_eigenvalue_marks_the_matrix_without_exception():
    p = nn.Parameter(torch.randn(3, 5, dtype=F64))
    c = E.GroupCollector([p], 2, method="muonh", group_dtype=F64)
    g = torch.arange(15, dtype=F64).reshape(3, 5) / 8
    p.grad = g.clone()
    c.after_microbatch(0)
    p.grad = p.grad + g
    c.after_microbatch(1)  # g_0 = g_1: the centred sums are exactly 0, so C_row = 64 S_row
    for lo, invalid in [(-1.01e-10, True), (-0.99e-10, False)]:
        c.sums.S_row[0] = torch.diag(torch.tensor([1.0, 0.5, lo], dtype=F64)) / 64
        est = E.muonh_estimates(c.sums, [p], 0.95, 3)
        m = est["matrices"][0]
        assert m["invalid"] == invalid and est["invalid"] == invalid
        assert m["eig_ratio_row"] == pytest.approx(lo, rel=TOL) and m["eig_ratio_col"] == 0.0
