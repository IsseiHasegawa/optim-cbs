"""Spec 13-2 sec. 12: the additions to the shared CBS estimators (scripts/track3_cbs_probe.py) against hand computations,
the Helmert contrasts, 13-1's values, known covariances, the probe inside a training loop (which must not change), the
Algorithm 1 rules, the probe's data, the token interval, the width of stage 2, the records, the batched decompositions
and the SHA-256 of the files that must not change. CPU, float64, no GPU, no network."""
import copy
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402

F64 = torch.float64
SHAPES = [(3, 5), (6, 4)]  # the second has more rows than columns, so it is turned
TOL = 1e-12
# tr C^{1/2} from eigenvalues of a rank-deficient matrix: its zero eigenvalues come out as +-1e-16 lambda_max and
# their square roots (about 1e-8 sqrt(lambda_max) each) remain; the full-rank side is exact to TOL
RANK_DEF_TOL = 1e-6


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


def hand_inputs(seed=0, R=4, shapes=SHAPES):
    gen = torch.Generator().manual_seed(seed)
    mean = [torch.randn(s, generator=gen, dtype=F64) for s in shapes]
    groups = [[m + 0.3 * torch.randn(m.shape, generator=gen, dtype=F64) for m in mean] for _ in range(R)]
    weights = [torch.randn(s, generator=gen, dtype=F64) for s in shapes]
    return groups, weights


def hand_rho(groups, l, R, b):
    """(tr C_row^{1/2}, tr C_col^{1/2}) by hand: C = (b/(R-1)) X X^T with X the centred groups side by side (row) or
    stacked (column), so tr C^{1/2} = sqrt(b/(R-1)) |X|_S1, from singular values (no eigenvalues)."""
    g = [o(groups[j][l]) for j in range(R)]
    G = sum(g) / R
    f = math.sqrt(b / (R - 1))
    return f * nuc(torch.cat([x - G for x in g], dim=1)), f * nuc(torch.cat([x - G for x in g], dim=0))


def kappa_hand(beta, K):
    w = [1 - beta ** 2] + [(1 - beta) * beta ** (k + 1) for k in range(1, K)]
    return sum((x / sum(w)) ** 2 for x in w)


# ----------------------------------------------------------------------------- 1. hand computation, R = 4

@pytest.mark.parametrize("gram", ["auto", "never"])
def test_hand_computation_r4(gram):
    R, b, beta, K = 4, 8, 0.95, 7
    B = R * b
    groups, weights = hand_inputs()
    sums = P.MuonHSums2.from_groups(groups, b, gram=gram)
    est = P.composite2(P.matrix_values2(sums, weights), R, b, beta, K)
    kappa = kappa_hand(beta, K)
    N = Ns1 = 0.0
    D = dict(up=0.0, lo=0.0, d0t0=0.0, dit0=0.0)
    sD0 = sDi = rad_up_c = rad_lo_c = tr_sum = f2 = 0.0
    for l, shape in enumerate(SHAPES):
        g = [o(groups[j][l]) for j in range(R)]
        G = sum(g) / R
        GA, GB = (g[0] + g[1]) / 2, (g[2] + g[3]) / 2
        C_row = (b / (R - 1)) * sum((x - G) @ (x - G).mT for x in g)
        rho_row, rho_col = hand_rho(groups, l, R, b)
        D0 = nuc(G)
        Di = 0.5 * (float((GA * polar_hand(GB)).sum()) + float((GB * polar_hand(GA)).sum()))
        W = o(weights[l])
        w_hat = W / W.norm()
        ip_a, ip_b, ip = float((w_hat * GA).sum()), float((w_hat * GB).sum()), float((w_hat * G).sum())
        wn = nuc(w_hat)
        c = math.sqrt(max(1, shape[0] / shape[1]))
        m = est["matrices"][l]
        assert m["transposed"] == (shape[0] > shape[1]) and m["col_method"] == "direct"
        for key, v in dict(rho_row=rho_row, rho_col=rho_col, nu=min(rho_row, rho_col), D0=D0, Di=Di, ip_A=ip_a,
                           ip_B=ip_b, ip=ip, wn=wn, c=c, tr_row=float(C_row.trace()), tr_col=float(C_row.trace()),
                           frob_sq=float((G * G).sum())).items():
            assert rel(m[key], v) < TOL, (l, key, m[key], v)
        assert not m["invalid"]
        rad_up = math.sqrt(max(ip_a * ip_b, 0.0)) * wn
        rad_lo = abs(ip) * wn
        N += c * min(rho_row, rho_col)
        Ns1 += rho_row
        D["up"] += c * (D0 - rad_up)
        D["lo"] += c * (Di - rad_lo)
        D["d0t0"] += c * D0
        D["dit0"] += c * Di
        sD0 += D0
        sDi += Di
        rad_up_c += c * rad_up
        rad_lo_c += c * rad_lo
        tr_sum += float(C_row.trace())
        f2 += float((G * G).sum())
    assert rel(est["N"], N) < TOL and rel(est["N_s1"], Ns1) < TOL and rel(est["kappa_w"], kappa) < TOL
    for form, d in D.items():
        assert d > 0
        e = est["muonh"][form]
        assert rel(e["D"], d) < TOL and e["note"] is None
        assert rel(e["b_core_seq"], N ** 2 / d ** 2) < TOL
        assert rel(e["b_muonh_seq"], kappa * N ** 2 / d ** 2) < TOL
        assert rel(e["b_muonh_tokens"], 1024 * kappa * N ** 2 / d ** 2) < TOL
    assert rel(est["width"], D["up"] ** 2 / D["lo"] ** 2) < TOL  # B(lo) / B(up)
    assert rel(est["radial"]["up"], rad_up_c) < TOL and rel(est["radial"]["lo"], rad_lo_c) < TOL
    assert rel(est["radial"]["up_over_d0"], rad_up_c / D["d0t0"]) < TOL
    assert rel(est["radial"]["lo_over_di"], rad_lo_c / D["dit0"]) < TOL
    assert rel(est["s1"]["d0"]["b_s1_seq"], Ns1 ** 2 / sD0 ** 2) < TOL
    assert rel(est["s1"]["di"]["b_s1_seq"], Ns1 ** 2 / sDi ** 2) < TOL
    assert rel(est["simple"]["b_simple_seq"], tr_sum / f2) < TOL
    assert rel(est["simple"]["b_simple_corr_seq"], tr_sum / (f2 - tr_sum / B)) < TOL
    assert est["B_seq"] == B and est["B_tokens"] == B * 1024 and not est["invalid"]


def test_rad_up_is_zero_when_the_halves_disagree_in_sign():
    mats = [dict(name="a", c=1.0, nu=1.0, rho_row=1.0, D0=2.0, Di=1.5, ip_A=0.5, ip_B=-0.5, ip=0.0, wn=3.0,
                 tr_row=1.0, frob_sq=1.0, invalid=False)]
    est = P.composite2(mats, 4, 8, 0.95, 3)
    assert est["radial"]["up"] == 0.0 and est["muonh"]["up"]["D"] == 2.0 and est["muonh"]["lo"]["D"] == 1.5


def test_odd_r_is_rejected():
    with pytest.raises(ValueError):
        P.MuonHSums2(SHAPES, 3, 8)
    with pytest.raises(ValueError):
        P.MuonHSums2(SHAPES, 4, 8, gram="sometimes")


# ----------------------------------------------------------------------------- 2. Helmert contrasts

HELMERT_SHAPES = [(3, 5), (6, 4), (3, 9)]  # (3, 9) at R = 4: (R - 1) m = n, both sides full rank


@pytest.mark.parametrize("R", [2, 4, 6])
def test_helmert_contrasts_are_the_centred_scatter(R):
    groups, _ = hand_inputs(seed=2, R=R, shapes=HELMERT_SHAPES)
    sums = P.MuonHSums2.from_groups(groups, 8, gram="always")
    for l in range(len(HELMERT_SHAPES)):
        g = [o(groups[j][l]) for j in range(R)]
        d = [x - g[0] for x in g]
        dbar = sum(d) / R
        Y = sums.Y[l]
        assert Y.shape == (R - 1,) + tuple(g[0].shape)
        assert mat_close((Y @ Y.mT).sum(0), sum((x - dbar) @ (x - dbar).mT for x in d))
        assert mat_close((Y.mT @ Y).sum(0), sum((x - dbar).mT @ (x - dbar) for x in d))
        assert sums.S_col[l] is None


@pytest.mark.parametrize("R", [2, 4, 6])
def test_gram_and_direct_column_sides_agree(R):
    b = 8
    groups, weights = hand_inputs(seed=3, R=R, shapes=HELMERT_SHAPES)
    vals = {g: P.matrix_values2(P.MuonHSums2.from_groups(groups, b, gram=g), weights)
            for g in ("always", "never", "auto")}
    for l, shape in enumerate(HELMERT_SHAPES):
        m, n = sorted(shape)
        _, rho_col = hand_rho(groups, l, R, b)
        gram, direct, auto = (vals[g][l] for g in ("always", "never", "auto"))
        assert (gram["col_method"], direct["col_method"]) == ("gram", "direct")
        assert rel(gram["tr_col"], direct["tr_col"]) < TOL and rel(gram["tr_col"], gram["tr_row"]) < TOL
        # each side is exact where it is full rank; "auto" always takes that side
        assert rel(gram["rho_col"], rho_col) < (TOL if (R - 1) * m <= n else RANK_DEF_TOL)
        assert rel(direct["rho_col"], rho_col) < (TOL if (R - 1) * m >= n else RANK_DEF_TOL)
        assert rel(gram["rho_col"], direct["rho_col"]) < (TOL if (R - 1) * m == n else RANK_DEF_TOL)
        assert rel(auto["rho_col"], rho_col) < TOL
        assert auto["col_method"] == ("gram" if (R - 1) * m < n else "direct")
        assert not gram["invalid"] and not direct["invalid"]


def test_auto_choice_at_the_boundary():
    assert P.col_method((2, 7), 4) == "gram"  # (R - 1) m = 6 < 7
    assert P.col_method((2, 6), 4) == "direct"  # 6 = 6
    assert P.col_method((2, 5), 4) == "direct"
    assert P.col_method((7, 2), 4) == "gram"  # turned to 2 x 7
    for R, want in [(2, "gram"), (4, "gram"), (6, "direct"), (1024, "direct")]:
        assert P.col_method((768, 3072), R) == want and P.col_method((3072, 768), R) == want
    assert P.col_method((768, 768), 2) == "direct"
    assert P.col_method((768, 768), 2, "always") == "gram" and P.col_method((768, 3072), 2, "never") == "direct"
    with pytest.raises(ValueError):
        P.col_method((2, 7), 4, "maybe")


# ----------------------------------------------------------------------------- 3. the same values as 13-1

@pytest.mark.parametrize("R,gram", [(2, "never"), (2, "auto"), (4, "auto"), (4, "never"), (6, "auto")])
def test_same_values_as_13_1(R, gram):
    b, beta, K = 8, 0.95, 5
    groups, weights = hand_inputs(seed=4, R=R)
    old = E.muonh_estimates(E.MuonHSums.from_groups(groups, b, jackknife=False), weights, beta, K)
    sums = P.MuonHSums2.from_groups(groups, b, gram=gram)
    new = P.composite2(P.matrix_values2(sums, weights), R, b, beta, K)
    for l, (a, c) in enumerate(zip(old["matrices"], new["matrices"])):
        for key in ("nu", "rho_row", "D0", "Di", "ip", "wn", "tr_row", "tr_col", "frob_sq"):
            assert rel(c[key], a[key]) < TOL, (l, key)
        m, n = sorted(SHAPES[l])
        # 13-1 always takes the direct column side; it is rank deficient when (R - 1) m < n
        assert rel(c["rho_col"], a["rho_col"]) < (TOL if (R - 1) * m >= n else RANK_DEF_TOL)
    pairs = [(new["muonh"]["d0t0"], old["muonh"]["D0"]["t0"]), (new["muonh"]["dit0"], old["muonh"]["Di"]["t0"]),
             (new["muonh"]["lo"], old["muonh"]["Di"]["t1"])]
    for a, c in pairs:
        assert rel(a["D"], c["DT"]) < TOL
        for key in ("b_core_seq", "b_muonh_seq", "b_muonh_tokens"):
            assert rel(a[key], c[key]) < TOL
    assert rel(new["s1"]["d0"]["b_s1_seq"], old["s1"]["D0"]["b_s1_seq"]) < TOL
    assert rel(new["s1"]["di"]["b_s1_seq"], old["s1"]["Di"]["b_s1_seq"]) < TOL
    for key in ("N", "N_s1", "kappa_w", "kappa_stationary"):
        assert rel(new[key], old[key]) < TOL
    for key in ("b_simple_seq", "b_simple_corr_seq"):
        assert rel(new["simple"][key], old["simple"][key]) < TOL
    if gram == "never":  # MuonHSums2 also serves 13-1's estimate unchanged
        again = E.muonh_estimates(sums, weights, beta, K)
        assert rel(again["muonh"]["Di"]["t1"]["b_muonh_seq"], old["muonh"]["Di"]["t1"]["b_muonh_seq"]) < TOL


# ----------------------------------------------------------------------------- 4. units and feed_many

def draw_microbatch(G, Lr, Mc, gen, mb):
    """The gradient of a microbatch of the summed loss: the sum of mb per-sequence gradients G + Lr Z Mc^T."""
    Z = torch.randn(mb, *G.shape, generator=gen, dtype=F64)
    return (G + Lr @ Z @ Mc.mT).sum(0)


@pytest.mark.parametrize("k", [1, 8])
def test_units_covariance_converges(k):
    gen = torch.Generator().manual_seed(5)
    m, n, mb_seq, R = 4, 6, 8, 512
    Lr = torch.randn(m, m, generator=gen, dtype=F64)
    Mc = torch.randn(n, n, generator=gen, dtype=F64)
    G = 0.05 * torch.randn(m, n, generator=gen, dtype=F64)
    sums = P.MuonHSums2([(m, n)], R, mb_seq * k)
    assert sums.b == 8 * k
    used = P.feed(sums, ([draw_microbatch(G, Lr, Mc, gen, mb_seq)] for _ in range(R * k)), k, mb_seq)
    assert used == R * k and sums.count == R
    sigma_row = float((Mc @ Mc.mT).trace()) * Lr @ Lr.mT  # per sequence
    dG = (sums.sum_a[0] + sums.sum_b[0]) / R - sums.shift[0]
    C_row = (sums.b / (R - 1)) * (sums.S_row[0] - R * dG @ dG.mT)
    assert float((C_row - sigma_row).norm() / sigma_row.norm()) < 0.15
    v = P.matrix_values2(sums, [torch.randn(m, n, generator=gen, dtype=F64)])[0]
    assert abs(v["tr_row"] / float(sigma_row.trace()) - 1) < 0.1 and abs(v["tr_col"] / v["tr_row"] - 1) < TOL


def same_sums(a, b):
    keys = ("shift", "S_row", "S_col", "sum_a", "sum_b", "Y")
    return all((x is None and y is None) or torch.equal(x, y)
               for key in keys for x, y in zip(getattr(a, key), getattr(b, key))) and a.count == b.count


def microbatches(n, seed=6, shapes=SHAPES):
    gen = torch.Generator().manual_seed(seed)
    return [[torch.randn(s, generator=gen, dtype=F64) for s in shapes] for _ in range(n)]


def test_feed_many_matches_separate_sums():
    mbs = microbatches(16)
    fine, coarse = P.MuonHSums2(SHAPES, 16, 8), P.MuonHSums2(SHAPES, 2, 64)
    assert P.feed_many([(fine, 1), (coarse, 8)], iter(mbs), 8) == 16
    fine2, coarse2 = P.MuonHSums2(SHAPES, 16, 8), P.MuonHSums2(SHAPES, 2, 64)
    P.feed(fine2, iter(mbs), 1, 8)
    P.feed(coarse2, iter(mbs), 8, 8)
    assert same_sums(fine, fine2) and same_sums(coarse, coarse2)
    # the groups of 8 are the sums of the microbatches over b = 64
    assert mat_close(coarse.shift[0], sum(x[0] for x in mbs[:8]) / 64)


def test_feed_many_rejects_too_many_too_few_and_a_wrong_b():
    with pytest.raises(ValueError, match="already has"):
        P.feed_many([(P.MuonHSums2(SHAPES, 2, 64), 8)], iter(microbatches(17)), 8)
    with pytest.raises(ValueError, match="15 microbatches"):
        P.feed_many([(P.MuonHSums2(SHAPES, 2, 64), 8)], iter(microbatches(15)), 8)
    with pytest.raises(ValueError, match="is not k = 8"):
        P.feed_many([(P.MuonHSums2(SHAPES, 2, 8), 8)], iter(microbatches(16)), 8)


# ----------------------------------------------------------------------------- 5. probe_grads and run_probe

V, SEQ_LEN = 11, 6


class TinyLM(nn.Module):
    """A token model called as #36's GPT: model(inputs, targets) returns the summed cross entropy."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, 4)
        self.fc = nn.Linear(4, 12, bias=False)  # (12, 4): turned
        self.proj = nn.Linear(12, 4, bias=False)
        self.head = nn.Linear(4, V, bias=False)  # trained, not estimated

    def forward(self, inputs, targets):
        x = self.embed(inputs)
        x = x + self.proj(torch.tanh(self.fc(x)))
        logits = self.head(x)
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


def tiny():
    torch.manual_seed(0)
    model = TinyLM().to(F64)
    return model, [model.fc.weight, model.proj.weight], ["fc", "proj"]


def tokens(n_seq, seed):
    gen = torch.Generator().manual_seed(seed)
    buf = torch.randint(0, V, (n_seq * SEQ_LEN + 1,), generator=gen)
    return buf[:-1].to(torch.int32).view(n_seq, SEQ_LEN), buf[1:].view(n_seq, SEQ_LEN)


def snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def test_probe_grads_match_separate_gradients():
    model, params, names = tiny()
    x, y = tokens(8, 1)
    separate = [torch.autograd.grad(model(x[i:i + 2], y[i:i + 2]), params) for i in range(0, 8, 2)]
    got = list(P.probe_grads(model, params, x, y, 2, names=names))
    assert len(got) == 4
    for g, s in zip(got, separate):
        for a, c in zip(g, s):
            assert a.dtype == F64 and a.shape == c.shape and mat_close(a, c)
    assert all(p.grad is None for p in model.parameters())


def probe(model, params, names, x, y, **kw):
    return P.run_probe(model, params, names, x, y, mb_seq=kw.pop("mb_seq", 2), weights=params, beta=0.95, K=3, **kw)


def test_run_probe_values_and_no_change():
    model, params, names = tiny()
    x, y = tokens(8, 2)
    before, rng = snapshot(model), torch.get_rng_state()
    est = probe(model, params, names, x, y)
    assert all(torch.equal(a, b) for a, b in zip(before, snapshot(model)))
    assert torch.equal(rng, torch.get_rng_state())  # no random numbers drawn
    assert all(p.grad is None for p in model.parameters())
    # the same values from the separately computed microbatch gradients
    groups = [[g / 2 for g in torch.autograd.grad(model(x[i:i + 2], y[i:i + 2]), params)] for i in range(0, 8, 2)]
    want = P.composite2(P.matrix_values2(P.MuonHSums2.from_groups(groups, 2), params), 4, 2, 0.95, 3)
    assert rel(est["muonh"]["up"]["D"], want["muonh"]["up"]["D"]) < TOL and rel(est["N"], want["N"]) < TOL
    assert est["R"] == 4 and est["b"] == 2 and est["B_seq"] == 8
    assert set(est["seconds"]) == {"forward_backward", "copy_accumulate", "decomposition", "estimate", "total"}
    assert est["seconds"]["forward_backward"] > 0 and est["seconds"]["decomposition"] > 0
    k2 = probe(model, params, names, x, y, mb_seq=2, k=2)
    assert (k2["R"], k2["b"]) == (2, 4)


def test_first_call_per_model_and_microbatch_shape():
    model, params, names = tiny()
    x, y = tokens(8, 3)
    assert probe(model, params, names, x, y)["first_call"] is True
    assert probe(model, params, names, x, y)["first_call"] is False
    assert probe(model, params, names, x, y, mb_seq=1)["first_call"] is True
    other, p2, n2 = tiny()
    assert probe(other, p2, n2, x, y)["first_call"] is True


def test_held_p_grad_stops_the_probe_and_is_left_alone():
    model, params, names = tiny()
    x, y = tokens(8, 4)
    held = torch.full_like(model.head.weight, 0.5)
    model.head.weight.grad = held
    with pytest.raises(P.ProbeError, match="p.grad is not None"):
        probe(model, params, names, x, y)
    assert model.head.weight.grad is held and torch.equal(held, torch.full_like(held, 0.5))
    assert all(p.grad is None for n, p in model.named_parameters() if n != "head.weight")


def test_p_grad_none_after_an_exception_with_gradients_held():
    model, params, names = tiny()
    x, y = tokens(8, 5)
    before = snapshot(model)
    calls = []

    def poison(g):  # the third backward gives fc an infinite gradient, while every p.grad is set
        calls.append(1)
        return g * math.inf if len(calls) == 3 else g
    h = model.fc.weight.register_hook(poison)
    with pytest.raises(P.ProbeError, match="fc in microbatch 2 is not finite"):
        probe(model, params, names, x, y)
    h.remove()
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, snapshot(model)))


def test_p_grad_none_after_an_exception_in_the_sums(monkeypatch):
    model, params, names = tiny()
    x, y = tokens(8, 6)

    def boom(self, grads):
        raise MemoryError("no room")
    monkeypatch.setattr(P.MuonHSums2, "add_group", boom)
    with pytest.raises(MemoryError):
        probe(model, params, names, x, y)
    assert all(p.grad is None for p in model.parameters())


def test_nan_loss_stops_the_probe():
    model, params, names = tiny()
    x, y = tokens(8, 7)
    with torch.no_grad():
        model.head.weight[0, 0] = math.nan
    with pytest.raises(P.ProbeError, match="the loss of microbatch 0"):
        probe(model, params, names, x, y)
    assert all(p.grad is None for p in model.parameters())


def train_tiny(tmp_path, with_probe, steps=4, n_mb=2, shards=None):
    model, params, names = tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    rec = P.ProbeRecorder(tmp_path, P.PROBE_FILE) if with_probe else None
    tracker = E.Alg1Tracker(P.PROBE_KEYS)
    blocks = P.probe_blocks(P.reserved_shards(shards), seqs=8, seq_len=SEQ_LEN) if with_probe else None
    rows = []
    for step in range(steps):
        if with_probe and step in (1, 3):  # the start of a step: every p.grad is None
            m = len(rows) + 1
            data = P.probe_data(load_shard, blocks, m, seqs=8, seq_len=SEQ_LEN)
            rows.append(rec.record_probe(model, params, names, tracker, data, step=step, tokens=step * 4, m=m,
                                         lr_mult=1.0, weights=params, beta=0.95, K=step + 1, mb_seq=2))
        x, y = tokens(n_mb * 2, 100 + step)
        for i in range(n_mb):
            model(x[2 * i:2 * i + 2], y[2 * i:2 * i + 2]).backward()
        opt.step()
        model.zero_grad(set_to_none=True)
    return snapshot(model), copy.deepcopy(opt.state_dict()), rows


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def test_probe_does_not_change_training(tmp_path):
    shards = write_shards(tmp_path / "data", [60, 60, 60])
    p0, s0, _ = train_tiny(tmp_path / "a", False)
    p1, s1, rows = train_tiny(tmp_path / "b", True, shards=shards)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert same_state(s0, s1)
    assert [r["status"] for r in rows] == ["ok", "ok"] and [r["m"] for r in rows] == [1, 2]
    assert rows[0]["block"]["index"] == 0 and rows[1]["block"]["index"] == 1
    assert rows[0]["first_call"] is True and rows[1]["first_call"] is False


# ----------------------------------------------------------------------------- 6. Algorithm 1

def point_mats(D0=2.0, Di=1.5, ip_a=0.1, ip_b=0.1, ip=0.1, wn=1.0):
    return [dict(name="a", c=1.0, nu=1.0, rho_row=1.2, D0=D0, Di=Di, ip_A=ip_a, ip_B=ip_b, ip=ip, wn=wn,
                 tr_row=1.0, frob_sq=1.0, invalid=False)]


def test_alg1_terms2():
    est = P.composite2(point_mats(), 4, 8, 0.95, 5)
    terms = P.alg1_terms2(est)
    assert set(terms) == set(P.PROBE_KEYS)
    kw = E.kappa_nes(0.95, 5)
    for form in P.FORMS:
        n, m, note = terms[f"muonh_{form}"]
        assert rel(n, kw * 1.0) < TOL and rel(m, est["muonh"][form]["D"] ** 2) < TOL and note is None
    assert terms["s1_d0"] == (1.2 ** 2, 2.0 ** 2, None) and terms["s1_di"] == (1.2 ** 2, 1.5 ** 2, None)
    assert rel(terms["muonh_up"][1], (2.0 - 0.1) ** 2) < TOL and rel(terms["muonh_lo"][1], (1.5 - 0.1) ** 2) < TOL


def test_null_up_is_no_estimate_and_keeps_the_ema():
    tr = E.Alg1Tracker(P.PROBE_KEYS)
    tr.update(P.alg1_terms2(P.composite2(point_mats(), 4, 8, 0.95, 5)), 1.0)
    before = {k: (tr.N[k], tr.M[k]) for k in tr.keys}
    # the halves agree on a radial term larger than D0: up has no signal, lo (|ip| small) still has
    est = P.composite2(point_mats(ip_a=3.0, ip_b=3.0), 4, 8, 0.95, 6)
    assert est["muonh"]["up"]["b_muonh_seq"] is None and est["muonh"]["up"]["note"].startswith("signal <= 0")
    assert est["width"] is None and est["muonh"]["lo"]["b_muonh_seq"] is not None
    out = tr.update(P.alg1_terms2(est), 1.0)
    up = out["muonh_up"]
    assert up["status"] == "no_estimate" and up["reasons"][0].startswith("m <= 0") and "signal <= 0" in up["reasons"][0]
    assert (up["N"], up["M"]) == before["muonh_up"] and up["b_cand_seq"] == before["muonh_up"][0] / before["muonh_up"][1]
    assert out["muonh_lo"]["status"] == "ok" and (tr.N["muonh_lo"], tr.M["muonh_lo"]) != before["muonh_lo"]


# ----------------------------------------------------------------------------- 7. data

def write_shards(folder, counts, seed=0):
    """Shards with #36's header (256 int32: magic, version, token count) and uint16 tokens below V."""
    folder.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    paths = []
    for i, n in enumerate(counts):
        path = folder / f"fineweb_train_{i:06d}.bin"
        toks = torch.randint(0, V, (n,), generator=gen, dtype=torch.int32).to(torch.uint16)
        path.write_bytes(struct.pack("<256i", P.MAGIC, P.VERSION, n, *([0] * 253)) + toks.numpy().tobytes())
        paths.append(path)
    return paths


def load_shard(file):
    """#36's _load_data_shard without pin_memory (no CUDA here)."""
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520 and header[1] == 1
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16)
        f.seek(256 * 4)
        assert f.readinto(tokens.numpy()) == 2 * num_tokens
    return tokens


def test_reserved_shards_and_blocks(tmp_path):
    paths = write_shards(tmp_path, [40, 40, 40, 25, 24])
    reserved = P.reserved_shards(list(reversed(paths)), n=2)
    assert reserved == [(3, paths[3]), (4, paths[4])]
    blocks = P.probe_blocks(reserved, seqs=2, seq_len=4)  # 8 tokens a block, 9 read
    # 25 tokens: blocks at 0, 8, 16 (16 + 9 = 25); 24 tokens: 0, 8 (16 + 9 > 24)
    assert [(b["shard"], b["pos"]) for b in blocks] == [(3, 0), (3, 8), (3, 16), (4, 0), (4, 8)]
    assert [b["index"] for b in blocks] == list(range(5))
    for b in blocks:
        assert b["pos"] + 8 + 1 <= P.header_tokens(b["file"])
    with pytest.raises(ValueError):
        P.reserved_shards(paths[:1], n=2)


def test_read_block_builds_the_training_batch(tmp_path):
    paths = write_shards(tmp_path, [40, 41])
    blocks = P.probe_blocks(P.reserved_shards(paths, n=1), seqs=2, seq_len=4)
    assert [b["pos"] for b in blocks] == [0, 8, 16, 24, 32]  # 41 tokens: the last block reads exactly 32..40
    for b in blocks:
        inputs, targets, record = P.read_block(load_shard, b, 2, 4)
        toks = load_shard(paths[1])
        buf = toks[b["pos"]:][:2 * 4 + 1]  # distributed_data_generator with one rank
        assert inputs.dtype == torch.int32 and targets.dtype == torch.int64
        assert torch.equal(inputs, buf[:-1].to(torch.int32).view(-1, 4))
        assert torch.equal(targets, buf[1:].to(torch.int64).view(-1, 4))
        raw = paths[1].read_bytes()[1024 + 2 * b["pos"]:1024 + 2 * (b["pos"] + 9)]
        assert record["sha256"] == hashlib.sha256(raw).hexdigest()
        assert (record["file"], record["pos"], record["tokens"], record["shard"]) == (str(paths[1]), b["pos"], 9, 1)
    with pytest.raises(ValueError):
        P.read_block(load_shard, blocks[0], 4, 4)  # not the block size it was cut with


def test_header_is_checked(tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(struct.pack("<256i", 12345, 1, 0, *([0] * 253)))
    with pytest.raises(ValueError, match="magic"):
        P.header_tokens(bad)
    short = tmp_path / "short.bin"
    short.write_bytes(b"\0" * 100)
    with pytest.raises(ValueError, match="header bytes"):
        P.header_tokens(short)


def test_no_overlap_and_not_reserved(tmp_path, monkeypatch):
    P.check_no_overlap(101, 101)  # equal: the training's last shard is index 100
    with pytest.raises(ValueError):
        P.check_no_overlap(102, 101)
    paths = write_shards(tmp_path, [20, 20, 20])
    reserved = P.reserved_shards(paths, n=2)
    P.assert_not_reserved(paths[0], reserved)
    with pytest.raises(ValueError, match="reserved"):
        P.assert_not_reserved(paths[2], reserved)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        P.assert_not_reserved(Path(paths[1].name), reserved)  # a relative path to the same file


def test_no_block_left_is_invalid_and_does_not_run(tmp_path):
    paths = write_shards(tmp_path / "data", [20, 20])
    blocks = P.probe_blocks(P.reserved_shards(paths, n=1), seqs=1, seq_len=SEQ_LEN)
    assert len(blocks) == 3
    data = P.probe_data(load_shard, blocks, 4, seqs=1, seq_len=SEQ_LEN)
    assert data["error"] == P.NO_BLOCK and data["inputs"] is None
    model, params, names = tiny()
    tr = E.Alg1Tracker(P.PROBE_KEYS)
    before = snapshot(model)
    row = P.ProbeRecorder(tmp_path, P.PROBE_FILE).record_probe(
        model, params, names, tr, data, step=9, tokens=0, m=4, lr_mult=1.0, weights=params, beta=0.95, K=10,
        mb_seq=1)
    assert row["status"] == "invalid" and row["reason"] == P.NO_BLOCK and row["first_call"] is None
    assert all(a["reasons"] == [f"invalid: {P.NO_BLOCK}"] for a in row["alg1"].values())
    assert all(tr.N[k] is None for k in tr.keys) and "estimates" not in row
    assert all(torch.equal(a, b) for a, b in zip(before, snapshot(model)))
    assert P.probe_data(load_shard, blocks, 0, seqs=1, seq_len=SEQ_LEN)["error"] == P.NO_BLOCK
    broken = P.probe_data(lambda f: torch.zeros(3, dtype=torch.uint16), blocks, 1, seqs=1, seq_len=SEQ_LEN)
    assert broken["error"].startswith("data: ValueError")


# ----------------------------------------------------------------------------- 8. the token interval

def test_estimate_due():
    I = P.EVAL_INTERVAL_TOKENS
    assert P.estimate_due(0, I, I) == 1  # exactly on the multiple
    assert P.estimate_due(I - 1, I, I) == 1
    assert P.estimate_due(I, I + 5, I) is None  # the multiple is the open end
    assert P.estimate_due(I, 2 * I - 1, I) is None
    assert P.estimate_due(2 * I - 1, 2 * I + 3, I) == 2
    assert P.estimate_due(0, I - 1, I) is None
    with pytest.raises(ValueError):
        P.estimate_due(I - 1, 2 * I, I)  # two multiples in one step
    with pytest.raises(ValueError):
        P.estimate_due(5, 4, I)


def test_choose_interval_rules():
    unit = P.EVAL_INTERVAL_TOKENS
    cost = {"1x": (10.0, 1e6), "4x": (5.0, 3e6)}  # 1e7 and 1.5e7 tokens of training per estimate
    worst = 1.5e7
    flat = lambda t: 1.0  # noqa: E731
    # I_10 = 3 units: 1.5e7 / 196,608,000 = 0.0763 <= 0.1 and 1.5e7 / 131,072,000 = 0.114 > 0.1
    r = P.choose_interval(cost, 3_000_000_000, flat, 0)
    assert (r["interval"], r["interval_10"], r["rule"], r["flag"]) == (3 * unit, 3 * unit, "overhead", False)
    assert r["n_points"] == 15 and rel(r["overhead"], worst / (3 * unit)) < TOL
    r = P.choose_interval(cost, 1_500_000_000, flat, 0)  # 7 points at 3 units, 11 at 2
    assert (r["interval"], r["rule"], r["n_points"], r["interval_10"]) == (2 * unit, "n_min", 11, 3 * unit)
    assert r["overhead"] > 0.1 and not r["flag"]
    r = P.choose_interval(cost, 500_000_000, flat, 0)  # 7 points even at one unit
    assert (r["interval"], r["rule"], r["n_points"], r["flag"]) == (unit, "unit_floor", 7, True)
    # the points before start_tokens and below lr_floor do not count
    lr = lambda t: 1.0 if t < 2_000_000_000 else 0.05  # noqa: E731
    r = P.choose_interval(cost, 3_000_000_000, lr, 400_000_000)
    want = sum(1 for j in range(1, 16) if j * 3 * unit >= 400_000_000 and j * 3 * unit < 2_000_000_000)
    assert want == 8 and r["rule"] == "n_min"
    n2 = sum(1 for j in range(1, 23) if 400_000_000 <= j * 2 * unit < 2_000_000_000)
    assert n2 == 12 and (r["interval"], r["n_points"]) == (2 * unit, n2)
    # an overhead of exactly max_overhead is allowed
    r = P.choose_interval([(1.0, 0.1 * 2 * unit)], 10 ** 12, flat, 0)
    assert r["interval_10"] == 2 * unit and r["overhead"] <= 0.1


# ----------------------------------------------------------------------------- 9. width of stage 2

def level_point(up, lo, lr=1.0, status="ok", d0=None, di=None):
    return dict(lr_mult=lr, status=status, estimates=dict(
        muonh=dict(up=dict(b_muonh_seq=up), lo=dict(b_muonh_seq=lo)),
        s1=dict(d0=dict(b_s1_seq=d0), di=dict(b_s1_seq=di))))


def test_level_ratio_and_width():
    x = [level_point(10.0, 40.0, d0=1.0), level_point(20.0, 60.0, d0=3.0), level_point(None, 50.0),
         level_point(1000.0, 1000.0, lr=0.05), level_point(5000.0, 5000.0, status="invalid"),
         level_point(15.0, 50.0, lr=0.1)]  # lr = eta_min is kept
    base = [level_point(5.0, 10.0, d0=1.0), level_point(5.0, 30.0, d0=1.0), dict(lr_mult=1.0, status="invalid")]
    up = P.level_ratio(x, base, "up")
    assert rel(up["ratio"], 15.0 / 5.0) < TOL
    assert (up["x"]["n"], up["x"]["n_null"], up["x"]["n_below_eta_min"], up["x"]["n_invalid"]) == (3, 1, 1, 1)
    assert up["base"]["n_invalid"] == 1
    lo = P.level_ratio(x, base, "lo")
    assert rel(lo["ratio"], 50.0 / 20.0) < TOL and lo["x"]["n_null"] == 0 and lo["x"]["n"] == 4
    w = P.level_width(x, base)
    assert w["width"] == [lo["ratio"], up["ratio"]]
    # the crossed ratios (lo of x over up of base, up of x over lo of base) lie outside: they are never formed
    assert 50.0 / 5.0 > w["width"][1] and 15.0 / 20.0 < w["width"][0]
    s1 = P.level_ratio(x, base, "s1_d0")
    assert rel(s1["ratio"], 2.0) < TOL and s1["x"]["n_null"] == 2
    assert P.level_ratio(x, [], "up")["ratio"] is None
    assert P.level_width(x, [level_point(5.0, None)])["width"] is None
    with pytest.raises(KeyError):
        P.level_ratio(x, base, "d0t0")


# ----------------------------------------------------------------------------- 10. records

def test_probe_recorder_never_overwrites(tmp_path):
    P.ProbeRecorder(tmp_path, P.PROBE_FILE).close()
    P.ProbeRecorder(tmp_path, P.TRAIN_FILE).close()
    assert (tmp_path / "cbs_probe.jsonl").exists() and (tmp_path / "cbs_train.jsonl").exists()
    with pytest.raises(FileExistsError):
        P.ProbeRecorder(tmp_path, P.PROBE_FILE)


def test_record_probe_exception_is_recorded(tmp_path, monkeypatch):
    shards = write_shards(tmp_path / "data", [60])
    blocks = P.probe_blocks(P.reserved_shards(shards, n=1), seqs=8, seq_len=SEQ_LEN)
    model, params, names = tiny()
    rec = P.ProbeRecorder(tmp_path, P.PROBE_FILE)
    tr = E.Alg1Tracker(P.PROBE_KEYS)

    def boom(*a, **kw):
        raise RuntimeError("boom in the estimate")
    monkeypatch.setattr(P, "matrix_values2", boom)
    data = P.probe_data(load_shard, blocks, 1, seqs=8, seq_len=SEQ_LEN)
    row = rec.record_probe(model, params, names, tr, data, step=3, tokens=12, m=1, lr_mult=1.0, weights=params,
                           beta=0.95, K=4, mb_seq=2)
    assert row["status"] == "invalid" and row["reason"] == "probe: RuntimeError: boom in the estimate"
    assert all(a["reasons"][0].startswith("invalid: probe: RuntimeError") for a in row["alg1"].values())
    assert set(row["seconds"]) == {"data", "forward_backward", "copy_accumulate", "decomposition", "estimate",
                                   "total"}
    assert row["seconds"]["forward_backward"] > 0 and row["first_call"] is True
    assert all(p.grad is None for p in model.parameters())
    # a block that is not m - 1
    monkeypatch.undo()
    row = rec.record_probe(model, params, names, tr, data, step=4, tokens=16, m=2, lr_mult=1.0, weights=params,
                           beta=0.95, K=5, mb_seq=2)
    assert row["status"] == "invalid" and "block 0 given for point m = 2" in row["reason"]
    rec.close()
    lines = [json.loads(x) for x in (tmp_path / "cbs_probe.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in lines] == ["cbs_probe"] * 2 and lines[0]["block"]["sha256"]


def test_record_probe_ok_row(tmp_path):
    shards = write_shards(tmp_path / "data", [60])
    blocks = P.probe_blocks(P.reserved_shards(shards, n=1), seqs=8, seq_len=SEQ_LEN)
    model, params, names = tiny()
    tr = E.Alg1Tracker(P.PROBE_KEYS)
    data = P.probe_data(load_shard, blocks, 1, seqs=8, seq_len=SEQ_LEN)
    row = P.ProbeRecorder(tmp_path, P.PROBE_FILE).record_probe(
        model, params, names, tr, data, step=3, tokens=12, m=1, lr_mult=1.0, weights=params, beta=0.95, K=4, mb_seq=2)
    assert row["status"] == "ok" and row["reason"] is None
    assert (row["R"], row["b"], row["B_probe_seq"], row["B_probe_tokens"], row["mb_seq"], row["k"]) == (
        4, 2, 8, 8 * 1024, 2, 1)
    assert rel(row["kappa"]["kappa_w"], E.kappa_nes(0.95, 4)) < TOL
    assert set(row["alg1"]) == set(P.PROBE_KEYS) == set(row["alg1_terms"])
    assert [m["name"] for m in row["matrices"]] == names and row["matrices"][0]["col_method"] in ("gram", "direct")
    assert set(row["estimates"]["muonh"]) == set(P.FORMS) and set(row["estimates"]["s1"]) == set(P.S1_FORMS)
    assert row["estimates"]["muonh"]["up"]["b_muonh_seq"] is not None and row["alg1"]["muonh_up"]["status"] == "ok"
    assert row["seconds"]["data"] >= 0 and row["seconds"]["total"] >= row["seconds"]["data"]
    json.dumps(row)


def test_record_probe_odd_r_is_invalid(tmp_path):
    shards = write_shards(tmp_path / "data", [60])
    blocks = P.probe_blocks(P.reserved_shards(shards, n=1), seqs=6, seq_len=SEQ_LEN)
    model, params, names = tiny()
    data = P.probe_data(load_shard, blocks, 1, seqs=6, seq_len=SEQ_LEN)
    row = P.ProbeRecorder(tmp_path, P.PROBE_FILE).record_probe(
        model, params, names, E.Alg1Tracker(P.PROBE_KEYS), data, step=0, tokens=0, m=1, lr_mult=1.0,
        weights=params, beta=0.95, K=1, mb_seq=2)
    assert row["status"] == "invalid" and "R = 3" in row["reason"]
    assert all(p.grad is None for p in model.parameters())


class Toy(nn.Module):
    """13-1's test model (tests/test_cbs_estimators.py, sec. 4)."""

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


def train_toy(hook, tmp_path=None, steps=3, n_mb=4):
    torch.manual_seed(0)
    model = Toy().to(F64)
    params = [model.fc.weight, model.proj.weight]
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    tracker = E.Alg1Tracker(P.PROBE_KEYS)
    rec = P.ProbeRecorder(tmp_path, P.TRAIN_FILE) if hook else None
    grads, rows = [], []
    for step in range(steps):
        c = P.collector_v2(params, n_mb, names=["fc", "proj"]) if hook else None
        for i, (x, y) in enumerate(toy_data(n_mb, seed=step)):
            model(x, y).backward()
            if hook:
                c.after_microbatch(i)
        if hook:
            mom = [opt.state[p].get("momentum_buffer", torch.zeros_like(p)) for p in params]
            rows.append(rec.record_train(c, tracker, step=step, tokens=step * n_mb * 64, lr_mult=1.0, weights=params,
                                         beta=0.9, K=step + 1, ns_fn=ns_like_36,
                                         ns_sources=[(p.grad, m) for p, m in zip(params, mom)]))
        grads.append([p.grad.clone() for p in model.parameters()])
        opt.step()
        model.zero_grad(set_to_none=True)
    return snapshot(model), grads, copy.deepcopy(opt.state_dict()), rows


@pytest.mark.parametrize("n_mb", [2, 4])
def test_collector_v2_does_not_change_training(n_mb, tmp_path):
    p0, g0, s0, _ = train_toy(False, n_mb=n_mb)
    p1, g1, s1, rows = train_toy(True, tmp_path, n_mb=n_mb)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert all(torch.equal(a, b) for ga, gb in zip(g0, g1) for a, b in zip(ga, gb))
    assert same_state(s0, s1)
    # fc turned to 4 x 12: (R - 1) 4 < 12 only at R = 2
    want = "gram" if n_mb == 2 else "direct"
    for r in rows:
        assert r["kind"] == "cbs_train" and r["status"] != "invalid" and r["R"] == n_mb and r["b"] == 64
        assert [m["col_method"] for m in r["matrices"]] == [want, want] and len(r["ns"]) == 2
        assert set(r["seconds"]) == {"collect", "estimate", "decomposition", "ns", "total"}
    lines = (tmp_path / "cbs_train.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_collector_v2_values_match_the_groups():
    torch.manual_seed(0)
    model = Toy().to(F64)
    params = [model.fc.weight, model.proj.weight]
    data = toy_data(4)
    separate = [torch.autograd.grad(model(x, y), params) for x, y in data]
    c = P.collector_v2(params, 4, k=2)
    for i, (x, y) in enumerate(data):
        model(x, y).backward()
        c.after_microbatch(i)
    assert c.check_complete() is None and isinstance(c.sums, P.MuonHSums2) and (c.R, c.b) == (2, 128)
    groups = [[sum(separate[i][l] for i in (2 * j, 2 * j + 1)) / 128 for l in range(2)] for j in range(2)]
    want = P.MuonHSums2.from_groups(groups, 128)
    for key in ("shift", "S_row", "sum_a", "sum_b", "Y"):
        for x, y in zip(getattr(c.sums, key), getattr(want, key)):
            assert (x is None and y is None) or mat_close(x, y)


def test_collector_v2_odd_r_is_recorded(tmp_path):
    p0, _, _, _ = train_toy(False, n_mb=3)
    p1, _, _, rows = train_toy(True, tmp_path, n_mb=3)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert all(r["status"] == "invalid" and r["reason"].startswith("collector: ValueError: R = 3") for r in rows)


def test_record_train_exception_is_recorded(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("boom in the estimate")
    monkeypatch.setattr(P, "composite2", boom)
    p0, _, _, _ = train_toy(False)
    p1, _, _, rows = train_toy(True, tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert all(r["status"] == "invalid" and r["reason"] == "estimate: RuntimeError: boom in the estimate"
               for r in rows)


# ----------------------------------------------------------------------------- 11. batched decompositions

@pytest.mark.parametrize("R", [2, 4])
def test_batched_matches_one_matrix_at_a_time(R):
    shapes = [(3, 5), (3, 5), (5, 3), (6, 4), (4, 6), (2, 7), (2, 7), (4, 4), (4, 4)]
    groups, weights = hand_inputs(seed=8, R=R, shapes=shapes)
    sums = P.MuonHSums2.from_groups(groups, 8)
    timer_b, timer_s = E.Timer(), E.Timer()
    batched = P.matrix_values2(sums, weights, timer=timer_b, batched=True)
    single = P.matrix_values2(sums, weights, timer=timer_s, batched=False)
    assert {m["col_method"] for m in batched} == {"gram", "direct"}
    for a, c in zip(batched, single):
        assert a.keys() == c.keys()
        for key, v in c.items():
            if isinstance(v, float):
                assert v == a[key] or rel(a[key], v) < TOL, (key, a[key], v)
            else:
                assert a[key] == v, key
    assert timer_b.seconds["svd"] > 0 and timer_s.seconds["svd"] > 0
    # the one-at-a-time path is 13-1's own eig_check
    m = single[0]
    G, C_row, _ = E.covariances(E.MuonHSums.from_groups(groups, 8, jackknife=False), 0)
    assert rel(m["rho_row"], E.eig_check(C_row)[0]) < TOL and rel(m["D0"], E.nuclear(G)) < TOL


# ----------------------------------------------------------------------------- 12. SHA-256 of the files that do not change

SHA = {
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
    "scripts/track3_gns_probe.py": "bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py": "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "third_party/modded_nanogpt/track3_12_muonw.py": "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "tests/test_cbs_estimators.py": "4856028f5c843e0bf39081bea8164ee3fdac2440741fc6ff41ead06eebb2dc85",
}


@pytest.mark.parametrize("path", sorted(SHA))
def test_sha256_unchanged(path):
    assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == SHA[path]


def test_module_imports_no_training_code():
    src = (REPO / "scripts" / "track3_cbs_probe.py").read_text()
    imports = [x.split()[1] for x in src.splitlines() if x.startswith(("import ", "from "))]
    assert set(imports) <= {"hashlib", "json", "math", "struct", "time", "weakref", "pathlib", "torch",
                            "track3_cbs_estimators"}
