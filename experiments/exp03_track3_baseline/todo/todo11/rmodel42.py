"""spec 13-3 (the 4.2 check, claude/prepB2_decisions_2026-10-28.md sec. 4 and 6): the synthetic model's predictions at one
point, for the layout of the GPU check. The fitted population of calib_<orient>.json (Q4 doc 4.1, revised 20:41 EDT):
per oriented matrix m x n (m <= n), noise of one sequence a_i Z_ij b_j (a_i^2 ~ i^-alpha_r, b_j^2 ~ j^-alpha_c, scaled to
tr_c), signal G with singular values sigma_k^2 ~ k^-gamma (scaled to g_frob_sq), oriented at random (Haar U, V drawn as
calib.py draws them: one default_rng(20261027) stream, U then V for each matrix in order) or aligned (diagonal).

Layout (as the GPU check): 16 halves of 4,096 sequences (noise means H_0..H_15); probe q = (H_2q + H_2q+1) / 2, 8,192
sequences, q = 0..7; the reference = the mean of the 8 probes (65,536 sequences), its halves = probes 0-3 and 4-7 (TODO7's
HALF_A / HALF_B); the R checks of TODO7 = the first 16,384 (probes 0-1) and 32,768 (probes 0-3) sequences.
Per draw, sums over the 72 matrices weighted by c_l = sqrt(max(1, out/in)) of the original shape ("_c", MuonH) and
unweighted ("_s1", the S1 control): D0 of each probe, of the reference and of the two checks; on draw 0 only, Di of the
first `di_probes` probes (halves H_2q, H_2q+1) and of the reference (halves 32,768); ||G||_S1.
The numerator needs no simulation: under the Gaussian model the per-sequence covariance estimate of R groups of b
sequences is the sample covariance of R i.i.d. N(0, C) draws whatever b is, so its expectation at R = 1024 is the same
for the probe (b = 8) and the reference (b = 64): the model's numerator ratio is 1.
polar: eigh of X X^T (m x m), with the SVD instead when the smallest eigenvalue is below 1e-12 of the largest (the eigh
form diverged on a nearly rank-deficient half in the review of the design, blocks.5.attn.v).
usage: python3 -I rmodel42.py <calib.json> <orient> <batch_tokens> <j> <point.json> <draws> <di_probes> <seed> <out.jsonl>"""
import sys, json, time
import numpy as np


def haar(rows, cols, rng):  # calib.py
    q, r = np.linalg.qr(rng.standard_normal((rows, cols)))
    return q * np.sign(np.diag(r))


def nuc(X):  # calib.py
    return float(np.sqrt(np.clip(np.linalg.eigvalsh(X @ X.T), 0, None)).sum())


N_SVD = [0]


def polar(X):
    w, U = np.linalg.eigh(X @ X.T)
    if w.min() < 1e-12 * w.max():
        N_SVD[0] += 1
        Uf, _, Vt = np.linalg.svd(X, full_matrices=False)
        return Uf @ Vt
    return (U / np.sqrt(w)) @ (U.T @ X)


def di(XA, XB):
    return 0.5 * (float((XA * polar(XB)).sum()) + float((XB * polar(XA)).sum()))


def main(calib, orient, batch_tokens, j, point_json, draws, di_probes, seed, out):
    P = json.load(open(calib))["points"]
    i = [k for k, p in enumerate(P) if p["batch_tokens"] == batch_tokens and p["j"] == j]
    assert len(i) == 1, (batch_tokens, j, i)
    i = i[0]
    p = P[i]
    shapes = [tuple(m["shape"]) for m in p["matrices"]]
    meta = json.load(open(point_json))
    assert (meta["batch_tokens"], meta["j"]) == (batch_tokens, j) and len(meta["matrices"]) == len(shapes) == 72
    cl = [np.sqrt(max(1.0, x["shape"][0] / x["shape"][1])) for x in meta["matrices"]]
    for x, s in zip(meta["matrices"], shapes):
        assert tuple(sorted(x["shape"])) == s, (x["name"], x["shape"], s)
    rng0 = np.random.default_rng(20261027)
    UV = [(haar(m, m, rng0), haar(n, m, rng0)) if orient == "random" else None for (m, n) in shapes]
    t0 = time.time()
    with open(out, "a") as f:
        for d in range(draws):
            rng = np.random.default_rng([seed, i, 0 if orient == "random" else 1, d])
            acc = {}

            def add(key, l, v):
                acc[key + "_c"] = acc.get(key + "_c", 0.0) + cl[l] * v
                acc[key + "_s1"] = acc.get(key + "_s1", 0.0) + v

            N_SVD[0] = 0
            for l, x in enumerate(p["matrices"]):
                m, n = shapes[l]
                a = np.arange(1, m + 1) ** (-x["alpha_r"] / 2); b = np.arange(1, n + 1) ** (-x["alpha_c"] / 2)
                a = a * np.sqrt(x["tr_c"] / ((a ** 2).sum() * (b ** 2).sum()))
                k = np.arange(1, m + 1); sig = k ** (-x["gamma"] / 2); sig = sig * np.sqrt(x["g_frob_sq"] / (sig ** 2).sum())
                if orient == "random":
                    U, V = UV[l]; G = (U * sig) @ V.T
                else:
                    G = np.zeros((m, n)); G[np.arange(m), np.arange(m)] = sig
                add("g", l, float(sig.sum()))
                H = [a[:, None] * rng.standard_normal((m, n)) * b[None, :] / np.sqrt(4096) for _ in range(16)]
                E = [(H[2 * q] + H[2 * q + 1]) / 2 for q in range(8)]
                for q in range(8):
                    add(f"d0_p{q}", l, nuc(G + E[q]))
                Eref = sum(E) / 8
                EA, EB = sum(E[:4]) / 4, sum(E[4:]) / 4
                add("d0_ref", l, nuc(G + Eref))
                add("d0_16384", l, nuc(G + (E[0] + E[1]) / 2))
                add("d0_32768", l, nuc(G + EA))
                if d == 0:
                    for q in range(di_probes):
                        add(f"di_p{q}", l, di(G + H[2 * q], G + H[2 * q + 1]))
                    add("di_ref", l, di(G + EA, G + EB))
            f.write(json.dumps(dict(orient=orient, i=i, batch_tokens=batch_tokens, j=j, draw=d, seed=seed,
                                    di_probes=di_probes if d == 0 else 0, n_svd_fallback=N_SVD[0], **acc)) + "\n")
            f.flush()
            print(orient, batch_tokens, j, "draw", d, f"{time.time() - t0:.0f}s", "svd fallbacks", N_SVD[0], flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), a[5], int(a[6]), int(a[7]), int(a[8]), a[9])
