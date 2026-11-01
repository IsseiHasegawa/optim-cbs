"""exp03 stream M stage 3 (spec 11-4a sec. 5.1; todo9.md stage 2 commit 3 sec. 1, decisions 68-69): the composite of
the 72 matrices of MuonH with the weights R_l = |W_l|_F, from the per-matrix values that record_probe writes
(track3_cbs_probe.matrix_values2: nu, D0, ip_A, ip_B, wn, invalid). Standard library only: 11-4b (the calibration of
theta) and 11-3c (the estimates from the saves) read the same functions.

    D_up = sum_l R_l (D0_l - sqrt(max(ip_A,l ip_B,l, 0)) wn_l),  N = sum_l R_l nu_l,  n = kappa_w N^2,  m = D_up^2
(m None when D_up <= 0 or is not finite, as alg1_terms2). The c_l-weighted values of record_probe (record (C)) are not
computed here; s1_d0 is taken from the row's alg1_terms as it is.
"""
import math

# todo9.md commit 3 sec. 1 rule 2: |W_l|_F / |W_attn.q|_F within a block, from #37's init (lines 302-314)
RATIOS = {"attn.q": 1.0, "attn.k": 1.0, "attn.v": 1.0, "attn.proj": 1.25, "mlp.fc": 3.0, "mlp.proj": 3.0}
TOLERANCE = 0.01
SIGNAL_NOTE = "signal <= 0"  # track3_cbs_estimators.SIGNAL_NOTE (that module needs torch)


def kind_of(name):
    """(block, kind) of a matrix name blocks.<i>.<attn|mlp>.<x>.weight, or None."""
    parts = name.split(".")
    if len(parts) != 5 or parts[0] != "blocks" or not parts[1].isdigit() or parts[4] != "weight":
        return None
    kind = f"{parts[2]}.{parts[3]}"
    return (int(parts[1]), kind) if kind in RATIOS else None


def radius_check(names, w_frob):
    """(ok, the number of names off): within each block, every matrix's R_l over attn.q's R_l is RATIOS' value within
    TOLERANCE. A name of another form, a block without attn.q and a length mismatch count as off. No value is
    returned (sec. 5.1)."""
    if len(names) != len(w_frob):
        return False, max(len(names), len(w_frob))
    blocks, off = {}, 0
    for name, r in zip(names, w_frob):
        k = kind_of(name)
        if k is None or k[1] in blocks.setdefault(k[0], {}):
            off += 1
        else:
            blocks[k[0]][k[1]] = r
    for kinds in blocks.values():
        q = kinds.get("attn.q")
        for kind, r in kinds.items():
            if q is None or not q > 0 or not abs(r / q / RATIOS[kind] - 1) <= TOLERANCE:
                off += 1
    return off == 0, off


def composite_R(mats, w_frob, kappa_w):
    """N, D (the upper end), n, m, note and invalid of one point; mats are record_probe's rows of matrices, w_frob the
    R_l of the same matrices in the same order."""
    if len(mats) != len(w_frob):
        raise ValueError(f"{len(mats)} matrices, {len(w_frob)} radii")
    N = sum(r * x["nu"] for x, r in zip(mats, w_frob))
    # the product of two independent halves, as composite2's up end
    D = sum(r * (x["D0"] - math.sqrt(max(x["ip_A"] * x["ip_B"], 0.0)) * x["wn"]) for x, r in zip(mats, w_frob))
    signal = math.isfinite(D) and D > 0
    return dict(N=N, D=D, n=kappa_w * N ** 2, m=D ** 2 if signal else None,
                note=None if signal else f"{SIGNAL_NOTE}: D = {D}", invalid=any(x["invalid"] for x in mats))


def alg1_terms_R(row, w_frob, w_first=None):
    """{"muonh_up": (n, m, note)} of a record_probe row with the row's kappa_w; w_frob None (the radius was not read at
    the point) is replaced by w_first, the radii before step 0 (todo9.md commit 3 sec. 1 rule 1)."""
    w = w_frob if w_frob is not None else w_first
    if w is None:
        raise ValueError("no radius: w_frob and w_first are both None")
    est = composite_R(row["matrices"], w, row["kappa"]["kappa_w"])
    return {"muonh_up": (est["n"], est["m"], est["note"])}


def s1_d0_terms(row):
    """(n, m, note) of s1_d0 as the row's alg1_terms holds it (alg1_terms2: N_s1^2 and D_S1^2)."""
    t = row["alg1_terms"]["s1_d0"]
    return t["n"], t["m"], t["note"]
