"""spec 13-3 / decision 4.3 (claude/prepB2_decisions_2026-10-28.md sec. 4): the 4.2 point at the largest model bias.
Per point i of the fitted population (calib_<orient>.json, 35 points with eta >= 0.1), the bias of N-C 1024 x D0 exactly as
q4_nc.py computes it (lines 30-52): bias = (muN / muD)^2 / (tn / tg)^2 with muN = sum c min(E rho_row, E rho_col) (numerator
table at R = 1024), muD = sum c E D0(8192) (mean of the two phi8192 draws), tn = sum c min(rho_row, rho_col), tg = sum c
||G||_S1. The summary must equal results/nc_<orient>.json (NC1024xD0) before the argmax is taken.
NumTab is copied from q4_assemble.py lines 23-47 (q4_assemble imports scipy at module level, not installed here).
usage: python3 -I select_point.py <q4 dir> <orient> <out.json>"""
import sys, json, glob, math
import numpy as np


def load_jsonl(paths):
    out = []
    for p in paths:
        for line in open(p):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class NumTab:  # q4_assemble.py lines 23-47, unchanged
    def __init__(self, rows):
        self.t = {}
        for r in rows:
            key = (r["m"], r["n"])
            for side in ("row", "col"):
                for R, v in r[side].items():
                    self.t.setdefault((key, side, int(R)), {}).setdefault((r["alpha_r"], r["alpha_c"]), []).append(v)
    def ratio(self, shape, side, R, ar, ac):
        if (shape, side, R) not in self.t:
            if R > 256 and (shape, side, 256) in self.t:   # 1/(R-1) decay beyond the last table R (doc 4.1' note)
                return 1 - (1 - self.ratio(shape, side, 256, ar, ac)) * 255 / (R - 1)
            raise KeyError((shape, side, R))
        cells = self.t[(shape, side, R)]
        A = sorted({k[0] for k in cells}); C = sorted({k[1] for k in cells})
        ar = min(max(ar, A[0]), A[-1]); ac = min(max(ac, C[0]), C[-1])
        i = max(0, min(np.searchsorted(A, ar) - 1, len(A) - 2)); j = max(0, min(np.searchsorted(C, ac) - 1, len(C) - 2))
        if len(A) == 1 or len(C) == 1:
            return float(np.mean(cells[(A[0], C[0])]))
        ta = (ar - A[i]) / (A[i + 1] - A[i]); tc = (ac - C[j]) / (C[j + 1] - C[j])
        v = lambda a, c: float(np.mean(cells[(a, c)]))
        return ((1 - ta) * (1 - tc) * v(A[i], C[j]) + ta * (1 - tc) * v(A[i + 1], C[j])
                + (1 - ta) * tc * v(A[i], C[j + 1]) + ta * tc * v(A[i + 1], C[j + 1]))


def items(paths):
    """{(i, l): row}, the last occurrence winning as in q4_nc.py (a dict built over the files in order); for a key that
    occurs more than once, the largest relative difference of the numbers used here (g_nuclear, phi8192) is reported."""
    out, dup, worst = {}, 0, 0.0
    for r in load_jsonl(paths):
        k = (r["i"], r["l"])
        if k in out:
            dup += 1
            for f in ("g_nuclear", "phi8192"):
                if f in r:
                    a, b = np.atleast_1d(out[k][f]), np.atleast_1d(r[f])
                    worst = max(worst, float(np.max(np.abs(a - b) / np.abs(b))))
        out[k] = r
    return out, dup, worst


def main(q4, orient, outp):
    C = json.load(open(f"{q4}/work/calib_{orient}.json"))["points"]
    meta = {}
    for p in glob.glob(f"{q4}/todo7_points/*/gns/point_step*.json"):
        d = json.load(open(p)); meta[(d["batch_tokens"], d["j"])] = d
    # the items were split between the container (container/) and the VM (work/) runs; both are needed
    dpaths = sorted(glob.glob(f"{q4}/container/denom_{orient}*_w*.jsonl")) + sorted(glob.glob(f"{q4}/work/denom_{orient}*_w*.jsonl"))
    xpaths = sorted(glob.glob(f"{q4}/container/denomx_{orient}*_w*.jsonl")) + sorted(glob.glob(f"{q4}/work/denomx_{orient}*_w*.jsonl"))
    npaths = sorted(glob.glob(f"{q4}/work/numtab*_w*.jsonl"))
    den, dd, df = items(dpaths)
    dx, xd, xf = items(xpaths)
    nt = NumTab(load_jsonl(npaths))
    L = len(C[0]["matrices"])
    miss_d = [(i, l) for i in range(len(C)) for l in range(L) if (i, l) not in den]
    miss_x = [(i, l) for i in range(len(C)) for l in range(L) if (i, l) not in dx]
    rows = []
    for i, p in enumerate(C):
        mm = meta[(p["batch_tokens"], p["j"])]["matrices"]
        muN = muD = tn = tg = 0.0
        for l, x in enumerate(p["matrices"]):
            m, n = x["shape"]
            a = np.arange(1, m + 1) ** (-x["alpha_r"] / 2); b = np.arange(1, n + 1) ** (-x["alpha_c"] / 2)
            a = a * math.sqrt(x["tr_c"] / ((a ** 2).sum() * (b ** 2).sum()))
            rr = a.sum() * np.linalg.norm(b); rc = b.sum() * np.linalg.norm(a)
            o, i_ = mm[l]["shape"]; c = math.sqrt(max(1.0, o / i_))
            er = nt.ratio((m, n), "row", 1024, x["alpha_r"], x["alpha_c"]) * rr
            ec = nt.ratio((m, n), "col", 1024, x["alpha_r"], x["alpha_c"]) * rc
            muN += c * min(er, ec); tn += c * min(rr, rc); tg += c * den[(i, l)]["g_nuclear"]
            v = dx[(i, l)]["phi8192"]; muD += c * 0.5 * (v[0] + v[1])
        bias = (muN / muD) ** 2 / (tn / tg) ** 2
        rows.append(dict(i=i, batch_tokens=p["batch_tokens"], j=p["j"], step=p["step"], eta=p["eta"], bias=bias,
                         num_bias=muN / tn, d0_ratio_to_true=muD / tg))
    b = np.array([r["bias"] for r in rows])
    summ = dict(M1=float(b.max() / b.min()), bias_min=float(b.min()), bias_median=float(np.median(b)), bias_max=float(b.max()))
    ref = json.load(open(f"{q4}/results/nc_{orient}.json"))["NC1024xD0"]
    match = {k: abs(summ[k] - ref[k]) / abs(ref[k]) for k in summ}
    top = max(rows, key=lambda r: r["bias"])
    out = dict(orient=orient, files=dict(denom=dpaths, denomx=xpaths, numtab=npaths), duplicates=dict(denom=[dd, df], denomx=[xd, xf]),
               missing=dict(denom=len(miss_d), denomx=len(miss_x)), summary=summ, nc_json=ref, rel_diff=match,
               argmax=top, points=sorted(rows, key=lambda r: -r["bias"]))
    json.dump(out, open(outp, "w"), indent=1)
    print(orient, "files", len(dpaths), len(xpaths), len(npaths), "dups", (dd, df), (xd, xf), "missing", len(miss_d), len(miss_x))
    print(" summary", {k: round(v, 6) for k, v in summ.items()})
    print(" nc json", {k: round(ref[k], 6) for k in summ})
    print(" argmax", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in top.items()})
    print(" top5", [(r["batch_tokens"], r["j"], round(r["bias"], 4)) for r in out["points"][:5]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
