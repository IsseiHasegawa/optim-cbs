"""spec 13-3: the predictions registered for the 4.2 check, from rmodel42.py's draws, the Q4 numerator table (via
select_point.py) and, for the extrapolation, the R checks of TODO7 that were already seen (real data).
Per point and orientation (c-weighted = MuonH, unweighted = the S1 control):
  r_D0 = E D0(8,192) / E D0(65,536) (the mean of the 8 probes over the draws / the reference), r_Di likewise (draw 0),
  r_N = 1 (Gaussian model, rmodel42.py docstring), r_B(D0) = r_N^2 / r_D0^2, r_B(Di) = r_N^2 / r_Di^2,
  the per-probe coefficient of variation of D0 (the model's spread of the 8 probes), the model's absolute bias at 8,192
  (numerator bias at R = 1024 from the Q4 table, D0 / ||G||_S1), the model's R checks (16,384, 32,768) next to TODO7's.
Ranges for the B ratio of the main form (c-weighted, D0, no radial term): primary = random x [0.85, 1.18] (the rule of
the Q4 doc sec. 5, judged on the random orientation as its sec. 4.1); secondary = [0.85 min, 1.18 max] of the two.
Extrapolation [guess]: D0(B) - D0(65,536) = c (B^-p - 65,536^-p) fitted through TODO7's R = 256 and 512 checks (S1), then
evaluated at 8,192 (r_N = 1 assumed).
usage: python3 -I analyze42.py <dir with rm_*.jsonl> <select_random.json> <point_j7.json> <point_4x_j1.json> <out.json>"""
import sys, json, math, glob
import numpy as np

POINTS = {(524288, 7): "1x j=7 (step 2844)", (2097152, 1): "4x j=1 (step 102)"}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def predict(rows, w):
    d0p = [np.mean([r[f"d0_p{q}_{w}"] for q in range(8)]) for r in rows]
    cv = [np.std([r[f"d0_p{q}_{w}"] for q in range(8)], ddof=1) / np.mean([r[f"d0_p{q}_{w}"] for q in range(8)])
          for r in rows]
    d0r = [r[f"d0_ref_{w}"] for r in rows]
    r0 = rows[0]
    dip = np.mean([r0[f"di_p{q}_{w}"] for q in range(r0["di_probes"])])
    out = dict(draws=len(rows), D0_8192=float(np.mean(d0p)), D0_ref=float(np.mean(d0r)),
               D0_8192_by_draw=[float(x) for x in d0p], D0_ref_by_draw=[float(x) for x in d0r],
               cv_D0_probe=float(np.mean(cv)), Di_8192=float(dip), Di_ref=float(r0[f"di_ref_{w}"]), G_S1=float(r0[f"g_{w}"]),
               D0_16384=float(np.mean([r[f"d0_16384_{w}"] for r in rows])),
               D0_32768=float(np.mean([r[f"d0_32768_{w}"] for r in rows])),
               svd_fallbacks=[r["n_svd_fallback"] for r in rows])
    out["r_D0"] = out["D0_8192"] / out["D0_ref"]
    out["r_Di"] = out["Di_8192"] / out["Di_ref"]
    out["r_N"] = 1.0
    out["r_B_D0"] = out["r_N"] ** 2 / out["r_D0"] ** 2
    out["r_B_Di"] = out["r_N"] ** 2 / out["r_Di"] ** 2
    out["D0_8192_over_G"] = out["D0_8192"] / out["G_S1"]
    out["Di_8192_over_G"] = out["Di_8192"] / out["G_S1"]
    out["D0_ref_over_Di_ref_sq"] = (out["D0_ref"] / out["Di_ref"]) ** 2
    out["width_8192_B"] = (out["D0_8192"] / out["Di_8192"]) ** 2
    out["check_16384"] = out["D0_16384"] / out["D0_ref"]
    out["check_32768"] = out["D0_32768"] / out["D0_ref"]
    return out


def extrapolate(e256, e512):
    """e = D0(B) / D0(65,536) - 1 at B = 16,384 (R = 256) and 32,768 (R = 512); D0(B) - D0(65,536) = c (B^-p - 65,536^-p)
    gives e256 / e512 = (4^p - 1) / (2^p - 1) = x + 1 with x = 2^p, and e8192 = e512 (x^2 + x + 1)."""
    x = e256 / e512 - 1
    if not x > 0:
        return dict(p=None, e8192=None, r_D0=None, r_B=None, note=f"e256 / e512 - 1 = {x} <= 0")
    e = e512 * (x * x + x + 1)
    return dict(p=math.log2(x), e8192=e, r_D0=1 + e, r_B=1 / (1 + e) ** 2)


def main(d, sel, pj7, pj1, outp):
    S = {(r["batch_tokens"], r["j"]): r for r in json.load(open(sel))["points"]}
    real = {}
    for pj in (pj7, pj1):
        p = json.load(open(pj))
        rc = {r["R"]: r for r in p["r_check"]}
        real[(p["batch_tokens"], p["j"])] = dict(
            parent_run_id=p["parent_run_id"], step=p["step"], save_sha256=p["save_sha256"], val_loss=p["val_loss"],
            data_sha256=p["data_region"]["sha256"],
            s1_totals=dict(num_s1_seq=p["main"]["num_s1_seq"], den_s1=p["main"]["den_s1"], d_low=p["lower"]["d_low"],
                           tr_sigma=p["main"]["tr_sigma"], grad_sq=p["main"]["grad_sq"]),
            den_check=dict(R256=rc[256]["den_s1"] / rc[1024]["den_s1"], R512=rc[512]["den_s1"] / rc[1024]["den_s1"]),
            num_check=dict(R256=rc[256]["num_s1_seq"] / rc[1024]["num_s1_seq"],
                           R512=rc[512]["num_s1_seq"] / rc[1024]["num_s1_seq"]),
            den_over_dlow_sq=(p["main"]["den_s1"] / p["lower"]["d_low"]) ** 2)
    out = {}
    for key, label in POINTS.items():
        res = dict(label=label, real_seen=real[key])
        for o in ("random", "aligned"):
            rows = load(f"{d}/rm_{o}_B{key[0]}_j{key[1]}.jsonl")
            res[o] = {w: predict(rows, w) for w in ("c", "s1")}
        num_bias = S[key]["num_bias"]  # E N(R = 1024) / N, Q4 numerator table (random fit)
        for o in ("random", "aligned"):
            c = res[o]["c"]
            c["abs_bias_B_D0"] = num_bias ** 2 / c["D0_8192_over_G"] ** 2
            c["abs_bias_B_Di"] = num_bias ** 2 / c["Di_8192_over_G"] ** 2
        res["num_bias_R1024"] = num_bias
        rr, ra = res["random"]["c"]["r_B_D0"], res["aligned"]["c"]["r_B_D0"]
        res["primary_range"] = [0.85 * rr, 1.18 * rr]
        res["secondary_range"] = [0.85 * min(rr, ra), 1.18 * max(rr, ra)]
        e = real[key]["den_check"]
        res["extrapolation_s1"] = extrapolate(e["R256"] - 1, e["R512"] - 1)
        out[label] = res
    json.dump(out, open(outp, "w"), indent=1)
    for label, res in out.items():
        print("==", label)
        for o in ("random", "aligned"):
            for w in ("c", "s1"):
                x = res[o][w]
                print(f" {o:7s} {w:2s} r_D0 {x['r_D0']:.4f} r_Di {x['r_Di']:.4f} r_B_D0 {x['r_B_D0']:.4f} r_B_Di {x['r_B_Di']:.4f}"
                      f" cv {x['cv_D0_probe']:.2e} D0ref {x['D0_ref']:.2f} Diref {x['Di_ref']:.2f} G {x['G_S1']:.2f}"
                      f" chk {x['check_16384']:.4f}/{x['check_32768']:.4f} width8192 {x['width_8192_B']:.3f}"
                      f" draws {x['D0_8192_by_draw']} fb {x['svd_fallbacks']}")
            print(f" {o:7s} abs bias B(D0) {res[o]['c']['abs_bias_B_D0']:.4f} B(Di) {res[o]['c']['abs_bias_B_Di']:.4f}")
        r = res["real_seen"]
        print(" real seen: den checks", {k: round(v, 4) for k, v in r["den_check"].items()}, "num checks",
              {k: round(v, 4) for k, v in r["num_check"].items()}, "(den/dlow)^2", round(r["den_over_dlow_sq"], 4))
        print(" primary", [round(v, 4) for v in res["primary_range"]], "secondary", [round(v, 4) for v in res["secondary_range"]])
        print(" extrapolation (S1)", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["extrapolation_s1"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:6])
