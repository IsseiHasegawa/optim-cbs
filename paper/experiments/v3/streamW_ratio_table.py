"""Stream W stage 1: the ratio of MuonW's spectral GNS to the measured critical batch size b* (RQ1, exploratory).

    python3 paper/experiments/v3/streamW_ratio_table.py      (run from the repository root, after streamW_bstar.py;
                                                              numpy only)

Inputs, read only:
    logs/q4_2026-10-27/todo7_points/<run>/gns/point_step*.json   TODO7's 40 points (gitignored copy of the Bridges-2
        files, made 2026-10-27 for Q4; per-file SHA-256 recorded in the output)
    experiments/exp03_track3_baseline/results/todo7_points.csv     committed; used to check the copies
    experiments/exp03_track3_baseline/results/todo7_summary.json   committed; used to check TODO7's main value
    paper/experiments/v3/results/streamW_bstar.json                 b* and its interval
    scripts/track3_tuned_hparams.py                                 cooldown_frac and mu per batch (imported, not changed)
Outputs: paper/experiments/v3/results/streamW_ratio_table.json and streamW_ratio_table.md

Quantities per point (R = 1024 microbatches of 64 sequences = 65,536 sequences; per sequence, tokens = x 1024):
  per matrix l: row = tr C^{1/2} of the smaller side (TODO7 `tr_c_half`), col = the other side (`tr_c_col_half`),
  min = min(row, col) (the draft's nu_1, muon.tex Thm muon-cbs), D0_l = plug-in nuclear norm (`nuclear`),
  c_l = sqrt(max(1, out/in)) of the original (out, in) shape (2 for mlp.fc; scripts/track3_cbs_estimators.py 47-48).
  B(nu, c) = (sum_l w_l nu_l)^2 / (sum_l w_l D0_l)^2 with w_l = c_l or 1. Naganuma et al.'s S1 = B(row, no c) (TODO7's
  b_s1). The draft's composite core = B(min, c) (Cor muon-blocks without (b/a)^2 kappa_w).
  Di (half cross term) only as the sum over matrices without c (TODO7 `lower.d_low`): B_Di = (sum nu)^2 / d_low^2.
  kappa_w = (1 - mu^2)^2 + (1 - mu) mu^4 / (1 + mu), Nesterov, stationary (muon.tex Lemma muon-filter), mu = 0.95.
  (b/a)^2 rho_l^2 = 1 [unverified: TODO7 did not record the Newton-Schulz input spectrum].
Aggregation (decision W2, 2026-10-28): parent 1x; j = 1 .. j* (first point whose val loss <= 3.28), points with lr
  multiplier eta < 0.1 removed, equal weights in steps. Sensitivity (all reported, none chosen): TODO7's
  pre-registered rule (j = 1 .. j*, all points), before the cooldown (eta = 1), Appendix-D weights 1/(1 + N_j / B)
  (TODO7 sec. 9, N_j the row's own value in tokens, formal for S1), the value at 3.28 (linear in val loss between the
  two points that bracket 3.28), parents 1/4x and 1/2x under the main rule and under TODO7's pre-registered rule,
  each point. eta is the learning-rate multiplier of the update after the saved step (track3_sweep36_tuned.py
  set_hparams); the last point (j = 8) is saved at the end of the decay (eta = 0).
Conversion (decided 2026-10-28, W4): the S1 bound's response gives r(b) = (1 - sqrt(N/b))^2 / (1 - sqrt(N/(2b)))^2
  (TODO7 sec. 7, Naganuma et al. eq. 18); r = 0.6 at b = x0 N; the converted knee is x0 B, in the same coordinate as b*.
  C_free = x0 B / b* and C_state = x0 kappa_w B / b*. For MuonW, C_state of the stateless rows is a comparison only;
  the H1 quantity C_state is the composite with the measured (b/a)^2 rho_l^2 and tangential signal (MuonH).
Composite bracket guide (decision W3): no per-matrix Di was recorded in TODO7; TODO11 (check42) measured
  (sum c D0 / sum c Di)^2 at two checkpoints of 65,536 sequences (results/check42_summary.json,
  points.P*.recorded.ref_d0_over_di_sq.value); it is copied as a guide, not as a bracket of the average.
"""
import csv
import glob
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import track3_tuned_hparams as H  # noqa: E402

PTS = ROOT / "logs/q4_2026-10-27/todo7_points"
RES = ROOT / "experiments/exp03_track3_baseline/results"
V3 = ROOT / "paper/experiments/v3/results"
TARGET, SEQ, ETA_MIN = 3.28, 1024, 0.1
NAMES = {131072: "1/4", 262144: "1/2", 524288: "1", 1048576: "2", 2097152: "4"}
VARIANTS = [("row", False), ("col", False), ("min", False), ("row", True), ("col", True), ("min", True)]
LABEL = {("row", False): "Naganuma S1 (row = smaller side, no c_l)", ("col", False): "col, no c_l",
         ("min", False): "min, no c_l", ("row", True): "row, c_l", ("col", True): "col, c_l",
         ("min", True): "draft composite core (min, c_l)"}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kappa_nes(mu):
    return (1 - mu ** 2) ** 2 + (1 - mu) * mu ** 4 / (1 + mu)


def x0_conversion():
    f = lambda x: (1 - math.sqrt(1 / x)) ** 2 / (1 - math.sqrt(1 / (2 * x))) ** 2 - 0.6
    lo, hi = 1.0 + 1e-12, 1e6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def load_points():
    files = sorted(glob.glob(str(PTS / "*/gns/point_step*.json")))
    pts = []
    for fn in files:
        j = json.loads(Path(fn).read_text())
        hp = H.hparams(j["batch_tokens"])
        prog = j["step"] / j["train_steps"]
        eta = 1.0 if prog < 1 - hp.cooldown_frac else (1 - prog) / hp.cooldown_frac
        M = j["matrices"]
        c = np.asarray([math.sqrt(max(1.0, m["shape"][0] / m["shape"][1])) for m in M])
        row = np.asarray([m["tr_c_half"] for m in M])
        col = np.asarray([m["tr_c_col_half"] for m in M])
        nu = dict(row=row, col=col, min=np.minimum(row, col))
        d0 = np.asarray([m["nuclear"] for m in M])
        vals = {}
        for kind, wc in VARIANTS:
            w = c if wc else np.ones_like(c)
            vals[(kind, wc, "D0")] = (w @ nu[kind]) ** 2 / (w @ d0) ** 2 * SEQ
            if not wc:
                dl = j["lower"]["d_low"]
                vals[(kind, wc, "Di")] = (nu[kind].sum()) ** 2 / dl ** 2 * SEQ if dl > 0 else float("nan")
        rdep = {r["R"]: r["b_s1_tokens"] for r in j["r_check"]}
        jack = [x["b_s1_tokens"] for x in j["jackknife"]]
        pts.append(dict(file=str(Path(fn).relative_to(ROOT)), sha256=sha256(fn), batch=j["batch_tokens"],
                        parent=j["parent_run_id"], K=j["train_steps"], step=j["step"], j=j["j"], val=j["val_loss"],
                        eta=eta, mu=hp.muon_mu, vals=vals, rdep=rdep, jack=jack, b_s1_json=j["main"]["b_s1_tokens"],
                        den_undet=j["denominator_undetermined"], c2=int((c == 2).sum())))
    return pts


def by_parent(pts, batch):
    return sorted([p for p in pts if p["batch"] == batch], key=lambda p: p["j"])


def jstar(ps):
    for p in ps:
        if p["val"] <= TARGET:
            return p["j"]
    return None


def window(ps, rule):
    js = jstar(ps)
    if js is None:
        return []
    w = [p for p in ps if p["j"] <= js]
    if rule == "main":
        w = [p for p in w if p["eta"] >= ETA_MIN]
    elif rule == "prereg":
        pass
    elif rule == "precooldown":
        w = [p for p in w if p["eta"] >= 1.0]
    return w


def mean_of(w, key, weights=None):
    v = np.asarray([p["vals"][key] for p in w])
    if weights is None:
        return float(v.mean())
    wt = np.asarray(weights)
    return float((wt * v).sum() / wt.sum())


def at_target(ps, key):
    for a, b in zip(ps, ps[1:]):
        if a["val"] > TARGET >= b["val"]:
            t = (a["val"] - TARGET) / (a["val"] - b["val"])
            return float(a["vals"][key] + t * (b["vals"][key] - a["vals"][key]))
    return None


def main():
    pts = load_points()
    bs = json.loads((V3 / "streamW_bstar.json").read_text())
    bstar = bs["point"]["bstar_tokens_smaller_coordinate"]
    b_lo, b_hi = bs["method_b_todo8_bootstrap"]["quantiles_2p5_97p5_tokens"]  # O4 (decided 2026-10-28): bootstrap is the main interval
    kap = kappa_nes(0.95)
    x0 = x0_conversion()
    # checks against the committed records
    with open(RES / "todo7_points.csv") as f:
        ref = {(int(r["batch_tokens"]), int(r["step"])): float(r["b_s1_tokens"]) for r in csv.DictReader(f)}
    chk_csv = max(abs(p["vals"][("row", False, "D0")] / ref[(p["batch"], p["step"])] - 1) for p in pts)
    chk_json = max(abs(p["vals"][("row", False, "D0")] / p["b_s1_json"] - 1) for p in pts)
    summ = json.loads((RES / "todo7_summary.json").read_text())
    one = by_parent(pts, 524288)
    prereg_s1 = mean_of(window(one, "prereg"), ("row", False, "D0"))
    assert len(pts) == 40 and all(p["mu"] == 0.95 for p in pts) and all(p["c2"] == 12 for p in pts)
    keys = [(k, c, d) for k, c in VARIANTS for d in (("D0", "Di") if not c else ("D0",))]
    out = dict(script="paper/experiments/v3/streamW_ratio_table.py",
               versions=dict(python=platform.python_version(), numpy=np.__version__),
               inputs=dict(points=[(p["file"], p["sha256"]) for p in pts],
                           todo7_points_csv=sha256(RES / "todo7_points.csv"),
                           todo7_summary_json=sha256(RES / "todo7_summary.json"),
                           streamW_bstar_json=sha256(V3 / "streamW_bstar.json"),
                           track3_tuned_hparams_py=sha256(ROOT / "scripts/track3_tuned_hparams.py")),
               checks=dict(max_rel_diff_b_s1_vs_todo7_points_csv=chk_csv, max_rel_diff_b_s1_vs_json_main=chk_json,
                           todo7_prereg_main_reproduced=prereg_s1, todo7_summary_keys=list(summ.keys())[:12]),
               constants=dict(kappa_w=kap, mu=0.95, x0_conversion=x0, bstar_tokens=bstar,
                              bstar_interval_tokens=[b_lo, b_hi], eta_min=ETA_MIN, target=TARGET),
               points_1x=[dict(j=p["j"], step=p["step"], val_loss=p["val"], eta=p["eta"],
                               denominator_undetermined=p["den_undet"],
                               values_tokens={"|".join(map(str, k)): p["vals"][k] for k in keys}) for p in one])
    aggs = {}
    for k in keys:
        a = {}
        a["main"] = mean_of(window(one, "main"), k)
        a["prereg"] = mean_of(window(one, "prereg"), k)
        a["precooldown"] = mean_of(window(one, "precooldown"), k)
        wp = window(one, "prereg")
        a["appD_weights"] = mean_of(wp, k, [1 / (1 + p["vals"][k] / p["batch"]) for p in wp])
        a["at_3p28"] = at_target(one, k)
        for b in (131072, 262144):
            ps = by_parent(pts, b)
            a[f"parent_{NAMES[b]}_main"] = mean_of(window(ps, "main"), k) if window(ps, "main") else None
            a[f"parent_{NAMES[b]}_prereg"] = mean_of(window(ps, "prereg"), k) if window(ps, "prereg") else None
        aggs["|".join(map(str, k))] = a
    out["aggregates_tokens"] = aggs
    out["windows"] = {NAMES[b]: dict(jstar=jstar(by_parent(pts, b)),
                                     main_js=[p["j"] for p in window(by_parent(pts, b), "main")])
                      for b in NAMES}
    # R dependence and jackknife (Naganuma S1 with D0 only: the only row with these records)
    wm = window(one, "main")
    out["r_dependence_main_tokens"] = {R: float(np.mean([p["rdep"][R] for p in wm])) for R in (256, 512, 1024)}
    jk = np.asarray([[p["jack"][i] for i in range(16)] for p in wm]).mean(axis=0)
    se = math.sqrt(15 / 16 * ((jk - jk.mean()) ** 2).sum())
    out["jackknife_main_s1"] = dict(se_tokens=se, note="16-block jackknife of the probe only (todo7.md line 42)")
    c42 = json.loads((RES / "check42_summary.json").read_text())
    out["inputs"]["check42_summary_json"] = sha256(RES / "check42_summary.json")
    out["composite_bracket_guide_todo11"] = {
        c42["points"][P]["label"]: c42["points"][P]["recorded"]["ref_d0_over_di_sq"]["value"] for P in ("P1", "P2")}
    (V3 / "streamW_ratio_table.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    write_md(out, keys)
    print(json.dumps(dict(checks=out["checks"], constants=out["constants"], windows=out["windows"],
                          r_dep=out["r_dependence_main_tokens"], jack=out["jackknife_main_s1"]), indent=1))
    return 0


def fm(x):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x / 1e6:.3g}M"


def fr(x, bstar):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x / bstar:.3g}"


def write_md(out, keys):
    C = out["constants"]
    bstar, kap, x0 = C["bstar_tokens"], C["kappa_w"], C["x0_conversion"]
    lo, hi = C["bstar_interval_tokens"]
    A = out["aggregates_tokens"]
    L = []
    L.append("<!-- generated by paper/experiments/v3/streamW_ratio_table.py; do not edit by hand -->")
    L.append(f"b* = {bstar:,.0f} tokens (95% interval {lo:,.0f}–{hi:,.0f}); kappa_w = {kap:.5f}; x0 = {x0:.4f}; "
             f"(b/a)^2 rho_l^2 = 1 [unverified]. Values in tokens (M = 10^6). Ratio = value / b*; in brackets the "
             f"range over b*'s interval.")
    L.append("")
    L.append("Table A. Main aggregate (decision W2: parent 1x, j = 1..j*, eta >= 0.1; 1x: j = 1..7), R = 1024")
    L.append("")
    L.append("| estimator (nu_1, weights) | denominator | B (no kappa_w) | B / b* | C_free = x0 B / b* | kappa_w B | "
             "kappa_w B / b* | C_state = x0 kappa_w B / b* |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in keys:
        s = "|".join(map(str, k))
        v = A[s]["main"]
        L.append(f"| {LABEL[(k[0], k[1])]} | {k[2]} | {fm(v)} | {fr(v, bstar)} [{v / hi:.3g}–{v / lo:.3g}] | "
                 f"{fr(x0 * v, bstar)} [{x0 * v / hi:.3g}–{x0 * v / lo:.3g}] | "
                 f"{fm(kap * v)} | {fr(kap * v, bstar)} [{kap * v / hi:.3g}–{kap * v / lo:.3g}] | "
                 f"{fr(x0 * kap * v, bstar)} [{x0 * kap * v / hi:.3g}–{x0 * kap * v / lo:.3g}] |")
    g = out["composite_bracket_guide_todo11"]
    L.append("")
    L.append("C_free and C_state use x0 (decided W4). The H1 quantity C_state is the composite with the measured "
             "(b/a)^2 rho_l^2 and tangential signal (MuonH); for the stateless rows it is shown for comparison only. "
             "Composite rows: no per-matrix Di in TODO7; TODO11's (sum c D0 / sum c Di)^2 at two checkpoints (a guide "
             "to the width, not a bracket of the average): " + "; ".join(f"{k} {v:.3f}" for k, v in g.items()) + ".")
    L.append("")
    L.append("Table B. Sensitivity of the aggregate (ratio kappa_w B / b*, D0; the no-kappa_w ratio is x "
             f"{1 / kap:.1f})")
    L.append("")
    cols = [("main", "main (W2)"), ("prereg", "TODO7 pre-registered (j=1..8)"), ("precooldown", "before cooldown"),
            ("appD_weights", "App. D weights"), ("at_3p28", "at 3.28"), ("parent_1/4_main", "parent 1/4x (W2 rule)"),
            ("parent_1/2_main", "parent 1/2x (W2 rule)"), ("parent_1/4_prereg", "parent 1/4x (TODO7 rule)"),
            ("parent_1/2_prereg", "parent 1/2x (TODO7 rule)")]
    L.append("| estimator | " + " | ".join(c[1] for c in cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for k in [("row", False, "D0"), ("min", True, "D0")]:
        s = "|".join(map(str, k))
        L.append(f"| {LABEL[(k[0], k[1])]} | " + " | ".join(
            fr(None if A[s][c] is None else kap * A[s][c], bstar) for c, _ in cols) + " |")
    L.append("")
    L.append("Table C. Dependence on R (Naganuma S1, D0, main aggregate; the only row with these records)")
    L.append("")
    L.append("| R (probe sequences) | B_S1 | kappa_w B_S1 / b* |")
    L.append("|---|---|---|")
    for R, v in out["r_dependence_main_tokens"].items():
        L.append(f"| {R} ({int(R) * 64:,}) | {fm(v)} | {fr(kap * v, bstar)} |")
    L.append("")
    L.append(f"Jackknife s.e. of the main B_S1 (probe only): {fm(out['jackknife_main_s1']['se_tokens'])}")
    L.append("")
    L.append("Table D. Each point of the 1x parent (D0; kappa_w B / b*). eta: learning-rate multiplier of the update "
             "after the saved step; j = 8 is saved at the end of the decay.")
    L.append("")
    L.append("| j | step | val loss | eta | in main | Naganuma S1 | draft composite core | den. undetermined |")
    L.append("|---|---|---|---|---|---|---|---|")
    main_js = out["windows"]["1"]["main_js"]
    for p in out["points_1x"]:
        v1 = p["values_tokens"]["row|False|D0"]
        v2 = p["values_tokens"]["min|True|D0"]
        L.append(f"| {p['j']} | {p['step']} | {p['val_loss']:.4f} | {p['eta']:.3f} | "
                 f"{'yes' if p['j'] in main_js else 'no'} | {fr(kap * v1, bstar)} | {fr(kap * v2, bstar)} | "
                 f"{p['denominator_undetermined']} |")
    (V3 / "streamW_ratio_table.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
