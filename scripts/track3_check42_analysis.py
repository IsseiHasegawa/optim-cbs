"""exp03 TODO11 (todo/todo11.md): the analysis of the 4.2 check, spec 13-3 sec. 4. No GPU, standard library only.

    python scripts/track3_check42_analysis.py --points <dir with point_step*.json> [--out-dir <dir>]
        [--predictions <check42_predictions.json>] [--ledger <check42 ledger json>]

Reads the two point JSONs of scripts/track3_cbs_check42.py and the registered predictions (read only; their values of
TODO7 and their ranges are checked against track3_check42_ledger.POINTS and the rule before use). Per point:
  r_real(X) = (mean of X over the 8 probes) / (X of the reference), X = N (c-weighted), N_S1, sum c D0, sum c Di,
  sum D0, sum Di (S1), and the up and lo denominators;
  r_real(B) = r_real(numerator)^2 / r_real(denominator)^2 (the ratio of the means squared, as the synthetic model);
  the main B ratio is r_real(B_core, D0) = (mean N / N_ref)^2 / (mean sum c D0 / sum c D0_ref)^2.
Verdict (todo11.md): primary = pass if r_real(B_core, D0) lies in the point's primary range (the random orientation's
prediction x [0.85, 1.18], ends included) at both points; secondary (recorded, not a verdict) = the two orientations'
range [0.85 x the smaller, 1.18 x the larger]. The rest is recorded only (todo11.md "記録だけ"); the weights are never
mixed: the c-weighted rows use c-weighted sums throughout, the S1 rows plain sums (spec 13-3 revision 1).
Writes <out-dir>/check42_summary.json and check42_points.csv (default experiments/exp03_track3_baseline/results/; the
job writes to its work directory instead, never into the repository).
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_check42_ledger as L  # noqa: E402

REPO = L.REPO
PREDICTIONS = REPO / "experiments" / "exp03_track3_baseline" / "todo" / "todo11" / "check42_predictions.json"
OUT_DIR = REPO / "experiments" / "exp03_track3_baseline" / "results"
LOW, HIGH = 0.85, 1.18  # todo11.md: the primary range = the random orientation's prediction x [0.85, 1.18]
CV_FLAG = 0.005  # todo11.md: a coefficient of variation of the probes' sum c D0 above 0.5% is flagged
S1_ABS_NOTE = ("not in check42_predictions.json: its numerator bias at R = 1024 (num_bias_R1024) is that of the "
               "c-weighted MuonH numerator, and no S1 numerator bias is registered")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- the ratios (sec. 4.1, 4.2)

def totals(est):
    """The sums of one composite (spec 13-2 composite2): c-weighted (MuonH) and plain (S1)."""
    return dict(N=est["N"], N_s1=est["N_s1"], cD0=est["muonh"]["d0t0"]["D"], cDi=est["muonh"]["dit0"]["D"],
                up=est["muonh"]["up"]["D"], lo=est["muonh"]["lo"]["D"], D0=est["s1"]["d0"]["D"],
                Di=est["s1"]["di"]["D"])


def ratio_of_means(probes, ref, key):
    """r_real(X): the mean over the probes over the reference; None unless both are positive."""
    mean = statistics.fmean(totals(p)[key] for p in probes)
    base = totals(ref)[key]
    return mean / base if mean > 0 and base > 0 else None


def b_ratio(r_num, r_den):
    """r_real(B) = r_real(numerator)^2 / r_real(denominator)^2."""
    return None if r_num is None or r_den is None else r_num ** 2 / r_den ** 2


def ratios(probes, ref):
    r = {k: ratio_of_means(probes, ref, k) for k in ("N", "N_s1", "cD0", "cDi", "up", "lo", "D0", "Di")}
    b = dict(core_D0=b_ratio(r["N"], r["cD0"]), core_Di=b_ratio(r["N"], r["cDi"]), core_up=b_ratio(r["N"], r["up"]),
             core_lo=b_ratio(r["N"], r["lo"]), s1_D0=b_ratio(r["N_s1"], r["D0"]), s1_Di=b_ratio(r["N_s1"], r["Di"]))
    return r, b


def inside(value, rng):
    return value is not None and rng[0] <= value <= rng[1]


def sq_ratio(a, b):
    return (a / b) ** 2 if a > 0 and b > 0 else None


# ----------------------------------------------------------------------------- the predictions

def load_predictions(path):
    """The registered predictions, checked against the constants they were made from: TODO7's values of each point
    (track3_check42_ledger.POINTS), the data region and the two ranges by their rule. Nothing is written to the file."""
    pred = json.loads(Path(path).read_text())
    for pt in L.POINTS:
        if pt["label"] not in pred:
            raise ValueError(f"{path} has no point {pt['label']!r}")
        p = pred[pt["label"]]
        seen = p["real_seen"]
        want = dict(parent_run_id=pt["parent_run_id"], step=pt["step"], save_sha256=pt["save_sha256"],
                    val_loss=pt["todo7_val_loss"], data_sha256=L.DATA_SHA256, s1_totals=pt["todo7"])
        got = {k: seen[k] for k in want}
        if got != want:
            raise ValueError(f"{path}, {pt['label']}: real_seen {got} differs from spec 13-3 sec. 1 {want}")
        rr, ra = p["random"]["c"]["r_B_D0"], p["aligned"]["c"]["r_B_D0"]
        for name, rng, rule in (("primary_range", p["primary_range"], (LOW * rr, HIGH * rr)),
                                ("secondary_range", p["secondary_range"], (LOW * min(rr, ra), HIGH * max(rr, ra)))):
            if not all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(rng, rule)) or len(rng) != 2:
                raise ValueError(f"{path}, {pt['label']}: {name} {rng} is not its rule {list(rule)}")
    return pred


# ----------------------------------------------------------------------------- one point (sec. 4.3, 4.4)

def by_orient(pred, weight, key):
    return {o: pred[o][weight].get(key) for o in ("random", "aligned")}


def analyse_point(point, pred):
    probes, ref = point["probes"], point["reference"]
    r, b = ratios(probes, ref)
    main = b["core_D0"]
    t_ref = totals(ref)
    mean = {k: statistics.fmean(totals(p)[k] for p in probes) for k in ("cD0", "cDi")}
    c_d0 = [totals(p)["cD0"] for p in probes]
    cv = statistics.stdev(c_d0) / statistics.fmean(c_d0)
    span_c, span_s1 = sq_ratio(t_ref["cDi"], t_ref["cD0"]), sq_ratio(t_ref["Di"], t_ref["D0"])
    extra = pred["extrapolation_s1"]
    return dict(
        point=point["point"], label=point["label"], step=point["step"], j=point["j"], val_loss=point["val_loss"],
        r_real=r, r_real_b=b,
        primary=dict(value=main, range=pred["primary_range"], inside=inside(main, pred["primary_range"]),
                     prediction_random=pred["random"]["c"]["r_B_D0"]),
        secondary=dict(value=main, range=pred["secondary_range"], inside=inside(main, pred["secondary_range"]),
                       prediction=by_orient(pred, "c", "r_B_D0")),
        recorded=dict(
            numerator=dict(r_N=r["N"], predicted=1.0, r_N_s1=r["N_s1"], predicted_s1=1.0),
            d0=dict(r_cD0=r["cD0"], predicted=by_orient(pred, "c", "r_D0"), r_D0_s1=r["D0"],
                    predicted_s1=by_orient(pred, "s1", "r_D0")),
            di=dict(r_cDi=r["cDi"], predicted=by_orient(pred, "c", "r_Di"), r_Di_s1=r["Di"],
                    predicted_s1=by_orient(pred, "s1", "r_Di")),
            b_di=dict(r_b_core_Di=b["core_Di"], predicted=by_orient(pred, "c", "r_B_Di")),
            cv_probes=dict(cv_cD0=cv, predicted=by_orient(pred, "c", "cv_D0_probe"), flag=cv > CV_FLAG,
                           flag_above=CV_FLAG,
                           note="above the flag, M2 and M3 are computed again with the real variance (the chat)"),
            abs_bias=dict(
                main=dict(weights="c-weighted (MuonH)",
                          range=None if main is None or span_c is None else [main * span_c, main],
                          ref_di_over_d0_sq=span_c, predicted=by_orient(pred, "c", "abs_bias_B_D0")),
                s1=dict(weights="plain (S1)",
                        range=None if b["s1_D0"] is None or span_s1 is None else [b["s1_D0"] * span_s1, b["s1_D0"]],
                        ref_di_over_d0_sq=span_s1, predicted=None, predicted_note=S1_ABS_NOTE,
                        predicted_D0_8192_over_G=by_orient(pred, "s1", "D0_8192_over_G"))),
            ref_d0_over_di_sq=dict(value=sq_ratio(t_ref["cD0"], t_ref["cDi"]),
                                   predicted=by_orient(pred, "c", "D0_ref_over_Di_ref_sq")),
            width_8192=dict(value=sq_ratio(mean["cD0"], mean["cDi"]), predicted=by_orient(pred, "c", "width_8192_B")),
            up_lo=dict(r_b_core_up=b["core_up"], r_b_core_lo=b["core_lo"]),
            radial=dict(reference=ref["radial"],
                        probes_mean_up_over_d0=mean_or_none([p["radial"]["up_over_d0"] for p in probes]),
                        probes_mean_lo_over_di=mean_or_none([p["radial"]["lo_over_di"] for p in probes])),
            s1=dict(r_b_s1_D0=b["s1_D0"], predicted=by_orient(pred, "s1", "r_B_D0"), r_b_s1_Di=b["s1_Di"],
                    predicted_Di=by_orient(pred, "s1", "r_B_Di")),
            extrapolation_s1=dict(predicted=extra, r_D0_s1=r["D0"], r_b_s1_D0=b["s1_D0"])),
        todo7_check=point["todo7_check"], seconds=point["seconds"],
        max_memory_allocated_bytes=point["max_memory_allocated_bytes"])


def mean_or_none(xs):
    return None if any(x is None for x in xs) else statistics.fmean(xs)


# ----------------------------------------------------------------------------- all

def read_points(points_dir):
    """The two point JSONs, in the order of POINTS, each checked to be the point it is named for."""
    out = []
    for pt in L.POINTS:
        path = Path(points_dir) / f"point_step{pt['step']:06d}.json"
        p = json.loads(path.read_text())
        got = (p.get("point"), p.get("parent_run_id"), p.get("step"), p.get("save_sha256"))
        if got != (pt["name"], pt["parent_run_id"], pt["step"], pt["save_sha256"]):
            raise ValueError(f"{path} is {got}, not {pt['name']}")
        if len(p["probes"]) != 8:
            raise ValueError(f"{path} has {len(p['probes'])} probes, 8 expected")
        out.append((path, p))
    return out


def check_ledger(path):
    rec = json.loads(Path(path).read_text())
    if rec.get("status") != "complete" or rec.get("invalid") is True:
        raise ValueError(f"{path}: status {rec.get('status')}, invalid {rec.get('invalid')}; only a complete, "
                         "valid job is analysed (spec 13-3 sec. 5)")
    return dict(path=str(path), run_id=rec["run_id"], job_id=rec["job_id"], status=rec["status"])


CSV_COLUMNS = ("point", "step", "j", "val_loss", "r_N", "r_cD0", "r_cDi", "r_b_core_D0", "primary_low", "primary_high",
               "primary_inside", "secondary_low", "secondary_high", "secondary_inside", "r_b_core_Di", "r_b_core_up",
               "r_b_core_lo", "r_N_s1", "r_D0_s1", "r_Di_s1", "r_b_s1_D0", "r_b_s1_Di", "cv_cD0", "cv_flag",
               "abs_bias_low", "abs_bias_high", "abs_bias_s1_low", "abs_bias_s1_high", "ref_cD0_over_cDi_sq",
               "width_8192_c", "todo7_max_rel_diff", "total_seconds", "max_memory_allocated_bytes")


def csv_row(a):
    r, b, rec = a["r_real"], a["r_real_b"], a["recorded"]
    ab, s1 = rec["abs_bias"]["main"]["range"] or [None, None], rec["abs_bias"]["s1"]["range"] or [None, None]
    return dict(point=a["point"], step=a["step"], j=a["j"], val_loss=a["val_loss"], r_N=r["N"], r_cD0=r["cD0"],
                r_cDi=r["cDi"], r_b_core_D0=b["core_D0"], primary_low=a["primary"]["range"][0],
                primary_high=a["primary"]["range"][1], primary_inside=a["primary"]["inside"],
                secondary_low=a["secondary"]["range"][0], secondary_high=a["secondary"]["range"][1],
                secondary_inside=a["secondary"]["inside"], r_b_core_Di=b["core_Di"], r_b_core_up=b["core_up"],
                r_b_core_lo=b["core_lo"], r_N_s1=r["N_s1"], r_D0_s1=r["D0"], r_Di_s1=r["Di"], r_b_s1_D0=b["s1_D0"],
                r_b_s1_Di=b["s1_Di"], cv_cD0=rec["cv_probes"]["cv_cD0"], cv_flag=rec["cv_probes"]["flag"],
                abs_bias_low=ab[0], abs_bias_high=ab[1], abs_bias_s1_low=s1[0], abs_bias_s1_high=s1[1],
                ref_cD0_over_cDi_sq=rec["ref_d0_over_di_sq"]["value"], width_8192_c=rec["width_8192"]["value"],
                todo7_max_rel_diff=max(a["todo7_check"]["rel_diff"].values()),
                total_seconds=a["seconds"]["total"], max_memory_allocated_bytes=a["max_memory_allocated_bytes"])


def analyse(points_dir, predictions=PREDICTIONS, ledger=None):
    pred = load_predictions(predictions)
    ledger_rec = check_ledger(ledger) if ledger else None
    points = read_points(points_dir)
    per = [analyse_point(p, pred[pt["label"]]) for pt, (_, p) in zip(L.POINTS, points)]
    return dict(
        todo="todo11", spec="13-3", predictions=dict(path=str(predictions), sha256=sha256_file(predictions)),
        inputs=[dict(path=str(path), sha256=sha256_file(path)) for path, _ in points], ledger=ledger_rec,
        points={a["point"]: a for a in per},
        primary=dict(passed=all(a["primary"]["inside"] for a in per),
                     inside={a["point"]: a["primary"]["inside"] for a in per},
                     rule="r_real(B_core, D0) (c-weighted) inside the random prediction x [0.85, 1.18] at both points"),
        secondary=dict(inside={a["point"]: a["secondary"]["inside"] for a in per},
                       note="recorded, not a verdict: the two orientations' range"),
        cv_flag=any(a["recorded"]["cv_probes"]["flag"] for a in per))


def write(summary, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check42_summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    with open(out_dir / "check42_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for a in summary["points"].values():
            w.writerow(csv_row(a))
    return out_dir / "check42_summary.json", out_dir / "check42_points.csv"


def fmt(v):
    return "null" if v is None else f"{v:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--points", required=True, help="the directory with the two point_step*.json")
    ap.add_argument("--predictions", default=str(PREDICTIONS))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--ledger", default="", help="the job's ledger: only a complete, valid job is analysed")
    args = ap.parse_args(argv)
    try:
        summary = analyse(args.points, Path(args.predictions), args.ledger or None)
    except (OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    paths = write(summary, args.out_dir)
    for a in summary["points"].values():
        p = a["primary"]
        print(f"{a['point']} step {a['step']}: r_real(B_core, D0) {fmt(p['value'])}, primary range "
              f"[{p['range'][0]:.4f}, {p['range'][1]:.4f}] {'inside' if p['inside'] else 'outside'}; r(N) "
              f"{fmt(a['r_real']['N'])}, r(sum c D0) {fmt(a['r_real']['cD0'])}")
    print(f"primary: {'pass' if summary['primary']['passed'] else 'fail'}; written {paths[0]}, {paths[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
