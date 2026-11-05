"""TODO12 stage 2, T17 (todo12.md 段階2「測る指標」の曲線の照合; not part of any verdict).
Reads the stage-2 verdict JSON (track3_cmp_s2_check.py output; each judged run's val_curve) and the 20 public Track 3
logs it lists under reference.<method>.logs (paths in a Modded-NanoGPT checkout at commit 4ea6b93: #36
records/track_3_optimization/results/20260610_tuned_baseline_3250/, #37 .../20260611_muonh_tuned_aux_3250/), and
writes, per method, one figure (todo12_s2_curves_<method>.png) of the val loss of each run and of the mean of the 3
at the steps both have (0, 125, ..., 3250), minus the mean of the public 10, with the public 10's min-max band (left:
all steps; right: steps 1,000-3,250); a CSV of the values; and a table of the points outside the public 10's range
(count, step, side). Each public log's SHA-256 and its step-3,250 value are checked against the verdict JSON.
Standard library + matplotlib. In the repository the CSV and the table go to results/, the figures to figures/:
    python todo12_s2_curves.py experiments/exp03_track3_baseline/results/todo12_s2_check.json <modded-nanogpt checkout> \
        experiments/exp03_track3_baseline/results experiments/exp03_track3_baseline/figures
"""
import csv, hashlib, json, re, sys
from fractions import Fraction
from pathlib import Path

LINE = re.compile(r"^step:(\d+)/3250 val_loss:([0-9.]+|nan|inf)", re.M)
STEPS = list(range(0, 3251, 125))


def public(root, method, ref):
    curves = {}
    for x in ref["logs"]:
        data = (Path(root) / x["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == x["sha256"], f"{x['path']}: SHA-256 differs from the verdict JSON"
        vals = {int(st): v for st, v in LINE.findall(data.decode())}
        assert vals[3250] == x["val_loss_3250"], f"{x['path']}: step 3,250 differs from the verdict JSON"
        curves[x["path"]] = [Fraction(vals[st]) for st in STEPS]
    assert len(curves) == 10, (method, len(curves))
    return curves


def main(verdict, root, res, figs):
    res, figs = Path(res), Path(figs)
    res.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    v = json.loads(Path(verdict).read_text())
    rows, summary = [], {}
    for method in ("muonw", "muonh"):
        pub = public(root, method, v["reference"][method])
        pm = [sum(c[i] for c in pub.values()) / 10 for i in range(len(STEPS))]
        lo = [min(c[i] for c in pub.values()) for i in range(len(STEPS))]
        hi = [max(c[i] for c in pub.values()) for i in range(len(STEPS))]
        runs = sorted(v["recorded_only"][method]["runs"], key=lambda r: r["seed"])
        ours = {}
        for r in runs:
            cv = {int(s): Fraction(x) for s, x in r["val_curve"]}
            assert sorted(cv) == STEPS, (r["run_id"], sorted(cv))
            ours[f"seed {r['seed']}"] = [cv[s] for s in STEPS]
        ours["mean of 3"] = [sum(ours[f"seed {k}"][i] for k in (0, 1, 2)) / 3 for i in range(len(STEPS))]
        out_of = {}
        for name, vals in ours.items():
            pts = [(STEPS[i], "high" if x > hi[i] else "low") for i, x in enumerate(vals) if x > hi[i] or x < lo[i]]
            out_of[name] = pts
        summary[method] = dict(record=v["reference"][method]["record"],
                               run_ids={f"seed {r['seed']}": r["run_id"] for r in runs},
                               outside_public_range={k: [dict(step=s, side=side) for s, side in p] for k, p in out_of.items()},
                               n_outside={k: len(p) for k, p in out_of.items()})
        for i, s in enumerate(STEPS):
            row = dict(method=method, step=s, public_mean=float(pm[i]), public_min=float(lo[i]), public_max=float(hi[i]))
            for name, vals in ours.items():
                row[name.replace(" ", "_")] = float(vals[i])
                row[name.replace(" ", "_") + "_minus_public_mean"] = float(vals[i] - pm[i])
            rows.append(row)
        summary[method]["series"] = dict(steps=STEPS, public_mean=[float(x) for x in pm], lo=[float(x) for x in lo],
                                         hi=[float(x) for x in hi],
                                         ours={k: [float(x) for x in vals] for k, vals in ours.items()})
    with open(res / "todo12_s2_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (res / "todo12_s2_curves_outside.json").write_text(json.dumps(
        {m: {k: s[k] for k in ("record", "run_ids", "n_outside", "outside_public_range")} for m, s in summary.items()},
        indent=1) + "\n")
    plot(summary, figs)


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    seed_color = {"seed 0": "#2a78d6", "seed 1": "#eb6834", "seed 2": "#1baf7a"}
    title = {"muonw": "MuonW (record #36)", "muonh": "MuonH (record #37)"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "font.family": "DejaVu Sans"})
    for m in ("muonw", "muonh"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=surface, gridspec_kw=dict(wspace=0.25))
        s = summary[m]["series"]
        st, pm = s["steps"], s["public_mean"]
        lo = [a - b for a, b in zip(s["lo"], pm)]; hi = [a - b for a, b in zip(s["hi"], pm)]
        for col, (x0, label) in enumerate(((0, "all steps"), (1000, "steps 1,000-3,250 (zoom)"))):
            ax = axes[col]; ax.set_facecolor(surface)
            idx = [i for i, x in enumerate(st) if x >= x0]
            xs = [st[i] for i in idx]
            ax.fill_between(xs, [lo[i] for i in idx], [hi[i] for i in idx], color="#c9c8c2", alpha=0.6, lw=0,
                            label="public 10 runs: min-max")
            ax.axhline(0, color=ink2, lw=1, ls="--", label="public 10 runs: mean")
            for name in ("seed 0", "seed 1", "seed 2"):
                ys = [s["ours"][name][i] - pm[i] for i in idx]
                ax.plot(xs, ys, color=seed_color[name], lw=1.5, marker="o", ms=3, label=f"ours, {name}")
            ys = [s["ours"]["mean of 3"][i] - pm[i] for i in idx]
            ax.plot(xs, ys, color=ink, lw=2.4, label="ours, mean of 3")
            ax.grid(True, color=grid, lw=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xlabel("training step")
            ax.set_ylabel("val loss minus public 10-run mean")
            ax.set_title(label, fontsize=11, color=ink, loc="left")
            if col == 1:
                ax.set_xlim(950, 3300)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
        fig.suptitle(f"TODO12 stage 2, {title[m]}: validation curves against the public record "
                     "(125-step evals, 1x batch, K = 3,250)", fontsize=12, color=ink, x=0.01, ha="left")
        fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.22)
        fig.savefig(out / f"todo12_s2_curves_{m}.png", dpi=150, facecolor=surface)
        plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:5])
