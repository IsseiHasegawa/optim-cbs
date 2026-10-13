"""P1b stage 0 (spec 1-6): optimizer-state analysis of the P1 checkpoints of SOAP and KL-SOAP, r1 vs r2.

Descriptive: no pass/fail and no causal claim. Every parameter and every quantity is reported.

Inputs (read only): --in-dir/ckpt/<run_id>/final.pt and --in-dir/ledger/<run_id>.json of the r1 and r2 runs of soap and
klsoap in J2, and the Figure 4 CSV of spec 1-4 (per-tensor weight differences). Parameter names come from
check_correctness.optimizer_param_names / named_state. In both soap.py and kl_opt.py the eigenvectors are the
columns of Q: project() contracts the gradient's dimension with Q's first index (Q^T g, soap.py 252-256,
kl_opt.py 349-353) and project_back() with its second (Q g, soap.py 320-324, kl_opt.py 367-371).

Outputs: --out-json (O1-O4 per parameter, the O4 table and a summary), and per figure a PNG and a CSV in --out-dir,
with the rules of spec 1-4 sec. 3.1. Exit code 1 if a figure has overlapping or clipped text, or on an input error
(a Figure 4 value that differs from per_tensor_diff, mismatched states); 0 otherwise.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (run ids; puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)
from check_correctness import named_state, optimizer_param_names, per_tensor_diff  # noqa: E402
from p1_check import sha256_file  # noqa: E402

REPO = PC.REPO
METHODS = ("soap", "klsoap")
RUNS = ("r1", "r2")
# Spec 1-6 sec. 3 (approved before any of these quantities was computed).
OVERLAP_T, GAP_T, TINY_REL, GAP_FLOOR = 0.9, 1e-3, 1e-12, 1e-300
PANEL = {"soap": "SOAP run (every parameter in SOAP)", "klsoap": "KL-SOAP run (shaded: parameters in its SOAP part)"}
SUBTITLE = "P1b stage 0, descriptive, not a criterion; state after {step} steps"
SIDE_STYLE = {0: dict(marker="o", fill=True, dx=-0.15), 1: dict(marker="D", fill=False, dx=0.15)}
SHADE = "#ececec"
FIGURES = ("p1b_s0_o1_basis_overlap", "p1b_s0_o2_gaps", "p1b_s0_o3_ratio")


class DataError(Exception):
    """The inputs disagree with each other (r1 and r2 states, the Figure 4 CSV, the ledgers)."""


# ----------------------------------------------------------------------------- O1-O3 (float64, CPU)

def stats(x):
    return dict(min=float(np.min(x)), p5=float(np.percentile(x, 5)), median=float(np.median(x)),
                mean=float(np.mean(x)))


def basis_overlap(q1, q2):
    """O1: overlap_j = max_k |Q1^T Q2|[j, k], eigenvectors as columns (sign and order ignored)."""
    m = (q1.double().T @ q2.double()).abs()
    ov = m.max(dim=1).values.numpy()
    return dict(n=int(ov.size), **stats(ov), frac_below=float(np.mean(ov < OVERLAP_T)))


def eigen_spacing(gg):
    """O2: eigenvalues of the symmetrised GG, ascending; relative gaps (l[j+1] - l[j]) / max(|l[j+1]|, 1e-300)."""
    g = gg.double()
    lam = torch.linalg.eigvalsh((g + g.T) / 2).numpy()
    gaps = (lam[1:] - lam[:-1]) / np.maximum(np.abs(lam[1:]), GAP_FLOOR)
    pos = lam[lam > 0]
    return dict(n=int(lam.size), n_gaps=int(gaps.size),
                min_gap=float(gaps.min()) if gaps.size else None,
                median_gap=float(np.median(gaps)) if gaps.size else None,
                frac_gap_below=float(np.mean(gaps < GAP_T)) if gaps.size else None,
                frac_tiny=float(np.mean(lam <= TINY_REL * lam.max())),
                n_positive=int(pos.size), cond_positive=float(pos.max() / pos.min()) if pos.size else None)


def update_ratio(exp_avg, exp_avg_sq, eps):
    """O3: fraction of exp_avg_sq < eps^2 and r = |exp_avg| / (sqrt(exp_avg_sq) + eps), elementwise."""
    m, v = exp_avg.double().flatten(), exp_avg_sq.double().flatten()
    r = (m.abs() / (v.sqrt() + eps)).numpy()
    return dict(n=int(r.size), eps=eps, frac_v_below_eps2=float((v < eps * eps).double().mean()), max=float(r.max()),
                p99_9=float(np.percentile(r, 99.9)), p99=float(np.percentile(r, 99)), median=float(np.median(r)))


# ----------------------------------------------------------------------------- inputs

def per_parameter(named, names):
    """{parameter name: {state key: tensor}} from named_state's flat list ('opt.<name>.<key>')."""
    out = {name: {} for name, _ in names}
    for full, t in named:
        if full.startswith("opt."):
            name = max((n for n in out if full.startswith(f"opt.{n}.")), key=len)
            out[name][full[len(f"opt.{name}."):]] = t
    return out


def load_run(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    names = optimizer_param_names(ckpt["args"])
    named = named_state(ckpt, names)
    eps = {i: g["eps"] for g in ckpt["optimizer"]["param_groups"] for i in g["params"]}
    return dict(step=ckpt["step"], names=names, state=per_parameter(named, names), eps=eps,
                model=dict(ckpt["model"]), order=list(ckpt["model"]))


def sides(state):
    return sorted(int(m[1]) for k in state if (m := re.fullmatch(r"Q\[(\d+)\]", k)))


def read_fig4(path):
    with open(path, newline="") as f:
        return {(r["method"], r["tensor"]): float(r["rel_diff"]) for r in csv.DictReader(f)}


def weight_diff(name, w1, w2, fig4, method):
    """per_tensor_diff of the final weights (r1 as reference), which must equal the Figure 4 CSV value."""
    d, _ = per_tensor_diff([("model." + name, w1)], [("model." + name, w2)])
    csv_value = fig4.get((method, "model." + name))
    if csv_value != d:
        raise DataError(f"{method} model.{name}: per_tensor_diff {d!r}, Figure 4 CSV {csv_value!r}")
    return d


def analyse(method, runs, fig4):
    """Every parameter of the method's optimizer state, in optimizer index order."""
    r1, r2 = runs["r1"], runs["r2"]
    if r1["names"] != r2["names"] or r1["order"] != r2["order"]:
        raise DataError(f"{method}: r1 and r2 have different parameters")
    params = []
    for idx, (name, shape) in enumerate(r1["names"]):
        st = {t: runs[t]["state"][name] for t in RUNS}
        if sides(st["r1"]) != sides(st["r2"]) or runs["r1"]["eps"][idx] != runs["r2"]["eps"][idx]:
            raise DataError(f"{method} {name}: r1 and r2 differ in basis sides or eps")
        eps = r1["eps"][idx]
        entry = dict(index=idx, state_dict_index=r1["order"].index(name), name=name, shape=list(shape),
                     part="klsoap" if any(k.startswith("eigen_sqrt_inv") for k in st["r1"]) else "soap", eps=eps,
                     sides=[dict(side=i, o1=basis_overlap(st["r1"][f"Q[{i}]"], st["r2"][f"Q[{i}]"]),
                                 o2={t: eigen_spacing(st[t][f"GG[{i}]"]) for t in RUNS})
                            for i in sides(st["r1"])],
                     o3={t: update_ratio(st[t]["exp_avg"], st[t]["exp_avg_sq"], eps) for t in RUNS}
                     if "exp_avg_sq" in st["r1"] else None,
                     weight_rel_diff=weight_diff(name, r1["model"][name], r2["model"][name], fig4, method))
        params.append(entry)
    return params


def o4_table(method, params):
    """One row per (parameter, side); a parameter without a basis has one row with side null."""
    rows = []
    for p in params:
        for s in p["sides"] or [None]:
            rows.append(dict(parameter=p["name"], method=method, part=p["part"], side=s and s["side"],
                             o1=s and s["o1"], o2_r1=s and s["o2"]["r1"], o2_r2=s and s["o2"]["r2"],
                             o3_r1=p["o3"] and p["o3"]["r1"], o3_r2=p["o3"] and p["o3"]["r2"],
                             weight_rel_diff=p["weight_rel_diff"]))
    return rows


def spread(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), min=min(values), median=float(np.median(values)), max=max(values)) if values else None


def summary(params):
    """Per part: the spread (min, median, max) over its parameters or sides of each headline quantity."""
    out = {}
    for part in sorted({p["part"] for p in params}):
        ps = [p for p in params if p["part"] == part]
        ss = [s for p in ps for s in p["sides"]]
        out[part] = dict(
            parameters=len(ps), parameters_with_basis=sum(bool(p["sides"]) for p in ps), basis_sides=len(ss),
            eps=sorted({p["eps"] for p in ps}),
            o1_frac_below=spread([s["o1"]["frac_below"] for s in ss]), o1_min=spread([s["o1"]["min"] for s in ss]),
            **{f"o2_frac_gap_below_{t}": spread([s["o2"][t]["frac_gap_below"] for s in ss]) for t in RUNS},
            **{f"o2_frac_tiny_{t}": spread([s["o2"][t]["frac_tiny"] for s in ss]) for t in RUNS},
            **{f"o3_frac_v_below_eps2_{t}": spread([p["o3"][t]["frac_v_below_eps2"] for p in ps if p["o3"]])
               for t in RUNS},
            **{f"o3_max_ratio_{t}": spread([p["o3"][t]["max"] for p in ps if p["o3"]]) for t in RUNS},
            weight_rel_diff=spread([p["weight_rel_diff"] for p in ps]))
    return out


# ----------------------------------------------------------------------------- figures

def group_ticks(ax, order):
    """Ticks at the group boundaries and group names at the centres, as Figure 4 of spec 1-4."""
    groups = [PF.tensor_group(n) for n in order]
    starts = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
    ends = starts[1:] + [len(groups)]
    ax.set_xticks([s - 0.5 for s in starts] + [len(groups) - 0.5], minor=True)
    ax.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [groups[s] for s in starts], rotation=90)
    ax.tick_params(axis="x", which="major", length=0)
    ax.tick_params(axis="x", which="minor", length=4)
    ax.set_xlim(-1, len(groups))
    ax.grid(False, axis="x", which="major")
    ax.grid(True, axis="x", which="minor", color=PF.GRID, linewidth=0.8)


def shade_soap_part(ax, method, params):
    if method != "klsoap":
        return
    for p in params:
        if p["part"] == "soap":
            ax.axvspan(p["state_dict_index"] - 0.5, p["state_dict_index"] + 0.5, color=SHADE, zorder=0,
                       linewidth=0, label="SOAP part" if not any(h.get_label() == "SOAP part" for h in ax.patches)
                       else None)


def legend(ax, title):
    # Outside the axes, so that no point is hidden behind it.
    ax.legend(fontsize=8, title=title, title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def points(ax, xs, ys, color, marker, fill, label):
    ax.plot(xs, ys, linestyle="none", marker=marker, markersize=PF.MS, color=color, markeredgewidth=1.5,
            markerfacecolor=color if fill else "white", label=label)


def fig_o1(res, meta):
    fig, axes = PF.new_figure(11, 8.6, 2, 1)
    rows = []
    for ax, m in zip(axes, METHODS):
        params = res[m]["parameters"]
        shade_soap_part(ax, m, params)
        for side, st in SIDE_STYLE.items():
            sel = [(p, s) for p in params for s in p["sides"] if s["side"] == side]
            points(ax, [p["state_dict_index"] + st["dx"] for p, _ in sel], [s["o1"]["frac_below"] for _, s in sel],
                   PF.INK, st["marker"], st["fill"], f"side {side}")
            rows += [[m, p["part"], p["state_dict_index"], p["name"], side, s["o1"]["n"], s["o1"]["frac_below"]]
                     for p, s in sel]
        group_ticks(ax, res[m]["state_dict_order"])
        PF.style(ax, PANEL[m], "parameter (state-dict order)", f"fraction of eigenvectors\nwith overlap < {OVERLAP_T}"
                 " (dimensionless)")
        legend(ax, "basis side\n(weight dim)")
    PF.finish(fig, "O1: agreement of the eigenbases of r1 and r2 (overlap = max_k |Q1^T Q2|, columns)",
              SUBTITLE.format(step=meta["step"]), meta, "ckpt/<run_id>/final.pt, optimizer state Q")
    return fig, ["method", "part", "state_dict_index", "parameter", "side", "n", "frac_overlap_below_0.9"], rows


def fig_o2(res, meta):
    fig, axes = PF.new_figure(11, 8.6, 2, 1)
    rows = []
    for ax, m in zip(axes, METHODS):
        params = res[m]["parameters"]
        shade_soap_part(ax, m, params)
        for t, dx in (("r1", -0.06), ("r2", 0.06)):
            for side, st in SIDE_STYLE.items():
                sel = [(p, s) for p in params for s in p["sides"] if s["side"] == side]
                ys = [s["o2"][t]["frac_gap_below"] for _, s in sel]
                points(ax, [p["state_dict_index"] + st["dx"] + dx for p, _ in sel], ys, PF.RUN_STYLE[t]["color"],
                       PF.RUN_STYLE[t]["marker"], st["fill"], f"{t}, side {side}")
                rows += [[m, p["part"], t, p["state_dict_index"], p["name"], side, s["o2"][t]["n_gaps"],
                          s["o2"][t]["frac_gap_below"]] for p, s in sel]
        group_ticks(ax, res[m]["state_dict_order"])
        PF.style(ax, PANEL[m], "parameter (state-dict order)", f"fraction of relative\neigenvalue gaps < {GAP_T:g}"
                 " (dimensionless)")
        legend(ax, "run, basis side")
    PF.finish(fig, "O2: spacing of the eigenvalues of GG, r1 and r2",
              SUBTITLE.format(step=meta["step"]), meta, "ckpt/<run_id>/final.pt, optimizer state GG")
    return fig, ["method", "part", "run", "state_dict_index", "parameter", "side", "n_gaps",
                 "frac_rel_gap_below_1e-3"], rows


def fig_o3(res, meta):
    fig, axes = PF.new_figure(11, 8.6, 2, 1)
    rows = []
    for ax, m in zip(axes, METHODS):
        params = [p for p in res[m]["parameters"] if p["o3"]]
        shade_soap_part(ax, m, params)
        for t, dx in (("r1", -0.12), ("r2", 0.12)):
            points(ax, [p["state_dict_index"] + dx for p in params], [p["o3"][t]["max"] for p in params],
                   PF.RUN_STYLE[t]["color"], PF.RUN_STYLE[t]["marker"], True, t)
            rows += [[m, p["part"], t, p["state_dict_index"], p["name"], p["o3"][t]["n"], p["o3"][t]["max"]]
                     for p in params]
        ax.set_yscale("log")
        group_ticks(ax, res[m]["state_dict_order"])
        PF.style(ax, PANEL[m], "parameter (state-dict order)", "max update ratio r\n(dimensionless, log scale)")
        legend(ax, "run")
    PF.finish(fig, "O3: largest update ratio r = |exp_avg| / (sqrt(exp_avg_sq) + eps), r1 and r2",
              SUBTITLE.format(step=meta["step"]), meta, "ckpt/<run_id>/final.pt, optimizer state exp_avg, exp_avg_sq")
    return fig, ["method", "part", "run", "state_dict_index", "parameter", "n", "max_ratio"], rows


def make_figures(res, meta):
    """{name: (figure, CSV header, CSV rows)}; res is the "methods" block of the output JSON."""
    return {name: maker(res, meta) for name, maker in zip(FIGURES, (fig_o1, fig_o2, fig_o3))}


# ----------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P1"))
    p.add_argument("--j2-job", type=int, default=49111398)
    p.add_argument("--fig4-csv", default=str(REPO / "experiments" / "exp01_pilot" / "figures" /
                                             "p1_fig4_weight_diff.csv"))
    p.add_argument("--out-json", default=str(REPO / "experiments" / "exp01_pilot" / "results" /
                                             "p1b_stage0_state.json"))
    p.add_argument("--out-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    args = p.parse_args(argv)
    out_json = Path(args.out_json)
    if out_json.exists():
        p.error(f"{out_json} exists; an earlier result is never overwritten")
    root = Path(args.in_dir)
    fig4 = read_fig4(args.fig4_csv)
    inputs = {str(Path(args.fig4_csv).resolve()): sha256_file(args.fig4_csv)}
    res, revisions, steps = {}, set(), set()
    for m in METHODS:
        runs = {}
        for t in RUNS:
            rid = PC.run_id(m, t, args.j2_job)
            ckpt, ledger = root / "ckpt" / rid / "final.pt", root / "ledger" / f"{rid}.json"
            inputs.update({str(ckpt.resolve()): sha256_file(ckpt), str(ledger.resolve()): sha256_file(ledger)})
            revisions.add(json.loads(ledger.read_text())["protocol_revision"])
            runs[t] = load_run(ckpt)
            steps.add(runs[t]["step"])
        params = analyse(m, runs, fig4)
        res[m] = dict(run_ids={t: PC.run_id(m, t, args.j2_job) for t in RUNS}, state_dict_order=runs["r1"]["order"],
                      parameters=params, summary=summary(params))
        print(f"{m}: {len(params)} parameters; " + "; ".join(
            f"part {part}: {s['parameters']} parameters, {s['basis_sides']} basis sides, eps {s['eps']}"
            for part, s in res[m]["summary"].items()))
    # The source line names one commit and the subtitle one step; every run must agree.
    if len(revisions) != 1 or not re.fullmatch(r"[0-9a-f]{40}", next(iter(revisions))):
        raise DataError(f"protocol_revision of the four runs: {sorted(revisions)}")
    if len(steps) != 1:
        raise DataError(f"checkpoint steps of the four runs: {sorted(steps)}")
    meta = dict(j2=args.j2_job, commit=next(iter(revisions)), step=next(iter(steps)))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for name, (fig, header, rows) in make_figures(res, meta).items():
        fig.savefig(out / f"{name}.png", dpi=PF.DPI)
        with open(out / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        problems = PF.text_problems(fig)
        PF.plt.close(fig)
        report.append(dict(figure=name, png=f"{name}.png", csv=f"{name}.csv", rows=len(rows), text_problems=problems))
        print(f"{name}: {out / (name + '.png')}, {name}.csv ({len(rows)} rows); text layout: "
              + ("OK" if not problems else f"{len(problems)} problem(s)"))
        for problem in problems:
            print(f"  {problem}")

    result = dict(
        script="experiments/exp01_pilot/p1b_stage0_state.py", spec="specs/exp01/1-6_p1b_stage0_state.md",
        description="P1b stage 0, descriptive, not a criterion", j2_job=args.j2_job, commit=meta["commit"],
        step=meta["step"], inputs=inputs,
        eigenvectors="columns of Q: project() is Q^T g (soap.py 252-256, kl_opt.py 349-353), project_back() is Q g "
                     "(soap.py 320-324, kl_opt.py 367-371)",
        thresholds=dict(overlap=OVERLAP_T, rel_gap=GAP_T, tiny_eigenvalue_rel=TINY_REL, gap_floor=GAP_FLOOR,
                        exp_avg_sq="eps^2 with eps from the parameter's group"),
        methods=res, o4_table=[row for m in METHODS for row in o4_table(m, res[m]["parameters"])], figures=report)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for m in METHODS:
        for part, s in res[m]["summary"].items():
            print(f"\nsummary {m}, part {part} (min / median / max over its parameters or basis sides):")
            for k, v in s.items():
                if isinstance(v, dict):
                    print(f"  {k}: n {v['n']}, {v['min']:.4g} / {v['median']:.4g} / {v['max']:.4g}")
    layout_ok = all(not r["text_problems"] for r in report)
    print(f"\np1b_stage0_state: {'OK' if layout_ok else 'ERROR (text layout)'}; results written to {out_json}")
    return 0 if layout_ok else 1


if __name__ == "__main__":
    sys.exit(main())
