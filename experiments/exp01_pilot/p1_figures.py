"""P1 figures (spec 1-4), made by code from the P1 outputs. They illustrate the P1 record of
experiments/exp01_pilot/README.md; they add no criterion and change no verdict (Figure 4 is an observation).

Inputs: --in-dir (copies of the P1 outputs: ledger/, ckpt/<run_id>/eval_curve.jsonl, ckpt/<run_id>/final.pt), W&B
train/loss through p1_check.read_wandb (unless --no-wandb), and --verdict (p1_check.py's output) for the consistency
check of spec 1-4 sec. 3.3. Every plotted value is read from these inputs.

Outputs in --out-dir: one PNG (200 dpi) and one CSV (the plotted data) per figure, and p1_figures_check.json (the
consistency check and the text-layout check). Exit code 1 if a value disagrees with the verdict, if any two text
boxes of a rendered figure overlap, or if a text box is clipped by the figure edge; 0 otherwise.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
from check_correctness import per_tensor_diff  # noqa: E402
from p1_check import read_wandb  # noqa: E402

REPO = PC.REPO
RUNS = ("r1", "r2")
FIGURES = ("p1_fig1_train_loss", "p1_fig1d_train_loss_diff", "p1_fig2_val_loss", "p1_fig3_step_time",
           "p1_fig4_weight_diff")
WANDB_FIGURES = ("p1_fig1_train_loss", "p1_fig1d_train_loss_diff")
# Spec 1-4 sec. 3.1-2 (palette checked with the dataviz validator on a light surface).
RUN_STYLE = {"r1": dict(color="#2a78d6", linestyle="-", marker="o"),
             "r2": dict(color="#eb6834", linestyle="--", marker="s")}
METHOD_STYLE = {"adamw": dict(color="#2a78d6", marker="o"), "soap": dict(color="#eb6834", marker="s"),
                "muon": dict(color="#1baf7a", marker="^"), "klsoap": dict(color="#eda100", marker="D")}
NODIAG_COLOR = "#8c8c8c"  # the reference bar of Figure 3: neutral, so that r1 / r2 keep their colours
INK, MUTED, GRID = "#222222", "#555555", "#e3e3e3"
LW, MS, DPI = 2, 7, 200
REL_TOL = 1e-12  # spec 1-4 sec. 3.3
LOSS = "(cross-entropy, nats/token)"
STEP = "step (optimizer update)"


class DataError(Exception):
    """The inputs do not allow a faithful figure (missing run, mismatched commit, unequal step sets)."""


# ----------------------------------------------------------------------------- inputs

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def tensor_group(name):
    """embedding / block <i> / final norm, from the state-dict name of train.py's GPT."""
    if name.startswith("embed."):
        return "embedding"
    m = re.match(r"blocks\.(\d+)\.", name)
    if m:
        return f"block {m[1]}"
    return "final norm" if name.startswith("norm.") else name


def weight_diffs(root, rids):
    """[(name, group, d)] in state-dict order; d from check_correctness.per_tensor_diff for that one tensor."""
    models = {t: torch.load(root / "ckpt" / rids[t] / "final.pt", map_location="cpu", weights_only=False)["model"]
              for t in RUNS}
    if list(models["r1"]) != list(models["r2"]):
        raise DataError(f"the final.pt state dicts of {rids['r1']} and {rids['r2']} differ in structure")
    out = []
    for k, a in models["r1"].items():
        d, _ = per_tensor_diff([("model." + k, a)], [("model." + k, models["r2"][k])])
        out.append(("model." + k, tensor_group(k), d))
    return out


def load(in_dir, j2, commit, wandb_on):
    root = Path(in_dir)
    rid = {(m, t): PC.run_id(m, t, j2) for m, t in PC.J2_RUNS}
    ledgers = {k: json.loads((root / "ledger" / f"{r}.json").read_text()) for k, r in rid.items()}
    # The source line names the commit; it must be the commit of every plotted run.
    wrong = {r: ledgers[k].get("protocol_revision") for k, r in rid.items()
             if ledgers[k].get("protocol_revision") != commit}
    if wrong:
        raise DataError(f"protocol_revision differs from --commit {commit}: {wrong}")
    curves = {(m, t): read_jsonl(root / "ckpt" / rid[m, t] / "eval_curve.jsonl") for m in PC.OPTIMIZERS for t in RUNS}
    hist, without_loss = None, {}
    if wandb_on:
        runs = read_wandb(PC.ENTITY, PC.PROJECT, PC.GROUP)
        hist = {}
        for m in PC.OPTIMIZERS:
            for t in RUNS:
                found = runs.get(rid[m, t], [])
                if len(found) != 1:
                    raise DataError(f"{len(found)} W&B runs named {rid[m, t]} in group {PC.GROUP}")
                # The scan can also return the rows of steps that logged other keys only (step 0, the evaluation
                # points), with train/loss null; those steps have no training loss and are left out (listed).
                hist[m, t] = {s: v for s, v in sorted(found[0].items()) if v is not None}
                without_loss[rid[m, t]] = sorted(s for s, v in found[0].items() if v is None)
    weights = {m: weight_diffs(root, {t: rid[m, t] for t in RUNS}) for m in PC.OPTIMIZERS}
    return dict(root=root, j2=j2, commit=commit, rid=rid, ledgers=ledgers, curves=curves, hist=hist, weights=weights,
                wandb_steps_without_train_loss=without_loss)


# ----------------------------------------------------------------------------- figures

def new_figure(width, height, nrows=1, ncols=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), dpi=DPI, layout="constrained", squeeze=False)
    fig.get_layout_engine().set(rect=(0, 0.32 / height, 1, 1 - 0.32 / height))  # room for the source line
    return fig, list(axes.ravel())


def finish(fig, title, subtitle, data, source):
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=INK)
    fig.text(0.01, 0.08 / fig.get_figheight(), f"exp01 P1, J2 job {data['j2']}, commit {data['commit'][:7]}, {source}",
             fontsize=8, color=MUTED, ha="left", va="bottom")


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#b0b0b0")


def fig1(data):
    fig, axes = new_figure(10, 7.6, 2, 2)
    rows = []
    for ax, m in zip(axes, PC.OPTIMIZERS):
        for t in RUNS:
            h = data["hist"][m, t]
            ax.plot(list(h), list(h.values()), label=t, linewidth=LW, markersize=MS, **RUN_STYLE[t])
            rows += [[m, t, data["rid"][m, t], s, v] for s, v in h.items()]
        style(ax, m, STEP, f"training loss\n{LOSS}")
        ax.legend(fontsize=8)
    finish(fig, "Training loss, r1 vs r2", "W&B train/loss at the logged steps; y-scales independent per panel",
           data, f"W&B train/loss, group {PC.GROUP}")
    return fig, ["method", "run", "run_id", "step", "train_loss"], rows


def train_loss_diffs(data, m):
    h1, h2 = data["hist"][m, "r1"], data["hist"][m, "r2"]
    if list(h1) != list(h2):
        raise DataError(f"{m}: logged steps differ between r1 {list(h1)} and r2 {list(h2)}")
    return {s: (h1[s], h2[s], abs(h1[s] - h2[s])) for s in h1}


def fig1d(data):
    fig, (ax,) = new_figure(7.5, 4.8)
    rows = []
    for m in PC.OPTIMIZERS:
        diffs = train_loss_diffs(data, m)
        ax.plot(list(diffs), [v[2] for v in diffs.values()], label=m, linewidth=LW, markersize=MS,
                **METHOD_STYLE[m])
        rows += [[m, s, a, b, d] for s, (a, b, d) in diffs.items()]
    style(ax, "All four methods, one shared y-scale", STEP, f"|training loss r1 - r2|\n{LOSS}")
    ax.legend(fontsize=8)
    finish(fig, "Training loss difference between r1 and r2", "W&B train/loss at the logged steps", data,
           f"W&B train/loss, group {PC.GROUP}")
    return fig, ["method", "step", "train_loss_r1", "train_loss_r2", "abs_diff"], rows


def val_points(data, m, t):
    return [x for x in data["curves"][m, t] if x["kind"] in ("point", "final_subset")]


def fig2(data):
    fig, axes = new_figure(10, 7.6, 2, 2)
    rows, seqs, precs = [], set(), set()
    for ax, m in zip(axes, PC.OPTIMIZERS):
        for t in RUNS:
            pts = val_points(data, m, t)
            ax.plot([x["step"] for x in pts], [x["val/loss"] for x in pts], label=t, linewidth=LW, markersize=MS,
                    **RUN_STYLE[t])
            rows += [[m, t, data["rid"][m, t], x["kind"], x["step"], x["tokens"], x["val/loss"], x["eval_seqs"],
                      x["eval_precision"]] for x in pts]
            seqs.update(x["eval_seqs"] for x in pts)
            precs.update(x["eval_precision"] for x in pts)
        ax.set_xticks(sorted({x["step"] for x in val_points(data, m, "r1")}))
        style(ax, m, STEP, f"validation loss\n{LOSS}")
        ax.legend(fontsize=8)
    subset = f"{'/'.join(map(str, sorted(seqs)))} dev sequences, {'/'.join(sorted(precs))}"
    finish(fig, "Validation loss, r1 vs r2", f"{subset}; point evaluations and the final subset evaluation; "
           "y-scales independent per panel", data, "ckpt/<run_id>/eval_curve.jsonl (kind point, final_subset)")
    return fig, ["method", "run", "run_id", "kind", "step", "tokens", "val_loss", "eval_seqs", "eval_precision"], rows


def step_times(data, m):
    return {t: data["ledgers"][m, t]["throughput"]["step_time_median_s"] for t in ("r1", "r2", "nodiag")}


def sig3(v):
    """Three significant digits, trailing zeros kept (33.0, not 33)."""
    return f"{v:#.3g}".rstrip(".")


def fig3(data):
    fig, (ax,) = new_figure(7.5, 5.2)
    methods, width = ("adamw", "klsoap"), 0.26
    colors = {"r1": RUN_STYLE["r1"]["color"], "r2": RUN_STYLE["r2"]["color"], "nodiag": NODIAG_COLOR}
    rows, top = [], 0.0
    for g, m in enumerate(methods):
        med = step_times(data, m)
        ms = {t: v * 1000 for t, v in med.items()}
        marks = {"keep": ms["nodiag"] * (1 + PC.KEEP), "every_k": ms["nodiag"] * (1 + PC.EVERY_K)}
        over = PC.overhead(med["r1"], med["r2"], med["nodiag"])
        for i, t in enumerate(("r1", "r2", "nodiag")):
            x = g + (i - 1) * width
            ax.bar(x, ms[t], width * 0.92, color=colors[t], label=t if g == 0 else None)
            ax.text(x, ms[t] / 2, sig3(ms[t]), ha="center", va="center", fontsize=8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"))
            rows.append([m, t, data["rid"][m, t], med[t], ms[t], marks["keep"], marks["every_k"], over])
        x0, x1 = g - 1.5 * width, g + 0.5 * width  # over the r1 and r2 bars, which are compared with nodiag
        # Labels left of the marks, clear of the bars; the lower one below its mark and the upper one above it,
        # because the two marks can be closer than a line of text.
        for key, label, va in (("keep", f"{PC.KEEP:.0%}", "top"), ("every_k", f"{PC.EVERY_K:.0%}", "bottom")):
            ax.hlines(marks[key], x0, x1, colors=INK, linestyles="--", linewidth=1.2)
            ax.text(x0 - 0.03, marks[key], label, ha="right", va=va, fontsize=8, color=INK)
        top = max(top, marks["every_k"], ms["r1"], ms["r2"])
        ax.text(g, marks["every_k"] * 1.09, f"overhead {over:+.1%}", ha="center", va="bottom", fontsize=9,
                color=INK)
    ax.set_ylim(0, top * 1.25)
    ax.set_xlim(-0.75, len(methods) - 0.45)
    ax.set_xticks(range(len(methods)), methods)
    style(ax, f"Per-step diagnostics on (r1, r2) and off (nodiag); marks at nodiag x (1 + "
              f"{PC.KEEP:.0%}) and x (1 + {PC.EVERY_K:.0%})", "method", "step time, median (ms)")
    ax.title.set_fontsize(9)
    fig.legend(loc="outside right upper", fontsize=8, title="run", title_fontsize=8)
    finish(fig, "Step time with and without per-step diagnostics (check 1-D)",
           "overhead = mean(r1, r2) / nodiag - 1 (README 1-D)", data, "ledger throughput.step_time_median_s")
    return fig, ["method", "run", "run_id", "step_time_median_s", "step_time_median_ms", "nodiag_x_keep_ms",
                 "nodiag_x_every_k_ms", "overhead"], rows


def fig4(data):
    fig, axes = new_figure(11, 8.4, 2, 2)
    rows = []
    for ax, m in zip(axes, PC.OPTIMIZERS):
        diffs = data["weights"][m]
        shown = [(i, d) for i, (_, _, d) in enumerate(diffs) if math.isfinite(d) and d > 0]
        ax.plot([i for i, _ in shown], [d for _, d in shown], linestyle="none", markersize=MS,
                **METHOD_STYLE[m])
        ax.set_yscale("log")
        rows += [[m, i, name, group, d] for i, (name, group, d) in enumerate(diffs)]
        groups = [g for _, g, _ in diffs]
        starts = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
        ends = starts[1:] + [len(groups)]
        ax.set_xticks([s - 0.5 for s in starts] + [len(groups) - 0.5], minor=True)
        ax.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [groups[s] for s in starts], rotation=90)
        ax.tick_params(axis="x", which="major", length=0)
        ax.tick_params(axis="x", which="minor", length=4)
        ax.set_xlim(-1, len(groups))  # half a tensor more than the boundaries, so that the end markers are whole
        style(ax, m, "tensor (state-dict order)", "relative difference r1 vs r2\n(dimensionless, log scale)")
        ax.grid(False, axis="x", which="major")
        ax.grid(True, axis="x", which="minor", color=GRID, linewidth=0.8)
        if len(shown) < len(diffs):
            ax.text(0.99, 0.02, f"{len(diffs) - len(shown)} of {len(diffs)} tensors not shown (d = 0 or not finite)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    finish(fig, "Final weights: per-tensor relative difference, r1 vs r2",
           "d = max|r1 - r2| / max|r1| per tensor (check_correctness.per_tensor_diff)\n"
           "observation, not a P1 criterion; y-scales independent per panel", data,
           "ckpt/<run_id>/final.pt, model state dicts")
    return fig, ["method", "index", "tensor", "group", "rel_diff"], rows


# ----------------------------------------------------------------------------- checks

def describe(t):
    return repr(t.get_text().replace("\n", " ")[:60])


def text_boxes(fig):
    """(description, window extent) of every visible text of the rendered figure: titles, axis labels, the tick
    labels inside the view, each legend as one box, and every other text (source line, bar and mark labels)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes, skip = [], set()
    for ax in fig.axes:
        for axis, name in ((ax.xaxis, "x tick"), (ax.yaxis, "y tick")):
            lo, hi = sorted(axis.get_view_interval())
            eps = (hi - lo) * 1e-9
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for label in (tick.label1, tick.label2):
                    skip.add(id(label))
                    if label.get_visible() and label.get_text().strip() and lo - eps <= tick.get_loc() <= hi + eps:
                        boxes.append((f"{name} {describe(label)}", label.get_window_extent(renderer)))
    legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
    for legend in filter(None, legends):
        skip.update(id(t) for t in legend.get_texts() + [legend.get_title()])
        boxes.append(("legend", legend.get_window_extent(renderer)))
    for t in fig.findobj(Text):
        if id(t) not in skip and t.get_visible() and t.get_text().strip():
            boxes.append((describe(t), t.get_window_extent(renderer)))
    return boxes


def text_problems(fig):
    """Overlapping pairs of text boxes, and text boxes not inside the figure, of the rendered layout."""
    boxes, problems = text_boxes(fig), []
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1:]:
            inter = Bbox.intersection(ba, bb)
            if inter is not None and inter.width * inter.height > 1.0:  # more than one pixel
                problems.append(f"overlap: {a} and {b}")
    frame = fig.bbox.padded(0.5)
    for a, ba in boxes:
        if not (frame.contains(ba.x0, ba.y0) and frame.contains(ba.x1, ba.y1)):
            problems.append(f"clipped by the figure edge: {a}")
    return problems


def rel_diff(a, b):
    if a is None or b is None:
        return None
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale else 0.0


def first_max(values):
    """(index, value) of the first maximum, the tie rule of per_tensor_diff."""
    i = max(range(len(values)), key=lambda k: (values[k], -k))
    return i, values[i]


def consistency(data, verdict, made):
    """Spec 1-4 sec. 3.3: values recomputed from the plotted data next to the same values of the verdict."""
    out = []
    methods = {m["method"]: m["recorded"] for m in verdict["1-C"]["methods"]}

    def add(method, quantity, value, ref, source):
        diff = rel_diff(value, ref) if not isinstance(value, str) else (0.0 if value == ref else None)
        out.append(dict(method=method, quantity=quantity, figure_value=value, verdict_value=ref,
                        rel_diff=diff, ok=diff is not None and diff <= REL_TOL, verdict_source=source))

    out.append(dict(method=None, quantity="commit, j2_job", figure_value=[data["commit"], data["j2"]],
                    verdict_value=[verdict.get("commit"), verdict.get("j2_job")],
                    ok=[data["commit"], data["j2"]] == [verdict.get("commit"), verdict.get("j2_job")],
                    verdict_source="commit, j2_job"))
    for m in PC.OPTIMIZERS:
        rec = methods[m]
        if "p1_fig1d_train_loss_diff" in made:
            add(m, "Figure 1d max", max(d for _, _, d in train_loss_diffs(data, m).values()),
                rec["train_loss_max_abs_diff"]["value"], "1-C recorded train_loss_max_abs_diff")
        else:
            out.append(dict(method=m, quantity="Figure 1d max", ok=None, note="not checked: --no-wandb"))
        pts = {t: {x["step"]: x["val/loss"] for x in data["curves"][m, t] if x["kind"] == "point"} for t in RUNS}
        add(m, "Figure 2 max abs(r1 - r2), point lines",
            max(abs(pts["r1"][s] - pts["r2"][s]) for s in pts["r1"]), rec["val_loss_max_abs_diff"]["value"],
            "1-C recorded val_loss_max_abs_diff")
        i, d = first_max([x[2] for x in data["weights"][m]])
        add(m, "Figure 4 max", d, rec["final_weights_max_rel_diff"]["value"], "1-C recorded final_weights_max_rel_diff")
        add(m, "Figure 4 max tensor", data["weights"][m][i][0], rec["final_weights_max_rel_diff"]["tensor"],
            "1-C recorded final_weights_max_rel_diff.tensor")
    for m in ("adamw", "klsoap"):
        med = step_times(data, m)
        add(m, "Figure 3 overhead", PC.overhead(med["r1"], med["r2"], med["nodiag"]),
            verdict["1-D"]["methods"][m]["overhead"], "1-D methods overhead")
    return out


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P1"))
    p.add_argument("--j2-job", type=int, default=49111398)
    p.add_argument("--commit", required=True, help="full hash of the commit the P1 runs executed")
    p.add_argument("--out-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    p.add_argument("--verdict", default=str(REPO / "experiments" / "exp01_pilot" / "results" / "p1_verdict.json"),
                   help="p1_check.py's output, read only (spec 1-4 sec. 3.3)")
    p.add_argument("--no-wandb", action="store_true", help="Figures 1 and 1d are not made")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    verdict = json.loads(Path(args.verdict).read_text())
    data = load(args.in_dir, args.j2_job, args.commit, not args.no_wandb)
    for rid, steps in data["wandb_steps_without_train_loss"].items():
        if steps:
            print(f"W&B {rid}: rows without train/loss left out at steps {steps}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    makers = dict(zip(FIGURES, (fig1, fig1d, fig2, fig3, fig4)))
    report, made = [], []
    for name in FIGURES:
        if args.no_wandb and name in WANDB_FIGURES:
            print(f"{name}: not made (--no-wandb; it plots W&B train/loss)")
            report.append(dict(figure=name, made=False, reason="--no-wandb"))
            continue
        fig, header, rows = makers[name](data)
        fig.savefig(out / f"{name}.png", dpi=DPI)
        with open(out / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        problems = text_problems(fig)
        plt.close(fig)
        made.append(name)
        report.append(dict(figure=name, made=True, png=f"{name}.png", csv=f"{name}.csv", rows=len(rows),
                           text_problems=problems))
        print(f"{name}: {out / (name + '.png')}, {name}.csv ({len(rows)} rows); text layout: "
              + ("OK" if not problems else f"{len(problems)} problem(s)"))
        for problem in problems:
            print(f"  {problem}")

    checks = consistency(data, verdict, made)
    print("\nconsistency with the verdict (spec 1-4 sec. 3.3; relative difference <= 1e-12)")
    for c in checks:
        if c["ok"] is None:
            print(f"  {c['method']}: {c['quantity']}: {c['note']}")
        else:
            print(f"  {c['method'] or '-'}: {c['quantity']}: figure {c['figure_value']}, verdict "
                  f"{c['verdict_value']}: {'OK' if c['ok'] else 'MISMATCH'}")
    layout_ok = all(not r.get("text_problems") for r in report)
    values_ok = all(c["ok"] is not False for c in checks)
    result = dict(script="experiments/exp01_pilot/p1_figures.py", spec="specs/exp01/1-4_p1_figures.md",
                  commit=args.commit, j2_job=args.j2_job, in_dir=str(Path(args.in_dir).resolve()),
                  verdict=dict(path=str(Path(args.verdict).resolve()), sha256=sha256_file(args.verdict)),
                  wandb=not args.no_wandb, wandb_steps_without_train_loss=data["wandb_steps_without_train_loss"],
                  figures=report, consistency=checks, layout_ok=layout_ok, values_ok=values_ok)
    (out / "p1_figures_check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ok = layout_ok and values_ok
    print(f"\np1_figures: {'OK' if ok else 'ERROR'} (text layout {'OK' if layout_ok else 'problems'}, values "
          f"{'OK' if values_ok else 'mismatch'}); check written to {out / 'p1_figures_check.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
