"""Figure for check 3 (2026-09-29): data on the GPU and reproduction.

Reads the checker's result (check_repro_<time>.json, written by checks/check3_repro/check.py) and the check-3 ledger
(runs.jsonl), both copied from $PROJECT/checks/check3_repro on Bridges-2, and writes one PNG (default: next to the
result file):
  (a) deterministic setting: train loss, max - min across runs that should be identical (3-B re-run, 3-D resumed run
      vs 3-B run a), at every step logged to W&B; the 4 production-setting runs of 3-C as the contrast
  (b) production setting: val loss of the run stopped at step 1280 and resumed in a new job (3-E) and of the 4 runs
      that were not stopped (3-C), each minus the mean of the 4 runs, from the stop on; the 3-E criterion
  (c) table: final weights and optimizer state of the deterministic runs compared value by value (check.py's
      comparison), with the GPU nodes of the runs
  (d) text: the data check (3-A), the step-1 train losses, the RNG note and the checker's counts
  footer: the commit of this script and the sha256 of the two input files
Nothing is recomputed from checkpoints: the loss values are the W&B histories saved by check.py, the final val losses
and hosts come from the ledger, the checkpoint table repeats check.py's comparison. The statements in the figure are
computed from these inputs, so a different result gives different statements. Changes nothing on Bridges-2 or in W&B.
Run on the Mac (matplotlib is not installed in the Bridges-2 training environment), after committing this file:
  ~/venvs/soap-analysis/bin/python checks/check3_repro/report.py --result <check_repro_*.json> --ledger <runs.jsonl>
"""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ME = "checks/check3_repro/report.py"

# Chart chrome as in checks/check1_slurm/report.py; series colors are the first three categorical slots of the dataviz
# reference palette (validated all-pairs, light mode; aqua has a contrast warning, so its series is labeled directly).
# Color follows the entity: blue = AdamW, orange = SOAP (deterministic runs); gray = the 4 production runs that were
# not stopped (3-C); aqua = the production run that was stopped and resumed (3-E). Text is never in a series color.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ADAMW, SOAP, RESUMED, PROD = "#2a78d6", "#eb6834", "#1baf7a", MUTED

# Fixed by the check-3 job files (checks/check3_repro/*.sbatch).
DET_STEPS, DET_STOP = 100, 55
PROD_STEPS, PROD_STOP = 2560, 1280
LRS = "AdamW lr 1e-3, SOAP lr 3e-3"


def script_version():
    """(short commit of HEAD, whether this file is committed and unchanged since); (None, False) without git."""
    git = ["git", "-C", str(REPO)]
    try:
        head = subprocess.check_output(git + ["rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
        tracked = subprocess.run(git + ["ls-files", "--error-unmatch", ME], capture_output=True).returncode == 0
        unchanged = subprocess.run(git + ["diff", "--quiet", "HEAD", "--", ME], capture_output=True).returncode == 0
        return head, tracked and unchanged
    except Exception:  # noqa: BLE001 - the figure is still made; the footer says the version is unknown
        return None, False


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(result, ledger):
    r = json.loads(Path(result).read_text())
    led = {}
    for line in Path(ledger).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("run_id") in led:
                raise SystemExit(f"run {rec.get('run_id')!r} appears twice in the ledger")
            led[rec.get("run_id")] = rec
    return r, led


def hist(r, label):
    h = (r.get("data") or {}).get("histories") or {}
    if label not in h:
        raise SystemExit(f"history {label!r} not in the result; found {sorted(h)}")
    return h[label]


def series(h, key):
    s = h.get(key)
    if not s:
        raise SystemExit(f"history of {h.get('name')}: no {key}")
    if "error" in s:
        raise SystemExit(f"history of {h.get('name')} ({key}) could not be read by check.py: {s['error']}")
    return dict(zip(s["steps"], s["values"]))


def rec_of(led, run_id):
    rec = led.get(run_id)
    if rec is None:
        raise SystemExit(f"run {run_id!r} not in the ledger")
    return rec


def final_val(led, run_id):
    v = (rec_of(led, run_id).get("throughput") or {}).get("final_val_loss")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SystemExit(f"run {run_id!r}: no final val loss in the ledger ({v!r})")
    return float(v)


def prod_labels(r):
    labels = sorted(k for k in r["data"]["histories"] if k.startswith("3-C "))
    if len(labels) < 2:
        raise SystemExit(f"need the production runs of 3-C; found {labels}")
    return labels


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=1, color=AXIS)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def fmt_diff(v):
    return "0" if v == 0 else f"{v:.2e}"


def fmt_bytes(n):
    if not isinstance(n, (int, float)):
        return "size ?"
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)


def legend_below(ax, handles, ncol):
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=ncol, fontsize=8.5,
              frameon=False, labelcolor=INK2, handletextpad=0.7, columnspacing=1.6, labelspacing=0.8,
              borderaxespad=0.0)


# ----------------------------------------------------------------------------- (a)

def panel_a(ax, r):
    """Deterministic runs: |difference| to the reference run at every logged step (0 = identical)."""
    det = {}
    for opt in ("adamw", "soap"):
        a = series(hist(r, f"3-B {opt} a"), "train/loss")
        b = series(hist(r, f"3-B {opt} b"), "train/loss")
        res = series(hist(r, f"3-D {opt} part 2"), "train/loss")
        s_ab, s_res = sorted(set(a) & set(b)), sorted(set(a) & set(res))
        det[opt] = (s_ab, [abs(b[s] - a[s]) for s in s_ab], s_res, [abs(res[s] - a[s]) for s in s_res])
    runs = [series(hist(r, k), "train/loss") for k in prod_labels(r)]
    s_p = [s for s in sorted(set.intersection(*(set(v) for v in runs))) if s <= DET_STEPS]
    rng_p = [max(v[s] for v in runs) - min(v[s] for v in runs) for s in s_p]
    top = max(rng_p, default=0.0) or 0.01

    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.axvline(DET_STOP, color=AXIS, linewidth=1, zorder=1)
    ax.text(DET_STOP + 1.2, 1.2 * top, f"3-D: stopped at step {DET_STOP},\nresumed in a new job", fontsize=8.5,
            color=INK2, va="top", ha="left")
    ax.plot(s_p, rng_p, color=PROD, linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE,
            markeredgewidth=1, zorder=2)
    # nested markers: at steps 60-100 all four deterministic comparisons sit at 0
    style_of = {("adamw", 0): dict(marker="o", markersize=12, markerfacecolor="none", markeredgecolor=ADAMW,
                                   markeredgewidth=2, zorder=4),
                ("adamw", 1): dict(marker="s", markersize=17, markerfacecolor="none", markeredgecolor=ADAMW,
                                   markeredgewidth=1.6, zorder=3),
                ("soap", 0): dict(marker="o", markersize=5.5, color=SOAP, markeredgecolor=SOAP, zorder=6),
                ("soap", 1): dict(marker="x", markersize=9, color=SOAP, markeredgewidth=2.2, zorder=5)}
    for opt, (s_ab, d_ab, s_res, d_res) in det.items():
        ax.plot(s_ab, d_ab, linestyle="none", **style_of[(opt, 0)])
        ax.plot(s_res, d_res, linestyle="none", **style_of[(opt, 1)])
    values = [v for d in det.values() for v in d[1] + d[3]]
    worst = max(values, default=float("nan"))
    n_pts = len(values)
    # direct labels at the right end of both series
    x_lab = DET_STEPS + 5
    if n_pts and worst == 0:
        det_txt = f"deterministic\nsetting: all {n_pts}\nvalues exactly 0"
    else:
        det_txt = f"deterministic\nsetting: NOT all 0\n(largest {fmt_diff(worst)})"
    ax.text(x_lab, 0, det_txt, fontsize=9, color=INK, fontweight="bold", va="center", ha="left", linespacing=1.3)
    if rng_p:
        y_end = rng_p[-1]
        y_txt = max(y_end, 0.42 * top)  # keep clear of the label at 0
        ax.annotate("production\nsetting: 4 runs\nof 3-C, same\nseed", (s_p[-1], y_end), xytext=(x_lab, y_txt),
                    textcoords="data", fontsize=9, color=INK2, va="center", ha="left", linespacing=1.3,
                    arrowprops=None if y_txt == y_end else dict(arrowstyle="-", color=AXIS, linewidth=1))
    ax.set_ylim(-0.12 * top, 1.24 * top)
    ax.set_xlim(-4, DET_STEPS + 27)
    ax.set_xticks(range(0, DET_STEPS + 1, 10))
    ax.spines["bottom"].set_bounds(-4, DET_STEPS + 4)
    ax.set_xlabel("step", color=INK2, fontsize=10)
    ax.set_ylabel("train loss: max − min across the runs compared", color=INK2, fontsize=10)
    title(ax, "(a) Deterministic setting: runs that should be identical")
    handles = [Line2D([], [], linestyle="none", label="AdamW: run b vs run a (3-B, re-run)", **style_of[("adamw", 0)]),
               Line2D([], [], linestyle="none", label=f"AdamW: resumed at step {DET_STOP} vs run a (3-D)",
                      **style_of[("adamw", 1)]),
               Line2D([], [], color=PROD, linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE,
                      label="production setting: the 4 runs of 3-C"),
               Line2D([], [], linestyle="none", label="SOAP: run b vs run a (3-B, re-run)", **style_of[("soap", 0)]),
               Line2D([], [], linestyle="none", label=f"SOAP: resumed at step {DET_STOP} vs run a (3-D)",
                      **style_of[("soap", 1)])]
    legend_below(ax, handles, 2)
    return dict(det_points=n_pts, det_worst=worst, det_steps={o: (d[0], d[2]) for o, d in det.items()},
                prod_steps=s_p, prod_range=rng_p)


# ----------------------------------------------------------------------------- (b)

def panel_b(ax, r, led):
    """Production setting: deviation from the 4-run mean, from the stop on; the resumed run and the criterion."""
    runs = []
    for k in prod_labels(r):
        h = hist(r, k)
        v = {s: x for s, x in series(h, "val/loss").items() if s < PROD_STEPS}
        v[PROD_STEPS] = final_val(led, h["name"])
        runs.append(v)
    common = sorted(set.intersection(*(set(v) for v in runs)))
    steps = [s for s in common if s >= PROD_STOP]
    if PROD_STOP not in steps:
        raise SystemExit(f"val loss of the 3-C runs at step {PROD_STOP} missing (steps {common})")
    mean = {s: statistics.mean(v[s] for v in runs) for s in steps}
    lo_r = {s: min(v[s] for v in runs) for s in steps}
    hi_r = {s: max(v[s] for v in runs) for s in steps}
    e1h, e2h = hist(r, "3-E part 1"), hist(r, "3-E part 2")
    e = {PROD_STOP: final_val(led, e1h["name"]), PROD_STEPS: final_val(led, e2h["name"])}
    e.update({s: x for s, x in series(e2h, "val/loss").items() if PROD_STOP < s < PROD_STEPS})
    s_e = [s for s in sorted(e) if s in mean]
    c3 = r["data"].get("3-C") or {}
    crit = r["data"].get("3-E") or {}
    if "mean" in c3 and abs(c3["mean"] - mean[PROD_STEPS]) > 1e-12:
        raise SystemExit(f"4-run mean at step {PROD_STEPS} differs from check.py: {mean[PROD_STEPS]} vs {c3['mean']}")
    if "final_val_loss" in crit and crit["final_val_loss"] != e[PROD_STEPS]:
        raise SystemExit(f"3-E final val loss differs from check.py: {e[PROD_STEPS]} vs {crit['final_val_loss']}")

    dev = lambda d: [d[s] - mean[s] for s in steps]  # noqa: E731
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.axvline(PROD_STOP, color=AXIS, linewidth=1, zorder=1)
    ax.fill_between(steps, dev(lo_r), dev(hi_r), color=PROD, alpha=0.2, linewidth=0, zorder=1)
    for v in runs:
        ax.plot(steps, dev(v), color=PROD, linewidth=1, zorder=2)
    ax.plot(s_e, [e[s] - mean[s] for s in s_e], color=RESUMED, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
    ext = [abs(x) for x in dev(lo_r) + dev(hi_r)] + [abs(e[s] - mean[s]) for s in s_e]
    has_crit = "lo" in crit and "hi" in crit
    if has_crit:
        lo_c, hi_c = crit["lo"] - mean[PROD_STEPS], crit["hi"] - mean[PROD_STEPS]
        ext += [abs(lo_c), abs(hi_c)]
    ymax = max(ext) or 0.01
    x_c = PROD_STEPS + 95
    if has_crit:
        ax.vlines(x_c, lo_c, hi_c, color=INK, linewidth=1.6, zorder=3)
        ax.hlines([lo_c, hi_c], x_c - 22, x_c + 22, color=INK, linewidth=1.6, zorder=3)
        ax.plot([PROD_STEPS, x_c], [e[PROD_STEPS] - mean[PROD_STEPS]] * 2, color=RESUMED, linewidth=1,
                linestyle=(0, (2, 2)), zorder=3)
        ax.plot([x_c], [e[PROD_STEPS] - mean[PROD_STEPS]], linestyle="none", marker="o", markersize=7,
                color=RESUMED, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5)
        ax.text(x_c + 34, hi_c, "criterion\nat step 2560:\n95% prediction\ninterval of\nthe 4 runs", fontsize=8.5,
                color=INK2, va="top", ha="left", linespacing=1.25)
    # direct labels (aqua has a low contrast on the surface: the resumed run is also named in text)
    ax.text(PROD_STOP + 20, 1.2 * ymax, f"3-E: stopped at step {PROD_STOP},\nsteps {PROD_STOP + 1}–{PROD_STEPS} in "
            "a new job", fontsize=8.5, color=INK2, va="top", ha="left")
    s_mid = steps[len(steps) // 2]
    if s_mid in e:
        ax.annotate("3-E (stopped and resumed)", (s_mid, e[s_mid] - mean[s_mid]), xytext=(0, -14),
                    textcoords="offset points", fontsize=8.5, color=INK, ha="center", va="top")
    ax.annotate("3-C: range of the 4 runs", (steps[1], hi_r[steps[1]] - mean[steps[1]]), xytext=(4, 6),
                textcoords="offset points", fontsize=8.5, color=INK2, ha="left", va="bottom")

    after = [s for s in s_e if s > PROD_STOP]
    inside = [s for s in after if lo_r[s] <= e[s] <= hi_r[s]]
    at_stop = e[PROD_STOP]
    if lo_r[PROD_STOP] <= at_stop <= hi_r[PROD_STOP]:
        stop_txt = "inside the range of the 4 runs"
    elif at_stop < lo_r[PROD_STOP]:
        stop_txt = f"{lo_r[PROD_STOP] - at_stop:.4f} below the lowest of the 4 runs"
    else:
        stop_txt = f"{at_stop - hi_r[PROD_STOP]:.4f} above the highest of the 4 runs"
    lines = [f"after the resume (steps {after[0]}–{after[-1]}): inside the range of the 4 runs at "
             f"{len(inside)} of {len(after)} evaluations" if after else "no evaluation after the resume",
             f"at the stop (step {PROD_STOP}, before the resume): {stop_txt}"]
    if has_crit:
        ok = crit["lo"] <= e[PROD_STEPS] <= crit["hi"]
        lines.append(f"step {PROD_STEPS}: {e[PROD_STEPS]:.4f}; criterion [{crit['lo']:.4f}, {crit['hi']:.4f}]"
                     f" → {'inside' if ok else 'OUTSIDE'}")
    ax.text(0.02, 0.03, "\n".join(lines), transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom", ha="left",
            linespacing=1.5)
    ax.set_ylim(-1.6 * ymax, 1.26 * ymax)
    ax.set_xlim(PROD_STOP - 60, PROD_STEPS + 330)
    ax.set_xticks(steps)
    ax.spines["bottom"].set_bounds(PROD_STOP - 60, PROD_STEPS + 60)
    ax.set_xlabel("step", color=INK2, fontsize=10)
    ax.set_ylabel("val loss − mean of the 4 runs of 3-C", color=INK2, fontsize=10)
    title(ax, "(b) Production setting: resumed run vs. runs not stopped")
    handles = [Patch(facecolor=PROD, alpha=0.2, label="3-C: range of the 4 runs (lowest to highest)"),
               Line2D([], [], color=PROD, linewidth=1, label="3-C: each run (started at step 0, not stopped)"),
               Line2D([], [], color=RESUMED, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                      label=f"3-E: stopped at step {PROD_STOP}, resumed in a new job")]
    if has_crit:
        k = (c3["hi"] - c3["mean"]) / c3["sd"] if all(x in c3 for x in ("hi", "mean", "sd")) and c3["sd"] else None
        handles.append(Line2D([], [], color=INK, linewidth=1.6,
                              label="3-E criterion: 95% prediction interval of the 4 runs"
                                    + (f" (mean ± {k:.3f} SD)" if k else "")))
    legend_below(ax, handles, 1)
    return dict(steps=steps, range_by_step={s: hi_r[s] - lo_r[s] for s in steps},
                resumed_minus_mean={s: e[s] - mean[s] for s in s_e}, inside_after=(len(inside), len(after)),
                at_stop=stop_txt, mean_final=mean[PROD_STEPS], resumed_final=e[PROD_STEPS],
                criterion=(crit.get("lo"), crit.get("hi")))


# ----------------------------------------------------------------------------- (c)

def run_of(path):
    """Run id of a checkpoint path .../ckpt/<run id>/final.pt."""
    return Path(str(path)).parent.name


def host_of(led, run_id):
    return str((led.get(run_id) or {}).get("host") or "?").split(".")[0]


def counters_txt(c, equal):
    try:
        (s, _), (cur, _), (tok, _) = c["step"], c["cursor"], c["tokens_seen"]
        vals = f"{s:,} / {cur:,} / {tok:,}"
    except (KeyError, TypeError, ValueError):
        vals = str(c)
    return f"equal: {vals}" if equal else f"DIFFERENT: {c}"


def panel_c(ax, r, led, result_name):
    """Table: checkpoint comparison of the deterministic runs; then data, step-1 losses, RNG, checker counts."""
    ax.axis("off")
    rows, rng = [], []
    for cmp in r["data"].get("checkpoint_comparisons", []):
        w = cmp["what"]
        opt = "AdamW" if " adamw" in w else "SOAP" if " soap" in w else "?"
        first, second = run_of(cmp["first"]), run_of(cmp["second"])
        if w.startswith("3-B"):
            kind = "re-run: run b vs run a (3-B)"
            nodes = f"run a: {host_of(led, first)}, run b: {host_of(led, second)}"
        elif w.startswith("3-D"):
            kind = f"resumed at step {DET_STOP} vs run a (3-D)"
            parent = run_of((led.get(first) or {}).get("parent_checkpoint") or "?/?")
            nodes = (f"steps 1–{DET_STOP}: {host_of(led, parent)}, {DET_STOP + 1}–{DET_STEPS}: "
                     f"{host_of(led, first)}; run a: {host_of(led, second)}")
        else:
            kind, nodes = w, "?"
        rows.append([opt, kind, nodes, f"{fmt_diff(cmp['weights_max_abs'])} ({cmp['weights_tensors']} tensors)",
                     f"{fmt_diff(cmp['state_max_abs'])} ({cmp['state_tensors']} tensors)",
                     counters_txt(cmp.get("counters") or {}, cmp.get("counters_equal"))])
        rng.append(bool(cmp.get("rng_equal")))
    cols = ["optimizer", "comparison", "GPU nodes", "weights:\nmax |difference|", "optimizer state:\nmax |difference|",
            "step / data position (sequences)\n/ tokens seen"]
    tab = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="left", colLoc="left",
                   colWidths=[0.07, 0.2, 0.255, 0.13, 0.14, 0.205], bbox=[0.0, 0.47, 1.0, 0.47])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.8)
        cell.set_facecolor(SURFACE)
        cell.PAD = 0.03
        cell.get_text().set_color(INK if i == 0 else INK2)
        if i == 0:
            cell.get_text().set_fontweight("bold")
    title(ax, "(c) Deterministic setting: final weights and full optimizer state compared value by value")

    d = r["data"].get("data_check") or {}
    sp = d.get("splits") or {}
    same = [rec.get("data_manifest_hash") == d.get("manifest_sha256") for rec in led.values()]
    firsts = {}
    for rid, rec in led.items():
        if rec.get("parent_checkpoint") is None:
            setting = ("deterministic" if str(rid).startswith("chk3_det") else
                       "production" if str(rid).startswith("chk3_prod") else "?")
            firsts.setdefault(setting, []).append((rec.get("throughput") or {}).get("first_train_loss"))
    step1 = []
    for setting in ("deterministic", "production"):
        v = firsts.get(setting, [])
        step1.append(f"{setting} setting, {len(v)} runs: " + (f"all {v[0]!r}" if v and len(set(v)) == 1
                                                               else f"NOT identical {sorted(set(map(str, v)))}"))
    n = r.get("counts", {})
    lines = [
        f"train.bin ({fmt_bytes((sp.get('train') or {}).get('bytes'))}) and dev.bin "
        f"({fmt_bytes((sp.get('dev') or {}).get('bytes'))}) read on GPU node {str(d.get('host', '?')).split('.')[0]}: "
        f"sha256 {'equals' if d.get('all_match') else 'DOES NOT equal'} the value recorded in manifest.json when the "
        f"data were prepared; {sum(same)} of {len(same)} check-3 runs record this manifest.",
        "Train loss at step 1 of the runs that start from step 0: " + "; ".join(step1) + ".",
        f"RNG state stored in the checkpoints: equal in {sum(rng)} of {len(rng)} comparisons above (recorded only, "
        "not a criterion).",
        f"Checker check.py: PASS {n.get('PASS')}, FAIL {n.get('FAIL')}, NOT RUN {n.get('NOT RUN')} ({result_name}).",
    ]
    ax.text(0.0, 0.335, "(d) Data read on the GPU (3-A), step-1 loss, RNG, checker", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=11, color=INK, fontweight="bold")
    ax.text(0.0, 0.3, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK2,
            linespacing=1.7)
    return rows, lines


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", required=True, help="check_repro_<time>.json written by check.py")
    p.add_argument("--ledger", required=True, help="the check-3 ledger (runs.jsonl)")
    p.add_argument("--out", help="PNG to write (default: check3_figure.png next to --result)")
    args = p.parse_args()
    r, led = load(args.result, args.ledger)
    out = Path(args.out) if args.out else Path(args.result).with_name("check3_figure.png")

    fig = plt.figure(figsize=(14, 11.4), facecolor=SURFACE)
    ax_a = fig.add_axes([0.065, 0.49, 0.405, 0.345])
    ax_b = fig.add_axes([0.575, 0.49, 0.405, 0.345])
    ax_c = fig.add_axes([0.065, 0.03, 0.915, 0.31])
    for ax in (ax_a, ax_b):
        style(ax)
    a = panel_a(ax_a, r)
    b = panel_b(ax_b, r, led)
    rows, lines = panel_c(ax_c, r, led, Path(args.result).name)

    ra = r.get("args") or {}
    jobs = [f"3-A {ra.get('data')}", f"3-B {ra.get('det_repeat')}", f"3-C {ra.get('prod_repeat')}",
            f"3-D {ra.get('det_seg1')} + {ra.get('det_seg2')}", f"3-E {ra.get('prod_seg1')} + {ra.get('prod_seg2')}"]
    one = lambda k: "/".join(sorted({str(x.get(k, "?")) for x in led.values()}))  # noqa: E731
    fig.text(0.065, 0.978, "Check 3: data on the GPU and reproduction", fontsize=15, fontweight="bold", color=INK,
             va="top")
    fig.text(0.065, 0.948,
             f"Bridges-2, {one('gpu_model')}, {str(r.get('time', '?'))[:10]} · commit "
             f"{str(ra.get('expect_commit', '?'))[:7]} · jobs {', '.join(jobs)}\n"
             f"{LRS} · batch {one('global_sequences')} sequences of 1024 tokens (micro-batch 32) · "
             f"seed {one('seed')}\n"
             "deterministic setting = fp32, deterministic algorithms, no compile (AdamW and SOAP, 100 steps) · "
             "production setting = bf16 + torch.compile (AdamW, 2560 steps)",
             fontsize=9.5, color=INK2, va="top", linespacing=1.6)
    head, clean = script_version()
    ver = (f"{ME} at commit {head}" if head and clean else
           f"{ME} NOT committed as run (HEAD {head})" if head else f"{ME} (commit unknown: no git)")
    footer = (f"Figure: {ver} · inputs: {Path(args.result).name} (sha256 {sha256_of(args.result)[:12]}), "
              f"{Path(args.ledger).name} (sha256 {sha256_of(args.ledger)[:12]})")
    fig.text(0.065, 0.004, footer, fontsize=8, color=MUTED, va="bottom", ha="left")
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    print(f"written: {out}")
    print(footer)
    print(f"(a) deterministic: {a['det_points']} values, largest {a['det_worst']!r}; steps compared "
          + "; ".join(f"{o}: re-run {s[0]}, resumed {s[1]}" for o, s in a["det_steps"].items()))
    print("    production, 4 runs, train loss max - min: "
          + ", ".join(f"{s}: {v:.4f}" for s, v in zip(a["prod_steps"], a["prod_range"])))
    print("(b) range of the 4 runs: " + ", ".join(f"{s}: {v:.4f}" for s, v in sorted(b["range_by_step"].items())))
    print("    resumed run minus mean: "
          + ", ".join(f"{s}: {v:+.4f}" for s, v in sorted(b["resumed_minus_mean"].items())))
    print(f"    after the resume inside the range: {b['inside_after'][0]} of {b['inside_after'][1]}; at the stop: "
          f"{b['at_stop']}; final {b['resumed_final']!r}, 4-run mean {b['mean_final']!r}, criterion {b['criterion']}")
    print("(c) " + "\n    ".join(" | ".join(x) for x in rows))
    print("    " + "\n    ".join(lines))


if __name__ == "__main__":
    main()
