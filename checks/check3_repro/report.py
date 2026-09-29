"""Figure for check 3 (2026-09-29): data on the GPU and reproduction, made to be read at a glance.

Reads the checker's result (check_repro_<time>.json, written by checks/check3_repro/check.py) and the check-3 ledger
(runs.jsonl), both copied from $PROJECT/checks/check3_repro on Bridges-2, and writes one PNG (default: next to the
result file):
  title  overall result (the checker's counts) and the data check of 3-A
  (a)    deterministic setting: train loss of run a, of the same run again in a new job (3-B) and of the run stopped
         at step 55 and resumed in a new job (3-D), for AdamW and SOAP; identical runs lie on top of each other
  (b)    production setting: val loss of the 4 runs that were not stopped (3-C) and of the run stopped at step 1280
         and resumed in a new job (3-E)
  footer settings, job ids, the commit of this script and the sha256 of the two input files
Nothing is recomputed from checkpoints: the losses are the W&B histories saved by check.py, the final val losses come
from the ledger, the statement on the final weights and optimizer state repeats check.py's comparison. Every statement
in the figure is computed from these inputs, so a different result gives different statements. Changes nothing on
Bridges-2 or in W&B.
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

REPO = Path(__file__).resolve().parents[2]
ME = "checks/check3_repro/report.py"

# Chart chrome as in checks/check1_slurm/report.py. Color follows the kind of run in both panels: gray = runs that
# were not stopped, green = the run that was stopped and resumed in a new job (dataviz reference palette, aqua slot;
# it has a contrast warning on this surface, so the green series is also named in the legend and in text).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
REF, RESUMED = "#c3c2b7", "#1baf7a"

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


def final_val(led, run_id):
    rec = led.get(run_id)
    if rec is None:
        raise SystemExit(f"run {run_id!r} not in the ledger")
    v = (rec.get("throughput") or {}).get("final_val_loss")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SystemExit(f"run {run_id!r}: no final val loss in the ledger ({v!r})")
    return float(v)


def fmt_bytes(n):
    if not isinstance(n, (int, float)):
        return "size ?"
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK2, labelsize=10, length=3, width=1, color=AXIS)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def heading(ax, title, sub, handles):
    """Title, settings and a one-row legend above the plot (outside the data area, so nothing can overlap)."""
    ax.text(0, 1.215, title, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.135, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=len(handles), fontsize=9.5,
              frameon=False, labelcolor=INK2, borderaxespad=0.0, handlelength=2.4, columnspacing=1.4)


# Text inside a plot sits on a box of the background color, so grid lines and the stop line do not cross it.
PLATE = dict(boxstyle="square,pad=0.2", facecolor=SURFACE, edgecolor="none")


def result_box(ax, lines):
    """The result in words, top right: the curves fall from the top left, so this corner stays empty."""
    ax.text(0.97, 0.96, "\n".join(lines), transform=ax.transAxes, fontsize=10, color=INK, va="top", ha="right",
            linespacing=1.5, bbox=PLATE, zorder=6)


# ----------------------------------------------------------------------------- (a)

def panel_a(ax, r):
    """Deterministic runs: run a (thick), the same run again (dashed) and the resumed run (green) per optimizer."""
    lo_all, hi_all, diffs = [], [], []
    for opt, name in (("adamw", "AdamW"), ("soap", "SOAP")):
        a = series(hist(r, f"3-B {opt} a"), "train/loss")
        b = series(hist(r, f"3-B {opt} b"), "train/loss")
        res = series(hist(r, f"3-D {opt} part 2"), "train/loss")
        diffs += [abs(b[s] - a[s]) for s in set(a) & set(b)] + [abs(res[s] - a[s]) for s in set(a) & set(res)]
        for d, kw in ((a, dict(color=REF, linewidth=8, solid_capstyle="round", zorder=2)),
                      (b, dict(color=INK2, linewidth=1.8, linestyle=(0, (4, 3)), zorder=3)),
                      (res, dict(color=RESUMED, linewidth=2.2, marker="o", markersize=6.5, markeredgecolor=SURFACE,
                                 markeredgewidth=1.3, zorder=4))):
            s = sorted(d)
            ax.plot(s, [d[x] for x in s], **kw)
        last = max(a)
        ax.text(last + 3, a[last], name, fontsize=11, fontweight="bold", color=INK, va="center", ha="left")
        lo_all.append(min(a.values()))
        hi_all.append(max(a.values()))
    cmps = (r.get("data") or {}).get("checkpoint_comparisons") or []
    same = [c.get("weights_max_abs") == 0 and c.get("state_max_abs") == 0 and not c.get("weights_problems")
            and not c.get("state_problems") and bool(c.get("counters_equal")) for c in cmps]
    worst = max(diffs, default=float("nan"))
    ok = bool(diffs) and worst == 0 and bool(same) and all(same)

    lo, hi = min(lo_all), max(hi_all)
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.axvline(DET_STOP, color=AXIS, linewidth=1.2, zorder=1)
    ax.text(DET_STOP + 1.5, lo - 0.24 * (hi - lo), f"stopped at step {DET_STOP},\nresumed in a new job",
            fontsize=9.5, color=INK2, va="bottom", ha="left", bbox=PLATE, zorder=6)
    ax.set_xlim(-2, DET_STEPS + 17)
    ax.set_xticks(range(0, DET_STEPS + 1, 20))
    ax.spines["bottom"].set_bounds(-2, DET_STEPS + 2)
    ax.set_xlabel("step", color=INK2, fontsize=10.5)
    ax.set_ylabel("train loss", color=INK2, fontsize=10.5)
    heading(ax, "(a) Deterministic setting: reproduced exactly" if ok
            else "(a) Deterministic setting: NOT reproduced exactly",
            "fp32, deterministic algorithms, no compile · AdamW and SOAP · 100 steps",
            [Line2D([], [], color=REF, linewidth=8, label="run a"),
             Line2D([], [], color=INK2, linewidth=1.8, linestyle=(0, (4, 3)), label="re-run (new job)"),
             Line2D([], [], color=RESUMED, linewidth=2.2, marker="o", markersize=6.5, markeredgecolor=SURFACE,
                    label=f"stopped at {DET_STOP}, resumed (new job)")])
    first = (f"difference to run a: 0 at every logged step ({len(diffs)} values)" if worst == 0 else
             f"largest difference to run a: {worst:.2e} ({len(diffs)} logged values)")
    result_box(ax, [first, f"final weights and optimizer state: identical ({sum(same)} of {len(same)})"])
    return dict(n=len(diffs), worst=worst, same=(sum(same), len(same)), ok=ok)


# ----------------------------------------------------------------------------- (b)

def panel_b(ax, r, led):
    """Production runs: the 4 runs that were not stopped (gray) and the resumed run (green), val loss."""
    runs = []
    for k in sorted(k for k in r["data"]["histories"] if k.startswith("3-C ")):
        h = hist(r, k)
        v = {s: x for s, x in series(h, "val/loss").items() if s < PROD_STEPS}
        v[PROD_STEPS] = final_val(led, h["name"])
        runs.append(v)
    if len(runs) < 2:
        raise SystemExit(f"need the production runs of 3-C; found {len(runs)}")
    e1h, e2h = hist(r, "3-E part 1"), hist(r, "3-E part 2")
    e = {s: x for s, x in series(e1h, "val/loss").items() if s < PROD_STOP}
    e[PROD_STOP] = final_val(led, e1h["name"])
    e.update({s: x for s, x in series(e2h, "val/loss").items() if PROD_STOP < s < PROD_STEPS})
    e[PROD_STEPS] = final_val(led, e2h["name"])
    steps = sorted(set.intersection(*(set(v) for v in runs)))
    lo_r = {s: min(v[s] for v in runs) for s in steps}
    hi_r = {s: max(v[s] for v in runs) for s in steps}
    crit = r["data"].get("3-E") or {}
    c3 = r["data"].get("3-C") or {}
    mean_final = statistics.mean(v[PROD_STEPS] for v in runs)
    if "mean" in c3 and abs(c3["mean"] - mean_final) > 1e-12:
        raise SystemExit(f"4-run mean at step {PROD_STEPS} differs from check.py: {mean_final} vs {c3['mean']}")
    if "final_val_loss" in crit and crit["final_val_loss"] != e[PROD_STEPS]:
        raise SystemExit(f"3-E final val loss differs from check.py: {e[PROD_STEPS]} vs {crit['final_val_loss']}")
    after = [s for s in sorted(e) if s > PROD_STOP and s in lo_r]
    inside = [s for s in after if lo_r[s] <= e[s] <= hi_r[s]]
    in_crit = "lo" in crit and "hi" in crit and crit["lo"] <= e[PROD_STEPS] <= crit["hi"]
    ok = bool(after) and len(inside) == len(after) and in_crit

    for v in runs:
        s = sorted(v)
        ax.plot(s, [v[x] for x in s], color=MUTED, linewidth=1.5, zorder=2)
    s = sorted(e)
    ax.plot(s, [e[x] for x in s], color=RESUMED, linewidth=2.5, marker="o", markersize=6.5, markeredgecolor=SURFACE,
            markeredgewidth=1.3, zorder=4)
    lo = min(min(v.values()) for v in runs + [e])
    hi = max(max(v.values()) for v in runs + [e])
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.axvline(PROD_STOP, color=AXIS, linewidth=1.2, zorder=1)
    ax.text(PROD_STOP + 30, lo - 0.24 * (hi - lo), f"stopped at step {PROD_STOP},\nresumed in a new job",
            fontsize=9.5, color=INK2, va="bottom", ha="left", bbox=PLATE, zorder=6)
    ax.set_xlim(0, PROD_STEPS + 120)
    ax.set_xticks(range(0, PROD_STEPS + 1, 512))
    ax.spines["bottom"].set_bounds(0, PROD_STEPS + 60)
    ax.set_xlabel("step", color=INK2, fontsize=10.5)
    ax.set_ylabel("val loss", color=INK2, fontsize=10.5)
    heading(ax, "(b) Production setting: resumed run within the spread" if ok
            else "(b) Production setting: resumed run NOT within the spread",
            "bf16 + torch.compile · AdamW · 2560 steps · runs with the same seed differ slightly",
            [Line2D([], [], color=MUTED, linewidth=1.5, label=f"{len(runs)} runs, not stopped"),
             Line2D([], [], color=RESUMED, linewidth=2.5, marker="o", markersize=6.5, markeredgecolor=SURFACE,
                    label=f"stopped at {PROD_STOP}, resumed (new job)")])
    lines = [f"after the resume: within the 4 runs at {len(inside)} of {len(after)} evaluations"]
    if "lo" in crit and "hi" in crit:
        lines.append(f"final val loss {e[PROD_STEPS]:.4f}; criterion {crit['lo']:.4f}–{crit['hi']:.4f} → "
                     f"{'inside' if in_crit else 'OUTSIDE'}")
    result_box(ax, lines)
    return dict(inside=(len(inside), len(after)), final=e[PROD_STEPS], mean_final=mean_final,
                criterion=(crit.get("lo"), crit.get("hi")), in_crit=in_crit, ok=ok,
                range_final=(lo_r[PROD_STEPS], hi_r[PROD_STEPS]))


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", required=True, help="check_repro_<time>.json written by check.py")
    p.add_argument("--ledger", required=True, help="the check-3 ledger (runs.jsonl)")
    p.add_argument("--out", help="PNG to write (default: check3_figure.png next to --result)")
    args = p.parse_args()
    r, led = load(args.result, args.ledger)
    out = Path(args.out) if args.out else Path(args.result).with_name("check3_figure.png")

    fig = plt.figure(figsize=(13, 7.0), facecolor=SURFACE)
    ax_a = fig.add_axes([0.06, 0.185, 0.41, 0.5])
    ax_b = fig.add_axes([0.565, 0.185, 0.41, 0.5])
    for ax in (ax_a, ax_b):
        style(ax)
    a = panel_a(ax_a, r)
    b = panel_b(ax_b, r, led)

    n = r.get("counts") or {}
    passed = bool(r.get("passed")) and n.get("FAIL") == 0 and n.get("NOT RUN") == 0
    d = (r.get("data") or {}).get("data_check") or {}
    sp = d.get("splits") or {}
    verdict = "all passed" if passed else "NOT all passed"
    fig.text(0.06, 0.965, f"Check 3: data on the GPU and reproduction — {verdict}", fontsize=16, fontweight="bold",
             color=INK, va="top")
    fig.text(0.06, 0.905,
             f"Data: train.bin ({fmt_bytes((sp.get('train') or {}).get('bytes'))}) and dev.bin "
             f"({fmt_bytes((sp.get('dev') or {}).get('bytes'))}) read on the GPU node "
             + ("match" if d.get("all_match") else "DO NOT match")
             + " the sha256 recorded when the data were prepared.", fontsize=11, color=INK, va="top")

    ra = r.get("args") or {}
    one = lambda k: "/".join(sorted({str(x.get(k, "?")) for x in led.values()}))  # noqa: E731
    head, clean = script_version()
    ver = (f"{ME} at commit {head}" if head and clean else
           f"{ME} NOT committed as run (HEAD {head})" if head else f"{ME} (commit unknown: no git)")
    footer = [
        f"Bridges-2, {one('gpu_model')}, {str(r.get('time', '?'))[:10]} · commit "
        f"{str(ra.get('expect_commit', '?'))[:7]} · jobs 3-A {ra.get('data')}, 3-B {ra.get('det_repeat')}, 3-C "
        f"{ra.get('prod_repeat')}, 3-D {ra.get('det_seg1')} + {ra.get('det_seg2')}, 3-E {ra.get('prod_seg1')} + "
        f"{ra.get('prod_seg2')} · {LRS} · batch "
        f"{one('global_sequences')} × 1024 tokens · seed {one('seed')} · checker PASS {n.get('PASS')}, FAIL "
        f"{n.get('FAIL')}, NOT RUN {n.get('NOT RUN')}",
        f"Figure: {ver} · inputs: {Path(args.result).name} (sha256 {sha256_of(args.result)[:12]}), "
        f"{Path(args.ledger).name} (sha256 {sha256_of(args.ledger)[:12]})",
    ]
    fig.text(0.06, 0.018, "\n".join(footer), fontsize=7.5, color=MUTED, va="bottom", ha="left", linespacing=1.5)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    print(f"written: {out}")
    print(footer[1])
    print(f"title: {verdict} (PASS {n.get('PASS')}, FAIL {n.get('FAIL')}, "
          f"NOT RUN {n.get('NOT RUN')}); data sha256 match: {d.get('all_match')}")
    print(f"(a) reproduced exactly: {a['ok']}; {a['n']} logged steps compared, largest difference {a['worst']!r}; "
          f"final weights and optimizer state identical in {a['same'][0]} of {a['same'][1]} comparisons")
    print(f"(b) within the spread: {b['ok']}; after the resume within the 4 runs at {b['inside'][0]} of "
          f"{b['inside'][1]} evaluations; final {b['final']!r} (4 runs {b['range_final'][0]!r} to "
          f"{b['range_final'][1]!r}, mean {b['mean_final']!r}); criterion {b['criterion']} -> "
          f"{'inside' if b['in_crit'] else 'OUTSIDE'}")


if __name__ == "__main__":
    main()
