"""exp04 TODO5 stage 1, the LR search: the summary of its runs, from Drive (todo/todo5.md "学習率の決め方").

    python -u exp04_todo5_lr_check.py [--drive <dir>] [--todo4-drive <dir>] [--out <dir>]

Reads the stage 1 records on Drive and TODO4's record of beta 0.95's 1x point as todo5_lr.py reads them, applies the
same rules (todo5_lr.plan_from_drive; nothing is planned or written there), and writes
<out>/todo5_lr_<UTC time>.json, .md and .png (default out: <drive>/check; a file is never replaced):
 - per beta, the points: LR_ref, its multiple of 0.018, the final val loss, how the run ended, the GPU and the time;
 - per beta, the optimum, its marks (edge 端, upper diverged 上側が発散) and the parabola;
 - beta 0's optimum over beta 0.95's;
 - whether TODO4's four points are used again or measured again (rounded optimum in 0.0126-0.0252), with the reason;
 - the time used: the sum over every stage 1 trial (the elapsed time of its record; for a trial that never closed, up
   to its last heartbeat; a start that failed before torchrun counts 0), TODO4's 1x run not included;
 - the figure: x the MuonH LR at batch 524,288 (log), y the final val loss; beta 0.95 green triangles, beta 0 blue
   circles, diverged runs as crosses at the top, each parabola and its bottom, the 0.0126-0.0252 band. Its texts are
   checked for overlaps (text on text, text outside the figure) and what overlaps is written into the outputs. A
   figure made from test records says inside it that its values are made up.
matplotlib is imported only to draw.
"""
import argparse
import itertools
import math
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402  (stamp)
import todo5_common as C  # noqa: E402
import todo5_lr as PL  # noqa: E402

OUT_PREFIX = "todo5_lr_"
COLORS = {"0.950": "#2ca02c", "0.000": "#1f77b4"}
MARKERS = {"0.950": "^", "0.000": "o"}
LABELS = {"0.950": "β = 0.95 (with momentum)", "0.000": "β = 0 (no momentum)"}
SHORT = {"0.950": "β = 0.95", "0.000": "β = 0"}
MARK_EN = dict(edge="edge", upper_diverged="upper side diverged")
TEST_BANNER = "MADE-UP VALUES (test records): not a result"


# ----------------------------------------------------------------------------- the numbers

def trial_seconds(rec):
    """(seconds, how) of one trial: its elapsed time, or up to its last heartbeat when it never closed."""
    if rec.get("elapsed_s") is not None:
        return float(rec["elapsed_s"]), "elapsed"
    beats = rec.get("heartbeats") or []
    start = rec.get("torchrun_start_epoch")
    if beats and start is not None:
        return max(0.0, beats[-1]["epoch"] - start), "last heartbeat"
    return 0.0, "no time recorded"


def time_used(trials):
    """The time of every stage 1 trial (trials_by_run's view)."""
    rows, total = [], 0.0
    for run, items in trials.items():
        if run.role != C.ROLE_SCAN:
            continue
        for _, rid, rec in items:
            if rec is None:
                rows.append(dict(run_id=rid, status="failed start", seconds=0.0, how="no record"))
                continue
            s, how = trial_seconds(rec)
            total += s
            rows.append(dict(run_id=rid, status=rec.get("status"), seconds=round(s, 1), how=how,
                             gpu_name=rec.get("gpu_name")))
    return dict(total_s=round(total, 1), total_h=round(total / 3600, 3), trials=rows,
                note="TODO4's 1x run (LR_ref 0.018) is not counted: it ran in TODO4")


def check(drive, todo4):
    plan = PL.plan_from_drive(drive, todo4)
    trials = C.trials_by_run(drive)
    test = any(rec.get("test_mode") for items in trials.values() for _, _, rec in items if rec)
    betas = {}
    for key, b in plan["betas"].items():
        betas[key] = dict(
            beta=key, state=b["state"], optimum=b["optimum"],
            optimum_multiple=PL.multiple(b["optimum"]) if b["optimum"] else None, marks=b["marks"],
            method=b["method"], parabola=b["parabola"], reason=b["reason"],
            points=[dict(lr=p["lr"], multiple=p["multiple"], final_val_loss=p["L_text"], end=p["status"],
                         kind=p["kind"], run_id=p["run_id"], gpu_name=p.get("gpu_name"), elapsed_s=p.get("elapsed_s"),
                         source=p.get("source")) for p in b["points"]])
    return dict(made_at=K.iso(), commit=safe_commit(), drive=str(drive), test_records=test, plan_state=plan["state"],
                finished=plan["state"] == "finished", betas=betas, ratio=plan["ratio"], reuse=plan["reuse"],
                next=plan["next"], consult=plan["consult"], notes=plan["notes"], time=time_used(trials),
                inputs=plan["inputs"])


def safe_commit():
    try:
        return K.commit()
    except K.ToolError:
        return None


# ----------------------------------------------------------------------------- the figure

def parabola_curve(par, n=60):
    """(xs, ys) of the parabola through its three points (x = log2 LR), between the outer two, and its bottom."""
    xs = [float(Decimal(x)) for x in par["x"]]
    ys = [float(Decimal(y)) for y in par["y"]]
    (x1, x2, x3), (y1, y2, y3) = xs, ys

    def y_at(x):  # Lagrange form: exact through the three points
        return (y1 * (x - x2) * (x - x3) / ((x1 - x2) * (x1 - x3)) + y2 * (x - x1) * (x - x3) / ((x2 - x1) * (x2 - x3))
                + y3 * (x - x1) * (x - x2) / ((x3 - x1) * (x3 - x2)))
    grid = [x1 + (x3 - x1) * i / (n - 1) for i in range(n)]
    xb = math.log2(float(par["lr_bottom"]))
    return [2 ** x for x in grid], [y_at(x) for x in grid], (float(par["lr_bottom"]), y_at(xb))


def draw(res, path, dpi=200):
    """Draws the figure to path (PNG); returns dict(problems=[...], texts=[...], xlim, ylim)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    fig = plt.figure(figsize=(12.0, 6.4))
    ax = fig.add_axes([0.075, 0.115, 0.52, 0.72])
    lrs, losses = [], []
    for b in res["betas"].values():
        for p in b["points"]:
            lrs.append(float(p["lr"]))
            if p["final_val_loss"] is not None:
                losses.append(float(p["final_val_loss"]))
        if b["parabola"]:  # its bottom lies below the points
            losses += parabola_curve(b["parabola"])[1]
    lrs += [float(PL.REUSE_LOW), float(PL.REUSE_HIGH)]
    x0, x1 = min(lrs) / 1.6, max(lrs) * 1.6
    lo, hi = (min(losses), max(losses)) if losses else (3.8, 4.0)
    span = max(hi - lo, 0.01)
    y0, y1 = lo - 0.12 * span, hi + 0.30 * span  # room at the top for the diverged marks
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axvspan(float(PL.REUSE_LOW), float(PL.REUSE_HIGH), color="#bbbbbb", alpha=0.35, lw=0, zorder=0)
    handles = []
    top = ax.get_xaxis_transform()
    for key, b in res["betas"].items():
        color, marker = COLORS[key], MARKERS[key]
        done = [p for p in b["points"] if p["final_val_loss"] is not None]
        div = [p for p in b["points"] if p["final_val_loss"] is None]
        if done:
            ax.plot([float(p["lr"]) for p in done], [float(p["final_val_loss"]) for p in done], ls="none",
                    marker=marker, ms=8, color=color, zorder=3)
            handles.append(Line2D([], [], ls="none", marker=marker, ms=8, color=color, label=LABELS[key]))
        if div:
            ax.plot([float(p["lr"]) for p in div], [0.95] * len(div), transform=top, ls="none", marker="x", ms=9,
                    mew=2, color=color, zorder=3, clip_on=False)
            handles.append(Line2D([], [], ls="none", marker="x", ms=9, mew=2, color=color,
                                  label=f"{SHORT[key]}: diverged, no final loss (drawn at the top)"))
        if b["parabola"]:
            xs, ys, (bx, by) = parabola_curve(b["parabola"])
            ax.plot(xs, ys, ls="--", lw=1.2, color=color, zorder=2)
            handles.append(Line2D([], [], ls="--", lw=1.2, color=color,
                                  label=f"{SHORT[key]}: parabola through 3 points (x = log2 LR)"))
        if b["optimum"]:
            if b["parabola"]:
                ox, oy, how = bx, by, "parabola bottom"
            else:
                best = next(p for p in b["points"] if p["lr"] == b["optimum"])
                ox, oy = float(best["lr"]), float(best["final_val_loss"])
                how = ", ".join(MARK_EN[m] for m in b["marks"]) or b["method"]
            ax.plot([ox], [oy], ls="none", marker="*", ms=16, mfc="white", mec=color, mew=1.8, zorder=4)
            handles.append(Line2D([], [], ls="none", marker="*", ms=16, mfc="white", mec=color, mew=1.8,
                                  label=f"{SHORT[key]}: chosen LR {b['optimum']} ({how})"))
    handles.append(Patch(color="#bbbbbb", alpha=0.35, label="LR 0.0126 to 0.0252 (0.7 to 1.4 x 0.018):\n"
                                                             "TODO4's β = 0.95 points are used again"))
    ax.xaxis.set_major_locator(FixedLocator(x_ticks(x0, x1)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    # only the ticks inside the axes: a label of a tick outside them is not drawn but is still a text
    ax.yaxis.set_major_locator(FixedLocator([v for v in ax.get_yticks() if y0 <= v <= y1]))
    ax.set_xlabel("MuonH learning rate at batch 524,288 (LR_ref, log scale)")
    ax.set_ylabel("final val loss at step 763 (as logged, 5 decimals)")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8, zorder=0)
    fig.text(0.075, 0.93, "exp04 TODO5 stage 1: MuonH learning rate search at batch 524,288 (K = 763, seed 2)",
             fontsize=12.5, ha="left", va="bottom")
    if res.get("test_records"):
        fig.text(0.075, 0.872, TEST_BANNER, fontsize=12, color="#c00000", ha="left", va="bottom", weight="bold")
    elif not res.get("finished"):
        fig.text(0.075, 0.872, f"stage 1 not finished (plan state: {res['plan_state']})", fontsize=11,
                 color="#c00000", ha="left", va="bottom")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.025, 1.0), fontsize=9, frameon=True,
              borderaxespad=0.0, labelspacing=0.7)
    fig.canvas.draw()
    problems = problems_of(fig, fig.canvas.get_renderer())
    texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return dict(problems=problems, texts=texts, xlim=[x0, x1], ylim=[y0, y1])


def x_ticks(x0, x1, margin=0.05):
    """1, 2, 3 and 5 x 10^k inside the axes, at least margin (axes fraction) from either end, where a label would
    reach past the axes."""
    lo, hi = math.log10(x0), math.log10(x1)
    out = []
    for k in range(math.floor(lo) - 1, math.ceil(hi) + 1):
        for m in (1, 2, 3, 5):
            v = m * 10.0 ** k
            f = (math.log10(v) - lo) / (hi - lo)
            if margin <= f <= 1 - margin:
                out.append(float(f"{v:.12g}"))
    return out


def problems_of(fig, renderer):
    """Every visible text: outside the figure, or over another text."""
    import matplotlib
    out = []
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    fb = fig.bbox
    for name, bb in boxes:
        if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y0 < fb.y0 or bb.y1 > fb.y1:
            out.append(f"outside the figure: {name!r}")
    for (n1, b1), (n2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            out.append(f"text over text: {n1!r} and {n2!r}")
    return sorted(set(out))


# ----------------------------------------------------------------------------- the text

def g(x):
    return "-" if x is None else str(x)


def markdown(res):
    lines = [f"# exp04 TODO5 stage 1, the LR search: summary ({res['made_at']})", "",
             f"- plan state: **{res['plan_state']}**" + ("" if res["finished"] else " (stage 1 is not finished)"),
             f"- commit {g(res['commit'])}; Drive {res['drive']}"]
    if res["test_records"]:
        lines.append(f"- **{TEST_BANNER}**")
    for key, b in res["betas"].items():
        lines += ["", f"## beta {key}: {b['state']}", "",
                  "| LR_ref | x 0.018 | final val loss | end | GPU | time (s) | run id |", "|" + "---|" * 7]
        for p in b["points"]:
            lines.append(f"| {p['lr']} | {p['multiple']} | {g(p['final_val_loss'])} | {p['end']} | "
                         f"{g(p['gpu_name'])} | {g(p['elapsed_s'])} | {p['run_id']} |")
        if b["optimum"]:
            marks = ", ".join(PL.MARK_TEXT[m] for m in b["marks"]) or "none"
            lines.append(f"- optimum **{b['optimum']}** ({b['optimum_multiple']} x 0.018), {b['method']}; marks: "
                         f"{marks}")
        if b["parabola"]:
            pa = b["parabola"]
            lines.append(f"- parabola through {pa['points']}: bottom {Decimal(pa['lr_bottom_raw']):.6g}, rounded "
                         f"{pa['lr_bottom']}")
        lines.append(f"- {g(b['reason'])}")
    lines.append("")
    if res["ratio"]:
        lines.append(f"- beta 0's optimum / beta 0.95's optimum: **{res['ratio']}**")
    if res["reuse"]:
        lines.append(f"- TODO4's four points: **{res['reuse']['decision']}**. {res['reuse']['reason']}")
    t = res["time"]
    lines.append(f"- time used by stage 1: {t['total_s']} s ({t['total_h']} h) over {len(t['trials'])} trials; "
                 f"{t['note']}")
    if res["next"]:
        lines.append(f"- next run of the plan: {res['next'][0]['name']} ({res['next'][0]['reason']})")
    for c in res["consult"]:
        lines.append(f"- stop and ask: {c}")
    f = res.get("figure")
    if f:
        lines += ["", f"figure: {f['file']}; overlapping text: " + ("; ".join(f["problems"]) or "none")]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--todo4-drive")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else C.default_drive()
    todo4 = Path(args.todo4_drive) if args.todo4_drive else C.todo4_drive()
    out = Path(args.out) if args.out else C.check_dir(drive)
    try:
        if not drive.is_dir():
            raise K.ToolError(f"{drive} is not a folder")
        res = check(drive, todo4)
        out.mkdir(parents=True, exist_ok=True)
        name = OUT_PREFIX + CHK2.stamp()
        paths = [out / f"{name}.json", out / f"{name}.md", out / f"{name}.png"]
        existing = [str(q) for q in paths if q.exists()]
        if existing:  # an earlier output is a result: it is never replaced
            raise K.ToolError(f"files exist and are not replaced: {existing}; run the check again a second later")
        drawn = draw(res, paths[2])
        res["figure"] = dict(file=paths[2].name, problems=drawn["problems"], xlim=drawn["xlim"], ylim=drawn["ylim"])
        text = markdown(res)
        K.write_local(paths[0], K.json_text(res), create=True)
        K.write_local(paths[1], text, create=True)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"written: {', '.join(str(p) for p in paths)}")
    if res["figure"]["problems"]:
        print("WARNING: the figure has overlapping text: " + "; ".join(res["figure"]["problems"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
