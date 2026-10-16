"""P2 analysis (spec 2-1 sec. 4): applies the pre-registered P2 criteria of experiments/exp01_pilot/README.md
("P2: setup" and its clarifications C1-C10) to copies of the outputs of the four P2 jobs, and records the time, memory
and cost values. It adds, drops or loosens no criterion. Run on the Mac after the four jobs have ended (D1); it does
not read W&B (C9).

Inputs under --in-dir (copied from Bridges-2): ledger/<run_id>.json (24), ckpt/<run_id>/eval_curve.jsonl (24),
final_pt_stat.txt, eval_checkpoint.jsonl (the J1 evaluation measurement), slurm/<job-name>-<job-id>.out (4), sacct.txt.

Criteria 1-3 per run (PASS / FAIL); criterion 4, the K check, is a decision ("K = 5 stays", "K = 10 repeat needed",
"K check inconclusive"). Overall: P2: PASS (exit 0) if 1-3 pass for all 24 runs and 4 gives "K = 5 stays"; P2: FAIL
(exit 1) if any of 1-3 fails; P2: PENDING (K = 10 repeat) or P2: PENDING (K check inconclusive) (exit 4) if 1-3 pass
and 4 does not give "K = 5 stays". P2: INCOMPLETE (exit 2) is a defensive path only: a missing input makes the
criteria that need it FAIL (spec 1-3 sec. 5a-4), so it is not reached (spec 2-1 sec. 6a-d). A missing or failed
evaluation measurement adds "evaluation measurement incomplete" to the overall line and leaves the verdict (C5).
Exit code 3: no verdict (an argument error, an input that cannot be read, an existing --out or figure, a constant of
this script that disagrees with the README, an unexpected exception).

Outputs: --out (strict JSON), the stdout report, and per figure a PNG and a CSV in --fig-dir (rules of spec 1-4
sec. 3.1). A figure layout problem is listed; it changes neither the verdict nor the exit code.
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)

T = PC.T
REPO = PC.REPO
PASS, FAIL, NOT_CHECKED = PC.PASS, PC.FAIL, PC.NOT_CHECKED
GROUP = "exp01-pilot-P2-r1"
METHODS = ("adamw", "soap", "muon", "klsoap")
NAME = {"adamw": "AdamW", "soap": "SOAP", "muon": "Muon", "klsoap": "KL-SOAP"}
JOB_NAMES = {"adamw": "exp01-P2-J1-adamw", "soap": "exp01-P2-J2-soap", "muon": "exp01-P2-J3-muon",
             "klsoap": "exp01-P2-J4-klsoap"}
BATCHES = (16, 64, 256, 1024, 4096)
K_METHODS = ("adamw", "klsoap")
REFRESH_METHODS = ("soap", "klsoap")
# README "P2: setup" and C1-C10.
STEPS, MEASURED, L, OT, DIVISIONS = 220, 200, 1024, 8, 200
REFRESH_COUNT = 20
VRAM_LIMIT_GIB = 70.0
KEEP, SPREAD_MAX = 0.03, 0.01
CAP_SU = 14.6
P_README = 33_460_992
POINTS_README = {16: 0, 64: 0, 256: 2, 1024: 8, 4096: 34}  # point evaluations in 220 steps
EVAL_SIZES = ("256", "256", "1024", "2048", "all", "all")  # C4
EVAL_PRECISIONS = ("bf16", "fp32")
EVAL_COMPILE = (False, True)  # --compile both: off first (eval_checkpoint.py)
# 2026-09-25 tokens/s, job 47066180, commit 75e0ee0 (notebook 2026-09-25 lines 116-119) 【参考値】
REFERENCE_0925 = dict(adamw=(974_813, 1_078_471, 1_084_750, 1_086_026, 1_084_578),
                      soap=(340_449, 715_286, 969_839, 1_056_765, 1_080_548),
                      muon=(543_346, 889_399, 1_036_914, 1_073_622, 1_085_161))
STAYS, REPEAT, INCONCLUSIVE = "K = 5 stays", "K = 10 repeat needed", "K check inconclusive"
PENDING = {REPEAT: "PENDING (K = 10 repeat)", INCONCLUSIVE: "PENDING (K check inconclusive)"}
EXIT = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2, **{v: 4 for v in PENDING.values()}}
THROUGHPUT_FIELDS = ("steps_done", "first_train_loss", "final_train_loss", "measured_steps", "tokens_per_s",
                     "step_time_median_s", "step_time_p90_s", "opt_step_median_s", "soap_refresh_opt_step_median_s",
                     "soap_refresh_count", "peak_vram_allocated_gb", "peak_vram_reserved_gb", "eval_time_total_s",
                     "checkpoint_time_total_s", "startup_s", "import_s", "wall_time_s", "loop_time_s")
NOT_NULL = ("tokens_per_s", "step_time_median_s", "step_time_p90_s", "peak_vram_reserved_gb", "eval_time_total_s",
            "checkpoint_time_total_s")
RECORD_FIELDS = ("final_eval_seconds", "final_val_loss_full_fp32", "actual_gpu_hours", "peak_vram_before_final_eval_gb",
                 "peak_vram_after_final_eval_gb", "host", "slurm_job_id")
EVAL_LINE = re.compile(r"eval exit (-?\d+)")
EVAL_SKIPPED = "eval skipped: final.pt missing"
BATCH_AXIS = "global batch B (sequences of 1,024 tokens; log2 scale)"
FIGURES = ("p2_fig1_tokens_per_s", "p2_fig2_step_time", "p2_fig3_peak_memory", "p2_fig4_eval_time", "p2_fig5_k_check")


def job_runs(method):
    """(n, B, run tag or None) of the method's job, in job order (spec 2-1 sec. 3.2)."""
    first = [(16, "r1"), (16, "nodiag"), (16, "r2")] if method in K_METHODS else [(16, None)]
    return [(n, b, tag) for n, (b, tag) in enumerate(first + [(b, None) for b in BATCHES[1:]], 1)]


def run_id(method, batch, job, tag=None):
    return f"{GROUP}_{method}_B{batch}_ot{OT}_s101_j{job}" + (f"_{tag}" if tag else "")


def primary_tag(method):
    """The run that stands for B = 16 in the per-method values: B16 r1 for the K-check methods."""
    return "r1" if method in K_METHODS else None


def expected_points():
    """Point evaluations within 220 steps per B, from train.py's own functions; they must equal the README's."""
    out = {}
    for b in BATCHES:
        S, _ = T.horizon_steps(P_README, b, L, OT, 0.0)
        out[b] = len([u for u in T.token_points(S * b * L, b * L, DIVISIONS) if u <= STEPS])
    if out != POINTS_README:
        raise PC.ScriptError(f"computed point evaluations {out}; the README says {POINTS_README}")
    return out


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ----------------------------------------------------------------------------- criteria 1-3, per run

def check_run(inp, method, n, batch, tag, ctx):
    rid = run_id(method, batch, ctx["jobs"][method], tag)
    item = f"{method} B{batch} {tag or '-'}"
    led_rel = f"ledger/{rid}.json"
    led = inp.json(led_rel)
    note = PC.missing_note(led_rel, led)
    led = led or {}
    tp = led.get("throughput") or {}
    crits = []

    log_rel = ctx["log_rel"][method]
    exits = ctx["log_exits"][method].get((n, tag or "-", method), [])
    value = dict(log_exit=exits, status=led.get("status"), steps_done=tp.get("steps_done"),
                 measured_steps=tp.get("measured_steps"), nonfinite_fields=led.get("nonfinite_fields"),
                 first_train_loss=tp.get("first_train_loss"), final_train_loss=tp.get("final_train_loss"),
                 protocol_revision=led.get("protocol_revision"))
    ok = (exits == [0] and value["status"] == "complete" and value["steps_done"] == STEPS
          and value["measured_steps"] == MEASURED and value["nonfinite_fields"] == []
          and finite(value["first_train_loss"]) and finite(value["final_train_loss"])
          and value["protocol_revision"] == ctx["commit"])
    log_note = None if ctx["log_text"][method] is not None else f"{log_rel} missing"
    crits.append(PC.criterion(f"{item}: 1", ok, value,
                              f"{log_rel} 'run {n} {tag or '-'} {method} exit <code>'; {led_rel} status, "
                              "throughput.steps_done, throughput.measured_steps, nonfinite_fields, "
                              "throughput.first_train_loss, throughput.final_train_loss, protocol_revision "
                              "(expected --commit)", "; ".join(filter(None, [note, log_note])) or None))

    nulls = [k for k in T.REQUIRED_AT_START if led.get(k) is None]
    nulls += [f"throughput.{k}" for k in NOT_NULL if tp.get(k) is None]
    nulls += ["final_eval_seconds"] if led.get("final_eval_seconds") is None else []
    refresh = tp.get("soap_refresh_count")
    refresh_ok = method not in REFRESH_METHODS or refresh == REFRESH_COUNT
    value = dict(null_or_missing=nulls)
    if method in REFRESH_METHODS:
        value["soap_refresh_count"] = refresh
    source = (f"{led_rel} fields of train.REQUIRED_AT_START, throughput.{', throughput.'.join(NOT_NULL)}, "
              "final_eval_seconds")
    if method in REFRESH_METHODS:
        source += f", throughput.soap_refresh_count (expected {REFRESH_COUNT})"
    crits.append(PC.criterion(f"{item}: 2", bool(led) and not nulls and refresh_ok, value, source, note))

    peak = tp.get("peak_vram_reserved_gb")
    crits.append(PC.criterion(f"{item}: 3", peak is not None and peak <= VRAM_LIMIT_GIB, peak,
                              f"{led_rel} throughput.peak_vram_reserved_gb (GiB, includes the final full-dev fp32 "
                              f"evaluation; limit {VRAM_LIMIT_GIB:g})", note))
    return dict(n=n, method=method, batch=batch, tag=tag, run_id=rid, verdict=PC.combine(crits), criteria=crits,
                recorded=recorded_run(inp, method, n, batch, rid, led, ctx))


# ----------------------------------------------------------------------------- recorded values, per run

def su_per_1e9_tokens(tokens_per_s):
    """Training-step cost term (README "Recorded only"): 2 SU per GPU-hour on the H100."""
    return None if not tokens_per_s else T.SU_PER_GPU_HOUR["H100"] * 1e9 / (3600 * tokens_per_s)


def residual_s(tp, batch):
    """README C2: loop_time_s - 200 x tokens per step / tokens_per_s - eval_time_total_s - checkpoint_time_total_s."""
    keys = ("loop_time_s", "tokens_per_s", "eval_time_total_s", "checkpoint_time_total_s")
    if any(tp.get(k) is None for k in keys) or not tp["tokens_per_s"]:
        return None
    return (tp["loop_time_s"] - MEASURED * batch * L / tp["tokens_per_s"] - tp["eval_time_total_s"]
            - tp["checkpoint_time_total_s"])


def recorded_run(inp, method, n, batch, rid, led, ctx):
    tp = led.get("throughput") or {}
    curve_rel = f"ckpt/{rid}/eval_curve.jsonl"
    curve = inp.jsonl(curve_rel)
    points = [line.get("eval_seconds") for line in curve or [] if line.get("kind") == "point"]
    subset = [line.get("eval_seconds") for line in curve or [] if line.get("kind") == "final_subset"]
    size = ctx["final_pt_sizes"].get(rid)
    env = led.get("env") or {}
    rec = {k: tp.get(k) for k in THROUGHPUT_FIELDS}
    rec.update({k: led.get(k) for k in RECORD_FIELDS})
    rec.update(node_jobs_at_start=env.get("node_jobs_at_start"), node_jobs_at_end=env.get("node_jobs_at_end"),
               cold_start=n == 1, eval_micro_batch=min(batch, 32),
               final_pt_mb=None if size is None else size / 1e6,
               final_subset_eval_seconds=subset[0] if len(subset) == 1 else None,
               point_eval_count=len(points), point_eval_count_expected=ctx["expected_points"][batch],
               point_eval_median_s=statistics.median(points) if points and None not in points else None,
               su_per_1e9_tokens=su_per_1e9_tokens(tp.get("tokens_per_s")), residual_s=residual_s(tp, batch))
    ref = REFERENCE_0925.get(method)
    rec["tokens_per_s_0925"] = None if ref is None else ref[BATCHES.index(batch)]
    rec["ratio_to_0925"] = (None if ref is None or tp.get("tokens_per_s") is None
                            else tp["tokens_per_s"] / rec["tokens_per_s_0925"])
    notes = {}
    if not led:
        notes["ledger"] = f"ledger/{rid}.json missing"
    if curve is None:
        notes["eval_curve"] = f"{curve_rel} missing"
    elif not points:
        notes["point_eval_median_s"] = f"no point evaluation in {STEPS} steps at B = {batch}"
    if curve is not None and len(subset) != 1:
        notes["final_subset_eval_seconds"] = f"{len(subset)} final_subset lines in {curve_rel}"
    if size is None:
        notes["final_pt_mb"] = "final.pt not in final_pt_stat.txt"
    if ref is None:
        notes["ratio_to_0925"] = "no 2026-09-25 value for this method"
    if notes:
        rec["notes"] = notes
    return rec


# ----------------------------------------------------------------------------- criterion 4: the K check

def k_overhead(tps_r1, tps_r2, tps_nodiag):
    """README C1: tokens_per_s(nodiag) / mean(tokens_per_s of r1, r2) - 1."""
    return tps_nodiag / ((tps_r1 + tps_r2) / 2) - 1


def spread(a, b):
    return abs(a - b) / ((a + b) / 2)


def k_decision(overheads, spreads):
    """README C1: inconclusive if either spread is > 1%; otherwise the larger overhead decides (<= 3% stays)."""
    if any(s > SPREAD_MAX for s in spreads):
        return INCONCLUSIVE
    return STAYS if max(overheads) <= KEEP else REPEAT


def check_k(inp, jobs):
    methods = {}
    for m in K_METHODS:
        tps, med = {}, {}
        for t in ("r1", "r2", "nodiag"):
            tp = (inp.json(f"ledger/{run_id(m, 16, jobs[m], t)}.json") or {}).get("throughput") or {}
            tps[t], med[t] = tp.get("tokens_per_s"), tp.get("step_time_median_s")
        e = dict(tokens_per_s=tps, step_time_median_s=med,
                 source="ledger throughput.tokens_per_s (decides) and throughput.step_time_median_s (recorded only)")
        if None in tps.values() or 0 in tps.values():
            e.update(overhead=None, spread=None, note="a tokens_per_s value is null, zero or missing")
        else:
            e.update(overhead=k_overhead(tps["r1"], tps["r2"], tps["nodiag"]), spread=spread(tps["r1"], tps["r2"]))
        if None in med.values() or 0 in med.values():
            e.update(median_overhead=None, median_spread=None)
        else:  # the P1 1-D definition, blind to diagnostics on 1 step in 5 (C1): recorded only
            e.update(median_overhead=PC.overhead(med["r1"], med["r2"], med["nodiag"]),
                     median_spread=spread(med["r1"], med["r2"]))
        methods[m] = e
    overheads = [e["overhead"] for e in methods.values()]
    spreads = [e["spread"] for e in methods.values()]
    decision = None if None in overheads else k_decision(overheads, spreads)
    return dict(methods=methods, larger_overhead=None if None in overheads else max(overheads),
                larger_spread=None if None in spreads else max(spreads), decision=decision,
                thresholds=dict(keep=KEEP, spread_max=SPREAD_MAX))


# ----------------------------------------------------------------------------- evaluation measurement

def evaluation(inp, log_text):
    """README D2, C4, C5: every eval_checkpoint.jsonl line with seconds per sequence; in each (precision, compile)
    pair the first occurrence of a repeated size is a warm-up and is left out of the clean values."""
    lines = inp.jsonl("eval_checkpoint.jsonl")
    log = [x.strip() for x in (log_text or "").splitlines()]
    exits = [int(m[1]) for m in (EVAL_LINE.fullmatch(x) for x in log) if m]
    skipped = log.count(EVAL_SKIPPED)
    reasons = []
    if log_text is None:
        reasons.append("J1 log missing")
    elif skipped:
        reasons.append(f"J1 log: '{EVAL_SKIPPED}'")
    elif exits != [0]:
        reasons.append(f"J1 log 'eval exit <code>' lines: {exits}")
    if lines is None:
        reasons.append("eval_checkpoint.jsonl missing")
        return dict(status="incomplete", reasons=reasons, log_eval_exit=exits, log_eval_skipped=skipped, lines=None,
                    clean=None, note="eval_checkpoint.jsonl missing")
    expected = [(c, p, s) for c in EVAL_COMPILE for p in EVAL_PRECISIONS for s in EVAL_SIZES]
    got = [(line.get("compile"), line.get("precision"), line.get("size")) for line in lines]
    if got != expected:
        reasons.append(f"eval_checkpoint.jsonl holds {len(got)} lines; the (compile, precision, size) sequence is "
                       f"not that of --sizes {' '.join(EVAL_SIZES)} --precisions bf16 fp32 --compile both")
    rows, seen = [], set()
    repeated = {s for s in EVAL_SIZES if EVAL_SIZES.count(s) > 1}
    for line in lines:
        key = (line.get("precision"), line.get("compile"), line.get("size"))
        warm = line.get("size") in repeated and key not in seen
        seen.add(key)
        sec, n = line.get("seconds"), line.get("eval_seqs")
        if sec is None:
            reasons.append(f"null seconds: {key}")
        rows.append(dict(compile=line.get("compile"), precision=line.get("precision"), size=line.get("size"),
                         eval_seqs=n, seconds=sec, seconds_per_seq=None if sec is None or not n else sec / n,
                         peak_vram_gb=line.get("peak_vram_gb"), loss=line.get("loss"), warm_up=warm))
    clean = [r for r in rows if not r["warm_up"]]
    return dict(status="incomplete" if reasons else "complete", reasons=reasons, log_eval_exit=exits,
                log_eval_skipped=skipped, lines=rows, clean=clean, source="eval_checkpoint.jsonl; J1 log")


# ----------------------------------------------------------------------------- SU

def su_table(sacct, jobs, runs):
    su = PC.su_per_job(sacct, [(f"J{i}", jobs[m]) for i, m in enumerate(METHODS, 1)])
    for i, m in enumerate(METHODS, 1):
        row = su[f"J{i}"]
        gpu = [r["recorded"]["actual_gpu_hours"] for r in runs if r["method"] == m]
        row["runs_actual_gpu_hours"] = None if None in gpu else sum(gpu)
        # README C2: the part of the job outside the runs (checks, imports between runs, the evaluation measurement)
        row["outside_runs_hours"] = (None if row.get("gpu_hours") is None or row["runs_actual_gpu_hours"] is None
                                     else row["gpu_hours"] - row["runs_actual_gpu_hours"])
    su["cap_su"] = CAP_SU
    return su


# ----------------------------------------------------------------------------- figures

def finish(fig, title, subtitle, meta, source):
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=PF.INK)
    jobs = " / ".join(f"J{i} {meta['jobs'][m]}" for i, m in enumerate(METHODS, 1))
    fig.text(0.01, 0.08 / fig.get_figheight(), f"exp01 P2, jobs {jobs}, commit {meta['commit'][:7]}, {source}",
             fontsize=8, color=PF.MUTED, ha="left", va="bottom")


def by_batch(res, m, key):
    """[(B, value)] of the per-method runs (B16 r1 for the K-check methods), nulls left out."""
    rows = [r for r in res["runs"] if r["method"] == m and r["tag"] in (None, primary_tag(m))]
    return [(r["batch"], r["recorded"][key]) for r in rows if r["recorded"][key] is not None]


def millions(ax):
    ax.yaxis.set_major_formatter(PF.plt.FuncFormatter(lambda v, _: f"{v / 1e6:g}"))


def log2_batch_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES)
    ax.set_xticklabels([str(b) for b in BATCHES])
    ax.minorticks_off()


def fig1(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows = []
    for m in METHODS:
        pts = by_batch(res, m, "tokens_per_s")
        s = PF.METHOD_STYLE[m]
        ax.plot([b for b, _ in pts], [v for _, v in pts], linewidth=PF.LW, markersize=PF.MS, label=NAME[m], **s)
        rows += [[m, b, v, "P2"] for b, v in pts]
        if m in REFERENCE_0925:
            ref = REFERENCE_0925[m]
            ax.plot(BATCHES, ref, linestyle="none", marker=s["marker"], markersize=PF.MS + 2, markerfacecolor="none",
                    markeredgecolor=s["color"], markeredgewidth=1.4, label=f"{NAME[m]}, 2026-09-25 (reference value)")
            rows += [[m, b, v, "2026-09-25 job 47066180 (reference value)"] for b, v in zip(BATCHES, ref)]
    log2_batch_axis(ax)
    millions(ax)
    PF.style(ax, "mean over the 200 measured steps (steps 21-220)", BATCH_AXIS,
             "training throughput (million tokens/s)")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    finish(fig, "P2: training throughput against the batch size",
           "filled: this measurement; hollow: 2026-09-25, older code (reference values only)", meta,
           "ledger throughput.tokens_per_s")
    return fig, ["method", "B", "tokens_per_s", "source"], rows


def fig2(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows = []
    for m in METHODS:
        s = PF.METHOD_STYLE[m]
        for key, ls, lab in (("step_time_median_s", "-", "median"), ("step_time_p90_s", "--", "p90")):
            pts = by_batch(res, m, key)
            ax.plot([b for b, _ in pts], [v for _, v in pts], linestyle=ls, linewidth=PF.LW, markersize=PF.MS,
                    color=s["color"], marker=s["marker"], markerfacecolor=s["color"] if ls == "-" else "white",
                    label=f"{NAME[m]} {lab}")
            rows += [[m, b, key, v] for b, v in pts]
    log2_batch_axis(ax)
    ax.set_yscale("log")
    PF.style(ax, "over the 200 measured steps; solid: median, dashed: p90", BATCH_AXIS, "step time (s; log scale)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    finish(fig, "P2: step time against the batch size",
           "p90 includes the diagnostic steps (1 in 5) and the SOAP / KL-SOAP refresh steps (1 in 10)", meta,
           "ledger throughput.step_time_median_s, step_time_p90_s")
    return fig, ["method", "B", "quantity", "seconds"], rows


def fig3(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows = []
    for m in METHODS:
        s = PF.METHOD_STYLE[m]
        for key, ls, lab in (("peak_vram_reserved_gb", "-", "reserved"), ("peak_vram_allocated_gb", "--", "allocated")):
            pts = by_batch(res, m, key)
            ax.plot([b for b, _ in pts], [v for _, v in pts], linestyle=ls, linewidth=PF.LW, markersize=PF.MS,
                    color=s["color"], marker=s["marker"], markerfacecolor=s["color"] if ls == "-" else "white",
                    label=f"{NAME[m]} {lab}")
            rows += [[m, b, key, v] for b, v in pts]
    ax.axhline(VRAM_LIMIT_GIB, color=PF.INK, linestyle=":", linewidth=1.4, label=f"criterion 3: {VRAM_LIMIT_GIB:g} GiB")
    log2_batch_axis(ax)
    ax.set_ylim(0, VRAM_LIMIT_GIB * 1.12)
    PF.style(ax, "whole run, including the final full-dev fp32 evaluation", BATCH_AXIS, "peak GPU memory (GiB)")
    ax.legend(fontsize=8, ncol=3, loc="center left")
    finish(fig, "P2: peak GPU memory against the batch size", "solid: reserved (criterion 3); dashed: allocated", meta,
           "ledger throughput.peak_vram_reserved_gb, peak_vram_allocated_gb")
    return fig, ["method", "B", "quantity", "GiB"], rows


def fig4(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows = []
    ev = res["evaluation"]
    series = {("bf16", False): dict(color="#2a78d6", marker="o"), ("fp32", False): dict(color="#eb6834", marker="s"),
              ("bf16", True): dict(color="#1baf7a", marker="^"), ("fp32", True): dict(color="#eda100", marker="D")}
    for (prec, comp), s in series.items():
        lines = [r for r in ev["lines"] or [] if r["precision"] == prec and r["compile"] == comp
                 and r["seconds_per_seq"] is not None]
        clean = [r for r in lines if not r["warm_up"]]
        warm = [r for r in lines if r["warm_up"]]
        if not lines:
            continue
        label = f"{prec}, compile {'on' if comp else 'off'}"
        ax.plot([r["eval_seqs"] for r in clean], [r["seconds_per_seq"] for r in clean], linewidth=PF.LW,
                markersize=PF.MS, label=label, **s)
        ax.plot([r["eval_seqs"] for r in warm], [r["seconds_per_seq"] for r in warm], linestyle="none",
                marker=s["marker"], markersize=PF.MS + 2, markerfacecolor="none", markeredgecolor=s["color"],
                markeredgewidth=1.4, label=f"{label}, warm-up")
        rows += [[prec, comp, r["size"], r["eval_seqs"], r["seconds"], r["seconds_per_seq"], r["warm_up"]]
                 for r in lines]
    if rows:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ticks = sorted({r[3] for r in rows if r[3]})
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"all\n({n:,})" if n not in (256, 1024, 2048) else str(n) for n in ticks])
        ax.xaxis.set_minor_locator(PF.plt.NullLocator())
        ax.legend(fontsize=8, ncol=2, loc="upper right")
    else:  # log axes need data; the reasons are in the JSON and on stdout
        ax.text(0.5, 0.5, "no evaluation measurement (see the JSON)", transform=ax.transAxes, ha="center",
                va="center", fontsize=9, color=PF.MUTED)
    PF.style(ax, "eval_checkpoint.py on the AdamW B = 1024 final.pt, micro-batch 32",
             "evaluated dev sequences (log2 scale; all = the whole dev split)", "seconds per sequence (log scale)")
    finish(fig, "P2: evaluation time by size, precision and compile",
           "hollow: the first 256 and the first all of each setting (warm-up: compilation, CUDA start, recompile)",
           meta, "eval_checkpoint.jsonl")
    return fig, ["precision", "compile", "size", "eval_seqs", "seconds", "seconds_per_seq", "warm_up"], rows


def fig5(res, meta):
    fig, axes = PF.new_figure(11, 5.6, ncols=2)
    k = res["k_check"]
    rows = []
    tags = ("r1", "nodiag", "r2")
    colors = dict(r1=PF.RUN_STYLE["r1"]["color"], r2=PF.RUN_STYLE["r2"]["color"], nodiag=PF.NODIAG_COLOR)
    labels = dict(r1="r1 (K = 5)", nodiag="nodiag (K = 0)", r2="r2 (K = 5)")
    for ax, key, title, ylabel in (
            (axes[0], "tokens_per_s", "mean throughput (decides, C1)", "million tokens/s over the measured steps"),
            (axes[1], "step_time_median_s", "median step time (recorded only)", "median step time (s)")):
        for i, m in enumerate(K_METHODS):
            e = k["methods"][m]
            for j, t in enumerate(tags):
                v = e[key][t]
                if v is not None:
                    ax.bar(i + (j - 1) * 0.27, v, width=0.25, color=colors[t], label=labels[t] if i == 0 else None)
                rows.append([m, t, key, v])
            if key == "tokens_per_s":
                text = (f"overhead {e['overhead']:+.2%}\nspread {e['spread']:.2%}" if e["overhead"] is not None
                        else "overhead null")
            else:
                text = (f"median-based {e['median_overhead']:+.2%}" if e["median_overhead"] is not None
                        else "median-based null")
            top = max([v for v in e[key].values() if v is not None], default=0)
            ax.text(i, top * 1.03, text, ha="center", va="bottom", fontsize=8, color=PF.INK)
        tops = [v for e in k["methods"].values() for v in e[key].values() if v is not None]
        ax.set_ylim(0, max(tops, default=1) * 1.55)  # room above the bars for the values and the legend
        ax.set_xticks(range(len(K_METHODS)))
        ax.set_xticklabels([NAME[m] for m in K_METHODS])
        if key == "tokens_per_s":
            millions(ax)
        PF.style(ax, title, "method (B = 16, micro-batch 16)", ylabel)
        ax.legend(fontsize=8, loc="upper center", ncol=3)
    finish(fig, f"P2: K check, diagnostics every 5 steps against none (decision: {k['decision']})",
           "overhead = tokens/s(nodiag) / mean(tokens/s of r1, r2) - 1; spread = |r1 - r2| / mean; keep <= 3%, "
           "spread <= 1%", meta, "ledger throughput.tokens_per_s, step_time_median_s")
    return fig, ["method", "run", "quantity", "value"], rows


def make_figures(res, meta):
    return dict(zip(FIGURES, (f(res, meta) for f in (fig1, fig2, fig3, fig4, fig5))))


def write_figures(res, meta, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for name, (fig, header, rows) in make_figures(res, meta).items():
        fig.savefig(fig_dir / f"{name}.png", dpi=PF.DPI)
        with open(fig_dir / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        problems = PF.text_problems(fig)
        PF.plt.close(fig)
        report.append(dict(figure=name, png=str(fig_dir / f"{name}.png"), csv=str(fig_dir / f"{name}.csv"),
                           rows=len(rows), text_problems=problems))
    return report


# ----------------------------------------------------------------------------- output

def overall(runs, k):
    judged = [c for r in runs for c in r["criteria"]]
    failed = [c["id"] for c in judged if c["verdict"] == FAIL]
    not_checked = [c["id"] for c in judged if c["verdict"] == NOT_CHECKED]
    if failed:
        verdict = "FAIL"
    elif not_checked or k["decision"] is None:  # defensive only (module docstring)
        verdict = "INCOMPLETE"
    elif k["decision"] == STAYS:
        verdict = "PASS"
    else:
        verdict = PENDING[k["decision"]]
    return dict(verdict=verdict, failed=failed, not_checked=not_checked, k_decision=k["decision"])


def overall_line(o, ev):
    parts = [o["failed"] and "failed: " + ", ".join(o["failed"]),
             o["not_checked"] and "not checked: " + ", ".join(o["not_checked"]),
             ev["status"] != "complete" and "evaluation measurement incomplete"]
    detail = "; ".join(filter(None, parts))
    return f"P2: {o['verdict']}" + (f" ({detail})" if detail else "")


def report(res):
    fmt = PC.fmt
    pct = lambda v: "null" if v is None else f"{v:+.3%}"
    jobs = ", ".join(f"J{i} {res['jobs'][m]}" for i, m in enumerate(METHODS, 1))
    out = [f"P2 check: commit {res['commit']}, {jobs}, input {res['inputs']['in_dir']}", ""]
    for i, title in ((1, "1 exit 0, complete, 220 steps, 200 measured, finite, commit"),
                     (2, "2 no null; SOAP / KL-SOAP 20 refreshes"), (3, "3 peak reserved <= 70 GiB")):
        # The value is shown for a failed criterion, and always for criterion 3 (one number).
        show = lambda c: fmt(c["value"]) if i == 3 else json.dumps(c["value"]) if c["verdict"] == FAIL else ""
        out.append(f"Criterion {title}")
        out.append(PC.table(["method", "B", "tag", "n", "verdict", "value"],
                            [[r["method"], r["batch"], r["tag"] or "-", r["n"], r["criteria"][i - 1]["verdict"],
                              show(r["criteria"][i - 1])] for r in res["runs"]]))
        for r in res["runs"]:
            c = r["criteria"][i - 1]
            if c["verdict"] == FAIL and "note" in c:
                out.append(f"  {c['id']} FAIL ({c['note']})")
        out.append("")

    out.append("Cost (training-step term; per method and B, B16 r1 for AdamW and KL-SOAP)")
    out.append(PC.table(["method", "B", "tokens/s", "SU per 1e9 tokens", "ratio to 2026-09-25", "step median s",
                         "step p90 s", "peak reserved GiB", "final_subset eval s", "final full eval s", "residual s"],
                        [[r["method"], r["batch"], r["recorded"]["tokens_per_s"], r["recorded"]["su_per_1e9_tokens"],
                          r["recorded"]["ratio_to_0925"], r["recorded"]["step_time_median_s"],
                          r["recorded"]["step_time_p90_s"], r["recorded"]["peak_vram_reserved_gb"],
                          r["recorded"]["final_subset_eval_seconds"], r["recorded"]["final_eval_seconds"],
                          r["recorded"]["residual_s"]] for r in res["runs"]
                         if r["tag"] in (None, primary_tag(r["method"]))]))
    out.append("")

    k = res["k_check"]
    out.append("Criterion 4, K check at B = 16 (tokens_per_s decides; medians recorded only)")
    out.append(PC.table(["method", "tokens/s r1", "r2", "nodiag", "overhead", "spread", "median r1 s", "r2", "nodiag",
                         "median-based overhead"],
                        [[m, e["tokens_per_s"]["r1"], e["tokens_per_s"]["r2"], e["tokens_per_s"]["nodiag"],
                          pct(e["overhead"]), pct(e["spread"]), e["step_time_median_s"]["r1"],
                          e["step_time_median_s"]["r2"], e["step_time_median_s"]["nodiag"], pct(e["median_overhead"])]
                         for m, e in k["methods"].items()]))
    out += [f"decision (larger overhead {pct(k['larger_overhead'])}, larger spread {pct(k['larger_spread'])}): "
            f"{fmt(k['decision'])}", ""]

    ev = res["evaluation"]
    out.append(f"Evaluation measurement ({ev['status']}" + (f": {'; '.join(ev['reasons'])}" if ev["reasons"] else "")
               + ")")
    if ev["lines"]:
        out.append(PC.table(["compile", "precision", "size", "eval_seqs", "seconds", "s per seq", "peak GiB",
                             "warm-up"],
                            [[r["compile"], r["precision"], r["size"], r["eval_seqs"], r["seconds"],
                              r["seconds_per_seq"], r["peak_vram_gb"], r["warm_up"]] for r in ev["lines"]]))
    out.append("")

    su = res["su"]
    out.append("SU (sacct, elapsed x 2 on H100): " + "; ".join(
        f"{k_} {fmt(v.get('su'))} ({v.get('elapsed', v.get('note'))}, {fmt(v.get('state'))} "
        f"{fmt(v.get('exit_code'))}, {fmt(v.get('node'))}, outside runs {fmt(v.get('outside_runs_hours'))} h)"
        for k_, v in su.items() if k_ not in ("total_su", "cap_su")) + f"; total {fmt(su['total_su'])} "
               f"(P2 cap {su['cap_su']:g})")
    if res["protocol_revision_not_commit"]:
        out.append(f"protocol_revision other than --commit: {', '.join(res['protocol_revision_not_commit'])}")
    for f in res["figures"]:
        if f["text_problems"]:
            out.append(f"figure {f['figure']}: layout problems: {'; '.join(f['text_problems'])}")
    out += ["", overall_line(res["overall"], ev)]
    return "\n".join(out)


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P2"))
    p.add_argument("--jobs", type=int, nargs=4, required=True, metavar=("J1", "J2", "J3", "J4"),
                   help="Slurm job ids of J1 adamw, J2 soap, J3 muon, J4 klsoap")
    p.add_argument("--commit", required=True, help="full hash of main at submission")
    p.add_argument("--out", default=str(REPO / "experiments" / "exp01_pilot" / "results" / "p2_verdict.json"))
    p.add_argument("--fig-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out, fig_dir = Path(args.out), Path(args.fig_dir)
    if out.exists():
        p.error(f"{out} exists; an earlier verdict is never overwritten")
    existing = [str(fig_dir / f"{n}.{ext}") for n in FIGURES for ext in ("png", "csv")
                if (fig_dir / f"{n}.{ext}").exists()]
    if existing:
        p.error(f"figure files exist, never overwritten: {', '.join(existing)}")
    if not Path(args.in_dir).is_dir():
        p.error(f"--in-dir {args.in_dir} is not a directory")

    jobs = dict(zip(METHODS, args.jobs))
    inp = PC.Inputs(args.in_dir)
    log_rel = {m: f"slurm/{JOB_NAMES[m]}-{jobs[m]}.out" for m in METHODS}
    log_text = {m: inp.text(log_rel[m]) for m in METHODS}
    ctx = dict(commit=args.commit, jobs=jobs, log_rel=log_rel, log_text=log_text,
               log_exits={m: PC.read_j2_log(inp, log_rel[m]) for m in METHODS},
               final_pt_sizes=PC.read_final_pt_stat(inp), expected_points=expected_points())
    runs = [check_run(inp, m, n, b, tag, ctx) for m in METHODS for n, b, tag in job_runs(m)]
    k = check_k(inp, jobs)
    ev = evaluation(inp, log_text["adamw"])
    sacct = PC.read_sacct(inp)
    res = dict(script="experiments/exp01_pilot/p2_check.py", spec="specs/exp01/2-1_p2_jobs_and_check.md",
               checked_at=T.iso_time(time.time()), commit=args.commit, jobs=jobs,
               expected_point_evaluations=ctx["expected_points"], runs=runs, k_check=k, evaluation=ev,
               su=su_table(sacct, jobs, runs))
    res["protocol_revision_not_commit"] = [r["run_id"] for r in runs
                                           if r["criteria"][0]["value"]["protocol_revision"] != args.commit]
    res["overall"] = overall(runs, k)
    res["overall"]["evaluation_measurement"] = ev["status"]
    res["overall"]["line"] = overall_line(res["overall"], ev)
    res["figures"] = write_figures(res, dict(jobs=jobs, commit=args.commit), fig_dir)
    res["inputs"] = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=inp.sha256)

    found = []
    clean = T.finite_or_null(res, "", found)  # strict JSON, as the ledger (spec 0-4 sec. 3.2.6)
    clean["nonfinite_fields"] = found
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    print(report(res))
    print(f"verdict written to {out}")
    return EXIT[res["overall"]["verdict"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict: keep the exit codes 0-2 and 4 for verdicts
        traceback.print_exc()
        sys.exit(3)
