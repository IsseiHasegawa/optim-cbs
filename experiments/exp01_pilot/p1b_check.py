"""P1b analysis (spec 1-7 sec. 4): applies the definitions of the P1b pre-registration (README "P1b: setup") to the
ledgers, eval curves, checkpoints and W&B runs of the five P1b training jobs. It adds no definition or threshold.

Stage 1: per pair d = abs difference of final_val_loss_full_fp32 (primary); recorded: max abs training-loss difference
over the logged steps (W&B) and the largest per-tensor relative weight difference of the final weights; the B4
criterion (PASS / FAIL / ERROR); R(c) for c = B1 ... B5 and "strongly involved" at R(c) <= 0.1; the SOAP pairs
alongside.
Stage 2: at every saved step, per-tensor weight differences A vs B of every block matrix and their median, the
near-zero eigenvalue fraction of GG per basis side (runs A and B) and the basis overlap (stage-0 functions); the
training-loss difference at every step (W&B); s_sep, s_zero, growth rates and the classification.
A run that failed or is missing makes every quantity that needs it null with the reason; it never counts as
supporting or contradicting. Rows of W&B histories without train/loss are dropped and listed (spec 1-4 sec. 5a-4).

Outputs in --out-dir: p1b_check.json, and per figure a PNG and a CSV (rules of spec 1-4 sec. 3.1). Exit code 1 if a
figure has overlapping or clipped text, 0 otherwise.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)
import p1b_stage0_state as S0  # noqa: E402  (stage-0 definitions, spec 1-6)
from check_correctness import per_tensor_diff  # noqa: E402
from p1_check import read_wandb  # noqa: E402

REPO = PC.REPO
PROJECT = Path(os.environ.get("PROJECT", "."))
METHODS = ("soap", "klsoap")
CONDITIONS = ("B0", "B1", "B2", "B3", "B4", "B5")
# Stage-1 jobs in order (spec 1-7 sec. 3.1): method, conditions, pairs per condition.
S1_JOBS = (("klsoap", ("B0", "B1"), 3), ("klsoap", ("B2", "B3"), 3), ("klsoap", ("B4", "B5"), 3),
           ("soap", CONDITIONS, 1))
S1_GROUP, S2_GROUP = "exp01-pilot-P1b-s1-r1", "exp01-pilot-P1b-s2-r1"
S1_STEPS = S2_STEPS = 100
SAVE_EVERY = 5
# README "P1b: setup".
R_STRONG = 0.1
SEP_LEVEL = 0.01
GROWTH_FACTOR = 2
TINY_REL = S0.TINY_REL  # an eigenvalue is near zero at <= 1e-12 x max (stage 0)
BLOCK_MATRIX = re.compile(r"blocks\.\d+\.[^.]+\.weight")  # with ndim 2: qkv, proj, w1, w3, w2
STYLE = {m: PF.METHOD_STYLE[m] for m in METHODS}
NAME = {"soap": "SOAP", "klsoap": "KL-SOAP"}
LOG_LINE = PC.LOG_LINE
FIGURES = ("p1b_s1_d_by_condition", "p1b_s2_weight_diff", "p1b_s2_near_zero", "p1b_s2_train_loss_diff")


def run_id(group, method, job, tag):
    return f"{group}_{method}_B16_ot1_s101_j{job}_{tag}"


def saved_steps():
    return tuple(range(SAVE_EVERY, S2_STEPS + 1, SAVE_EVERY))


class Files:
    """Every input file is read through here, so that the output lists each one with its sha256 (null if missing)."""

    def __init__(self):
        self.sha256 = {}

    def read(self, path):
        path = Path(path)
        if not path.is_file():
            self.sha256.setdefault(str(path), None)
            return None
        data = path.read_bytes()
        self.sha256[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    def json(self, path):
        data = self.read(path)
        return None if data is None else json.loads(data)

    def text(self, path):
        data = self.read(path)
        return None if data is None else data.decode(errors="replace")

    def run_state(self, path):
        """Stage-0 load_run on the bytes already read (one read per checkpoint); kl_opt.py's banner is not printed."""
        data = self.read(path)
        if data is None:
            return None
        with redirect_stdout(io.StringIO()):
            return S0.load_run(io.BytesIO(data))

    def model(self, path):
        data = self.read(path)
        return None if data is None else torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)["model"]


# ----------------------------------------------------------------------------- runs

def slurm_log_reason(files, log_dir, job, tag, method):
    """The run's line 'run <n> <tag> <method> exit <code>' and the last error line before it, from the job's log."""
    logs = sorted(Path(log_dir).glob(f"*-{job}.out"))
    if len(logs) != 1:
        return f"{len(logs)} Slurm logs *-{job}.out in {log_dir}"
    lines = files.text(logs[0]).splitlines()
    start = 0
    for i, line in enumerate(lines):
        m = LOG_LINE.fullmatch(line.strip())
        if not m:
            continue
        if m[2] == tag and m[3] == method:
            errors = [x.strip() for x in lines[start:i] if re.search(r"(Error|Exception)\b", x)]
            return f"{logs[0].name}: exit {m[4]}" + (f"; last error line: {errors[-1]}" if errors else "")
        start = i + 1
    return f"{logs[0].name}: no line 'run ... {tag} {method} exit <code>'"


def run_status(files, args, job, method, tag, rid, steps):
    """(ledger record or None, None if the run is usable else the reason)."""
    rec = files.json(Path(args.ledger_dir) / f"{rid}.json")
    if rec is not None:
        tp = rec.get("throughput") or {}
        if rec.get("status") == "complete" and tp.get("steps_done") == steps:
            return rec, None
        why = (f"status {rec.get('status')}, steps_done {tp.get('steps_done')}, failure_reason "
               f"{rec.get('failure_reason')!r}")
    else:
        why = "ledger missing"
    return rec, f"{rid}: {why}; {slurm_log_reason(files, args.log_dir, job, tag, method)}"


def history(wandb, rid):
    """({step: train/loss} of the run's one W&B run without the rows that carry no train/loss, dropped steps), or
    (None, reason)."""
    if wandb is None:
        return None, "not checked: --no-wandb"
    found = wandb.get(rid, [])
    if len(found) != 1:
        return None, f"{len(found)} W&B runs named {rid}"
    h = found[0]
    return {s: v for s, v in sorted(h.items()) if v is not None}, sorted(s for s, v in h.items() if v is None)


def loss_diffs(wandb, rids):
    """{step: abs training-loss difference} of two runs over their common logged steps, or (None, reason)."""
    (h1, d1), (h2, d2) = (history(wandb, r) for r in rids)
    if h1 is None or h2 is None:
        return None, d1 if h1 is None else d2
    if list(h1) != list(h2) or not h1:
        return None, f"logged steps differ: {list(h1)} and {list(h2)}"
    return {s: abs(h1[s] - h2[s]) for s in h1}, dict(zip(rids, (d1, d2)))


def max_weight_diff(files, ckpt_dir, rids):
    """check_correctness.per_tensor_diff over every model tensor of the two final.pt (the first run as reference)."""
    models = [files.model(Path(ckpt_dir) / r / "final.pt") for r in rids]
    if any(m is None for m in models):
        return None, None, "final.pt missing"
    d, name = per_tensor_diff([("model." + k, v) for k, v in models[0].items()],
                              [("model." + k, v) for k, v in models[1].items()])
    return d, name, None


# ----------------------------------------------------------------------------- stage 1

def median_or_null(values):
    return None if not values or any(v is None for v in values) else float(np.median(values))


def stage1_pairs(files, args, wandb):
    pairs = []
    for (method, conds, n), job in zip(S1_JOBS, args.s1_jobs):
        for cond in conds:
            for p in range(1, n + 1):
                tags = [f"{cond}p{p}r{r}" for r in (1, 2)]
                rids = [run_id(S1_GROUP, method, job, t) for t in tags]
                status = [run_status(files, args, job, method, t, r, S1_STEPS) for t, r in zip(tags, rids)]
                pair = dict(method=method, condition=cond, pair=p, job=job, run_ids=rids,
                            protocol_revision=[(rec or {}).get("protocol_revision") for rec, _ in status])
                failed = [why for _, why in status if why]
                if failed:
                    pair.update(d=None, weight_max_rel_diff=None, weight_tensor=None, train_loss_max_abs_diff=None,
                                failed=failed, note="; ".join(failed))
                    pairs.append(pair)
                    continue
                full = [rec.get("final_val_loss_full_fp32") for rec, _ in status]
                pair["d"] = None if None in full else abs(full[0] - full[1])
                pair["d_note"] = None if None not in full else f"final_val_loss_full_fp32 null: {full}"
                pair["weight_max_rel_diff"], pair["weight_tensor"], pair["weight_note"] = max_weight_diff(
                    files, args.ckpt_dir, rids)
                diffs, dropped = loss_diffs(wandb, rids)
                pair["train_loss_max_abs_diff"] = max(diffs.values()) if diffs else None
                pair["train_loss_note"] = dropped if diffs is None else None
                pair["wandb_steps_without_train_loss"] = dropped if diffs else None
                pairs.append(pair)
    return pairs


def b4_criterion(pairs):
    """README: both methods' B4 pairs bit-identical (d = 0 and per-tensor weight difference 0). Per pair PASS / FAIL /
    ERROR (a failed or missing run, or a value that could not be computed); overall FAIL if any pair failed, else ERROR
    if any pair has an error, else PASS."""
    rows = []
    for p in (p for p in pairs if p["condition"] == "B4"):
        if p.get("failed"):
            verdict, note = "ERROR", p["note"]
        elif p["d"] is None or p["weight_max_rel_diff"] is None:
            verdict, note = "ERROR", p.get("d_note") or p.get("weight_note")
        elif p["d"] == 0 and p["weight_max_rel_diff"] == 0:
            verdict, note = "PASS", None
        else:
            verdict, note = "FAIL", f"d {p['d']!r}, largest weight difference {p['weight_max_rel_diff']!r} " \
                                    f"({p['weight_tensor']})"
        rows.append(dict(method=p["method"], pair=p["pair"], verdict=verdict, note=note))
    verdicts = {r["verdict"] for r in rows}
    overall = "FAIL" if "FAIL" in verdicts else "ERROR" if "ERROR" in verdicts or not rows else "PASS"
    return dict(verdict=overall, pairs=rows)


def ratios(pairs):
    """R(c) = median d of the three KL-SOAP pairs under c / median d of the three KL-SOAP pairs under B0."""
    d = {c: [p["d"] for p in pairs if p["method"] == "klsoap" and p["condition"] == c] for c in CONDITIONS}
    base = median_or_null(d["B0"])
    out = {}
    for c in CONDITIONS[1:]:
        med = median_or_null(d[c])
        if base is None or med is None:
            out[c] = dict(R=None, median_d=med, median_d_B0=base,
                          note="a d of B0 or of this condition is null (failed or missing run)")
        elif base == 0:
            out[c] = dict(R=None, median_d=med, median_d_B0=base, note="median d of B0 is 0")
        else:
            r = med / base
            out[c] = dict(R=r, median_d=med, median_d_B0=base,
                          classification="condition strongly involved" if r <= R_STRONG else "not strongly involved")
    values = [v["R"] for v in out.values()]
    if None in values:
        overall = dict(none_strongly_involved=None, note="an R(c) is null")
    else:
        none = all(v > R_STRONG for v in values)
        overall = dict(none_strongly_involved=none,
                       note="intrinsic amplification by KL-SOAP remains as the explanation (to be tested by stage 2)"
                       if none else None)
    soap = {c: next((p["d"] for p in pairs if p["method"] == "soap" and p["condition"] == c), None)
            for c in CONDITIONS}
    return dict(by_condition=out, overall=overall, soap_d_alongside=soap)


# ----------------------------------------------------------------------------- stage 2

def first_step(values, test):
    """{status, step}: the first saved step whose value passes test; null if a value before it is null."""
    for s, v in values:
        if v is None:
            return dict(status="null", step=None, note=f"value null at step {s}")
        if test(v):
            return dict(status="reached", step=s)
    return dict(status="not reached", step=None)


def growth_rate(values, s_sep):
    """Least-squares slope of ln(value) against step over the saved steps up to and including s_sep (all saved steps
    if s_sep is not reached)."""
    if s_sep["status"] == "null":
        return dict(value=None, note="s_sep null")
    window = [(s, v) for s, v in values if s_sep["status"] == "not reached" or s <= s_sep["step"]]
    if any(v is None or v <= 0 for _, v in window):
        return dict(value=None, note="a value in the window is null or <= 0 (no logarithm)")
    if len(window) < 2:
        return dict(value=None, note=f"{len(window)} saved step(s) in the window; a slope needs 2")
    x, y = np.array([s for s, _ in window], dtype=float), np.log([v for _, v in window])
    return dict(value=float(np.polyfit(x, y, 1)[0]), steps=[s for s, _ in window], log="natural")


def step_quantities(a, b):
    """Weight differences of the block matrices, near-zero fractions and overlaps of every basis side at one step."""
    blocks = [n for n, shape in a["names"] if BLOCK_MATRIX.fullmatch(n) and len(shape) == 2]
    diffs = {n: per_tensor_diff([("model." + n, a["model"][n])], [("model." + n, b["model"][n])])[0] for n in blocks}
    sides = []
    for n, _ in a["names"]:
        for i in S0.sides(a["state"][n]):
            sides.append(dict(parameter=n, block=n in diffs, side=i,
                              frac_tiny={t: S0.eigen_spacing(r["state"][n][f"GG[{i}]"])["frac_tiny"]
                                         for t, r in (("A", a), ("B", b))},
                              overlap=S0.basis_overlap(a["state"][n][f"Q[{i}]"], b["state"][n][f"Q[{i}]"])))
    return dict(weight_diff=diffs, median_weight_diff=float(np.median(list(diffs.values()))), sides=sides)


def stage2_method(files, args, wandb, method):
    rids = {t: run_id(S2_GROUP, method, args.s2_job, t) for t in ("A", "B")}
    status = {t: run_status(files, args, args.s2_job, method, t, r, S2_STEPS) for t, r in rids.items()}
    out = dict(run_ids=rids, protocol_revision={t: (rec or {}).get("protocol_revision") for t, (rec, _) in
                                                status.items()})
    failed = [why for _, why in status.values() if why]
    if failed:
        out.update(steps=None, s_sep=dict(status="null", step=None, note="; ".join(failed)),
                   s_zero=dict(status="null", step=None, note="; ".join(failed)),
                   growth_rate=dict(value=None, note="; ".join(failed)), matrix_growth=None,
                   train_loss_diff=None, failed=failed)
        return out
    steps = []
    for s in saved_steps():
        name = f"step_{s:07d}.pt" if s < S2_STEPS else "final.pt"
        runs = {t: files.run_state(Path(args.ckpt_dir) / r / name) for t, r in rids.items()}
        if any(r is None for r in runs.values()) or any(r["step"] != s for r in runs.values()):
            steps.append(dict(step=s, median_weight_diff=None, weight_diff=None, sides=None,
                              note=f"{name} missing or not at step {s}"))
            continue
        steps.append(dict(step=s, **step_quantities(runs["A"], runs["B"])))
    out["steps"] = steps
    out.update(derive(steps))
    diffs, dropped = loss_diffs(wandb, [rids["A"], rids["B"]])
    out["train_loss_diff"] = diffs and {str(k): v for k, v in diffs.items()}
    out["train_loss_note"] = dropped if diffs is None else None
    out["wandb_steps_without_train_loss"] = dropped if diffs else None
    return out


def derive(steps):
    """s_sep, s_zero, the growth rates of the method and of every block matrix, and the block matrices with a near-zero
    side at s_sep, from the per-step quantities (README "P1b: setup" and its stage-2 clarifications Q3, Q4)."""
    medians = [(x["step"], x["median_weight_diff"]) for x in steps]
    s_sep = first_step(medians, lambda v: v >= SEP_LEVEL)
    # Q4: a near-zero eigenvalue on a block basis side of run A (run B, the embedding and SOAP do not count).
    near = [(x["step"], None if x["sides"] is None else any(sd["frac_tiny"]["A"] > 0 for sd in x["sides"]
                                                            if sd["block"]))
            for x in steps]
    blocks = next((list(x["weight_diff"]) for x in steps if x["weight_diff"]), [])
    # Q3 (ii): one matrix's growth rate over the same saved steps as the method's.
    matrix_growth = {n: growth_rate([(x["step"], x["weight_diff"] and x["weight_diff"][n]) for x in steps],
                                    s_sep)["value"] for n in blocks}
    at_sep = next((x for x in steps if x["step"] == s_sep["step"]), None)
    near_at_sep = None if at_sep is None or at_sep["sides"] is None else {
        t: sorted({sd["parameter"] for sd in at_sep["sides"] if sd["block"] and sd["frac_tiny"][t] > 0})
        for t in ("A", "B")}
    return dict(s_sep=s_sep, s_zero=first_step(near, lambda v: v), growth_rate=growth_rate(medians, s_sep),
                matrix_growth=matrix_growth, near_zero_at_s_sep=near_at_sep)


def condition_3(kl):
    """Q3: within KL-SOAP, the median growth rate of the block matrices with a near-zero side at s_sep (run A) against
    that of the others. (holds, note); holds is None when (3) cannot be checked."""
    near = set((kl["near_zero_at_s_sep"] or {}).get("A", []))
    growth = kl["matrix_growth"] or {}
    groups = {k: [growth[n] for n in growth if (n in near) == (k == "near_zero")] for k in ("near_zero", "none")}
    out = dict(n_near_zero=len(groups["near_zero"]), n_none=len(groups["none"]))
    if not groups["near_zero"] or not groups["none"]:
        return None, dict(out, note="a group of block matrices is empty")
    if any(g is None for v in groups.values() for g in v):
        return None, dict(out, note="a block matrix has no growth rate (a difference <= 0 in the window)")
    med = {k: float(np.median(v)) for k, v in groups.items()}
    return med["near_zero"] > med["none"], dict(out, median_growth_near_zero=med["near_zero"],
                                                median_growth_none=med["none"])


def classify(kl, soap):
    """README stage-2 classification with its clarifications Q1-Q4 (2026-10-13). Null only when a quantity it needs
    is null (a failed or missing run, or no slope); never counted as supporting or contradicting."""
    gk, gs = kl["growth_rate"]["value"], soap["growth_rate"]["value"]
    sep, zero = kl["s_sep"], kl["s_zero"]
    c1 = None if gk is None or gs is None else gk >= GROWTH_FACTOR * gs
    base = dict(kl_growth_rate=gk, soap_growth_rate=gs, kl_s_sep=sep, kl_s_zero=zero, condition_1=c1)
    failed = (kl.get("failed") or []) + (soap.get("failed") or [])
    if failed:  # spec 1-7 T4: a missing or failed run never gives a classification, "other finding" included
        return dict(base, classification=None, note="a stage-2 run failed or is missing: " + "; ".join(failed))
    if zero["status"] == "null":
        return dict(base, classification=None, note="s_zero null: " + zero.get("note", ""))
    if zero["status"] == "not reached":  # Q1, Q4: (1) is reported next to it
        return dict(base, classification="other finding",
                    note="no near-zero eigenvalue on a KL-SOAP run-A block basis side at any saved step")
    if c1 is None or sep["status"] == "null":
        return dict(base, classification=None, note="a growth rate or s_sep is null")
    if sep["status"] == "not reached":  # Q2: (2) and (3) cannot be checked, no extrapolation beyond step 100
        return dict(base, classification="undecided" if c1 else "contradicts the hypothesis",
                    note="s_sep not reached; " + ("(1) holds" if c1 else "(1) fails"))
    c2 = zero["step"] <= sep["step"]
    base["condition_2"] = c2
    if not c1 or not c2:
        why = [w for w, bad in (("(1) fails", not c1), ("for KL-SOAP s_sep < s_zero", not c2)) if bad]
        return dict(base, classification="contradicts the hypothesis", note="; ".join(why))
    c3, detail = condition_3(kl)
    base.update(condition_3=c3, condition_3_detail=detail)
    if c3 is None and detail["note"].startswith("a group"):  # Q3 (iii)
        return dict(base, classification="undecided", note="(1) and (2) hold; (3) cannot be checked: " +
                    detail["note"])
    if c3 is None:
        return dict(base, classification=None, note="(1) and (2) hold; (3): " + detail["note"])
    return dict(base, classification="supports the hypothesis" if c3 else "undecided",
                note="(1), (2) and (3) hold" if c3 else "(1) and (2) hold; (3) does not")


# ----------------------------------------------------------------------------- figures

def source_line(fig, meta, source):
    jobs = "/".join(map(str, meta["s1_jobs"]))
    fig.text(0.01, 0.08 / fig.get_figheight(), f"exp01 P1b, stage-1 jobs {jobs}, stage-2 job {meta['s2_job']}, "
             f"commit {meta['commit'][:7]}, {source}", fontsize=8, color=PF.MUTED, ha="left", va="bottom")


def finish(fig, title, subtitle, meta, source):
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=PF.INK)
    source_line(fig, meta, source)


def not_shown(ax, n, total, what):
    if n:
        ax.text(0.99, 0.02, f"{n} of {total} {what} not shown (0 or null on a log scale; see the CSV)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=PF.MUTED)


def fig_d(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    pairs, rows, hidden = res["stage1"]["pairs"], [], 0
    series = [("klsoap", p, f"KL-SOAP pair {p}", marker) for p, marker in zip((1, 2, 3), ("D", "^", "v"))]
    series.append(("soap", 1, "SOAP pair", "s"))
    for k, (method, p, label, marker) in enumerate(series):
        pts = [(CONDITIONS.index(x["condition"]), x["d"]) for x in pairs if x["method"] == method and x["pair"] == p]
        shown = [(c, d) for c, d in pts if d is not None and d > 0]
        hidden += len(pts) - len(shown)
        ax.plot([c + (k - 1.5) * 0.1 for c, _ in shown], [d for _, d in shown], linestyle="none", marker=marker,
                markersize=PF.MS, color=STYLE[method]["color"], label=label)
        rows += [[method, x["condition"], x["pair"], x["d"], x["run_ids"][0], x["run_ids"][1]]
                 for x in pairs if x["method"] == method and x["pair"] == p]
    ax.set_yscale("log")
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS)
    ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)
    not_shown(ax, hidden, len(pairs), "pairs")
    PF.style(ax, "d per pair and condition", "condition (one change from the P1 J2 setting)",
             "d = |final full-dev fp32 loss r1 - r2|\n(nats/token, log scale)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish(fig, "P1b stage 1: run-to-run difference by condition",
           "B0 none, B1 --no-compile, B2 TORCH_COMPILE_DISABLE=1, B3 fp32, B4 --deterministic, B5 lr 1e-3", meta,
           "ledger final_val_loss_full_fp32")
    return fig, ["method", "condition", "pair", "d", "run_id_r1", "run_id_r2"], rows


def method_steps(res, m):
    return res["stage2"]["methods"][m].get("steps") or []


def fig_weight(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows, hidden, total = [], 0, 0
    for m in METHODS:
        pts = [(x["step"], x["median_weight_diff"]) for x in method_steps(res, m)]
        shown = [(s, v) for s, v in pts if v is not None and v > 0]
        hidden, total = hidden + len(pts) - len(shown), total + len(pts)
        ax.plot([s for s, _ in shown], [v for _, v in shown], linewidth=PF.LW, markersize=PF.MS,
                label=NAME[m], **STYLE[m])
        sep = res["stage2"]["methods"][m]["s_sep"]
        if sep["status"] == "reached":
            ax.axvline(sep["step"], color=STYLE[m]["color"], linestyle="--", linewidth=1.2,
                       label=f"s_sep {NAME[m]} = {sep['step']}")
        rows += [[m, s, v] for s, v in pts]
    ax.axhline(SEP_LEVEL, color=PF.MUTED, linestyle=":", linewidth=1.2, label=f"s_sep level {SEP_LEVEL:g}")
    ax.set_yscale("log")
    not_shown(ax, hidden, total, "points")
    PF.style(ax, "median over the block matrices, A vs B", PF.STEP,
             "median per-tensor relative weight\ndifference A vs B (dimensionless, log scale)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish(fig, "P1b stage 2: growth of the weight difference (A: micro-batch 16, B: micro-batch 8)",
           "FP32, deterministic, no compile; saved steps", meta, "checkpoints step_*.pt, final.pt")
    return fig, ["method", "step", "median_rel_weight_diff"], rows


def fig_near_zero(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows, series = [], collections.defaultdict(list)
    for x in method_steps(res, "klsoap"):
        for sd in x["sides"] or []:
            if sd["block"]:
                series[(sd["parameter"], sd["side"])].append((x["step"], sd["frac_tiny"]["A"]))
                rows.append(["klsoap", "A", x["step"], sd["parameter"], sd["side"], sd["frac_tiny"]["A"]])
    for k, ((name, side), pts) in enumerate(series.items()):
        ax.plot([s for s, _ in pts], [v for _, v in pts], color=STYLE["klsoap"]["color"], linewidth=1, alpha=0.6,
                label=f"one line per block basis side ({len(series)})" if k == 0 else None)
    zero = res["stage2"]["methods"]["klsoap"]["s_zero"]
    if zero["status"] == "reached":
        ax.axvline(zero["step"], color=PF.INK, linestyle="--", linewidth=1.2, label=f"s_zero = {zero['step']}")
    PF.style(ax, "KL-SOAP, run A, every block basis side", PF.STEP,
             f"fraction of eigenvalues of GG\n<= {TINY_REL:g} x max (dimensionless)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish(fig, "P1b stage 2: near-zero eigenvalues of the KL factors",
           f"s_zero: first saved step with a non-zero fraction on any block side of run A ({zero['status']})", meta,
           "checkpoints step_*.pt, final.pt, optimizer state GG")
    return fig, ["method", "run", "step", "parameter", "side", "frac_eigenvalues_le_1e-12_max"], rows


def fig_loss(res, meta):
    fig, (ax,) = PF.new_figure(9, 5.6)
    rows, hidden, total = [], 0, 0
    for m in METHODS:
        diffs = res["stage2"]["methods"][m].get("train_loss_diff") or {}
        pts = [(int(s), v) for s, v in diffs.items()]
        shown = [(s, v) for s, v in pts if v > 0]
        hidden, total = hidden + len(pts) - len(shown), total + len(pts)
        ax.plot([s for s, _ in shown], [v for _, v in shown], linewidth=PF.LW, markersize=PF.MS, markevery=10,
                label=NAME[m], **STYLE[m])
        rows += [[m, s, v] for s, v in pts]
    ax.set_yscale("log")
    not_shown(ax, hidden, total, "points")
    PF.style(ax, "A vs B, every step", PF.STEP, "|training loss A - B|\n(cross-entropy, nats/token; log scale)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish(fig, "P1b stage 2: training-loss difference", "W&B train/loss (--log-every 1)", meta,
           f"W&B train/loss, group {S2_GROUP}")
    return fig, ["method", "step", "abs_train_loss_diff"], rows


def make_figures(res, meta):
    """{name: (figure, CSV header, CSV rows)}; the training-loss figure needs W&B."""
    makers = dict(zip(FIGURES, (fig_d, fig_weight, fig_near_zero, fig_loss)))
    if not meta["wandb"]:
        makers.pop("p1b_s2_train_loss_diff")
    return {name: maker(res, meta) for name, maker in makers.items()}


# ----------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--s1-jobs", type=int, nargs=4, required=True, help="stage-1 job ids, jobs 1 to 4 in order")
    p.add_argument("--s2-job", type=int, required=True, help="stage-2 job id")
    p.add_argument("--commit", required=True, help="full hash of the commit the P1b runs executed")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-wandb", action="store_true", help="skip the W&B parts; reported as not checked")
    p.add_argument("--ledger-dir", default=str(PROJECT / "ledger" / "runs"))
    p.add_argument("--ckpt-dir", default=str(PROJECT / "checkpoints"))
    p.add_argument("--log-dir", default=str(REPO / "logs"), help="the Slurm logs <job name>-<job id>.out")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out = Path(args.out_dir)
    if out.exists():
        p.error(f"{out} exists; an earlier analysis is never overwritten")
    files = Files()
    wandb1 = None if args.no_wandb else read_wandb(PC.ENTITY, PC.PROJECT, S1_GROUP)
    wandb2 = None if args.no_wandb else read_wandb(PC.ENTITY, PC.PROJECT, S2_GROUP)

    pairs = stage1_pairs(files, args, wandb1)
    stage1 = dict(pairs=pairs, b4=b4_criterion(pairs), **ratios(pairs))
    methods = {m: stage2_method(files, args, wandb2, m) for m in METHODS}
    stage2 = dict(methods=methods, classification=classify(methods["klsoap"], methods["soap"]))
    revisions = [r for x in pairs for r in x["protocol_revision"]] + [
        r for m in methods.values() for r in m["protocol_revision"].values()]
    mismatch = sorted({str(r) for r in revisions if r is not None and r != args.commit})
    res = dict(script="experiments/exp01_pilot/p1b_check.py", spec="specs/exp01/1-7_p1b_jobs_and_check.md",
               commit=args.commit, s1_jobs=args.s1_jobs, s2_job=args.s2_job, wandb=not args.no_wandb,
               protocol_revision_not_commit=mismatch, stage1=stage1, stage2=stage2)

    out.mkdir(parents=True)
    meta = dict(s1_jobs=args.s1_jobs, s2_job=args.s2_job, commit=args.commit, wandb=not args.no_wandb)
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
    res["figures"] = report
    res["inputs"] = files.sha256
    found = []
    clean = PC.T.finite_or_null(res, "", found)  # strict JSON, as the ledger
    clean["nonfinite_fields"] = found
    (out / "p1b_check.json").write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")

    print(f"stage 1: B4 criterion {stage1['b4']['verdict']}; " + "; ".join(
        f"{r['method']} pair {r['pair']} {r['verdict']}" + (f" ({r['note']})" if r["note"] else "")
        for r in stage1["b4"]["pairs"]))
    for c, v in stage1["by_condition"].items():
        print(f"  R({c}) = {v['R']}: {v.get('classification') or v.get('note')}")
    print(f"  overall: {stage1['overall']}")
    for m, v in methods.items():
        print(f"stage 2 {m}: s_sep {v['s_sep']}, s_zero {v['s_zero']}, growth rate {v['growth_rate'].get('value')}")
    print(f"  classification: {stage2['classification']['classification']} ({stage2['classification']['note']})")
    if mismatch:
        print(f"protocol_revision differs from --commit in: {mismatch}")
    for r in report:
        print(f"{r['figure']}: {r['rows']} CSV rows; text layout: "
              + ("OK" if not r["text_problems"] else "; ".join(r["text_problems"])))
    if args.no_wandb:
        print("p1b_s2_train_loss_diff: not made (--no-wandb)")
    layout_ok = all(not r["text_problems"] for r in report)
    print(f"p1b_check: {'OK' if layout_ok else 'ERROR (text layout)'}; written to {out}")
    return 0 if layout_ok else 1


if __name__ == "__main__":
    sys.exit(main())
