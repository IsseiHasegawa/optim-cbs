"""exp07 TODO6's analysis after the runs (todo/todo6.md "比べ方と判定"; design v3.1 sec. 4 and 6; the part 18 request of
2026-12-27, sec. 4): the arms' values, M1, M2, M4 and M3, the descriptions, the figures and the captions' draft.

    python -u todo6_analysis.py analyze --root <MyDrive/optim-cbs/exp07> --gate <gate folder> --runs <runs.json>
                                        --out <new folder>

reads todo5's outputs again (todo6_inputs, with the fixed line-3 runs' val records for the main figure), checks them
against gate.json's inputs, stops when gate.json's action is do_not_run, reads the runs' summary (format
exp07-todo6-runs-1, made by part 19's tool from the run records) and writes figC_results.json, figC_main.png/.pdf,
figC_appendix_plane.png/.pdf, figC_appendix_batches.png/.pdf, figC_captions.md and manifest.json. The screen shows the
status and the files' names and SHA-256 only. No GPU is used.

The runs' summary (check_runs checks it):
  gpu_kind ("a100" or "h100"), gpu_names (strings), stopped_at_cap (bool), runs: one row per finished run
  (a trial stopped by an exception is not a row), each with
  name (l3_adapt_s<seed> or l3_ramp_s<seed>), arm ("adapt" or "ramp"), seed (>= 1),
  status (reached, unreached [not below the target by 8e8 tokens], diverged [before the target], estimate_failed,
  stopped_at_cap), config (ewa_taus, ewa_radius, warmup_steps, stop_versions), selected_version (null for seed 1, seed
  1's version of the arm for seed >= 2), val_rows (train_exp07's val.jsonl rows: step, tokens [cumulative], kinds,
  versions), batches (from_step, to_step [inclusive; step t is the t-th update, a val at step s comes after s updates],
  batch), decisions (j, step, tokens, values [todo5_figb.point_values' form; null for the ramp], batch_before,
  batch_after, x, m, marks, estimate_seconds, steps_since_switch), train_time_s, estimate_seconds_total.
"""
import argparse
import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


IN = _load("todo6_inputs", "exp07_todo6_inputs")
RU = _load("todo6_rules", "exp07_todo6_rules")
T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False

StopAndAsk = IN.StopAndAsk
INF = math.inf
NAN = math.nan

RUNS_FORMAT = "exp07-todo6-runs-1"
RESULTS_FORMAT = "exp07-todo6-results-1"
GPU_KINDS = ("a100", "h100")
STATUSES = ("reached", "unreached", "diverged", "estimate_failed", "stopped_at_cap")
NOT_RUN_AFTER = ("unreached", "diverged", "estimate_failed")  # a seed-1 end that stops the rest of the arm
RUN_NAME = re.compile(r"l3_(adapt|ramp)_s([1-9][0-9]*)")
RUN_KEYS = ("name", "arm", "seed", "status", "config", "selected_version", "val_rows", "batches", "decisions",
            "train_time_s", "estimate_seconds_total")
CONFIG_KEYS = ("ewa_taus", "ewa_radius", "warmup_steps", "stop_versions")
DECISION_KEYS = ("j", "step", "tokens", "values", "batch_before", "batch_after", "x", "m", "marks",
                 "estimate_seconds", "steps_since_switch")
VALUE_NAMES = ("main_A_U", "ceiling", "main_A_L", "B_U", "naganuma_U")
TIME_A, TIME_B = 0.056, 0.116  # stage 1's seconds per step: t(B) = 0.056 + 0.116 B / 65,536
OVERLAP_TOKENS = 100_000_000
FILES = ("figC_results.json", "figC_main.png", "figC_main.pdf", "figC_appendix_plane.png",
         "figC_appendix_plane.pdf", "figC_appendix_batches.png", "figC_appendix_batches.pdf", "figC_captions.md")

M1_WORDS = ("少ないstep", "多いstep", "区別できない")
M2_WORDS = ("frontierより良い", "非劣性（frontierから10%以内）", "frontierより10%を超えて悪い", "判定できない（区間が広い）")
M4_WORDS = ("推定量で決めた増やし方は、単純な増加より良かった", "単純な増加に10%を超えて劣らなかった",
            "単純な増加より10%を超えて悪かった", "判定できない")
M2_EN = {M2_WORDS[0]: "better than the frontier", M2_WORDS[1]: "non-inferior (within 10% of the frontier)",
         M2_WORDS[2]: "more than 10% worse than the frontier", M2_WORDS[3]: "undetermined (the interval is wide)"}
M4_EN = {M4_WORDS[0]: "better than the ramp", M4_WORDS[1]: "not more than 10% worse than the ramp",
         M4_WORDS[2]: "more than 10% worse than the ramp", M4_WORDS[3]: "undetermined"}
M1_EN = {M1_WORDS[0]: "fewer steps", M1_WORDS[1]: "more steps", M1_WORDS[2]: "indistinguishable"}
NOTE_B_UNTESTED = "主張(b)は試していない"
NOTE_ROWS23 = "主張(a)のA2（frontierから10%以内）と主張(b)は試していない"
NOTE_S1_BIAS = "S2がないのでS1との比：固定の側に有利な向きの偏り"
NOTE_SUB_BIAS = "固定の側が有利に偏る向き（rが上に出る）"
NOTE_JUMP = "跳ぶ大きさの効果で、時間の変化の効果ではない"
NOTE_SATURATED = "推定量が飽和した決定を含む"
DOMINANCE = "測った固定バッチ65,536の点より、stepもtokenも少ない（支配）"


# ----------------------------------------------------------------------------- sec. 4.2: the runs' summary

def _bad(what):
    raise StopAndAsk(f"the runs' summary: {what}")


def _num_ok(x):
    return IN.is_num(x) and math.isfinite(x)


def check_runs(doc):
    """The summary's shape; returns gpu_kind, gpu_names, stopped_at_cap and runs {(arm, seed): run} with the decision
    values as numbers."""
    if not isinstance(doc, dict) or doc.get("format") != RUNS_FORMAT:
        _bad(f"format is not {RUNS_FORMAT}")
    if doc.get("gpu_kind") not in GPU_KINDS:
        _bad("gpu_kind is not a100 or h100")
    names = doc.get("gpu_names")
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        _bad("gpu_names is not a list of strings")
    if not isinstance(doc.get("stopped_at_cap"), bool):
        _bad("stopped_at_cap is not a bool")
    rows = doc.get("runs")
    if not isinstance(rows, list):
        _bad("runs is not a list")
    runs = {}
    for r in rows:
        if not isinstance(r, dict) or any(k not in r for k in RUN_KEYS):
            _bad("a run row lacks one of " + ", ".join(RUN_KEYS))
        m = RUN_NAME.fullmatch(r["name"]) if isinstance(r["name"], str) else None
        if m is None:
            _bad("a run's name is not l3_adapt_s<seed> or l3_ramp_s<seed>")
        name = r["name"]
        if r["arm"] != m.group(1) or not IN.is_int(r["seed"]) or r["seed"] != int(m.group(2)):
            _bad(f"{name}: name, arm and seed disagree")
        key = (r["arm"], r["seed"])
        if key in runs:
            _bad(f"{name} appears twice")
        if r["status"] not in STATUSES:
            _bad(f"{name}: status is not one of " + ", ".join(STATUSES))
        cfg = r["config"]
        if not isinstance(cfg, dict) or any(k not in cfg for k in CONFIG_KEYS):
            _bad(f"{name}: config lacks one of " + ", ".join(CONFIG_KEYS))
        if not isinstance(cfg["ewa_taus"], list) or not IN.is_int(cfg["warmup_steps"]) or \
                not isinstance(cfg["ewa_radius"], list) or not isinstance(cfg["stop_versions"], list):
            _bad(f"{name}: config's types")
        sv = r["selected_version"]
        if (r["seed"] == 1 and sv is not None) or (r["seed"] > 1 and not isinstance(sv, str)):
            _bad(f"{name}: selected_version is null for seed 1 and a version for later seeds")
        if not isinstance(r["val_rows"], list) or not all(
                isinstance(v, dict) and IN.is_int(v.get("step")) and IN.is_int(v.get("tokens"))
                and isinstance(v.get("kinds"), list) and isinstance(v.get("versions"), dict) for v in r["val_rows"]):
            _bad(f"{name}: val_rows is not a list of rows with step, tokens, kinds and versions")
        if not isinstance(r["batches"], list) or not all(
                isinstance(b, dict) and all(IN.is_int(b.get(k)) for k in ("from_step", "to_step", "batch"))
                and 1 <= b["from_step"] <= b["to_step"] for b in r["batches"]):
            _bad(f"{name}: batches is not a list of from_step, to_step and batch")
        if not isinstance(r["decisions"], list):
            _bad(f"{name}: decisions is not a list")
        decs = []
        for d in r["decisions"]:
            if not isinstance(d, dict) or any(k not in d for k in DECISION_KEYS):
                _bad(f"{name}: a decision lacks one of " + ", ".join(DECISION_KEYS))
            vals = d["values"]
            if r["arm"] == "ramp" and vals is not None:
                _bad(f"{name}: a ramp decision has values")
            if r["arm"] == "adapt" and not isinstance(vals, dict):
                _bad(f"{name}: an adaptive decision has no values")
            nv = None
            if vals is not None:
                nv = {}
                for v in VALUE_NAMES:
                    if not isinstance(vals.get(v), dict) or "token" not in vals[v]:
                        _bad(f"{name}: a decision's values lack {v}/token")
                    try:
                        nv[v] = {"token": FB.fnum(vals[v]["token"])}
                    except ValueError:
                        _bad(f"{name}: a decision's {v}/token is not a number")
            decs.append(dict(d, values=nv))
        for k in ("train_time_s", "estimate_seconds_total"):
            if not _num_ok(r[k]):
                _bad(f"{name}: {k} is not a finite number")
        runs[key] = dict(r, decisions=decs)
    return dict(gpu_kind=doc["gpu_kind"], gpu_names=list(names), stopped_at_cap=doc["stopped_at_cap"], runs=runs)


def run_shape(runs, action, n, stopped_at_cap):
    """The request's sec. 4.3 "形の確かめ": every run gate.json's action and n call for is there, except those the
    rules left out (a seed 1 that did not reach) and, after a stop at the cap, the runs after the stop; no other run.
    Returns the c mode (adaptive only), the runs left out by the rules and n'."""
    order = []
    for s in range(1, n + 2):
        order.append(("adapt", s))
        if action == "run_both":
            order.append(("ramp", s))
    for key in runs:
        if key not in order:
            raise StopAndAsk(f"the runs' summary: l3_{key[0]}_s{key[1]} is not a run of gate.json's action and n")
    excluded = set()
    ad1, rp1 = runs.get(("adapt", 1)), runs.get(("ramp", 1))
    if ad1 is not None and ad1["status"] in NOT_RUN_AFTER:
        excluded |= {k for k in order if k != ("adapt", 1)}
    if rp1 is not None and rp1["status"] in NOT_RUN_AFTER:
        excluded |= {k for k in order if k[0] == "ramp" and k[1] > 1}
    for key in excluded:
        if key in runs:
            raise StopAndAsk(f"the runs' summary: l3_{key[0]}_s{key[1]} ran although the rules leave it out")
    expected = [k for k in order if k not in excluded]
    present = [k in runs for k in expected]
    if not stopped_at_cap:
        if not all(present):
            raise StopAndAsk("the runs' summary: a run of gate.json's action is missing and nothing explains it")
        if any(r["status"] == "stopped_at_cap" for r in runs.values()):
            raise StopAndAsk("the runs' summary: a run stopped at the cap but stopped_at_cap is false")
    else:
        first_missing = present.index(False) if False in present else len(present)
        if any(present[first_missing:]):
            raise StopAndAsk("the runs' summary: a run is missing before a later run of the order")
        capped = [i for i, k in enumerate(expected) if k in runs and runs[k]["status"] == "stopped_at_cap"]
        if capped and any(present[capped[0] + 1:]):
            raise StopAndAsk("the runs' summary: a run follows the run stopped at the cap")
    c_mode = action == "run_adaptive_only" or (rp1 is not None and rp1["status"] in NOT_RUN_AFTER)
    if not stopped_at_cap:
        n_prime = n
    else:
        arms = ("adapt",) if c_mode else ("adapt", "ramp")
        n_prime = 0
        for s in range(2, n + 2):
            if all((a, s) in runs and runs[(a, s)]["status"] != "stopped_at_cap" for a in arms):
                n_prime += 1
            else:
                break
    return dict(c_mode=c_mode, excluded=sorted(f"l3_{a}_s{s}" for a, s in excluded), n_prime=n_prime,
                expected=[f"l3_{a}_s{s}" for a, s in expected])


# ----------------------------------------------------------------------------- sec. 4.3: the arms' values

def crossing_pair(rows, target, version):
    """The points crossing_steps uses for version: (s1, L1) before the first point below the target and (s2, L2)."""
    pts = sorted((r["step"], r["versions"][version]["loss"]) for r in rows
                 if "extra" not in r["kinds"] and r["versions"].get(version) is not None)
    prev = None
    for s2, L2 in pts:
        if L2 < target:
            return prev, (s2, L2)
        prev = (s2, L2)
    return None, None


def batch_at(run, step):
    hit = [b["batch"] for b in run["batches"] if b["from_step"] <= step <= b["to_step"]]
    if len(hit) != 1:
        raise StopAndAsk(f"{run['name']}: batches does not give one batch for a step")
    return hit[0]


def reading(run, target, version):
    """S (todo5_figa.S_of), E and B_x at the target for version: E = tok(s1) + (S - s1)(tok(s2) - tok(s1))/(s2 - s1),
    B_x = (tok(s2) - tok(s1))/(s2 - s1), which must be the batch of every step s1 + 1 .. s2; without a point before,
    E = tok(s2) and B_x the batch of step s2."""
    S = FA.S_of(run["val_rows"], target, version)
    if not math.isfinite(S):
        return dict(S=None, E=None, Bx=None, s1=None, s2=None)
    prev, hit = crossing_pair(run["val_rows"], target, version)
    tok = {}
    for r in run["val_rows"]:
        if "extra" in r["kinds"]:
            continue
        if tok.get(r["step"], r["tokens"]) != r["tokens"]:
            raise StopAndAsk(f"{run['name']}: two val rows of one step have different tokens")
        tok[r["step"]] = r["tokens"]
    s2 = hit[0]
    if prev is None:
        return dict(S=S, E=float(tok[s2]), Bx=float(batch_at(run, s2)), s1=None, s2=s2)
    s1 = prev[0]
    if not (s1 <= S <= s2):
        raise StopAndAsk(f"{run['name']}: S is not between the two val points that give it")
    Bx = (tok[s2] - tok[s1]) / (s2 - s1)
    for t in range(s1 + 1, s2 + 1):
        if batch_at(run, t) != Bx:
            raise StopAndAsk(f"{run['name']}: the batch between the two val points around the target is not "
                             "their tokens' slope")
    return dict(S=S, E=tok[s1] + (S - s1) * Bx, Bx=Bx, s1=s1, s2=s2)


def run_record(run, L_star, version_of_arm):
    """One run at the main target: seed 1 by todo5_figa.best_S over stop_versions, later seeds by S_of with the arm's
    seed-1 version (selected_version must be it)."""
    if run["seed"] == 1:
        S, version = FA.best_S(run["val_rows"], L_star, run["config"]["stop_versions"])
    else:
        version = run["selected_version"]
        if version_of_arm is not None and version != version_of_arm:
            raise StopAndAsk(f"{run['name']}: selected_version is not the arm's seed-1 version")
        S = FA.S_of(run["val_rows"], L_star, version)
    rd = reading(run, L_star, version) if version is not None and math.isfinite(S) else \
        dict(S=None, E=None, Bx=None, s1=None, s2=None)
    if run["status"] == "reached" and rd["S"] is None:
        raise StopAndAsk(f"{run['name']}: status is reached but no val point is below the target")
    return dict(name=run["name"], seed=run["seed"], status=run["status"], version=version, **rd)


def arm_values(arm, runs, shape, sigma, L_star, tested):
    """design v3.1 sec. 4.1 for one arm: the runs' S, E, B_x; judged or not (with the reasons); the main values over
    seeds 2..n'+1, s^2_arm, the wobble mark and the variances of the intervals."""
    n1 = shape["n_prime"]
    out = dict(arm=arm, tested=tested, judged=False, reasons=[], runs=[], n_prime=n1, lnS=None, lnE=None, S=None,
               E=None, Bx=None, s2_arm=None, wobble=None, v_main=None, v_original=None, v_sub=None, version=None)
    if not tested:
        out["reasons"].append(NOTE_B_UNTESTED)
        return out
    r1 = runs.get((arm, 1))
    rec1 = run_record(r1, L_star, None) if r1 is not None else None
    version = rec1["version"] if rec1 is not None else None
    out["version"] = version
    recs = [rec1] if rec1 is not None else []
    for (a, s), r in sorted(runs.items()):
        if a == arm and s >= 2:
            recs.append(run_record(r, L_star, version))
    out["runs"] = recs
    left_out = [x for x in shape["excluded"] if x.startswith(f"l3_{arm}_")]
    if left_out:
        out["reasons"].append("規則によって走らせなかったrunがある：" + ", ".join(left_out))
    if rec1 is None or rec1["status"] != "reached":
        out["reasons"].append("seed 1が届かない（版を選べない）")
    if n1 == 0:
        out["reasons"].append("n' = 0")
    used = [x for x in recs if 2 <= x["seed"] <= n1 + 1]
    if len(used) != n1 or any(x["status"] != "reached" for x in used):
        out["reasons"].append("使うseedのrunが届かない、またはない")
    if out["reasons"]:
        return out
    lnS = [math.log(x["S"]) for x in used]
    lnE = [math.log(x["E"]) for x in used]
    lnB = [math.log(x["Bx"]) for x in used]
    out.update(judged=True, lnS=math.fsum(lnS) / n1, lnE=math.fsum(lnE) / n1)
    out.update(S=math.exp(out["lnS"]), E=math.exp(out["lnE"]), Bx=math.exp(math.fsum(lnB) / n1))
    if n1 >= 2:
        out["s2_arm"] = float(np.var(np.array(lnS), ddof=1))
        out["v_sub"] = max(sigma ** 2, out["s2_arm"])
    s2rec = next(x for x in used if x["seed"] == 2)
    d = math.log(rec1["S"]) - math.log(s2rec["S"])
    marked = abs(d) > RU.Z99 * math.sqrt(2) * sigma
    out["wobble"] = dict(d=d, limit=RU.Z99 * math.sqrt(2) * sigma, marked=marked,
                         v_widened=max(sigma ** 2, d * d / 2) if marked else None)
    out["v_main"] = out["wobble"]["v_widened"] if marked else sigma ** 2
    out["v_original"] = sigma ** 2
    return out


# ----------------------------------------------------------------------------- sec. 4.1: ends and verdicts

def ends_with(values, undefined, rank_lo=RU.RANK_LO, rank_hi=RU.RANK_HI):
    return float(RU.lower_end(values, undefined, rank_lo)), float(RU.upper_end(values, undefined, rank_hi))


def verdict_m1(L, U):
    return M1_WORDS[0] if U < 1 else (M1_WORDS[1] if L > 1 else M1_WORDS[2])


def verdict_m2(L, U, words=M2_WORDS):
    if U < 1:
        return words[0]
    if U <= 1 + RU.DELTA:
        return words[1]
    if L > 1 + RU.DELTA:
        return words[2]
    return words[3]


def eps_of(z, v, n1):
    return math.sqrt(v / n1) * z


# ----------------------------------------------------------------------------- sec. 4.4: M1 (and rows 2 and 3's M2)

def fixed_compare(av, g, col, noise, z, sigma, v):
    """An arm's main values against one fixed batch's seed-2 point: the step ratio with ln +- 1.96 sqrt(v/n' +
    sigma^2), and the step and token ratios' intervals with the arm's eps_b and the frontier noise of the batch's
    column, pair by pair."""
    n1, S, E, Bx = av["n_prime"], av["S"], av["E"], av["Bx"]
    step = S / g["S2"]
    half = RU.Z95 * math.sqrt(v / n1 + sigma ** 2)
    L, U = math.exp(math.log(step) - half), math.exp(math.log(step) + half)
    eb, fb = eps_of(z, v, n1), noise[:, col]
    sb = np.exp(av["lnS"] + eb) / (g["S2"] * np.exp(fb))
    tb = (E + Bx * S * (np.exp(eb) - 1.0)) / (g["E2"] * np.exp(fb))
    none = np.zeros(sb.shape, dtype=bool)
    sL, sU = ends_with(sb, none)
    tL, tU = ends_with(tb, none)
    return dict(v=v, step_ratio=step, token_ratio=E / g["E2"], step_interval=[L, U], verdict=verdict_m1(L, U),
                step_interval_paired=[sL, sU], token_interval_paired=[tL, tU])


def compare_batch(av, groups, batch, noise, z, sigma):
    """The comparison with one fixed batch (M1 with 65,536; rows 2 and 3's M2 description): main, original (when the
    wobble widened the main), sub (n' >= 2); a missing S_2 gives the point ratios with S_1 and E_1 and the note."""
    i = next((k for k, g in enumerate(groups) if g["batch"] == batch), None)
    g = groups[i] if i is not None else None
    out = dict(batch=batch, judged=False, s2_missing=False, main=None, original=None, sub=None, point_S1=None,
               note=None, dominance=None)
    if g is None or not IN.finite_pos(g["S2"]):
        out.update(s2_missing=True, note=NOTE_S1_BIAS)
        if g is not None and IN.finite_pos(g["S1"]) and IN.finite_pos(g["E1"]):
            out["point_S1"] = dict(step_ratio=av["S"] / g["S1"], token_ratio=av["E"] / g["E1"])
        return out
    out["judged"] = True
    out["main"] = fixed_compare(av, g, i, noise, z, sigma, av["v_main"])
    if av["wobble"]["marked"]:
        out["original"] = fixed_compare(av, g, i, noise, z, sigma, av["v_original"])
    if av["v_sub"] is not None:
        out["sub"] = fixed_compare(av, g, i, noise, z, sigma, av["v_sub"])
    return out


def per_run_points(av, groups, batch):
    """For an arm that is not judged: each reached run's step and token ratios with a fixed batch (points only)."""
    g = next((x for x in groups if x["batch"] == batch), None)
    out = []
    for r in av["runs"]:
        if r["S"] is None or g is None:
            continue
        if IN.finite_pos(g["S2"]):
            out.append(dict(name=r["name"], against="S2", step_ratio=r["S"] / g["S2"], token_ratio=r["E"] / g["E2"]))
        elif IN.finite_pos(g["S1"]) and IN.finite_pos(g["E1"]):
            out.append(dict(name=r["name"], against="S1", step_ratio=r["S"] / g["S1"], token_ratio=r["E"] / g["E1"]))
    return out


def naganuma_compare(run, version, groups, L_star):
    """design v3.1 sec. 4.2's description: the adaptive seed-2 loss (its version) interpolated in tokens at
    E_2(65,536) (E_1 with a mark when S_2 is missing), minus L*."""
    g = next((x for x in groups if x["batch"] == RU.B0), None)
    out = dict(token=None, source=None, mark=None, loss=None, difference=None, why=None)
    if g is None:
        out["why"] = "no 65,536 group"
        return out
    if IN.finite_pos(g["S2"]):
        out.update(token=g["E2"], source="E2")
    elif IN.finite_pos(g["E1"]):
        out.update(token=g["E1"], source="E1", mark="E1(65,536)で読んだ")
    else:
        out["why"] = "E_2(65,536) and E_1(65,536) are missing"
        return out
    if run is None or version is None:
        out["why"] = "no adaptive seed-2 run with a version"
        return out
    pts = sorted((r["tokens"], r["versions"][version]["loss"]) for r in run["val_rows"]
                 if "extra" not in r["kinds"] and r["versions"].get(version) is not None)
    E = out["token"]
    lo = [p for p in pts if p[0] <= E]
    hi = [p for p in pts if p[0] >= E]
    if not hi:
        out["why"] = "the adaptive run ended before the token"
        return out
    if not lo:
        out["why"] = "the token is before the run's first val"
        return out
    (t0, l0), (t1, l1) = lo[-1], hi[0]
    loss = l0 if t1 == t0 else l0 + (E - t0) * (l1 - l0) / (t1 - t0)
    out.update(loss=loss, difference=loss - L_star)
    return out


# ----------------------------------------------------------------------------- sec. 4.5 and 4.6: M2 and M4

def r_sets(front, S, E, Bx, eb):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        Sb = S * np.exp(eb)
        Eb = E + Bx * S * (np.exp(eb) - 1.0)
        r = Sb / front.sets(Eb)
    return r, np.isnan(r)


def m2_arm(front, av, z, rng):
    """M2 for one arm: r = S / F(E) and r^b; judged when the arm is judged, E is in the range and at most 2.5% of the
    sets are undefined; the main (widened for a wobble) and the original and sub intervals."""
    out = dict(judged=False, reasons=[], r=None, undefined_share=None, main=None, original=None, sub=None,
               E_in_range=None)
    if not av["judged"]:
        out["reasons"].append("腕を判定しない")
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        F = front.point(av["E"])
    out["r"] = None if math.isnan(F) else (INF if F == 0 else av["S"] / F)
    out["E_in_range"] = RU.in_range(av["E"], rng)
    if not out["E_in_range"]:
        out["reasons"].append("腕のEが範囲の外（または範囲が決まらない）")

    def one(v):
        r, u = r_sets(front, av["S"], av["E"], av["Bx"], eps_of(z, v, av["n_prime"]))
        share = float(u.sum() / u.size)
        if share > RU.UNDEF_LIMIT:
            return dict(v=v, undefined_share=share, interval=None, verdict=None, judged=False), (r, u)
        L, U = ends_with(r, u)
        return dict(v=v, undefined_share=share, interval=[L, U], verdict=verdict_m2(L, U), judged=True), (r, u)
    main, sets = one(av["v_main"])
    out["undefined_share"] = main["undefined_share"]
    if not main["judged"]:
        out["reasons"].append("定義なしの割合が0.025を超える")
    if out["reasons"]:
        out["main"] = dict(main, interval=None, verdict=None)
        return out
    out.update(judged=True, main=main, _sets=sets)
    if av["wobble"]["marked"]:
        out["original"], out["_sets_original"] = one(av["v_original"])
    if av["v_sub"] is not None:
        out["sub"], out["_sets_sub"] = one(av["v_sub"])
    return out


def q_interval(sa, sr):
    (ra, ua), (rr, ur) = sa, sr
    with np.errstate(invalid="ignore", divide="ignore"):
        q = ra / rr
    u = ua | ur | np.isnan(q)
    L, U = ends_with(q, u)
    return dict(interval=[L, U], verdict=verdict_m2(L, U, M4_WORDS), undefined_share=float(u.sum() / u.size))


def pair_diff(front, recs_ad, recs_rp, seeds, av_ad, av_rp):
    """Pairs of the same seed: d_s = ln r_ad,s - ln r_rp,s on the frontier's point, d-bar, s_d (ddof 1), sd_f (the SD,
    ddof 1, over the defined sets b of ln q from the arms' main values) and e^(d-bar +- width)."""
    out = dict(m=len(seeds), seeds=list(seeds), d=None, d_bar=None, s_d=None, sd_f=None, t=None, interval=None,
               verdict=None, why=None)
    m = len(seeds)
    if m < 2 or (m - 1) not in RU.T975:
        out["why"] = "fewer than 2 pairs or no t value"
        return out
    ds = []
    for s in seeds:
        a, r = recs_ad[s], recs_rp[s]
        Fa, Fr = front.point(a["E"]), front.point(r["E"])
        if math.isnan(Fa) or math.isnan(Fr) or Fa == 0 or Fr == 0:
            out["why"] = "the frontier is undefined or 0 at a run's E"
            return out
        ds.append(math.log(a["S"] / Fa) - math.log(r["S"] / Fr))
    with np.errstate(invalid="ignore", divide="ignore"):
        lq = (math.log(av_ad["S"]) - np.log(front.sets(np.full(1, av_ad["E"])))) - \
             (math.log(av_rp["S"]) - np.log(front.sets(np.full(1, av_rp["E"]))))
    lq = lq[np.isfinite(lq)]
    if lq.size < 2:
        out["why"] = "fewer than 2 defined frontier sets for sd_f"
        return out
    d_bar = math.fsum(ds) / m
    s_d = float(np.std(np.array(ds), ddof=1))
    sd_f = float(np.std(lq, ddof=1))
    t = RU.T975[m - 1]
    w = math.sqrt((t * s_d / math.sqrt(m)) ** 2 + (RU.Z95 * sd_f) ** 2)
    L, U = math.exp(d_bar - w), math.exp(d_bar + w)
    out.update(d=ds, d_bar=d_bar, s_d=s_d, sd_f=sd_f, t=t, interval=[L, U], verdict=verdict_m2(L, U, M4_WORDS))
    return out


def ln_r_points(front, recs, seeds):
    out = []
    for s in seeds:
        F = front.point(recs[s]["E"])
        out.append(None if math.isnan(F) or F == 0 else math.log(recs[s]["S"] / F))
    return out


def pearson(x, y):
    if len(x) < 3 or any(v is None for v in x + y):
        return None, "fewer than 3 pairs" if len(x) < 3 else "a run's r is undefined"
    a, b = np.array(x), np.array(y)
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return None, "a standard deviation is 0"
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)), None


def adaptive_notes(runs, used_names, B_cap):
    """design v3.1 sec. 4.7's descriptions: increases after the first decision, last / first decision batch, the
    ceiling count; and the counts of kept and border decisions, no change and the cap at the first decision."""
    per, n_ceiling = [], 0
    for r in runs:
        decs = r["decisions"]
        if not decs:
            per.append(dict(name=r["name"], used=r["name"] in used_names, n_decisions=0, increases_after_first=0,
                            last_over_first=None, n_kept_nonfinite=0, n_near_border=0, n_ceiling=0,
                            never_changed=True, first_at_cap=False))
            continue
        inc = sum(1 for d in decs[1:] if d["batch_after"] > d["batch_before"])
        ceil = sum(1 for d in decs if RU.decision_diagnostics(d["values"])["ceiling_mark"])
        per.append(dict(name=r["name"], used=r["name"] in used_names, n_decisions=len(decs),
                        increases_after_first=inc, last_over_first=decs[-1]["batch_after"] / decs[0]["batch_after"],
                        n_kept_nonfinite=sum(1 for d in decs if RU.MARK_KEPT in (d["marks"] or [])),
                        n_near_border=sum(1 for d in decs if RU.MARK_BORDER in (d["marks"] or [])),
                        n_ceiling=ceil, never_changed=all(d["batch_after"] == RU.B0 for d in decs),
                        first_at_cap=decs[0]["batch_after"] == B_cap))
        if r["name"] in used_names:
            n_ceiling += ceil
    used = [p for p in per if p["used"]]
    notes = []
    if used and any(p["increases_after_first"] == 0 for p in used):
        notes.append(NOTE_JUMP)
    if n_ceiling >= 1:
        notes.append(NOTE_SATURATED)
    return dict(runs=per, n_ceiling_used=n_ceiling, notes=notes)


# ----------------------------------------------------------------------------- sec. 4.7: M3 and descriptions

def m3_run(run):
    train = math.fsum((b["to_step"] - b["from_step"] + 1) * (TIME_A + TIME_B * b["batch"] / RU.B0)
                      for b in run["batches"])
    return dict(name=run["name"], modelled_train_s=train, estimate_s=run["estimate_seconds_total"],
                modelled_total_s=train + run["estimate_seconds_total"], train_time_s=run["train_time_s"])


def sub_frontier(groups, k):
    use = [g for g in groups if IN.finite(g["sub"][k - 1]["S2"])] if all(len(g["sub"]) >= k for g in groups) else []
    if len(use) < 3:
        return None
    y = np.array([[math.log(g["sub"][k - 1]["S2"]) for g in use]])
    f = FA.fit_many(y, np.array([g["batch"] for g in use], dtype=np.float64))
    return dict(S_min=float(np.exp(f["logS"][0])), E_min=float(np.exp(f["logE"][0])),
                batches=[g["batch"] for g in use])


def sub_targets(inp, arms, runs):
    """design v3.1 sec. 4.6: M1, M2 and M4 at L* + 0.02, + 0.05, + 0.1, points only; the frontier refit of the groups'
    sub-target S_2 (no noise); the arms read at L* + delta with their main-target versions."""
    out = []
    groups = inp["groups"]
    for k, delta in enumerate(I5.TARGET_DELTAS, start=1):
        target = inp["L_star"] + delta
        fr = sub_frontier(groups, k)
        rec = dict(k=k, delta=delta, frontier=fr, arms={}, q=None)
        g65 = next((g for g in groups if g["batch"] == RU.B0 and len(g["sub"]) >= k), None)
        for arm, av in arms.items():
            if not av["judged"]:
                rec["arms"][arm] = None
                continue
            used = [r for r in av["runs"] if 2 <= r["seed"] <= av["n_prime"] + 1]
            reads = [reading(runs[(arm, r["seed"])], target, r["version"]) for r in used]
            if any(x["S"] is None for x in reads):
                rec["arms"][arm] = dict(why="a run is not below L* + delta")
                continue
            lnS = math.fsum(math.log(x["S"]) for x in reads) / len(reads)
            lnE = math.fsum(math.log(x["E"]) for x in reads) / len(reads)
            S, E = math.exp(lnS), math.exp(lnE)
            a = dict(S=S, E=E, M1=None, r=None)
            if g65 is not None and IN.finite_pos(g65["sub"][k - 1]["S2"]):
                s2 = g65["sub"][k - 1]["S2"]
                a["M1"] = dict(step_ratio=S / s2, token_ratio=E / (s2 * RU.B0))
            if fr is not None:
                F = float(RU.hyper_front(fr["S_min"], fr["E_min"], E))
                a["r"] = None if math.isnan(F) else (INF if F == 0 else S / F)
            rec["arms"][arm] = a
        ra = (rec["arms"].get("adapt") or {}).get("r")
        rr = (rec["arms"].get("ramp") or {}).get("r")
        if ra is not None and rr is not None and rr not in (0.0, INF) and math.isfinite(ra):
            rec["q"] = ra / rr
        out.append(rec)
    return out


def lr_difference(gate, groups, runs):
    """The steps of sqrt(2) between LR_ref(B) of gate.json's fit and Figure A's lr_ref at each batch an arm used."""
    fit = gate["lr_fit"]
    lr = {g["batch"]: g["lr_ref"] for g in groups if g["lr_ref"] is not None}
    out = {}
    for arm in ("adapt", "ramp"):
        used = sorted({b["batch"] for (a, _), r in runs.items() if a == arm for b in r["batches"]})
        out[arm] = [dict(batch=B, steps=(math.log(RU.lr_ref_of(B, fit)) - math.log(lr[B])) / math.log(math.sqrt(2)))
                    for B in used if B in lr]
    return out


CAN_M1 = {M1_WORDS[0]: ("同じ目標に、65,536より少ないstepで届いた（tokenは×〇）",
                        "推定量のおかげであること（大きい固定バッチでもstepは減る）")}
CAN_M2 = {M2_WORDS[0]: ("同じtoken数で、測った固定バッチのfrontierより少ないstepで届いた",
                        "推定量のおかげであること（M4と組で読む）。学習率がバッチとともに上がる暗黙のwarmup、始め方、"
                        "EWAの効きと分けること"),
          M2_WORDS[1]: ("frontierより10%を超えて悪くはない",
                        "frontierより良いこと。推定量に情報があること（情報のない推定量や一定のバッチでも、模型の上では"
                        "同じ判定になる）"),
          M2_WORDS[2]: ("frontierより10%を超えて悪い", "原因（推定量、学習率の規則、始め方、切り替えの損）"),
          M2_WORDS[3]: ("区間が広く、どれとも言えない", "「同じだった」とは書かない")}
CAN_M2_NOT = ("stepの比とtokenの比（記述）", "frontierとの比べの判定。M4の判定（M4も記述だけにする）")
CAN_M4 = {M4_WORDS[0]: ("推定量で決めた増やし方は、tokenに比例する1つの増やし方より、frontierに対する効率が良かった",
                        "前もって決めたどの増やし方よりも良いこと（比べたのは1つの形）。推定値の時間の変化に情報が"
                        "あること（M2と組で読む）。EWAの効きと、切り替えの跳びの大きさの違いと分けること"),
          M4_WORDS[1]: ("単純な増加に10%を超えて劣らない", "推定量が単純な増加より良いこと。推定値の情報"),
          M4_WORDS[2]: ("単純な増加より10%を超えて悪い", "原因"),
          M4_WORDS[3]: ("区間が広く、どれとも言えない", "「同じだった」とは書かない")}
CAN_PAIR = {(M4_WORDS[0], M2_WORDS[0]): ("推定量で決めた増やし方は、単純な増加より良く、同じtokenでの測った固定バッチの"
                                         "frontierより少ないstepで届いた。推定値の時間の変化が効いたことと矛盾しない",
                                         "推定値の時間の変化が原因であること（学習率がバッチとともに上がる暗黙の"
                                         "warmup、始め方、模型の外の効きと分けられない）"),
            (M4_WORDS[0], M2_WORDS[1]): ("単純な増加より良かった",
                                         "図Aの掃引で選べる一定のバッチより良いこと。推定値の時間の変化に情報が"
                                         "あること（雑音のスケールの増え方が小さければ、最初の推定値で固定しても"
                                         "同じ判定になる。2.6節の3）"),
            (M4_WORDS[0], M2_WORDS[2]): ("単純な増加より良かった", "frontierに対する効率。推定値の情報"),
            (M4_WORDS[0], M2_WORDS[3]): ("単純な増加より良かった", "frontierに対する効率。推定値の情報")}
CAN_M3 = ("学習の時間と推定の時間（記述）", "どの主張も")


def can_say(m1, m2, m4, token_ratio=None):
    out = []
    if m1 is not None:
        c = CAN_M1.get(m1)
        can = None if c is None else c[0].replace("×〇", "×" + _f(token_ratio))
        out.append(dict(compare="M1", verdict=m1, can=can, cannot=c[1] if c else None))
    if m2 is None:
        out.append(dict(compare="M2", verdict="判定しない", can=CAN_M2_NOT[0], cannot=CAN_M2_NOT[1]))
    else:
        out.append(dict(compare="M2", verdict=m2, can=CAN_M2[m2][0], cannot=CAN_M2[m2][1]))
    if m4 is not None:
        out.append(dict(compare="M4", verdict=m4, can=CAN_M4[m4][0], cannot=CAN_M4[m4][1]))
        if m4 == M4_WORDS[1]:
            out.append(dict(compare="M4・M2", verdict=[m4, m2], can="単純な増加に10%を超えて劣らない",
                            cannot="推定値の情報"))
        elif (m4, m2) in CAN_PAIR:
            c = CAN_PAIR[(m4, m2)]
            out.append(dict(compare="M4・M2", verdict=[m4, m2], can=c[0], cannot=c[1]))
    out.append(dict(compare="M3", verdict="判定しない", can=CAN_M3[0], cannot=CAN_M3[1]))
    return out


# ----------------------------------------------------------------------------- the whole analysis

def check_gate(gate_dir, inp):
    gate_dir = Path(gate_dir)
    try:
        text = (gate_dir / "gate.json").read_text()
        gate = json.loads(text)
        man = json.loads((gate_dir / "manifest.json").read_text())
    except (OSError, ValueError):
        raise StopAndAsk("the gate folder has no readable gate.json and manifest.json") from None
    if gate.get("format") != RU.GATE_FORMAT:
        raise StopAndAsk(f"gate.json's format is not {RU.GATE_FORMAT}")
    if (man.get("outputs") or {}).get("gate.json") != C.sha256_file(gate_dir / "gate.json"):
        raise StopAndAsk("gate.json's SHA-256 is not its manifest's")
    if gate["inputs"]["files"] != inp["inputs"]:
        raise StopAndAsk("the inputs read now are not gate.json's inputs (names or SHA-256)")
    if gate["action"] == "do_not_run":
        raise StopAndAsk("gate.json's action is do_not_run: there is nothing to analyze")
    return gate


def compute_results(inp, gate, rs, gate_sha=None, runs_sha=None):
    """sec. 4.3-4.7: the figC_results.json record, and the material of the figures (keys starting with "_")."""
    sigma, groups, L_star, B_cap = inp["sigma"], inp["groups"], inp["L_star"], inp["B_cap"]
    common = RU.stage_common(inp)
    row = common["branch"]["row"]
    if row != gate["branch"]["row"] or FB.fnum(common["range"]["lo"]) != FB.fnum(gate["range"]["lo"]) or \
            FB.fnum(common["range"]["hi"]) != FB.fnum(gate["range"]["hi"]):
        raise StopAndAsk("the branch row or the range computed again is not gate.json's")
    noise = RU.frontier_noise(sigma, len(groups))
    sets = RU.check_refit(inp, noise)
    if row in (4, 5, 6):
        front, why = RU.build_frontier(inp, row, noise)
        if front is None:
            raise StopAndAsk("the frontier gate.json used cannot be built again")
    else:
        front = RU.hyperbola_frontier(inp["refit"], sets) if sets is not None else None
    rng = common["range"]
    action, n = gate["action"], gate["n"]
    shape = run_shape(rs["runs"], action, n, rs["stopped_at_cap"])
    zr = np.random.default_rng(RU.SEED_RESULT)
    z = {"adapt": zr.standard_normal(RU.N_FRONT), "ramp": zr.standard_normal(RU.N_FRONT)}
    tested_ramp = not shape["c_mode"]
    arms = {"adapt": arm_values("adapt", rs["runs"], shape, sigma, L_star, True),
            "ramp": arm_values("ramp", rs["runs"], shape, sigma, L_star, tested_ramp)}
    res = dict(format=RESULTS_FORMAT,
               gate=dict(action=action, n=n, branch_row=row, branch_name=gate["branch"]["name"], reasons=gate["reasons"]),
               inputs=dict(summary=inp["summary"], folders=inp["folders"], files=inp["inputs"],
                           gate=dict(name="gate.json", sha256=gate_sha), runs=dict(sha256=runs_sha)),
               gpu=dict(kind=rs["gpu_kind"], names=rs["gpu_names"], stopped_at_cap=rs["stopped_at_cap"]),
               shape=dict(shape), sigma=sigma, L_star=L_star, B_cap=B_cap, range=rng,
               arms={k: {kk: vv for kk, vv in v.items()} for k, v in arms.items()},
               M1={}, M2={}, M4=None, M3=None, sub_targets=None, lr_difference=None, ewa={}, dry_run_vs_actual=None,
               model_vs_actual=None, decisions=None, can_say=None, notes=[], fewer_steps_with_no_loss_degradation=False,
               rng=dict(result=RU.SEEDS["result"], frontier=RU.SEEDS["frontier"]), numpy=np.__version__)
    notes = res["notes"]
    if shape["c_mode"]:
        notes.append(NOTE_B_UNTESTED)
    # M1
    m1_word = None
    for arm, av in arms.items():
        if not av["judged"]:
            res["M1"][arm] = dict(judged=False, reasons=av["reasons"], points=per_run_points(av, groups, RU.B0))
            continue
        cmp = compare_batch(av, groups, RU.B0, noise, z[arm], sigma)
        cmp["role"] = "judged" if arm == "adapt" else "description"
        if arm == "adapt" and cmp["judged"]:
            m1_word = cmp["main"]["verdict"]
        res["M1"][arm] = cmp
    run_ad2 = rs["runs"].get(("adapt", 2))
    res["M1"]["naganuma"] = naganuma_compare(run_ad2, None if run_ad2 is None else run_ad2["selected_version"],
                                             groups, L_star)
    # M2
    m2 = {}
    if row in (2, 3):
        batch = RU.B0 if row == 2 else B_cap
        for arm, av in arms.items():
            m2[arm] = dict(judged=False, reasons=[f"分岐の表の行{row}"],
                           description=compare_batch(av, groups, batch, noise, z[arm], sigma) if av["judged"] else
                           dict(points=per_run_points(av, groups, batch)))
        notes.append(NOTE_ROWS23)
    else:
        for arm, av in arms.items():
            m2[arm] = m2_arm(front, av, z[arm], rng) if av["tested"] else dict(judged=False,
                                                                               reasons=[NOTE_B_UNTESTED])
    for arm, av in arms.items():
        sub = None
        f = inp["fit"]
        runs1 = {r["seed"]: r for r in av["runs"]}
        if 1 in runs1 and 2 in runs1 and runs1[1]["S"] is not None and runs1[2]["S"] is not None and \
                IN.finite_pos(f["S_min"]) and f["E_min"] is not None and math.isfinite(f["E_min"]):
            Sb = math.sqrt(runs1[1]["S"] * runs1[2]["S"])
            Eb = math.sqrt(runs1[1]["E"] * runs1[2]["E"])
            F = float(RU.hyper_front(f["S_min"], f["E_min"], Eb))
            sub = dict(Sbar=Sb, Ebar=Eb, r=None if math.isnan(F) else (INF if F == 0 else Sb / F), note=NOTE_SUB_BIAS)
        m2[arm]["sub_Sbar"] = sub
    res["M2"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in m2.items()}
    g65 = RU.group_at(groups, RU.B0)
    for arm, av in arms.items():
        cmp = res["M1"][arm]
        if not av["judged"] or cmp.get("main") is None:
            continue
        mm = cmp["main"]
        cmp["dominance"] = DOMINANCE if (av["E"] < g65["E2"] and not m2[arm].get("judged")
                                         and mm["step_interval_paired"][1] < 1
                                         and mm["token_interval_paired"][1] < 1) else None
    m2_word = m2["adapt"]["main"]["verdict"] if m2["adapt"].get("judged") else None
    # M4
    m4 = dict(judged=False, reasons=[], q=None, main=None, original=None, sub=None, pairs=None, pairs_with_seed1=None,
              correlation=None, correlation_why=None, description=None, notes=[])
    ad, rp = arms["adapt"], arms["ramp"]
    if shape["c_mode"]:
        m4["reasons"].append(NOTE_B_UNTESTED)
    elif not (m2["adapt"].get("judged") and m2["ramp"].get("judged")):
        m4["reasons"].append("2つの腕の両方がM2の判定の条件を満たさない")
    if m4["reasons"]:
        d = {}
        for arm, av in arms.items():
            d[arm] = dict(S=av["S"], E=av["E"], runs=[dict(name=r["name"], S=r["S"], E=r["E"], Bx=r["Bx"])
                                                    for r in av["runs"]])
        if ad["judged"] and rp["judged"]:
            d["step_ratio"], d["token_ratio"] = ad["S"] / rp["S"], ad["E"] / rp["E"]
        d["batches"] = {f"l3_{a}_s2": rs["runs"][(a, 2)]["batches"] for a in ("adapt", "ramp")
                        if (a, 2) in rs["runs"]}
        m4["description"] = d
    else:
        ga, gr = m2["adapt"], m2["ramp"]
        m4["q"] = None if ga["r"] is None or gr["r"] is None or gr["r"] in (0.0, INF) else ga["r"] / gr["r"]
        m4["judged"] = True
        m4["main"] = q_interval(ga["_sets"], gr["_sets"])
        if ad["wobble"]["marked"] or rp["wobble"]["marked"]:
            m4["original"] = q_interval(ga.get("_sets_original", ga["_sets"]), gr.get("_sets_original", gr["_sets"]))
        if ga.get("_sets_sub") is not None and gr.get("_sets_sub") is not None:
            m4["sub"] = q_interval(ga["_sets_sub"], gr["_sets_sub"])
        recs_ad = {r["seed"]: r for r in ad["runs"]}
        recs_rp = {r["seed"]: r for r in rp["runs"]}
        used = list(range(2, shape["n_prime"] + 2))
        if shape["n_prime"] >= 3:
            m4["pairs"] = pair_diff(front, recs_ad, recs_rp, used, ad, rp)
        else:
            m4["pairs"] = dict(why="n' < 3")
        if 1 in recs_ad and 1 in recs_rp:
            seeds = [1] + used
            m4["pairs_with_seed1"] = pair_diff(front, recs_ad, recs_rp, seeds, ad, rp)
            m4["correlation"], m4["correlation_why"] = pearson(ln_r_points(front, recs_ad, seeds),
                                                               ln_r_points(front, recs_rp, seeds))
    ad_runs = [r for (a, _), r in sorted(rs["runs"].items()) if a == "adapt"]
    used_names = {f"l3_adapt_s{s}" for s in range(2, shape["n_prime"] + 2)}
    dn = adaptive_notes(ad_runs, used_names, B_cap)
    m4["notes"] = list(dn["notes"])
    res["M4"] = m4
    res["decisions"] = dn
    m4_word = m4["main"]["verdict"] if m4["judged"] else None
    # M3 and the descriptions
    res["M3"] = dict(runs=[m3_run(r) for _, r in sorted(rs["runs"].items())],
                     naganuma_overhead=["+13.9%", "+39.9%"],
                     note="推定は学習中ではなく、保存点から別のprocessで行った（記述だけ）")
    res["sub_targets"] = sub_targets(inp, arms, rs["runs"])
    res["lr_difference"] = lr_difference(gate, groups, rs["runs"])
    for arm in ("adapt", "ramp"):
        r1 = next((r for r in arms[arm]["runs"] if r["seed"] == 1), None)
        if r1 is not None and r1["version"] is not None:
            res["ewa"][arm] = FA.ewa_mark(rs["runs"][(arm, 1)]["config"], r1["version"],
                                          r1["S"] if r1["S"] is not None else INF)
    dr = gate.get("dry_run") or {}
    res["dry_run_vs_actual"] = dict(
        dry_run=[dict(tokens=p["tokens"], batch_after=p["batch_after"]) for p in dr.get("points") or []],
        actual=[dict(tokens=d["tokens"], batch_before=d["batch_before"], batch_after=d["batch_after"])
                for d in (run_ad2["decisions"] if run_ad2 is not None else [])])
    model = gate.get("model")
    if model and model.get("status") == "computed":
        res["model_vs_actual"] = dict(
            model={k: dict(r=v["r"], batches=v["batches"]) for k, v in model["rules"].items()}, model_q=model["q"],
            actual=dict(r_adapt=m2["adapt"].get("r"), r_ramp=m2["ramp"].get("r"), q=m4["q"]))
    res["can_say"] = can_say(m1_word, m2_word, m4_word,
                             res["M1"]["adapt"]["main"]["token_ratio"] if m1_word is not None else None)
    res["fewer_steps_with_no_loss_degradation"] = m1_word == M1_WORDS[0] and m2_word in (M2_WORDS[0], M2_WORDS[1])
    if rs["gpu_kind"] == "h100":
        notes.append("H100を使った（todo6の言えないことの16）：M1・M2はH100の腕とA100の本番のfrontierの比べ、M3も"
                     "GPUの速さの差を含む。M4は同じ種類どうし")
    overlap = shape["n_prime"] >= 3 and any((r["val_rows"] and max(v["tokens"] for v in r["val_rows"]) > OVERLAP_TOKENS)
                                            for r in rs["runs"].values())
    if overlap:
        notes.append("選ばないrunのデータが一部重なる（todo6の言えないことの17）")
    missing = [g["batch"] for g in groups if not IN.finite_pos(g["S2"])]
    if missing:
        notes.append("S2が欠けた組がある（todo6の言えないことの18）：frontierと範囲はその組を除いて決めた")
    notes.append("本番の図Cのrunの決定の推定値は、別のprocessで計算し直していない（todo6の言えないことの19）")
    res["notes"] = notes
    res["_draw"] = dict(front=front, noise=noise, arms=arms, m2=m2, z=z, row=row, rng=rng, overlap=overlap,
                        missing=missing)
    return res


# ----------------------------------------------------------------------------- sec. 4.8: figures and captions

COL_AD, COL_RP = "tab:red", "tab:blue"


def _fig_bytes(fig):
    import matplotlib.pyplot as plt
    png, pdf = io.BytesIO(), io.BytesIO()
    fig.savefig(png, format="png", dpi=300, metadata={"Software": None})
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                             "Creator": None})
    plt.close(fig)
    return png.getvalue(), pdf.getvalue()


def _curve(rows, version, xkey):
    pts = sorted((r["step"], r[xkey], r["versions"][version]["loss"]) for r in rows
                 if "extra" not in r["kinds"] and r["versions"].get(version) is not None and r[xkey] > 0)
    return pts


def draw_main(inp, res, rs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), layout="constrained")
    L_star = inp["L_star"]
    div = {(d["batch"], d["seed"]): d["s_d"] for d in inp["divergence"] if d["line"] == IN.LINE}
    cmap = plt.get_cmap("viridis")
    groups = [g for g in inp["groups"] if g["batch"] in (inp["vals"] or {}) and g["version"] is not None]
    for ax, xkey, label in ((axes[0], "step", "Training step"), (axes[1], "tokens", "Tokens")):
        for i, g in enumerate(groups):
            col = cmap(0.15 + 0.7 * i / max(len(groups) - 1, 1))
            pts = _curve(inp["vals"][g["batch"]], g["version"], xkey)
            s_d = div.get((g["batch"], 2))
            if s_d is not None:
                pts = [p for p in pts if p[0] <= s_d]
            if not pts:
                continue
            ax.plot([p[1] for p in pts], [p[2] for p in pts], "--", color=col, lw=1.1,
                    label=f"Fixed $B$ = {g['batch']:,} (seed 2)")
            if s_d is not None:
                ax.plot([pts[-1][1]], [pts[-1][2]], "x", color=col, ms=6)
            if IN.finite_pos(g["S2"]):
                ax.plot([g["S2"] if xkey == "step" else g["E2"]], [L_star], "o", mfc="none", mec=col, ms=5)
        for arm, col, name in (("adapt", COL_AD, "Adaptive"), ("ramp", COL_RP, "Ramp")):
            run = rs["runs"].get((arm, 2))
            if run is None or run["selected_version"] is None:
                continue
            pts = _curve(run["val_rows"], run["selected_version"], xkey)
            if pts:
                ax.plot([p[1] for p in pts], [p[2] for p in pts], "-", color=col, lw=1.6, label=f"{name} (seed 2)")
            r2 = next((r for r in res["arms"][arm]["runs"] if r["seed"] == 2), None)
            if r2 is not None and r2["S"] is not None:
                ax.plot([r2["S"] if xkey == "step" else r2["E"]], [L_star], "o", color=col, ms=5)
        ax.axhline(L_star, color="black", lw=0.8, ls=":", label="Target $L^*$")
        ax.set_xscale("log")
        ax.set_ylim(L_star - 0.2, L_star + 0.8)
        ax.set_xlabel(label)
        ax.set_ylabel("Validation loss")
    axes[0].set_title("(a) Validation loss against steps", fontsize=10)
    axes[1].set_title("(b) Validation loss against tokens", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=7)
    return _fig_bytes(fig)


def draw_plane(inp, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = res["_draw"]
    front = d["front"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    fixed = [g for g in inp["groups"] if IN.finite_pos(g["S2"])]
    ax.plot([g["E2"] for g in fixed], [g["S2"] for g in fixed], "s", color="0.3", ms=5, label="Fixed batches (seed 2)")
    for g in fixed:
        ax.annotate(f"{g['batch'] // 1024}K", (g["E2"], g["S2"]), textcoords="offset points", xytext=(4, 4),
                    fontsize=7, color="0.3")
    Es = [g["E2"] for g in fixed] + [a["E"] for a in d["arms"].values() if a["judged"]]
    if front is not None and Es:
        grid = np.geomspace(min(Es) / 1.3, max(Es) * 1.3, 120)
        F = front.point_many(grid)
        ok = np.isfinite(F) & (F > 0)
        ax.plot(grid[ok], F[ok], "-", color="black", lw=1.2, label=FRONT_LEGEND[front.kind])
        ax.plot(grid[ok], 1.1 * F[ok], ":", color="black", lw=1.0, label=r"$1.1\,F(E)$")
        Fb = front.sets(grid[:, None])
        und = np.isnan(Fb)
        lo = RU.lower_end(Fb, und)
        hi = RU.upper_end(Fb, und)
        band = np.isfinite(lo) & np.isfinite(hi) & (lo > 0)
        ax.fill_between(grid[band], lo[band], hi[band], color="0.6", alpha=0.3, lw=0, label="Frontier band (95%)")
    notes = []
    for arm, col, name in (("adapt", COL_AD, "Adaptive"), ("ramp", COL_RP, "Ramp")):
        av = d["arms"][arm]
        if not av["judged"]:
            continue
        ax.plot([av["E"]], [av["S"]], "o", color=col, ms=6, label=name)
        m2 = d["m2"][arm]
        if m2.get("judged") and front is not None:
            F = front.point(av["E"])
            L, U = m2["main"]["interval"]
            if math.isfinite(F) and math.isfinite(U) and L > 0:
                ax.plot([av["E"], av["E"]], [L * F, U * F], "-", color=col, lw=2.0)
            notes.append((f"{name}: $r$ = {_f(m2['r'])}, {M2_EN[m2['main']['verdict']]}", col))
        else:
            notes.append((f"{name}: M2 not judged", col))
    # the notes go in the empty area above the frontier and left of the legend, away from the points and lines
    for i, (text, col) in enumerate(notes):
        ax.text(0.22, 0.60 - 0.05 * i, text, transform=ax.transAxes, fontsize=7, color=col, ha="left", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tokens to target $E$")
    ax.set_ylabel("Steps to target $S$")
    ax.set_title("Steps and tokens to the target (line 3)", fontsize=10)
    ax.legend(loc="upper right", fontsize=7)
    return _fig_bytes(fig)


def _steps_tokens(run):
    """The batch sequence as (token at its start, token at its end, batch)."""
    out, tok = [], 0
    for b in sorted(run["batches"], key=lambda b: b["from_step"]):
        n = b["to_step"] - b["from_step"] + 1
        out.append((tok, tok + n * b["batch"], b["batch"]))
        tok += n * b["batch"]
    return out


def draw_batches(gate, rs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    c3 = (gate.get("scales") or {}).get("c3")
    left = T.grid_tokens(0) / 2  # the batch is 65,536 until the first decision at T_4; the axis starts before T_0
    for arm, col, name in (("adapt", COL_AD, "Adaptive (seed 2)"), ("ramp", COL_RP, "Ramp (seed 2)")):
        run = rs["runs"].get((arm, 2))
        if run is None or not run["batches"]:
            continue
        seg = _steps_tokens(run)
        xs, ys = [], []
        for t0, t1, B in seg:
            if t1 <= left:
                continue
            xs += [max(t0, left), t1]
            ys += [B, B]
        ax.plot(xs, ys, "-", color=col, lw=1.5, label=name)
        if arm == "adapt" and c3 is not None:
            pts = [(d["tokens"], c3 * d["values"]["main_A_U"]["token"]) for d in run["decisions"]
                   if d["values"] is not None and not FB.nonfinite(d["values"]["main_A_U"]["token"])]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", mfc="none", mec=col, ms=5,
                        label=r"$c_3\,\hat{\mathfrak{B}}_k$ at decisions")
    ax.set_xscale("log")
    ax.set_xlim(left=left)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Tokens")
    ax.set_ylabel("Batch size (tokens)")
    ax.set_title("Batch sequences of the adaptive and ramp runs", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    return _fig_bytes(fig)


def _f(x, fmt="{:.3f}"):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "+inf"
    return fmt.format(x)


FRONT_LEGEND = dict(hyperbola="Frontier (seed-2 refit)", hull="Frontier (lower convex hull of the fixed points)")
FRONT_PLANE = dict(hyperbola="the frontier refit on seed 2 with its 95% band",
                   hull="the lower convex hull of the fixed batches' points $(S_2, E_2)$, with its 95% band from the "
                        "same resampling")


def lr_direction(gamma):
    """The matrix LR's direction at a batch increase: eta(B) = LR_ref(B) sqrt(B / 524,288) is proportional to
    B^(gamma + 1/2)."""
    if gamma > -0.5:
        return "rises"
    if gamma < -0.5:
        return "falls"
    return "stays the same"


def captions(inp, gate, res):
    """figC_captions.md (English): design v3.1 sec. 6's six items, the verdicts, q, the notes that apply."""
    d = res["_draw"]
    sc = gate.get("scales") or {}
    gamma = gate["lr_fit"]["gamma"]
    kind = d["front"].kind if d["front"] is not None else "hyperbola"
    kept = sum(p["n_kept_nonfinite"] for p in res["decisions"]["runs"])
    lines = ["# Figure C captions (draft)", "",
             "## Main figure (figC_main)", "",
             "(a) Validation loss against training steps and (b) against tokens on line 3 (MuonH, Nesterov "
             r"$\beta=0.95$, NS5). Dashed: the fixed-batch runs of Figure A (seed 2, the version Figure A selected); a "
             "cross marks a run cut at the step after which its loss diverged. Red: the adaptive run (seed 2); blue: "
             r"the ramp (seed 2). The dotted line is the target $L^*$; circles mark where each run crosses it.", "",
             "Items:", "",
             "1. Every larger fixed batch reaches the same target in fewer steps (and more tokens).",
             f"2. The scales $c_3$ = {_f(sc.get('c3'), '{:.4g}')} and $c_r$ = {_f(sc.get('c_r'), '{:.4g}')} were set "
             r"from Figures A and B ($\kappa_w$ is absorbed into $c_3$).",
             f"3. The learning rate changes with the batch (the matrix learning rate {lr_direction(gamma)} at every "
             r"batch increase, since $\eta(B) \propto B^{\gamma+1/2}$ with the fitted $\gamma$ = "
             f"{_f(gamma, '{:.4g}')}; the fit of Figure A's selected rates, "
             r"$\ln \mathrm{LR}_{\mathrm{ref}} = \alpha + \gamma \ln B$).",
             "4. The estimates were computed from checkpoints in a separate process, not during training (M3 is a "
             "description; the overhead of Naganuma et al.'s S1 GNS is +13.9% and +39.9%).",
             f"5. Decisions whose estimate was non-finite and kept the batch: {kept}.",
             "6. The fixed lines run to their common length; the adaptive and ramp runs stop at the target. The main "
             "figure shows the non-selected runs (seed 2).", ""]
    lines += ["## Verdicts", ""]
    m1 = res["M1"].get("adapt") or {}
    if m1.get("judged"):
        mm = m1["main"]
        lines.append(f"- M1 (adaptive vs fixed 65,536): {M1_EN[mm['verdict']]}; step ratio {_f(mm['step_ratio'])} "
                     f"[{_f(mm['step_interval'][0])}, {_f(mm['step_interval'][1])}], token ratio "
                     f"{_f(mm['token_ratio'])}.")
    else:
        lines.append("- M1: not judged (described only).")
    m2 = res["M2"].get("adapt") or {}
    if m2.get("judged"):
        lines.append(f"- M2 (adaptive vs the frontier): {M2_EN[m2['main']['verdict']]}; $r$ = {_f(m2['r'])} "
                     f"[{_f(m2['main']['interval'][0])}, {_f(m2['main']['interval'][1])}].")
    else:
        lines.append("- M2: not judged (described only).")
    m4 = res["M4"]
    if m4["judged"]:
        lines.append(f"- M4 (adaptive vs ramp): {M4_EN[m4['main']['verdict']]}; $q = r_{{\\mathrm{{ad}}}} / "
                     f"r_{{\\mathrm{{rp}}}}$ = {_f(m4['q'])} [{_f(m4['main']['interval'][0])}, "
                     f"{_f(m4['main']['interval'][1])}].")
    else:
        lines.append("- M4: not judged (described only).")
    if res["fewer_steps_with_no_loss_degradation"]:
        lines.append("- The note \"Fewer steps with no loss degradation\" may be used: the same target loss in fewer "
                     "steps (tokens x " + _f(m1["main"]["token_ratio"]) + ").")
    lines.append("")
    lines += ["## Notes", ""]
    if NOTE_B_UNTESTED in res["notes"]:
        lines.append("- Claim (b) (adaptive vs ramp) was not tested.")
    if NOTE_ROWS23 in res["notes"]:
        lines.append("- Claim (a)'s A2 (within 10% of the frontier) and claim (b) were not tested.")
    if res["gpu"]["kind"] == "h100":
        lines.append("- The runs used an H100: M1 and M2 compare H100 runs with the A100 frontier of the production "
                     "runs, and M3's times include the GPUs' speed difference; M4 compares runs on one kind.")
    if d["overlap"]:
        lines.append("- With three or more non-selected runs past 1e8 tokens, the runs' data partly overlap "
                     "(the seeds' data orders share files); the intervals assume independence.")
    if d["missing"]:
        lines.append("- Groups without $S_2$ were left out of the frontier and the range.")
    lines.append("- The estimates behind the decisions of the production Figure C runs were not recomputed in another "
                 "process; the estimator was checked before the runs (test t2, three decisions).")
    lines.append("")
    lines += ["## Appendix (figC_appendix_plane, figC_appendix_batches)", "",
              f"Plane: the fixed batches' points $(E_2, S_2)$, {FRONT_PLANE[kind]}, "
              r"$1.1\,F(E)$ dotted, each arm's point with the bar $[L\,F(E), U\,F(E)]$ of its $r$ interval. $q$ is "
              "given in the text, not drawn.",
              "Batches: the batch sequences of the adaptive and ramp runs (seed 2) against tokens, and "
              r"$c_3\,\hat{\mathfrak{B}}_k$ at the adaptive decisions.", ""]
    return "\n".join(lines)


def strip_private(res):
    return {k: v for k, v in res.items() if not k.startswith("_")}


def analyze_command(args):
    inp = IN.read_inputs(args.root, with_vals=True)
    gate = check_gate(args.gate, inp)
    try:
        runs_doc = json.loads(Path(args.runs).read_text())
    except (OSError, ValueError):
        raise StopAndAsk("the runs' summary is not there or does not parse") from None
    rs = check_runs(runs_doc)
    gate_sha = C.sha256_file(Path(args.gate) / "gate.json")
    runs_sha = C.sha256_file(args.runs)
    res = compute_results(inp, gate, rs, gate_sha, runs_sha)
    main_png, main_pdf = draw_main(inp, res, rs)
    plane_png, plane_pdf = draw_plane(inp, res)
    bat_png, bat_pdf = draw_batches(gate, rs)
    files = {"figC_results.json": FA.json_str(strip_private(res)), "figC_main.png": main_png,
             "figC_main.pdf": main_pdf, "figC_appendix_plane.png": plane_png, "figC_appendix_plane.pdf": plane_pdf,
             "figC_appendix_batches.png": bat_png, "figC_appendix_batches.pdf": bat_pdf,
             "figC_captions.md": captions(inp, gate, res)}
    inputs = list(inp["inputs"]) + list(inp["val_inputs"]) + [
        dict(path="<gate>/gate.json", sha256=gate_sha),
        dict(path="<gate>/manifest.json", sha256=C.sha256_file(Path(args.gate) / "manifest.json")),
        dict(path="<runs>", sha256=runs_sha)]
    return RU.write_outputs(args.out, files, inputs)


def parse(argv):
    p = argparse.ArgumentParser(description="exp07 TODO6: Figure C's analysis")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze")
    for k in ("--root", "--gate", "--runs", "--out"):
        a.add_argument(k, required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        shas = analyze_command(args)
    except Exception as e:
        print(f"analyze: stopped ({RU.fail_text(e)})")
        return 1
    RU.report("analyze: complete", shas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
