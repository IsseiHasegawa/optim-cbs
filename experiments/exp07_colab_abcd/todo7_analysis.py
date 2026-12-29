"""exp07 part 20b (the request of 2026-12-29, sec. 4): Figure D's analysis.

    python todo7_analysis.py analyze --root <MyDrive/optim-cbs/exp07> --probe-seqs <probe_seqs.json>
        --reserved-dir <dir> --reserved-json <reserved_files.json> --out <todo7/analysis/<UTC>/>

It reads the inputs again (todo7_inputs.read_inputs) and checks them against every todo7/inputs/**/inputs.json, reads
P1's materials (Figure B's out/P/l3_P1.pt, checked by SHA-256 and against figB_P.json), takes each point's latest
trial, replays the planner on its confirmed records (todo7_records.replay) and checks the records, rebuilds every
arm's crossing and interval from the pieces (todo7_rules.resample_v1 and resample_v2), and writes the ratios, the
verdicts, tables D-1 and D-2, the appendix, Figure D, the appendix figure, the captions' draft and manifest.json into
a new folder. compute_results is the computation without files (part 21b calls it).

The screen gets "analyze: complete" or "analyze: stopped (<type>: <text>)" and the files' names and SHA-256 only. No
output holds the production run_id (paths carry <run> in its place) or a learning rate (a step is written as k).
"""
import argparse
import hashlib
import importlib.util
import io
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
IN6 = _load("todo6_inputs", "exp07_todo6_inputs")
RUN6 = _load("todo6_run", "exp07_todo6_run")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
RC = _load("todo7_records", "exp07_todo7_records")
TI = _load("todo7_inputs", "exp07_todo7_inputs")
ES = _load("todo7_estimates", "exp07_todo7_estimates")
StopAndAsk = IN6.StopAndAsk

RESULTS_FORMAT = "exp07-todo7-figD-results-1"
MANIFEST_FORMAT = "exp07-todo7-figD-manifest-1"
TOOL_START = ("todo7_analysis.py", "todo7_estimates.py", "todo7_records.py", "todo7_rules.py", "todo7_compute.py",
              "todo7_inputs.py")
LOAD_RE = re.compile(r"""_load\(\s*["']([A-Za-z0-9_]+)["']""")
PT_SUFFIX = "out/P/l3_P1.pt"
PROBE_N = 8192
REL_TOL = 1e-9
MEASURED = ("measured", "stopped_extending")
MAIN, BASE, CONTROL = "beta0.95", "beta0", "control"
TABLE_ARMS = CP.ARMS  # beta0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, control
OTHER_ARMS = ("beta0.5", "beta0.8", "beta0.9", "beta0.98", "beta0.99")
PLOT_BETAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99)
BETA_ARMS = tuple(a for a in CP.ARMS if a != CONTROL)

W_MATCH = "予測と合う"
W_CONSISTENT = "予測と矛盾しない（精度不足）"
W_LARGER = "予測より大きい"
W_SMALLER = "予測より小さい"
W_INDIST = "区別できない"
W_NONE = "判定できない"
WORDS = (W_MATCH, W_CONSISTENT, W_LARGER, W_SMALLER, W_INDIST, W_NONE)
LARGER_NOTE = "（βによる下がり方が予測より小さい）"
CTRL_BIAS = "手順の偏りがある"
CTRL_OK = "手順の偏りは見えない"
CTRL_IMPRECISE = "手順の確かめは精度不足"
CTRL_NONE = "手順を確かめられない"
CTRL_CASE = {CTRL_BIAS: 1, CTRL_OK: 2, CTRL_IMPRECISE: 3, CTRL_NONE: 4}
NOTE_BIAS = "手順の偏りを含む"
NOTE_IMPRECISE = "手順の確かめは精度不足"
REPORT_KAPPA = "κ_wだけでは説明できない"
REPORT_NOT_PROC = "外れは手順ではなく、非Gaussianや実装による可能性が高い（どちらかは分けない）"
REPORT_UNSPLIT = "原因が手順かどうかは分けない"
STATUS_TEXT = dict(cap_unmeasured="上限で測れなかった", unbuildable="格子が作れない", not_included="入れていない",
                   dropped="外した（上限）")
STATUS_EN = dict(cap_unmeasured="not measured within the cap", unbuildable="the arm's grid cannot be made",
                 not_included="not included", dropped="dropped at the cap")
# case 4 of the control arm (Figure D v3.1 sec. 5 5; the part 20c request sec. 2): the reasons, looked at in this order
CTRL_WHY_ARM = "対照の腕が測られていない"
CTRL_WHY_ARM_OUT = "対照の腕の交差が格子の外"
CTRL_WHY_BASE = "beta0が測られていない"
CTRL_WHY_BASE_OUT = "beta0の交差が格子の外"
CTRL_WHY_EN = {CTRL_WHY_ARM: "the control arm was not measured",
               CTRL_WHY_ARM_OUT: "the control arm's crossing is outside the measured grid",
               CTRL_WHY_BASE: "β = 0 was not measured",
               CTRL_WHY_BASE_OUT: "the β = 0 crossing is outside the measured grid"}
LOW, HIGH = 2.0 / 3.0, 3.0 / 2.0
D2_SENTENCE = ("推定量・$\\kappa_w$・原稿の正否の根拠にしない（$\\kappa_w$は重みを止めた1歩の量で、学習全体のCBSは1歩の"
               "解析の外にある。原稿の8節）")
V2_SENTENCE = "$B^{(1)}$の一致は$B^{\\mathrm{loc}}$の証拠ではない（図D v3.1の2.3節）"
NO_FIGB = "図Bの推定がない"
NO_FIGB_EN = "there is no Figure B estimate"


def tok(x):
    """Sequences to tokens (0 and +inf kept)."""
    return None if x is None else x * CP.SEQ_TOKENS


# ----------------------------------------------------------------------------- 4.1: inputs, materials, records

def inputs_text(inp):
    return C.json_text(FE.jsonable(TI.inputs_record(inp)))


def check_inputs_json(root, inp):
    """Every <root>/todo7/inputs/**/inputs.json must be the inputs read now, compared as text. Returns their paths
    (from <root>) and SHA-256."""
    base = Path(root) / "todo7" / "inputs"
    found = sorted(base.rglob("inputs.json")) if base.is_dir() else []
    if not found:
        raise StopAndAsk("todo7/inputs/ holds no inputs.json")
    want = inputs_text(inp)
    out = []
    for f in found:
        if f.read_text() != want:
            raise StopAndAsk(f"{IN6.rel_path(root, f)} is not the inputs read now")
        out.append(dict(path=IN6.rel_path(root, f), sha256=C.sha256_file(f)))
    return out


def p1_record(inp):
    return inp["P"][TI.LINE]["P1"]


def read_materials(root, inp):
    """P1's materials (None when P1 has a why): the bytes checked against read_inputs' SHA-256, torch.load'ed, and
    checked against figB_P.json's items."""
    p1 = p1_record(inp)
    if p1["why"] is not None:
        return None
    rows = [f for f in inp["files"] if f["path"].endswith(PT_SUFFIX)]
    if len(rows) != 1:
        raise StopAndAsk(f"read_inputs' files do not name {PT_SUFFIX} once")
    path = Path(root) / rows[0]["path"]
    try:
        data = path.read_bytes()
    except OSError as e:
        raise StopAndAsk(f"{PT_SUFFIX} could not be read ({type(e).__name__})") from None
    if hashlib.sha256(data).hexdigest() != rows[0]["sha256"]:
        raise StopAndAsk(f"{PT_SUFFIX}'s SHA-256 is not read_inputs'")
    import torch
    try:
        mats = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:
        raise StopAndAsk(f"torch.load refused {PT_SUFFIX} ({type(e).__name__})") from None
    run = mats.get("run") if isinstance(mats, dict) else None
    if not isinstance(run, dict) or not isinstance(mats.get("matrices"), dict):
        raise StopAndAsk(f"{PT_SUFFIX} has no run and matrices")
    items = p1["items"]
    checks = (("names", run.get("names") == ES.NAMES), ("polar", run.get("polar") == "ns5"),
              ("n", run.get("n") == PROBE_N), ("K", run.get("K") == items.get("K_ck")))
    for key, ok in checks:
        if not ok:
            raise StopAndAsk(f"{PT_SUFFIX}: run.{key} is not the expected one")
    try:
        got = FE.composites(mats)["versions"]["main"]["A"]["U"]["token"]
    except Exception as e:
        raise StopAndAsk(f"figb_estimate.composites refused P1's materials ({type(e).__name__})") from None
    want = FB.num(items["main_A_U"]["token"])
    same = (got == INF and want == INF) or (math.isfinite(got) and math.isfinite(want) and
                                            abs(got - want) <= REL_TOL * abs(want))
    if not same:
        raise StopAndAsk(f"{PT_SUFFIX}: composites' main_A_U token is not figB_P.json's")
    return mats


def check_items(inp):
    """4.1 check 5: items.main_A_U of todo5_figb.point_values' form and a positive integer K_ck."""
    p1 = p1_record(inp)
    if p1["why"] is not None:
        return None
    items = p1["items"]
    m = items.get("main_A_U")
    ok = isinstance(m, dict) and isinstance(m.get("nonfinite"), bool)
    if ok:
        try:
            m = dict(m, token=FB.num(m["token"]), bnd_tau0p9=FB.num(m["bnd_tau0p9"]))
        except (KeyError, ValueError):
            ok = False
    if not ok:
        raise StopAndAsk("figB_P.json: lines/[line=3]/P1/items/main_A_U is not of point_values' form")
    K = items.get("K_ck")
    if not (isinstance(K, int) and not isinstance(K, bool) and K > 0):
        raise StopAndAsk("figB_P.json: lines/[line=3]/P1/items/K_ck is not a positive integer")
    return dict(main_A_U=m, K_ck=K)


def latest_trial(pd, point):
    nums = [int(p.name[1:]) for p in pd.iterdir() if p.is_dir() and re.fullmatch(r"a[1-9][0-9]*", p.name)]
    if not nums:
        raise StopAndAsk(f"{point}: no trial folder")
    return max(nums)


def point_ctx(q, trial, inp, p1_decisions=None):
    tag = "P1" if q == 1 else "P2"
    return RC.make_point_ctx(q=q, trial=trial, lr=None, measure=inp["measure"][tag], env={}, measurement_files=[],
                             cap_s=R.CAP_S, p1_decisions=p1_decisions,
                             p2_by_input=bool(inp["measure"]["P2"]["ok"]) if q == 1 else False)


def p1_refs(decisions):
    return [d for d in decisions if d["doc"]["kind"] in RC.P1_KINDS_FOR_P2]


def read_point(root, q, inp, p1_decisions=None):
    point = RC.POINT_NAMES[q]
    pd = RC.point_dir(root, point)
    if not pd.is_dir():
        return None
    trial = latest_trial(pd, point)
    recs = RC.load_records(pd, trial, None)
    for d in recs["decisions"]:
        for ref in d["doc"]["inputs"].get("pieces") or []:
            e = recs["pieces"].get(ref["name"])
            if e is None or e["sha256"] != ref["sha256"]:
                raise StopAndAsk(f"{point}: decision {d['doc']['number']}'s piece {ref['name']} is not there with its "
                                 f"SHA-256")
    ctx = point_ctx(q, trial, inp, p1_decisions)
    rp = RC.replay(ctx, recs["pieces"], recs["decisions"])
    if not (rp["same"] and rp["ended"]):
        raise StopAndAsk(f"{point}: the planner replayed on the records is not the same to its end")
    return dict(point=point, q=q, trial=trial, pieces=recs["pieces"], decisions=recs["decisions"],
                inherited=recs["inherited"], replay=rp, summary=rp["summary"])


def p2_missing_reason(inp, s1):
    """Why P2 has no folder, in _p2_gate's order; StopAndAsk when P2 should have been measured."""
    if not inp["measure"]["P2"]["ok"]:
        return "input"
    if s1["unmeasurable"] is not None:
        return "p1_unmeasurable"
    if s1["end"] == "cap_reached":
        return "p1_cap_reached"
    if "x" not in s1["_last_include"]:
        return "x_not_included"
    if "x" in s1["dropped"]:
        return "x_dropped"
    raise StopAndAsk("P2 should have been measured but its point folder is not there")


def _last_include(rec):
    incs = [d["doc"] for d in rec["decisions"] if d["doc"]["kind"] == "include"]
    return list(RC.unjson(incs[-1]["value"])["included"]) if incs else []


def gpu_check(recs):
    """4.1 check 4: every piece's gpu_name of one kind (a100 or h100) over P1 and P2."""
    names = sorted({e["gpu_name"] for r in recs if r is not None for e in r["summary"]["env"]})
    if not names:
        return dict(names=[], kind=None)
    kinds = set()
    for n in names:
        k = RUN6.figcd_gpu_kind(n)
        if k is None:
            raise StopAndAsk("a piece's gpu_name is not a known A100 or H100 name")
        kinds.add(k)
    if len(kinds) != 1:
        raise StopAndAsk("the pieces' GPUs are of more than one kind")
    return dict(names=names, kind=kinds.pop())


def collect_records(root, inp):
    """The records of P1 and P2 with 4.1's checks: {"P1", "P2" (None when no folder), "P2_missing" (reason or None),
    "gpu"}."""
    p1 = read_point(root, 1, inp)
    if p1 is None:
        raise StopAndAsk(f"{RC.POINT_NAMES[1]}: the point folder is not there")
    refs = p1_refs(p1["decisions"])
    p2 = read_point(root, 2, inp, refs)
    missing = None
    if p2 is None:
        s1 = dict(p1["summary"], _last_include=_last_include(p1))
        missing = p2_missing_reason(inp, s1)
    else:
        first = p2["decisions"][0]["doc"] if p2["decisions"] else None
        got = None if first is None else first["inputs"].get("p1_decisions")
        want = [dict(name=d["name"], sha256=d["sha256"]) for d in refs]
        if got != want:
            raise StopAndAsk(f"{RC.POINT_NAMES[2]}: the first decision's p1_decisions are not P1's records")
    return dict(P1=p1, P2=p2, P2_missing=missing, gpu=gpu_check([p1, p2]))


# ----------------------------------------------------------------------------- 4.2: crossings and intervals

def _small_batch(res):
    pts = res["points"]
    if res["crossing"] == "inside":
        i = res["pair"]
        return pts[i - 1][0] < 4 or pts[i][0] < 4
    if res["crossing"] == "below":
        return pts[0][0] < 4
    return False


def _arm_out(res, status, extra):
    out = dict(status=status, crossing=res["crossing"], value=res["value"], value_token=tok(res["value"]),
               lower=res["lower"], upper=res["upper"], lower_token=tok(res["lower"]), upper_token=tok(res["upper"]),
               frac_below=res["frac_below"], frac_above=res["frac_above"], points=res["points"],
               after_below=res["after_below"], drops=res["drops"], pair=res["pair"], tau=res["tau"],
               n_hist=res["n_hist"], crossings=res["crossings"])
    marks = []
    if status == "stopped_extending":
        marks.append("stopped_extending")
    if res["after_below"]:
        marks.append("after_below")
    if res["drops"]:
        marks.append("drops")
    if _small_batch(res):
        marks.append("batch_below_4_sequences")
    out.update(extra)
    out["marks"] = marks + extra.get("step_marks", [])
    return out


def entries_of(rec, arm):
    return [(b, [rec["pieces"][n] for n in arm["pieces"][b]]) for b in sorted(arm["points"])]


def arm_v1(rec, tag, n_hist):
    s = rec["summary"]
    arm = s["arms"].get(tag)
    if arm is None:
        return None
    if arm["status"] not in MEASURED:
        return dict(status=arm["status"])
    grid = s["grid"]
    pts = [(b, RC.progress_rows(es, s["L"], len(grid))) for b, es in entries_of(rec, arm)]
    res = R.resample_v1(rec["q"], pts, n_hist, s["dsi"], s["tau"]["tau"])
    extra = dict(chosen=res["chosen"], chosen_k=[grid[i] for i in res["chosen"]], n_cand=res["n_cand"],
                 step_marks=R.main_step_marks(res))
    return _arm_out(res, arm["status"], extra)


def arm_v2(rec, tag):
    s = rec["summary"]
    arm = s["arms"].get(tag)
    if arm is None:
        return None
    if arm["status"] not in MEASURED:
        return dict(status=arm["status"])
    pts = [(b, RC.alpha_rows(es)) for b, es in entries_of(rec, arm)]
    res = R.resample_v2(rec["q"], pts, s["a_inf"])
    return _arm_out(res, arm["status"], {})


def measured(a):
    return a is not None and a.get("status") in MEASURED


def ratio(arm, base, kappa):
    """r = B(arm) / B(beta0) (point and interval from the same resample numbers) and r / kappa."""
    pt, why = R.ratio_point(arm["value"], base["value"])
    lo, up = R.ratio_interval(arm["crossings"], base["crossings"])
    return dict(point=pt, point_reason=why, lower=lo, upper=up, kappa=kappa,
                point_over_kappa=None if pt is None else pt / kappa, lower_over_kappa=lo / kappa,
                upper_over_kappa=up / kappa, precise=bool(LOW <= lo / kappa and up / kappa <= HIGH))


# ----------------------------------------------------------------------------- 4.4: verdicts and words

def verdict(L, U, kappa):
    """sec. 5 3 of Figure D v3.1, ends included."""
    if L <= kappa <= U and L <= 1 <= U:
        return W_INDIST
    if L <= kappa <= U:
        return W_MATCH if (LOW <= L / kappa and U / kappa <= HIGH) else W_CONSISTENT
    if L > kappa:
        return W_LARGER
    return W_SMALLER


def control_reason(ctrl_arm, base96):
    """Case 4's reason, the first that holds in this order, or None (then the interval decides cases 1 to 3): the
    control arm is not measured (measured or stopped_extending), its point crossing is not inside, beta0 (96
    histories) is not measured, beta0's point crossing is not inside."""
    if not measured(ctrl_arm):
        return CTRL_WHY_ARM
    if ctrl_arm.get("crossing") != "inside":
        return CTRL_WHY_ARM_OUT
    if not measured(base96):
        return CTRL_WHY_BASE
    if base96.get("crossing") != "inside":
        return CTRL_WHY_BASE_OUT
    return None


def control_reading(r, reason=None):
    """Case 4 when control_reason gave a reason or there is no ratio (None); otherwise the ratio's interval gives
    cases 1 to 3."""
    if reason is not None or r is None:
        return CTRL_NONE
    k = CP.KAPPA[CONTROL]
    L, U = r["lower"], r["upper"]
    if not (L <= k <= U):
        return CTRL_BIAS
    if LOW <= L / k and U / k <= HIGH:
        return CTRL_OK
    return CTRL_IMPRECISE


def main_note(ctrl):
    case = CTRL_CASE[ctrl]
    return NOTE_BIAS if case == 1 else (NOTE_IMPRECISE if case in (3, 4) else None)


def main_text(word, ctrl):
    if word is None:
        return None
    note = None if word == W_NONE else main_note(ctrl)
    return word if note is None else f"{word}（{note}）"


def claim(word, ctrl):
    if word == W_MATCH and CTRL_CASE[ctrl] == 2:
        return dict(value=True, reason=None)
    if word != W_MATCH:
        return dict(value=False, reason="beta0.95's verdict is not 予測と合う")
    return dict(value=False, reason="the control arm's reading is not 手順の偏りは見えない")


def report_sentences(word, ctrl):
    if word not in (W_LARGER, W_SMALLER):
        return []
    case = CTRL_CASE[ctrl]
    out = [REPORT_KAPPA]
    if case == 2:
        out.append(REPORT_NOT_PROC)
    elif case in (3, 4):
        out.append(REPORT_UNSPLIT)
    return out


def counts(words, statuses):
    """The other betas' words and the statuses of those not measured."""
    w, s = {}, {}
    for a in OTHER_ARMS:
        if words.get(a) is not None:
            w[words[a]] = w.get(words[a], 0) + 1
        elif statuses.get(a) is not None:
            s[statuses[a]] = s.get(statuses[a], 0) + 1
    return dict(words={k: w[k] for k in WORDS if k in w}, statuses={k: s[k] for k in sorted(s)})


def shape(values):
    """values: [(beta, crossing value)] of the measured betas (0 and +inf as they are). Strictly decreasing, or the
    first pair that is not."""
    vs = sorted(values)
    if len(vs) < 2:
        return dict(decreasing=None, first_not=None, reason="fewer than two betas were measured")
    for (b0, v0), (b1, v1) in zip(vs, vs[1:]):
        if not v1 < v0:
            return dict(decreasing=False, first_not=[b0, b1], reason=None)
    return dict(decreasing=True, first_not=None, reason=None)


def beta_of(arm):
    return CP.BETA[arm]


# ----------------------------------------------------------------------------- compute_results

def p1_results(rec):
    s = rec["summary"]
    um = s["unmeasurable"]
    arms, base48 = {}, None
    if um is None:
        for a in CP.ARMS:
            arms[f"v1:{a}"] = arm_v1(rec, f"v1:{a}", 96 if a in R.MAIN_ARMS else 48)
        if measured(arms["v1:beta0"]):
            base48 = arm_v1(rec, "v1:beta0", 48)
        for a in R.ITEM_ARMS["viii"]:
            arms[f"v2:{a}"] = arm_v2(rec, f"v2:{a}")
    base96 = arms.get("v1:beta0")
    ratios, words, statuses, reasons = {}, {}, {}, {}
    for a in CP.ARMS:
        if a == BASE:
            continue
        if um is not None:
            words[a] = W_NONE
            reasons[a] = um.get("reason")
            continue
        r = arms[f"v1:{a}"]
        if not measured(r):
            statuses[a] = None if r is None else r["status"]
            continue
        if not measured(base96):
            ratios[a] = None
            words[a] = None if a == CONTROL else W_NONE
            reasons[a] = "beta0 was not measured: no ratio"
            continue
        base = base96 if a in R.MAIN_ARMS else base48
        ratios[a] = ratio(r, base, CP.KAPPA[a])
        ratios[a]["denominator_n_hist"] = base["n_hist"]
        if a != CONTROL:
            words[a] = verdict(ratios[a]["lower"], ratios[a]["upper"], CP.KAPPA[a])
    ctrl_reason = control_reason(arms.get(f"v1:{CONTROL}"), base96)
    ctrl = control_reading(ratios.get(CONTROL), ctrl_reason)
    main_word = words.get(MAIN)
    main_reason = None
    if main_word is None:
        st = statuses.get(MAIN)
        main_reason = STATUS_TEXT.get(st, st) if st is not None else reasons.get(MAIN)
    vals = []
    if um is None:
        for a in BETA_ARMS:
            if measured(arms[f"v1:{a}"]):
                vals.append((beta_of(a), arms[f"v1:{a}"]["value"]))
    return dict(point=s["point"], end=s["end"], unmeasurable=um, arms=arms, beta0_48=base48, ratios=ratios,
                words=words, word_reasons=reasons, statuses=statuses, control=ctrl,
                control_case=CTRL_CASE[ctrl], control_reason=ctrl_reason, main=dict(word=main_word, text=main_text(main_word, ctrl),
                                                        note=None if main_word in (None, W_NONE) else
                                                        main_note(ctrl), reason=main_reason),
                claim=claim(main_word, ctrl), report=report_sentences(main_word, ctrl),
                counts=counts(words, statuses), shape=shape(vals))


def p2_results(rec, missing):
    if rec is None:
        return dict(measured=False, reason=missing, arms={}, ratio=None)
    s = rec["summary"]
    done = s["done"] or {}
    out = dict(measured=bool(done.get("measured")), end=s["end"], unmeasurable=s["unmeasurable"],
               reason=done.get("reason"), input_why=done.get("input_why"), arms={}, ratio=None)
    if s["unmeasurable"] is None and s["arms"]:
        for a in ("beta0", "beta0.95"):
            out["arms"][f"v1:{a}"] = arm_v1(rec, f"v1:{a}", 48)
        b, m = out["arms"].get("v1:beta0"), out["arms"].get("v1:beta0.95")
        if measured(b) and measured(m):
            out["ratio"] = ratio(m, b, CP.KAPPA[MAIN])
    return out


def estimator_columns(inp, items, rec, p1, materials):
    """3.3 (kappa only, over the local value) and 3.4 (the NS5-constant ratios) per arm."""
    s = rec["summary"]
    tau = (s.get("tau") or {}).get("tau", R.TAU)
    kap, comp = {}, {}
    if items is None:
        for a in CP.ARMS:
            kap[a] = dict(estimate=None, reason=NO_FIGB, reason_en=NO_FIGB_EN, point=None, lower=None, upper=None)
            comp[a] = dict(value=None, reason=NO_FIGB)
        return dict(kappa_only=kap, composite=comp, tau=tau)
    for a in CP.ARMS:
        e = ES.kappa_only_estimate(items["main_A_U"], items["K_ck"], CP.KAPPA[a], tau)
        arm = p1["arms"].get(f"v1:{a}")
        row = dict(estimate=e["value"], reason=e["reason"], reason_en=NO_FIGB_EN if e["reason"] == NO_FIGB
                   else e["reason"], point=None, lower=None, upper=None)
        if e["value"] is not None:
            if measured(arm):
                row.update(ES.estimate_over_local(e["value"], arm["value_token"], arm["lower_token"],
                                                  arm["upper_token"]))
            else:
                row["reason"], row["reason_en"] = no_local_reason(a, p1["unmeasurable"], arm)
        if row["point"] is None and row["reason"] is None:
            raise StopAndAsk(f"{a}: the κ-only column has no local value and no reason")
        kap[a] = row
    if materials is None:
        comp = {a: dict(value=None, reason=NO_FIGB) for a in CP.ARMS}
    else:
        cba = {}
        for a in CP.ARMS:
            name = (s.get("constants") or {}).get(a)
            cba[a] = None if name is None else ES.check_block_constants(RC.block_constants_of(rec["pieces"][name]))
        got = ES.composite_ratios(materials, cba)
        comp = {a: dict(value=got[a]["value"], reason=got[a]["reason"]) for a in CP.ARMS}
    return dict(kappa_only=kap, composite=comp, tau=tau)


def no_local_reason(arm_name, um, arm):
    """(Japanese, English) of why an arm has no local value for the κ-only column: P1 not measurable, or the arm's
    status (STATUS_TEXT); StopAndAsk when neither is known."""
    if um is not None:
        return f"P1では測れない（{um.get('reason')}）", f"not measurable at P1 ({um.get('reason')})"
    st = None if arm is None else arm.get("status")
    if st in STATUS_TEXT:
        return STATUS_TEXT[st], STATUS_EN[st]
    raise StopAndAsk(f"{arm_name}: the arm has no local value and its status is not known")


def table_d2(inp):
    rows = {}
    for line in (2, 3):
        rows[line] = dict(fit=inp["fits"][line], windows={v: {k: inp["windows"][line][v].get(k) for k in
                                                              ("mean", "status", "why", "marks")}
                                                          for v in FB.WINDOW_VERSIONS})

    def rat(x, y, sx=None, sy=None):
        if sx not in (None, "computed") or sy not in (None, "computed"):
            return dict(value=None, reason="a window's status is not computed")
        x = None if x is None else IN6.jnum(x, "table D-2")
        y = None if y is None else IN6.jnum(y, "table D-2")
        if not (ES.finite_pos(x) and ES.finite_pos(y)):
            return dict(value=None, reason="a side is null or not a positive finite number")
        return dict(value=x / y, reason=None)
    ratio_row = dict(B_crit=rat(rows[3]["fit"]["B_crit"], rows[2]["fit"]["B_crit"]),
                     windows={v: rat(rows[3]["windows"][v]["mean"], rows[2]["windows"][v]["mean"],
                                     rows[3]["windows"][v]["status"], rows[2]["windows"][v]["status"])
                              for v in FB.WINDOW_VERSIONS})
    return dict(line2=rows[2], line3=rows[3], ratio=ratio_row, sentence=D2_SENTENCE)


def appendix(rec, p1, p2):
    s = rec["summary"]
    b, m = p1["arms"].get("v2:beta0"), p1["arms"].get("v2:beta0.95")
    v2 = dict(beta0=b, beta095=m, ratio=None, kappa=CP.KAPPA[MAIN], reason=None, sentence=V2_SENTENCE)
    if measured(b) and measured(m):
        pt, why = R.ratio_point(m["value"], b["value"])
        lo, up = R.ratio_interval(m["crossings"], b["crossings"])
        v2["ratio"] = dict(point=pt, point_reason=why, lower=lo, upper=up)
    else:
        b1 = s.get("b1hat") or {}
        if "v2_unmeasurable" in (b1.get("marks") or []):
            v2["reason"] = "v2_unmeasurable"
        elif s["unmeasurable"] is not None:
            v2["reason"] = "P1 is not measurable"
        else:
            v2["reason"] = ", ".join(f"{t}: {x['status']}" for t, x in (("beta0", b), ("beta0.95", m))
                                     if x is not None and not measured(x)) or "not measured"
    rtab = []
    for pname, res in (("P1", p1), ("P2", p2)):
        for tag, a in res["arms"].items():
            if tag.startswith("v1:") and measured(a):
                rtab.append(dict(point=pname, arm=tag[3:], n_hist=a["n_hist"], rows=[
                    dict(b=bb, R=RR, k=a["chosen_k"][j]) for j, (bb, RR) in enumerate(a["points"])], marks=a["marks"]))
        if pname == "P1" and measured(p1.get("beta0_48")):
            a = p1["beta0_48"]
            rtab.append(dict(point="P1", arm="beta0", n_hist=48, rows=[
                dict(b=bb, R=RR, k=a["chosen_k"][j]) for j, (bb, RR) in enumerate(a["points"])], marks=a["marks"]))
    t = s.get("tau")
    search = None
    if t is not None:
        cands = t["candidates"]
        search = dict(points=[dict(b=p[0], R=p[1], k=cands[p[2]]) for p in t["points"]], s_hat=t["s_hat"],
                      s_hat_points=t["s_hat_points"], tau=t["tau"])
    prep = dict(eta_star=None if s.get("eta_star") is None else dict(k=s["eta_star"]["value"]["k_star"],
                                                                     marks=s["eta_star"]["marks"]),
                grid_version=s.get("grid_version"), grid_marks=s.get("grid_marks"), grid=s.get("grid"),
                b1hat_marks=None if s.get("b1hat") is None else s["b1hat"]["marks"])
    return dict(v2=v2, R_table=rtab, search=search, preparation=prep)


def summary_record(rec):
    """A point's summary for the results (no value is left out; it holds no run_id or learning rate)."""
    if rec is None:
        return None
    s = rec["summary"]
    return dict(s, trial=rec["trial"], inherited=list(rec["inherited"]),
                arms={t: dict(status=a["status"], points=a["points"], pieces={str(b): v for b, v in a["pieces"].items()},
                              **({"n_hist": a["n_hist"]} if "n_hist" in a else {})) for t, a in s["arms"].items()})


def inputs_summary(inp):
    rid = inp["_run_id"]
    rec = TI.inputs_record(inp)
    return redact(rec, rid)


def redact(x, rid):
    if isinstance(x, str):
        return x.replace(rid, "<run>")
    if isinstance(x, dict):
        return {redact(k, rid): redact(v, rid) for k, v in x.items()}
    if isinstance(x, list):
        return [redact(v, rid) for v in x]
    return x


def compute_results(inp, records, materials):
    """4.2 to 4.8 from read_inputs' result, collect_records' result and P1's materials (None without them)."""
    rec1, rec2 = records["P1"], records["P2"]
    items = check_items(inp)
    p1 = p1_results(rec1)
    p2 = p2_results(rec2, records["P2_missing"])
    s1 = rec1["summary"]
    est = estimator_columns(inp, items, rec1, p1, materials)
    t = s1.get("tau")
    return dict(format=RESULTS_FORMAT, inputs=inputs_summary(inp), gpu=records["gpu"],
                points=dict(P1=summary_record(rec1), P2=summary_record(rec2)), P2_missing=records["P2_missing"],
                tau=None if t is None else t["tau"], s_hat=None if t is None else t["s_hat"], P1=p1, P2=p2,
                estimators=est, table_d2=table_d2(inp), appendix=appendix(rec1, p1, p2),
                pre_probe=inp["pre_probe"])


# ----------------------------------------------------------------------------- tables (Markdown)

def f4(x):
    if x is None:
        return "null"
    if x == INF:
        return "+∞"
    if x == 0:
        return "0"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.4g}"


def f5(x):
    return "null" if x is None else f"{x:.5g}"


def iv(lo, up):
    return f"[{f4(lo)}, {f4(up)}]"


def tau_label(tau):
    return f"{tau:g}"


def table_d1_rows(res):
    p1, est = res["P1"], res["estimators"]
    rows = []
    for a in TABLE_ARMS:
        arm = p1["arms"].get(f"v1:{a}")
        k_only, comp = est["kappa_only"][a], est["composite"][a]
        row = dict(arm=a, K=CP.K_OF[a], kappa=CP.KAPPA[a])
        if measured(arm):
            row["B"] = f"{f4(arm['value_token'])} {iv(arm['lower_token'], arm['upper_token'])}"
            row["marks"] = arm["marks"] + [f"out_below={f4(arm['frac_below'])}", f"out_above={f4(arm['frac_above'])}"]
        else:
            row["B"] = "-"
            row["marks"] = []
        r = p1["ratios"].get(a)
        if a == BASE:
            row.update(r="—（基準）", r_over_kappa="—（基準）", precise="-", word="—（基準）")
        elif r is not None:
            row.update(r=f"{f4(r['point'])} {iv(r['lower'], r['upper'])}",
                       r_over_kappa=f"{f4(r['point_over_kappa'])} {iv(r['lower_over_kappa'], r['upper_over_kappa'])}",
                       precise="入る" if r["precise"] else "入らない")
            row["word"] = control_text(p1) if a == CONTROL else (p1["words"][a] + (LARGER_NOTE if p1["words"][a] ==
                                                                                  W_LARGER else ""))
        else:
            row.update(r="-", r_over_kappa="-", precise="-")
            if a == CONTROL:
                row["word"] = control_text(p1)
            elif p1["words"].get(a) is not None:
                row["word"] = p1["words"][a]
            else:
                st = p1["statuses"].get(a)
                row["word"] = STATUS_TEXT.get(st, st or "-")
        if a == MAIN and p1["main"]["text"] is not None:
            w = p1["main"]["text"]
            row["word"] = w + (LARGER_NOTE if p1["main"]["word"] == W_LARGER else "")
        row["kappa_only"] = (f"{f4(k_only['point'])} {iv(k_only['lower'], k_only['upper'])}"
                             if k_only["point"] is not None else f"null（{k_only['reason']}）")
        row["composite"] = f4(comp["value"]) if comp["value"] is not None else f"null（{comp['reason']}）"
        rows.append(row)
    return rows


def control_text(p1):
    """The control arm's reading, with case 4's reason in brackets."""
    why = p1.get("control_reason")
    return p1["control"] if why is None else f"{p1['control']}（{why}）"


def tables_md(res):
    p1, p2 = res["P1"], res["P2"]
    tau = res["tau"] if res["tau"] is not None else R.TAU
    L = []
    L.append("# 図D：表D-1・表D-2・付録の表")
    L.append("")
    L.append(f"## 表D-1（P1、τ = {tau_label(tau)}）")
    L.append("")
    if p1["unmeasurable"] is not None:
        L.append(f"P1では測れない（理由：{p1['unmeasurable'].get('reason')}）。全部のβを「{W_NONE}」とする。")
        L.append("")
    L.append(f"| 腕 | K | κ_{{β,K}} | B^loc_{tau_label(tau)}（token、95%区間） | r（区間） | r/κ（区間） | 精度の条件 "
             "| 判定 | 印 | κだけ換算した推定量（NS5の定数はP1の線3のまま）と局所の値の比 | NS5の定数を含めた推定量の比率 |")
    L.append("|" + "---|" * 11)
    for row in table_d1_rows(res):
        L.append(f"| {row['arm']} | {row['K']} | {f5(row['kappa'])} | {row['B']} | {row['r']} | {row['r_over_kappa']} "
                 f"| {row['precise']} | {row['word']} | {', '.join(row['marks']) or '-'} | {row['kappa_only']} "
                 f"| {row['composite']} |")
    L.append("")
    m = p1["main"]
    L.append(f"- 主の比べ（β = 0.95）：{m['text'] if m['text'] is not None else 'なし（' + str(m['reason']) + '）'}")
    L.append(f"- 対照の腕：{p1['control']}")
    c = p1["claim"]
    L.append(f"- 図の主張：{'真' if c['value'] else '偽'}" + ("" if c["reason"] is None else f"（{c['reason']}）"))
    L.append(f"- 報告の文：{' '.join(p1['report']) if p1['report'] else 'なし'}")
    cn = p1["counts"]
    L.append("- ほかのβの判定の数：" + (", ".join(f"{k} {v}" for k, v in cn["words"].items()) or "なし")
             + "；測られなかったβ：" + (", ".join(f"{STATUS_TEXT.get(k, k)} {v}" for k, v in cn["statuses"].items())
                                       or "なし"))
    sh = p1["shape"]
    if sh["decreasing"] is None:
        L.append(f"- 形：記述できない（{sh['reason']}）")
    else:
        L.append("- 形：" + ("βとともに狭義に下がり続ける" if sh["decreasing"] else
                            f"下がり続けない（最初に下がらなかった組：β = {sh['first_not'][0]:g}→{sh['first_not'][1]:g}）"))
    L.append(f"- τ：{tau_label(tau)}" + ("（τ_fbを使った。縦軸の名前もこのτにした）" if tau != R.TAU else ""))
    L.append(f"- ŝ：{f4(res['s_hat'])}（判定には使わない）")
    L.append(f"- GPU：{', '.join(res['gpu']['names']) or 'なし'}（種類：{res['gpu']['kind']}）")
    L.append("")
    L.append("### P2（記述だけ）")
    L.append("")
    if not p2["measured"] and not p2["arms"]:
        L.append(f"P2は測られていない（理由：{p2['reason']}）。")
    else:
        if p2.get("end") != "done" or p2.get("unmeasurable") is not None or not p2["measured"]:
            L.append(f"終わり方：{p2.get('end')}、unmeasurable：{p2.get('unmeasurable')}、done：{p2.get('reason')}")
        for tag in ("v1:beta0", "v1:beta0.95"):
            a = p2["arms"].get(tag)
            if measured(a):
                L.append(f"- {tag[3:]}（48本）：{f4(a['value_token'])} {iv(a['lower_token'], a['upper_token'])}")
            elif a is not None:
                L.append(f"- {tag[3:]}：{STATUS_TEXT.get(a['status'], a['status'])}")
        r = p2["ratio"]
        if r is not None:
            L.append(f"- r：{f4(r['point'])} {iv(r['lower'], r['upper'])}、r/κ：{f4(r['point_over_kappa'])} "
                     f"{iv(r['lower_over_kappa'], r['upper_over_kappa'])}")
    t2 = (res["points"].get("P2") or {}).get("tau")
    if t2 is not None:
        L.append(f"- P2で使ったτ：{tau_label(t2['tau'])}")
    L.append("")
    d2 = res["table_d2"]
    L.append("## 表D-2（記述だけ）")
    L.append("")
    L.append("| 行 | B_crit | 区間 | 印 | " + " | ".join(f"{v}（mean, status, why, marks）" for v in FB.WINDOW_VERSIONS)
             + " |")
    L.append("|" + "---|" * (4 + len(FB.WINDOW_VERSIONS)))
    for name, key in (("線2（β = 0）", "line2"), ("線3（β = 0.95）", "line3")):
        r = d2[key]
        fit = r["fit"]
        ivl = fit["interval"]
        ivs = "null" if ivl is None else (iv(*ivl) if isinstance(ivl, list) and len(ivl) == 2 else str(ivl))
        ws = " | ".join(f"{f4(_jn(r['windows'][v]['mean']))}, {r['windows'][v]['status']}, {r['windows'][v]['why']}, "
                        f"{r['windows'][v]['marks']}" for v in FB.WINDOW_VERSIONS)
        L.append(f"| {name} | {f4(fit['B_crit'])} | {ivs} | {fit['marks']} | {ws} |")
    rr = d2["ratio"]
    ws = " | ".join(_rat_text(rr["windows"][v]) for v in FB.WINDOW_VERSIONS)
    L.append(f"| 比（線3÷線2） | {_rat_text(rr['B_crit'])} | - | - | {ws} |")
    L.append("")
    L.append(d2["sentence"])
    L.append("")
    ap = res["appendix"]
    L.append("## 付録")
    L.append("")
    L.append("### 版(ii)：B^(1)_0.9（P1）")
    L.append("")
    v2 = ap["v2"]
    if v2["ratio"] is None and not (measured(v2["beta0"]) and measured(v2["beta095"])):
        L.append(f"版(ii)は測られていない（理由：{v2['reason']}）。")
    for name, a in (("beta0", v2["beta0"]), ("beta0.95", v2["beta095"])):
        if measured(a):
            L.append(f"- {name}：{f4(a['value_token'])} {iv(a['lower_token'], a['upper_token'])}、外に出た割合 "
                     f"下 {f4(a['frac_below'])} 上 {f4(a['frac_above'])}、R^(1)："
                     + ", ".join(f"b={p[0]}: {f4(p[1])}" for p in a["points"]))
    if v2["ratio"] is not None:
        L.append(f"- 比 B^(1)(0.95)/B^(1)(0)：{f4(v2['ratio']['point'])} {iv(v2['ratio']['lower'], v2['ratio']['upper'])}"
                 f"、κ_{{0.95,72}} = {f5(v2['kappa'])}")
    L.append("")
    L.append(v2["sentence"])
    L.append("")
    L.append("### R(b)の表（版(i)）")
    L.append("")
    for t in ap["R_table"]:
        L.append(f"#### {t['point']} {t['arm']}（{t['n_hist']}本） 印：{', '.join(t['marks']) or '-'}")
        L.append("")
        L.append("| b（系列） | R(b) | 選んだ候補のk |")
        L.append("|---|---|---|")
        for row in t["rows"]:
            L.append(f"| {row['b']} | {f4(row['R'])} | {row['k']} |")
        L.append("")
    if ap["search"] is not None:
        L.append("### 位置を探す段の点")
        L.append("")
        L.append("| b（系列） | R(b) | 選んだ候補のk |")
        L.append("|---|---|---|")
        for row in ap["search"]["points"]:
            L.append(f"| {row['b']} | {f4(row['R'])} | {row['k']} |")
        L.append("")
        L.append("ŝの3点：" + ", ".join(f"b={p[0]}: {f4(p[1])}" for p in ap["search"]["s_hat_points"]))
        L.append("")
    pr = ap["preparation"]
    L.append("### 準備の記録")
    L.append("")
    L.append(f"- η*_∞のk：{None if pr['eta_star'] is None else pr['eta_star']['k']}、印："
             f"{None if pr['eta_star'] is None else pr['eta_star']['marks']}")
    L.append(f"- 格子の版：{pr['grid_version']}、候補のk：{pr['grid']}、印：{pr['grid_marks']}")
    L.append(f"- B̂^(1)_0の印：{pr['b1hat_marks']}")
    L.append(f"- probeの前の記録：{_pre_probe_text(res['pre_probe'])}")
    L.append("")
    return "\n".join(L)


def _jn(x):
    return None if x is None else IN6.jnum(x, "table D-2")


def _rat_text(r):
    return f4(r["value"]) if r["value"] is not None else f"null（{r['reason']}）"


def _pre_probe_text(pp):
    if pp is None:
        return "なし"
    t = pp["total"]
    return (f"ΣD_i/ΣD_0 = {f4(t['Di_over_D0'])}" + ("" if t["reason"] is None else f"（{t['reason']}）")
            + f"、行列の数 {len(pp['matrices'])}")


# ----------------------------------------------------------------------------- figures

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_bytes(fig):
    plt = _mpl()
    png, pdf = io.BytesIO(), io.BytesIO()
    fig.savefig(png, format="png", dpi=300, metadata={"Software": None})
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                             "Creator": None})
    plt.close(fig)
    return png.getvalue(), pdf.getvalue()


def text_overlaps(fig):
    """The pairs of the figure's visible texts (title, labels, tick labels, legend, notes) whose drawn boxes
    overlap."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = []
    for ax in fig.axes:
        cand = [ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        cand += [t for t in ax.get_xticklabels() + ax.get_yticklabels()]
        cand += [t for t in ax.get_xticklabels(minor=True) + ax.get_yticklabels(minor=True)]
        leg = ax.get_legend()
        if leg is not None:
            cand += list(leg.get_texts())
        texts += cand
    texts += list(fig.texts)
    boxes = []
    for t in texts:
        if not t.get_visible() or not t.get_text().strip():
            continue
        boxes.append((t.get_text(), t.get_window_extent(rend)))
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                out.append((boxes[i][0], boxes[j][0]))
    return out


def no_text_overlap(fig):
    return not text_overlaps(fig)


TITLE_D = "D. Effect of momentum β on the local critical batch size (fixed checkpoint)"
TITLE_APP = "Appendix: first-order part $B^{(1)}_{0.9}$ (diagnostic)"
THEORY_LABEL = "Theory: κ_w scaling from Gaussian equivalence (Remark 4; cf. Theorem 1), scaled to β = 0"
EMP_LABEL = "Empirical (measured at a trained checkpoint)"
APP_LINE_LABEL = "κ_w scaling, scaled to β = 0"


def _axes(plt, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = [1 - b for b in PLOT_BETAS]
    ax.set_xlim(1.6, 0.006)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b:g}" for b in PLOT_BETAS])
    ax.xaxis.set_minor_locator(_null_locator())
    ax.set_xlabel("Momentum coefficient β")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    return fig, ax


def _null_locator():
    from matplotlib.ticker import NullLocator
    return NullLocator()


def _plot_points(rows):
    """rows: [(beta, result)] measured. Returns the drawn y values and the finite interval ends (tokens)."""
    ys = []
    for _, a in rows:
        y = _marker_y(a)
        ys.append(y)
        for v in (a["lower_token"], a["upper_token"]):
            if v is not None and 0 < v < INF:
                ys.append(v)
    return ys


def _marker_y(a):
    if a["crossing"] == "below":
        return a["points"][0][0] * CP.SEQ_TOKENS
    if a["crossing"] == "above":
        return a["points"][-1][0] * CP.SEQ_TOKENS
    return a["value_token"]


def _draw_arms(ax, rows, lo, hi, label, color, filled_beta=None, main_note=None):
    first = True
    for beta, a in rows:
        x = 1 - beta
        y = _marker_y(a)
        lt, ut = a["lower_token"], a["upper_token"]
        y0 = lo if lt == 0 else lt
        y1 = hi if ut == INF else ut
        ax.plot([x, x], [y0, y1], color=color, lw=1.2, zorder=2)
        if lt == 0:
            ax.annotate("", xy=(x, lo), xytext=(x, lo * 1.6), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
        if ut == INF:
            ax.annotate("", xy=(x, hi), xytext=(x, hi / 1.6), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
        filled = filled_beta is not None and beta == filled_beta
        ax.plot([x], [y], marker="o", ms=7, mfc=color if filled else "white", mec=color, mew=1.5, ls="none",
                zorder=3, label=label if first else None)
        first = False
        if a["crossing"] in ("below", "above"):
            f = 0.55 if a["crossing"] == "below" else 1.8
            ax.annotate("", xy=(x * 1.0, y * f), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
        if filled and main_note:
            ax.annotate(main_note, xy=(x, y), xytext=(12, 10), textcoords="offset points", fontsize=8.5, color=color)


def _theory(ax, b0, lo, hi, label, style):
    one_minus = np.geomspace(1.0, 0.01, 200)
    betas = 1.0 - one_minus
    ys = np.array([b0 * ES.kappa_nes_stationary(float(b)) for b in betas])
    ax.plot(one_minus, ys, style, color="0.35", lw=1.2, label=label, zorder=1)


def _limits(ys):
    ys = [y for y in ys if y is not None and 0 < y < INF]
    lo, hi = min(ys) / 2.0, max(ys) * 2.0
    return lo, hi


def _center(ax, text):
    ax.set_ylim(1e3, 1e8)
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=10)


def draw_main(res):
    plt = _mpl()
    tau = res["tau"] if res["tau"] is not None else R.TAU
    ylabel = f"Local critical batch size $B^{{\\mathrm{{loc}}}}_{{{tau_label(tau)}}}$ (tokens)"
    fig, ax = _axes(plt, TITLE_D, ylabel)
    p1 = res["P1"]
    if p1["unmeasurable"] is not None:
        _center(ax, f"Not measurable at P1: {p1['unmeasurable'].get('reason')}")
        return fig
    rows = [(CP.BETA[a], p1["arms"][f"v1:{a}"]) for a in BETA_ARMS if measured(p1["arms"].get(f"v1:{a}"))]
    if not rows:
        _center(ax, "No arm was measured")
        return fig
    lo, hi = _limits(_plot_points(rows))
    ax.set_ylim(lo, hi)
    _draw_arms(ax, rows, lo, hi, EMP_LABEL, "C0", filled_beta=0.95, main_note="main comparison")
    b0 = p1["arms"].get("v1:beta0")
    if measured(b0) and b0["crossing"] == "inside":
        _theory(ax, b0["value_token"], lo, hi, THEORY_LABEL, "-")
    ax.set_ylim(lo, hi)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return fig


def draw_appendix(res):
    plt = _mpl()
    fig, ax = _axes(plt, TITLE_APP, "First-order part $B^{(1)}_{0.9}$ (tokens)")
    v2 = res["appendix"]["v2"]
    rows = [(b, a) for b, a in ((0.0, v2["beta0"]), (0.95, v2["beta095"])) if measured(a)]
    if not rows:
        _center(ax, "Version (ii) was not measured")
        return fig
    lo, hi = _limits(_plot_points(rows))
    ax.set_ylim(lo, hi)
    _draw_arms(ax, rows, lo, hi, "First-order part (version (ii))", "C1")
    b0 = v2["beta0"]
    if measured(b0) and b0["crossing"] == "inside":
        _theory(ax, b0["value_token"], lo, hi, APP_LINE_LABEL, ":")
    ax.set_ylim(lo, hi)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return fig


# ----------------------------------------------------------------------------- captions (English)

def captions(res):
    p1 = res["P1"]
    tau = res["tau"] if res["tau"] is not None else R.TAU
    W_EN = {W_MATCH: "agrees with the prediction", W_CONSISTENT: "consistent with the prediction (not precise "
            "enough)", W_LARGER: "larger than the prediction", W_SMALLER: "smaller than the prediction",
            W_INDIST: "indistinguishable", W_NONE: "not decidable"}
    C_EN = {CTRL_BIAS: "the procedure is biased", CTRL_OK: "no bias of the procedure is seen",
            CTRL_IMPRECISE: "the procedure check is not precise enough", CTRL_NONE: "the procedure cannot be checked"}
    L = ["# Figure D: draft captions", "", "## Figure D", ""]
    L.append(f"1. The quantity: the exact local critical batch size $B^{{\\mathrm{{loc}}}}_{{{tau_label(tau)}}}$ "
             "measured with the weights frozen at checkpoint P1 of line 3 (batch 262,144, seed 2), only MuonH's 48 "
             "matrices moving and the momentum state rebuilt from independent batch histories (tokens = sequences "
             "x 1,024). Agreement for the state during training is not shown.")
    word = p1["main"]["word"]
    L.append("2. The theory line is matched to the measurement at the single point β = 0 only; the verdict is made "
             "with the ratios of table D-1. The figure's claim is decided by the verdict at β = 0.95 and the control "
             f"arm's check. Claim: {'true' if p1['claim']['value'] else 'false'}. Verdict at β = 0.95: "
             + (f"{p1['main']['text']} ({W_EN.get(word, word)})" if word is not None else
                f"none ({p1['main']['reason']})") + ".")
    k = res["estimators"]["kappa_only"][MAIN]
    if k["point"] is not None:
        L.append(f"3. The estimator moved by κ_w only is {f4(k['point'])} times the local value at β = 0.95 "
                 f"(interval {iv(k['lower'], k['upper'])}).")
    else:
        L.append(f"3. The estimator's ratio to the local value at β = 0.95 is not available ({k['reason_en']}).")
    L.append("4. Differences from the mentor's sketch: in the manuscript's formula, the local value falls with β; "
             "the horizontal axis is 1 - β on a log scale; the values are not from training (they are local values "
             "at a checkpoint with the weights frozen, not the critical batch size of whole training); the line is the local value's κ_w "
             "scaling matched at β = 0 (the estimator, a lower bound, stood about 200 to 430 times above the local "
             "value in the manuscript's Table 1).")
    why = p1.get("control_reason")
    L.append(f"5. One run and one checkpoint. Control arm: {C_EN[p1['control']]}"
             + ("" if why is None else f" ({CTRL_WHY_EN[why]})") + ".")
    extra = []
    if tau != R.TAU:
        extra.append(f"τ_fb = {tau_label(tau)} was used.")
    if res["gpu"]["kind"] == "h100":
        extra.append("The estimator column of table D-1 is Figure B's A100 estimate, while the local values were "
                     "measured on an H100.")
    gm = (res["appendix"]["preparation"]["grid_marks"] or [])
    if any(m in gm for m in ("raised_still_over", "down_blocked")):
        extra.append("The rounding check marked the step grid: the absolute $B^{\\mathrm{loc}}$ may be affected by "
                     "bf16 rounding (the ratios are unbiased under the same distribution).")
    if res["s_hat"] is not None:
        extra.append(f"ŝ = {f4(res['s_hat'])} (not used for the verdicts).")
    marked = [a for a in BETA_ARMS if measured(p1["arms"].get(f"v1:{a}")) and p1["arms"][f"v1:{a}"]["marks"]]
    if marked:
        extra.append("Marked betas: " + "; ".join(f"β = {CP.BETA[a]:g} ({', '.join(p1['arms'][f'v1:{a}']['marks'])})"
                                                  for a in marked) + ".")
    nm = [a for a in CP.ARMS if p1["statuses"].get(a) is not None]
    if nm:
        extra.append("Not measured: " + "; ".join(f"{a} ({p1['statuses'][a]})" for a in nm) + ".")
    b0 = p1["arms"].get("v1:beta0")
    if not (measured(b0) and b0["crossing"] == "inside"):
        extra.append("The theory line is not drawn: the β = 0 point is not inside the measured grid.")
    if p1["unmeasurable"] is not None:
        extra.append(f"Not measurable at P1 ({p1['unmeasurable'].get('reason')}).")
    if extra:
        L.append("6. " + " ".join(extra))
    L += ["", "## Appendix figure", ""]
    L.append("7. The first-order part $B^{(1)}_{0.9}$ (version (ii)) is a diagnostic: its agreement with the κ_w "
             "scaling is not evidence for $B^{\\mathrm{loc}}$.")
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------- writing

def tool_files():
    """The six files of 4.12 and every file their _load strings reach (indirect ones included)."""
    seen, todo = set(), list(TOOL_START)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        text = (HERE / f).read_text(encoding="utf-8")
        for m in LOAD_RE.finditer(text):
            todo.append(m.group(1) + ".py")
    return sorted(seen)


def tool_record():
    import platform
    import matplotlib
    import torch
    return dict(sha256={f: C.sha256_file(HERE / f) for f in tool_files()}, numpy=np.__version__,
                matplotlib=matplotlib.__version__, torch=torch.__version__, machine=platform.machine(),
                processor=platform.processor(), python=platform.python_version())


def manifest(inputs, outputs):
    return dict(format=MANIFEST_FORMAT, tool=tool_record(), inputs=inputs, outputs=outputs)


def write_outputs(out_dir, files, inputs):
    """todo6_rules.write_outputs' rules: refused when the folder exists; on an exception every file written is removed
    with the folder. Returns {name: SHA-256} with the manifest's."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise StopAndAsk("the output folder exists: an output is never overwritten")
    out_dir.mkdir(parents=True)
    written = []
    try:
        shas = {}
        for name, data in files.items():
            written.append(out_dir / name)
            shas[name] = FA.write_file(out_dir / name, data)
        written.append(out_dir / "manifest.json")
        shas["manifest.json"] = FA.write_file(out_dir / "manifest.json",
                                              FA.json_str(manifest(inputs, {k: shas[k] for k in sorted(shas)})))
        return shas
    except BaseException:
        for p in written:
            for q in (p, p.with_name(p.name + ".tmp")):
                if q.exists():
                    q.unlink()
        if out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()
        raise


def manifest_inputs(inp, inputs_json, records):
    rid = inp["_run_id"]
    files = [dict(path=f["path"].replace(rid, "<run>"), sha256=f["sha256"]) for f in inp["files"]]
    recs = []
    for tag in ("P1", "P2"):
        r = records[tag]
        if r is None:
            continue
        for n in sorted(r["pieces"]):
            recs.append(dict(point=r["point"], trial=r["trial"], kind="piece", name=n, sha256=r["pieces"][n]["sha256"]))
        for d in r["decisions"]:
            recs.append(dict(point=r["point"], trial=r["trial"], kind="decision", name=d["name"], sha256=d["sha256"]))
    return dict(files=files, inputs_json=inputs_json, records=recs)


def output_files(res):
    main_png, main_pdf = fig_bytes(draw_main(res))
    app_png, app_pdf = fig_bytes(draw_appendix(res))
    return {"figD_results.json": FA.json_str(res), "figD_tables.md": tables_md(res), "figD_main.png": main_png,
            "figD_main.pdf": main_pdf, "figD_appendix_v2.png": app_png, "figD_appendix_v2.pdf": app_pdf,
            "figD_captions.md": captions(res)}


def analyze_command(args):
    inp = TI.read_inputs(args.root, args.probe_seqs, args.reserved_dir, args.reserved_json)
    inputs_json = check_inputs_json(args.root, inp)
    check_items(inp)
    materials = read_materials(args.root, inp)
    records = collect_records(args.root, inp)
    res = compute_results(inp, records, materials)
    files = output_files(res)
    rid = inp["_run_id"]
    for name, data in files.items():
        if isinstance(data, str) and rid in data:
            raise StopAndAsk(f"{name} holds the run_id")
    man_in = manifest_inputs(inp, inputs_json, records)
    if rid in FA.json_str(man_in):
        raise StopAndAsk("manifest.json's inputs hold the run_id")
    return write_outputs(args.out, files, man_in)


def parse(argv):
    p = argparse.ArgumentParser(description="exp07 TODO7: Figure D's analysis")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--root", required=True)
    a.add_argument("--probe-seqs", required=True)
    a.add_argument("--reserved-dir", required=True)
    a.add_argument("--reserved-json", required=True)
    a.add_argument("--out", required=True)
    return p.parse_args(argv)


def fail_text(e):
    """The exception's type and, for this tool's own exceptions (texts without values), its text."""
    if isinstance(e, (StopAndAsk, C.ToolError)):
        return f"{type(e).__name__}: {e}"
    return f"{type(e).__name__}: (the text is not shown: it may carry a value)"


def report(status, shas):
    print(status)
    for name in sorted(shas):
        print(f"{name} {shas[name]}")


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        shas = analyze_command(args)
    except Exception as e:
        print(f"analyze: stopped ({fail_text(e)})")
        return 1
    report("analyze: complete", shas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
