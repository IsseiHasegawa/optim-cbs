"""exp07 part 20b (the request of 2026-12-29, sec. 3): Figure D's estimator side. No command, no output to the screen.

  - check_block_constants: the form of a piece's block_constants (part 21a writes it so): the 48 matrices of
    figb_estimate.expected_muonh(), each 8 dicts (the state rebuilt from histories h = 1..8 of the b = 256 sequence
    series as the NS5 input) with finite a, b, ell, s_min and an integer rank.
  - rebuilt_materials, rebuilt_estimate: Figure B's estimate computed again by figb_estimate.composites() on a deep
    copy of the materials with mu, K, polar and the blocks replaced (todo7's tool check 10). The control arm (31 equal
    weights) is computed with mu 0 and K 1 and multiplied by its kappa_w = 1/31.
  - kappa_only_estimate, estimate_over_local: Figure B's B_bnd(0.9) at P1 moved by kappa only (Figure D v3.1 sec.
    2.4 (b)) and its ratio to the local value.
  - composite_ratios: the estimate with the NS5 constants of each arm's rebuilt state over beta0.95's (sec. 2.4 (c)).
  - kappa_nes_stationary: the K -> infinity limit of figb_estimate.kappa_nes (Figure D's theory line).
  - The subtopic's CPU part: looseness, decomposition, map_ratio, subtopic_priority (todo5's subtopic 6 and 8).
"""
import copy
import importlib.util
import math
import sys
from pathlib import Path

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


FE = _load("figb_estimate", "exp07_figb_estimate")
FB = _load("todo5_figb", "exp07_todo5_figb")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
StopAndAsk = R.StopAndAsk

NAMES = [n for n, _ in FE.expected_muonh()]
N_BLOCKS = 8
BC_FLOATS = ("a", "b", "ell", "s_min")
MAIN_BETA = 0.95
MAIN_ARM = "beta0.95"
CONTROL = "control"
MEASURED = ("measured", "stopped_extending")
EST_FIELDS = ("seq", "token", "bnd_tau0p9", "bnd_tau0p5")
NO_CONSTANTS = "定数がない"
NO_MAIN_CONSTANTS = "主の比べの腕の定数がない"


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite_pos(x):
    return _is_num(x) and math.isfinite(x) and x > 0


def why_not_positive(x):
    """The reason a value is not a positive finite number (todo5's nonfinite)."""
    if x is None:
        return "the value is missing"
    if math.isnan(x):
        return "the value is not a number"
    if x == INF:
        return "the denominator is not positive"
    if x == 0:
        return "the value is zero"
    return "the value is negative"


# ----------------------------------------------------------------------------- 3.1: block_constants

def check_block_constants(bc):
    """{name: [8 dicts]} in expected_muonh's order, each with finite a, b, ell, s_min and an integer rank."""
    if not isinstance(bc, dict):
        raise StopAndAsk("block_constants is not a dict of the 48 matrices")
    out = {}
    for name in NAMES:
        rows = bc.get(name)
        if not isinstance(rows, list):
            raise StopAndAsk(f"block_constants: {name} is not there")
        if len(rows) != N_BLOCKS:
            raise StopAndAsk(f"block_constants: {name} does not have 8 blocks")
        for j, row in enumerate(rows):
            if not isinstance(row, dict):
                raise StopAndAsk(f"block_constants: {name} block {j} is not a dict")
            for k in BC_FLOATS:
                if k not in row:
                    raise StopAndAsk(f"block_constants: {name} block {j} has no {k}")
                if not _is_num(row[k]) or not math.isfinite(row[k]):
                    raise StopAndAsk(f"block_constants: {name} block {j} {k} is not a finite number")
            if "rank" not in row:
                raise StopAndAsk(f"block_constants: {name} block {j} has no rank")
            if not _is_int(row["rank"]):
                raise StopAndAsk(f"block_constants: {name} block {j} rank is not an integer")
        out[name] = [dict(r) for r in rows]
    extra = sorted(set(bc) - set(NAMES))
    if extra:
        raise StopAndAsk("block_constants has a matrix that is not of expected_muonh")
    return out


# ----------------------------------------------------------------------------- 3.2: the rebuilt estimate

def arm_settings(arm):
    """(mu, K, weight_kappa) for composites(): beta 0 and the control arm are computed without momentum (kappa_w 1);
    the control arm's 31 equal weights give kappa_w = 31 (1/31)^2 = 1/31, put on afterwards."""
    if arm == CONTROL:
        return 0.0, 1, CP.KAPPA[CONTROL]
    beta = CP.BETA[arm]
    if beta == 0:
        return 0.0, 1, None
    return float(beta), CP.K_OF[arm], None


def rebuilt_materials(materials, *, mu, K, polar, blocks):
    """A deep copy with run.mu, run.K, run.polar and every matrix's blocks replaced (the original is not changed)."""
    names = materials["run"]["names"]
    missing = [n for n in names if n not in blocks]
    if missing:
        raise StopAndAsk(f"the blocks of {missing[0]} are not there (all 48 matrices are needed)")
    out = copy.deepcopy(materials)
    out["run"].update(mu=mu, K=K, polar=polar)
    for n in names:
        out["matrices"][n]["blocks"] = copy.deepcopy(list(blocks[n]))
    return out


def rebuilt_estimate(materials, *, mu, K, polar, blocks, weight_kappa=None):
    """composites() of the rebuilt materials: versions.main.A.U's seq, token, bnd_tau0p9, bnd_tau0p5, infinite and
    nonpositive; seq, token and bnd_* times weight_kappa when given (the control arm). determined is False, with a
    reason, when the token is not a positive finite number."""
    mats = rebuilt_materials(materials, mu=mu, K=K, polar=polar, blocks=blocks)
    try:
        comps = FE.composites(mats)
    except Exception as e:
        raise StopAndAsk(f"figb_estimate.composites refused the rebuilt materials ({type(e).__name__})") from None
    U = comps["versions"]["main"]["A"]["U"]
    out = {k: float(U[k]) for k in EST_FIELDS}
    if weight_kappa is not None:
        for k in EST_FIELDS:
            out[k] = out[k] * weight_kappa
    out.update(infinite=bool(U["infinite"]), nonpositive=U.get("nonpositive"))
    tok = out["token"]
    out["determined"] = finite_pos(tok)
    out["reason"] = None if out["determined"] else why_not_positive(tok)
    return out


def arm_estimate(materials, arm, blocks, polar="ns5"):
    mu, K, wk = arm_settings(arm)
    return rebuilt_estimate(materials, mu=mu, K=K, polar=polar, blocks=blocks, weight_kappa=wk)


# ----------------------------------------------------------------------------- 3.3: kappa only

def tau_factor(tau):
    """B_bnd(tau) / B_bnd(0.9) = (1 - sqrt 0.9)^2 / (1 - sqrt tau)^2."""
    return 1.0 if tau == R.TAU else (1 - math.sqrt(R.TAU)) ** 2 / (1 - math.sqrt(tau)) ** 2


def kappa_only_estimate(main_A_U, K_ck, kappa_arm, tau):
    """Figure B's B_bnd(0.9) at P1 (line 3) times kappa_{beta,K(beta)} / kappa^Nes_{0.95,K_ck}, moved to tau.
    {value (tokens) or None, reason}."""
    if main_A_U is None:
        return dict(value=None, reason="図Bの推定がない")
    if main_A_U.get("nonfinite"):
        return dict(value=None, reason="Figure B's main_A_U is not a positive finite number")
    bnd = FB.num(main_A_U["bnd_tau0p9"])
    v = bnd * kappa_arm / FE.kappa_nes(MAIN_BETA, K_ck) * tau_factor(tau)
    if not finite_pos(v):
        return dict(value=None, reason=why_not_positive(v))
    return dict(value=v, reason=None)


def _over(est, x):
    """est / x for est positive finite: x = 0 gives +inf, x = +inf gives 0."""
    if x == 0:
        return INF
    if x == INF:
        return 0.0
    return est / x


def estimate_over_local(est, value_token, lower_token, upper_token):
    """The estimate over B^loc_tau (tokens): the point est / value and the interval [est / upper, est / lower]."""
    if est is None:
        return dict(point=None, lower=None, upper=None)
    return dict(point=None if value_token is None else _over(est, value_token),
                lower=None if upper_token is None else _over(est, upper_token),
                upper=None if lower_token is None else _over(est, lower_token))


# ----------------------------------------------------------------------------- 3.4: the NS5-constant ratios

def _est_ratio(x, y):
    """x / y of two rebuilt tokens with +inf allowed: x / inf = 0, inf / x = inf; inf / inf, 0, nan and negative are
    undecided."""
    for v in (x, y):
        if math.isnan(v) or v <= 0:
            return None, why_not_positive(v)
    if math.isinf(x) and math.isinf(y):
        return None, "the ratio is undecided (inf/inf)"
    if math.isinf(y):
        return 0.0, None
    if math.isinf(x):
        return INF, None
    return x / y, None


def composite_ratios(materials, constants_by_arm):
    """{arm: {value, reason, estimate}}: each arm's rebuilt token (ns5) over beta0.95's (descriptive)."""
    out = {}
    bc = {a: (None if c is None else c) for a, c in constants_by_arm.items()}
    if bc.get(MAIN_ARM) is None:
        return {a: dict(value=None, reason=NO_MAIN_CONSTANTS, estimate=None) for a in CP.ARMS}
    ests = {}
    for a in CP.ARMS:
        if bc.get(a) is None:
            continue
        ests[a] = arm_estimate(materials, a, bc[a])
    y = ests[MAIN_ARM]["token"]
    for a in CP.ARMS:
        if a not in ests:
            out[a] = dict(value=None, reason=NO_CONSTANTS, estimate=None)
            continue
        v, why = _est_ratio(ests[a]["token"], y)
        out[a] = dict(value=v, reason=why, estimate=ests[a])
    return out


def kappa_nes_stationary(beta):
    """lim_{K -> inf} kappa_nes(beta, K) = (1 - beta^2)^2 + (1 - beta) beta^4 / (1 + beta); 1 at beta 0."""
    return (1 - beta * beta) ** 2 + (1 - beta) * beta ** 4 / (1 + beta)


# ----------------------------------------------------------------------------- 3.5: the subtopic's CPU part

def looseness(estimate_token, crossing):
    """The estimate over B^loc_tau (point and interval, tokens) and its word: the lower end above 1 "推定値が上", the
    upper end below 1 "推定値が下", otherwise "区別できない" (ends included there)."""
    if not finite_pos(estimate_token):
        return dict(point=None, lower=None, upper=None, word=None,
                    reason="the estimate is not determined")
    r = estimate_over_local(estimate_token, crossing["value_token"], crossing["lower_token"],
                            crossing["upper_token"])
    if r["lower"] > 1:
        word = "推定値が上"
    elif r["upper"] < 1:
        word = "推定値が下"
    else:
        word = "区別できない"
    return dict(r, word=word, reason=None)


def decomposition(estimate_token, B1_token, Bloc_token):
    """estimate / B^(1)_tau and B^(1)_tau / B^loc_tau (points; null when either side is not positive finite)."""
    def one(x, y):
        if finite_pos(x) and finite_pos(y):
            return x / y, None
        return None, "a side is not a positive finite number"
    a, wa = one(estimate_token, B1_token)
    b, wb = one(B1_token, Bloc_token)
    return dict(estimate_over_B1=a, estimate_over_B1_reason=wa, B1_over_Bloc=b, B1_over_Bloc_reason=wb)


def map_ratio(res_a, res_b, est_a, est_b, figD_verdict=None):
    """B^loc(a) / B^loc(b) from the same resample numbers (point and interval), the estimates' ratio and whether it is
    in the interval (ends included). No verdict of its own; figD_verdict is kept as given."""
    if len(res_a["crossings"]) != len(res_b["crossings"]):
        raise StopAndAsk("the two maps have different numbers of resamples")
    pt, why = R.ratio_point(res_a["value"], res_b["value"])
    lo, up = R.ratio_interval(res_a["crossings"], res_b["crossings"])
    er = None
    if finite_pos(est_a) and finite_pos(est_b):
        er = est_a / est_b
    out = dict(point=pt, point_reason=why, lower=lo, upper=up, estimate_ratio=er,
               estimate_ratio_reason=None if er is not None else "an estimate is not a positive finite number",
               estimate_in_interval=None if er is None else bool(lo <= er <= up))
    if figD_verdict is not None:
        out["verdict_from_figD"] = figD_verdict
    return out


LINE_ORDER = (3, 2, 1)
MAP_OF_ARM = {"beta0": 2, "beta0.95": 3}
ARMS_L3 = ("beta0", "beta0.95")


def _entry(item, point, map_, version, how):
    return dict(item=item, point=point, map=map_, version=version, how=how)


def _status(summary, tag):
    arm = (summary or {}).get("arms", {}).get(tag)
    return None if arm is None else arm["status"]


def _remaining_order(points, p1_index):
    """Every other plotted point from P1, before then after, alternating; then the rest from the front. With no P1
    (p1_index None) the points from the front."""
    n = len(points)
    if p1_index is None:
        return list(range(n))
    order, d = [], 2
    while p1_index - d >= 0 or p1_index + d < n:
        for j in (p1_index - d, p1_index + d):
            if 0 <= j < n:
                order.append(j)
        d += 2
    order += [j for j in range(n) if j != p1_index and j not in order]
    return order


def subtopic_priority(p1_summary, p2_summary, lines):
    """todo5's subtopic 8 with the user's reading (2026-12-29). lines: {line: {"P1": name or None, "P1_step": step or
    None, "points": [{"name", "step"}] (version (ii)'s plotted points of the main figure, in order), "P2": name or
    None}}. Returns [{item, point, map, version, how}] in priority order: map is the line whose map is used (1 line 1's
    map, the exact polar computed with train_exp07.polar_many's ns_converged; 2 beta 0; 3 beta 0.95), version "i",
    "ii" or "constants", how "share" or "measure"."""
    out = []
    l3 = lines[3]
    p1_3 = l3["P1"]
    um = None if p1_summary is None else p1_summary.get("unmeasurable")
    um_input = um is not None and um.get("reason") == "input"
    figD_ran = p1_summary is not None

    # 0: what Figure D did not measure at line 3's P1 (beta0 = line 2's map, beta0.95 = line 3's)
    in0 = set()
    if p1_3 is not None and um is None:
        for version, prefix in (("i", "v1"), ("ii", "v2")):
            for a in ARMS_L3:
                if not figD_ran or _status(p1_summary, f"{prefix}:{a}") not in MEASURED:
                    out.append(_entry(0, p1_3, MAP_OF_ARM[a], version, "measure"))
                    in0.add((version, a))
        for a in ARMS_L3:
            if not figD_ran or (p1_summary.get("constants") or {}).get(a) is None:
                out.append(_entry(0, p1_3, MAP_OF_ARM[a], "constants", "measure"))
    # 1: line 3's P1 with line 1's map
    if p1_3 is not None and um is None:
        out.append(_entry(1, p1_3, 1, "i", "measure"))
    # 2: line 2's and line 1's own P1
    for line in (2, 1):
        if lines[line]["P1"] is not None:
            out.append(_entry(2, lines[line]["P1"], line, "i", "measure"))
    # 3: version (ii) at each line's P1
    for line in LINE_ORDER:
        p1 = lines[line]["P1"]
        if p1 is None:
            continue
        if line == 3:
            if um_input:
                continue
            for a in ARMS_L3:
                if ("ii", a) in in0:
                    continue
                share = um is None and _status(p1_summary, f"v2:{a}") in MEASURED
                out.append(_entry(3, p1, MAP_OF_ARM[a], "ii", "share" if share else "measure"))
        else:
            out.append(_entry(3, p1, line, "ii", "measure"))
    # 4: version (ii)'s other plotted points, own map, one point of each line in turn
    queues = {}
    for line in LINE_ORDER:
        pts = lines[line]["points"]
        p1i = None
        if lines[line]["P1"] is not None:
            p1i = next((j for j, p in enumerate(pts) if p["step"] == lines[line]["P1_step"]), None)
        queues[line] = [pts[j]["name"] for j in _remaining_order(pts, p1i)]
    while any(queues.values()):
        for line in LINE_ORDER:
            if queues[line]:
                out.append(_entry(4, queues[line].pop(0), line, "ii", "measure"))
    # 5: version (i) at each line's P2
    for line in LINE_ORDER:
        p2 = lines[line]["P2"]
        if p2 is None:
            continue
        if line == 3:
            p2_input = p2_summary is not None and (p2_summary.get("done") or {}).get("reason") == "input"
            if p2_input or (p2_summary is not None and p2_summary.get("unmeasurable") is not None):
                continue
            for a in ARMS_L3:
                share = p2_summary is not None and _status(p2_summary, f"v1:{a}") in MEASURED
                out.append(_entry(5, p2, MAP_OF_ARM[a], "i", "share" if share else "measure"))
        else:
            out.append(_entry(5, p2, line, "i", "measure"))
    return out
