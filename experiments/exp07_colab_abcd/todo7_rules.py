"""exp07 TODO7 (Figure D; todo/todo7.md, approved 2026-12-27; the part 20a request of 2026-12-29, sec. 3.1 and 3.5 to
3.13): the rules that decide, from measured numbers. Pure functions; no file is read or written and nothing is
printed. todo7_records' planner calls them; the pieces' own computation is todo7_compute's.

  - delta, select_and_read, delta_star_inf, R_of, alpha_mean, R1_of, round_exceeds (3.5): the progress
    Delta = L(W) - L(W+) (-inf for a non-finite L(W+)), the choice of the step on the choose half (ties: the smaller
    step; all -inf: the smallest step and Delta* = -inf) read on the read half, R = Delta*(b) / Delta*(inf), version
    (ii)'s R1 = max(alpha(b), 0)^2 / max(alpha(inf), 0)^2 (-inf when a history's alpha in the mean is not finite).
  - read_crossing (3.6): the first pair of adjacent measured points with R >= tau; "inside" (interpolated in log b
    between the pair's first point and the point before it; b_i when that point's R is -inf), "below" (the pair starts
    at the first point; 0 in a resample) or "above" (no pair; +inf in a resample), with the marks.
  - coarse_next, rounding_grid, edge_sides (3.7): the step grid as integers k of eta_k = lr 2^k.
  - stage2_next, stage3_start, stage3_next, decide_tau, p_of, base_b0, arm_points, window_points (3.8). Version (i)'s
    search starts on the 4-times grid 16, 64, ..., 16,384 (GRID_FOUR; Figure D v3.1 sec. 3.4 2, the part 20c request
    sec. 1) and is extended outward on GRID_ONE (16,384's neighbour above is the cap 32,768).
  - resample_v1, resample_v2, interval, ratio_point, ratio_interval (3.9), extend_v1, extend_v2 (3.10).
  - s_hat, excess_kurtosis (3.11); g_of_b, the point and item estimates (3.12); include_items, before_point (3.13).

A rule that cannot go on raises todo6_inputs.StopAndAsk with keys and shapes only, never a value.
"""
import functools
import importlib.util
import math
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


CP = _load("todo7_compute", "exp07_todo7_compute")
E5 = _load("todo5_estimate", "exp07_todo5_estimate")
IN6 = _load("todo6_inputs", "exp07_todo6_inputs")
StopAndAsk = IN6.StopAndAsk

INF = math.inf
TAU = 0.9
TAU_FB = (0.8, 0.7, 0.5)  # looked at in this order
N_RESAMPLE = 2000
LO_RANK, HI_RANK = 50, 1951  # 1-based ranks of the 2,000 sorted resamples
OUT_FRAC = 0.0125  # a side is short when this fraction of the resamples or more falls off it
ROUND_TOL = 0.05
COARSE_K = tuple(range(-4, 4))  # eta_k = lr 2^k, k = -4..3
COARSE_EXT = 4  # extension points of the coarse grid, both sides together
EDGE_ADDS = 2
GRID_ONE = (16, 64, 256, 1024, 4096, 16384, 32768)
GRID_FOUR = (16, 64, 256, 1024, 4096, 16384)  # 16 4^j: where version (i)'s search starts (32,768 is not on it)
B_MAX = CP.B_MAX
B_LOW = 16  # the low end of the search stages
CAP_S = 34 * 3600  # 122,400 s of GPU work
EXT_MAX_V1 = 4  # extension points per side, version (i)
EXT_MAX_V2 = 2  # extensions (two points each) per side, version (ii)
V2_J = tuple(range(-3, 3))  # version (ii)'s window: round(c 2^j), j = -3..2

MAIN_ARMS = ("beta0", "beta0.95", "control")  # the main comparison's three arms
ITEMS = (("i", ("beta0", "beta0.95")), ("ii", ("control",)), ("iii", ("beta0.8",)), ("iv", ("beta0.98",)),
         ("v", ("beta0.9",)), ("vi", ("beta0.5",)), ("vii", ("beta0.99",)), ("viii", ("beta0", "beta0.95")),
         ("ix", ()), ("x", ()))  # (ix): the arms without a 256 point; (x): P2
ITEM_IDS = tuple(i for i, _ in ITEMS)
ITEM_ARMS = dict(ITEMS)
KEEP_ITEMS = ("i", "ii")  # never dropped by before_point
# the time check (request 3.12), seconds, each a median
TC_KEYS = ("g1", "g16", "g64", "g256", "first_shape", "ns5", "record", "fwd_bf16", "fwd_fp32", "pop_grad")
HISTORIES = {96: (tuple(range(1, 49)), tuple(range(49, 97))), 48: (tuple(range(1, 25)), tuple(range(49, 73))),
             16: (tuple(range(1, 9)), tuple(range(9, 17)))}  # (choose, read) of version (i)
V2_HISTORIES = tuple(range(1, 17))
C256_HISTORIES = tuple(range(1, 9))
S1_HISTORIES = tuple(range(1, 257))


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def finite_pos(x):
    return finite(x) and x > 0


# ----------------------------------------------------------------------------- 3.5: progress, choice and R

def delta(base_loss, after_loss):
    """Delta = L(W) - L(W+); -inf when L(W+) is not finite. A non-finite L(W) stops."""
    if not finite(base_loss):
        raise StopAndAsk("L(W) of the base piece is not a finite number")
    if not finite(after_loss):
        return -INF
    return float(base_loss) - float(after_loss)


def _matrix(D, hs, n_cand=None):
    rows = []
    for h in hs:
        if h not in D:
            raise StopAndAsk(f"history {h} is not among the measured histories")
        row = list(D[h])
        if n_cand is not None and len(row) != n_cand:
            raise StopAndAsk(f"history {h} has {len(row)} candidates, not {n_cand}")
        rows.append(row)
    A = np.array(rows, dtype=np.float64)
    if A.ndim != 2 or np.isnan(A).any() or np.isposinf(A).any():
        raise StopAndAsk("a progress is nan or +inf, or the rows differ in length")
    return A


def select_and_read(D, choose, read):
    """Version (i): D maps a history number to the progress of each candidate (smallest step first); choose and read
    are history numbers (a multiset in a resample). Returns (Delta*, chosen index)."""
    C = _matrix(D, choose)
    Rd = _matrix(D, read, C.shape[1])
    cm = C.sum(axis=0) / C.shape[0]
    idx = int(np.argmax(cm))  # the first of equal maxima: the smaller step; all -inf: 0
    if cm[idx] == -INF:
        return -INF, idx
    return float(Rd[:, idx].sum() / Rd.shape[0]), idx


def delta_star_inf(deltas):
    """Delta*(inf): the largest Delta(eta, inf) of the grid's candidates (smallest step first); (value, index)."""
    a = np.array(list(deltas), dtype=np.float64)
    if a.size == 0 or np.isnan(a).any():
        raise StopAndAsk("Delta(eta, inf) is missing or nan")
    idx = int(np.argmax(a))
    return float(a[idx]), idx


def R_of(dstar_b, dstar_inf):
    if dstar_b == -INF:
        return -INF
    return dstar_b / dstar_inf


def alpha_mean(alpha, hs):
    """Version (ii)'s alpha(b): the mean of alpha_h over the history numbers hs (a multiset); -inf when one of them
    is not finite."""
    vals = []
    for h in hs:
        if h not in alpha:
            raise StopAndAsk(f"history {h} has no alpha")
        vals.append(alpha[h])
    a = np.array([v if finite(v) else np.nan for v in vals], dtype=np.float64)
    if np.isnan(a).any():
        return -INF
    return float(a.sum() / a.size)


def R1_of(alpha_b, alpha_inf):
    if not finite(alpha_b):
        return -INF
    return max(alpha_b, 0.0) ** 2 / max(alpha_inf, 0.0) ** 2


def rel_diff(x, y):
    return E5.rel_diff(x, y)


def round_exceeds(d_bf16, d_fp32):
    """The rounding check: the relative difference of the bf16 and float32 Delta(eta, inf) is over 0.05; a non-finite
    Delta counts as over."""
    if not (finite(d_bf16) and finite(d_fp32)):
        return True, None
    rd = rel_diff(d_bf16, d_fp32)
    return rd > ROUND_TOL, rd


# ----------------------------------------------------------------------------- 3.6: the crossing

def interp_log(b0, R0, b1, R1, tau):
    """b where R = tau on the line through (log b0, R0) and (log b1, R1); b1 when R0 is -inf."""
    if R0 == -INF:
        return float(b1)
    t = (tau - R0) / (R1 - R0)
    return math.exp(math.log(b0) + t * (math.log(b1) - math.log(b0)))


def _check_points(points):
    bs = [p[0] for p in points]
    if not bs or any(b2 <= b1 for b1, b2 in zip(bs, bs[1:])):
        raise StopAndAsk("the points are empty or not in increasing b")
    for _, R in points:
        if not (finite(R) or R == -INF):
            raise StopAndAsk("an R is nan or +inf")


def read_crossing(points, tau):
    """points: [(b, R)] in increasing b. The first pair of adjacent points with R >= tau decides: kind "inside" (the
    pair starts after the first point), "below" or "above" (no pair). Marks: the points after the pair's first with
    R < tau, and the points whose R is below the previous point's."""
    _check_points(points)
    n = len(points)
    i = next((j for j in range(n - 1) if points[j][1] >= tau and points[j + 1][1] >= tau), None)
    drops = [points[j][0] for j in range(1, n) if points[j][1] < points[j - 1][1]]
    if i is None:
        return dict(kind="above", value=None, pair=None, after_below=[], drops=drops)
    after = [points[j][0] for j in range(i + 1, n) if points[j][1] < tau]
    if i == 0:
        return dict(kind="below", value=None, pair=0, after_below=after, drops=drops)
    (b0, R0), (b1, R1) = points[i - 1], points[i]
    return dict(kind="inside", value=interp_log(b0, R0, b1, R1, tau), pair=i, after_below=after, drops=drops)


def crossing_value(cr):
    """In a resample: below is 0, above is +inf."""
    return 0.0 if cr["kind"] == "below" else INF if cr["kind"] == "above" else cr["value"]


# ----------------------------------------------------------------------------- 3.7: the step grid

def _best_k(dinf):
    best = None
    for k in sorted(dinf):
        v = dinf[k]
        if best is None or v > dinf[best]:
            best = k
    return best


def coarse_next(dinf):
    """dinf: {k: Delta(eta_k, inf)} of the measured coarse points (k = -4..3 and the extension). Returns
    ("extend", k) for the next point to measure, or ("decide", k_star, marks)."""
    ks = sorted(dinf)
    if not set(COARSE_K) <= set(ks) or ks != list(range(ks[0], ks[-1] + 1)):
        raise StopAndAsk("the coarse grid's points are not k = -4..3 and a contiguous extension")
    for v in dinf.values():
        if not (finite(v) or v == -INF):
            raise StopAndAsk("a Delta(eta, inf) is nan or +inf")
    best = _best_k(dinf)
    n_ext = len(ks) - len(COARSE_K)
    at_end = best in (ks[0], ks[-1])
    if at_end and n_ext < COARSE_EXT:
        return ("extend", ks[-1] + 1 if best == ks[-1] else ks[0] - 1)
    return ("decide", best, ["coarse_edge"] if at_end else [])


def rounding_grid(k_star, exceeds_low, exceeds_kstar=None):
    """The candidates after the rounding check: {k*-1, k*, k*+1}, or raised once to {k*, k*+1, k*+2} when k*-1 is
    over; a mark when k* is over too. Returns (candidates, marks)."""
    if not exceeds_low:
        return [k_star - 1, k_star, k_star + 1], []
    marks = ["raised"]
    if exceeds_kstar is None:
        raise StopAndAsk("the rounding check of k* is needed after raising")
    if exceeds_kstar:
        marks.append("raised_still_over")
    return [k_star, k_star + 1, k_star + 2], marks


def edge_sides(sel_a, sel_b, n_cand):
    """The edge check on the selected candidates of the two points around the crossing: (up, down)."""
    sel = (sel_a, sel_b)
    return (n_cand - 1) in sel, 0 in sel


# ----------------------------------------------------------------------------- 3.8: b grids and tau

def stage2_next(points):
    """points: [(b, R1)] measured so far, a prefix of GRID_ONE. Returns ("measure", b) or ("decide", B1hat, mode,
    marks) with mode le16 (B1hat 16), value, only_32768 (interpolated between 16,384 and 32,768) or ge32768."""
    bs = [b for b, _ in points]
    if bs != list(GRID_ONE[:len(bs)]):
        raise StopAndAsk("stage 2's points are not a prefix of the grid 16, 64, ..., 32768")
    if len(points) >= 2:
        cr = read_crossing(points, TAU)
        if cr["kind"] == "below":
            return ("decide", float(B_LOW), "le16", ["le16"])
        if cr["kind"] == "inside":
            return ("decide", cr["value"], "value", [])
    if len(points) < len(GRID_ONE):
        return ("measure", GRID_ONE[len(points)])
    (b0, R0), (b1, R1) = points[-2], points[-1]
    if R1 >= TAU:
        return ("decide", interp_log(b0, R0, b1, R1, TAU), "only_32768", ["only_32768"])
    return ("decide", float(B_MAX), "ge32768", ["ge32768"])


def round_four(x):
    """The point of GRID_FOUR nearest x in log2 (ties: the smaller)."""
    lx = math.log2(x)
    return min(GRID_FOUR, key=lambda g: (abs(lx - math.log2(g)), g))


def stage3_start(b1hat, mode):
    """Version (i)'s search: B1hat x {1/16, 1/4, 1} rounded to the 4-times grid GRID_FOUR (16 to 16,384; duplicates
    once), so the start is three adjacent points of that grid unless it is cut at 16 ([1024, 4096, 16384] for B1hat in
    (2^13, 2^15]); 16 and 64 for le16 and when version (ii) cannot be measured. 32,768 is reached only by stage3_next's
    extension."""
    if mode in ("le16", "v2_unmeasurable"):
        return [16, 64]
    return sorted({round_four(b1hat / 16), round_four(b1hat / 4), round_four(b1hat)})


def stage3_next(planned, measured):
    """planned: the b's of the search so far; measured: {b: R}. Returns ("measure", b) (the smallest unmeasured),
    ("add", b) or ("stop", kind) with kind inside, le16 or top."""
    for b in sorted(planned):
        if b not in measured:
            return ("measure", b)
    pts = sorted((b, measured[b]) for b in planned)
    cr = read_crossing(pts, TAU)
    if cr["kind"] == "inside":
        return ("stop", "inside")
    if cr["kind"] == "below":
        first = pts[0][0]
        if first > B_LOW:
            return ("add", GRID_ONE[GRID_ONE.index(first) - 1])
        return ("stop", "le16")
    last = pts[-1][0]
    if last < B_MAX:
        return ("add", GRID_ONE[GRID_ONE.index(last) + 1])
    return ("stop", "top")


def decide_tau(points, stop_kind):
    """tau after the search: 0.9 when its crossing is inside; unmeasurable (le16) when the search stopped at 16;
    otherwise the first of 0.8, 0.7, 0.5 whose crossing is inside, or unmeasurable (no_crossing). Returns (tau,
    crossing) or (None, reason)."""
    if stop_kind == "le16":
        return None, "le16"
    for tau in (TAU,) + TAU_FB:
        cr = read_crossing(points, tau)
        if cr["kind"] == "inside":
            return tau, cr
    return None, "no_crossing"


def p_of(b_loc):
    """p = 2^floor(log2 B_loc)."""
    if not finite_pos(b_loc):
        raise StopAndAsk("B_loc is not a positive finite number")
    return 2 ** math.floor(math.log2(b_loc))


def base_b0(p):
    """beta0's base points p/2, p, 2p, 4p that are at most 32,768."""
    return [x for x in (p // 2 if p % 2 == 0 else p / 2, p, 2 * p, 4 * p) if x <= B_MAX]


def round_half_up(x):
    return math.floor(x + 0.5)


def arm_points(kappa, b0s):
    """An arm's points round(kappa b0), without 0 and duplicates; returns (points in increasing b, [(b0, b or
    None)])."""
    pts, pairs = [], []
    for b0 in b0s:
        b = round_half_up(kappa * b0)
        if b == 0 or b in pts or b > B_MAX:
            pairs.append((b0, None))
            continue
        pts.append(b)
        pairs.append((b0, b))
    return sorted(pts), pairs


def window_points(c, js=V2_J):
    """Version (ii)'s window: round(c 2^j) for j in js without 0, duplicates and points over 32,768; (points, [(j, b
    or None)])."""
    pts, pairs = [], []
    for j in js:
        b = round_half_up(c * 2.0 ** j)
        if b == 0 or b in pts or b > B_MAX:
            pairs.append((j, None))
            continue
        pts.append(b)
        pairs.append((j, b))
    return sorted(pts), pairs


# ----------------------------------------------------------------------------- 3.9: resampling

@functools.lru_cache(maxsize=None)
def resample_table(q, b, n):
    """The n resamples' history numbers at batch b of point q (read-only arrays of shape (n, size))."""
    rows = [CP.resample_indices(q, b, r) for r in range(1, n + 1)]
    out = {}
    for name, *_ in CP.RESAMPLE_PARTS:
        a = np.stack([row[name] for row in rows])
        a.setflags(write=False)
        out[name] = a
    return out


def _parts_of(n_hist):
    if n_hist == 96:
        return "choose96", "read96"
    if n_hist == 48:
        return "choose48", "read48"
    raise StopAndAsk(f"no resample of {n_hist} histories")


def _hist_array(D, hs_needed, n_cand):
    top = max(hs_needed)
    M = np.full((top + 1, n_cand), np.nan)
    A = _matrix(D, sorted(hs_needed), n_cand)
    for row, h in zip(A, sorted(hs_needed)):
        M[h] = row
    return M


def interval(values, lo=LO_RANK, hi=HI_RANK):
    """(lower, upper): the lo-th and hi-th (1-based) of the sorted values; 0 and +inf are kept."""
    s = np.sort(np.asarray(values, dtype=np.float64))
    return float(s[lo - 1]), float(s[hi - 1])


def _summary(point_cr, crossings, lo, hi):
    c = np.asarray(crossings, dtype=np.float64)
    low, up = interval(c, lo, hi)
    return dict(crossing=point_cr["kind"], value=crossing_value(point_cr), pair=point_cr["pair"],
                after_below=point_cr["after_below"],
                drops=point_cr["drops"], frac_below=float(np.mean(c == 0.0)), frac_above=float(np.mean(np.isinf(c))),
                lower=low, upper=up, crossings=[float(x) for x in c])


def v1_point_R(D, n_hist, dstar_inf):
    """The point estimate at one b: (R, chosen index)."""
    choose, read = HISTORIES[n_hist]
    d, idx = select_and_read(D, choose, read)
    return R_of(d, dstar_inf), idx


def resample_v1(q, points, n_hist, dstar_inf, tau, n=N_RESAMPLE, lo=LO_RANK, hi=HI_RANK):
    """3.9 for a version (i) arm: points is [(b, D)] in increasing b (D: {h: progresses}); the point estimate and n
    resamples with the shared numbers of resample_indices (the step chosen again in each)."""
    if not points:
        raise StopAndAsk("an arm has no measured point")
    choose, read = HISTORIES[n_hist]
    pc, pr = _parts_of(n_hist)
    bs = [b for b, _ in points]
    est, chosen = [], []
    Rr = np.empty((n, len(points)))
    for j, (b, D) in enumerate(points):
        n_cand = len(D[choose[0]])
        R_b, idx = v1_point_R(D, n_hist, dstar_inf)
        est.append(R_b)
        chosen.append(idx)
        M = _hist_array(D, set(choose) | set(read), n_cand)
        tab = resample_table(q, b, n)
        ci, ri = tab[pc], tab[pr]
        cm = M[ci].sum(axis=1) / ci.shape[1]
        rm = M[ri].sum(axis=1) / ri.shape[1]
        if np.isnan(cm).any() or np.isnan(rm).any():
            raise StopAndAsk("a resample drew a history that was not measured")
        sel = np.argmax(cm, axis=1)
        rows = np.arange(n)
        d = rm[rows, sel]
        d[cm[rows, sel] == -INF] = -INF
        Rr[:, j] = d / dstar_inf
    point_cr = read_crossing(list(zip(bs, est)), tau)
    cross = [crossing_value(read_crossing(list(zip(bs, (float(x) for x in Rr[r]))), tau)) for r in range(n)]
    out = _summary(point_cr, cross, lo, hi)
    out.update(points=[[b, R] for b, R in zip(bs, est)], chosen=chosen, n_cand=n_cand, tau=tau, n_hist=n_hist)
    return out


def main_step_marks(res):
    """sec. 3.7 6: in the main measurement, the steps chosen at the two points around the point estimate's crossing
    (inside) at the grid's largest or smallest candidate are marked (the grid is not set again)."""
    marks = []
    if res["crossing"] == "inside":
        i = res["pair"]
        sel = (res["chosen"][i - 1], res["chosen"][i])
        if res["n_cand"] - 1 in sel:
            marks.append("main_step_at_max")
        if 0 in sel:
            marks.append("main_step_at_min")
    return marks


def resample_v2(q, points, alpha_inf, n=N_RESAMPLE, lo=LO_RANK, hi=HI_RANK):
    """3.9 for a version (ii) arm: points is [(b, alpha)] ({h: alpha_h}, h = 1..16); tau 0.9."""
    if not points:
        raise StopAndAsk("an arm has no measured point")
    bs = [b for b, _ in points]
    est = [R1_of(alpha_mean(a, V2_HISTORIES), alpha_inf) for _, a in points]
    den = max(alpha_inf, 0.0) ** 2
    Rr = np.empty((n, len(points)))
    for j, (b, a) in enumerate(points):
        M = np.full(len(V2_HISTORIES) + 1, np.nan)
        for h in V2_HISTORIES:
            if h not in a:
                raise StopAndAsk(f"history {h} has no alpha")
            M[h] = a[h] if finite(a[h]) else np.inf
        vals = M[resample_table(q, b, n)["v2_16"]]
        bad = ~np.isfinite(vals).all(axis=1)
        m = vals.sum(axis=1) / vals.shape[1]
        R = np.maximum(m, 0.0) ** 2 / den
        R[bad] = -INF
        Rr[:, j] = R
    point_cr = read_crossing(list(zip(bs, est)), TAU)
    cross = [crossing_value(read_crossing(list(zip(bs, (float(x) for x in Rr[r]))), TAU)) for r in range(n)]
    out = _summary(point_cr, cross, lo, hi)
    out.update(points=[[b, R] for b, R in zip(bs, est)], tau=TAU, n_hist=len(V2_HISTORIES))
    return out


def _ratio(x, y, undecided):
    if (x == 0 and y == 0) or (math.isinf(x) and math.isinf(y)):
        return undecided
    if y == 0 or math.isinf(x):
        return INF
    if x == 0 or math.isinf(y):
        return 0.0
    return x / y


def ratio_point(x, y):
    """The point estimate of B(arm) / B(beta0): (value, None) or (None, reason) for 0/0 and inf/inf."""
    r = _ratio(x, y, None)
    return (None, "the ratio is undecided (0/0 or inf/inf)") if r is None else (r, None)


def ratio_interval(c_arm, c_base, lo=LO_RANK, hi=HI_RANK):
    """The interval of B(arm) / B(beta0) from the same resamples: 0/0 and inf/inf are 0 for the lower end and +inf for
    the upper end."""
    a = [float(x) for x in c_arm]
    b = [float(x) for x in c_base]
    if len(a) != len(b):
        raise StopAndAsk("the two arms have different numbers of resamples")
    low = interval([_ratio(x, y, 0.0) for x, y in zip(a, b)], lo, hi)[0]
    up = interval([_ratio(x, y, INF) for x, y in zip(a, b)], lo, hi)[1]
    return low, up


# ----------------------------------------------------------------------------- 3.10: extension

def extend_v1(state, short_low, short_high, kappa):
    """One extension step of a version (i) arm. state: b0s (the current b0's, base and extended), points (measured
    b's), count {low, high}, blocked {low, high}. Returns (added [(side, b0, b)], new state, finished, marks)."""
    st = dict(b0s=list(state["b0s"]), points=list(state["points"]), count=dict(state["count"]),
              blocked=dict(state["blocked"]))
    added, marks = [], []
    for side, short in (("low", short_low), ("high", short_high)):
        if not short or st["blocked"][side] or st["count"][side] >= EXT_MAX_V1:
            continue
        b0 = min(st["b0s"]) / 2 if side == "low" else max(st["b0s"]) * 2
        b = round_half_up(kappa * b0)
        if b == 0 or b in st["points"] or b > B_MAX:
            st["blocked"][side] = True
            marks.append(f"cannot_extend_{side}")
            continue
        added.append((side, b0, b))
        st["b0s"].append(b0)
        st["points"].append(b)
        st["count"][side] += 1
    for side, short in (("low", short_low), ("high", short_high)):
        if short and st["count"][side] >= EXT_MAX_V1 and not any(a[0] == side for a in added):
            marks.append(f"extension_limit_{side}")
    return added, st, not added, marks


def extend_v2(state, kind, c):
    """One extension step of a version (ii) arm. state: jlo, jhi (the window's j range), points, count {low, high},
    blocked {low, high}; kind is the crossing (inside, below, above). Two points per step on the short side."""
    st = dict(jlo=state["jlo"], jhi=state["jhi"], points=list(state["points"]), count=dict(state["count"]),
              blocked=dict(state["blocked"]))
    if kind == "inside":
        return [], st, True, []
    side = "low" if kind == "below" else "high"
    if st["blocked"][side] or st["count"][side] >= EXT_MAX_V2:
        return [], st, True, [f"extension_limit_{side}"] if not st["blocked"][side] else []
    js = (st["jlo"] - 1, st["jlo"] - 2) if side == "low" else (st["jhi"] + 1, st["jhi"] + 2)
    if side == "low":
        st["jlo"] -= 2
    else:
        st["jhi"] += 2
    added, marks = [], []
    for j in js:
        b = round_half_up(c * 2.0 ** j)
        if b == 0 or b in st["points"] or b > B_MAX:
            continue
        added.append((side, j, b))
        st["points"].append(b)
    st["count"][side] += 1
    if len(added) < 2:
        st["blocked"][side] = True
        marks.append(f"cannot_extend_{side}")
    return added, st, not added, marks


# ----------------------------------------------------------------------------- 3.11: recorded only

def s_hat(read_deltas):
    """read_deltas: the chosen candidate's read-half progresses at the three points around the crossing. Each point
    gives std (ddof 1) / mean, None when the mean is not positive or a progress is not finite; s_hat is the median of
    the finite ones (None when none)."""
    per = []
    for xs in read_deltas:
        a = np.array(xs, dtype=np.float64)
        if a.size < 2 or not np.isfinite(a).all():
            per.append(None)
            continue
        m = float(a.sum() / a.size)
        per.append(float(np.std(a, ddof=1)) / m if m > 0 else None)
    ok = [x for x in per if x is not None and math.isfinite(x)]
    return (float(np.median(np.array(ok))) if ok else None), per


def excess_kurtosis(x):
    """m4 / m2^2 - 3 with central moments divided by n; nan when m2 is 0."""
    a = np.asarray(x, dtype=np.float64)
    d = a - a.sum() / a.size
    m2 = float(np.square(d).sum() / a.size)
    m4 = float(np.square(np.square(d)).sum() / a.size)
    return math.nan if m2 == 0 else m4 / (m2 * m2) - 3.0


# ----------------------------------------------------------------------------- 3.12: estimates

def check_tc(tc):
    if not isinstance(tc, dict) or sorted(tc) != sorted(TC_KEYS) or not all(finite(tc[k]) and tc[k] >= 0
                                                                            for k in TC_KEYS):
        raise StopAndAsk(f"the time check must have the keys {list(TC_KEYS)} as non-negative finite numbers")
    return tc


def g_of_b(tc, b):
    """One batch gradient's time: the line through (1, g1), (16, g16), (64, g64) for b <= 64, and ceil(b / 64) t64 + o
    above (t64 = (g256 - g64) / 3, o = g64 - t64)."""
    if b <= 16:
        return tc["g1"] + (tc["g16"] - tc["g1"]) * (b - 1) / 15
    if b <= 64:
        return tc["g16"] + (tc["g64"] - tc["g16"]) * (b - 16) / 48
    t64 = (tc["g256"] - tc["g64"]) / 3
    return math.ceil(b / 64) * t64 + (tc["g64"] - t64)


def sizes_of(b):
    return set(CP.microbatches(b))


def estimate(tc, b=None, grads=0, states=0, fwd=0, new_shapes=0):
    """(gradients x g(b)) + (states x (NS5 + record)) + (forwards x population forward) + (new shapes x first)."""
    g = g_of_b(tc, b) if grads else 0.0
    return grads * g + states * (tc["ns5"] + tc["record"]) + fwd * tc["fwd_bf16"] + new_shapes * tc["first_shape"]


def v1_point_s(tc, K, b, n_hist, n_cand, new_shapes=0):
    return estimate(tc, b, grads=n_hist * K, states=n_hist, fwd=n_hist * n_cand, new_shapes=new_shapes)


def v2_point_s(tc, K, b, new_shapes=0):
    n = len(V2_HISTORIES)
    return estimate(tc, b, grads=n * K, states=n, new_shapes=new_shapes)


def c256_point_s(tc, K, new_shapes=0):
    n = len(C256_HISTORIES)
    return estimate(tc, 256, grads=n * K, states=n, new_shapes=new_shapes)


def up_two_v1(kappa, p, points):
    """The two points reserved above an arm: round(kappa 8p), round(kappa 16p) without 0, duplicates and points over
    32,768."""
    out = []
    for b0 in (8 * p, 16 * p):
        b = round_half_up(kappa * b0)
        if b == 0 or b in points or b in out or b > B_MAX:
            continue
        out.append(b)
    return out


def up_two_v2(c, jhi, points):
    out = []
    for j in (jhi + 1, jhi + 2):
        b = round_half_up(c * 2.0 ** j)
        if b == 0 or b in points or b in out or b > B_MAX:
            continue
        out.append(b)
    return out


def _new(sizes, used):
    new = sizes - used
    used |= sizes
    return len(new)


def item_estimates(tc, used_sizes, *, p, n_cand, arm_pts, window, b1_mode, p2, p2_s3_points, beta0_b0s):
    """Every item's estimate (3.12) in priority order, each assuming the items before it are in: a list of dicts
    (item, arms, estimate_s, empty). arm_pts: {arm: points} of the buildable version (i) arms; window: {arm: (c, jhi,
    points)} or None when version (ii) cannot be measured; p2: whether (x) is an item."""
    check_tc(tc)
    used = set(used_sizes)
    out = []
    for item, arms in ITEMS:
        if item in ("i", "ii", "iii", "iv", "v", "vi", "vii"):
            arms = [a for a in arms if a in arm_pts]
            total, sizes = 0.0, set()
            for a in arms:
                n_hist = 96 if a in MAIN_ARMS else 48
                pts = list(arm_pts[a]) + up_two_v1(CP.KAPPA[a], p, arm_pts[a])
                for b in pts:
                    total += v1_point_s(tc, CP.K_OF[a], b, n_hist, n_cand)
                    sizes |= sizes_of(b)
            out.append(dict(item=item, arms=arms, estimate_s=total + _new(sizes, used) * tc["first_shape"],
                            empty=not arms))
        elif item == "viii":
            if window is None:
                out.append(dict(item=item, arms=[], estimate_s=0.0, empty=True))
                continue
            total, sizes = 0.0, set()
            for a in ITEM_ARMS["viii"]:
                c, jhi, pts = window[a]
                for b in list(pts) + up_two_v2(c, jhi, pts):
                    total += v2_point_s(tc, CP.K_OF[a], b)
                    sizes |= sizes_of(b)
            out.append(dict(item=item, arms=list(ITEM_ARMS["viii"]), estimate_s=total + _new(sizes, used)
                            * tc["first_shape"], empty=False))
        elif item == "ix":
            included_arms = [a for e in out if e["item"] in ("i", "ii", "iii", "iv", "v", "vi", "vii")
                             for a in e["arms"]]
            arms = [a for a in included_arms if 256 not in arm_pts[a]]
            total = sum(c256_point_s(tc, CP.K_OF[a]) for a in arms)
            new = _new(sizes_of(256), used) if arms else 0
            out.append(dict(item=item, arms=arms, estimate_s=total + new * tc["first_shape"], empty=not arms))
        else:  # x: P2
            if not p2:
                out.append(dict(item=item, arms=[], estimate_s=0.0, empty=True))
                continue
            sizes = {CP.MB, 1}
            total = estimate(tc, grads=0, states=1) + tc["pop_grad"] + (1 + len(COARSE_K) + 2) * tc["fwd_bf16"] \
                + 2 * tc["fwd_fp32"]
            total += len(S1_HISTORIES) * g_of_b(tc, 1)
            for b in GRID_ONE:
                total += estimate(tc, b, grads=len(V2_HISTORIES), states=len(V2_HISTORIES))
                sizes |= sizes_of(b)
            for b in p2_s3_points:
                total += estimate(tc, b, grads=16, states=16, fwd=16 * n_cand)
                sizes |= sizes_of(b)
            for a in ("beta0", "beta0.95"):
                pts, _ = arm_points(CP.KAPPA[a], beta0_b0s)
                for b in pts + up_two_v1(CP.KAPPA[a], p, pts):
                    total += v1_point_s(tc, CP.K_OF[a], b, 48, n_cand)
                    sizes |= sizes_of(b)
            out.append(dict(item=item, arms=["beta0", "beta0.95"], estimate_s=total + _new(sizes, used)
                            * tc["first_shape"], empty=False))
    return out


def p2_stage3_points(points):
    """(x)'s stage 3 for the estimate: P1's last-version stage-3 points; up to 5 by adding GRID_ONE points above the
    largest (to 32,768), then below the smallest; the largest 5 when there are more."""
    pts = sorted(set(points))
    while len(pts) < 5:
        above = [g for g in GRID_ONE if g > pts[-1]]
        below = [g for g in GRID_ONE if g < pts[0]]
        if above:
            pts.append(above[0])
        elif below:
            pts.insert(0, below[-1])
        else:
            break
    return pts[-5:]


# ----------------------------------------------------------------------------- 3.13: inclusion

def include_items(used_s, cap_s, estimates):
    """estimates: [(item, seconds)] in priority order (non-items left out). An item is in while used + the items in
    so far + its estimate <= cap; the first that is not stops the rest. consult when (i) or (ii) is not in."""
    total = used_s
    included, out = [], []
    stopped = False
    for item, est in estimates:
        ok = not stopped and total + est <= cap_s
        if ok:
            total += est
            included.append(item)
        else:
            stopped = True
        out.append(dict(item=item, estimate_s=est, included=ok))
    present = [i for i, _ in estimates]
    consult = any(i in present and i not in included for i in KEEP_ITEMS)
    return dict(items=out, included=included, consult=consult, total_s=total)


def before_point(used_s, cap_s, point_s, pending, *, current=None, base_done=False):
    """Before a point: point_s + the pending items' estimates (pending: [(item, seconds)] of the included items not
    yet started, priority order) <= cap - used? If not, the pending items from the back are dropped ((iii) on only).
    Still not: consult for (i) and (ii), stop_extending for an arm with all its base points, cap_unmeasured
    otherwise."""
    remaining = cap_s - used_s
    pend = list(pending)
    total = point_s + sum(e for _, e in pend)
    dropped = []
    while total > remaining and pend and pend[-1][0] not in KEEP_ITEMS:
        item, est = pend.pop()
        dropped.append(item)
        total -= est
    if total <= remaining:
        result = "ok"
    elif current in KEEP_ITEMS:
        result = "consult"
    else:
        result = "stop_extending" if base_done else "cap_unmeasured"
    return dict(result=result, dropped=dropped, remaining_s=remaining, point_s=point_s, total_s=total)
