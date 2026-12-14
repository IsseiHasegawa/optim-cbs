"""exp04 TODO4 revision 2 (todo/todo4.md "改定2で加えた決まり"): the measured critical batch size b* and its interval
(item 1), x0 and the predicted critical batch sizes (item 4), the gaps (item 5), which estimate is closer (item 6) and
the records of item 7. numpy and the standard library only; nothing is read or written here.

K* ranges (item 1): identified (value, K*, K*); censored above (lower, K_max, inf); censored below (upper, 0, the
smallest K); any other batch (unidentified, unfittable, failed, stopped, or not final yet) has none.
A pair (b, 2b): r(b) lies in [low of K*(2b) / high of K*(b), high of K*(2b) / low of K*(b)] (x / inf = 0, x / 0 = inf);
it exceeds if the low end is above 0.6, does not exceed if the high end is at most 0.6, and is undecided otherwise or
when a side has no range. The knee pair is the first that exceeds, smallest first; an undecided pair before it, or no
pair exceeding and one undecided, leaves b* undetermined. b* is the ln b interpolation of r between the knee pair and
the one before it, a pair's coordinate being its smaller batch; if either r is a bound, b* lies between the two
coordinates. The first pair exceeding gives b* < its coordinate, every pair not exceeding b* > the last coordinate;
when the batch rule was not used (revision 1 item 4 (b), or a batch stopped or not final) such a bound is written as
undetermined. The interval: Z = default_rng(20261213).standard_normal((10000, runs)), the runs ordered by batch, K,
seed (the base run 0) and run_id; an identified batch is refitted on its fitted values + sigma Z (beta >= 0: no
range in that draw), the other batches keep their range; a draw's value is b*, 0 below the range, +inf above, and
none if undetermined or between coordinates. Undetermined over 2.5% leaves the interval undetermined, else the 2.5%
and 97.5% quantiles (numpy's linear; an interpolation involving +inf is +inf), as stream W 5.4-1 and
paper/experiments/v3/streamW_bstar.py.
"""
import math

import numpy as np

R_LIMIT = 0.6                          # item 1: a pair exceeds when r > 0.6
R_LOW = 0.5                            # item 7: r below 0.5 is recorded
TARGET = 3.89389
SIGMA = 0.0013
BOOT_SEED, N_DRAWS = 20261213, 10_000  # item 1: the interval
X0_TEXT = "4.0261"                     # item 4: the value x0_exact() must round to
X0_RECORDED = (1.0, 0.25)              # item 6: judged alongside the main x0
HALF_BAND = 0.25                       # item 6: "about the same" is (g 2^-0.25, g 2^0.25)

UND, EXC, NOT = 0, 1, 2
PAIR_TEXT = {EXC: "exceeds", NOT: "does not exceed", UND: "undecided"}
OK, BELOW, ABOVE, UNDET, BETWEEN, NO_RULE = range(6)
STATUS_TEXT = {OK: "value", BELOW: "below the range", ABOVE: "above the range", UNDET: "undetermined",
               BETWEEN: "between two coordinates", NO_RULE: "undetermined (out of range, the batch rule not applied)"}
NO_VALUE = (UNDET, BETWEEN, NO_RULE)

# item 2: the base run's window as revision 2 fixed it from TODO3's records (tokens, compared rounded, within 1)
REV2_WINDOW = dict(
    s_hit=750, used_steps=[95, 190, 286, 381, 476, 572, 667],
    means=dict(core_up=343264, muonh_up=10442, core_lo=9933734, muonh_lo=301920, s1_d0=384246),
    within=dict(core_up=(157980, 546232), muonh_up=(4868, 16601)))
WITH, WITHOUT, SAME, UNDECIDED = "with", "without", "about the same", "not determined"


def jnum(x):
    """A number for JSON: +inf and -inf as text (json_text would make them null), nan as null."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


# ----------------------------------------------------------------------------- item 1: K* ranges, pairs, the knee

def k_range(state, kstar=None, k_max=None, k_min=None):
    if state == "identified":
        return dict(kind="value", lo=float(kstar), hi=float(kstar))
    if state == "censored_above":
        return dict(kind="lower", lo=float(k_max), hi=math.inf)
    if state == "censored_below":
        return dict(kind="upper", lo=0.0, hi=float(k_min))
    return dict(kind="none", lo=math.nan, hi=math.nan)


def pair_states(lo, hi):
    """lo, hi: (draws, batches) of each batch's K* range (equal for a value, nan without a range), the batches
    doubling in ascending order. The pairs' states, the ends of r and whether both sides are values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r_lo = lo[:, 1:] / hi[:, :-1]
        r_hi = hi[:, 1:] / lo[:, :-1]
    none = np.isnan(lo[:, 1:]) | np.isnan(lo[:, :-1])
    state = np.full(r_lo.shape, UND, dtype=np.int8)
    exceeds = ~none & (r_lo > R_LIMIT)
    state[exceeds] = EXC
    state[~none & ~exceeds & (r_hi <= R_LIMIT)] = NOT
    valued = ~none & (lo[:, 1:] == hi[:, 1:]) & (lo[:, :-1] == hi[:, :-1])
    return state, r_lo, r_hi, valued


def knee(state, r, valued, coords, rule_used=True):
    """Item 1 in every draw: status, b* (0 below, +inf above, nan without a value), the knee's index (-1 without one),
    recrossing (a pair not exceeding after the knee) and an undecided pair after the knee (recorded only)."""
    n, npairs = state.shape
    k = np.full(n, -1)
    und = np.zeros(n, dtype=bool)
    for i in range(npairs):
        open_ = (k < 0) & ~und
        und |= open_ & (state[:, i] == UND)
        k[open_ & (state[:, i] == EXC)] = i
    status = np.full(n, ABOVE, dtype=np.int8)
    bstar = np.full(n, math.inf)
    status[und], bstar[und] = UNDET, math.nan
    status[k == 0], bstar[k == 0] = BELOW, 0.0
    lnc = np.log(np.asarray(coords, dtype=float))
    recross = np.zeros(n, dtype=bool)
    und_after = np.zeros(n, dtype=bool)
    for i in range(npairs):
        m = k == i
        if not m.any():
            continue
        recross[m] = (state[m, i + 1:] == NOT).any(axis=1)
        und_after[m] = (state[m, i + 1:] == UND).any(axis=1)
        if i == 0:
            continue
        both = valued[m, i] & valued[m, i - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (R_LIMIT - r[m, i - 1]) / (r[m, i] - r[m, i - 1])
        status[m] = np.where(both, OK, BETWEEN)
        bstar[m] = np.where(both, np.exp(lnc[i - 1] + t * (lnc[i] - lnc[i - 1])), math.nan)
    if not rule_used:
        out = np.isin(status, (BELOW, ABOVE))
        status[out], bstar[out] = NO_RULE, math.nan
    return status, bstar, k, recross, und_after


def bset(status, bstar, k, coords):
    """b*'s possible values for item 5 and 6: value, between (two coordinates), upper (b* < c), lower (b* > c), none."""
    if status == OK:
        return dict(kind="value", value=float(bstar))
    if status == BETWEEN:
        return dict(kind="between", low=float(coords[k - 1]), high=float(coords[k]))
    if status == BELOW:
        return dict(kind="upper", value=float(coords[0]))
    if status == ABOVE:
        return dict(kind="lower", value=float(coords[-1]))
    return dict(kind="none")


def point(ranges, batches, rule_used):
    """b* of the records. ranges: {batch: k_range}, batches the measured batches (doublings, ascending)."""
    lo = np.array([[ranges[b]["lo"] for b in batches]], dtype=float)
    hi = np.array([[ranges[b]["hi"] for b in batches]], dtype=float)
    coords = batches[:-1]
    state, r_lo, r_hi, valued = pair_states(lo, hi)
    st, bs, k, rec, ua = knee(state, r_lo, valued, coords, rule_used)
    pairs = []
    for i, b in enumerate(coords):
        kinds = (ranges[b]["kind"], ranges[2 * b]["kind"])
        pairs.append(dict(b=b, b2=2 * b, kinds=list(kinds), state=PAIR_TEXT[int(state[0, i])],
                          r=float(r_lo[0, i]) if valued[0, i] else None,
                          r_low=None if "none" in kinds else jnum(r_lo[0, i]),
                          r_high=None if "none" in kinds else jnum(r_hi[0, i])))
    s, ki = int(st[0]), int(k[0])
    out = dict(status=STATUS_TEXT[s], code=s, batches=list(batches), coordinates=list(coords), pairs=pairs,
               rule_used=rule_used, knee_pair=[coords[ki], 2 * coords[ki]] if ki >= 0 else None,
               recrossing=bool(rec[0]), undecided_after_knee=bool(ua[0]), set=bset(s, bs[0], ki, coords),
               bstar=jnum(bs[0]) if s == OK else None)
    if s == OK:
        out.update(bstar_geometric=float(bs[0]) * math.sqrt(2), bstar_larger=float(bs[0]) * 2)
    return out


# ----------------------------------------------------------------------------- item 1: the interval

def columns(runs):
    """The runs of the fit in item 1's order: batch, K, seed (the base run's none as 0), run_id."""
    return sorted(runs, key=lambda p: (p["batch"], p["K"], p["seed"] or 0, p["run_id"]))


def z_matrix(n_runs, seed=BOOT_SEED, n=N_DRAWS):
    return np.random.default_rng(seed).standard_normal((n, n_runs))


def draw_ranges(cols, z, sigma, ranges, batches, fits):
    """lo, hi (draws, batches): an identified batch refitted on its fitted values + sigma x its columns of Z (beta >= 0:
    no range in that draw; K* is used as it is otherwise); the other batches keep the records' range."""
    n = z.shape[0]
    lo = np.empty((n, len(batches)))
    hi = np.empty((n, len(batches)))
    for j, b in enumerate(batches):
        rg = ranges[b]
        if rg["kind"] != "value":
            lo[:, j], hi[:, j] = rg["lo"], rg["hi"]
            continue
        idx = [i for i, p in enumerate(cols) if p["batch"] == b]
        x = np.log(np.asarray([cols[i]["K"] for i in idx], dtype=float))
        xbar = x.mean()
        sxx = ((x - xbar) ** 2).sum()
        y = (fits[b].alpha + fits[b].beta * x) + sigma * z[:, idx]
        beta = ((y - y.mean(axis=1, keepdims=True)) * (x - xbar)).sum(axis=1) / sxx
        alpha = y.mean(axis=1) - beta * xbar
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            k = np.where(beta < 0, np.exp((TARGET - alpha) / beta), math.nan)
        lo[:, j], hi[:, j] = k, k
    return lo, hi


def quantile_ext(v, q):
    """numpy's default (linear) quantile on the extended reals; an interpolation that involves +inf is +inf
    (streamW_bstar.py's quantile_ext, except at a weight of exactly 0)."""
    v = np.sort(np.asarray(v, dtype=float))
    if np.all(np.isfinite(v)):
        return float(np.percentile(v, q))
    h = (len(v) - 1) * q / 100.0
    i = int(math.floor(h))
    f = h - i
    lo, hi = v[i], v[min(i + 1, len(v) - 1)]
    if math.isinf(lo) or (f > 0 and math.isinf(hi)):
        return math.inf
    # a weight of 0 is no interpolation: the order statistic itself (streamW_bstar.py and numpy give 0 x inf = nan)
    return float(lo) if f == 0 else float(lo + f * (hi - lo))


def interval(values):
    """Undetermined (nan) draws over 2.5% leave it undetermined, else the 2.5% and 97.5% quantiles."""
    n, und = len(values), int(np.isnan(values).sum())
    out = dict(n=n, n_undetermined=und, undetermined_fraction=und / n)
    if und * 40 > n:
        return dict(out, status="undetermined", low=None, high=None)
    v = values[~np.isnan(values)]
    return dict(out, status="ok", low=quantile_ext(v, 2.5), high=quantile_ext(v, 97.5))


def bstar_draws(cols, z, sigma, ranges, batches, fits, rule_used):
    lo, hi = draw_ranges(cols, z, sigma, ranges, batches, fits)
    state, r_lo, _, valued = pair_states(lo, hi)
    st, bs, _, rec, _ = knee(state, r_lo, valued, batches[:-1], rule_used)
    return st, np.where(np.isin(st, NO_VALUE), math.nan, bs), rec


def bstar_interval(cols, z, sigma, ranges, batches, fits, rule_used):
    st, values, rec = bstar_draws(cols, z, sigma, ranges, batches, fits, rule_used)
    iv = interval(values)
    return dict(iv, low=jnum(iv["low"]), high=jnum(iv["high"]), sigma=sigma, recrossing=int(rec.sum()),
                counts={STATUS_TEXT[s]: int((st == s).sum()) for s in STATUS_TEXT})


# ----------------------------------------------------------------------------- item 4: x0 and the predictions

def x0_names():
    """The keys of item 6's three judgements: the main x0 as todo4.md writes it, then 1 and 0.25."""
    return [X0_TEXT] + [f"{v:g}" for v in X0_RECORDED]


def x0_exact():
    """b / estimate at which r(b) = 0.6 for per-step progress proportional to (1 - sqrt(estimate / b))^2:
    (1 - u)^2 / (1 - u / sqrt 2)^2 = 0.6 with u = sqrt(estimate / b), so u = (1 - sqrt 0.6) / (1 - sqrt 0.3)."""
    u = (1 - math.sqrt(R_LIMIT)) / (1 - math.sqrt(R_LIMIT / 2))
    return 1 / u ** 2


def response_ratio(x):
    """r(b) of that response at b = x estimate."""
    return ((1 - 1 / math.sqrt(x)) / (1 - 1 / math.sqrt(2 * x))) ** 2


# ----------------------------------------------------------------------------- item 5 and 6

def scaled(p, s):
    """p / b* over b*'s possible values (item 5's multiple; with log2, the gap)."""
    k = s["kind"]
    if k == "value":
        return dict(kind="value", value=p / s["value"])
    if k == "between":
        return dict(kind="range", low=p / s["high"], high=p / s["low"])
    if k == "upper":
        return dict(kind="more_than", value=p / s["value"])
    if k == "lower":
        return dict(kind="less_than", value=p / s["value"])
    return None


def log2_of(m):
    if m is None:
        return None
    return {k: (math.log2(v) if isinstance(v, float) else v) for k, v in m.items()}


def over(s, e):
    """b* / estimate (the x0 an estimate would need to meet b*), over b*'s possible values."""
    k = s["kind"]
    if k == "value":
        return dict(kind="value", value=s["value"] / e)
    if k == "between":
        return dict(kind="range", low=s["low"] / e, high=s["high"] / e)
    if k == "upper":
        return dict(kind="less_than", value=s["value"] / e)
    if k == "lower":
        return dict(kind="more_than", value=s["value"] / e)
    return None


def band(p_a, p_b):
    g = math.sqrt(p_a * p_b)
    return dict(g=g, low=g * 2 ** -HALF_BAND, high=g * 2 ** HALF_BAND)


def judge(s, p_with, p_without):
    """Item 6: every possible b* at or below the band's low end: the smaller prediction is closer; every one at or
    above its high end: the larger; every one inside the band (open): about the same; otherwise not determined."""
    bd = band(p_with, p_without)
    small, large = (WITH, WITHOUT) if p_with <= p_without else (WITHOUT, WITH)
    k = s["kind"]
    if k == "none":
        return UNDECIDED, bd
    lo, hi = {"value": (s.get("value"), s.get("value")), "between": (s.get("low"), s.get("high")),
              "upper": (0.0, s.get("value")), "lower": (s.get("value"), math.inf)}[k]
    if hi <= bd["low"]:
        return small, bd
    if lo >= bd["high"]:
        return large, bd
    if bd["low"] < lo and hi < bd["high"]:
        return SAME, bd
    return UNDECIDED, bd


def judge_by_gaps(v, p_with, p_without):
    """Item 6's equivalent for a value of b*: |gaps| within 0.5 of each other are about the same, else the smaller."""
    a, b = abs(math.log2(p_with / v)), abs(math.log2(p_without / v))
    if abs(a - b) < 2 * HALF_BAND:
        return SAME
    return WITH if a < b else WITHOUT


def comparison(means, within, x0, main, before, iv_main):
    """Items 4 to 6 from the window's means ({core_up, muonh_up, core_lo, muonh_lo, s1_d0} tokens), the window's
    ranges, x0, b* of the main fit and of the fit before seed 2, and the main b*'s interval (sigma 0.0013)."""
    est = dict(with_up=means["muonh_up"], without_up=means["core_up"], with_lo=means["muonh_lo"],
               without_lo=means["core_lo"], s1_d0=means["s1_d0"])
    pred = {k: x0 * v for k, v in est.items()}
    widths = dict(with_up=[x0 * within["muonh_up"][0], x0 * within["muonh_up"][1]],
                  without_up=[x0 * within["core_up"][0], x0 * within["core_up"][1]])
    s = main["set"]
    gaps = {k: dict(multiple=scaled(p, s), gap=log2_of(scaled(p, s))) for k, p in pred.items()}
    ends = []
    if iv_main.get("status") == "ok":
        for name in ("low", "high"):
            e = iv_main[name]
            e = math.inf if e == "inf" else float(e)
            ends.append((name, e))
    gaps_at_ends = {name: {k: (math.inf if e == 0 else (-math.inf if math.isinf(e) else math.log2(p / e)))
                           for k, p in pred.items() if k in ("with_up", "without_up")} for name, e in ends}
    s_before = before["set"]
    gaps_before = {k: log2_of(scaled(p, s_before)) for k, p in pred.items() if k in ("with_up", "without_up")}
    judged = {}
    for name, x in zip(x0_names(), (x0,) + X0_RECORDED):
        verdict, bd = judge(s, x * est["with_up"], x * est["without_up"])
        judged[name] = dict(x0=x, p_with=x * est["with_up"], p_without=x * est["without_up"], band=bd, closer=verdict)
    at_ends = {name: judge(dict(kind="value", value=e), pred["with_up"], pred["without_up"])[0] for name, e in ends}
    decided = {j["closer"] for j in judged.values() if j["closer"] != UNDECIDED}
    undecided = [n for n, j in judged.items() if j["closer"] == UNDECIDED]
    return dict(x0=x0, x0_text=X0_TEXT, estimates=est, predicted=pred, within=widths, gaps=gaps,
                gaps_at_interval_ends={n: {k: jnum(v) for k, v in d.items()} for n, d in gaps_at_ends.items()},
                gaps_before_seed2=gaps_before, closer=judged, closer_at_interval_ends=at_ends,
                closer_before_seed2=judge(s_before, pred["with_up"], pred["without_up"])[0],
                bstar_over_estimate=dict(with_up=over(s, est["with_up"]), without_up=over(s, est["without_up"])),
                disagree=len(decided) > 1, undetermined_x0=undecided)


# ----------------------------------------------------------------------------- item 7: the records

def low_ratios(main):
    """Pairs whose r is below 0.5 (a value, or a bound whose high end is below it) and those that may be."""
    below, maybe = [], []
    for p in main["pairs"]:
        if p["r"] is not None:
            if p["r"] < R_LOW:
                below.append(p["b"])
            continue
        lo, hi = p["r_low"], p["r_high"]
        if lo is None:
            continue
        hi = math.inf if hi == "inf" else hi
        lo = math.inf if lo == "inf" else lo
        if hi < R_LOW:
            below.append(p["b"])
        elif lo < R_LOW:
            maybe.append(p["b"])
    return dict(below=below, possibly_below=maybe, any=bool(below))


def finite_kstar(ranges, batch):
    """Item 7 (3): did batch reach the target at a finite K*? (revision 2's reading 3)"""
    rg = ranges.get(batch) or dict(kind="none")
    return {"value": "yes", "upper": "yes (K* below the smallest K)", "lower": "no (not reached up to K_max)",
            "none": "not known"}[rg["kind"]]
