"""exp03 stream M stage 2: the measured knee b* of each level and its interval (spec 11-3d, stream W 5.2-5.4).

    python scripts/track3_muonh_s2_bstar.py --plan <the plan tool's --out JSON> --out <json> [--draws <npz>] [--final]
        [--expect-level-digest <level>=<SHA-256> ...]

numpy and the standard library only (no torch). --plan is the only file read (decision 82): no ledger, no W&B, no
estimate, no todo9.md. scripts/track3_sweep_plan.py's Fit and scripts/track3_muonh_s2_plan.py's k_bound, pair, crossing,
extras and FINAL are imported and not changed.
Premises (exit 1, nothing written): commit3 true; constants target 3.28 and sigma 0.0013; every fit in the plan equal
to the refit of the level's points (relative 1e-12); every --expect-level-digest equal to that level's digest.
A level is final when its LR is selected or edge_flag, every batch is FINAL, no batch outside 1/4x-4x is not_decided
and the plan submits no sweep run of it; otherwise it is not_final (exit 0). --final (decision 87, todo9 434 and 441)
is refused for a plan made before 2026-11-07 23:59 EDT, for one made without --queue (its queue is null: no running or
queued job can be seen; revision 1) and for one with a batch whose job is running or queued; it makes the
not_final levels whose LR is selected final: a batch that is not FINAL, or added outside 1/4x-4x without a final row,
is unidentified, and a not_decided batch outside is decided again by the plan tool's rule (added: unidentified).
Per final level:
  points    the plan's points in their order (job id, decision 43-16; never re-sorted); A7's reproductions are no point.
  K*        identified: the refit's exp((3.28 - alpha) / beta), Fieller interval and se; censored_above: K_max(b), a
            lower bound; any other state: none.
  b*        the pairs as the plan tool's pair (5.3-1), the knee as its crossing (5.3-2, 5.3-4); b* is the ln b
            interpolation of r between the knee pair and the one before it, at the smaller batch's coordinate, with
            x sqrt2 and x2 recorded (5.3-3). A bound on either pair leaves b* between the two coordinates (5.3-3,
            decision 85). r going back to <= 0.6 after the knee is counted as recrossing.
  draws     numpy default_rng(20261025 + 100 x 1 + l) (l: 0.95 0, 0.929 1, 0.975 2), one normal(0, 0.0013) matrix of
            10,000 x the number of points, its columns in the points' order. An identified batch is refitted on its
            fitted values + its columns (beta >= 0: no K* in that draw, the pair undecided, decision 86); censored_above
            keeps K_max(b) and the other states no K*. 0 below the range, +inf above, nan undetermined.
  interval  undetermined and between-coordinates draws over 2.5% (count x 40 > draws) leave it undetermined; otherwise
            quantile_ext's 2.5% and 97.5% of the others (5.4-1, decision 88). Decision 86's sensitivity: the same
            with every draw in which an identified batch has no K* counted undetermined (streamW_bstar.py's knee).
  r(b)      pairs identified on both sides: the quantiles of the draws with both K* (decision 83); 5.3-5's mark is
            marked (the whole interval below 0.5), not_marked or not_determinable (spec 11-3d 4.3).
  A7        the base level, once its four reproductions are complete: b* with every run, a point only (decision 84),
            and the loss difference of each run and its reproduction at the same K.
  target    decision 61's calibration target of the base level (not_covered_by_decision_61 between coordinates).
rho_obs(l) = b*(l) / b*(0.95), its interval from the draws of the same number (5.4-2). The console gets a few lines
per level; --out the JSON; --draws the draws (npz, written with fixed zip times so that the same input gives the same
bytes) for stage 3 (RQ3).
"""
import argparse
import datetime
import hashlib
import json
import math
import platform
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_s2_ledger as S2  # noqa: E402
import track3_muonh_s2_plan as PL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

TARGET, SIGMA = 3.28, 0.0013  # stream W 5.2-1, 5.4-1
R_LIMIT, R_MARK = PL.R_LIMIT, 0.5  # stream W 5.3-1, 5.3-5
N_DRAWS = 10_000
SEED0, M_MUONH = 20261025, 1  # stream W 5.4-1: 20261025 + 100 m + l, MuonH m = 1
ELL = {"0950": 0, "0929": 1, "0975": 2}  # todo9: the base level, the smaller beta, the larger beta
BASE_LEVEL, B1, FOUR_X = S2.BASE_LEVEL, S2.B1, 2097152
REL = 1e-12
DEADLINE = datetime.datetime.fromisoformat("2026-11-07T23:59:00-05:00")  # todo9 441; EST after 11/1
BUSY = re.compile(r"is running|is in the queue")  # the plan tool's reasons of a running or queued job
SCHEMA = "track3_muonh_s2_bstar draws v1"
STATUS = ("ok", "below_range", "above_range", "undetermined", "between_coordinates", "ok_undecided_after_knee")
OK, BELOW, ABOVE, UNDET, BETWEEN, OK_AFTER = range(len(STATUS))
PAIR_STATES = ("", "exceeds", "not_exceeds", "undecided")
EXC, NOT, UND = 1, 2, 3
CHECK_5_3_5 = "check (1)-(4) of stream W 5.3-5 in the chat before b* is given"
CANNOT_5_3_5 = "the 0.5 mark cannot be judged: the chat decides (spec 11-3d 4.3)"


class BstarError(Exception):
    pass


def seed_for(m, ell):
    return SEED0 + 100 * m + ell


def level_seed(level):
    return seed_for(M_MUONH, ELL[level])


def digest(points):
    """Sec. 5: SHA-256 of the points as [run_id, K, repr(L)] in their order."""
    text = json.dumps([[p["run_id"], p["K"], repr(p["L"])] for p in points], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jnum(x):
    """A float for the JSON: None for nan, "inf" for +inf."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


def quantile_ext(v, q):
    """numpy's default (linear) quantile on [0, +inf]: an interpolation whose lower value is 0 is 0 (decision 88,
    applied first), one that involves +inf is +inf; without 0 and +inf it is np.percentile, as streamW_bstar.py's."""
    v = np.sort(np.asarray(v, dtype=float))
    if np.all(np.isfinite(v)) and not np.any(v == 0):
        return float(np.percentile(v, q))
    h = (len(v) - 1) * q / 100.0
    i = int(math.floor(h))
    f = h - i
    lo, hi = v[i], v[min(i + 1, len(v) - 1)]
    if lo == 0:
        return 0.0
    if math.isinf(lo) or (f > 0 and math.isinf(hi)):
        return math.inf
    return float(lo + f * (hi - lo))


def interval(values):
    """Stream W 5.4-1 on draws with nan for undetermined: undetermined over 2.5% (in integers), else the quantiles."""
    n, und = len(values), int(np.isnan(values).sum())
    out = dict(n=n, n_undetermined=und, undetermined_fraction=und / n)
    if und * 40 > n:
        return dict(out, status="undetermined", lo=None, hi=None)
    v = values[~np.isnan(values)]
    return dict(out, status="ok", lo=quantile_ext(v, 2.5), hi=quantile_ext(v, 97.5))


def ratio(a, b):
    """Stream W 5.4-2: 0/x = 0, inf/x = inf, x/0 = inf, x/inf = 0, 0/inf = 0, inf/0 = inf; 0/0, inf/inf and nan: nan."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a, dtype=float) / np.asarray(b, dtype=float)


# ----------------------------------------------------------------------------- the plan

def read_plan(path):
    raw = Path(path).read_bytes()
    try:
        plan = json.loads(raw)
    except ValueError as e:
        raise BstarError(f"{path} is not JSON ({e})") from None
    if plan.get("commit3") is not True:
        raise BstarError("commit3 is not true: no loss is used before commit 3 (decision 46)")
    c = plan.get("constants") or {}
    if c.get("target") != TARGET or c.get("sigma") != SIGMA:
        raise BstarError(f"constants target {c.get('target')!r} and sigma {c.get('sigma')!r}, not {TARGET} and {SIGMA} "
                         "(stream W 5.2-1, 5.4-1)")
    return plan, hashlib.sha256(raw).hexdigest()


def not_final(plan, lv):
    """(the reasons the level is not final, whether --final may decide it): sec. 2's conditions 1-4."""
    lr = lv["lr"]["state"]
    if lr not in ("selected", "edge_flag"):
        return [f"the LR is {lr}"], False
    why = [f"{r['b']}x B {r['batch_tokens']} is {r['state']}" for r in lv["batches"] or []
           if r["state"] not in PL.FINAL]
    why += [f"{e['b']}x outside 1/4x-4x is not_decided ({e['reason']})" for e in lv["extras"] or []
            if e["decision"] == "not_decided"]
    why += [f"the plan submits a sweep run at B {e['batch_tokens']} K {e['train_steps']}" for e in plan["submit"]
            if e["role"] == "sweep" and e["level"] == lv["level"]]
    return why, True


def check_final(plan):
    """Decision 87: --final is refused before the deadline, for a plan made without --queue and while a batch's job runs
    or waits in the queue."""
    try:
        made = datetime.datetime.fromisoformat(plan["generated_at"])
        early = made < DEADLINE
    except (KeyError, TypeError, ValueError) as e:
        raise BstarError(f"the plan's generated_at {plan.get('generated_at')!r} cannot be compared with the deadline "
                         f"({type(e).__name__}); --final is refused") from None
    if early:
        raise BstarError(f"the plan was made at {plan['generated_at']}, before {DEADLINE.isoformat()}: --final is "
                         "refused (decision 87)")
    if plan.get("queue") is None:
        raise BstarError("the plan was made without --queue: running or queued jobs cannot be checked; --final is "
                         "refused (decision 87, revision 1)")
    busy = [f"level {lv['level']} B {r['batch_tokens']}: {r['reason']}" for lv in plan["levels"]
            for r in lv["batches"] or [] if BUSY.search(r.get("reason") or "")]
    if busy:
        raise BstarError(f"a submitted job runs to its end (todo9 441): {'; '.join(busy)}; --final is refused")


def at_deadline(lv):
    """Decision 87: (rows, extras' decisions, what changed) of a level at the deadline."""
    rows = {r["batch_tokens"]: dict(r) for r in lv["batches"]}
    decided = {e["batch_tokens"]: e["decision"] for e in lv["extras"] or []}
    changed = []

    def unidentified(b, was, why):
        old = rows.get(b) or dict(b=PL.b_text(b), batch_tokens=b, points=None, fit=None)
        rows[b] = dict(old, state="unidentified", reason=f"deadline: {was}: {why}")
        changed.append(dict(b=PL.b_text(b), batch_tokens=b, was=was, reason=rows[b]["reason"]))

    for b in sorted(rows):
        if rows[b]["state"] not in PL.FINAL:
            unidentified(b, rows[b]["state"], rows[b].get("reason") or rows[b].get("rule"))
    for b in sorted(decided):
        if decided[b] == "add" and b not in rows:
            unidentified(b, "no row", "added outside 1/4x-4x and not run")
    again = PL.extras(rows)
    for b in (PL.LOW_EXTRA, PL.HIGH_EXTRAS[0]):
        if decided.get(b) == "not_decided":
            decided[b] = again[b][0]
            if decided[b] == "add":
                unidentified(b, "not_decided", f"decided at the deadline: {again[b][1]}")
    eight, sixteen = PL.HIGH_EXTRAS
    if decided.get(sixteen) == "not_decided":
        p = PL.pair(rows, eight // 2, eight) if decided.get(eight) == "add" else None
        decided[sixteen] = "add" if p is not None and p["state"] == "not_exceeds" else "not_added"
        if decided[sixteen] == "add":
            unidentified(sixteen, "not_decided", "decided at the deadline: (4x, 8x) does not exceed")
    return rows, decided, changed


# ----------------------------------------------------------------------------- K* and the pairs

def refit(points):
    """TP.Fit of the points, or None with fewer than two K."""
    if len(points) < 2:
        return None
    try:
        return TP.Fit([p["K"] for p in points], [p["L"] for p in points])
    except TP.PlanError:
        return None


def fit_dict(fit):
    if fit is None:
        return None
    lim = fit.fieller()
    return dict(n=fit.n, alpha=fit.alpha, beta=fit.beta, kstar=fit.kstar(), kstar_low=lim[0] if lim else None,
                kstar_high=lim[1] if lim else None, se_ln_kstar=fit.se_ln_kstar())


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= REL * abs(b)


def check_fit(level, b, plan_fit, mine):
    keys = ("n", "alpha", "beta", "kstar", "kstar_low", "kstar_high")
    bad = [k for k in keys if mine is None or not same(mine[k], plan_fit.get(k))]
    if bad:
        raise BstarError(f"level {level} B {b}: the refit of the plan's points differs from the plan's fit in "
                         f"{', '.join(bad)} (relative {REL})")


def kinds_of(rows, batches):
    out = {}
    for b in batches:
        kind = PL.k_bound(rows[b])[0]
        if kind == "open":
            raise BstarError(f"B {b} is {rows[b]['state']}, not final")
        out[b] = kind
    return out


def pair_draws(lnk, batches, kinds):
    """Stream W 5.3-1 in every draw, as the plan tool's pair with r = exp(ln K*(2b) - ln K*(b)): the pairs, their
    states (n, P), r (n, P; nan without r) and bounds (P)."""
    col = {b: j for j, b in enumerate(batches)}
    pairs = [(lo, lo * 2) for lo in batches if lo * 2 in col]
    n = lnk.shape[0]
    states = np.full((n, len(pairs)), UND, dtype=np.int8)
    r = np.full((n, len(pairs)), np.nan)
    bounds = []
    for i, (lo, hi) in enumerate(pairs):
        a, b = kinds[lo], kinds[hi]
        bound = {("value", "lower"): "lower", ("lower", "value"): "upper"}.get((a, b), "")
        bounds.append(bound)
        if "none" in (a, b) or (a, b) == ("lower", "lower"):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            ri = np.exp(lnk[:, col[hi]] - lnk[:, col[lo]])
        has = ~np.isnan(ri)
        r[:, i] = ri
        if bound == "":
            states[has, i] = np.where(ri[has] > R_LIMIT, EXC, NOT)
        elif bound == "lower":  # K*(2b) > K_max: exceeds if the lower bound does, else undecided
            states[has & (ri > R_LIMIT), i] = EXC
        else:  # K*(b) > K_max: does not exceed if the upper bound does not, else undecided
            states[has & (ri <= R_LIMIT), i] = NOT
    return pairs, states, r, bounds


def knee(states, r, bounds, coords):
    """Stream W 5.3-2..4 in every draw, the pairs smallest first as the plan tool's crossing: status, b* (0 below,
    +inf above, nan otherwise without a value), recrossing and the knee's index (-1 without one)."""
    n, P = states.shape
    k = np.full(n, -1)
    und = np.zeros(n, dtype=bool)
    for i in range(P):
        open_ = (k < 0) & ~und
        und |= open_ & (states[:, i] == UND)
        k[open_ & (states[:, i] == EXC)] = i
    status = np.full(n, ABOVE, dtype=np.int8)
    bstar = np.full(n, np.inf)
    status[und], bstar[und] = UNDET, np.nan
    status[k == 0], bstar[k == 0] = BELOW, 0.0
    lnb = np.log(np.asarray(coords, dtype=float))
    recross = np.zeros(n, dtype=bool)
    for i in range(P):
        m = k == i
        if not m.any():
            continue
        after = states[m, i + 1:]
        recross[m] = (after == NOT).any(axis=1)
        if i == 0:
            continue
        if bounds[i] or bounds[i - 1]:  # 5.3-3 (the knee pair) and decision 85 (the pair before it)
            status[m], bstar[m] = BETWEEN, np.nan
            continue
        t = (R_LIMIT - r[m, i - 1]) / (r[m, i] - r[m, i - 1])
        bstar[m] = np.exp(lnb[i - 1] + t * (lnb[i] - lnb[i - 1]))
        status[m] = np.where((after == UND).any(axis=1), OK_AFTER, OK)  # decision 86
    return status, bstar, recross, k


def values_of(status, bstar):
    """The draws' values for an interval: b*, 0 or +inf; nan for undetermined and between coordinates."""
    return np.where(np.isin(status, (UNDET, BETWEEN)), np.nan, bstar)


def draw_lnk(points, rows, batches, seed):
    """Stream W 5.4-1 (streamW_bstar.py's bootstrap_lnk): the noise and ln K* (draws, batches), nan without K*."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, SIGMA, size=(N_DRAWS, len(points)))
    lnk = np.full((N_DRAWS, len(batches)), np.nan)
    for j, b in enumerate(batches):
        if rows[b]["state"] == "censored_above":
            lnk[:, j] = math.log(rows[b]["k_max"])
        if rows[b]["state"] != "identified":
            continue
        cols = [i for i, p in enumerate(points) if p["batch_tokens"] == b]
        fit = TP.Fit([points[i]["K"] for i in cols], [points[i]["L"] for i in cols])
        y = (fit.alpha + fit.beta * fit.x) + noise[:, cols]
        beta = ((y - y.mean(axis=1, keepdims=True)) * (fit.x - fit.xbar)).sum(axis=1) / fit.sxx
        alpha = y.mean(axis=1) - beta * fit.xbar
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            lnk[:, j] = np.where(beta < 0, (TARGET - alpha) / beta, np.nan)
    return noise, lnk


def point_lnk(rows, batches, fits):
    out = np.full((1, len(batches)), np.nan)
    for j, b in enumerate(batches):
        if rows[b]["state"] == "identified":
            out[0, j] = (TARGET - fits[b].alpha) / fits[b].beta
        elif rows[b]["state"] == "censored_above":
            out[0, j] = math.log(rows[b]["k_max"])
    return out


def check_plan_tool(level, rows, added, pairs, states, r, status, k):
    """The measured pairs and knee against the plan tool's pair and crossing; their pair dicts."""
    theirs = [PL.pair(rows, lo, hi) for lo, hi in pairs]
    mine = [PAIR_STATES[s] for s in states[0]]
    if mine != [p["state"] for p in theirs] or any(
            (p["r"] is None) != bool(np.isnan(x)) or (p["r"] is not None and not same(float(x), p["r"]))
            for p, x in zip(theirs, r[0])):
        raise BstarError(f"level {level}: the pairs differ from the plan tool's pair: {mine} and "
                         f"{[p['state'] for p in theirs]} (an implementation inconsistency)")
    cross = PL.crossing(rows, added)
    kind = {OK: "crossing", OK_AFTER: "crossing", BETWEEN: "crossing", BELOW: "below", ABOVE: "above",
            UNDET: "undecided"}[int(status[0])]
    at = int(k[0]) if kind in ("crossing", "below") else next((i for i, s in enumerate(mine) if s == "undecided"), -1)
    if cross is None or cross["kind"] != kind or (kind != "above" and cross["pair"] != PL.b_text(pairs[at][0])):
        raise BstarError(f"level {level}: the knee {kind} differs from the plan tool's crossing {cross} (an "
                         "implementation inconsistency)")
    return theirs


# ----------------------------------------------------------------------------- one level

def bstar_text(status, b, coords, k):
    if status in (OK, OK_AFTER):
        return f"{b:.1f}"
    if status == BELOW:
        return f"< {coords[0]} (below the range, a bound)"
    if status == ABOVE:
        return f"> {coords[-1]} (above the range, a bound)"
    if status == BETWEEN:
        return f"between the coordinates {coords[k - 1]} and {coords[k]}"
    return "undetermined"


def end_text(x, coords):
    if x == 0:
        return f"< {coords[0]} (a bound)"
    if math.isinf(x):
        return f"> {coords[-1]} (a bound)"
    return f"{x:.1f}"


def interval_json(iv, coords=None):
    out = dict(iv, lo=jnum(iv["lo"]), hi=jnum(iv["hi"]))
    if coords is not None and iv["status"] == "ok":
        out["text"] = f"[{end_text(iv['lo'], coords)}, {end_text(iv['hi'], coords)}]"
    return out


def level_result(lv, rows, decided, seed):
    """Sec. 4.1-4.3 of one final level: (the JSON, the arrays of --draws, the b* draws)."""
    level, points = lv["level"], lv["points"]
    added = {b for b, d in decided.items() if d == "add"}
    batches = sorted(b for b in rows if b in S2.INSIDE or b in added)
    kinds = kinds_of(rows, batches)
    fits = {}
    for b in batches:
        fit = refit([p for p in points if p["batch_tokens"] == b])
        if rows[b].get("fit"):
            check_fit(level, b, rows[b]["fit"], fit_dict(fit))
        if rows[b]["state"] == "identified" and (fit is None or fit.kstar() is None or fit.fieller() is None):
            raise BstarError(f"level {level} B {b} is identified but its refit is not (an implementation "
                             "inconsistency)")
        fits[b] = fit
    lnk0 = point_lnk(rows, batches, fits)
    pairs, st0, r0, bounds = pair_draws(lnk0, batches, kinds)
    coords = [lo for lo, _ in pairs]
    s0, b0, rc0, k0 = knee(st0, r0, bounds, coords)
    theirs = check_plan_tool(level, rows, added, pairs, st0, r0, s0, k0)
    noise, lnk = draw_lnk(points, rows, batches, seed)
    n = N_DRAWS
    pairs_d, st, r, _ = pair_draws(lnk, batches, kinds)
    status, bstar, recross, k = knee(st, r, bounds, coords)
    vals = values_of(status, bstar)
    ok = np.isin(status, (OK, OK_AFTER))
    no_kstar = np.zeros(n, dtype=bool)
    for j, b in enumerate(batches):
        if kinds[b] == "value":
            no_kstar |= np.isnan(lnk[:, j])
    sens = interval(np.where(no_kstar, np.nan, vals))
    p0, bs0, kk = int(s0[0]), float(b0[0]), int(k0[0])
    point = dict(status=STATUS[p0], text=bstar_text(p0, bs0, coords, kk), recrossing=bool(rc0[0]),
                 knee_pair=PL.b_text(coords[kk]) if kk >= 0 else None, range_coordinates=[coords[0], coords[-1]])
    if p0 in (OK, OK_AFTER):
        point.update(bstar_tokens_smaller_coordinate=bs0, bstar_over_1x=bs0 / B1,
                     recorded_only=dict(bstar_tokens_geometric_coordinate=bs0 * math.sqrt(2),
                                        bstar_tokens_larger_coordinate=bs0 * 2))
    if p0 == BETWEEN:
        point["between_coordinates"] = [coords[kk - 1], coords[kk]]
    pair_out = []
    for i, ((lo, hi), p) in enumerate(zip(pairs, theirs)):
        row = dict(b=p["b"], lo=lo, hi=hi, r=p["r"], state=p["state"], bound=p["bound"], why=p.get("why"))
        if (kinds[lo], kinds[hi]) == ("value", "value"):
            miss = int(np.isnan(r[:, i]).sum())
            iv = interval(r[:, i])  # decision 83: only the draws with both K*
            row.update(r_interval=interval_json(iv), n_no_kstar=miss)
            if iv["status"] == "ok":
                row["mark_0_5"] = "marked" if iv["hi"] < R_MARK else "not_marked"
            else:
                row.update(mark_0_5="not_determinable", mark_why="the r interval is undetermined (decision 83)")
        else:
            why = "r is a bound in the measured data" if p["r"] is not None else "no r in the measured data"
            row.update(r_interval=None, n_no_kstar=None, mark_0_5="not_determinable", mark_why=why)
        if row["mark_0_5"] == "marked":
            row["note"] = CHECK_5_3_5
        elif row["mark_0_5"] == "not_determinable":
            row["note"] = CANNOT_5_3_5
        pair_out.append(row)
    batch_out = []
    for b in batches:
        rw, f = rows[b], fit_dict(fits[b])
        used = (f["kstar"] if kinds[b] == "value" else rw["k_max"] if kinds[b] == "lower" else None)
        batch_out.append(dict(b=PL.b_text(b), batch_tokens=b, state=rw["state"], reason=rw.get("reason") or
                              rw.get("rule"), k_max=rw.get("k_max"), kstar_kind=kinds[b], kstar_used=used,
                              fit=f, fit_used=kinds[b] == "value",
                              points=[dict(K=p["K"], L=p["L"], run_id=p["run_id"], job=p["job"]) for p in points
                                      if p["batch_tokens"] == b]))
    inside = [float(x) for x in np.percentile(bstar[ok], [2.5, 97.5])] if ok.any() else None
    draws = dict(seed=seed, n=n, noise_sha256=hashlib.sha256(np.ascontiguousarray(noise, dtype="<f8").tobytes())
                 .hexdigest(), interval=interval_json(interval(vals), coords),
                 quantiles_inside_range_only_tokens=inside,
                 median_tokens=float(np.median(bstar[ok])) if ok.any() else None,
                 counts={s: int((status == i).sum()) for i, s in enumerate(STATUS)},
                 recrossing=int(recross.sum()),
                 decision86_sensitivity=dict(rule="every draw in which an identified batch has no K* is undetermined "
                                                  "(streamW_bstar.py's knee); recorded only",
                                             n_undetermined=sens["n_undetermined"], status=sens["status"]))
    res = dict(batches=batch_out, pairs=pair_out, point=point, draws=draws,
               marked=[p["b"] for p in pair_out if p["mark_0_5"] == "marked"],
               not_determinable=[p["b"] for p in pair_out if p["mark_0_5"] == "not_determinable"])
    arrays = dict(batches=np.asarray(batches, dtype=np.int64),
                  batch_states=np.asarray([rows[b]["state"] for b in batches], dtype=str),
                  batch_bounds=np.asarray([kinds[b] for b in batches], dtype=str),
                  points_run_id=np.asarray([p["run_id"] for p in points], dtype=str),
                  points_K=np.asarray([p["K"] for p in points], dtype=np.int64),
                  points_L=np.asarray([p["L"] for p in points], dtype=np.float64),
                  points_batch=np.asarray([p["batch_tokens"] for p in points], dtype=np.int64),
                  points_digest=np.asarray(digest(points)), seed=np.asarray(seed, dtype=np.int64),
                  noise_sha256=np.asarray(draws["noise_sha256"]), lnk=lnk,
                  pairs=np.asarray(pairs_d, dtype=np.int64).reshape(-1, 2), pair_bounds=np.asarray(bounds, dtype=str),
                  r=r, pair_states=st, status=status, bstar=vals, recrossing=recross)
    calc = dict(status=p0, bstar=bs0, coords=coords, k=kk, states=st0[0], rows=rows, batches=batches, kinds=kinds,
                fits=fits, bounds=bounds)
    return res, arrays, vals, calc


# ----------------------------------------------------------------------------- A7 and decision 61 (the base level)

def a7_record(lv, calc):
    """Sec. 4.5 (decision 84): b* with every run, a point only, and the loss differences at the same K."""
    a7 = lv.get("a7") or {}
    picks = a7.get("picks") or []
    reps = [p for p in lv.get("repro_points") or [] if isinstance(p.get("L"), (int, float))
            and not isinstance(p.get("L"), bool) and math.isfinite(p["L"])]
    by_id = {p["run_id"]: p for p in reps}
    done = [p for p in picks if p.get("state") == "complete" and p.get("repro_run_id") in by_id]
    if a7.get("state") != "planned" or len(picks) != 4 or len(done) != 4:
        return dict(state="not_yet", reason=f"A7 is {a7.get('state') or 'not planned'}, {len(done)} of 4 "
                                            "reproductions complete with a loss")
    rows, batches, points = dict(calc["rows"]), calc["batches"], lv["points"]
    fits, refits = dict(calc["fits"]), []
    for b in sorted({p["batch_tokens"] for p in reps}):
        if b not in rows or rows[b]["state"] != "identified":
            continue
        fit = refit([p for p in points if p["batch_tokens"] == b] + [p for p in reps if p["batch_tokens"] == b])
        state = ("identified" if fit.kstar() is not None and fit.fieller() is not None else
                 "unfittable" if fit.beta >= 0 else "unidentified")
        rows[b] = dict(rows[b], state=state, fit=dict(kstar=fit.kstar()))
        fits[b] = fit
        refits.append(dict(b=PL.b_text(b), batch_tokens=b, state=state, fit=fit_dict(fit),
                           kstar_first_runs=calc["fits"][b].kstar()))
    kinds = kinds_of(rows, batches)
    pairs, st, r, bounds = pair_draws(point_lnk(rows, batches, fits), batches, kinds)
    s, b, _, k = knee(st, r, bounds, calc["coords"])
    s, b, k = int(s[0]), float(b[0]), int(k[0])
    out = dict(state="recorded", note="recorded only; not added to the interval (stream W 5.8, decision 84)",
               batches=refits, status_all_runs=STATUS[s], text_all_runs=bstar_text(s, b, calc["coords"], k),
               status_first_runs=STATUS[calc["status"]], bstar_all_runs=None, bstar_first_runs=None,
               difference=None, ratio=None)
    if calc["status"] in (OK, OK_AFTER):
        out["bstar_first_runs"] = calc["bstar"]
    if s in (OK, OK_AFTER):
        out["bstar_all_runs"] = b
        if calc["status"] in (OK, OK_AFTER):
            out.update(difference=b - calc["bstar"], ratio=b / calc["bstar"])
    first = {p["run_id"]: p for p in points}
    out["same_k"] = [dict(batch_tokens=p["batch_tokens"], K=p["K"], run_id=p["repro_of"], repro_run_id=p["run_id"],
                          L=first[p["repro_of"]]["L"], L_repro=p["L"], delta_L=p["L"] - first[p["repro_of"]]["L"])
                     for p in reps if p.get("repro_of") in first]
    out.update(sigma=SIGMA, sqrt2_sigma=math.sqrt(2) * SIGMA)
    return out


def target61(calc):
    """Decision 61 (todo9 569-572): the calibration target of the base level."""
    s, coords = calc["status"], calc["coords"]
    if s in (OK, OK_AFTER):
        return dict(kind="point", tokens=calc["bstar"])
    note = "a substitute target: calibrated to it is marked (decision 61)"
    if s == BELOW:
        return dict(kind="below", tokens=coords[0], note=note)
    if s == ABOVE:
        return dict(kind="above", tokens=min(coords[-1], FOUR_X), note=note)
    if s == UNDET:
        i = next(i for i, x in enumerate(calc["states"]) if x == UND)
        return dict(kind="undecided", tokens=coords[i], note=note)
    return dict(kind="not_covered_by_decision_61", tokens=None,
                note="b* is between two coordinates: decision 61 does not cover it (spec 11-4's pre-registration)")


# ----------------------------------------------------------------------------- all levels

def parse_expect(items):
    out = {}
    for text in items or []:
        m = re.fullmatch(r"(?P<level>[0-9]{4})=(?P<sha>[0-9a-f]{64})", text)
        if not m:
            raise BstarError(f"--expect-level-digest {text!r} is not <level>=<SHA-256 in lowercase hex>")
        out[m["level"]] = m["sha"]
    return out


def evaluate(plan_path, final=False, expect=None):
    """(the JSON, the arrays of --draws, the console lines); BstarError if a premise fails."""
    plan, sha = read_plan(plan_path)
    expect = parse_expect(expect)
    if final:
        check_final(plan)
    digests = {lv["level"]: digest(lv["points"]) if lv.get("points") is not None else None for lv in plan["levels"]}
    for level, want in expect.items():
        if digests.get(level) != want:
            raise BstarError(f"level {level}: the points' digest is {digests.get(level)}, not {want} "
                             "(--expect-level-digest)")
    levels, arrays, draws, calcs = [], {}, {}, {}
    for lv in plan["levels"]:
        level = lv["level"]
        out = dict(level=level, beta=lv["beta"], ell=ELL[level], seed=level_seed(level), points_digest=digests[level],
                   n_points=len(lv["points"] or []), lr=dict(state=lv["lr"]["state"], selected=lv["lr"]["selected"]))
        why, can = not_final(plan, lv)
        rows = {r["batch_tokens"]: r for r in lv["batches"] or []}
        decided = {e["batch_tokens"]: e["decision"] for e in lv["extras"] or []}
        if why and not (final and can):
            levels.append(dict(out, state="not_final", reasons=why))
            continue
        if why:
            rows, decided, changed = at_deadline(lv)
            out.update(state="final", final_by="deadline", reasons_before_deadline=why, deadline_changes=changed)
        else:
            out.update(state="final", final_by="rules")
        out["extras_decided"] = {str(b): d for b, d in sorted(decided.items())}
        res, arr, vals, calc = level_result(lv, rows, decided, level_seed(level))
        out.update(res)
        if level == BASE_LEVEL:
            out["a7"] = a7_record(lv, calc)
            out["calibration_target_decision_61"] = target61(calc)
        levels.append(out)
        arrays.update({f"mu{level}_{k}": v for k, v in arr.items()})
        draws[level], calcs[level] = vals, calc
    rho = []
    for level in sorted(lv["level"] for lv in plan["levels"] if lv["level"] != BASE_LEVEL):
        missing = [x for x in (BASE_LEVEL, level) if x not in draws]
        if missing:
            rho.append(dict(level=level, state="not_final", reason=f"level {', '.join(missing)} is not final"))
            continue
        a, b = calcs[level], calcs[BASE_LEVEL]
        pa = values_of(np.asarray([a["status"]]), np.asarray([a["bstar"]]))
        pb = values_of(np.asarray([b["status"]]), np.asarray([b["bstar"]]))
        iv = interval(ratio(draws[level], draws[BASE_LEVEL]))
        rho.append(dict(level=level, state="final", point=jnum(float(ratio(pa, pb)[0])),
                        point_bstar=[STATUS[a["status"]], STATUS[b["status"]]], interval=interval_json(iv)))
    result = dict(
        script="scripts/track3_muonh_s2_bstar.py", spec="specs/exp03/11-3d_muonh_s2_bstar.md",
        plan=dict(path=str(plan_path), sha256=sha, origin_main=plan.get("origin_main"), inputs=plan.get("inputs"),
                  generated_at=plan.get("generated_at")),
        versions=dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine()),
        constants=dict(target=TARGET, sigma=SIGMA, r_limit=R_LIMIT, r_mark=R_MARK, n_draws=N_DRAWS,
                       seed_rule="20261025 + 100 x 1 + l", seeds={lv: level_seed(lv) for lv in ELL},
                       deadline=DEADLINE.isoformat()),
        final_flag=final, levels=levels, rho_obs=rho)
    arrays.update(schema=np.asarray(SCHEMA), status_codes=np.asarray(STATUS, dtype=str),
                  pair_state_codes=np.asarray(PAIR_STATES, dtype=str), numpy_version=np.asarray(np.__version__),
                  plan_sha256=np.asarray(sha), levels=np.asarray(sorted(draws), dtype=str))
    return result, arrays, lines(result)


def fmt(x, digits):
    return x if isinstance(x, str) or x is None else f"{x:.{digits}f}"


def lines(result):
    out = [f"plan {result['plan']['path']} (SHA-256 {result['plan']['sha256'][:12]}, origin/main "
           f"{(result['plan']['origin_main'] or '')[:12]}, made {result['plan']['generated_at']})"]
    for lv in result["levels"]:
        head = f"level {lv['level']} (beta {lv['beta']}, seed {lv['seed']}, {lv['n_points']} points"
        if lv["state"] == "not_final":
            out.append(f"{head}): not_final: {'; '.join(lv['reasons'])}")
            continue
        out.append(f"{head}, digest {lv['points_digest']}): final ({lv['final_by']})")
        out.append("  r: " + ", ".join(
            f"{p['b']} {p['state']}" + (f" {p['r']:.4f}" if p["r"] is not None else "")
            + (f" ({p['bound']} bound)" if p["bound"] else "")
            + (f" [{fmt(p['r_interval']['lo'], 4)}, {fmt(p['r_interval']['hi'], 4)}]"
               if p["r_interval"] and p["r_interval"]["status"] == "ok" else "")
            + f" {p['mark_0_5']}" for p in lv["pairs"]))
        d = lv["draws"]
        iv = d["interval"]
        out.append(f"  b*: {lv['point']['text']} ({lv['point']['status']}); interval "
                   f"{iv.get('text', iv['status'])} ({iv['n_undetermined']} of {iv['n']} undetermined); recrossing "
                   f"{d['recrossing']}; decision 86 sensitivity {d['decision86_sensitivity']['status']}")
        for p in lv["pairs"]:
            if p["mark_0_5"] != "not_marked":
                out.append(f"  {p['b']}x: {p['mark_0_5']}: {p['note']}")
        if "a7" in lv:
            a = lv["a7"]
            out.append(f"  A7: {a['state']}" + (f": every run {a['status_all_runs']} {a['text_all_runs']}"
                                                  if a["state"] == "recorded" else f": {a['reason']}"))
            t = lv["calibration_target_decision_61"]
            out.append(f"  calibration target (decision 61): {t['kind']} {t['tokens']}")
    for r in result["rho_obs"]:
        if r["state"] != "final":
            out.append(f"rho_obs {r['level']}: {r['state']} ({r['reason']})")
            continue
        iv = r["interval"]
        out.append(f"rho_obs {r['level']}: {fmt(r['point'], 4)} (b* {r['point_bstar'][0]} over "
                   f"{r['point_bstar'][1]}); interval {iv['status']} [{fmt(iv['lo'], 4)}, {fmt(iv['hi'], 4)}]")
    return out


def write_npz(path, arrays):
    """np.savez's layout with a fixed time in the zip, so that the same draws give the same bytes."""
    with open(path, "xb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            with z.open(info, "w", force_zip64=True) as g:
                np.lib.format.write_array(g, np.asanyarray(arrays[name]), allow_pickle=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, help="the --out JSON of scripts/track3_muonh_s2_plan.py (the only input)")
    ap.add_argument("--out", required=True, help="the JSON written (never overwritten)")
    ap.add_argument("--draws", help="the npz of the draws for stage 3 (never overwritten)")
    ap.add_argument("--final", action="store_true",
                    help="at the deadline (decision 87): batches that are not final are unidentified")
    ap.add_argument("--expect-level-digest", action="append", metavar="LEVEL=SHA256",
                    help="exit 1 unless the level's points have this digest (sec. 5); may be repeated")
    args = ap.parse_args(argv)
    try:
        for p in (args.out, args.draws):
            if p is not None and Path(p).exists():
                raise BstarError(f"{p} exists; a result is never overwritten")
        result, arrays, text = evaluate(args.plan, args.final, args.expect_level_digest)
        body = json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    except (BstarError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"ERROR: {type(e).__name__}: {e}; nothing is written", file=sys.stderr)
        return 1
    try:
        with open(args.out, "x") as f:
            f.write(body)
        if args.draws:
            write_npz(args.draws, arrays)
    except OSError as e:
        print(f"ERROR: the output cannot be written ({type(e).__name__}: {e})", file=sys.stderr)
        return 1
    print("\n".join(text))
    print(f"out: {args.out}" + (f", draws: {args.draws}" if args.draws else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
