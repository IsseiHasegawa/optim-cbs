"""exp07 part 14a (the request of 2026-12-25, sec. 3; todo/todo4.md, v4, approved 2026-12-25 12:03 EST): the rules of
a group's LR points as pure functions of the finished points, the stopping check (todo4.md "runの組み立て", change log
row 8 (b)) and the first check (todo4.md "順番" 1). Standard library only: exp07_group.py, todo4_rules.py and the
tests read it.

Moved from exp07_group.py (commit 29, SHA-256 45295faba3941b0213a068a109e32d8c9fdd3f7c5db397ba95edb1d5950b8540) with
their code unchanged: INF, ALL_ORDER, best_point, sweep and adaptive_walk. adaptive_matches is the one changed: it was
"the adaptive rule selects the point of least S in every group", and it is now the stopping check below.

R, the finished points of a group, is {point: (S, version, run_id)}, S +inf for a run that did not reach the target.
Numbers are compared as D(x) = Decimal(repr(float(x))); a ratio is compared by multiplying out (a <= f x b for
a / b <= f), which is exact, and recorded as the quotient's string.
"""
import math
from decimal import Decimal

INF = math.inf
ALL_ORDER = (4, 5, 3, 6, 2, 7, 1, 8)

STOP_CHECK_FACTOR = Decimal("1.03")  # todo4.md "runの組み立て": the stopping check's 1.03
FIRST_CHECK_POINTS = (4, 5)  # todo4.md "順番" 1
FIRST_CHECK_LO = Decimal("0.85")
FIRST_CHECK_HI = Decimal("1.15")


def D(x):
    """A number as the decimal of its shortest repr (a float's own digits)."""
    return Decimal(repr(float(x)))


def _finite(x):
    return x is not None and not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def _json_s(s):
    """S for a strict JSON record: +inf (not reached) as null."""
    return None if s is None or s == INF else s


# ----------------------------------------------------------------------------- moved from exp07_group.py

def best_point(R):
    """Least S, ties to the smaller LR (rules 2 and 7); None when R is empty."""
    return min(R, key=lambda p: (R[p][0], p)) if R else None


def sweep(rule, R):
    """The LR points (rules 1 to 5): ("run", p), ("ask", reason), ("unreached", reason) or ("done", marks)."""
    if rule == "all":
        for p in ALL_ORDER:
            if p not in R:
                return ("run", p)
        if all(R[p][0] == INF for p in range(1, 9)):
            return ("unreached", "rule 5: all 8 points ran and none reached the target")
    else:
        for p in (4, 5):
            if p not in R:
                return ("run", p)
        if R[4][0] == INF and R[5][0] == INF:
            return ("ask", "rule 3: points 4 and 5 both did not reach the target (adaptive)")
        inner = {p: R[p] for p in R if 1 <= p <= 8}
        b = best_point(inner)
        for q in (b - 1, b + 1):
            if 1 <= q <= 8 and q not in R:
                return ("run", q)
    b = best_point(R)  # rule 4, with the outer points run so far
    for at, nxt in ((1, 0), (0, -1), (8, 9), (9, 10)):
        if b == at and nxt not in R:
            return ("run", nxt)
    return ("done", ["edge"] if b in (-1, 10) else [])


def adaptive_walk(R):
    """Rules 2 and 4 applied to a line 3 group's finished points: the point the adaptive rule would select, or
    (None, why) when it asks or needs a point line 3 did not run."""
    walked = {}
    while True:
        s = sweep("adaptive", walked)
        if s[0] == "run":
            if s[1] not in R:
                return None, f"the adaptive rule asks for point {s[1]}, which this group did not run"
            walked[s[1]] = R[s[1]]
            continue
        if s[0] != "done":
            return None, s[1]
        return best_point(walked), f"the adaptive rule runs {sorted(walked)} and selects {best_point(walked)}"


# ----------------------------------------------------------------------------- the stopping check (rule 11)

def adaptive_matches(line3_groups):
    """The stopping check (todo4.md "runの組み立て", change log row 8 (b)): line3_groups is a list of {"group": {group_id,
    batch_tokens}, "points": R} with every finished point of the group (the 8 and the outer ones). In each group the
    point the adaptive rule selects (adaptive_walk) must have an S within 1.03 times the least S over all the group's
    points; a walk that asks for a point the group did not run, or stops at rule 3, does not pass. matches is true when
    every group passes. The record is strict JSON (+inf as null)."""
    per, ok = [], True
    for x in line3_groups:
        R = x["points"]
        least = best_point(R)
        least_s = R[least][0] if least is not None else INF
        walk, why = adaptive_walk(R)
        walk_s = R[walk][0] if walk is not None else None
        ratio, within = None, False
        if least is None or least_s == INF:
            why = f"no point of the group reached the target (least S is not finite); {why}"
        elif walk is not None and _finite(walk_s):
            ratio = str(D(walk_s) / D(least_s))
            within = D(walk_s) <= STOP_CHECK_FACTOR * D(least_s)
        ok = ok and within
        per.append(dict(group_id=x["group"]["group_id"], batch_tokens=x["group"]["batch_tokens"], least_point=least,
                        least_S=_json_s(least_s), adaptive_point=walk,
                        adaptive_S=None if walk is None else _json_s(walk_s), ratio=ratio, within=within,
                        same=walk is not None and walk == least, why=why))
    return dict(matches=ok, factor=str(STOP_CHECK_FACTOR), per_batch=per)


# ----------------------------------------------------------------------------- the first check (todo4.md "順番" 1)

def first_check(R, S_ref):
    """None until both points 4 and 5 are in R. Then their S (null for +inf), the least finite of them S_min, S_ref,
    ratio = S_min / S_ref (a string; null when both are +inf), lo, hi and passed (lo <= ratio <= hi; false when both
    are +inf). ValueError when S_ref is not a positive finite number."""
    if not (_finite(S_ref) and S_ref > 0):
        raise ValueError(f"S_ref {S_ref!r} is not a positive finite number")
    if any(p not in R for p in FIRST_CHECK_POINTS):
        return None
    s = {p: R[p][0] for p in FIRST_CHECK_POINTS}
    finite = [s[p] for p in FIRST_CHECK_POINTS if _finite(s[p])]
    s_min = min(finite) if finite else None
    ratio, passed = None, False
    if s_min is not None:
        ratio = str(D(s_min) / D(S_ref))
        passed = FIRST_CHECK_LO * D(S_ref) <= D(s_min) <= FIRST_CHECK_HI * D(S_ref)
    return dict(points={str(p): _json_s(s[p]) for p in FIRST_CHECK_POINTS},
                run_ids={str(p): R[p][2] for p in FIRST_CHECK_POINTS}, S_min=s_min, S_ref=S_ref, ratio=ratio,
                lo=str(FIRST_CHECK_LO), hi=str(FIRST_CHECK_HI), passed=passed)
