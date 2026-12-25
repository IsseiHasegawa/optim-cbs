"""exp07 TODO4 (todo/todo4.md, v4, approved 2026-12-25 12:03 EST): production's judgements and its cost rule as pure
functions of numbers read from the records (the part 14a request of 2026-12-25, sec. 6). Standard library only, and
no file is read here: part 14b's tool reads the records and the cost table and passes their numbers.

  stopping_check: todo4.md "runの組み立て" and "順番" 4: exp07_group_rules.adaptive_matches on line 3's four base
    groups, from their state.json results.
  rule13: todo4.md "runの組み立て" rule 13: Sbar = sqrt(S1 S2); Sbar(524,288)/Sbar(262,144) < 1/sqrt(2) adds 1,048,576
    and Sbar(131,072)/Sbar(65,536) > 1/sqrt(2) adds 32,768. Compared, as the request decides, as 2 S1S2(524,288) <
    S1S2(262,144) and 2 S1S2(131,072) > S1S2(65,536) in decimals, with no square root.
  aux_rule: todo4.md "runの組み立て" (the 5% rule, 承認の表 14): an auxiliary run (seed 2) works when S / S_2 <= 0.95.
  cost_check: todo4.md "費用の規則".
  drive_ok, disk_ok: todo4.md 止める条件 5 and 7.

Numbers are compared as D(x) = Decimal(repr(float(x))), a ratio by multiplying out (exact) and recorded as the
quotient's string.
"""
import importlib.util
import math
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


RU = _load("exp07_group_rules", "exp07_group_rules")  # the alias exp07_group gives it, so all share one module
I4 = _load("todo4_items", "exp07_todo4_items")

INF = RU.INF
AUX_FACTOR = Decimal("0.95")  # todo4.md: the 5% rule
UNITS_LIMIT = I4.UNITS_LIMIT
DRIVE_LIMIT_BYTES = I4.DRIVE_LIMIT_BYTES
DISK_MIN_BYTES = I4.DISK_MIN_BYTES
D = RU.D


def _finite(x):
    return x is not None and not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def _dec(x, what):
    """A Decimal, or an int or float read by its repr."""
    if isinstance(x, Decimal) and x.is_finite():
        return x
    if _finite(x):
        return D(x)
    raise ValueError(f"{what} {x!r} is not a finite number")


# ----------------------------------------------------------------------------- the stopping check

def stopping_check(results):
    """results: line 3's four base groups, each {group_id, batch_tokens, result} with result its state.json's.
    adaptive_matches on their finished points (a null S as +inf), with point_rule "adaptive" when it matches, else
    "all". ValueError unless the batches are exactly the four base ones."""
    batches = sorted(x["batch_tokens"] for x in results)
    if batches != sorted(I4.BASE_BATCHES):
        raise ValueError(f"the stopping check needs line 3's groups at {sorted(I4.BASE_BATCHES)}, not {batches}")
    groups = []
    for x in results:
        R = {}
        for p in x["result"]["points"]:
            R[p["point"]] = (INF if p["S"] is None else p["S"], p["version"], p["run_id"])
        groups.append(dict(group=dict(group_id=x["group_id"], batch_tokens=x["batch_tokens"]), points=R))
    res = RU.adaptive_matches(groups)
    return dict(res, point_rule="adaptive" if res["matches"] else "all")


# ----------------------------------------------------------------------------- rule 13

def _pair(S, batch):
    """S1 S2 of a batch in decimals, or None when either is missing (None or +inf)."""
    s1, s2 = S.get(batch, (None, None))
    if not (_finite(s1) and _finite(s2)):
        return None
    return D(s1) * D(s2)


def _side(S, top, bottom, add, sign):
    """One side of rule 13: top and bottom are the batches of Sbar(top)/Sbar(bottom); sign "<" adds when 2 S1S2(top)
    < S1S2(bottom), ">" when 2 S1S2(top) > S1S2(bottom)."""
    pt, pb = _pair(S, top), _pair(S, bottom)
    rec = dict(batches=[top, bottom], add_batch=add, judged=False, add=False, lhs=None, rhs=None, sbar_ratio=None)
    if pt is None or pb is None:
        missing = [b for b, x in ((top, pt), (bottom, pb)) if x is None]
        rec["why"] = (f"S1 or S2 of {missing} is missing: Sbar({top})/Sbar({bottom}) is not judged (todo4.md rule 13: "
                      "consult)")
        return rec
    lhs, rhs = 2 * pt, pb
    add_it = lhs < rhs if sign == "<" else lhs > rhs
    ratio = (pt / pb).sqrt()
    rec.update(judged=True, add=add_it, lhs=str(lhs), rhs=str(rhs), sbar_ratio=str(ratio),
               why=f"2 S1S2({top}) = {lhs} {'<' if lhs < rhs else ('>' if lhs > rhs else '=')} S1S2({bottom}) = {rhs}:"
               f" {'add ' + str(add) if add_it else 'nothing added'} (Sbar ratio {ratio}, 1/sqrt(2) the threshold)")
    return rec


def rule13(S):
    """S: {batch: (S1, S2)} of a line's four base groups (None or +inf is missing). The high side adds 1,048,576
    when 2 S1S2(524,288) < S1S2(262,144); the low side adds 32,768 when 2 S1S2(131,072) > S1S2(65,536); equality adds
    nothing; a side with a missing S is not judged and gives a reason to consult."""
    high = _side(S, 524288, 262144, I4.ADD_HIGH, "<")
    low = _side(S, 131072, 65536, I4.ADD_LOW, ">")
    added = [x["add_batch"] for x in (high, low) if x["add"]]
    consult = [x["why"] for x in (high, low) if not x["judged"]]
    return dict(high=high, low=low, added=added, consult=consult)


# ----------------------------------------------------------------------------- the 5% rule

def aux_rule(groups):
    """groups: {group_id, line, batch, S2, runs: [{mult, status, S, stop_reason, max_steps}]} (from the result's
    seed2 and aux). A group without S_2 is uncomparable. A run with S has ratio S / S_2, working at <= 0.95; a complete
    run stopped at max_steps without S has the bound > max_steps / S_2: above 0.95 it does not work, at or below it
    is undetermined (the request: consult); a nonfinite run without S does not work. Any other end is a ValueError."""
    worked, undetermined, uncomparable, ratios = False, [], [], []
    for g in groups:
        s2 = g["S2"]
        if not _finite(s2):
            uncomparable.append(g["group_id"])
            ratios.append(dict(group_id=g["group_id"], line=g["line"], batch=g["batch"], mult=None, ratio=None,
                               works=None, why="S_2 is missing: not compared"))
            continue
        d2 = D(s2)
        for r in g["runs"]:
            rec = dict(group_id=g["group_id"], line=g["line"], batch=g["batch"], mult=r["mult"])
            if _finite(r["S"]):
                works = D(r["S"]) <= AUX_FACTOR * d2
                rec.update(ratio=str(D(r["S"]) / d2), works=works, why="S / S_2")
                worked = worked or works
            elif r["status"] == "complete" and r["stop_reason"] == "max_steps":
                bound = D(r["max_steps"]) / d2
                if D(r["max_steps"]) > AUX_FACTOR * d2:
                    rec.update(ratio=f">{bound}", works=False, why="stopped at max_steps: the ratio is above its "
                               "bound, above 0.95")
                else:
                    rec.update(ratio=f">{bound}", works=None, why="stopped at max_steps with a bound at or below "
                               "0.95: undetermined (consult)")
                    undetermined.append(rec)
            elif r["status"] == "nonfinite":
                rec.update(ratio="nonfinite", works=False, why="nonfinite without S")
            else:
                raise ValueError(f"{g['group_id']}: the auxiliary run x{r['mult']} ended {r['status']} "
                                 f"({r['stop_reason']}) without S; the 5% rule cannot read it")
            ratios.append(rec)
    return dict(worked=worked, undetermined=undetermined, uncomparable=uncomparable, ratios=ratios,
                consult=bool(uncomparable) or (not worked and bool(undetermined)), factor=str(AUX_FACTOR))


# ----------------------------------------------------------------------------- the cost rule

def cost_check(table, *, used, groups, stopping_check, rule13, aux_worked, figb_done, sessions_started,
               limit=UNITS_LIMIT):
    """todo4.md "費用の規則". table: todo4_items.read_cost_table's. used: production's units so far. groups: the
    started groups, {(line, batch): {status "done" or "started", actual, has_aux}}. stopping_check: None (not yet),
    True or False. rule13: {line: None (not yet) or the added batches} (a line not given is None). aux_worked: the 5%
    rule has worked. figb_done: the names of the Figure B rows estimated. sessions_started: production's A100
    sessions begun, this one included. Returns ok (total <= limit), total, limit, used, each line's ratio and each
    row's numbers, as strings."""
    used, limit = _dec(used, "used"), _dec(limit, "limit")
    for key, x in groups.items():
        if x["status"] not in ("done", "started"):
            raise ValueError(f"group {key}: status {x['status']!r} is not done or started")
    unknown = sorted(set(figb_done) - set(table["figB"]))
    if unknown:
        raise ValueError(f"figb_done names {unknown}, not rows of the table {sorted(table['figB'])}")
    if not (isinstance(sessions_started, int) and not isinstance(sessions_started, bool) and sessions_started >= 0):
        raise ValueError(f"sessions_started {sessions_started!r} is not an integer >= 0")

    def variant(line):
        return "eight" if line == 3 or stopping_check is False else "adaptive"

    def estimate(line, batch):
        g = groups.get((line, batch))
        has_aux = g["has_aux"] if g is not None else ((line, batch) in table["aux_always"] or aux_worked)
        est = table["groups"][(line, batch, variant(line))]["units"]
        return est + (table["aux"][(line, batch)]["units"] if has_aux else 0), has_aux

    planned = []
    for line in I4.LINE_ORDER:
        added = (rule13 or {}).get(line)
        planned += [(line, b) for b in I4.line_batches(line, [I4.ADD_HIGH] if added is None else added)]
    keys = planned + [k for k in groups if k not in planned]
    own = {}  # the lines with a finished group
    for line in I4.LINE_ORDER:
        done = [(k, x) for k, x in groups.items() if k[0] == line and x["status"] == "done"]
        if done:
            est = sum((estimate(*k)[0] for k, _ in done), Decimal(0))
            act = sum((_dec(x["actual"], f"group {k}'s actual") for k, x in done), Decimal(0))
            if not est:
                raise ValueError(f"line {line}'s finished groups have the estimate 0: no ratio")
            own[line] = dict(ratio=act / est, from_line=line, actual=act, estimate=est)
    ratios = {}
    for line in I4.LINE_ORDER:  # a line without one takes line 3's ratio, else 1
        src = own.get(line, own.get(3))
        ratios[line] = own[line] if line in own else dict(ratio=src["ratio"] if src else Decimal(1),
                                                          from_line=3 if src else None, actual=None, estimate=None)
    rows, remaining = [], Decimal(0)
    for line, batch in keys:
        est, has_aux = estimate(line, batch)
        r = ratios[line]["ratio"]
        g = groups.get((line, batch))
        if g is None:
            status, actual, counted = "not_started", None, est * r
        elif g["status"] == "started":
            actual = _dec(g["actual"], f"group {(line, batch)}'s actual")
            status, counted = "started", max(Decimal(0), est * r - actual)
        else:
            status, actual, counted = "done", _dec(g["actual"], f"group {(line, batch)}'s actual"), Decimal(0)
        remaining += counted
        rows.append(dict(kind="group", line=line, batch=batch, variant=variant(line), has_aux=has_aux, status=status,
                         estimate=str(est), ratio=str(r), actual=None if actual is None else str(actual),
                         counted=str(counted)))
    for name, units in sorted(table["figB"].items()):
        counted = Decimal(0) if name in figb_done else units
        remaining += counted
        rows.append(dict(kind="figB", name=name, estimate=str(units), done=name in figb_done, counted=str(counted)))
    prep = table["session_prep"]
    left = max(0, prep["expected_sessions"] - sessions_started)
    counted = left * prep["units_per_session"]
    remaining += counted
    rows.append(dict(kind="sessions", expected=prep["expected_sessions"], started=sessions_started, left=left,
                     units_per_session=str(prep["units_per_session"]), counted=str(counted)))
    total = used + remaining
    return dict(ok=total <= limit, total=str(total), limit=str(limit), used=str(used), remaining=str(remaining),
                ratios={str(line): dict(ratio=str(x["ratio"]), from_line=x["from_line"],
                                        actual=None if x["actual"] is None else str(x["actual"]),
                                        estimate=None if x["estimate"] is None else str(x["estimate"]))
                        for line, x in ratios.items()},
                rows=rows, outside_sessions_units_per_session=str(table["outside_sessions_units_per_session"]))


# ----------------------------------------------------------------------------- Drive and the disk

def drive_ok(usage_bytes):
    """todo4.md 止める条件 5: a usage below 350 x 10^9 bytes (one that could not be read stops in part 14b)."""
    return usage_bytes < DRIVE_LIMIT_BYTES


def disk_ok(free_bytes):
    """todo4.md 止める条件 7: 40 GB or more free on the local disk."""
    return free_bytes >= DISK_MIN_BYTES
