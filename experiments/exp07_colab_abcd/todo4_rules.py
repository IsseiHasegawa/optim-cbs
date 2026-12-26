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
  Part 14b (the request of 2026-12-25, sec. 3): the decisions (decision_groups, decision_due, compute_decision,
    decision_inputs, aux_worked: when each is due and its value from the groups' state.json results), next_step (what
    production does next, from the groups, the decisions and the acks) and group_units (each group's units from the
    session records).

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


# ----------------------------------------------------------------------------- the decisions (part 14b, sec. 3.3)

DECISIONS = ("first_check", "aux_rule", "stopping_check", "rule13_l3", "rule13_l2", "rule13_l1",
             "aux_rule_l3_b1048576")
ACKS = ("stopping_check", "aux_rule")
STARTED_NOT_DONE = ("running", "ask", "unreached", None)


def _state(groups, key):
    g = groups.get(key)
    return None if g is None else g.get("state")


def _result(groups, key):
    return (groups.get(key) or {}).get("result") or {}


def decision_groups(name):
    """The groups (line, batch) a decision reads, in the order todo4.md "順番" runs them."""
    if name == "first_check":
        return [I4.FIRST_CHECK_GROUP]
    if name == "aux_rule":
        return [(3, 524288), (3, 65536)]
    if name == "stopping_check":
        return [(3, b) for b in I4.BASE_BATCHES]
    if name == "aux_rule_l3_b1048576":
        return [(3, I4.ADD_HIGH)]
    if name.startswith("rule13_l") and name[len("rule13_l"):] in ("1", "2", "3"):
        return [(int(name[len("rule13_l"):]), b) for b in I4.BASE_BATCHES]
    raise ValueError(f"no decision {name!r}")


def decision_due(name, groups):
    """Sec. 3.3's "when": first_check once line 3/524,288's result has a first check; the others once every group
    they read is done."""
    if name == "first_check":
        return _result(groups, I4.FIRST_CHECK_GROUP).get("first_check") is not None
    return all(_state(groups, k) == "done" for k in decision_groups(name))


def _aux_input(key, result):
    seed2 = result.get("seed2") or {}
    return dict(group_id=I4.group_id(*key), line=key[0], batch=key[1], S2=seed2.get("S"),
                runs=[dict(mult=r["mult"], status=r["status"], S=r["S"], stop_reason=r["stop_reason"],
                           max_steps=r["max_steps"]) for r in result.get("aux") or []])


def compute_decision(name, groups):
    """A due decision's value from its groups' state.json results (sec. 3.3); ValueError when it is not due."""
    if not decision_due(name, groups):
        raise ValueError(f"the decision {name} is not due")
    keys = decision_groups(name)
    if name == "first_check":
        return _result(groups, keys[0])["first_check"]
    if name in ("aux_rule", "aux_rule_l3_b1048576"):
        return aux_rule([_aux_input(k, _result(groups, k)) for k in keys])
    if name == "stopping_check":
        return stopping_check([dict(group_id=I4.group_id(*k), batch_tokens=k[1], result=_result(groups, k))
                               for k in keys])
    S = {}
    for k in keys:
        r = _result(groups, k)
        S[k[1]] = ((r.get("selected") or {}).get("S"), (r.get("seed2") or {}).get("S"))
    return rule13(S)


def decision_inputs(name, groups):
    """The numbers a due decision is computed from, as written with it into decisions/<name>.json."""
    keys = decision_groups(name)
    if name == "first_check":
        return dict(first_check=_result(groups, keys[0]).get("first_check"))
    if name in ("aux_rule", "aux_rule_l3_b1048576"):
        return dict(groups=[_aux_input(k, _result(groups, k)) for k in keys])
    if name == "stopping_check":
        return dict(points={I4.group_id(*k): _result(groups, k).get("points") for k in keys})
    return dict(S={str(k[1]): [(_result(groups, k).get("selected") or {}).get("S"),
                               (_result(groups, k).get("seed2") or {}).get("S")] for k in keys})


def aux_worked(decisions):
    """The 5% rule has worked: aux_rule's or aux_rule_l3_b1048576's worked (False while not written)."""
    return any(bool((decisions.get(n) or {}).get("worked")) for n in ("aux_rule", "aux_rule_l3_b1048576"))


# ----------------------------------------------------------------------------- the next step (part 14b, sec. 3.1)

def _gname(key):
    return f"l{key[0]}_b{key[1]}"


def next_step(groups, decisions, acks):
    """What production does next, from the records (the part 14b request, sec. 3.1). groups: the started groups,
    {(line, batch): {state (state.json's, None without one), marks, result, drive_stop (plan.jsonl has a drive_stop row
    after its last process_start), reason (state.json's, optional, shown in a talk)}}; decisions: {name: value} of
    decisions/<name>.json; acks: the names of decisions/ack_<name>.json. One of {kind decide, names}, {kind talk,
    reasons}, {kind ack, names}, {kind start, group, continue} or {kind done}, each with why and notes; the first rule
    that holds wins:
      1. a decision whose "when" holds and is not written: decide;
      2. talk when the first check did not pass, the 5% rule (either) says consult, or a side of rule 13 was not
         judged (so the other side's added group does not start either);
      3. a started group not done: with state ask and a drive_stop row it goes on, ask without one or unreached is a
         talk, running or no state.json goes on; two or more such groups are a talk;
      4. line 3/524,288 done with marks: talk (other groups' marks are notes only);
      5. the first group not started, in todo4.md "順番": line 3's base groups, its added ones (1,048,576 before
         32,768), then before line 2's first group a talk when only the 1,048,576 group's 5% rule worked, else the
         acks (stopping_check when the stopping check did not match, aux_rule when the 5% rule worked) not written,
         then line 2 and line 1 the same way; done when every group has started and is done."""
    acks = set(acks)
    notes = []
    for key in sorted(groups):
        g = groups[key]
        if g.get("marks") and key != I4.FIRST_CHECK_GROUP:
            notes.append(f"{_gname(key)} has marks {list(g['marks'])} (reported, no talk)")
    due = [n for n in DECISIONS if n not in decisions and decision_due(n, groups)]
    if due:
        return dict(kind="decide", names=due, why=f"due and not written: {due}", notes=notes)
    reasons = []
    fc = decisions.get("first_check")
    if fc is not None and fc.get("passed") is False:
        reasons.append(f"the first check did not pass: ratio {fc.get('ratio')} outside [{fc.get('lo')}, "
                       f"{fc.get('hi')}] (todo4.md 止める条件 9)")
    for n in ("aux_rule", "aux_rule_l3_b1048576"):
        if (decisions.get(n) or {}).get("consult"):
            reasons.append(f"{n} says consult (uncomparable {decisions[n].get('uncomparable')}, undetermined "
                           f"{len(decisions[n].get('undetermined') or [])}; todo4.md 止める条件 10)")
    for line in I4.LINE_ORDER:
        c = (decisions.get(f"rule13_l{line}") or {}).get("consult")
        if c:
            reasons.append(f"rule13_l{line}: a side was not judged, so no added group of line {line} starts: {c}")
    if reasons:
        return dict(kind="talk", reasons=reasons, why="sec. 3.1 rule 2", notes=notes)
    open_ = [k for k in sorted(groups) if _state(groups, k) in STARTED_NOT_DONE]
    if len(open_) >= 2:
        return dict(kind="talk", reasons=[f"two or more groups are started and not done: "
                                          f"{[(_gname(k), _state(groups, k)) for k in open_]}"],
                    why="sec. 3.1 rule 3", notes=notes)
    if open_:
        key = open_[0]
        st = _state(groups, key)
        if st == "ask" and groups[key].get("drive_stop"):
            return dict(kind="start", group=key, **{"continue": True},
                        why=f"{_gname(key)} stopped on the Drive estimate before a run (drive_stop): it goes on",
                        notes=notes)
        if st in ("ask", "unreached"):
            return dict(kind="talk", reasons=[f"{_gname(key)} ended {st}"
                                              + (f": {groups[key].get('reason')}" if groups[key].get("reason") else "")
                                              + " (todo4.md 止める条件 1)"],
                        why="sec. 3.1 rule 3", notes=notes)
        return dict(kind="start", group=key, **{"continue": True},
                    why=f"{_gname(key)} is {'running' if st else 'without state.json'}: it goes on", notes=notes)
    fc_group = groups.get(I4.FIRST_CHECK_GROUP)
    if fc_group is not None and fc_group.get("state") == "done" and fc_group.get("marks"):
        return dict(kind="talk", reasons=[f"{_gname(I4.FIRST_CHECK_GROUP)} is done with marks "
                                          f"{list(fc_group['marks'])}"], why="sec. 3.1 rule 4", notes=notes)
    for line in I4.LINE_ORDER:
        r13 = decisions.get(f"rule13_l{line}")
        batches = list(I4.BASE_BATCHES) + ([b for b in (I4.ADD_HIGH, I4.ADD_LOW) if b in r13["added"]]
                                           if r13 is not None and not r13.get("consult") else [])
        for batch in batches:
            key = (line, batch)
            if key in groups:
                continue
            if line == 2 and not any(k[0] == 2 for k in groups):
                a_big = bool((decisions.get("aux_rule_l3_b1048576") or {}).get("worked"))
                a_base = bool((decisions.get("aux_rule") or {}).get("worked"))
                if a_big and not a_base:
                    return dict(kind="talk", reasons=[
                        "only line 3/1,048,576's auxiliary runs made the 5% rule work: line 3's 262,144 and 131,072 "
                        "groups have no auxiliary runs (todo4.md, the 5% rule: the tool needs a revision)"],
                                why="sec. 3.1 rule 5, before line 2", notes=notes)
                need = []
                if (decisions.get("stopping_check") or {}).get("matches") is False:
                    need.append("stopping_check")
                if aux_worked(decisions):
                    need.append("aux_rule")
                missing = [n for n in need if n not in acks]
                if missing:
                    return dict(kind="ack", names=missing, why="before line 2's first group: line 3's judgements "
                                "need the user's word (todo4.md 止める条件 10)", notes=notes)
            return dict(kind="start", group=key, **{"continue": False},
                        why=f"the first group not started in todo4.md \"順番\": {_gname(key)}", notes=notes)
    return dict(kind="done", why="every group has started and is done", notes=notes)


# ----------------------------------------------------------------------------- the units of each group (sec. 3.2)

def _units_dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def group_units(sessions):
    """todo4.md "費用の規則", 組の実績, from the session records (the part 14b request, sec. 3.2). In each session the
    readings, sorted by epoch (a stable sort: a start's units reading stays before its group_start reading), are cut at
    each group_start reading (one with group_id); an interval ends at the next group_start reading, else at the
    session's end reading, else at its last reading. Its units are those at its first reading minus those at its last
    plus the purchases with an epoch after its first reading and at most its last. A start reading is not a
    group_start, a units reading cuts nothing, and a session closed from another runtime counts the same. Returns
    {groups: {group_id: units as a Decimal string}, intervals: [...]}."""
    per, intervals = {}, []
    for s in sessions:
        rs = sorted(s.get("readings", []), key=lambda r: r["epoch"])
        buys = s.get("purchases", [])
        starts = [i for i, r in enumerate(rs) if r.get("kind") == "group_start" and r.get("group_id")]
        for n, i in enumerate(starts):
            first = rs[i]
            if n + 1 < len(starts):
                j, end_kind = starts[n + 1], "group_start"
            else:
                ends = [k for k in range(i + 1, len(rs)) if rs[k].get("kind") == "end"]
                j, end_kind = (ends[0], "end") if ends else (len(rs) - 1, "last")
            last = rs[j]
            bought = [p for p in buys if first["epoch"] < p["epoch"] <= last["epoch"]]
            added = sum((_units_dec(p["units_added"]) for p in bought), Decimal(0))
            value = _units_dec(first["units"]) - _units_dec(last["units"]) + added
            gid = first["group_id"]
            per[gid] = per.get(gid, Decimal(0)) + value
            intervals.append(dict(session_id=s.get("session_id"), group_id=gid, process_id=first.get("process_id"),
                                  start_at=first.get("at"), start_epoch=first["epoch"], units_start=str(first["units"]),
                                  end_kind=end_kind, end_at=last.get("at"), end_epoch=last["epoch"],
                                  units_end=str(last["units"]), purchases=[str(p["units_added"]) for p in bought],
                                  units=str(value)))
    return dict(groups={g: str(v) for g, v in per.items()}, intervals=intervals)
