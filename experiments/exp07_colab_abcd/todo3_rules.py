"""exp07 TODO3 (todo/todo3.md "決め方", approved 2026-12-24 18:05 EST): rules T, E, C and F and the report-only values
as pure functions of records read from Drive (the part 12 request of 2026-12-24, sec. 3.2). Standard library only;
nothing here reads a file.

A run is given as dict(status=<end.json's status>, rows=<its val.jsonl rows>), and the three runs as {line: run} with
the lines 1, 2 and 3. V is the stage-3 version list (todo3_items.versions: raw, then the taus in increasing order).
A loss is read by its shortest decimal spelling (repr) and summed in decimals; nothing is rounded but what a rule
rounds.

Copied from train_exp07.py, not imported (this file stays standard library only), and checked against it by the
tests: crossing_step (part 2b (f)). Copied from exp07_todo1_check.py in what they compute: part_loss (with the val's
sequence count and seq_len as arguments) and sd.
"""
import importlib.util
import sys
from decimal import ROUND_CEILING, Decimal, localcontext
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


I = _load("todo3_items", "exp07_todo3_items")

LINES = (1, 2, 3)
TARGET_ADD = Decimal("0.01")
C_MULT = Decimal("1.25")
C_MAX_STEPS = 954  # ceil(1.25 x 763): a slowest line that crosses by step 763 gives at most this
VAL_CLASSES, VAL_CLASS_SEQS, SEQ_LEN = 8, 1280, 1024  # train_exp07's
SD_MAX = Decimal("0.001")  # stage 1's measure of the val subset's size
STEP_TIME_FROM = 108  # the request: after step 108, so that the compile of the first steps is not in it
F_RAW_STEPS = I.FULL_RAW_STEPS + (I.STEPS,)


def D(x):
    return Decimal(repr(float(x)))


def _complete(runs):
    if sorted(runs) != list(LINES):
        raise ValueError(f"the runs are of lines {sorted(runs)}, not {list(LINES)}")
    return all(runs[line].get("status") == "complete" for line in LINES)


def _loss(row, v):
    e = (row.get("versions") or {}).get(v)
    if e is None or e.get("loss") is None:
        raise ValueError(f"the val row of step {row.get('step')} has no loss of version {v}")
    return e["loss"]


def _first_min(pairs):
    """(key, value) of the smallest value; the first of equal ones (pairs in the order that settles a tie)."""
    best = None
    for k, x in pairs:
        if best is None or x < best[1]:
            best = (k, x)
    return best


def _first_max(pairs):
    best = None
    for k, x in pairs:
        if best is None or x > best[1]:
            best = (k, x)
    return best


# ----------------------------------------------------------------------------- T: the target loss

def final_row(rows, steps=I.STEPS):
    """The last step's row on the subset: "final" in its kinds, no "extra", subset_m 4, step 763 (one only)."""
    found = [r for r in rows if "final" in (r.get("kinds") or []) and "extra" not in (r.get("kinds") or [])
             and r.get("subset_m") == I.VAL_SUBSET_M and r.get("step") == steps]
    if len(found) != 1:
        raise ValueError(f"{len(found)} val rows of kind final on subset {I.VAL_SUBSET_M} at step {steps}, "
                         "one expected")
    return found[0]


def target_loss(runs, versions):
    """Rule T: L_l = min over V of L_{l,v}(763), L* = max over l of L_l + 0.01, only when the three runs are complete
    (None before). Returns L* as a string and as float(string), each line's L_l (repr) with the version that gave it
    (the first in V of equal ones), and the line that set L* (the smaller number of equal ones)."""
    if not _complete(runs):
        return None
    lines = {}
    for line in LINES:
        row = final_row(runs[line]["rows"])
        v, x = _first_min((v, D(_loss(row, v))) for v in versions)
        lines[line] = dict(L=repr(float(_loss(row, v))), version=v)
    line, top = _first_max((line, Decimal(lines[line]["L"])) for line in LINES)
    text = str(top + TARGET_ADD)
    return dict(L_star=text, L_star_float=float(text), line=line, lines=lines)


# ----------------------------------------------------------------------------- E: the tokens to the target

def crossing_step(points, target):
    """train_exp07.crossing_step, copied: points are (step, loss) in step order. The first point (s2, L2) with
    L2 < target and the point (s1, L1) before it give S = s1 + (s2 - s1)(L1 - target)/(L1 - L2). S is s2 when no point
    comes before it, and None when no point is below the target."""
    prev = None
    for s2, L2 in points:
        if L2 < target:
            if prev is None:
                return float(s2)
            s1, L1 = prev
            return s1 + (s2 - s1) * (L1 - target) / (L1 - L2)
        prev = (s2, L2)
    return None


def grid_points(rows, v):
    """A version's (step, loss) on the subset's grid, in step order: no extra_val row, subset_m 4, its value not
    null (train_exp07.crossing_steps leaves out the same)."""
    return sorted((r["step"], r["versions"][v]["loss"]) for r in rows
                  if "extra" not in (r.get("kinds") or []) and r.get("subset_m") == I.VAL_SUBSET_M
                  and (r.get("versions") or {}).get(v) is not None)


def tokens_to_target(runs, target, versions):
    """Rule E: S_{l,v} by crossing_step on each version's grid points, S_l = min over V (the first in V of equal ones),
    E_l = 524,288 S_l. A line where no version goes below the target has S and E None (the rules never give one; the
    summary reports it). target: L*'s float, as the stopping rule compares it."""
    out = {}
    for line in LINES:
        per = {v: crossing_step(grid_points(runs[line]["rows"], v), target) for v in versions}
        best = _first_min((v, s) for v, s in per.items() if s is not None)
        out[line] = dict(S=None if best is None else best[1], E=None if best is None else I.B * best[1],
                         version=None if best is None else best[0], per_version=per)
    return out


# ----------------------------------------------------------------------------- C: the common tokens

def common_tokens(e):
    """Rule C: T_c = 524,288 ceil(1.25 S_max) (1.25 max E_l / 524,288 is 1.25 S_max, so E's float product is never
    used): S's repr in decimals times 1.25, rounded up. Returns the steps, T_c, S_max (repr) and the line that gave it
    (the smaller number of equal ones). ValueError when an S_l is None or the steps are over 954."""
    missing = [line for line in LINES if e[line]["S"] is None]
    if missing:
        raise ValueError(f"lines {missing} have no S: the common tokens cannot be set")
    line, s_max = _first_max((line, D(e[line]["S"])) for line in LINES)
    steps = int((s_max * C_MULT).to_integral_value(rounding=ROUND_CEILING))
    if steps > C_MAX_STEPS:
        raise ValueError(f"ceil(1.25 x {s_max}) = {steps} steps is over {C_MAX_STEPS}")
    return dict(steps=steps, T_c=I.B * steps, S_max=repr(float(e[line]["S"])), line=line)


# ----------------------------------------------------------------------------- F: the whole val against the subset

def part_loss(class_sums, m, val_class_seqs=VAL_CLASS_SEQS, seq_len=SEQ_LEN):
    """exp07_todo1_check.part_loss: L_{1/m} from the 8 class sums, the classes r with r mod m = 0."""
    classes = [r for r in range(VAL_CLASSES) if r % m == 0]
    return sum((D(class_sums[r]) for r in classes), Decimal(0)) / (len(classes) * val_class_seqs * seq_len)


def sd(xs):
    """exp07_todo1_check.sd: the sample standard deviation (n - 1), in Decimal."""
    n = len(xs)
    mean = sum(xs, Decimal(0)) / n
    with localcontext() as ctx:
        ctx.prec = 40
        out = (sum(((x - mean) ** 2 for x in xs), Decimal(0)) / (n - 1)).sqrt()
    return +out  # in the default 28 digits


def whole_row(rows, step):
    """The whole val's row at step: kinds ["extra"] and subset_m 1 (one only)."""
    found = [r for r in rows if r.get("step") == step and r.get("kinds") == ["extra"] and r.get("subset_m") == 1]
    if len(found) != 1:
        raise ValueError(f"{len(found)} whole-val rows (extra, subset 1) at step {step}, one expected")
    return found[0]


def _class_sums(row, v):
    e = (row.get("versions") or {}).get(v)
    if e is None or not isinstance(e.get("class_sums"), list) or len(e["class_sums"]) != VAL_CLASSES:
        raise ValueError(f"the whole-val row of step {row.get('step')} has no 8 class sums of version {v}")
    if any(x is None for x in e["class_sums"]):
        raise ValueError(f"the whole-val row of step {row.get('step')} lacks a class sum of version {v}")
    return e["class_sums"]


def delta(class_sums, val_class_seqs=VAL_CLASS_SEQS, seq_len=SEQ_LEN):
    """(L_{1/4} - L_full, L_full) from one row's class sums."""
    full = part_loss(class_sums, 1, val_class_seqs, seq_len)
    return part_loss(class_sums, 4, val_class_seqs, seq_len) - full, full


def full_val_diff(runs, versions, val_class_seqs=VAL_CLASS_SEQS, seq_len=SEQ_LEN):
    """Rule F (recorded, never used by a rule): 1. at step 763, Delta and L_full of every line and version, and the
    reference max over l of min over V of L_full + 0.01; 2. the raw weights' Delta at steps 514, 560, 611, 666, 726
    and 763: each run's mean and sd (n - 1) and the 18 points' sd (n - 1 = 17); 3. whether one of those sds is over
    0.001. Numbers as strings."""
    last, mins = {}, []
    for line in LINES:
        row = whole_row(runs[line]["rows"], I.STEPS)
        last[line] = {}
        for v in versions:
            d, full = delta(_class_sums(row, v), val_class_seqs, seq_len)
            last[line][v] = dict(delta=str(d), L_full=str(full))
        mins.append(min(Decimal(x["L_full"]) for x in last[line].values()))
    per_run, pooled = {}, []
    for line in LINES:
        ds = [delta(_class_sums(whole_row(runs[line]["rows"], s), "raw"), val_class_seqs, seq_len)[0]
              for s in F_RAW_STEPS]
        pooled += ds
        per_run[line] = dict(steps=list(F_RAW_STEPS), deltas=[str(x) for x in ds],
                             mean=str(sum(ds, Decimal(0)) / len(ds)), sd=sd(ds))
    pooled_sd = sd(pooled)
    over = any(r["sd"] > SD_MAX for r in per_run.values()) or pooled_sd > SD_MAX
    for r in per_run.values():
        r["sd"] = str(r["sd"])
    return dict(last=last, reference=str(max(mins) + TARGET_ADD), raw=per_run, pooled_sd=str(pooled_sd),
                sd_over=over, sd_max=str(SD_MAX))


# ----------------------------------------------------------------------------- reported only

def step_time(rows, start=STEP_TIME_FROM, end=I.STEPS):
    """(t_end - t_start) / (end - start), t_s the train_time_s of step s's row on the subset (not extra_val's)."""
    def t(s):
        found = [r for r in rows if r.get("step") == s and "extra" not in (r.get("kinds") or [])
                 and r.get("subset_m") == I.VAL_SUBSET_M]
        if len(found) != 1 or found[0].get("train_time_s") is None:
            raise ValueError(f"{len(found)} subset rows with train_time_s at step {s}, one expected")
        return D(found[0]["train_time_s"])
    return (t(end) - t(start)) / (end - start)


def switch_margin(rows, version, target, target_text, margin=I.FINE_MARGIN):
    """In the grid row just before the first row where version goes below the target (the point before the
    interpolation), whether some version's loss is at most L* + 0.65 (decimals; equal counts). (step, bool), or
    (None, None) when the version never goes below or crosses at its first point."""
    points = grid_points(rows, version)
    prev = None
    for s, x in points:
        if x < target:
            break
        prev = s
    else:
        return None, None
    if prev is None:
        return None, None
    row = next(r for r in rows if r.get("step") == prev and "extra" not in (r.get("kinds") or [])
               and r.get("subset_m") == I.VAL_SUBSET_M)
    limit = Decimal(target_text) + D(margin)
    return prev, any(e is not None and e.get("loss") is not None and D(e["loss"]) <= limit
                     for e in row["versions"].values())


def report_only(runs, t, e, versions):
    """The report's values (todo3.md 決め方 "報告だけ"): each line's E_l and its version; whether the 0.9995 version
    (when there is one) gave S_l's minimum (its S equal to S_l) and whether it is the version E records; line 1's step
    time after step 108; and the switch margin of each line."""
    tau_add = next((v for v in versions if v.startswith(f"ewa{I.TAU_ADD!r}:")), None)
    out = dict(E={line: dict(E=e[line]["E"], S=e[line]["S"], version=e[line]["version"]) for line in LINES})
    out["tau_09995"] = None if tau_add is None else {
        line: dict(version=tau_add, S=e[line]["per_version"][tau_add],
                   gave_min=e[line]["S"] is not None and e[line]["per_version"][tau_add] == e[line]["S"],
                   recorded=e[line]["version"] == tau_add) for line in LINES}
    out["line1_step_s"] = str(step_time(runs[1]["rows"]))
    out["switch"] = {}
    for line in LINES:
        if e[line]["version"] is None:
            out["switch"][line] = dict(step=None, within=None)
            continue
        step, within = switch_margin(runs[line]["rows"], e[line]["version"], t["L_star_float"], t["L_star"])
        out["switch"][line] = dict(step=step, within=within, limit=str(Decimal(t["L_star"]) + D(I.FINE_MARGIN)))
    return out
