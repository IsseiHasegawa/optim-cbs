"""exp07 TODO4 (todo/todo4.md, v4, approved 2026-12-25 12:03 EST): production's groups (their group.json), names, the
files production reads with their SHA-256, the values it takes from stages 2 and 3, a process's inputs and the cost
table's form (the part 14a request of 2026-12-25, sec. 5). Standard library only: part 14b's tool, the summary and
the tests read it.

todo4.md "固定する条件" and "runの組み立て": lines 3, 2, 1 (in that order), each at the batches 524,288, 65,536,
262,144 and 131,072, and a batch added by rule 13 (1,048,576 and 32,768, in that order). A group runs the A100 only,
8 LR points c x 2^((i - 4.5)/2) (i = 1..8) around its line's stage-2 center c (the same LR_ref at every batch), the
token cap 800M (1.6G at 1,048,576), microbatch 64 (32 at 32,768), val subset 4 with microbatch 64 on the grid, the
fine grid from L* + 0.30, warmup 0, seeds 1 and 2. Seed 2 runs to the common tokens T_c and rule X extends it, on
every batch of line 3 and at 262,144 on lines 1 and 2. The auxiliary runs (x0.5 and x2) belong to line 3's 65,536,
524,288 and 1,048,576, and to every group started after the 5% rule has worked.

Run ids (todo4.md "記録"): exp07-todo4-<polar>_mu<4d>_b<batch>_lr<LR>_s<seed>_a100_x<aux>_a<attempt>, LR and aux as
exp07_group.num4 spells them; group ids exp07-todo4-l<line>_b<batch>.

The values of stages 2 and 3 are read from their files (INPUT_FILES) by production_values; none is written here.
"""
import importlib.util
import math
import re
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


I3 = _load("todo3_items", "exp07_todo3_items")  # stage 2's values, read as stage 3 read them

GROUP = "exp07-todo4"
PREFIX = GROUP + "-"
EXPERIMENT = "exp07"
LINES = {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}
LINE_ORDER = (3, 2, 1)
BASE_BATCHES = (524288, 65536, 262144, 131072)  # the order within a line (todo4.md "順番")
ADD_HIGH = 1048576
ADD_LOW = 32768
ALL_BATCHES = (ADD_LOW, 65536, 131072, 262144, 524288, ADD_HIGH)
LINE3_GROUP_ORDER = (65536, 131072, 262144, 524288)  # line3_groups of lines 1 and 2
TOKEN_CAP = 800_000_000
TOKEN_CAP_HIGH = 1_600_000_000
MBS = 64
MBS_LOW = 32
VAL_SUBSET_M = 4
VAL_MBS = 64
FINE_MARGIN = 0.30
WARMUP_STEPS = 0
SEED1 = 1
SEED2 = 2
GPU = "a100"
STATE_MINUTES = 30
AUX_MULTS = (0.5, 2.0)
AUX_ALWAYS = ((3, 65536), (3, 524288), (3, 1048576))
FIRST_CHECK_GROUP = (3, 524288)
UNITS_LIMIT = Decimal("340")
DRIVE_LIMIT_BYTES = 350 * 10**9  # exp07_group.DRIVE_LIMIT_BYTES (a test checks they are equal)
DISK_MIN_BYTES = 40 * 10**9
B_REF = 524288  # stage 3's batch: T_c is a whole number of its steps

# the part 14a request, sec. 5.2: the files production reads, under MyDrive/optim-cbs/exp07/
INPUT_FILES = {
    "stage2_summary": dict(path="todo2/check/todo2_20261225T023521Z.json",
                           sha256="55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39"),
    "stage3_summary": dict(path="todo3/check/todo3_20261225T071523Z.json",
                           sha256="8259d46175d5d17fbbae703fc0e23d931f5500c4d5b124f7c37d50a6a1f0ccae"),
    "target": dict(path="todo3/decisions/target.json",
                   sha256="c58747338af0d2f29ef1961145aabc56fdcb0f474f422457c95865e790d2c801"),
    "common_tokens": dict(path="todo3/decisions/common_tokens.json",
                          sha256="911e8d509baba99190b26c2d80180db4cfd5419fbb039439638ca43da5bb58cb"),
    "cost_table": dict(path="todo4/decisions/cost_table.json",
                       sha256="ed340d73b9471330f4803fa489014da7bc1e0870f02a064f741675621ed16226"),
}

RUN_ID_FORMAT = PREFIX + "{polar}_mu{mu4}_b{batch}_lr{lr}_s{seed}_{gpu}_x{aux}_a{attempt}"
_RUN_ID = re.compile(re.escape(PREFIX) + r"(svd|ns5)_mu([0-9]{4})_b([0-9]+)_lr([0-9]+p[0-9]+)_s([0-9]+)_([a-z0-9]+)"
                     r"_x([0-9]+p[0-9]+)_a([0-9]+)")

COST_SCHEMA = "exp07_todo4_cost_table/v1"
FIGB_NAMES = ("main_262144", "line3_65536_seed2")
VARIANTS = ("adaptive", "eight")


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def D(x):
    """A number as the decimal of its shortest repr."""
    return Decimal(repr(float(x)))


# ----------------------------------------------------------------------------- names

def group_id(line, batch):
    _check_group(line, batch)
    return f"{PREFIX}l{line}_b{batch}"


def parse_run_id(rid):
    """The 8 parts of a production run_id (polar, mu4, batch, lr, seed, gpu, aux, attempt; batch, seed and attempt
    as integers, the others as spelled), or None for a name of another form."""
    m = _RUN_ID.fullmatch(rid) if isinstance(rid, str) else None
    if m is None:
        return None
    polar, mu4, batch, lr, seed, gpu, aux, attempt = m.groups()
    return dict(polar=polar, mu4=mu4, batch=int(batch), lr=lr, seed=int(seed), gpu=gpu, aux=aux,
                attempt=int(attempt))


def line_batches(line, added):
    """The batches of a line's groups in their order: BASE_BATCHES, then the added ones (1,048,576 before 32,768)."""
    if line not in LINES:
        raise ValueError(f"no line {line!r}")
    added = list(added)
    if any(b not in (ADD_HIGH, ADD_LOW) for b in added) or len(set(added)) != len(added):
        raise ValueError(f"added batches {added!r} are not distinct ones of {ADD_HIGH} and {ADD_LOW}")
    return list(BASE_BATCHES) + [b for b in (ADD_HIGH, ADD_LOW) if b in added]


def _check_group(line, batch):
    if line not in LINES:
        raise ValueError(f"no line {line!r}")
    if batch not in ALL_BATCHES:
        raise ValueError(f"batch {batch!r} is not one of {list(BASE_BATCHES)} or the added {ADD_HIGH} and {ADD_LOW}")


def lr_points(center):
    """todo4.md "固定する条件": point i is c 2^((i - 4.5)/2), i = 1..8."""
    if not (_number(center) and center > 0):
        raise ValueError(f"the center {center!r} is not a positive number")
    return [float(center) * 2 ** ((i - 4.5) / 2) for i in range(1, 9)]


# ----------------------------------------------------------------------------- stages 2 and 3

def _path_text(path):
    return "".join(f"[{k!r}]" if isinstance(k, int) else (f".{k}" if i else k) for i, k in enumerate(path))


def _get(doc, path, name):
    """The value at path in a file's object; ValueError naming the file and the path when it is not there."""
    x = doc
    for k in path:
        if not isinstance(x, dict) or k not in x:
            raise ValueError(f"{INPUT_FILES[name]['path']}: no {_path_text(path)}")
        x = x[k]
    return x


def _src(name, path):
    return dict(file=INPUT_FILES[name]["path"], key=_path_text(path) if not isinstance(path, str) else path)


def production_values(stage2_summary, stage3_summary, target_doc, common_doc):
    """The values production takes from stages 2 and 3, each with its source (file and key). ValueError, naming the
    file and the key, for a value that is missing or of another form."""
    p2 = INPUT_FILES["stage2_summary"]["path"]
    try:
        v2 = I3.stage2_values(stage2_summary)
    except ValueError as e:
        raise ValueError(f"{p2}: {e}")
    if v2["mode"] != "normal":  # todo4.md "固定する条件" モード: the groups never run the deterministic mode
        raise ValueError(f"{p2}: rule_H.value.mode is {v2['mode']!r}, not normal")
    sources = {k: dict(file=p2, key=v) for k, v in v2["sources"].items()}

    if _get(target_doc, ("name",), "target") != "target":
        raise ValueError(f"{INPUT_FILES['target']['path']}: name is {target_doc['name']!r}, not target")
    l_star = _get(target_doc, ("value", "L_star"), "target")
    l_float = _get(target_doc, ("value", "L_star_float"), "target")
    if not isinstance(l_star, str):
        raise ValueError(f"{INPUT_FILES['target']['path']}: value.L_star {l_star!r} is not a string")
    try:
        target_loss = float(l_star)
    except ValueError:
        raise ValueError(f"{INPUT_FILES['target']['path']}: value.L_star {l_star!r} is not a number")
    if not (_number(l_float) and math.isfinite(target_loss) and target_loss == l_float):
        raise ValueError(f"{INPUT_FILES['target']['path']}: float(value.L_star) {target_loss!r} is not "
                         f"value.L_star_float {l_float!r}")
    sources["L_star"] = _src("target", ("value", "L_star"))

    if _get(common_doc, ("name",), "common_tokens") != "common_tokens":
        raise ValueError(f"{INPUT_FILES['common_tokens']['path']}: name is {common_doc['name']!r}, not common_tokens")
    t_c = _get(common_doc, ("value", "C", "T_c"), "common_tokens")
    steps = _get(common_doc, ("value", "C", "steps"), "common_tokens")
    if not (_is_int(t_c) and _is_int(steps) and steps >= 1 and t_c == B_REF * steps):
        raise ValueError(f"{INPUT_FILES['common_tokens']['path']}: value.C.T_c {t_c!r} is not {B_REF} x value.C.steps "
                         f"{steps!r} (integers)")
    sources["T_c"] = _src("common_tokens", ("value", "C", "T_c"))

    p3 = INPUT_FILES["stage3_summary"]["path"]
    if not isinstance(stage3_summary, dict) or stage3_summary.get("all_passed") is not True:
        raise ValueError(f"{p3}: all_passed is not true")
    path = ("decisions", "computed", "e", "3", "S")
    s_ref = _get(stage3_summary, path, "stage3_summary")
    if not (_number(s_ref) and s_ref > 0):
        raise ValueError(f"{p3}: {_path_text(path)} {s_ref!r} is not a positive finite number")
    e3 = _get(common_doc, ("value", "E", "3", "S"), "common_tokens")
    if e3 != s_ref:
        raise ValueError(f"{p3}: {_path_text(path)} {s_ref!r} is not {INPUT_FILES['common_tokens']['path']}'s "
                         f"value.E.3.S {e3!r}")
    sources["S_ref"] = _src("stage3_summary", path)
    return dict(center=v2["center"], mark=v2["mark"], marked=v2["marked"], radius=v2["radius"],
                add_09995=v2["add_09995"], ewa_taus=I3.ewa_taus(v2["add_09995"]), versions=v2["versions"],
                aux_mult=v2["aux_mult"], mode=v2["mode"], polar_impl=v2["polar_impl"], L_star=l_star,
                target_loss=target_loss, T_c=t_c, T_c_steps=steps, S_ref=s_ref, sources=sources)


# ----------------------------------------------------------------------------- a group

def group_json(line, batch, values, *, aux_worked, point_rule, data_dir, reserved_files):
    """One group's group.json (exp07_group's keys) from production_values' values. point_rule: line 3 runs "all"
    (point_rule None or "all"); lines 1 and 2 take the stopping check's "adaptive" or "all". aux_worked: the 5% rule
    has worked, so a group started now has the auxiliary runs."""
    _check_group(line, batch)
    if not isinstance(aux_worked, bool):
        raise ValueError(f"aux_worked {aux_worked!r} is not true or false")
    if line == 3:
        if point_rule not in (None, "all"):
            raise ValueError(f"line 3 runs all 8 points, not point_rule {point_rule!r}")
        point_rule = "all"
    elif point_rule not in ("adaptive", "all"):
        raise ValueError(f"line {line}'s point_rule {point_rule!r} is not adaptive or all")
    polar, mu = LINES[line]
    common = values["T_c"] if line == 3 or batch == 262144 else None
    tpl = dict(aux_mult=values["aux_mult"], warmup_steps=WARMUP_STEPS, data_dir=str(data_dir),
               reserved_files=str(reserved_files), ewa_taus=list(values["ewa_taus"]), ewa_radius=[values["radius"]],
               val_subset_m=VAL_SUBSET_M, val_microbatch_seqs=VAL_MBS, val_grid="grid",
               target_loss=values["target_loss"], fine_margin=FINE_MARGIN)
    if line == 1 and values["polar_impl"] is not None:
        tpl["polar_impl"] = values["polar_impl"]
    g = dict(group_id=group_id(line, batch), polar=polar, mu=mu, batch_tokens=batch,
             microbatch_seqs=MBS_LOW if batch == ADD_LOW else MBS, gpu_kind=GPU,
             lr_points=lr_points(values["center"][line]), point_rule=point_rule,
             select_versions=list(values["versions"]), token_cap=TOKEN_CAP_HIGH if batch == ADD_HIGH else TOKEN_CAP,
             seed1=SEED1, seed2=SEED2, seed2_common_tokens=common,
             after_selection=list(AUX_MULTS) if (line, batch) in AUX_ALWAYS or aux_worked else [],
             cap_after_selection=True, on_interrupted="resume", run_template=tpl, run_id_format=RUN_ID_FORMAT)
    if line in (1, 2):
        g["line3_groups"] = [group_id(3, b) for b in LINE3_GROUP_ORDER]
    return g


def process_inputs(line, batch, *, drive_usage_bytes, drive_read_at, S_ref=None, S_ref_source=None):
    """A group process's --inputs object (exp07_group.check_inputs' form): first_check for FIRST_CHECK_GROUP only."""
    _check_group(line, batch)
    if not (_is_int(drive_usage_bytes) and drive_usage_bytes >= 0):
        raise ValueError(f"drive_usage_bytes {drive_usage_bytes!r} is not an integer >= 0")
    if not (isinstance(drive_read_at, str) and drive_read_at):
        raise ValueError(f"drive_read_at {drive_read_at!r} is not a non-empty string")
    first = None
    if (line, batch) == FIRST_CHECK_GROUP:
        if not (_number(S_ref) and S_ref > 0) or not isinstance(S_ref_source, dict):
            raise ValueError(f"the group {group_id(line, batch)} has the first check: S_ref {S_ref!r} must be a "
                             f"positive finite number and S_ref_source {S_ref_source!r} an object")
        first = dict(S_ref=S_ref, source=S_ref_source)
    elif S_ref is not None or S_ref_source is not None:
        raise ValueError(f"the group {group_id(line, batch)} has no first check (only line {FIRST_CHECK_GROUP[0]} at "
                         f"{FIRST_CHECK_GROUP[1]}), but S_ref or S_ref_source is given")
    return dict(drive_usage_bytes=drive_usage_bytes, drive_read_at=drive_read_at, first_check=first)


# ----------------------------------------------------------------------------- the cost table

def _units(x, where):
    if not (_number(x) and x >= 0):
        raise ValueError(f"cost table: {where}: units {x!r} is not a finite number >= 0")
    return D(x)


def _rows(obj, key, fields):
    rows = obj.get(key)
    if not isinstance(rows, list) or not all(isinstance(r, dict) and sorted(r) == sorted(fields) for r in rows):
        raise ValueError(f"cost table: {key} is not a list of rows of exactly {sorted(fields)}")
    return rows


def read_cost_table(obj):
    """The cost table (todo4.md "費用の規則"; schema exp07_todo4_cost_table/v1) checked, its numbers as Decimals (from
    their repr): groups {(line, batch, variant): {units, runs}}, aux {(line, batch): {units, runs}}, aux_always,
    figB_estimates {name: units}, session_prep and outside_sessions_units_per_session. Other keys are allowed and
    not read. A groups row's runs is a finite number >= 0, whole or not (part 14b, F1), kept as written; an aux row's
    runs is exactly 2. ValueError for any other form."""
    if not isinstance(obj, dict) or obj.get("schema") != COST_SCHEMA:
        raise ValueError(f"cost table: schema is not {COST_SCHEMA}")
    groups = {}
    for r in _rows(obj, "groups", ("line", "batch", "variant", "units", "runs")):
        key = (r["line"], r["batch"], r["variant"])
        want = ("eight",) if r["line"] == 3 else VARIANTS
        if r["line"] not in LINES or r["batch"] not in ALL_BATCHES or r["variant"] not in want:
            raise ValueError(f"cost table: groups has the row {key}, not a line, one of {list(ALL_BATCHES)} and "
                             f"a variant of {want}")
        if key in groups:
            raise ValueError(f"cost table: groups has {key} twice")
        if not (_number(r["runs"]) and r["runs"] >= 0):
            raise ValueError(f"cost table: groups {key}: runs {r['runs']!r} is not a finite number >= 0")
        groups[key] = dict(units=_units(r["units"], f"groups {key}"), runs=r["runs"])
    if len(groups) != 30:  # line 3 one variant, lines 1 and 2 two, at 6 batches
        raise ValueError(f"cost table: groups has {len(groups)} rows, not 30")
    aux = {}
    for r in _rows(obj, "aux", ("line", "batch", "units", "runs")):
        key = (r["line"], r["batch"])
        if r["line"] not in LINES or r["batch"] not in ALL_BATCHES:
            raise ValueError(f"cost table: aux has the row {key}, not a line and one of {list(ALL_BATCHES)}")
        if key in aux:
            raise ValueError(f"cost table: aux has {key} twice")
        if r["runs"] != 2 or not _is_int(r["runs"]):
            raise ValueError(f"cost table: aux {key}: runs {r['runs']!r} is not 2")
        aux[key] = dict(units=_units(r["units"], f"aux {key}"), runs=r["runs"])
    if len(aux) != 18:
        raise ValueError(f"cost table: aux has {len(aux)} rows, not 18")
    always = obj.get("aux_always")
    if not (isinstance(always, list) and all(isinstance(x, list) and len(x) == 2 for x in always)
            and len(always) == len(AUX_ALWAYS) and sorted(tuple(x) for x in always) == sorted(AUX_ALWAYS)):
        raise ValueError(f"cost table: aux_always {always!r} is not the pairs [line, batch] of {list(AUX_ALWAYS)}")
    figb = {}
    for r in _rows(obj, "figB_estimates", ("name", "units")):
        if r["name"] not in FIGB_NAMES or r["name"] in figb:
            raise ValueError(f"cost table: figB_estimates has {r['name']!r}, not a new one of {list(FIGB_NAMES)}")
        figb[r["name"]] = _units(r["units"], f"figB_estimates {r['name']}")
    if sorted(figb) != sorted(FIGB_NAMES):
        raise ValueError(f"cost table: figB_estimates names {sorted(figb)}, not {sorted(FIGB_NAMES)}")
    prep = obj.get("session_prep")
    if not (isinstance(prep, dict) and sorted(prep) == ["expected_sessions", "hours_per_session_assumed",
                                                         "units_per_session"]):
        raise ValueError("cost table: session_prep is not an object of exactly units_per_session, expected_sessions "
                         "and hours_per_session_assumed")
    if not (_is_int(prep["expected_sessions"]) and prep["expected_sessions"] >= 0):
        raise ValueError(f"cost table: session_prep.expected_sessions {prep['expected_sessions']!r} is not an "
                         "integer >= 0")
    if not (_number(prep["hours_per_session_assumed"]) and prep["hours_per_session_assumed"] >= 0):
        raise ValueError(f"cost table: session_prep.hours_per_session_assumed {prep['hours_per_session_assumed']!r} "
                         "is not a finite number >= 0")
    outside = obj.get("outside_sessions_units_per_session")
    return dict(schema=COST_SCHEMA, groups=groups, aux=aux, aux_always=[tuple(x) for x in always], figB=figb,
                session_prep=dict(units_per_session=_units(prep["units_per_session"], "session_prep"),
                                  expected_sessions=prep["expected_sessions"],
                                  hours_per_session_assumed=D(prep["hours_per_session_assumed"])),
                outside_sessions_units_per_session=_units(outside, "outside_sessions_units_per_session"))
