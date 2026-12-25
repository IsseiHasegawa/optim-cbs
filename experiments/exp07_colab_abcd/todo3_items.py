"""exp07 TODO3 (todo/todo3.md, approved 2026-12-24 18:05 EST): the runs of pilot stage 3 (their keys, run ids and
process arguments), the values it takes from stage 2's summary, the items with their prerequisites, and the cost rows
(the part 12 request of 2026-12-24, sec. 3.1). Standard library only: the stage-3 tool (part 13), the summary and the
tests read it.

The keys (todo3.md "固定する条件"):
  - target (one run a line, its own process): polar and mu from the line, 524,288 tokens a step, 763 steps
    (400,031,744 tokens), stage 2's center as LR_ref and rule F's multiplier as aux_mult, warmup 0, seed 1,
    microbatch 64, the 7 taus (with 0.9995 last when rule G added it) and stage 2's radius, val subset 4 with
    microbatch 64 on the coarse grid only (no target, no fine grid, no checkpoint), and the whole val (extra_val) of
    the raw weights at steps 514, 560, 611, 666 and 726 and of every version at step 763. Line 1 takes polar_impl only
    when stage 2 chose a method that postcheck passed.
  - statecheck (u and r, two processes): line 3 at LR_ref 0.018 and aux_mult 1, 60 steps, val_grid "ends" and no
    extra_val; the rest as a target run.
Run ids (todo3.md "記録"): exp07-todo3-<role>_<polar>_mu<4d>_b524288_lr<LR>_s1_a100[_<u|r>]_a<attempt>, the LR as
todo2_items.lr_text spells it. The records that are not training runs: exp07-todo3-setup_a100_a<k>,
-statecheck_a100_a<k> (statecheck's judgement) and -drivecheck_<gpu>_a<k> (cpu on a CPU runtime).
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


I2 = _load("todo2_items", "exp07_todo2_items")  # the alias todo2_rules gives it, so all share one module

GROUP = "exp07-todo3"
PREFIX = GROUP + "-"
EXPERIMENT = "exp07"
LINES = dict(I2.LINES)  # 1: svd 0.0, 2: ns5 0.0, 3: ns5 0.95
B = 524288
STEPS = 763
TOKENS = 400_031_744  # B x STEPS
STATECHECK_STEPS = 60
STATECHECK_LR = 0.018
STATECHECK_AT = (15, 30, 45)
STATECHECK_KILL_AFTER = 50
COARSE_STEPS = (10, 14, 20, 27, 39, 54, 77, 108, 153, 216, 306, 432, 611)  # train_exp07.grid_steps(B, STEPS, 4)
FULL_RAW_STEPS = (514, 560, 611, 666, 726)  # the fine grid's k = 46 to 50
EWA_TAUS_BASE = list(I2.EWA_TAUS)
TAU_ADD = 0.9995
VAL_SUBSET_M = 4
VAL_MBS = 64
MBS = 64
SEED = 1
WARMUP_STEPS = 0
STATE_MINUTES = 30
FINE_MARGIN = 0.65  # todo1.md 決めること 3's width: the report's switch margin only
STAGE23_STOP = 70  # stage 2 and stage 3 together
DRIVE_STOP_BYTES = I2.DRIVE_STOP_BYTES
GPU = "a100"  # todo3.md "固定する条件": the A100 only
RADII = ("keep", "restore")
# train_exp07.POLAR_IMPLS (the tests compare them): a summary's chosen method must be one of them
POLAR_IMPLS = ("svd_batched", "svd_cpu", "eigh_gram", "ns_converged", "qdwh", "gesvda")

ROLES = ("target", "statecheck")
RECORD_ROLES = ("setup", "statecheck", "drivecheck")
STATECHECK_TAGS = ("u", "r")
RECORD_GPUS = ("a100", "l4", "cpu")
ITEMS = ("statecheck", "target3", "trash", "target2", "target1")
TARGET_ITEMS = ("target3", "target2", "target1")
TARGET_LINE = dict(target3=3, target2=2, target1=1)

# todo3.md "費用と上限": units of each row; line 1's is the current polar's (the larger side)
COST = dict(prep=Decimal("2.08"), statecheck=Decimal("2.12"), target3=Decimal("3.08"), target2=Decimal("3.08"),
            target1=Decimal("6.44"), trash=Decimal("0"))
ROW_NAMES = dict(prep="準備（セッション1つ）", statecheck="statecheck（2本）", target3="線3のrun",
                 trash="statecheckのゴミ箱の読み", target2="線2のrun", target1="線1のrun（今のpolar）")

SUMMARY_NAME = re.compile(r"todo2_(\d{8}T\d{6}Z)\.json")
EDGE, DIVERGED_NEIGHBOUR, ALL_DIVERGED = "端", "隣の発散", "全部発散"  # todo2_rules' marks


def mu4(mu):
    return I2.mu4(mu)


def line_of(polar, mu):
    return I2.line_of(polar, mu)


def lr_text(x):
    return I2.lr_text(x)


def method(polar, mu):
    """todo3.md "記録": the ledger's method."""
    return f"muonh_l8_d384_{polar}_mu{mu4(mu)}"


def unit_name(role, line, lr, tag=None):
    """A training run's id without its attempt."""
    if role not in ROLES:
        raise ValueError(f"role {role!r} is not one of {ROLES}")
    if role == "statecheck" and tag not in STATECHECK_TAGS:
        raise ValueError(f"a statecheck run's tag is one of {STATECHECK_TAGS}, not {tag!r}")
    if role == "target" and tag is not None:
        raise ValueError(f"a target run has no tag, not {tag!r}")
    polar, mu = LINES[line]
    return f"{PREFIX}{role}_{polar}_mu{mu4(mu)}_b{B}_lr{lr_text(lr)}_s{SEED}_{GPU}" + (f"_{tag}" if tag else "")


def run_id(unit, attempt):
    return f"{unit}_a{attempt}"


def record_name(role, attempt, gpu=GPU):
    """A record that is not a training run: setup and statecheck on the A100, drivecheck on its runtime's kind."""
    if role not in RECORD_ROLES:
        raise ValueError(f"record role {role!r} is not one of {RECORD_ROLES}")
    if gpu not in (RECORD_GPUS if role == "drivecheck" else (GPU,)):
        raise ValueError(f"{role} is not recorded on {gpu!r}")
    return f"{PREFIX}{role}_{gpu}_a{attempt}"


def parse_run_id(rid):
    """(unit, attempt) of a TODO3 run id or record name, or None."""
    if not rid.startswith(PREFIX) or "_a" not in rid:
        return None
    unit, _, att = rid.rpartition("_a")
    if not att.isdigit() or att.startswith("0"):
        return None
    return unit, int(att)


def role_of(name):
    """The word after exp07-todo3- (a training role or a record's role; statecheck is both)."""
    return name[len(PREFIX):].split("_", 1)[0] if name.startswith(PREFIX) else None


def _parts(name):
    """The parts of a training run's unit or run id ([] for a record: its second part is a GPU, not a polar)."""
    if not name.startswith(PREFIX) or role_of(name) not in ROLES:
        return []
    parts = name[len(PREFIX):].split("_")
    return parts if len(parts) > 6 and parts[1] in ("svd", "ns5") else []


def is_training_name(name):
    return bool(_parts(name))


def gpu_of(name):
    parts = _parts(name)
    return parts[6] if parts else None


def lr_of(name):
    """The LR of a training run's unit or run id, as its name spells it."""
    parts = _parts(name)
    if not parts or not parts[4].startswith("lr"):
        return None
    return float(parts[4][2:].replace("p", "."))


def batch_of(name):
    parts = _parts(name)
    return int(parts[3][1:]) if parts and parts[3].startswith("b") else None


def tag_of(unit):
    """The tag of a unit (not a run id): u or r for statecheck, None for a target run."""
    parts = _parts(unit)
    return "_".join(parts[7:]) if len(parts) > 7 else None


def line_of_name(name):
    parts = _parts(name)
    return line_of(parts[1], int(parts[2][2:]) / 1000) if parts else None


def ewa_taus(add_09995):
    """Stage 2's 7 taus, and 0.9995 last when rule G added it."""
    if not isinstance(add_09995, bool):
        raise ValueError(f"add_09995 must be true or false, not {add_09995!r}")
    return EWA_TAUS_BASE + ([TAU_ADD] if add_09995 else [])


def versions(radius, add_09995):
    """train_exp07.version_names of a stage-3 run: raw, then each tau with stage 2's radius (8 or 9 versions)."""
    if radius not in RADII:
        raise ValueError(f"radius {radius!r} is not one of {RADII}")
    return ["raw"] + [f"ewa{float(t)!r}:{radius}" for t in ewa_taus(add_09995)]


def extra_val():
    """The whole val: the raw weights at FULL_RAW_STEPS, then every version at the last step, in step order."""
    return [dict(step=s, subset_m=1, versions=["raw"]) for s in FULL_RAW_STEPS] + [
        dict(step=STEPS, subset_m=1, versions="all")]


def _keys(line, *, lr, aux_mult, radius, add_09995, data_dir, reserved_files, max_steps, val_grid, extra):
    polar, mu = LINES[line]
    if radius not in RADII:
        raise ValueError(f"radius {radius!r} is not one of {RADII}")
    return dict(polar=polar, mu=mu, batch_tokens=B, lr_ref=float(lr), aux_mult=float(aux_mult),
                warmup_steps=WARMUP_STEPS, seed=SEED, microbatch_seqs=MBS, max_steps=max_steps, data_dir=str(data_dir),
                reserved_files=str(reserved_files), ewa_taus=ewa_taus(add_09995), ewa_radius=[radius],
                val_subset_m=VAL_SUBSET_M, val_microbatch_seqs=VAL_MBS, val_grid=val_grid, target_loss=None,
                fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=None,
                timing=False, dump_step=None, extra_val=extra)


def target_keys(line, attempt, *, lr, aux_mult, radius, add_09995, data_dir, reserved_files, polar_impl=None):
    """A target run's keys (every key of train_exp07.RUN_KEYS, none from the command line), as dict(unit, run_id,
    run). polar_impl: line 1's only, when stage 2 chose a method that postcheck passed (stage2_values)."""
    run = _keys(line, lr=lr, aux_mult=aux_mult, radius=radius, add_09995=add_09995, data_dir=data_dir,
                reserved_files=reserved_files, max_steps=STEPS, val_grid="grid", extra=extra_val())
    if polar_impl is not None:
        if line != 1:
            raise ValueError(f"polar_impl is line 1's only, not line {line}'s")
        if polar_impl not in POLAR_IMPLS:
            raise ValueError(f"polar_impl {polar_impl!r} is not one of {POLAR_IMPLS}")
        run["polar_impl"] = polar_impl
    unit = unit_name("target", line, lr)
    return dict(unit=unit, run_id=run_id(unit, attempt), run=dict(run, run_id=run_id(unit, attempt)))


def statecheck_keys(tag, attempt, *, radius, add_09995, data_dir, reserved_files):
    """A statecheck run's keys (u: to the end; r: stopped and resumed), as dict(unit, run_id, run)."""
    run = _keys(3, lr=STATECHECK_LR, aux_mult=1.0, radius=radius, add_09995=add_09995, data_dir=data_dir,
                reserved_files=reserved_files, max_steps=STATECHECK_STEPS, val_grid="ends", extra=[])
    unit = unit_name("statecheck", 3, STATECHECK_LR, tag)
    return dict(unit=unit, run_id=run_id(unit, attempt), run=dict(run, run_id=run_id(unit, attempt)))


def process_args(kind, *, mirror_dir, mode=None):
    """train_exp07's process arguments, without --runs and --out-dir (the stage-3 tool adds them, and
    --resume-from-slots for a resume). target: a state every 30 minutes, and --deterministic when rule H chose the
    deterministic mode; statecheck: states after steps 15, 30 and 45, always --deterministic (whatever rule H chose).
    Both copy to the mirror (todo3/ on Drive): statecheck reads its slots there."""
    mirror = ["--mirror-dir", str(mirror_dir)]
    if kind == "target":
        if mode not in ("deterministic", "normal"):
            raise ValueError(f"a target run's mode is rule H's deterministic or normal, not {mode!r}")
        return (["--resume-every", "none", "--state-every-minutes", str(STATE_MINUTES), "--on-nonfinite",
                 "stop_process"] + mirror + (["--deterministic"] if mode == "deterministic" else []))
    if kind == "statecheck":
        return (["--resume-every", "none", "--state-at-steps", ",".join(str(s) for s in STATECHECK_AT),
                 "--on-nonfinite", "stop_process", "--deterministic"] + mirror)
    raise ValueError(f"kind {kind!r} is not target or statecheck")


# ----------------------------------------------------------------------------- stage 2's values

def choose_stage2_summary(items):
    """todo3.md 段3を始める条件 2: of (file name, summary) pairs, the summary named todo2_<UTC time>.json with
    all_passed true whose time is the latest, as (name, summary); None if there is none. A name of another form
    (todo2_<time>_<k>.json among them) is not taken."""
    best = None
    for name, summary in items:
        m = SUMMARY_NAME.fullmatch(Path(name).name)
        if m is None or not isinstance(summary, dict) or summary.get("all_passed") is not True:
            continue
        if best is None or m.group(1) > best[0]:
            best = (m.group(1), name, summary)
    return None if best is None else (best[1], best[2])


def _get(summary, path):
    """The value at path (keys, or an index for a list) in the summary; ValueError, naming the path, when it is not
    there."""
    x = summary
    for k in path:
        if isinstance(k, int):
            if not isinstance(x, list) or not x or not -len(x) <= k < len(x):
                raise ValueError(f"the summary has no {_path_text(path)}")
        elif not isinstance(x, dict) or k not in x:
            raise ValueError(f"the summary has no {_path_text(path)}")
        x = x[k]
    return x


def _path_text(path):
    return "".join(f"[{k}]" if isinstance(k, int) else (f".{k}" if i else k) for i, k in enumerate(path))


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def stage2_values(summary):
    """The values stage 3 takes from stage 2's summary (exp07_todo2_check.summarize's form, todo2_run.after_sweeps's
    within it; line numbers are string keys), with the key each was read from (sources, for the ledger). ValueError
    when a value is missing or of another form, or all_passed is not true."""
    if not isinstance(summary, dict) or summary.get("all_passed") is not True:
        raise ValueError("the summary's all_passed is not true")
    src = {}
    center, mark = {}, {}
    for line in (3, 2, 1):
        path = ("after_sweeps", "recentered", str(line))
        c, mk = _get(summary, path + ("center",)), _get(summary, path + ("mark",))
        if mk == ALL_DIVERGED or c is None:
            raise ValueError(f"line {line}: stage 2 has no center (center {c!r}, mark {mk!r})")
        if not (_number(c) and c > 0):
            raise ValueError(f"line {line}: the center {c!r} is not a positive number")
        if mk not in (None, EDGE, DIVERGED_NEIGHBOUR):
            raise ValueError(f"line {line}: the mark {mk!r} is not null, {EDGE} or {DIVERGED_NEIGHBOUR}")
        center[line], mark[line] = float(c), mk
        src[f"center_{line}"] = _path_text(path + ("center",))
        src[f"mark_{line}"] = _path_text(path + ("mark",))
    radius = _get(summary, ("after_sweeps", "rule_E", "radius"))
    if radius not in RADII:
        raise ValueError(f"rule E's radius {radius!r} is not one of {RADII}")
    src["radius"] = "after_sweeps.rule_E.radius"
    add = _get(summary, ("after_sweeps", "rule_G", "add_09995"))
    if not isinstance(add, bool):
        raise ValueError(f"rule G's add_09995 {add!r} is not true or false")
    src["add_09995"] = "after_sweeps.rule_G.add_09995"
    mult = _get(summary, ("rule_F", "value", "mult"))
    if not (_number(mult) and float(mult) in (0.5, 1.0, 2.0)):
        raise ValueError(f"rule F's mult {mult!r} is not 0.5, 1 or 2")
    src["aux_mult"] = "rule_F.value.mult"
    mode = _get(summary, ("rule_H", "value", "mode"))
    if mode not in ("deterministic", "normal"):
        raise ValueError(f"rule H's mode {mode!r} is not deterministic or normal")
    src["mode"] = "rule_H.value.mode"
    chosen = _get(summary, ("polar", "chosen"))
    done = _get(summary, ("done",))
    if not (isinstance(done, list) and all(isinstance(d, str) for d in done)):
        raise ValueError(f"the summary's done {done!r} is not a list of items")
    if chosen is not None and chosen not in POLAR_IMPLS:
        raise ValueError(f"polar.chosen {chosen!r} is not one of {POLAR_IMPLS}")
    polar_impl = None
    src["polar_impl"] = ["polar.chosen", "done"]
    if chosen is not None and "sweep1cur" not in done:
        checks = _get(summary, ("postcheck",))
        if not (isinstance(checks, list) and all(isinstance(c, dict) for c in checks)):
            raise ValueError(f"the summary's postcheck {checks!r} is not a list of records")
        src["polar_impl"].append("postcheck[-1].passed")
        # no postcheck record yet is "not passed": the current method, as the request has it
        if checks and _get(summary, ("postcheck", -1, "passed")) is True:
            polar_impl = chosen
    return dict(center=center, mark=mark, radius=radius, add_09995=add, aux_mult=float(mult), mode=mode,
                polar_impl=polar_impl, marked=[dict(line=line, mark=mark[line]) for line in (3, 2, 1) if mark[line]],
                versions=versions(radius, add), sources=src)


# ----------------------------------------------------------------------------- items and costs

PREREQS = dict(
    statecheck=(),
    target3=(("statecheck_1to4", "statecheck met its criteria 1 to 4"),),
    trash=(("target3_complete", "target3 is complete"),),
    target2=(("statecheck_5", "trash met statecheck's criterion 5"),),
    target1=(("target2_complete", "target2 is complete"),),
)


def prereq_problems(item, facts):
    """The request's 始めてよい条件 (and setup in this runtime for every item, as todo2_items has it): the ones not
    met, as text. facts: {condition: bool}, read from the records by the stage-3 tool."""
    if item not in ITEMS:
        raise ValueError(f"item {item!r} is not one of {ITEMS}")
    need = (("setup_here", "setup has passed in this runtime"),) + PREREQS[item]
    return [f"{item} waits until {why}" for key, why in need if not facts.get(key)]


def next_item(done):
    """The first item not done, in ITEMS' order, or None."""
    return next((i for i in ITEMS if i not in done), None)


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def cost_rows(*, done, sessions_begun):
    """The rows of stage 3's remaining estimate, as [(item, name, Decimal)]: prep (2.08 before stage 3's first
    session, then 0: a later session's preparation is in what was used), and every item not done, whole."""
    rows = [("prep", ROW_NAMES["prep"], COST["prep"] if sessions_begun == 0 else Decimal(0))]
    rows += [(item, ROW_NAMES[item], COST[item]) for item in ITEMS if item not in done]
    return rows


def stage23_check(stage2_used, stage3_used, done, sessions_begun):
    """todo3.md 止める条件: stage 2's units used + stage 3's + the remaining rows, in decimals; at most STAGE23_STOP
    goes on. Returns dict(ok, total, limit, stage2_used, stage3_used, rows) with the numbers as strings."""
    if not (isinstance(sessions_begun, int) and not isinstance(sessions_begun, bool) and sessions_begun >= 0):
        raise ValueError(f"sessions_begun {sessions_begun!r} is not a count")
    unknown = sorted(set(done) - set(ITEMS))
    if unknown:
        raise ValueError(f"done has items not of stage 3: {unknown}")
    rows = cost_rows(done=done, sessions_begun=sessions_begun)
    used2, used3 = dec(stage2_used), dec(stage3_used)
    total = used2 + used3 + sum((v for _, _, v in rows), Decimal(0))
    return dict(ok=total <= Decimal(STAGE23_STOP), total=str(total), limit=str(STAGE23_STOP), stage2_used=str(used2),
                stage3_used=str(used3), rows=[dict(item=i, name=n, units=str(v)) for i, n, v in rows])
