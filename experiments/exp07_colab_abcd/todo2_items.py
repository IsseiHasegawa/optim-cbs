"""exp07 TODO2 (todo/todo2.md, approved 2026-12-24): the runs of pilot stage 2 (their keys, run ids and LR grids),
the items with their prerequisites, GPU rules and cost rows, and the process flags (the part 11 request of
2026-12-24, sec. 2.1). Standard library only: todo2_run.py, the summary and the tests read it.

The keys (todo2.md "固定する条件"):
  - every run: polar and mu from the line, warmup_steps 0, seed 1, microbatch 64, data_dir and reserved_files from
    setup, the 7 taus with both radii (15 versions), val subset 4 with microbatch 64, val_grid "ends", no target
    (target_loss, fine_margin, stop_versions and ckpt_grid null; fine_from_start and stop_at_target false).
  - sweep, aux and ewa65k: 200,278,016 tokens (382 steps at 524,288, 3,056 at 65,536), one extra val on subset 4 of
    every version at 100,139,008 tokens (step 191 or 1,528), timing off.
  - det: line 3, 524,288, LR_ref 0.018, aux_mult 1, 60 steps, no extra val, timing on.
  - line 1's sweep takes polar_impl (and dump_step 382) only when todo2_polar.py measure chose a method.
  - aux_mult: 1 for det and line 3's sweep, 0.5 and 2 for the auxiliary runs, rule F's choice for lines 2 and 1 and
    ewa65k.
Run ids (todo2.md "記録"): exp07-todo2-<role>_<polar>_mu<4d>_b<B>_lr<LR>_s1_<gpu>[_<tag>]_a<attempt>, the LR as
f"{x:.4g}" with p for the point (an exponent is refused). The records that are not training runs:
exp07-todo2-setup_<gpu>_a<k>, -polar_a100_a<k>, -postcheck_a100_a<k>, -drivecheck_<gpu>_a<k> (cpu on a CPU runtime).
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


I1 = _load("todo1_items", "exp07_todo1_items")  # the alias todo1_common gives it, so both share one module

GROUP = "exp07-todo2"
PREFIX = GROUP + "-"
EXPERIMENT = "exp07"
LINES = dict(I1.LINES)  # 1: svd 0.0, 2: ns5 0.0, 3: ns5 0.95 (design A v3 sec. 1)
B_BIG, B_SMALL = 524288, 65536
TOKENS = 200_278_016
STEPS = {B_BIG: 382, B_SMALL: 3056}  # TOKENS / B
MID_STEP = {B_BIG: 191, B_SMALL: 1528}  # 100,139,008 tokens: the extra val
DET_STEPS = 60
DET_LR = 0.018
DUMP_STEP = 382  # todo2.md "線1のpolar": the last step's input of line 1's runs when the method changes
SEED = 1
WARMUP_STEPS = 0
GRIDS = {3: (0.009, 0.018, 0.036, 0.072), 2: (0.018, 0.036, 0.072, 0.144), 1: (0.018, 0.036, 0.072, 0.144)}
GRID_ORDER = (1, 2, 0, 3)  # the grid's 2nd, 3rd, 1st and 4th: the middle two first (design A v3 sec. 2)
EWA_TAUS = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
EWA_RADIUS = ["keep", "restore"]  # 15 versions with raw
VAL_SUBSET_M = 4
VAL_MBS = 64
MBS = 64  # the training microbatch on the A100 and the L4 (stage 1's mbfit: 64 fit)
AUX_MULTS = (0.5, 2.0)
EXTRA_MAX = 2  # rules B and C together, per line
STAGE2_STOP = 48.9  # todo2.md 止める条件: 70 - stage 3's high side 21.1
DRIVE_STOP_BYTES = 350_000_000_000  # "350 GB" read as 350 x 10^9 bytes: it stops before 350 GiB would
DUMP_SHA256_PREFIX = "9d1f311a"  # todo2.md 段2を始める条件 4: stage 1's dump of gpucheck s1

ROLES = ("det", "sweep", "aux", "ewa65k")
RECORD_ROLES = ("setup", "polar", "postcheck", "drivecheck")
GPU_KINDS = ("a100", "l4")
ITEMS = ("polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck", "sweep1cur")
SWEEPS = ("sweep3", "sweep2", "sweep1", "sweep1cur")
SWEEP_LINE = dict(sweep3=3, sweep2=2, sweep1=1, sweep1cur=1)
SWEEP_TAG = dict(sweep3=None, sweep2=None, sweep1=None, sweep1cur="cur")
TRAINING_ITEMS = ("det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "sweep1cur")
TOOL_ITEMS = ("polar", "postcheck")
L4_ITEMS = ("sweep3", "aux", "sweep2", "ewa65k")  # decision 3 after stage 1: lines 2 and 3 only, a whole group
GPU_GROUPS = (("sweep3", "aux"), ("sweep2",), ("ewa65k",))  # a group (line x batch) never mixes kinds
NEXT_RUN_ITEMS = ("sweep3", "sweep2", "sweep1", "sweep1cur", "aux")  # nonfinite there is rule C's result
AUX_TAGS = {0.5: "aux0p5", 2.0: "aux2"}

# todo2.md "費用と上限" (the request, sec. 2.1): units of each row; a row stays whole until its item is done
PREP_PER_SESSION, PREP_SESSIONS = 2.1, 2  # 準備 4.2: sessions not begun x 2.1 (a third one adds nothing)
ITEM_COST = dict(polar=2.0, det=1.1, sweep3=5.0, aux=2.5, sweep2=5.0, sweep1=11.6, ewa65k=1.6, sweep1cur=11.6)
COMPILE_COST = 0.9  # until every sweep and ewa65k is done
EXTRA_COST = dict(sweep3=1.25, sweep2=1.25, sweep1=2.9, sweep1cur=2.9)  # the table's 全部足すときの追加 / 2
ROW_NAMES = dict(prep="準備（2セッション）", polar="線1のpolarの測定", det="決定的なモードの時間", sweep3="線3の掃引",
                 aux="補助の確かめ", sweep2="線2の掃引", sweep1="線1の掃引（今のpolar）", ewa65k="65,536のrun",
                 compile="2つ目より後のprocessのcompile（4回分）", sweep1cur="線1の掃引のやり直し（今のpolar）")
A100_UNITS_PER_HOUR = 9.59  # todo2.md "費用と上限": the estimate's unit, for a ledger's estimated_gpu_hours

# todo2.md "止める規則とやり直し": a run that ends so stops stage 2 for a talk; nonfinite of the sweep and auxiliary
# runs is rule C's result
ASK_STATUSES = ("data_exhausted", "oom", "nonfinite", "exception", "tool_error", "stopped_by_user")


def mu4(mu):
    return I1.mu4(mu)


def line_of(polar, mu):
    for k, v in LINES.items():
        if v == (polar, float(mu)):
            return k
    raise ValueError(f"({polar}, {mu}) is no line of Figure A")


def lr_text(x):
    """An LR in a run id: f"{x:.4g}" with p for the point (0.009 -> 0p009, 0.0045 -> 0p0045, 0.02546 -> 0p02546); a
    value whose spelling has an exponent is refused."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0):
        raise ValueError(f"an LR must be a positive finite number, not {x!r}")
    s = f"{x:.4g}"
    if "e" in s or "E" in s:
        raise ValueError(f"the LR {x!r} is spelled {s!r}: an exponent has no spelling in a run id")
    return s.replace(".", "p")


def lr_round(x):
    """The request's rounding of a point that rules B and C add: 4 significant digits, the value that goes into the
    run key and the name alike."""
    lr_text(x)  # refuses what has no spelling
    return float(f"{x:.4g}")


def unit_name(role, line, batch, lr, gpu, tag=None):
    """The run id without its attempt."""
    if role not in ROLES:
        raise ValueError(f"role {role!r} is not one of {ROLES}")
    polar, mu = LINES[line]
    return (f"{PREFIX}{role}_{polar}_mu{mu4(mu)}_b{batch}_lr{lr_text(lr)}_s{SEED}_{gpu}"
            + (f"_{tag}" if tag else ""))


def run_id(unit, attempt):
    return f"{unit}_a{attempt}"


def parse_run_id(rid):
    """(unit, attempt) of a TODO2 run id, or None."""
    if not rid.startswith(PREFIX) or "_a" not in rid:
        return None
    unit, _, att = rid.rpartition("_a")
    if not att.isdigit() or att.startswith("0"):
        return None
    return unit, int(att)


def role_of(name):
    """The word after exp07-todo2- (a training role or a record's role)."""
    return name[len(PREFIX):].split("_", 1)[0] if name.startswith(PREFIX) else None


def _parts(name):
    return name[len(PREFIX):].split("_") if name.startswith(PREFIX) and role_of(name) in ROLES else []


def gpu_of(name):
    """The GPU kind of a training run's unit or run id, or None."""
    parts = _parts(name)
    return parts[6] if len(parts) > 6 else None


def lr_of(name):
    """The LR of a training run's unit or run id, as its name spells it."""
    parts = _parts(name)
    if len(parts) < 5 or not parts[4].startswith("lr"):
        return None
    return float(parts[4][2:].replace("p", "."))


def batch_of(name):
    parts = _parts(name)
    return int(parts[3][1:]) if len(parts) > 3 and parts[3].startswith("b") else None


def tag_of(unit):
    """The tag of a unit (not a run id): what follows the GPU kind, or None."""
    parts = _parts(unit)
    return "_".join(parts[7:]) if len(parts) > 7 else None


def line_of_name(name):
    parts = _parts(name)
    if len(parts) < 3:
        return None
    return line_of(parts[1], int(parts[2][2:]) / 1000)


def method(polar, mu):
    """todo2.md "記録": the ledger's method."""
    return f"muonh_l8_d384_{polar}_mu{mu4(mu)}"


def run_keys(unit, *, line, batch, lr, aux_mult, data_dir, reserved_files, max_steps=None, timing=False,
             extra=True, polar_impl=None, dump_step=None):
    """One run's keys (every value the tool's, none from the command line), as dict(unit, run)."""
    polar, mu = LINES[line]
    steps = STEPS[batch] if max_steps is None else max_steps
    run = dict(polar=polar, mu=mu, batch_tokens=batch, lr_ref=float(lr), aux_mult=float(aux_mult),
               warmup_steps=WARMUP_STEPS, seed=SEED, microbatch_seqs=MBS, max_steps=steps, data_dir=str(data_dir),
               reserved_files=str(reserved_files), ewa_taus=list(EWA_TAUS), ewa_radius=list(EWA_RADIUS),
               val_subset_m=VAL_SUBSET_M, val_microbatch_seqs=VAL_MBS, val_grid="ends", target_loss=None,
               fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=None,
               timing=timing, dump_step=dump_step,
               extra_val=[dict(step=MID_STEP[batch], subset_m=VAL_SUBSET_M, versions="all")] if extra else [])
    if polar_impl is not None:
        if line != 1:
            raise ValueError(f"polar_impl is line 1's only, not line {line}'s")
        run["polar_impl"] = polar_impl
    return dict(unit=unit, run=run)


def det_units(gpu, data_dir, reserved_files):
    """The deterministic-mode time check: norm (normal mode), then det (deterministic), each its own process."""
    return [run_keys(unit_name("det", 3, B_BIG, DET_LR, gpu, tag), line=3, batch=B_BIG, lr=DET_LR, aux_mult=1.0,
                     data_dir=data_dir, reserved_files=reserved_files, max_steps=DET_STEPS, timing=True, extra=False)
            for tag in ("norm", "det")]


def sweep_unit(item, lr, gpu, aux_mult, data_dir, reserved_files, polar_impl=None):
    """A run of a sweep (a grid point or a point rules B and C add). Line 1's takes polar_impl and dump_step 382 only
    when a method was chosen (polar_impl not None); sweep1cur never does."""
    line, tag = SWEEP_LINE[item], SWEEP_TAG[item]
    if item == "sweep1cur" and polar_impl is not None:
        raise ValueError("sweep1cur runs line 1 with the current method (no polar_impl)")
    if line != 1 and polar_impl is not None:
        raise ValueError(f"{item}: polar_impl is line 1's only")
    return run_keys(unit_name("sweep", line, B_BIG, lr, gpu, tag), line=line, batch=B_BIG, lr=lr,
                    aux_mult=aux_mult, data_dir=data_dir, reserved_files=reserved_files, polar_impl=polar_impl,
                    dump_step=DUMP_STEP if polar_impl is not None else None)


def sweep_grid(item, gpu, aux_mult, data_dir, reserved_files, polar_impl=None):
    """The grid's four runs in the order they run."""
    grid = GRIDS[SWEEP_LINE[item]]
    return [sweep_unit(item, grid[k], gpu, aux_mult, data_dir, reserved_files, polar_impl) for k in GRID_ORDER]


def aux_units(lr, gpu, data_dir, reserved_files):
    """The auxiliary multipliers x0.5 and x2 at line 3's best LR (one process)."""
    return [run_keys(unit_name("aux", 3, B_BIG, lr, gpu, AUX_TAGS[m]), line=3, batch=B_BIG, lr=lr, aux_mult=m,
                     data_dir=data_dir, reserved_files=reserved_files) for m in AUX_MULTS]


def ewa65k_unit(lr, gpu, aux_mult, data_dir, reserved_files):
    return run_keys(unit_name("ewa65k", 3, B_SMALL, lr, gpu), line=3, batch=B_SMALL, lr=lr, aux_mult=aux_mult,
                    data_dir=data_dir, reserved_files=reserved_files)


def process_flags(item, *, mode, det_run=False):
    """train_exp07's process flags: --resume-every none (stage 2 writes no state); --on-nonfinite next_run for the
    sweeps and the auxiliary runs (rule C), stop_process for det and ewa65k; --deterministic for det's det run, and for
    every later process once rule H chose the deterministic mode."""
    if item not in TRAINING_ITEMS:
        raise ValueError(f"{item} has no training process")
    det = det_run if item == "det" else mode == "deterministic"
    return dict(on_nonfinite="next_run" if item in NEXT_RUN_ITEMS else "stop_process", resume_every="none",
                deterministic=bool(det))


def group_of(item):
    for g in GPU_GROUPS:
        if item in g:
            return g
    return (item,)


def gpu_problems(item, gpu, fallback_l4, group_kinds):
    """The request's GPU rules: the A100; the L4 only for lines 2 and 3's groups and only with --gpu-fallback-l4;
    never two kinds in one group (group_kinds: the kinds its runs so far ran on)."""
    out = []
    if gpu not in GPU_KINDS:
        return [f"this GPU ({gpu}) is not an A100 or the L4"]
    if gpu == "l4":
        if item not in L4_ITEMS:
            out.append(f"{item} runs on the A100 only")
        elif not fallback_l4:
            out.append(f"{item} runs on the L4 only when no A100 can be had, with --gpu-fallback-l4")
    other = sorted(k for k in group_kinds if k != gpu)
    if other:
        out.append(f"the group {'+'.join(group_of(item))} ran on {', '.join(other)}; this GPU is {gpu} (a group never "
                   "mixes kinds)")
    return out


PREREQS = dict(
    polar=(("setup_here", "setup has passed in this runtime"),),
    det=(("polar_complete", "polar is complete"),),
    sweep3=(("det_complete", "det is complete"), ("mode_decided", "rule H is decided")),
    aux=(("sweep3_done", "sweep3 is done (rules B and C add no more runs)"),),
    sweep2=(("aux_done", "aux is done"), ("aux_decided", "rule F is decided")),
    sweep1=(("aux_done", "aux is done"), ("polar_complete", "polar is complete")),
    ewa65k=(("sweep3_done", "sweep3 is done"), ("aux_done", "aux is done")),
    postcheck=(("sweep1_done", "sweep1 is done"), ("polar_chose", "polar chose a method")),
    sweep1cur=(("postcheck_failed", "postcheck did not pass"),),
)


def prereq_problems(item, facts):
    """The request's 始めてよい条件 (and setup in this runtime for every item): the ones not met, as text."""
    need = (("setup_here", "setup has passed in this runtime"),) + tuple(
        p for p in PREREQS[item] if p[0] != "setup_here")
    return [f"{item} waits until {why}" for key, why in need if not facts.get(key)]


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def cost_rows(*, sessions_begun, done, sweep1cur_needed=False, extras=()):
    """The rows of the remaining estimate (the request, sec. 3.1, check 3), as [(name, Decimal)]: the preparation for
    the sessions not begun (2.1 each, two sessions), every item not done, the compile row until every sweep and ewa65k
    is done, sweep1cur only once postcheck failed, and the extra runs (extras: [(item, count)])."""
    rows = []
    prep = max(0, PREP_SESSIONS - sessions_begun) * dec(PREP_PER_SESSION)
    if prep > 0:
        rows.append((ROW_NAMES["prep"], prep))
    for item in ("polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k"):
        if item not in done:
            rows.append((ROW_NAMES[item], dec(ITEM_COST[item])))
    compiled = ("sweep3", "sweep2", "sweep1", "ewa65k") + (("sweep1cur",) if sweep1cur_needed else ())
    if not all(i in done for i in compiled):
        rows.append((ROW_NAMES["compile"], dec(COMPILE_COST)))
    if sweep1cur_needed and "sweep1cur" not in done:
        rows.append((ROW_NAMES["sweep1cur"], dec(ITEM_COST["sweep1cur"])))
    for item, n in extras:
        if n:
            rows.append((f"足すrun（{item}）×{n}", n * dec(EXTRA_COST[item])))
    return rows


def cost_total(used, rows):
    """(used + the rows, whether that is over STAGE2_STOP): at most 48.9 goes on."""
    total = Decimal(used) + sum((v for _, v in rows), Decimal(0))
    return total, total > dec(STAGE2_STOP)


def estimated_gpu_hours(item):
    """A ledger's estimated_gpu_hours: the item's row in units over the A100's units per hour."""
    return round(ITEM_COST[item] / A100_UNITS_PER_HOUR, 4)
