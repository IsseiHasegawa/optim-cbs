"""exp07 TODO1 (todo/todo1.md revision 3): the items of stage 1, the keys of their runs, the run ids, the cost table and
the drop order. Standard library only (no torch): todo1_run.py, the check and the tests read it.

The run keys come from sec. 3.2 of the part 3 request (2026-12-22) and todo1.md, with the answers of the same day:
  - every run: LR_ref 0.018, aux_mult 1, warmup_steps 0, the 7 taus of design A v3 sec. 2, ewa_radius ["restore"],
    val_microbatch_seqs 64, --on-nonfinite stop_process; data_dir and reserved_files from setup; no target
    (target_loss, fine_margin and stop_versions null, fine_from_start and stop_at_target false).
  - gpucheck: line 3, 524,288, seeds 1 and 2 on the A100 and seed 1 on the L4, 200 steps, val_grid grid with subset 8,
    extra_val raw on the whole val (subset_m 1) at steps 100, 108, 120, 140, 153, 160 and 180 (108 and 153: the answer
    of 2026-12-22) and every version on subsets 1, 2 and 4 at step 200, ckpt_grid 4 with --resume-every ckpt,
    dump_step 109 for the A100's seed 1 only. Its process: gpucheck s1, gpucheck s2, then the timing runs of lines 1
    and 2 at 524,288 (A100); gpucheck s1, then the timing run of line 1 (L4, the answer of 2026-12-22).
  - timing: 60 steps, seed 1, val_grid ends with subset 8, no checkpoint, timing true; 524,288 for lines 1 and 2, and
    65,536 for lines 1, 2 and 3 (one process).
  - detprobe: line 3, 65,536, seed 1, 3 steps, ends, no checkpoint, --deterministic.
  - resume: line 3, 65,536, seed 1, 200 steps, grid, ckpt_grid 4 with --resume-every ckpt; u1, u2 and r in one
    process (r stopped by todo1_resume_entry.py after step 109), then r again from the mirror's resume state;
    --deterministic when detprobe ended complete.
  - mbfit: line 3, 524,288 on the L4, seed 1, 5 steps, ends, no checkpoint; training microbatch 64, 32, 16, each in a
    process of its own, stopping at the first that fits.
  - the training microbatch is 64 on the A100 and mbfit's result on the L4 (gpucheck_l4 and timing_l4).
"""
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

GROUP = "exp07-todo1"
EXPERIMENT = "exp07"
PREFIX = GROUP + "-"
LR_REF = 0.018
AUX_MULT = 1.0
WARMUP_STEPS = 0
EWA_TAUS = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]  # design A v3 sec. 2
EWA_RADIUS = ["restore"]  # todo1.md revision 2 (4)
VAL_SUBSET_M = 8
VAL_MBS = 64  # todo1.md revision 2 (4): the val microbatch on every GPU
A100_MBS = 64
MBFIT_SIZES = (64, 32, 16)
LINES = {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}  # design A v3 sec. 1
ROLES = ("gpucheck", "timing", "resume", "mbfit", "detprobe")
RECORD_ROLES = ("setup", "ns5gpu", "momtest", "esttime", "drivecheck")
GPU_KINDS = ("a100", "l4")
B_BIG, B_SMALL = 524288, 65536
GPUCHECK_STEPS, TIMING_STEPS, DETPROBE_STEPS, RESUME_STEPS, MBFIT_STEPS = 200, 60, 3, 200, 5
DUMP_STEP = 109  # todo1.md "何をするか" 1: the step after the first checkpoint from step 100 on (108)
KILL_AFTER_STEP, KILL_STATE_STEP = 109, 108  # todo1.md test 3 (revision 2)
FULL_VAL_STEPS = (100, 108, 120, 140, 153, 160, 180, 200)  # subset_m 1 raw; 108 and 153: the answer of 2026-12-22
DELTA_STEPS = (108, 153)  # 決めること 3: the coarse grid's last interval at 524,288 (56,568,542 -> 80,000,000 tokens)
GPU_POINTS = (100, 120, 140, 160, 180, 200)  # 決めること 1 and 2
UNITS_CAP = 30

ITEMS = ("gpucheck_a100", "timing65k", "detprobe", "resume1", "resume2", "mbfit", "gpucheck_l4", "timing_l4")
ITEM_GPU = dict(gpucheck_a100="a100", timing65k="a100", detprobe="a100", resume1="a100", resume2="a100",
                mbfit="l4", gpucheck_l4="l4", timing_l4="l4")
# todo1.md "費用と上限": the rows' values (a range: its upper value; the L4 row 4.8 as one, the answer of 2026-12-22)
# and the items whose completion ends the row's estimate. Row 4 is part 4's (momtest, esttime) with ns5gpu's real part.
COST_ROWS = (
    ("0 準備", 1.8, ("setup_a100", "ns5gpu_random"), 10),
    ("1 gpucheck 2本と、524,288の時間のrun 2本", 5.8, ("gpucheck_a100",), 32),
    ("2 65,536の時間のrun 3本", 0.7, ("timing65k",), 4),
    ("3 中断と再開とdetprobe", 3.6, ("detprobe", "resume1", "resume2"), 20),
    ("4 推定のテストと時間", 1.8, ("ns5gpu_real", "momtest", "esttime_p8", "esttime_p32"), 10),
    ("5 L4のセッション", 4.8, ("setup_l4", "drivecheck", "mbfit", "gpucheck_l4", "timing_l4"), 57),
)  # (row, units, items, minutes)
# todo1.md "費用と上限": the order in which items are dropped, by a person only (start --drop), the head first
DROP_ORDER = ("timing_l4", "timing65k_line2", "gpucheck_l4")
# todo1.md "止める規則とやり直し" and the answer of 2026-12-22: any of these stops stage 1 for a talk; mbfit's oom is a
# result (the size does not fit) and detprobe's exception too (todo1.md revision 2)
ASK_STATUSES = ("data_exhausted", "oom", "nonfinite", "exception", "tool_error", "stopped_by_user")
KILLED = "killed_for_test3"  # r after resume1: stopped on purpose (todo1.md test 3)


def mu4(mu):
    return f"{round(mu * 1000):04d}"


def line_of(polar, mu):
    for k, v in LINES.items():
        if v == (polar, float(mu)):
            return k
    raise ValueError(f"({polar}, {mu}) is no line of Figure A")


def unit_name(role, line, batch, seed, gpu, tag=None):
    """The run id without its attempt (todo1.md "記録"): exp07-todo1-<role>_<polar>_mu<4d>_b<B>_s<seed>_<gpu>[_<tag>]."""
    polar, mu = LINES[line]
    return f"{PREFIX}{role}_{polar}_mu{mu4(mu)}_b{batch}_s{seed}_{gpu}" + (f"_{tag}" if tag else "")


def run_id(unit, attempt):
    return f"{unit}_a{attempt}"


def parse_run_id(rid):
    """(unit, attempt) of a TODO1 run id, or None."""
    if not rid.startswith(PREFIX) or "_a" not in rid:
        return None
    unit, _, att = rid.rpartition("_a")
    if not att.isdigit() or att.startswith("0"):
        return None
    return unit, int(att)


def role_of(name):
    """The role of a TODO1 unit, run id or record id (the word after exp07-todo1-)."""
    return name[len(PREFIX):].split("_", 1)[0] if name.startswith(PREFIX) else None


def gpu_of(rid):
    """The GPU kind of a training run's unit or run id (role_polar_mu_b_s_<gpu>...), or None."""
    parts = rid[len(PREFIX):].split("_") if rid.startswith(PREFIX) else []
    return parts[5] if len(parts) > 5 and role_of(rid) in ROLES else None


def method(polar, mu):
    """todo1.md "記録": the ledger's method."""
    return f"muonh_l8_d384_{polar}_mu{mu4(mu)}"


def coarse_steps(batch, max_steps, every=4):
    """The checkpoint steps of ckpt_grid every (train_exp07.grid_steps: ceil(T_k / B) for k a multiple of every, T_k
    = round(5e6 x 2^(k/8)), and the last step), for the tests and the records."""
    out, k = [], 0
    while True:
        s = -(-round(5_000_000 * 2 ** (k / 8)) // batch)
        if s >= max_steps:
            break
        if s not in out:
            out.append(s)
        k += every
    return out + [max_steps]


def run_keys(unit, *, line, batch, seed, mbs, max_steps, data_dir, reserved_files, val_grid, ckpt_grid=None,
             timing=False, dump_step=None, extra_val=()):
    """The keys of one run (without run_id); every value the tool's, none from the command line."""
    polar, mu = LINES[line]
    run = dict(polar=polar, mu=mu, batch_tokens=batch, lr_ref=LR_REF, aux_mult=AUX_MULT, warmup_steps=WARMUP_STEPS,
               seed=seed, microbatch_seqs=mbs, max_steps=max_steps, data_dir=str(data_dir),
               reserved_files=str(reserved_files), ewa_taus=list(EWA_TAUS), ewa_radius=list(EWA_RADIUS),
               val_subset_m=VAL_SUBSET_M, val_microbatch_seqs=VAL_MBS, val_grid=val_grid, target_loss=None,
               fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=ckpt_grid,
               timing=timing, dump_step=dump_step, extra_val=[dict(e) for e in extra_val])
    return dict(unit=unit, run=run)


def gpucheck_extra():
    """todo1.md "何をするか" 1 (b) and the answer of 2026-12-22: raw on the whole val at 100 to 180 (and 108, 153), every
    version on subsets 1, 2 and 4 at step 200 (subset 8 is the grid's own row)."""
    out = [dict(step=s, subset_m=1, versions=["raw"]) for s in FULL_VAL_STEPS if s != GPUCHECK_STEPS]
    out += [dict(step=GPUCHECK_STEPS, subset_m=m, versions="all") for m in (1, 2, 4)]
    return out


def gpucheck_unit(gpu, seed, mbs, data_dir, reserved):
    unit = unit_name("gpucheck", 3, B_BIG, seed, gpu)
    dump = DUMP_STEP if (gpu == "a100" and seed == 1) else None
    return run_keys(unit, line=3, batch=B_BIG, seed=seed, mbs=mbs, max_steps=GPUCHECK_STEPS, data_dir=data_dir,
                    reserved_files=reserved, val_grid="grid", ckpt_grid=4, dump_step=dump, extra_val=gpucheck_extra())


def timing_unit(gpu, line, batch, mbs, data_dir, reserved):
    unit = unit_name("timing", line, batch, 1, gpu)
    return run_keys(unit, line=line, batch=batch, seed=1, mbs=mbs, max_steps=TIMING_STEPS, data_dir=data_dir,
                    reserved_files=reserved, val_grid="ends", timing=True)


def resume_unit(tag, data_dir, reserved):
    unit = unit_name("resume", 3, B_SMALL, 1, "a100", tag)
    return run_keys(unit, line=3, batch=B_SMALL, seed=1, mbs=A100_MBS, max_steps=RESUME_STEPS, data_dir=data_dir,
                    reserved_files=reserved, val_grid="grid", ckpt_grid=4)


def detprobe_unit(data_dir, reserved):
    unit = unit_name("detprobe", 3, B_SMALL, 1, "a100")
    return run_keys(unit, line=3, batch=B_SMALL, seed=1, mbs=A100_MBS, max_steps=DETPROBE_STEPS, data_dir=data_dir,
                    reserved_files=reserved, val_grid="ends")


def mbfit_unit(mbs, data_dir, reserved):
    unit = unit_name("mbfit", 3, B_BIG, 1, "l4", f"m{mbs}")
    return run_keys(unit, line=3, batch=B_BIG, seed=1, mbs=mbs, max_steps=MBFIT_STEPS, data_dir=data_dir,
                    reserved_files=reserved, val_grid="ends")


def item_processes(item, *, data_dir, reserved, l4_mbs=None, dropped=(), deterministic=False):
    """The item's processes as [dict(units=[...], resume_every, deterministic, entry)], before the units already done
    are taken out. mbfit is three processes, one per size, run in turn until one fits. l4_mbs: mbfit's result."""
    d, r = data_dir, reserved

    def proc(units, resume_every="none", det=False, entry="train"):
        return dict(units=units, resume_every=resume_every, deterministic=det, entry=entry)
    if item == "gpucheck_a100":
        return [proc([gpucheck_unit("a100", 1, A100_MBS, d, r), gpucheck_unit("a100", 2, A100_MBS, d, r),
                      timing_unit("a100", 1, B_BIG, A100_MBS, d, r), timing_unit("a100", 2, B_BIG, A100_MBS, d, r)],
                     "ckpt")]
    if item == "timing65k":
        lines = [1, 3] if "timing65k_line2" in dropped else [1, 2, 3]
        return [proc([timing_unit("a100", k, B_SMALL, A100_MBS, d, r) for k in lines])]
    if item == "detprobe":
        return [proc([detprobe_unit(d, r)], det=True)]
    if item == "resume1":
        return [proc([resume_unit(t, d, r) for t in ("u1", "u2", "r")], "ckpt", deterministic, "resume1")]
    if item == "resume2":
        return [proc([resume_unit("r", d, r)], "ckpt", deterministic, "resume2")]
    if item == "mbfit":
        return [proc([mbfit_unit(m, d, r)]) for m in MBFIT_SIZES]
    if l4_mbs is None:
        raise ValueError(f"{item} needs mbfit's training microbatch")
    if item == "gpucheck_l4":
        units = [gpucheck_unit("l4", 1, l4_mbs, d, r)]
        if "timing_l4" not in dropped:
            units.append(timing_unit("l4", 1, B_BIG, l4_mbs, d, r))
        return [proc(units, "ckpt")]
    if item == "timing_l4":
        return [proc([timing_unit("l4", 1, B_BIG, l4_mbs, d, r)])]
    raise ValueError(f"unknown item {item!r} (one of {', '.join(ITEMS)})")


def item_units(item):
    """The units an item is complete with (not those of another item run in its process)."""
    if item == "gpucheck_a100":
        return [unit_name("gpucheck", 3, B_BIG, s, "a100") for s in (1, 2)] + [
            unit_name("timing", k, B_BIG, 1, "a100") for k in (1, 2)]
    if item == "timing65k":
        return [unit_name("timing", k, B_SMALL, 1, "a100") for k in (1, 2, 3)]
    if item == "detprobe":
        return [unit_name("detprobe", 3, B_SMALL, 1, "a100")]
    if item in ("resume1", "resume2"):
        return [unit_name("resume", 3, B_SMALL, 1, "a100", t) for t in ("u1", "u2", "r")]
    if item == "mbfit":
        return [unit_name("mbfit", 3, B_BIG, 1, "l4", f"m{m}") for m in MBFIT_SIZES]
    if item == "gpucheck_l4":
        return [unit_name("gpucheck", 3, B_BIG, 1, "l4")]
    if item == "timing_l4":
        return [unit_name("timing", 1, B_BIG, 1, "l4")]
    raise ValueError(f"unknown item {item!r}")


def drop_unit(name):
    """The unit a drop takes out (todo1.md's drop order)."""
    return dict(timing_l4=unit_name("timing", 1, B_BIG, 1, "l4"),
                timing65k_line2=unit_name("timing", 2, B_SMALL, 1, "a100"),
                gpucheck_l4=unit_name("gpucheck", 3, B_BIG, 1, "l4"))[name]


def check_drop(name, dropped, done_units):
    """The answer of 2026-12-22: only the head of the drop order among the items not dropped, and only before it ran.
    Returns the reason it is refused, or None."""
    if name not in DROP_ORDER:
        return f"{name!r} is not in todo1.md's drop order {DROP_ORDER}"
    head = next((x for x in DROP_ORDER if x not in dropped), None)
    if name in dropped:
        return f"{name} was dropped already"
    if name != head:
        return f"only the head of the drop order may be dropped now: {head} (order {' -> '.join(DROP_ORDER)})"
    if drop_unit(name) in done_units:
        return f"{name} has run already ({drop_unit(name)}); a drop takes out only an item not run"
    return None


def pending_rows(done_items):
    """[(row, value)] of todo1.md's cost rows not finished: a row stays whole until every item of it is done (an item
    dropped counts as done; its value is never taken off, the answer of 2026-12-22)."""
    return [(name, value) for name, value, items, _ in COST_ROWS if not all(i in done_items for i in items)]


def row_minutes(item):
    """The minutes of the cost row an item is in (the ledger's estimated_gpu_hours is that row's, for its process)."""
    return next(m for _, _, items, m in COST_ROWS if item in items)


def cost_sum(used, done_items):
    """(used + the rows not finished, those rows), in Decimal: used is a Decimal (session units are typed decimals)."""
    from decimal import Decimal
    rows = pending_rows(done_items)
    return used + sum((Decimal(repr(v)) for _, v in rows), Decimal(0)), rows


def ma5_violation(losses):
    """todo1.md 決めること 4 up to revision 4 (kept as the reference: warmup_violation at 524,288 gives the same):
    step 1 to 50's training loss as a 5-step moving average (from step 5 on); the first step whose average is 0.1 or
    more above the least average before it, as (step, average, least) with Decimals, or None. losses: {step: loss}."""
    from decimal import Decimal
    least = None
    for t in range(5, 51):
        window = [losses.get(s) for s in range(t - 4, t + 1)]
        if any(x is None for x in window):
            continue
        avg = sum((Decimal(repr(float(x))) for x in window), Decimal(0)) / 5
        if least is not None and avg - least >= Decimal("0.1"):
            return t, avg, least
        least = avg if least is None else min(least, avg)
    return None


# todo1.md 決めること 4, revision 5: the warmup check's mean and range in tokens, those of 524,288 up to revision 4
WARMUP_WINDOW_TOKENS = 2_621_440  # 524,288 x 5 steps
WARMUP_RANGE_TOKENS = 26_214_400  # 524,288 x 50 steps
RUN_ID_BATCH = re.compile(r"_b([0-9]+)_")


def _common():
    """exp07_common under the alias todo1_common gives it, so that its ToolError is the tools' (C.ToolError)."""
    if "exp07_common" in sys.modules:
        return sys.modules["exp07_common"]
    spec = importlib.util.spec_from_file_location("exp07_common", Path(__file__).resolve().parent / "exp07_common.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp07_common"] = mod
    spec.loader.exec_module(mod)
    return mod


def warmup_window(batch_tokens):
    """(w, T) of todo1.md 決めること 4 (revision 5) for a run of batch B: the mean over w = 2,621,440 / B steps, seen up
    to step T = 26,214,400 / B (5 and 50 at 524,288, 40 and 400 at 65,536). A batch that divides either token count
    unevenly is a ToolError (stage 1's batches are 65,536 and 524,288)."""
    if (not isinstance(batch_tokens, int) or isinstance(batch_tokens, bool) or batch_tokens <= 0
            or WARMUP_WINDOW_TOKENS % batch_tokens or WARMUP_RANGE_TOKENS % batch_tokens):
        raise _common().ToolError(f"the warmup check needs a batch that divides {WARMUP_WINDOW_TOKENS:,} and "
                                  f"{WARMUP_RANGE_TOKENS:,} tokens, not {batch_tokens!r}")
    return WARMUP_WINDOW_TOKENS // batch_tokens, WARMUP_RANGE_TOKENS // batch_tokens


def warmup_violation(losses, batch_tokens):
    """todo1.md 決めること 4 (revision 5): the training loss's moving average over 2,621,440 tokens (w steps) from step
    w to step T (warmup_window; a run shorter than T is seen to its last step, one shorter than w not at all); the
    first step t whose average of steps t - w + 1 to t is 0.1 or more above the least average before it, as (t,
    average, least) with Decimals, or None. A window with a step missing is skipped. losses: {step: loss}. At 524,288
    it is ma5_violation for every input."""
    from decimal import Decimal
    w, last = warmup_window(batch_tokens)
    least = None
    for t in range(w, last + 1):
        window = [losses.get(s) for s in range(t - w + 1, t + 1)]
        if any(x is None for x in window):
            continue
        avg = sum((Decimal(repr(float(x))) for x in window), Decimal(0)) / w
        if least is not None and avg - least >= Decimal("0.1"):
            return t, avg, least
        least = avg if least is None else min(least, avg)
    return None


def run_batch(drive, rid):
    """The batch of a run for the warmup check: the run id's _b<tokens>_ (todo1.md "記録"), and, when the run's Drive
    folder has config.json, its run.batch_tokens, which must be the same; any other case is a ToolError (neither is
    taken over the other)."""
    found = RUN_ID_BATCH.findall(rid)
    if len(found) != 1 or found[0].startswith("0"):
        raise _common().ToolError(f"{rid}: the run id has no single _b<tokens>_ to read the batch from")
    batch = int(found[0])
    cfg = Path(drive) / rid / "config.json"
    if cfg.exists():
        try:
            got = json.loads(cfg.read_text())["run"]["batch_tokens"]
        except (ValueError, KeyError, TypeError) as e:
            raise _common().ToolError(f"{rid}: run.batch_tokens of {cfg} cannot be read ({type(e).__name__}: {e}); "
                                      f"the run id's batch is {batch}") from e
        if not isinstance(got, int) or isinstance(got, bool) or got != batch:
            raise _common().ToolError(f"{rid}: the run id's batch is {batch}, config.json's run.batch_tokens is "
                                      f"{got!r}")
    return batch


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
