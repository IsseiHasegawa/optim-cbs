"""exp07 part 3a (sec. 2.2 and 2.3 of the part 3 request, 2026-12-22): the runs of one group (a line x a batch) of
Figure A, decided one at a time from the group's records and run in one process by train_exp07.main's next_run.
Part 14a (the request of 2026-12-25, sec. 4; todo/todo4.md "本番の道具" 1) changes the rules marked so below.

    torchrun --standalone --nproc_per_node=1 exp07_group.py --group <group.json> --out-dir <dir> --mirror-dir <dir>
        --on-nonfinite stop_process|next_run --state-every-minutes M --inputs <inputs.json> [--no-compile]

group.json (every key without a default; a missing or unknown key stops the tool): GROUP_KEYS, and line3_groups for
the groups of lines 1 and 2 only (the answer of 2026-12-22). run_template holds the run keys the planner does not set
(TEMPLATE_KEYS, any of train_exp07's optional keys and, part 14a, polar_impl; never a planner's key such as
common_step). run_id_format names all 8 fields of FORMAT_FIELDS (part 14a).

The inputs file (part 14a), a process's own values, which group.json cannot hold since its bytes never change: a JSON
object of exactly drive_usage_bytes (an integer >= 0: storageQuota.usage read at the group's start), drive_read_at (a
non-empty string) and first_check (null, or {"S_ref": a positive finite number, "source": an object}). Anything else
is refused. The process_start row records it, its SHA-256 and --state-every-minutes.

Points: lr_points are points 1 to 8 (ascending, adjacent ratio sqrt(2) to a relative 1e-9); the outer points 0 and
-1 (small side) and 9 and 10 (large side) are a further sqrt(2) each. A run's S is the minimum over its stop versions
of train_exp07.crossing_steps on its val.jsonl, +inf when it does not reach the target. Part 14a (todo4.md "解析の規則"
3): a run that ends nonfinite has its S read from val.jsonl as a complete run's; when a stop version went below the
target first, that S and version hold and the run is marked after_target_nonfinite, else its S is +inf.

Rules (sec. 2.2): 1. "all" runs 4, 5, 3, 6, 2, 7, 1, 8. 2. "adaptive" runs 4 and 5, then the unrun neighbours in 1-8 of
the best point (least S, ties to the smaller LR), the smaller side first, until both neighbours are run. 3. adaptive
with 4 and 5 both +inf: ask. 4. Edges (both rules, when 1 or 2 is done): a best point at 1 or 8 adds 0 then -1 (or 9
then 10), one at a time; -1 or 10 still best is marked edge. 5. all with every point +inf: unreached. 6. The seed-1 LR
point runs get max_steps = min(floor(token_cap/B), ceil(1.5 S_min)), S_min over this group's finished seed-1 LR point
runs (the cap alone when none reached). 7. The selected point and version: least S, ties to the smaller LR, then the
version first in select_versions. 8. Seed 2 at the selected LR, stopping on the selected version only, max_steps
floor(token_cap/B); part 14a: with seed2_common_tokens, the same max_steps with common_step ceil(common/B) (train_exp07
part 14a (x), todo3.md rule X), stop_at_target false and fine_from_start true. 9. after_selection: then one run per
multiplier at the selected LR, aux_mult = run_template's aux_mult x the multiplier (the answer of 2026-12-22); part
14a (todo4.md 承認の表 14): seed 2, stopping on the selected version only at the target, the 1.5x rule when
cap_after_selection, no common_step. 10. The seed-1 LR point runs stop on select_versions. 11. The stopping check
(part 14a: exp07_group_rules.adaptive_matches, the point the adaptive rule selects within 1.03 times the least S of
all the group's points): lines 1 and 2 name line 3's four groups in line3_groups; their point_rule must be the result
(adaptive if true, all if false), and the tool refuses otherwise (the answer of 2026-12-22). 12. The plan comes from
the group's records only.

Part 14a's rules:
  First check (todo4.md "順番" 1): with first_check in the inputs, once the last attempts of points 4 and 5 have
  finished, exp07_group_rules.first_check(R, S_ref); not passed is ask. Its record goes into the later decision and
  stop rows, and a first_check row is written the first time a process computes it.
  Drive estimate (todo4.md 止める条件 5): before each run of the process (a first resumed run included), drive_usage_bytes
  plus the size of every row of the local mirror_log.jsonl of each run this process ran; DRIVE_LIMIT_BYTES or more
  starts nothing (a drive_stop row, ask, kept at the process's end). Every decision row has the estimate.
  Resume (todo4.md 止める条件 2): an interrupted run with on_interrupted resume goes on from its usable slot of the
  larger step (train_exp07.select_slot on <mirror>/<run_id>/resume, then --resume-from-slots); with no usable slot, a
  resume_refused row and the next attempt from the start. Commit 32: a run whose config.json is not on the mirror (the
  VM was lost before the run's first copy there) has no state there either, since its records go to the mirror before
  its first state, so it is refused the same way, by a resume_refused row with slots null and its reason.
  S_2 missing: after seed 2 and every after_selection run have finished, a seed 2 whose S is +inf while
  after_selection is not empty is ask (todo4.md "runの組み立て": the 5% rule cannot be compared).
  Result: state.json (done, ask, unreached) and the stop rows carry result (the finished points, the selected point,
  seed 2, the after_selection runs and the first check; strict JSON).

Ckpt grid: 8 for the LR point and after_selection runs, 4 for seed 2 (Figure A v3 sec. 5).

Records in <mirror>/groups/<group_id>/ (the fine format is this file's): group.json (the input, byte for byte),
plan.jsonl (a row per event: process_start, line3_check, classified, first_check, run, resume, resume_refused,
drive_stop, stop, refused, process_end; a run row has the point table, the reason and the 1.5x rule's numbers with
S_min and its run_id; part 14b (F3): every process that wrote process_start ends with exactly one process_end row, its
last, of kind, process, at, exit_code, ended_by, stopped, error and, when the state could not be written, state_error,
where ended_by is refused (after the refused row, exit code 2), stop (the first plan is a stop, 0), drive_stop (the
Drive estimate before a resume, after the drive_stop row, 0), trained (train_exp07.main was started) or exception (any
other exception, its traceback in error, exit code tool_error); a refusal before process_start, such as another
group.json or bad arguments, writes neither, and a process_end row that cannot be written ends the process with that
exception), state.json (running, done, ask or unreached, the reason, the marks, the selected point, the
first run's GPU and the result), process_<UTC>.runs.json (the --runs file of a process). A run that has config.json
and no end.json on the mirror is closed by exp04 TODO3's rule from its supervisor's <run_id>/supervisor/ledger.json
(exp07_common.classify_ledger), once; interrupted runs follow on_interrupted (restart: the next attempt from the
start; resume: the same run_id from its slots, above). A run that ended oom, exception, tool_error, data_exhausted or
stopped_by_user (or with any end but complete, nonfinite or interrupted) stops the group for a talk (ask).

The rules of points as pure functions (INF, ALL_ORDER, best_point, sweep, adaptive_walk, adaptive_matches and
first_check) are in exp07_group_rules.py (part 14a) and are this module's names too.
"""
import argparse
import importlib.util
import json
import math
import string
import sys
import traceback
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _sibling(name, alias):
    """A module of this folder, loaded by its path under a name used nowhere else in the repo (exp04 has modules of
    the same plain names, such as todo1_run)."""
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _sibling("train_exp07", "exp07_train")
C = _sibling("exp07_common", "exp07_common")
RU = _sibling("exp07_group_rules", "exp07_group_rules")  # part 14a: the rules of points, standard library only
INF, ALL_ORDER = RU.INF, RU.ALL_ORDER
best_point, sweep, adaptive_walk, adaptive_matches = RU.best_point, RU.sweep, RU.adaptive_walk, RU.adaptive_matches

GROUP_KEYS = ("group_id", "polar", "mu", "batch_tokens", "microbatch_seqs", "gpu_kind", "lr_points", "point_rule",
              "select_versions", "token_cap", "seed1", "seed2", "seed2_common_tokens", "after_selection",
              "cap_after_selection", "on_interrupted", "run_template", "run_id_format")
PLANNER_KEYS = ("run_id", "polar", "mu", "batch_tokens", "microbatch_seqs", "lr_ref", "seed", "max_steps",
                "stop_versions", "stop_at_target", "fine_from_start", "ckpt_grid", "common_step")
TEMPLATE_KEYS = tuple(k for k in T.RUN_KEYS if k not in PLANNER_KEYS)
TEMPLATE_IF_GIVEN = ("polar_impl",)  # part 14a: line 1's polar method (train_exp07 refuses it on lines 2 and 3)
LINES = {("svd", 0.0): 1, ("ns5", 0.0): 2, ("ns5", 0.95): 3}  # Figure A v3 sec. 1
LINE3_BATCHES = (65536, 131072, 262144, 524288)
FORMAT_FIELDS = ("polar", "mu4", "lr", "batch", "seed", "gpu", "aux", "attempt")
FORMAT_NEEDED = FORMAT_FIELDS  # part 14a (todo4.md "本番の道具" 1 (g)): every field, so a run_id names its batch
FINISHED = ("complete", "nonfinite")
DRIVE_LIMIT_BYTES = 350 * 10**9  # todo4.md 止める条件 5: usage at or above it starts nothing
INPUT_KEYS = ("drive_usage_bytes", "drive_read_at", "first_check")  # part 14a: the inputs file


# ----------------------------------------------------------------------------- group.json

def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num4(x):
    """A number in a run_id: 4 significant digits rounded half up, trailing zeros kept, p for the point (0.018 ->
    0p01800, 1 -> 1p000). The spelling of exp04's LR_ref (todo5_common.lr4 and lr_text,
    experiments/exp04_small_scale_colab/todo5_common.py sha256
    9b6bc83d10aa767fc3cfc8893248f301f0a6e8d69dc04450bb7bcea58a954402); a float is read by its repr."""
    d = Decimal(repr(float(x)))
    if not d.is_finite() or d <= 0:
        raise ValueError(f"{x!r} is not a positive number")
    exp = d.adjusted() - 3
    r = d.quantize(Decimal(1).scaleb(exp), rounding=ROUND_HALF_UP)
    if r.adjusted() != d.adjusted():  # 0.099995 -> 0.10000: one digit too many after the carry
        r = r.quantize(Decimal(1).scaleb(exp + 1), rounding=ROUND_HALF_UP)
    if r >= 1000:
        raise ValueError(f"{x!r} is 1000 or more: it has no spelling in a run_id")
    return format(r, "f").replace(".", "p")


def mu4(mu):
    """beta x 1000 in 4 digits (0.95 -> 0950), as todo1.md's run_ids."""
    m = round(mu * 1000)
    if abs(mu * 1000 - m) > 1e-9:
        raise ValueError(f"mu {mu!r} x 1000 is not an integer")
    return f"{m:04d}"


def load_group(path, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    """Reads and checks group.json. Returns (group, the file's bytes)."""
    raw = Path(path).read_bytes()
    return check_group(json.loads(raw), seq_len, val_class_seqs), raw


def check_group(g, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    if not isinstance(g, dict):
        raise ValueError("group.json must be a JSON object")
    missing = [k for k in GROUP_KEYS if k not in g]
    if missing:
        raise ValueError(f"group.json: missing {missing} (no default)")
    line = LINES.get((g["polar"], float(g["mu"]) if _is_number(g["mu"]) else None))
    if line is None:
        raise ValueError(f"group.json: polar {g['polar']!r} and mu {g['mu']!r} are not a line of Figure A "
                         f"({sorted(LINES)})")
    allowed = set(GROUP_KEYS) | ({"line3_groups"} if line in (1, 2) else set())
    unknown = sorted(set(g) - allowed)
    if unknown:
        raise ValueError(f"group.json: unknown keys {unknown}" + (" (line3_groups is for lines 1 and 2 only)"
                                                                  if "line3_groups" in unknown else ""))
    if line in (1, 2) and "line3_groups" not in g:
        raise ValueError("group.json: missing ['line3_groups'] (no default; lines 1 and 2 name line 3's four groups)")

    def bad(key, why):
        raise ValueError(f"group.json: {key} {g[key]!r} {why}")
    gid = g["group_id"]
    if not (isinstance(gid, str) and gid and gid[0].isalnum() and all(ch.isalnum() or ch in "._-" for ch in gid)):
        bad("group_id", "must be letters, digits, '.', '_' or '-'")
    for key in ("batch_tokens", "microbatch_seqs", "token_cap", "seed1", "seed2"):
        if not (_is_int(g[key]) and g[key] >= 1):
            bad(key, "is not an integer >= 1")
    if g["seed1"] == g["seed2"]:
        bad("seed2", "is seed1")
    if g["gpu_kind"] not in C.GPU_KINDS:
        bad("gpu_kind", f"is not one of {list(C.GPU_KINDS)}")
    lr = g["lr_points"]
    if not (isinstance(lr, list) and len(lr) == 8 and all(_is_number(x) and x > 0 for x in lr)):
        bad("lr_points", "is not a list of 8 positive numbers")
    for a, b in zip(lr, lr[1:]):
        if not abs((b / a) / math.sqrt(2) - 1) <= 1e-9:
            bad("lr_points", f"has the adjacent ratio {b / a!r} ({a} to {b}), not sqrt(2) to a relative 1e-9")
    if g["point_rule"] not in ("all", "adaptive"):
        bad("point_rule", "is not all or adaptive")
    if line == 3 and g["point_rule"] != "all":
        bad("point_rule", "is not all, which line 3 runs (Figure A v3: line 3 runs all 8 points)")
    if g["seed2_common_tokens"] is not None:
        if not (_is_int(g["seed2_common_tokens"]) and g["seed2_common_tokens"] >= 1):
            bad("seed2_common_tokens", "is not null or an integer >= 1")
        if math.ceil(g["seed2_common_tokens"] / g["batch_tokens"]) * g["batch_tokens"] > g["token_cap"]:
            bad("seed2_common_tokens", f"needs more than token_cap {g['token_cap']} tokens")
    after = g["after_selection"]
    if not (isinstance(after, list) and all(_is_number(m) and m > 0 for m in after) and len(set(after)) == len(after)):
        bad("after_selection", "is not a list of distinct positive numbers")
    if not isinstance(g["cap_after_selection"], bool):
        bad("cap_after_selection", "is not true or false")
    if g["on_interrupted"] not in ("restart", "resume"):
        bad("on_interrupted", "is not restart or resume")
    if line in (1, 2):
        l3 = g["line3_groups"]
        if not (isinstance(l3, list) and len(l3) == 4 and all(isinstance(x, str) and x for x in l3)
                and len(set(l3)) == 4):
            bad("line3_groups", "is not a list of 4 distinct group_ids")
    tpl = g["run_template"]
    if not isinstance(tpl, dict):
        bad("run_template", "is not an object")
    t_missing = [k for k in TEMPLATE_KEYS if k not in tpl]
    t_unknown = sorted(set(tpl) - set(TEMPLATE_KEYS) - set(T.RUN_OPTIONAL) - set(TEMPLATE_IF_GIVEN))
    if t_missing or t_unknown:
        planner = [k for k in t_unknown if k in PLANNER_KEYS]  # common_step among them (part 14a)
        raise ValueError(f"group.json: run_template must hold {list(TEMPLATE_KEYS)} (and may hold "
                         f"{list(T.RUN_OPTIONAL) + list(TEMPLATE_IF_GIVEN)}): missing {t_missing}, not the "
                         f"template's {t_unknown}" + (f" ({planner}: the planner sets them)" if planner else ""))
    fmt = g["run_id_format"]
    if not isinstance(fmt, str):
        bad("run_id_format", "is not a string")
    try:
        fields = [f for _, f, spec, conv in string.Formatter().parse(fmt) if f is not None]
    except ValueError as e:
        raise ValueError(f"group.json: run_id_format {fmt!r}: {e}")
    if any(f not in FORMAT_FIELDS for f in fields) or any(
            spec or conv for _, f, spec, conv in string.Formatter().parse(fmt) if f is not None):
        bad("run_id_format", f"has a field that is not one of {{{', '.join(FORMAT_FIELDS)}}} (without a format spec)")
    if [f for f in FORMAT_NEEDED if f not in fields]:
        bad("run_id_format", f"lacks {[f for f in FORMAT_NEEDED if f not in fields]}: a run_id names all of "
            f"{list(FORMAT_NEEDED)}")
    g = dict(g, mu=float(g["mu"]), lr_points=[float(x) for x in lr], after_selection=[float(m) for m in after])
    sv = g["select_versions"]
    if not (isinstance(sv, list) and sv and all(isinstance(v, str) for v in sv)):
        bad("select_versions", "is not a non-empty list of version names")
    # the template's own checks first, with no stop versions, so a wrong select_versions is named as such
    probe = T.validate_run(dict(make_run(g, "point", 4, attempt=1, max_steps=1), stop_versions=None,
                                stop_at_target=False), seq_len, val_class_seqs)
    versions = T.version_names(probe["ewa_taus"], probe["ewa_radius"])
    if not (all(v in versions for v in sv) and len(set(sv)) == len(sv)):
        bad("select_versions", f"is not a list of distinct versions of {versions}")
    if probe["target_loss"] is None:
        raise ValueError("group.json: run_template's target_loss is null; a group's runs need a target")
    # every run the group can make must pass train_exp07's checks with the keys it would have (part 14a): the outer
    # points, seed 2 (with its common_step) and the multipliers, at the token cap's steps and with every version
    cap_steps = g["token_cap"] // g["batch_tokens"]
    for p in (-1, 4, 10):
        T.validate_run(make_run(g, "point", p, attempt=1, max_steps=cap_steps), seq_len, val_class_seqs)
    for v in sv:
        T.validate_run(make_run(g, "seed2", 4, attempt=1, max_steps=cap_steps, version=v,
                                common_step=seed2_common_step(g)), seq_len, val_class_seqs)
        for i in range(len(g["after_selection"])):
            T.validate_run(make_run(g, "after", 4, attempt=1, max_steps=cap_steps, index=i, version=v), seq_len,
                           val_class_seqs)
    return g


def seed2_common_step(g):
    """Rule 8 (part 14a): seed 2's common_step, the step of the common tokens, ceil(seed2_common_tokens / B); None
    without them."""
    common = g["seed2_common_tokens"]
    return None if common is None else math.ceil(common / g["batch_tokens"])


def line_of(g):
    return LINES[(g["polar"], float(g["mu"]))]


def point_lr(g, p):
    """LR_ref of point p: lr_points for 1 to 8; 0 and -1 a further sqrt(2) each below point 1, 9 and 10 above 8."""
    lr = g["lr_points"]
    if 1 <= p <= 8:
        return lr[p - 1]
    if p in (0, -1):
        return lr[0] * 2 ** ((p - 1) / 2)
    if p in (9, 10):
        return lr[7] * 2 ** ((p - 8) / 2)
    raise ValueError(f"no point {p}")


def run_id(g, *, lr, seed, aux, attempt):
    return g["run_id_format"].format(polar=g["polar"], mu4=mu4(g["mu"]), lr=num4(lr), batch=g["batch_tokens"],
                                     seed=seed, gpu=g["gpu_kind"], aux=num4(aux), attempt=attempt)


def make_run(g, role, point, *, attempt, max_steps, version=None, index=None, common_step=None):
    """The run of a role ("point", "seed2", "after") at a point: run_template and the planner's keys. Part 14a: seed 2
    with common_step (rule 8, rule X) runs to it without stopping at the target and on the fine grid from the start;
    an after_selection run is seed 2's, stopping at the target on the selected version (rule 9)."""
    tpl = g["run_template"]
    lr = point_lr(g, point)
    if role == "point":
        seed, aux, stop, at_target, fine, grid = g["seed1"], tpl["aux_mult"], list(g["select_versions"]), True, \
            False, 8
    elif role == "seed2":
        common = common_step is not None
        seed, aux, stop, at_target, fine, grid = g["seed2"], tpl["aux_mult"], [version], not common, common, 4
    elif role == "after":
        seed, aux, stop, at_target, fine, grid = (g["seed2"], tpl["aux_mult"] * g["after_selection"][index],
                                                  [version], True, False, 8)
    else:
        raise ValueError(f"no role {role!r}")
    if common_step is not None and role != "seed2":
        raise ValueError(f"common_step is for seed 2 only, not role {role!r}")
    run = dict(tpl)
    run.update(run_id=run_id(g, lr=lr, seed=seed, aux=aux, attempt=attempt), polar=g["polar"], mu=g["mu"],
               batch_tokens=g["batch_tokens"], microbatch_seqs=g["microbatch_seqs"], lr_ref=lr, seed=seed,
               aux_mult=aux, max_steps=max_steps, stop_versions=stop, stop_at_target=at_target,
               fine_from_start=fine, ckpt_grid=grid)
    if common_step is not None:
        run["common_step"] = common_step
    return run


# ----------------------------------------------------------------------------- the records

def group_dir(mirror, group_id):
    return Path(mirror) / "groups" / group_id


def read_log(gdir):
    return C.read_jsonl(Path(gdir) / "plan.jsonl")


def run_S(rows, target, versions):
    """S of each version (crossing_steps), the run's S (their minimum, +inf when none reached) and its version (ties:
    the first of versions)."""
    per = T.crossing_steps(rows, target, versions)
    best, version = INF, None
    for v in versions:
        if per[v] is not None and per[v] < best:
            best, version = per[v], v
    return per, best, version


def rebuild(g, mirror):
    """The group's attempts, in the order they were decided, each with its status and S from the mirror's records
    (rule 12): end.json (its S checked against val.jsonl), else the recorded classification, else None (not
    classified yet). settings_sha256 of a run's config.json must be the one decided. Part 14a: refused, an attempt
    with a resume_refused row (no usable slot, or, commit 32, no config.json on the mirror); after_target_nonfinite, a
    nonfinite run whose S was reached first."""
    gdir = group_dir(mirror, g["group_id"])
    attempts, order = {}, []
    for row in read_log(gdir):
        kind = row.get("kind")
        if kind == "run":
            rid = row["run_id"]
            if rid in attempts:
                raise C.ToolError(f"{gdir}/plan.jsonl decides {rid} twice")
            attempts[rid] = dict(role=row["role"], point=row["point"], index=row.get("index"), run_id=rid,
                                 attempt=row["attempt"], run=row["run"], settings_sha256=row["settings_sha256"],
                                 classified=None, resumes=0, refused=False)
            order.append(rid)
        elif kind == "resume":
            a = attempts[row["run_id"]]
            a["classified"], a["resumes"] = None, a["resumes"] + 1
        elif kind == "resume_refused":  # part 14a: the attempt goes on as a new attempt from the start
            attempts[row["run_id"]]["refused"] = True
        elif kind == "classified":
            a = attempts[row["run_id"]]
            if a["classified"] is None:  # the first classification after the last start holds
                a["classified"] = row
    out = []
    for rid in order:
        a = attempts[rid]
        folder = Path(mirror) / rid
        a.update(status=None, S=None, s=None, version=None, end=None, after_target_nonfinite=False)
        if (folder / "end.json").is_file():
            end = C.read_json(folder / "end.json")
            cfg = C.read_json(folder / "config.json")
            if cfg.get("settings_sha256") != a["settings_sha256"]:
                raise C.ToolError(f"{rid}: config.json's settings_sha256 {cfg.get('settings_sha256')} is not the "
                                  f"decided run's {a['settings_sha256']}")
            a.update(status=end["status"], end=end)
            if end["status"] in FINISHED:
                versions = a["run"]["stop_versions"]
                per, s, version = run_S(T.read_jsonl(folder / "val.jsonl"), a["run"]["target_loss"], versions)
                if "S" in end and end["S"] != per:
                    raise C.ToolError(f"{rid}: end.json's S {end['S']} is not the S of val.jsonl {per}")
                # part 14a (todo4.md "解析の規則" 3): a nonfinite run keeps the S it reached before it diverged
                a.update(S=per, s=s, version=version, after_target_nonfinite=end["status"] == "nonfinite" and s < INF)
        elif a["classified"] is not None:
            a["status"] = a["classified"]["status"]
        out.append(a)
    return out


def _key(a):
    return (a["role"], a["point"] if a["role"] == "point" else None, a["index"])


def point_table(g, attempts):
    """Rule 12's table: every LR point decided so far, its LR_ref, attempts, end and S."""
    table = {}
    for a in attempts:
        if a["role"] != "point":
            continue
        e = table.setdefault(a["point"], dict(point=a["point"], lr_ref=point_lr(g, a["point"]), run_ids=[]))
        e["run_ids"].append(a["run_id"])
        e.update(status=a["status"], S=None if a["s"] in (None, INF) else a["s"],
                 reached=None if a["s"] is None else a["s"] < INF, version=a["version"],
                 after_target_nonfinite=a["after_target_nonfinite"])
    return [table[p] for p in sorted(table)]


def finished_points(attempts):
    """{point: (S, version, run_id)} of the seed-1 LR point runs whose last attempt finished."""
    last = {}
    for a in attempts:
        if a["role"] == "point":
            last[a["point"]] = a
    return {p: (a["s"], a["version"], a["run_id"]) for p, a in last.items() if a["status"] in FINISHED}


def cap_rule(g, R, apply):
    """Rule 6: max_steps of a seed-1 run and the numbers that decided it."""
    cap_steps = g["token_cap"] // g["batch_tokens"]
    reached = {p: R[p] for p in R if R[p][0] < INF}
    rec = dict(token_cap=g["token_cap"], token_cap_steps=cap_steps, rule_applied=apply, S_min=None,
               S_min_run_id=None, S_min_point=None, rule_steps=None)
    if not apply or not reached:
        rec.update(max_steps=cap_steps, decided_by="token_cap",
                   why="the 1.5x rule does not apply" if not apply else "no finished seed-1 LR point run reached "
                   "the target")
        return rec
    p = best_point(reached)
    s_min = reached[p][0]
    rule_steps = math.ceil(1.5 * s_min)
    rec.update(S_min=s_min, S_min_run_id=reached[p][2], S_min_point=p, rule_steps=rule_steps,
               max_steps=min(cap_steps, rule_steps), decided_by="1.5_S_min" if rule_steps < cap_steps else "token_cap")
    return rec


def plan(g, attempts, *, first_check=None):
    """The next step of the group from its attempts (rebuild): a dict with kind "run" (a new attempt), "resume" (the
    same run_id), or "stop" with state done, ask or unreached. Raises ToolError for an attempt not classified yet.
    Part 14a: first_check, the inputs' {S_ref, source} (None: no first check); every step carries first_check, the
    check's record once points 4 and 5 have finished (else None)."""
    table = point_table(g, attempts)
    R = finished_points(attempts)
    fc = None
    if first_check is not None:
        fc = RU.first_check(R, first_check["S_ref"])
        if fc is not None:
            fc = dict(fc, source=first_check["source"])
    stop = dict(kind="stop", table=table, marks=[], selected=None, first_check=fc)
    unclassified = [a["run_id"] for a in attempts if a["status"] is None]
    if unclassified:
        raise C.ToolError(f"runs without end.json and not classified: {unclassified}")
    bad = [(a["run_id"], a["status"]) for a in attempts if a["status"] not in FINISHED + ("interrupted",)]
    if bad:
        return dict(stop, state="ask", reason=f"request sec. 2.3: runs ended {bad}; the group does not go on by itself")
    if fc is not None and not fc["passed"]:  # todo4.md "順番" 1 and 止める条件 9
        return dict(stop, state="ask", reason=f"todo4.md 順番 1: the first check's ratio S_min / S_ref = {fc['ratio']}"
                    f" (points 4 and 5: {fc['points']}, S_ref {fc['S_ref']}) is not within [{fc['lo']}, {fc['hi']}];"
                    " the group's other runs are not started")
    by_key = {}
    for a in attempts:
        by_key.setdefault(_key(a), []).append(a)

    def step(role, point, index=None, **kw):
        """The run of a key: its last attempt again (resume), the next attempt (restart, or a resume refused for want
        of a usable slot), or the first."""
        tries = by_key.get((role, point if role == "point" else None, index), [])
        if tries and tries[-1]["status"] in FINISHED:
            return None
        kw = dict(kw)
        if tries and g["on_interrupted"] == "resume" and not tries[-1]["refused"]:
            last = tries[-1]
            return dict(kind="resume", role=role, point=point, index=index, run_id=last["run_id"], run=last["run"],
                        settings_sha256=last["settings_sha256"], attempt=last["attempt"], table=table,
                        first_check=fc, reason=f"{last['run_id']} was interrupted; on_interrupted resume")
        attempt = 1 + max([a["attempt"] for a in tries], default=0)
        reason = kw.pop("reason")
        run = make_run(g, role, point, attempt=attempt, index=index, **kw)
        if tries and tries[-1]["refused"]:  # part 14a
            reason += (f"; {tries[-1]['run_id']} was interrupted and its resume was refused (no usable slot): "
                       f"attempt {attempt} from the start")
        elif tries:
            reason += f"; {tries[-1]['run_id']} was interrupted: restart as attempt {attempt}"
        return dict(kind="run", role=role, point=point, index=index, attempt=attempt, run=run, table=table,
                    first_check=fc, reason=reason)

    s = sweep(g["point_rule"], R)
    if s[0] == "run":
        cap = cap_rule(g, R, True)
        d = step("point", s[1], max_steps=cap["max_steps"],
                 reason=f"rule {'1' if g['point_rule'] == 'all' else '2'}/4 ({g['point_rule']}): point {s[1]}")
        d["cap"] = cap
        return _check_order(d, by_key)
    if s[0] in ("ask", "unreached"):
        return _check_order(dict(stop, state=s[0], reason=s[1]), by_key)
    marks = s[1]
    p = best_point(R)
    s_sel, version, sel_id = R[p]
    selected = dict(point=p, lr_ref=point_lr(g, p), version=version, S=s_sel, run_id=sel_id)
    stop.update(marks=marks, selected=selected)
    cap_steps = g["token_cap"] // g["batch_tokens"]
    common_step = seed2_common_step(g)
    d = step("seed2", p, max_steps=cap_steps, version=version, common_step=common_step,
             reason=f"rule 8: seed 2 at the selected point {p} ({version}); "
             + (f"seed2_common_tokens {g['seed2_common_tokens']}: common_step {common_step}, extended by rule X up to"
                f" the token cap" if common_step is not None else "no 1.5x rule"))
    if d is not None:
        d.update(cap=dict(rule_applied=False, max_steps=cap_steps, decided_by="token_cap", common_step=common_step),
                 selected=selected, marks=marks)
        return _check_order(d, by_key)
    for i, m in enumerate(g["after_selection"]):
        cap = cap_rule(g, R, g["cap_after_selection"])
        d = step("after", p, index=i, max_steps=cap["max_steps"], version=version,
                 reason=f"rule 9: after_selection x{m!r} at the selected point {p} with seed 2 ({version})")
        if d is not None:
            d.update(cap=cap, selected=selected, marks=marks)
            return _check_order(d, by_key)
    seed2 = by_key[("seed2", None, None)][-1]
    if g["after_selection"] and seed2["s"] == INF:  # part 14a: the 5% rule has no S_2 to compare with
        return dict(stop, state="ask", reason=f"todo4.md runの組み立て (the 5% rule): seed 2 {seed2['run_id']} ended "
                    f"{seed2['status']} without S at the selected version {version}, so the after_selection runs "
                    "cannot be compared with S_2")
    return dict(stop, state="done", reason="the LR points, seed 2 and after_selection have finished"
                + (" (edge: the best point is still an outer end)" if marks else ""))


def _check_order(d, by_key):
    """An interrupted run is the plan's next step (runs go one at a time); anything else means the records and the
    plan disagree."""
    waiting = [tries[-1]["run_id"] for tries in by_key.values() if tries[-1]["status"] == "interrupted"]
    mine = d.get("run_id") if d["kind"] == "resume" else None
    if d["kind"] == "run":
        tries = by_key.get((d["role"], d["point"] if d["role"] == "point" else None, d["index"]), [])
        mine = tries[-1]["run_id"] if tries else None
    if [w for w in waiting if w != mine]:
        raise C.ToolError(f"interrupted runs {waiting} are not the plan's next step ({d.get('reason')})")
    return d


# ----------------------------------------------------------------------------- the stopping check (rule 11)

def line3_check(g, mirror, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    """The answer of 2026-12-22 on rule 11: reads the four groups that line3_groups names, checks them, and compares
    adaptive_matches with this group's point_rule. Returns the record; raises Refused."""
    found, sha = [], {}
    for gid in g["line3_groups"]:
        gdir = group_dir(mirror, gid)
        if not (gdir / "group.json").is_file():
            raise C.Refused(f"line3_groups: no group {gid} in {gdir.parent}")
        other, _ = load_group(gdir / "group.json", seq_len, val_class_seqs)
        for name in ("group.json", "state.json", "plan.jsonl"):
            if (gdir / name).is_file():
                sha[f"groups/{gid}/{name}"] = C.sha256_file(gdir / name)
        if line_of(other) != 3:
            raise C.Refused(f"line3_groups: {gid} is line {line_of(other)}, not line 3 (ns5, mu 0.95)")
        if other["point_rule"] != "all":
            raise C.Refused(f"line3_groups: {gid} has point_rule {other['point_rule']}, not all")
        state = C.read_json(gdir / "state.json") if (gdir / "state.json").is_file() else {}
        if state.get("state") != "done":
            raise C.Refused(f"line3_groups: {gid} is {state.get('state')!r}, not done; rule 11 cannot be judged: "
                            "stop and ask")
        attempts = rebuild(other, mirror)
        d = plan(other, attempts)
        if d["kind"] != "stop" or d["state"] != "done":
            raise C.Refused(f"line3_groups: {gid}'s state.json says done, but its records say {d.get('state')!r}")
        for a in attempts:
            if a["role"] == "point" and a["status"] in FINISHED:
                for name in ("end.json", "val.jsonl"):
                    sha[f"{a['run_id']}/{name}"] = C.sha256_file(Path(mirror) / a["run_id"] / name)
        found.append(dict(group=other, points=finished_points(attempts)))
    batches = sorted(x["group"]["batch_tokens"] for x in found)
    if batches != sorted(LINE3_BATCHES):
        raise C.Refused(f"line3_groups: the batches are {batches}, not one each of {list(LINE3_BATCHES)}")
    result = adaptive_matches(found)
    want = "adaptive" if result["matches"] else "all"
    rec = dict(kind="line3_check", line3_groups=g["line3_groups"], result=result, point_rule_from_result=want,
               point_rule=g["point_rule"], read_sha256=sha)
    if g["point_rule"] != want:
        raise C.Refused(f"rule 11: adaptive_matches is {result['matches']}, so lines 1 and 2 run {want}, but "
                        f"group.json's point_rule is {g['point_rule']}: " + "; ".join(
                            f"B {x['batch_tokens']}: least point {x['least_point']}, adaptive {x['adaptive_point']}"
                            f" ({x['why']})" for x in result["per_batch"]), rec)
    return rec


# ----------------------------------------------------------------------------- classification and the GPU

def classify_pending(g, mirror, attempts, *, now=None, current_runtime=None, alive=None, process=None):
    """Request sec. 2.3: the attempts without end.json and not yet classified are closed by exp04 TODO3's rule from
    their supervisor's ledger; each result is one row of plan.jsonl. Raises Refused when one cannot be closed."""
    now = C.now_epoch() if now is None else now
    alive = C.alive_here if alive is None else alive
    gdir = group_dir(mirror, g["group_id"])
    rows = []
    for a in attempts:
        if a["status"] is not None:
            continue
        path = C.ledger_path(mirror, a["run_id"])
        if not path.is_file():
            raise C.Refused(f"{a['run_id']} has no end.json and no supervisor ledger at {path}; it cannot be "
                            "classified: stop and ask")
        status, evidence = C.classify_ledger(C.read_json(path), now=now, current_runtime=current_runtime,
                                             alive=alive)
        row = dict(kind="classified", run_id=a["run_id"], status=status, evidence=evidence,
                   ledger_sha256=C.sha256_file(path), mirror_has_config=(Path(mirror) / a["run_id"] /
                                                                         "config.json").is_file(),
                   at=C.iso(), process=process)
        C.append_checked(gdir / "plan.jsonl", row)
        a.update(status=status, classified=row)
        rows.append(row)
    return rows


def current_gpu():
    """(name, kind) of this process's GPU; kind None when the name is not one exp07 runs on."""
    import torch
    if not torch.cuda.is_available():
        return "cpu", None
    name = torch.cuda.get_device_name(0)
    return name, C.gpu_kind(name)


# ----------------------------------------------------------------------------- the entry

def write_state(gdir, g, state, reason, *, marks=(), selected=None, gpu=None, process=None, result=None):
    """state.json; part 14a: result, result_of's record (null while the group runs)."""
    old = C.read_json(gdir / "state.json") if (gdir / "state.json").is_file() else {}
    rec = dict(group_id=g["group_id"], state=state, reason=reason, marks=list(marks), selected=_strict(selected),
               gpu=gpu if gpu is not None else old.get("gpu"), updated_at=C.iso(), process=process, result=result)
    C.write_checked(gdir / "state.json", C.json_text(rec))
    return rec


def _strict(x):
    """A value for strict JSON: +inf (an S that was not reached) as null, in dicts and lists too."""
    if isinstance(x, float) and x == INF:
        return None
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_strict(v) for v in x]
    return x


def _jsonable(d):
    """A decision for plan.jsonl: +inf as null (strict JSON)."""
    out = {k: v for k, v in d.items() if k not in ("table",)}
    out["table"] = d.get("table")
    return _strict(out)


def result_of(g, attempts, d):
    """Part 14a: the group's result from its records (strict JSON), for state.json and the stop rows: the finished
    points (each point's last attempt), the selected point, seed 2's last attempt (null before it), each
    after_selection index's last attempt, and the first check (d's)."""
    last = {}
    for a in attempts:
        last[_key(a)] = a

    def end_of(a, key):
        return None if a["end"] is None else a["end"].get(key)
    points = [dict(point=a["point"], lr_ref=point_lr(g, a["point"]), run_id=a["run_id"], status=a["status"],
                   S=_strict(a["s"]), version=a["version"], after_target_nonfinite=a["after_target_nonfinite"])
              for k, a in sorted(((k, a) for k, a in last.items() if k[0] == "point"), key=lambda x: x[0][1])
              if a["status"] in FINISHED]
    seed2 = None
    a = last.get(("seed2", None, None))
    if a is not None:
        seed2 = dict(point=a["point"], run_id=a["run_id"], status=a["status"], S=_strict(a["s"]),
                     version=a["version"], stop_reason=end_of(a, "stop_reason"), steps=end_of(a, "steps"),
                     max_steps=a["run"]["max_steps"], common_step=a["run"].get("common_step"),
                     common=end_of(a, "common"), after_target_nonfinite=a["after_target_nonfinite"])
    aux = []
    for i, m in enumerate(g["after_selection"]):
        a = last.get(("after", None, i))
        if a is not None:
            aux.append(dict(index=i, mult=m, aux_mult=a["run"]["aux_mult"], run_id=a["run_id"], status=a["status"],
                            S=_strict(a["s"]), stop_reason=end_of(a, "stop_reason"), steps=end_of(a, "steps"),
                            max_steps=a["run"]["max_steps"], after_target_nonfinite=a["after_target_nonfinite"]))
    return _strict(dict(points=points, selected=d.get("selected"), seed2=seed2, aux=aux,
                        first_check=d.get("first_check")))


def record_decision(g, mirror, d, *, process, drive_estimate=None, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    """A decided run's row in plan.jsonl, with its run_id, the SHA-256 of its checked settings (which its
    config.json must have) and, part 14a, the Drive estimate before it; returns the run."""
    checked = T.validate_run(d["run"], seq_len, val_class_seqs)
    used = [name for name in ("config.json", "end.json") if (Path(mirror) / checked["run_id"] / name).exists()]
    if used:  # another group with the same run_id_format, or an old run: its records must not be written over
        raise C.ToolError(f"{checked['run_id']} has records on the mirror already ({used}); a new run never takes "
                          "the name of one that ran")
    C.append_checked(group_dir(mirror, g["group_id"]) / "plan.jsonl", dict(
        _jsonable(d), run_id=d["run"]["run_id"], settings_sha256=T.run_settings_sha256(checked), process=process,
        at=C.iso(), drive_estimate=drive_estimate))
    return d["run"]


def check_inputs(obj):
    """Part 14a: the inputs file's object (ValueError naming what is wrong)."""
    if not isinstance(obj, dict) or sorted(obj) != sorted(INPUT_KEYS):
        raise ValueError(f"the inputs must be a JSON object of exactly {list(INPUT_KEYS)}, not "
                         f"{sorted(obj) if isinstance(obj, dict) else type(obj).__name__}")
    if not (_is_int(obj["drive_usage_bytes"]) and obj["drive_usage_bytes"] >= 0):
        raise ValueError(f"drive_usage_bytes {obj['drive_usage_bytes']!r} is not an integer >= 0")
    if not (isinstance(obj["drive_read_at"], str) and obj["drive_read_at"]):
        raise ValueError(f"drive_read_at {obj['drive_read_at']!r} is not a non-empty string")
    fc = obj["first_check"]
    if fc is not None:
        if not (isinstance(fc, dict) and sorted(fc) == ["S_ref", "source"]):
            raise ValueError(f"first_check {fc!r} is not null or an object of exactly S_ref and source")
        if not (_is_number(fc["S_ref"]) and fc["S_ref"] > 0):
            raise ValueError(f"first_check's S_ref {fc['S_ref']!r} is not a positive finite number")
        if not isinstance(fc["source"], dict):
            raise ValueError(f"first_check's source {fc['source']!r} is not an object")
    return obj


def drive_estimate(inputs, out_dir, run_ids):
    """Part 14a (todo4.md 止める条件 5): the Drive usage read at the group's start plus the bytes this process has
    copied since, the size of every row of the local mirror_log.jsonl of each of run_ids (a row without an integer
    size counts 0)."""
    copied = 0
    for rid in run_ids:
        log = Path(out_dir) / rid / "mirror_log.jsonl"
        if log.is_file():
            for row in C.read_jsonl(log):
                size = row.get("size") if isinstance(row, dict) else None
                copied += size if _is_int(size) and size >= 0 else 0
    usage = inputs["drive_usage_bytes"]
    return dict(usage=usage, copied=copied, estimate=usage + copied, limit=DRIVE_LIMIT_BYTES, run_ids=list(run_ids))


def main(argv=None, *, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS, restore_check="first", gpu=None,
         now=None, hook=None):
    """The command line. seq_len, val_class_seqs, restore_check, gpu ((name, kind) in place of the device's), now and
    hook (train_exp07.main's, part 14a) are for the tests only; the command line cannot set them. Returns the
    process's exit code."""
    ap = argparse.ArgumentParser(description="exp07 part 3a: the runs of one group in one process")
    ap.add_argument("--group", required=True, help="group.json (keys: see GROUP_KEYS)")
    ap.add_argument("--out-dir", required=True, help="the runs' local folders are made in it")
    ap.add_argument("--mirror-dir", required=True, help="the mirror (Drive): the runs' copies and groups/<group_id>/")
    ap.add_argument("--on-nonfinite", required=True, choices=("stop_process", "next_run"))
    ap.add_argument("--state-every-minutes", required=True, type=T._positive_minutes, metavar="M",
                    help="part 14a: train_exp07's --state-every-minutes (its runs get --resume-every none)")
    ap.add_argument("--inputs", required=True, help="part 14a: this process's inputs (keys: see INPUT_KEYS)")
    ap.add_argument("--no-compile", action="store_true", help="for the tests (train_exp07's --no-compile)")
    args = ap.parse_args(argv)
    try:
        g, raw = load_group(args.group, seq_len, val_class_seqs)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    mirror = Path(args.mirror_dir)
    gdir = group_dir(mirror, g["group_id"])
    process = C.compact()
    if (gdir / "group.json").is_file():
        if (gdir / "group.json").read_bytes() != raw:
            print(f"exp07_group: {args.group} is not the group.json recorded in {gdir} (a group's definition does not"
                  " change)", file=sys.stderr)
            return 2
    else:
        C.write_checked(gdir / "group.json", raw.decode())
    inputs, inputs_sha, inputs_error = None, None, None
    try:
        inputs_raw = Path(args.inputs).read_bytes()
        inputs_sha = C.sha256_bytes(inputs_raw)
        inputs = check_inputs(json.loads(inputs_raw))
    except (OSError, ValueError) as e:  # a JSON or UTF-8 error is a ValueError
        inputs, inputs_error = None, f"{type(e).__name__}: {e}"
    name, kind = current_gpu() if gpu is None else gpu
    runtime = C.runtime_id(create=True)
    C.append_checked(gdir / "plan.jsonl", dict(
        kind="process_start", process=process, at=C.iso(), runtime_id=runtime, boot_id=C.boot_id(), gpu_name=name,
        gpu_kind=kind, argv=list(sys.argv if argv is None else argv), out_dir=str(Path(args.out_dir).resolve()),
        group_sha256=C.sha256_bytes(raw), code_sha256=C.sha256_file(Path(__file__)), inputs=_strict(inputs),
        inputs_sha256=inputs_sha, state_every_minutes=args.state_every_minutes))

    def refuse(why, extra=None):
        C.append_checked(gdir / "plan.jsonl", dict(kind="refused", process=process, at=C.iso(), reason=why,
                                                   **({"record": extra} if extra else {})))
        print(f"exp07_group: refused: {why}", file=sys.stderr)
        return 2, "refused", {}

    def body():
        """Everything after the process_start row: (exit code, ended_by, the process_end row's stopped, error and
        state_error). Part 14b (F3): main writes the process_end row from it."""
        if inputs_error is not None:
            return refuse(f"--inputs {args.inputs}: {inputs_error}")
        state = C.read_json(gdir / "state.json") if (gdir / "state.json").is_file() else {}
        # request sec. 2.3: the group's GPU kind is the first run's; never another kind (Figure A v3 "GPU")
        if kind != g["gpu_kind"]:
            return refuse(f"this GPU is {name!r} (kind {kind}), not the group's gpu_kind {g['gpu_kind']}")
        if state.get("gpu") is not None and state["gpu"]["kind"] != kind:
            return refuse(f"the group's first run ran on {state['gpu']['kind']} ({state['gpu']['name']}); this GPU is "
                          f"{kind} ({name})")
        gpu_rec = state.get("gpu") or dict(kind=kind, name=name, process=process, at=C.iso())
        if line_of(g) in (1, 2):
            try:
                rec = line3_check(g, mirror, seq_len, val_class_seqs)
            except C.Refused as e:
                return refuse(str(e.args[0]), e.args[1] if len(e.args) > 1 else None)
            C.append_checked(gdir / "plan.jsonl", dict(rec, process=process, at=C.iso()))
        first_logged = []

        def planned(attempts):
            """plan with this process's first check; its record's first computation in this process gets a row."""
            d = plan(g, attempts, first_check=inputs["first_check"])
            if d.get("first_check") is not None and not first_logged:
                C.append_checked(gdir / "plan.jsonl", dict(kind="first_check", process=process, at=C.iso(),
                                                           first_check=d["first_check"]))
                first_logged.append(True)
            return d

        drive_stopped = []

        def drive_stop(est, attempts, d):
            """Part 14a: the next run is not started; ask, which the process's end keeps."""
            why = (f"todo4.md 止める条件 5: the Drive estimate {est['estimate']} bytes (usage {est['usage']} read at "
                   f"{inputs['drive_read_at']} + {est['copied']} copied by this process) is {est['limit']} or more; "
                   f"the next run ({d.get('reason')}) is not started")
            C.append_checked(gdir / "plan.jsonl", dict(kind="drive_stop", process=process, at=C.iso(),
                                                       usage=est["usage"], copied=est["copied"],
                                                       estimate=est["estimate"], limit=est["limit"],
                                                       run_ids=est["run_ids"], reason=why))
            write_state(gdir, g, "ask", why, marks=d.get("marks", ()), selected=d.get("selected"), process=process,
                        result=result_of(g, attempts, d))
            drive_stopped.append(why)
            print(f"exp07_group: {g['group_id']} is ask: {why}")

        try:
            attempts = rebuild(g, mirror)
            classify_pending(g, mirror, attempts, now=now, current_runtime=runtime, process=process)
            first = planned(attempts)
        except C.Refused as e:
            return refuse(str(e))
        resume_extra = None
        while first["kind"] == "resume":  # part 14a: the slots, else the next attempt from the start
            cfg_path = Path(mirror) / first["run_id"] / "config.json"
            if not cfg_path.is_file():  # commit 32: no records on the mirror, so no state there either
                slots_dir = Path(mirror) / first["run_id"] / "resume"
                why = (f"todo4.md 止める条件 2: {cfg_path} is not a file; train_exp07 copies a run's records "
                       "(config.json among them) to the mirror before its first resume state, so the mirror has no "
                       "usable slot for it")
                C.append_checked(gdir / "plan.jsonl", dict(kind="resume_refused", run_id=first["run_id"],
                                                           dir=str(slots_dir), slots=None, reason=why,
                                                           process=process, at=C.iso()))
                print(f"exp07_group: {first['run_id']}: no config.json on the mirror; the next attempt starts from "
                      "the start")
                attempts = rebuild(g, mirror)
                first = planned(attempts)
                continue
            cfg = C.read_json(cfg_path)
            if cfg.get("settings_sha256") != first["settings_sha256"]:
                return refuse(f"{first['run_id']}: the mirror's config.json is not the decided run")
            est = drive_estimate(inputs, args.out_dir, [])
            if est["estimate"] >= DRIVE_LIMIT_BYTES:
                drive_stop(est, attempts, first)
                return 0, "drive_stop", {}
            slots_dir = Path(mirror) / first["run_id"] / "resume"
            chosen, slots, states = T.select_slot(T.validate_run(first["run"], seq_len, val_class_seqs),
                                                  args.out_dir, slots_dir)
            states.clear()  # the chosen state is loaded again by train_exp07; this one goes before the training
            del states
            if chosen is not None:
                resume_extra = dict(slot=chosen, slots=slots, slots_dir=str(slots_dir), drive_estimate=est)
                break
            C.append_checked(gdir / "plan.jsonl", dict(kind="resume_refused", run_id=first["run_id"],
                                                       dir=str(slots_dir), slots=slots, process=process, at=C.iso()))
            print(f"exp07_group: {first['run_id']}: no usable slot in {slots_dir}; the next attempt starts from the "
                  "start")
            attempts = rebuild(g, mirror)
            first = planned(attempts)
        if first["kind"] == "stop":
            write_state(gdir, g, first["state"], first["reason"], marks=first["marks"], selected=first["selected"],
                        gpu=state.get("gpu"), process=process, result=result_of(g, attempts, first))
            C.append_checked(gdir / "plan.jsonl", dict(_jsonable(first), process=process, at=C.iso(),
                                                       result=result_of(g, attempts, first)))
            print(f"exp07_group: {g['group_id']} is {first['state']}: {first['reason']}")
            return 0, "stop", {}
        runs = []
        if first["kind"] == "resume":
            runs = [first["run"]]
            C.append_checked(gdir / "plan.jsonl", dict(_jsonable(first), process=process, at=C.iso(), **resume_extra))
        write_state(gdir, g, "running", "a process runs the group's next runs", gpu=gpu_rec, process=process)
        decided_here = [first["run_id"]] if first["kind"] == "resume" else []

        def next_run(done):
            """Rule 12: the next run from the mirror's records only (done, the process's own ends, is not used)."""
            attempts = rebuild(g, mirror)
            d = planned(attempts)
            if d["kind"] == "stop":
                result = result_of(g, attempts, d)
                write_state(gdir, g, d["state"], d["reason"], marks=d["marks"], selected=d["selected"],
                            process=process, result=result)
                C.append_checked(gdir / "plan.jsonl", dict(_jsonable(d), process=process, at=C.iso(), result=result))
                return None
            if d["kind"] == "resume":  # a resume is only the first run of a process
                raise C.ToolError(f"{d['run_id']} needs a resume in the middle of a process: {d['reason']}")
            est = drive_estimate(inputs, args.out_dir, decided_here)  # every run of decided_here has run
            if est["estimate"] >= DRIVE_LIMIT_BYTES:
                drive_stop(est, attempts, d)
                return None
            decided_here.append(d["run"]["run_id"])
            return record_decision(g, mirror, d, process=process, drive_estimate=est, seq_len=seq_len,
                                   val_class_seqs=val_class_seqs)

        runs_file = gdir / f"process_{process}.runs.json"
        C.write_checked(runs_file, C.json_text(runs))
        targv = ["--runs", str(runs_file), "--out-dir", args.out_dir, "--on-nonfinite", args.on_nonfinite,
                 "--resume-every", "none", "--state-every-minutes", repr(args.state_every_minutes),
                 "--mirror-dir", str(mirror)]
        if args.no_compile:
            targv.append("--no-compile")
        if resume_extra is not None:
            targv += ["--resume-from-slots", resume_extra["slots_dir"]]
        code, stopped, error = 0, None, None
        try:
            res = T.main(targv, next_run=next_run, seq_len=seq_len, val_class_seqs=val_class_seqs,
                         restore_check=restore_check, hook=hook)
            stopped = res.stopped
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            stopped = f"exit {code}"
        except BaseException as e:  # noqa: BLE001 - recorded, then the process ends as a tool error
            code, error = C_TOOL_ERROR, "".join(traceback.format_exception(e))
            traceback.print_exc()
        extra = dict(stopped=stopped, error=error)
        try:
            attempts = rebuild(g, mirror)
            for a in attempts:
                if a["status"] is None and a["run_id"] in decided_here:
                    C.append_checked(gdir / "plan.jsonl", dict(own_end(a["run_id"], args.out_dir, code),
                                                               process=process, at=C.iso()))
            attempts = rebuild(g, mirror)
            d = planned(attempts)
            if drive_stopped:  # part 14a: the Drive's ask stays
                write_state(gdir, g, "ask", drive_stopped[0], marks=d.get("marks", ()), selected=d.get("selected"),
                            process=process, result=result_of(g, attempts, d))
            elif d["kind"] == "stop":
                write_state(gdir, g, d["state"], d["reason"], marks=d["marks"], selected=d["selected"],
                            process=process, result=result_of(g, attempts, d))
            else:
                write_state(gdir, g, "running", f"the process ended with exit code {code}; next: {d['reason']}",
                            process=process)
        except Exception as e:  # noqa: BLE001 - the end row says why the state could not be written
            extra["state_error"] = repr(e)
        return code, "trained", extra

    try:
        code, ended_by, extra = body()
    except BaseException as e:  # noqa: BLE001 - part 14b (F3): an exit after process_start still has its end row
        code, ended_by = C_TOOL_ERROR, "exception"
        extra = dict(stopped=None, error="".join(traceback.format_exception(e)))
        traceback.print_exc()
    end_row = dict(kind="process_end", process=process, at=C.iso(), exit_code=code, ended_by=ended_by,
                   stopped=extra.get("stopped"), error=extra.get("error"))
    if "state_error" in extra:
        end_row["state_error"] = extra["state_error"]
    C.append_checked(gdir / "plan.jsonl", end_row)  # outside the try: a failure here ends the process with it
    return code


C_TOOL_ERROR = T.EXIT_CODES["tool_error"]


def own_end(run_id, out_dir, code):
    """A run this process decided that has no end.json on the mirror while the process is still alive to see it
    (exp04 TODO3's rule in the runtime that started it: the training is gone, so never interrupted): its local
    end.json's end (a complete one that the mirror lacks is a tool_error), else tool_error for a folder without one,
    else not_started (train_exp07 refused it, exit code 2, or stopped before its folder)."""
    local = Path(out_dir) / run_id
    if (local / "end.json").is_file():
        status = C.read_json(local / "end.json")["status"]
        rule = "the local end.json (the mirror has none)"
        if status in FINISHED:
            status, rule = "tool_error", f"the local end.json says {status}, but the mirror has no end.json"
    elif local.is_dir():
        status, rule = "tool_error", "a local run folder without end.json after the process"
    else:
        status, rule = "not_started", f"no local run folder (train_exp07 ended with exit code {code})"
    return dict(kind="classified", run_id=run_id, status=status, evidence=dict(rule=rule, exit_code=code))


if __name__ == "__main__":
    sys.exit(main())
