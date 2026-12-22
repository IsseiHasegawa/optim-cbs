"""exp07 part 3a (sec. 2.2 and 2.3 of the part 3 request, 2026-12-22): the runs of one group (a line x a batch) of
Figure A, decided one at a time from the group's records and run in one process by train_exp07.main's next_run.

    torchrun --standalone --nproc_per_node=1 exp07_group.py --group <group.json> --out-dir <dir> --mirror-dir <dir>
        --on-nonfinite stop_process|next_run --resume-every ckpt|none [--no-compile]

group.json (every key without a default; a missing or unknown key stops the tool): GROUP_KEYS, and line3_groups for
the groups of lines 1 and 2 only (the answer of 2026-12-22). run_template holds the run keys the planner does not set
(TEMPLATE_KEYS, and any of train_exp07's optional keys).

Points: lr_points are points 1 to 8 (ascending, adjacent ratio sqrt(2) to a relative 1e-9); the outer points 0 and
-1 (small side) and 9 and 10 (large side) are a further sqrt(2) each. A run's S is the minimum over its stop versions
of train_exp07.crossing_steps on its val.jsonl, +inf when it does not reach the target or ends nonfinite.

Rules (sec. 2.2): 1. "all" runs 4, 5, 3, 6, 2, 7, 1, 8. 2. "adaptive" runs 4 and 5, then the unrun neighbours in 1-8 of
the best point (least S, ties to the smaller LR), the smaller side first, until both neighbours are run. 3. adaptive
with 4 and 5 both +inf: ask. 4. Edges (both rules, when 1 or 2 is done): a best point at 1 or 8 adds 0 then -1 (or 9
then 10), one at a time; -1 or 10 still best is marked edge. 5. all with every point +inf: unreached. 6. The seed-1 LR
point runs get max_steps = min(floor(token_cap/B), ceil(1.5 S_min)), S_min over this group's finished seed-1 LR point
runs (the cap alone when none reached). 7. The selected point and version: least S, ties to the smaller LR, then the
version first in select_versions. 8. Seed 2 at the selected LR, stopping on the selected version only, max_steps
floor(token_cap/B); with seed2_common_tokens, ceil(common/B) with stop_at_target false and fine_from_start true. 9.
after_selection: then one run per multiplier at the selected LR and seed 1, aux_mult = run_template's aux_mult x the
multiplier (the answer of 2026-12-22), the 1.5x rule when cap_after_selection; their stop versions are select_versions
(the answer of 2026-12-22). 10. The seed-1 LR point runs stop on select_versions. 11. adaptive_matches: lines 1 and 2
name line 3's four groups in line3_groups; their point_rule must be the result (adaptive if true, all if false), and
the tool refuses otherwise (the answer of 2026-12-22). 12. The plan comes from the group's records only.

Ckpt grid: 8 for the LR point and after_selection runs, 4 for seed 2 (Figure A v3 sec. 5).

Records in <mirror>/groups/<group_id>/ (the fine format is this file's): group.json (the input, byte for byte),
plan.jsonl (a row per event: process_start, line3_check, classified, run, resume, stop, refused, process_end; a run row
has the point table, the reason and the 1.5x rule's numbers with S_min and its run_id), state.json (running, done, ask
or unreached, the reason, the marks, the selected point, and the first run's GPU), process_<UTC>.runs.json (the --runs
file of a process). A run that has config.json and no end.json on the mirror is closed by exp04 TODO3's rule from its
supervisor's <run_id>/supervisor/ledger.json (exp07_common.classify_ledger), once; interrupted runs follow
on_interrupted (restart: the next attempt from the start; resume: the same run_id from the mirror's resume state). A
run that ended oom, exception, tool_error, data_exhausted or stopped_by_user (or with any end but complete, nonfinite
or interrupted) stops the group for a talk (ask).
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

GROUP_KEYS = ("group_id", "polar", "mu", "batch_tokens", "microbatch_seqs", "gpu_kind", "lr_points", "point_rule",
              "select_versions", "token_cap", "seed1", "seed2", "seed2_common_tokens", "after_selection",
              "cap_after_selection", "on_interrupted", "run_template", "run_id_format")
PLANNER_KEYS = ("run_id", "polar", "mu", "batch_tokens", "microbatch_seqs", "lr_ref", "seed", "max_steps",
                "stop_versions", "stop_at_target", "fine_from_start", "ckpt_grid")
TEMPLATE_KEYS = tuple(k for k in T.RUN_KEYS if k not in PLANNER_KEYS)
LINES = {("svd", 0.0): 1, ("ns5", 0.0): 2, ("ns5", 0.95): 3}  # Figure A v3 sec. 1
LINE3_BATCHES = (65536, 131072, 262144, 524288)
ALL_ORDER = (4, 5, 3, 6, 2, 7, 1, 8)
FORMAT_FIELDS = ("polar", "mu4", "lr", "batch", "seed", "gpu", "aux", "attempt")
FORMAT_NEEDED = ("lr", "seed", "aux", "attempt")  # what tells the runs of one group apart
FINISHED = ("complete", "nonfinite")
INF = math.inf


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
    t_unknown = sorted(set(tpl) - set(TEMPLATE_KEYS) - set(T.RUN_OPTIONAL))
    if t_missing or t_unknown:
        raise ValueError(f"group.json: run_template must hold {list(TEMPLATE_KEYS)} (and may hold "
                         f"{list(T.RUN_OPTIONAL)}): missing {t_missing}, not the template's {t_unknown}")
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
        bad("run_id_format", f"lacks {[f for f in FORMAT_NEEDED if f not in fields]}, which tell this group's runs "
            "apart")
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
    # every run the group can make must pass train_exp07's checks: the outer points, seed 2 and the multipliers
    for p in (-1, 4, 10):
        T.validate_run(make_run(g, "point", p, attempt=1, max_steps=1), seq_len, val_class_seqs)
    for i in range(len(g["after_selection"])):
        T.validate_run(make_run(g, "after", 4, attempt=1, max_steps=1, index=i), seq_len, val_class_seqs)
    T.validate_run(make_run(g, "seed2", 4, attempt=1, max_steps=1, version=sv[0]), seq_len, val_class_seqs)
    return g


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


def make_run(g, role, point, *, attempt, max_steps, version=None, index=None):
    """The run of a role ("point", "seed2", "after") at a point: run_template and the planner's keys."""
    tpl = g["run_template"]
    lr = point_lr(g, point)
    if role == "point":
        seed, aux, stop, at_target, fine, grid = g["seed1"], tpl["aux_mult"], list(g["select_versions"]), True, \
            False, 8
    elif role == "seed2":
        common = g["seed2_common_tokens"] is not None
        seed, aux, stop, at_target, fine, grid = g["seed2"], tpl["aux_mult"], [version], not common, common, 4
    elif role == "after":
        seed, aux, stop, at_target, fine, grid = (g["seed1"], tpl["aux_mult"] * g["after_selection"][index],
                                                  list(g["select_versions"]), True, False, 8)
    else:
        raise ValueError(f"no role {role!r}")
    run = dict(tpl)
    run.update(run_id=run_id(g, lr=lr, seed=seed, aux=aux, attempt=attempt), polar=g["polar"], mu=g["mu"],
               batch_tokens=g["batch_tokens"], microbatch_seqs=g["microbatch_seqs"], lr_ref=lr, seed=seed,
               aux_mult=aux, max_steps=max_steps, stop_versions=stop, stop_at_target=at_target,
               fine_from_start=fine, ckpt_grid=grid)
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
    classified yet). settings_sha256 of a run's config.json must be the one decided."""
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
                                 classified=None, resumes=0)
            order.append(rid)
        elif kind == "resume":
            a = attempts[row["run_id"]]
            a["classified"], a["resumes"] = None, a["resumes"] + 1
        elif kind == "classified":
            a = attempts[row["run_id"]]
            if a["classified"] is None:  # the first classification after the last start holds
                a["classified"] = row
    out = []
    for rid in order:
        a = attempts[rid]
        folder = Path(mirror) / rid
        a.update(status=None, S=None, s=None, version=None, end=None)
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
                if end["status"] == "nonfinite":
                    s, version = INF, None
                a.update(S=per, s=s, version=version)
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
                 reached=None if a["s"] is None else a["s"] < INF, version=a["version"])
    return [table[p] for p in sorted(table)]


def finished_points(attempts):
    """{point: (S, version, run_id)} of the seed-1 LR point runs whose last attempt finished."""
    last = {}
    for a in attempts:
        if a["role"] == "point":
            last[a["point"]] = a
    return {p: (a["s"], a["version"], a["run_id"]) for p, a in last.items() if a["status"] in FINISHED}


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


def plan(g, attempts):
    """The next step of the group from its attempts (rebuild): a dict with kind "run" (a new attempt), "resume" (the
    same run_id), or "stop" with state done, ask or unreached. Raises ToolError for an attempt not classified yet."""
    table = point_table(g, attempts)
    stop = dict(kind="stop", table=table, marks=[], selected=None)
    unclassified = [a["run_id"] for a in attempts if a["status"] is None]
    if unclassified:
        raise C.ToolError(f"runs without end.json and not classified: {unclassified}")
    bad = [(a["run_id"], a["status"]) for a in attempts if a["status"] not in FINISHED + ("interrupted",)]
    if bad:
        return dict(stop, state="ask", reason=f"request sec. 2.3: runs ended {bad}; the group does not go on by itself")
    by_key = {}
    for a in attempts:
        by_key.setdefault(_key(a), []).append(a)

    def step(role, point, index=None, **kw):
        """The run of a key: its last attempt again (resume), the next attempt (restart), or the first."""
        tries = by_key.get((role, point if role == "point" else None, index), [])
        if tries and tries[-1]["status"] in FINISHED:
            return None
        kw = dict(kw)
        if tries and g["on_interrupted"] == "resume":
            last = tries[-1]
            return dict(kind="resume", role=role, point=point, index=index, run_id=last["run_id"], run=last["run"],
                        settings_sha256=last["settings_sha256"], attempt=last["attempt"], table=table,
                        reason=f"{last['run_id']} was interrupted; on_interrupted resume")
        attempt = 1 + max([a["attempt"] for a in tries], default=0)
        reason = kw.pop("reason")
        run = make_run(g, role, point, attempt=attempt, index=index, **kw)
        if tries:
            reason += f"; {tries[-1]['run_id']} was interrupted: restart as attempt {attempt}"
        return dict(kind="run", role=role, point=point, index=index, attempt=attempt, run=run, table=table,
                    reason=reason)

    R = finished_points(attempts)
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
    common = g["seed2_common_tokens"]
    max2 = math.ceil(common / g["batch_tokens"]) if common is not None else g["token_cap"] // g["batch_tokens"]
    d = step("seed2", p, max_steps=max2, version=version,
             reason=f"rule 8: seed 2 at the selected point {p} ({version}); "
             + (f"seed2_common_tokens {common}" if common is not None else "no 1.5x rule"))
    if d is not None:
        d.update(cap=dict(rule_applied=False, max_steps=max2, decided_by="seed2_common_tokens" if common is not None
                          else "token_cap"), selected=selected, marks=marks)
        return _check_order(d, by_key)
    for i, m in enumerate(g["after_selection"]):
        cap = cap_rule(g, R, g["cap_after_selection"])
        d = step("after", p, index=i, max_steps=cap["max_steps"],
                 reason=f"rule 9: after_selection x{m!r} at the selected point {p}")
        if d is not None:
            d.update(cap=cap, selected=selected, marks=marks)
            return _check_order(d, by_key)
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


# ----------------------------------------------------------------------------- adaptive_matches (rule 11)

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


def adaptive_matches(line3_groups):
    """Rule 11: line3_groups is a list of {"group": group, "points": finished_points}. True when, in every group, the
    adaptive rule selects the point of least S over all its points (the 8 and the added ones)."""
    per, ok = [], True
    for x in line3_groups:
        R = x["points"]
        least = best_point(R)
        walk, why = adaptive_walk(R)
        same = walk is not None and walk == least
        ok = ok and same
        per.append(dict(group_id=x["group"]["group_id"], batch_tokens=x["group"]["batch_tokens"], least_point=least,
                        adaptive_point=walk, same=same, why=why))
    return dict(matches=ok, per_batch=per)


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

def write_state(gdir, g, state, reason, *, marks=(), selected=None, gpu=None, process=None):
    old = C.read_json(gdir / "state.json") if (gdir / "state.json").is_file() else {}
    rec = dict(group_id=g["group_id"], state=state, reason=reason, marks=list(marks), selected=selected,
               gpu=gpu if gpu is not None else old.get("gpu"), updated_at=C.iso(), process=process)
    C.write_checked(gdir / "state.json", C.json_text(rec))
    return rec


def _jsonable(d):
    """A decision for plan.jsonl: +inf as null (strict JSON)."""
    out = {k: v for k, v in d.items() if k not in ("table",)}
    out["table"] = d.get("table")
    sel = out.get("selected")
    if sel is not None and sel.get("S") == INF:
        out["selected"] = dict(sel, S=None)
    return out


def record_decision(g, mirror, d, *, process, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    """A decided run's row in plan.jsonl, with its run_id and the SHA-256 of its checked settings (which its
    config.json must have); returns the run."""
    checked = T.validate_run(d["run"], seq_len, val_class_seqs)
    used = [name for name in ("config.json", "end.json") if (Path(mirror) / checked["run_id"] / name).exists()]
    if used:  # another group with the same run_id_format, or an old run: its records must not be written over
        raise C.ToolError(f"{checked['run_id']} has records on the mirror already ({used}); a new run never takes "
                          "the name of one that ran")
    C.append_checked(group_dir(mirror, g["group_id"]) / "plan.jsonl", dict(
        _jsonable(d), run_id=d["run"]["run_id"], settings_sha256=T.run_settings_sha256(checked), process=process,
        at=C.iso()))
    return d["run"]


def main(argv=None, *, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS, restore_check="first", gpu=None,
         now=None):
    """The command line. seq_len, val_class_seqs, restore_check, gpu ((name, kind) in place of the device's) and now
    are for the tests only; the command line cannot set them. Returns the process's exit code."""
    ap = argparse.ArgumentParser(description="exp07 part 3a: the runs of one group in one process")
    ap.add_argument("--group", required=True, help="group.json (keys: see GROUP_KEYS)")
    ap.add_argument("--out-dir", required=True, help="the runs' local folders are made in it")
    ap.add_argument("--mirror-dir", required=True, help="the mirror (Drive): the runs' copies and groups/<group_id>/")
    ap.add_argument("--on-nonfinite", required=True, choices=("stop_process", "next_run"))
    ap.add_argument("--resume-every", required=True, choices=("ckpt", "none"))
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
    name, kind = current_gpu() if gpu is None else gpu
    runtime = C.runtime_id(create=True)
    C.append_checked(gdir / "plan.jsonl", dict(
        kind="process_start", process=process, at=C.iso(), runtime_id=runtime, boot_id=C.boot_id(), gpu_name=name,
        gpu_kind=kind, argv=list(sys.argv if argv is None else argv), out_dir=str(Path(args.out_dir).resolve()),
        group_sha256=C.sha256_bytes(raw), code_sha256=C.sha256_file(Path(__file__))))

    def refuse(why, extra=None):
        C.append_checked(gdir / "plan.jsonl", dict(kind="refused", process=process, at=C.iso(), reason=why,
                                                   **({"record": extra} if extra else {})))
        print(f"exp07_group: refused: {why}", file=sys.stderr)
        return 2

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
    try:
        attempts = rebuild(g, mirror)
        classify_pending(g, mirror, attempts, now=now, current_runtime=runtime, process=process)
        first = plan(g, attempts)
    except C.Refused as e:
        return refuse(str(e))
    if first["kind"] == "stop":
        write_state(gdir, g, first["state"], first["reason"], marks=first["marks"], selected=first["selected"],
                    gpu=state.get("gpu"), process=process)
        C.append_checked(gdir / "plan.jsonl", dict(_jsonable(first), process=process, at=C.iso()))
        print(f"exp07_group: {g['group_id']} is {first['state']}: {first['reason']}")
        return 0
    runs, resume_from = [], None
    if first["kind"] == "resume":
        state_path = Path(mirror) / first["run_id"] / "resume" / "state.pt"
        if not state_path.is_file():
            write_state(gdir, g, "ask", f"{first['run_id']} was interrupted and on_interrupted is resume, but the "
                        f"mirror has no resume state at {state_path}", gpu=state.get("gpu"), process=process)
            return refuse(f"no resume state at {state_path} for {first['run_id']}")
        cfg = C.read_json(Path(mirror) / first["run_id"] / "config.json")
        if cfg.get("settings_sha256") != first["settings_sha256"]:
            return refuse(f"{first['run_id']}: the mirror's config.json is not the decided run")
        runs, resume_from = [first["run"]], state_path
        C.append_checked(gdir / "plan.jsonl", dict(_jsonable(first), process=process, at=C.iso(),
                                                   state=str(state_path)))
    write_state(gdir, g, "running", "a process runs the group's next runs", gpu=gpu_rec, process=process)
    decided_here = [first["run_id"]] if first["kind"] == "resume" else []

    def next_run(done):
        """Rule 12: the next run from the mirror's records only (done, the process's own ends, is not used)."""
        d = plan(g, rebuild(g, mirror))
        if d["kind"] == "stop":
            write_state(gdir, g, d["state"], d["reason"], marks=d["marks"], selected=d["selected"], process=process)
            C.append_checked(gdir / "plan.jsonl", dict(_jsonable(d), process=process, at=C.iso()))
            return None
        if d["kind"] == "resume":  # a resume is only the first run of a process
            raise C.ToolError(f"{d['run_id']} needs a resume in the middle of a process: {d['reason']}")
        decided_here.append(d["run"]["run_id"])
        return record_decision(g, mirror, d, process=process, seq_len=seq_len, val_class_seqs=val_class_seqs)

    runs_file = gdir / f"process_{process}.runs.json"
    C.write_checked(runs_file, C.json_text(runs))
    targv = ["--runs", str(runs_file), "--out-dir", args.out_dir, "--on-nonfinite", args.on_nonfinite,
             "--resume-every", args.resume_every, "--mirror-dir", str(mirror)]
    if args.no_compile:
        targv.append("--no-compile")
    if resume_from is not None:
        targv += ["--resume-from", str(resume_from)]
    code, stopped, error = 0, None, None
    try:
        res = T.main(targv, next_run=next_run, seq_len=seq_len, val_class_seqs=val_class_seqs,
                     restore_check=restore_check)
        stopped = res.stopped
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        stopped = f"exit {code}"
    except BaseException as e:  # noqa: BLE001 - recorded, then the process ends as a tool error
        code, error = C_TOOL_ERROR, "".join(traceback.format_exception(e))
        traceback.print_exc()
    end_row = dict(kind="process_end", process=process, at=C.iso(), exit_code=code, stopped=stopped, error=error)
    try:
        attempts = rebuild(g, mirror)
        for a in attempts:
            if a["status"] is None and a["run_id"] in decided_here:
                C.append_checked(gdir / "plan.jsonl", dict(own_end(a["run_id"], args.out_dir, code), process=process,
                                                           at=C.iso()))
        attempts = rebuild(g, mirror)
        d = plan(g, attempts)
        if d["kind"] == "stop":
            write_state(gdir, g, d["state"], d["reason"], marks=d["marks"], selected=d["selected"], process=process)
        else:
            write_state(gdir, g, "running", f"the process ended with exit code {code}; next: {d['reason']}",
                        process=process)
    except Exception as e:  # noqa: BLE001 - the end row says why the state could not be written
        end_row["state_error"] = repr(e)
    C.append_checked(gdir / "plan.jsonl", end_row)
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
