"""exp07 TODO5 (todo/todo5.md, approved 2026-12-26 06:34 EST; the part 15a request of 2026-12-26, sec. 2): the groups,
runs and checkpoints todo5 reads from production's records, and the estimate plan. Reads only; writes no file.

Production's Drive folder (todo4.md "記録", todo4_items.INPUT_FILES): <root>/todo4/groups/<group_id>/ (group.json,
state.json), <root>/todo4/<run_id>/ (config.json, end.json, val.jsonl, ckpt_index.jsonl, mirror_log.jsonl, ckpt/),
<root>/todo4/decisions/<name>.json (the value under "value", as todo4_run.read_decisions reads it) and
<root>/todo3/decisions/target.json; <root> is MyDrive/optim-cbs/exp07.

  read_groups: each line's groups from decisions/rule13_l<line>.json's added batches (todo4_items.line_batches), with
    group.json and state.json. ValueError (stop and consult) for a missing or consulting rule 13, a missing group, a
    production group outside them, a group.json of another line or batch, or a state other than done or unreached.
  required_runs: todo5 図Bの推定 1 and 4 (1)-(5): line 3 at 262,144 seed 2, line 3 at 65,536 seed 2, line 2 at 262,144
    seed 2, line 1 at 262,144 seed 2, then the seed-1 runs of the selected points at 262,144 (lines 3, 2, 1).
  appendix_runs: 4 (6): 524,288 (lines 3, 2, 1), 131,072 (3, 2, 1), 65,536 (2, 1), then the added batches, 1,048,576
    before 32,768, each over lines 3, 2, 1 (the request's order); seed 2 only; a group unreached or without seed 2 is
    skipped with its reason.
  run_checkpoints: 1's "全部の保存点": the rows of ckpt_index.jsonl at ckpt/step<7 digits>.pt of their own step, whose
    file is there, whose last mirror_log.jsonl row is ok with the same SHA-256, whose step is in no other row and whose
    tokens are step x batch_tokens; the others excluded with their reason (ckpt/pre_resume<n>/ included). kinds: grid4
    (train_exp07.grid_steps(B, max_steps, 4), the sqrt(2) grid), grid8 (the 2x grid), common (config's common_step),
    last (end.json's steps).
  estimate_plan: the plan F16 reads (format exp07-todo5-plan-1), and consult: the required runs with an excluded
    checkpoint (todo5: consult before estimating such a run).
  run_records: a run's config.json, end.json, val.jsonl and ckpt_index.jsonl rows, with their paths and SHA-256.
  cd_lookup: the values at a FOR_CD path of an output (the summary checks the items of the change log's requirements
    by these paths).
"""
import importlib.util
import json
import math
import re
import sys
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


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
I4 = _load("todo4_items", "exp07_todo4_items")

GROUP = "exp07-todo5"
MAIN_BATCH = 262144
LINE3_SMALL = 65536
TARGET_DELTAS = (0.02, 0.05, 0.1)  # todo5 図Aの解析 1: L* + 0.02, + 0.05, + 0.1
N_RESAMPLE = 10000
STEP_MIN_DRAW = 100  # todo5 図Bの解析 2: points at step >= 100
FIRST_CHECK_REL = 1e-3  # todo5 図Bの推定 5
PLAN_FORMAT = "exp07-todo5-plan-1"
KINDS = ("grid4", "grid8", "common", "last")
TODO4 = "todo4"
TARGET_FILE = I4.INPUT_FILES["target"]  # todo3/decisions/target.json and its SHA-256
_CKPT_FILE = re.compile(r"ckpt/step([0-9]{7})\.pt")

# todo5 図Bの推定 4: (order, line, batch, seed) of the required runs
REQUIRED = ((1, 3, MAIN_BATCH, 2), (2, 3, LINE3_SMALL, 2), (3, 2, MAIN_BATCH, 2), (4, 1, MAIN_BATCH, 2),
            (5, 3, MAIN_BATCH, 1), (5, 2, MAIN_BATCH, 1), (5, 1, MAIN_BATCH, 1))
APPENDIX_BASE = ((524288, (3, 2, 1)), (131072, (3, 2, 1)), (65536, (2, 1)))
APPENDIX_ADDED = (I4.ADD_HIGH, I4.ADD_LOW)
LINE_ORDER = (3, 2, 1)


def todo4_dir(root):
    return Path(root) / TODO4


def run_dir(root, run_id):
    return todo4_dir(root) / run_id


def decision_path(root, name):
    return todo4_dir(root) / "decisions" / f"{name}.json"


def read_decision(root, name):
    """(value, path, SHA-256) of decisions/<name>.json, or (None, path, None) when the file is not there."""
    path = decision_path(root, name)
    if not path.is_file():
        return None, path, None
    doc = C.read_json(path)
    if not isinstance(doc, dict) or "value" not in doc:
        raise ValueError(f"decisions/{name}.json has no value")
    return doc["value"], path, C.sha256_file(path)


# ----------------------------------------------------------------------------- the groups

def read_groups(root):
    """The groups of lines 1 to 3 (sorted by line, then batch), each a dict of line, batch, group_id, state, marks,
    selected, result, polar, mu, batch_tokens (group.json's), and the SHA-256 of group.json and state.json."""
    groups_root = todo4_dir(root) / "groups"
    out, expected = [], set()
    for line in sorted(I4.LINES):
        value, _, _ = read_decision(root, f"rule13_l{line}")
        if value is None:
            raise ValueError(f"decisions/rule13_l{line}.json is not there: line {line}'s groups are not known")
        if value.get("consult"):
            raise ValueError(f"decisions/rule13_l{line}.json has a non-empty consult: stop and consult")
        added = value.get("added")
        if not isinstance(added, list):
            raise ValueError(f"decisions/rule13_l{line}.json's added is not a list")
        polar, mu = I4.LINES[line]
        for batch in I4.line_batches(line, added):
            gid = I4.group_id(line, batch)
            expected.add(gid)
            gdir = groups_root / gid
            if not (gdir / "group.json").is_file() or not (gdir / "state.json").is_file():
                raise ValueError(f"groups/{gid}: group.json or state.json is not there")
            g = C.read_json(gdir / "group.json")
            if g.get("polar") != polar or g.get("mu") is None or float(g["mu"]) != mu or g.get("batch_tokens") != batch:
                raise ValueError(f"groups/{gid}/group.json: polar, mu or batch_tokens is not line {line}'s at {batch}")
            st = C.read_json(gdir / "state.json")
            if st.get("state") not in ("done", "unreached"):
                raise ValueError(f"groups/{gid}/state.json: state {st.get('state')!r} is not done or unreached")
            out.append(dict(line=line, batch=batch, group_id=gid, state=st["state"], marks=list(st.get("marks") or []),
                            selected=st.get("selected"), result=st.get("result") or {}, polar=g["polar"],
                            mu=float(g["mu"]), batch_tokens=g["batch_tokens"],
                            sha256={"group.json": C.sha256_file(gdir / "group.json"),
                                    "state.json": C.sha256_file(gdir / "state.json")}))
    if groups_root.is_dir():
        extra = sorted(d.name for d in groups_root.iterdir() if d.name.startswith(I4.PREFIX) and d.name not in expected)
        if extra:
            raise ValueError(f"groups/ has production groups outside rule 13's: {extra}")
    return sorted(out, key=lambda g: (g["line"], g["batch"]))


def _by_key(groups):
    return {(g["line"], g["batch"]): g for g in groups}


def seed1_run_id(g):
    """The selected point's seed-1 run: the row of result.points at result.selected.point (its last attempt),
    checked to be result.selected.run_id."""
    sel = (g["result"] or {}).get("selected")
    if not sel:
        raise ValueError(f"{g['group_id']}: result.selected is not there")
    rows = [p for p in g["result"].get("points") or [] if p.get("point") == sel.get("point")]
    if len(rows) != 1:
        raise ValueError(f"{g['group_id']}: result.points has {len(rows)} rows at the selected point")
    if rows[0].get("run_id") != sel.get("run_id"):
        raise ValueError(f"{g['group_id']}: the selected point's row of result.points is not result.selected.run_id")
    return rows[0]["run_id"]


def seed2_run_id(g):
    s2 = (g["result"] or {}).get("seed2")
    return None if not s2 else s2.get("run_id")


def required_runs(groups):
    """todo5 図Bの推定 1 and 4 (1)-(5): rows of index (1..7), order (todo5's number), role "required", line, batch,
    seed, run_id and group_id. ValueError for a group not done, or without seed 2 or its selected point."""
    by = _by_key(groups)
    rows = []
    for i, (order, line, batch, seed) in enumerate(REQUIRED, start=1):
        g = by.get((line, batch))
        if g is None or g["state"] != "done":
            raise ValueError(f"the required group of line {line} at {batch} is not done")
        rid = seed2_run_id(g) if seed == 2 else seed1_run_id(g)
        if rid is None:
            raise ValueError(f"{g['group_id']}: no seed-2 run")
        rows.append(dict(index=i, order=order, role="required", line=line, batch=batch, seed=seed, run_id=rid,
                         group_id=g["group_id"]))
    return rows


def appendix_runs(groups):
    """todo5 図Bの推定 1 and 4 (6): {rows, skipped}; rows as required_runs' (order 6, role "appendix", seed 2)."""
    by = _by_key(groups)
    keys = [(line, b) for b, lines in APPENDIX_BASE for line in lines]
    keys += [(line, b) for b in APPENDIX_ADDED for line in LINE_ORDER if (line, b) in by]
    rows, skipped = [], []
    for line, batch in keys:
        g = by.get((line, batch))
        if g is None:
            raise ValueError(f"no group of line {line} at {batch}")
        if g["state"] == "unreached":
            skipped.append(dict(line=line, batch=batch, group_id=g["group_id"], reason="the group is unreached"))
            continue
        rid = seed2_run_id(g)
        if rid is None:
            skipped.append(dict(line=line, batch=batch, group_id=g["group_id"], reason="the group has no seed-2 run"))
            continue
        rows.append(dict(index=len(rows) + 1, order=6, role="appendix", line=line, batch=batch, seed=2, run_id=rid,
                         group_id=g["group_id"]))
    return dict(rows=rows, skipped=skipped)


# ----------------------------------------------------------------------------- a run's checkpoints and records

def run_checkpoints(run_dir_):
    """The run's checkpoints (todo5 図Bの推定 1): included (step order) and excluded (with reasons), and the run's
    batch_tokens, max_steps, common_step and last step."""
    rd = Path(run_dir_)
    cfg = C.read_json(rd / "config.json")["run"]
    end = C.read_json(rd / "end.json")
    B, max_steps, common, last = cfg["batch_tokens"], cfg["max_steps"], cfg.get("common_step"), end["steps"]
    g4, g8 = set(T.grid_steps(B, max_steps, 4)), set(T.grid_steps(B, max_steps, 8))
    index = C.read_jsonl(rd / "ckpt_index.jsonl")
    mirror = {}
    for row in C.read_jsonl(rd / "mirror_log.jsonl"):
        mirror[row.get("file")] = row  # the last row of each file
    steps = {}
    for row in index:
        steps[row.get("step")] = steps.get(row.get("step"), 0) + 1
    included, excluded = [], []
    for row in index:
        f, step = row.get("file"), row.get("step")
        m = _CKPT_FILE.fullmatch(f) if isinstance(f, str) else None
        mrow = mirror.get(f)
        if isinstance(f, str) and f.startswith("ckpt/pre_resume"):
            why = "under ckpt/pre_resume<n>/ (set aside by a resume)"
        elif m is None or int(m.group(1)) != step:
            why = "file is not ckpt/step<7 digits>.pt of its own step"
        elif not (rd / f).is_file():
            why = "the file is not there"
        elif mrow is None or mrow.get("result") != "ok":
            why = "the last mirror_log.jsonl row of the file is not ok"
        elif mrow.get("sha256") != row.get("sha256"):
            why = "the last mirror_log.jsonl row's sha256 is not ckpt_index.jsonl's"
        elif steps[step] != 1:
            why = "the step has more than one row"
        elif row.get("tokens") != step * B:
            why = "tokens is not step x batch_tokens"
        else:
            kinds = [k for k, ok in (("grid4", step in g4), ("grid8", step in g8), ("common", step == common),
                                     ("last", step == last)) if ok]
            included.append(dict(step=step, tokens=row["tokens"], file=f, ckpt=str(rd / f), sha256=row["sha256"],
                                 kinds=kinds))
            continue
        excluded.append(dict(step=step, file=f, reason=why))
    included.sort(key=lambda r: r["step"])
    return dict(run_id=rd.name, batch_tokens=B, max_steps=max_steps, common_step=common, last_step=last,
                included=included, excluded=excluded)


def estimate_plan(root, runs, out_root):
    """The estimate plan: rows in the order of runs, each run's included checkpoints by step, and consult (the
    required runs with an excluded checkpoint)."""
    rows, consult, excluded = [], [], []
    for r in runs:
        rd = run_dir(root, r["run_id"])
        ck = run_checkpoints(rd)
        if ck["excluded"]:
            excluded.append(dict(run_id=r["run_id"], role=r["role"], excluded=ck["excluded"]))
            if r["role"] == "required":
                consult.append(dict(run_id=r["run_id"], excluded=ck["excluded"]))
        for c in ck["included"]:
            rows.append(dict(run_id=r["run_id"], line=r["line"], batch=r["batch"], seed=r["seed"], role=r["role"],
                             step=c["step"], tokens=c["tokens"], kinds=c["kinds"], ckpt=c["ckpt"],
                             ckpt_sha256=c["sha256"], val_jsonl=str(rd / "val.jsonl"),
                             out_prefix=str(Path(out_root) / r["run_id"] / f"step{c['step']:07d}")))
    return dict(format=PLAN_FORMAT, rows=rows, consult=consult, excluded=excluded)


RECORD_FILES = ("config.json", "end.json", "val.jsonl", "ckpt_index.jsonl")


def run_records(root, run_id):
    """A run's records: config (config.json), end (end.json), val_rows, ckpt_index, with paths and SHA-256."""
    rd = run_dir(root, run_id)
    for name in ("config.json", "end.json", "val.jsonl"):
        if not (rd / name).is_file():
            raise ValueError(f"{run_id}: {name} is not there")
    return dict(run_id=run_id, dir=rd, config=C.read_json(rd / "config.json"), end=C.read_json(rd / "end.json"),
                val_rows=C.read_jsonl(rd / "val.jsonl"), ckpt_index=C.read_jsonl(rd / "ckpt_index.jsonl"),
                paths={n: str(rd / n) for n in RECORD_FILES},
                sha256={n: C.sha256_file(rd / n) for n in RECORD_FILES if (rd / n).is_file()})


# ----------------------------------------------------------------------------- FOR_CD paths

def _match(item, sel):
    return isinstance(item, dict) and all(str(item.get(k)) == v for k, v in sel)


def cd_lookup(doc, path):
    """The values at path in doc: segments separated by "/", each a key, "*" (every element of a list or value of a
    dict, at least one), "*[k=v,...]" (every list element whose fields k are v, at least one: the point rows that have
    an estimate, for example) or "[k=v,...]" (the one list element whose fields k are v). Fields compare as strings.
    KeyError naming the segment when a value is not there."""
    found = [doc]
    for seg in path.split("/"):
        nxt = []
        for x in found:
            if seg == "*":
                items = list(x.values()) if isinstance(x, dict) else (list(x) if isinstance(x, list) else [])
                if not items:
                    raise KeyError(f"{path}: nothing under * ({seg})")
                nxt += items
            elif seg.startswith("*[") and seg.endswith("]"):
                sel = [tuple(p.split("=", 1)) for p in seg[2:-1].split(",")]
                hit = [it for it in (x if isinstance(x, list) else []) if _match(it, sel)]
                if not hit:
                    raise KeyError(f"{path}: no element matches {seg}")
                nxt += hit
            elif seg.startswith("[") and seg.endswith("]"):
                sel = [tuple(p.split("=", 1)) for p in seg[1:-1].split(",")]
                hit = [it for it in (x if isinstance(x, list) else []) if _match(it, sel)]
                if len(hit) != 1:
                    raise KeyError(f"{path}: {len(hit)} elements match {seg}")
                nxt += hit
            else:
                if not isinstance(x, dict) or seg not in x:
                    raise KeyError(f"{path}: no key {seg}")
                nxt.append(x[seg])
        found = nxt
    return found


def check_for_cd(out_dir, for_cd):
    """Every FOR_CD path of out_dir's files found (KeyError otherwise); returns the number of values found."""
    n = 0
    for entries in for_cd.values():
        for name, path in entries:
            n += len(cd_lookup(json.loads((Path(out_dir) / name).read_text()), path))
    return n


def finite_positive(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
