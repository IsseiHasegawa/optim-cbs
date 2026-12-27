"""exp07 TODO5's Figure B analysis (todo/todo5.md 図Bの解析 1 to 8; the part 15a request of 2026-12-26, sec. 5): the
table of every estimated point, the excluded points, s_d of the runs that diverged after the target, the window means
of design B v3 sec. 12.2, descriptions 1 and 2, the points P1 and P2 with their materials, line 1's smallest singular
values, Figure B and its appendix, and the files Figures C and D read.

    python -u todo5_figb.py analyze --root <MyDrive/optim-cbs/exp07> --estimates <todo5/estimates> --figa <figA output>
        --out <new folder> --scope {line3,all}
    python -u todo5_figb.py compare-line3 --partial <scope line3 output> --full <scope all output> --out <json>

No GPU. The screen shows the status, counts and the files written with their SHA-256, never a value. Every exception's
text names run_ids, steps, keys and files only. Values that do not exist or cannot be determined are null with a
reason; +inf and nan are written as figb_estimate.jsonable writes them.
"""
import argparse
import importlib.util
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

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
FE = _load("figb_estimate", "exp07_figb_estimate")
I4 = _load("todo4_items", "exp07_todo4_items")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")

INF = math.inf
FORMAT = "exp07-todo5-figB-1"
SCOPES = ("line3", "all")
BND = "bnd_tau0p9"
MAIN_LINES = (3, 1, 2)  # the order of the main runs (todo5 図Bの推定 4)
LEGEND = FA.LEGEND
COLORS = FA.COLORS
DRAW_KINDS = ("grid4", "common", "last")
# The point table's values: name -> path in composites (todo5 図Bの解析 1; request 5.2: every version).
VALUE_PATHS = {}
for _ver in FE.VERSIONS:
    for _kind in ("A", "A2"):
        for _side in FE.SIDES:
            VALUE_PATHS[f"{_ver}_{_kind}_{_side}"] = ("versions", _ver, _kind, _side)
for _side in FE.B_SIDES:
    VALUE_PATHS[f"B_{_side}"] = ("B", _side)
for _side in FE.SIDES:
    VALUE_PATHS[f"naganuma_{_side}"] = ("naganuma", _side)
VALUE_PATHS["ceiling"] = ("ceiling",)
WINDOW_VERSIONS = ("main_A_U", "main_A_U_nokappa", "naganuma_U")  # todo5 図Bの解析 3 の 版
PER_LINE_FILE = {3: "l3", 2: "l2", 1: "l1"}

FOR_CD_ALL = {
    "2": [("figB_points.json", "runs/*/points/*[status=estimated]/values/main_A_U/token"),
          ("figB_points.json", "runs/*/points/*[status=estimated]/values/main_A_U/nonfinite"),
          ("figB_points.json", "runs/*/points/*[status=estimated]/values/main_A_U/nonpositive"),
          ("figB_points.json", "runs/*/points/*/drawn"), ("figB_points.json", "runs/*/points/*/excluded_reasons"),
          ("figB_windows.json", "lines/*/main"), ("figB_windows.json", "lines/*/T_a"),
          ("figB_windows.json", "common"), ("figB_divergence.json", "runs")],
    "4": [("figB_points.json", "runs/*/points/*[status=estimated]/values/naganuma_U")],
    "7": [("figB_points.json", "runs/*/points/*[status=estimated]/values/naganuma_U/nonfinite")],
    "8": [("figB_points.json", f"runs/[line=3,batch={b},seed=2]/points/*[status=estimated]/values/{v}")
          for b in (I5.LINE3_SMALL, I5.MAIN_BATCH) for v in ("ceiling", "main_A_L", "B_U")],
    "9": [("figB_windows.json", f"lines/[line={l}]/main/versions/{v}") for l in (2, 3) for v in WINDOW_VERSIONS]
         + [("figB_P.json", "lines/[line=3]/P1"), ("figB_P.json", "lines/[line=3]/P2")],
    "10": [("figB_P.json", "lines/*/P1/items"), ("figB_P.json", "lines/*/P2/items"),
           ("figB_P.json", "lines/*/P1/copies"), ("figB_P.json", "lines/*/P2/copies")],
}
FOR_CD_LINE3 = {
    "2": FOR_CD_ALL["2"][:6] + [("figB_windows.json", "lines/*/T_a"), ("figB_divergence.json", "runs")],
    "4": FOR_CD_ALL["4"], "7": FOR_CD_ALL["7"], "8": FOR_CD_ALL["8"],
    "9": [("figB_windows.json", f"lines/[line=3]/main/versions/{v}") for v in WINDOW_VERSIONS]
         + [("figB_P.json", "lines/[line=3]/P1"), ("figB_P.json", "lines/[line=3]/P2")],
    "10": FOR_CD_ALL["10"],
}


def num(x):
    """A composite value as figb_estimate.jsonable wrote it, back to a float."""
    if isinstance(x, dict):
        if x.get("nan"):
            return math.nan
        if x.get("infinite"):
            return -INF if x.get("sign") == "negative" else INF
        raise ValueError("not a composite number")
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("not a composite number")
    return float(x)


def nonfinite(x):
    """Request 5.2: not a positive finite number (+inf, 0, nan and negative included)."""
    return x is None or not (math.isfinite(x) and x > 0)


def fnum(x):
    """A value of Figure A's files: None stays None, the jsonable forms become floats."""
    return None if x is None else num(x)


def get(d, path):
    for k in path:
        d = d[k]
    return d


# ----------------------------------------------------------------------------- inputs

def check_sha_file(prefix):
    """The files <prefix>.sha256.json names, each there with its SHA-256: (kind, files) with kind "estimate" (.json
    and .pt) or "nonfinite_weights", or (None, reason)."""
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    if not sha_file.is_file():
        return None, "no .sha256.json (not estimated)"
    shas = json.loads(sha_file.read_text())
    for name, sha in shas.items():
        f = prefix.parent / name
        if not f.is_file() or C.sha256_file(f) != sha:
            return None, f"{name} is not there with the SHA-256 of {sha_file.name}"
    names = set(shas)
    if prefix.name + ".nonfinite.json" in names:
        return "nonfinite_weights", shas
    if {prefix.name + ".json", prefix.name + ".pt"} <= names:
        return "estimate", shas
    return None, f"{sha_file.name} names neither the estimate nor .nonfinite.json"


def read_figa(figa):
    """Figure A's three files, checked against its manifest."""
    figa = Path(figa)
    man = json.loads((figa / "manifest.json").read_text())
    out, inputs = {}, []
    for name in ("figA_groups.json", "figA_lines.json", "figA_ratios.json"):
        sha = C.sha256_file(figa / name)
        if man["outputs"].get(name) != sha:
            raise ValueError(f"figA {name}: SHA-256 is not the manifest's")
        out[name] = json.loads((figa / name).read_text())
        inputs.append(dict(path=f"figA/{name}", sha256=sha))
    inputs.append(dict(path="figA/manifest.json", sha256=C.sha256_file(figa / "manifest.json")))
    return out, inputs


def runs_of(groups, scope):
    req = I5.required_runs(groups)
    if scope == "line3":
        return [r for r in req if r["order"] in (1, 2)], []
    app = I5.appendix_runs(groups)
    return req + app["rows"], app["skipped"]


def point_values(comps):
    out = {}
    factor = comps["bnd_factors"][BND]
    kap = num(comps["kappa_w"])
    for name, path in VALUE_PATHS.items():
        e = get(comps, path)
        tok = num(e["token"])
        out[name] = dict(token=tok, bnd_tau0p9=tok * factor, nonfinite=nonfinite(tok), infinite=bool(e["infinite"]),
                         nonpositive=e.get("nonpositive"))
    for side in FE.SIDES:
        tok = out[f"main_A_{side}"]["token"] / kap
        out[f"main_A_{side}_nokappa"] = dict(token=tok, bnd_tau0p9=tok * factor, nonfinite=nonfinite(tok),
                                             infinite=out[f"main_A_{side}"]["infinite"], nonpositive=None)
    return out


def read_run(root, estimates, r):
    """A run's checkpoints and their estimates: the run record with its point rows (no drawing decision yet)."""
    rd = I5.run_dir(root, r["run_id"])
    ck = I5.run_checkpoints(rd)
    rec = I5.run_records(root, r["run_id"])
    if rec["config"]["run"]["warmup_steps"] != 0:
        raise ValueError(f"{r['run_id']}: config.json's warmup_steps is not 0 (todo5 図Bの解析 2)")
    points, inputs = [], []
    for c in ck["included"]:
        prefix = Path(estimates) / r["run_id"] / f"step{c['step']:07d}"
        kind, info = check_sha_file(prefix)
        row = dict(run_id=r["run_id"], step=c["step"], tokens=c["tokens"], kinds=c["kinds"], status=None,
                   values=None, val_loss_raw=None, K=None, kappa_w=None, files=None, drawn=False,
                   excluded_reasons=[], band_to_top=False)
        if kind is None:
            if r["role"] == "required":
                raise ValueError(f"{r['run_id']} step {c['step']}: the estimate is missing ({info}); a required run's "
                                 "estimates must all be there")
            row.update(status="not_estimated", why=info)
            points.append(row)
            continue
        for name, sha in sorted(info.items()):
            inputs.append(dict(path=f"estimates/{r['run_id']}/{name}", sha256=sha))
        row["files"] = info
        if kind == "nonfinite_weights":
            row["status"] = "nonfinite_weights"
            points.append(row)
            continue
        doc = json.loads(prefix.with_name(prefix.name + ".json").read_text())
        pt = doc["point"]
        if pt["run_id"] != r["run_id"] or pt["step"] != c["step"] or pt["ckpt_sha256"] != c["sha256"]:
            raise ValueError(f"{r['run_id']} step {c['step']}: the estimate's run_id, step or ckpt_sha256 is not the "
                             "checkpoint's")
        comps = doc["composites"]
        row.update(status="estimated", values=point_values(comps), K=pt["K"], kappa_w=num(comps["kappa_w"]),
                   val_loss_raw=[v["loss"] for v in pt.get("val_raw") or [] if "extra" not in (v.get("kinds") or [])],
                   polar=comps["polar"])
        points.append(row)
    return dict(run_id=r["run_id"], line=r["line"], batch=r["batch"], seed=r["seed"], role=r["role"],
                order=r["order"], points=points, excluded_checkpoints=ck["excluded"], common_step=ck["common_step"],
                last_step=ck["last_step"]), rec, inputs


# ----------------------------------------------------------------------------- s_d (request 5.3)

def divergence(run, rec, g, L_star):
    """s_d of a run marked "目標の後の発散" in Figure A: from the first val where the run's version goes below the
    target, the last val whose raw loss lowered the running minimum (that val the first minimum; non-finite losses
    never lower it)."""
    seed_key = "seed1" if run["seed"] == 1 else "seed2"
    marked = bool((g["main"]["marks"].get("after_target_nonfinite") or {}).get(seed_key))
    out = dict(run_id=run["run_id"], line=run["line"], batch=run["batch"], seed=run["seed"], marked=marked,
               version=g["version"], first_below_step=None, s_d=None, why=None)
    if not marked:
        out["why"] = "no divergence mark in Figure A"
        return out
    v = g["version"]
    rows = sorted((r for r in rec["val_rows"] if "extra" not in r["kinds"]), key=lambda r: r["step"])
    first = next((r["step"] for r in rows if r["versions"].get(v) is not None and r["versions"][v]["loss"] < L_star),
                 None)
    if first is None:
        out["why"] = "the version never goes below the target in val.jsonl"
        return out
    best, s_d = None, first
    for r in rows:
        if r["step"] < first:
            continue
        loss = (r["versions"].get("raw") or {}).get("loss")
        if loss is None or not math.isfinite(loss):
            continue
        if best is None or loss < best:
            best, s_d = loss, r["step"]
    out.update(first_below_step=first, s_d=s_d)
    return out


def decide_drawn(run, s_d):
    for p in run["points"]:
        why = []
        if not any(k in p["kinds"] for k in DRAW_KINDS):
            why.append("not a point of the sqrt(2) grid, common_step or the last step")
        if p["step"] < I5.STEP_MIN_DRAW:
            why.append("step < 100")
        if s_d is not None and p["step"] > s_d:
            why.append("after s_d")
        if p["status"] == "nonfinite_weights":
            why.append("non-finite weights")
        elif p["status"] == "not_estimated":
            why.append("not estimated")
        elif p["values"]["main_A_U"]["nonfinite"]:
            why.append("U side is non-finite")
        p["excluded_reasons"] = why
        p["drawn"] = not why
        p["band_to_top"] = bool(p["status"] == "estimated" and not p["values"]["main_A_U"]["nonfinite"]
                                and p["values"]["main_A_L"]["nonfinite"])


# ----------------------------------------------------------------------------- the windows (request 5.4)

def value_of(p, version):
    if p["status"] != "estimated":
        return None
    v = p["values"][version]["token"]
    return None if nonfinite(v) else v


def first_drawn_tokens(run):
    """T_a: the tokens of the first sqrt(2)-grid checkpoint at step >= 100, finite or not."""
    g = [p for p in run["points"] if "grid4" in p["kinds"] and p["step"] >= I5.STEP_MIN_DRAW]
    return None if not g else min(g, key=lambda p: p["step"])["tokens"]


def window(run, E, version, s_d, T_a):
    """One version's window mean from T_a to E (todo5 図Bの解析 3 with request 5.4)."""
    out = dict(version=version, E=E, T_a=T_a, T_start=None, T_end=None, mean=None, status=None, why=None,
               n_used=0, n_excluded_nonfinite=0, marks=[], E_value=None, E_from=None)
    if E is None:
        out.update(status="undetermined", why="E is missing")
        return out
    if T_a is None:
        out.update(status="undetermined", why="no sqrt(2)-grid checkpoint at step >= 100")
        return out
    if E <= T_a:
        out.update(status="undetermined", why="E <= T_a")
        return out
    grid = sorted((p for p in run["points"] if "grid4" in p["kinds"]), key=lambda p: p["tokens"])
    inwin = [p for p in grid if T_a <= p["tokens"] <= E]
    fin = [p for p in inwin if value_of(p, version) is not None]
    out["n_excluded_nonfinite"] = len(inwin) - len(fin)
    pts = [(p["tokens"], value_of(p, version)) for p in fin]
    eq = [p for p in grid if p["tokens"] == E]
    early = False
    if eq:
        if value_of(eq[0], version) is None:
            early = True
        else:
            out.update(E_value=value_of(eq[0], version), E_from=dict(kind="checkpoint", steps=[eq[0]["step"]]))
    else:
        lo = [p for p in grid if p["tokens"] < E]
        hi = [p for p in grid if p["tokens"] > E]
        if hi:
            hp = hi[0]
        else:
            anyk = sorted((p for p in run["points"] if p["tokens"] > E), key=lambda p: p["tokens"])
            hp = anyk[0] if anyk else None
        if hp is not None and s_d is not None and hp["step"] > s_d:
            out["marks"].append("窓の端が発散の後の点に依る")
        lp = lo[-1] if lo else None
        if lp is None or hp is None or value_of(lp, version) is None or value_of(hp, version) is None:
            early = True
        else:
            x0, x1 = math.log(lp["tokens"]), math.log(hp["tokens"])
            y0, y1 = math.log(value_of(lp, version)), math.log(value_of(hp, version))
            vE = math.exp(y0 + (math.log(E) - x0) * (y1 - y0) / (x1 - x0))
            pts.append((E, vE))
            out.update(E_value=vE, E_from=dict(kind="interpolated", steps=[lp["step"], hp["step"]]))
    if early:
        out["marks"].append("窓を早く終えた")
    if not pts:
        out.update(status="undetermined", why="no finite point in the window")
        return out
    pts.sort()
    if pts[0][0] != T_a:
        out["marks"].append("窓の始まりの点が非有限")
    T_start, T_end = pts[0][0], pts[-1][0]
    out.update(T_start=T_start, T_end=T_end, n_used=len(pts) - (1 if out["E_from"] and
                                                                  out["E_from"]["kind"] == "interpolated" else 0))
    if T_end == T_start:
        out.update(status="undetermined", why="the window's length is 0")
        return out
    integral = sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in zip(pts[:-1], pts[1:]))
    out.update(status="computed", mean=integral / (T_end - T_start))
    return out


def windows(main_runs, figa_groups, s_ds):
    """Each main line's windows (3 versions), the E_1 substitute when S_2 is missing, and the common interval."""
    by_line, out = {}, []
    for line in MAIN_LINES:
        run = main_runs.get(line)
        if run is None:
            continue
        g = group_of(figa_groups, line, I5.MAIN_BATCH)
        T_a = first_drawn_tokens(run)
        E2 = fnum(g["main"]["E2"])
        s_d = s_ds.get(run["run_id"])
        rec = dict(line=line, run_id=run["run_id"], T_a=T_a, E=E2, E_reason=g["main"].get("E2_reason"),
                   main=dict(status="computed" if E2 is not None else "undetermined",
                             why=None if E2 is not None else "S_2 is missing (todo5 図Bの解析 3)",
                             versions={v: window(run, E2, v, s_d, T_a) for v in WINDOW_VERSIONS}),
                   e1_substitute=None)
        if E2 is None:
            E1 = fnum(g["main"]["E1"])
            rec["e1_substitute"] = dict(mark="窓の終わりをE1で代用", E=E1,
                                        versions={v: window(run, E1, v, s_d, T_a) for v in WINDOW_VERSIONS})
        out.append(rec)
        by_line[line] = (run, rec, s_d)
    common = None
    if len(by_line) > 1:
        Tas = {line: rec["T_a"] for line, (_, rec, _) in by_line.items()}
        Es = {line: rec["E"] for line, (_, rec, _) in by_line.items() if rec["E"] is not None}
        common = dict(T_a_by_line={str(k): v for k, v in Tas.items()}, same_T_a=len(set(Tas.values())) == 1,
                      E_end=None, lines_without_E=[l for l in by_line if l not in Es], note=None, by_line={})
        if not common["same_T_a"]:
            common.update(status="undetermined", why="T_a differs between the lines")
        elif not Es:
            common.update(status="undetermined", why="no line has E")
        else:
            Ec = min(Es.values())
            common.update(status="computed", why=None, E_end=Ec,
                          note=("lines without E left out: " + str(common["lines_without_E"]))
                          if common["lines_without_E"] else None)
            for line in Es:
                run, rec, s_d = by_line[line]
                common["by_line"][str(line)] = {v: window(run, Ec, v, s_d, rec["T_a"]) for v in WINDOW_VERSIONS}
    return out, common


def group_of(figa_groups, line, batch):
    for g in figa_groups["groups"]:
        if g["line"] == line and g["batch"] == batch:
            return g
    raise ValueError(f"figA_groups.json has no group of line {line} at {batch}")


# ----------------------------------------------------------------------------- descriptions 1 and 2 (request 5.5)

def mean_of(win_line, version):
    w = win_line["versions"][version]
    return w["mean"] if w["status"] == "computed" else None


def bcrit_of(figa_lines, line):
    for ln in figa_lines["lines"]:
        if ln["line"] == line:
            for t in ln["targets"]:
                if t["k"] == 0:
                    f = t["fits"]["main"]
                    return None if f["status"] != "fitted" else fnum(f["B_crit"])
    return None


def descriptions(win_out, common, figa_lines, figa_ratios):
    """Description 1 (line ratios) and description 2 (one common factor), for the main windows, the common interval
    and the E_1 substitute, each with the three versions."""
    wl = {w["line"]: w for w in win_out}
    rows = {"main": {l: wl[l]["main"] for l in wl}}
    if common and common.get("status") == "computed":
        rows["common_interval"] = {int(l): dict(versions=v) for l, v in common["by_line"].items()}
    if any(w["e1_substitute"] for w in win_out):
        rows["e1_substitute"] = {l: (wl[l]["e1_substitute"] or wl[l]["main"]) for l in wl}
    ratios0 = next(t for t in figa_ratios["targets"] if t["k"] == 0)["ratios"]
    d1, d2 = [], []
    for row, wins in rows.items():
        for version in WINDOW_VERSIONS:
            for a, b in ((3, 2), (2, 1)):
                fr = next(r for r in ratios0 if r["pair"] == [a, b])
                ma = mean_of(wins[a], version) if a in wins else None
                mb = mean_of(wins[b], version) if b in wins else None
                d1.append(dict(row=row, version=version, pair=[a, b], B_crit_ratio=fr.get("point"),
                               B_crit_interval=fr.get("interval"), B_crit_statement=fr.get("statement"),
                               window_ratio=None if ma is None or mb is None else ma / mb,
                               window_ratio_why=None if ma is not None and mb is not None else
                               "a window mean is not determined"))
            used, left_out = {}, []
            for line in (1, 2, 3):
                bc = bcrit_of(figa_lines, line)
                m = mean_of(wins[line], version) if line in wins else None
                if bc is None or bc == 0 or bc == INF:
                    left_out.append(dict(line=line, why="B_crit is 0, +inf or not determined"))
                elif m is None:
                    left_out.append(dict(line=line, why="the window mean is not determined"))
                else:
                    used[line] = math.log(bc / m)
            if len(used) < 2:
                d2.append(dict(row=row, version=version, status="undetermined", why="fewer than 2 lines remain",
                               log_c=None, c=None, residuals=None, left_out=left_out))
            else:
                lc = sum(used.values()) / len(used)
                d2.append(dict(row=row, version=version, status="computed", why=None, log_c=lc, c=math.exp(lc),
                               residuals={str(l): v - lc for l, v in used.items()}, left_out=left_out))
    return dict(description1=d1, description2=d2)


# ----------------------------------------------------------------------------- P1 and P2 (request 5.6)

def pick_P(run, E):
    """P1: the last sqrt(2)-grid checkpoint with tokens <= E (E missing: the run's last checkpoint of any kind); P2:
    the sqrt(2)-grid checkpoint nearest tokens_P1 / 4 in |log| (ties: fewer tokens)."""
    grid = sorted((p for p in run["points"] if "grid4" in p["kinds"]), key=lambda p: p["tokens"])
    if E is None:
        allp = sorted(run["points"], key=lambda p: p["step"])
        p1 = allp[-1] if allp else None
        why1 = None if p1 else "the run has no checkpoint"
        rule = "S_2 is missing: the run's last checkpoint"
    else:
        le = [p for p in grid if p["tokens"] <= E]
        p1 = le[-1] if le else None
        why1 = None if p1 else "no sqrt(2)-grid checkpoint with tokens <= E"
        rule = "the last sqrt(2)-grid checkpoint with tokens <= E"
    if p1 is None:
        return (None, why1, rule), (None, "P1 is not there", None)
    goal = p1["tokens"] / 4
    p2 = min(grid, key=lambda p: (abs(math.log(p["tokens"] / goal)), p["tokens"])) if grid else None
    return (p1, None, rule), (p2, None if p2 else "no sqrt(2)-grid checkpoint", "nearest tokens_P1 / 4")


def ell_min(mat, polar):
    if polar == "svd":
        return math.sqrt(mat["r"])
    return min(bk["ell"] for bk in mat["blocks"])


def tolist(x):
    return x.tolist() if isinstance(x, torch.Tensor) else x


def P_items(materials, comps, point_row):
    names = materials["run"]["names"]
    n = materials["run"]["n"]
    polar = comps["polar"]
    cm = comps["versions"]["main"]["constants"]
    mats = materials["matrices"]
    per = {}
    for name in names:
        m = mats[name]
        per[name] = dict(
            nu1=m["numerator"][str(n)]["nu"], a=cm[name]["a"], b=cm[name]["b"], rho=cm[name]["rho"],
            ell_max=cm[name]["ell_max"], ell_min=ell_min(m, polar), sv_G=tolist(m["sv_G"]), D0=m["D0"], Di=m["Di"],
            numerator={P: dict(nu=v["nu"], chosen=v["chosen"], row_tr_sqrt=v["row"]["tr_sqrt"],
                               col_tr_sqrt=v["col"]["tr_sqrt"]) for P, v in m["numerator"].items()},
            X=m["X"], Y=m["Y"], Z=m["Z"], w_s1=m["w_s1"], W_fro=m["W_fro"])
    return dict(main_A_U=point_row["values"]["main_A_U"], K_ck=point_row["step"] + 1, per_matrix=per)


def P_record(run, E, estimates, out_dir, line):
    (p1, w1, rule1), (p2, w2, rule2) = pick_P(run, E)
    rec = dict(line=line, run_id=run["run_id"], E=E)
    for tag, p, why, rule in (("P1", p1, w1, rule1), ("P2", p2, w2, rule2)):
        r = dict(rule=rule, step=None, tokens=None, items=None, copies=None, source_sha256=None, why=why)
        if p is not None:
            r.update(step=p["step"], tokens=p["tokens"])
            if p["status"] != "estimated":
                r["why"] = f"the checkpoint has no estimate ({p['status']})"
            else:
                prefix = Path(estimates) / run["run_id"] / f"step{p['step']:07d}"
                pt, js = prefix.with_name(prefix.name + ".pt"), prefix.with_name(prefix.name + ".json")
                materials = torch.load(pt, map_location="cpu", weights_only=True)
                comps = json.loads(js.read_text())["composites"]
                r["items"] = P_items(materials, comps, p)
                src = {pt.name: C.sha256_file(pt), js.name: C.sha256_file(js)}
                r["source_sha256"] = src
                copies = {}
                for f, ext in ((pt, "pt"), (js, "json")):
                    dst = out_dir / "P" / f"{PER_LINE_FILE[line]}_{tag}.{ext}"
                    copies[f"P/{dst.name}"] = dict(source=f"{run['run_id']}/{f.name}", data=f.read_bytes(),
                                                   sha256=src[f.name])
                r["copies"] = copies
        rec[tag] = r
    return rec


# ----------------------------------------------------------------------------- line 1's smallest singular values

def line1_singular(runs, estimates):
    rows = []
    for run in runs:
        if run["line"] != 1:
            continue
        for p in run["points"]:
            if p["status"] != "estimated":
                continue
            prefix = Path(estimates) / run["run_id"] / f"step{p['step']:07d}"
            materials = torch.load(prefix.with_name(prefix.name + ".pt"), map_location="cpu", weights_only=True)
            comps = json.loads(prefix.with_name(prefix.name + ".json").read_text())["composites"]
            mats = {}
            for name in materials["run"]["names"]:
                bl = materials["matrices"][name]["blocks"]
                s = [bk["s_min"] for bk in bl]
                nb = [bk["n_below"] for bk in bl]
                mats[name] = dict(s_min_min=min(s), s_min_median=float(np.median(np.array(s))),
                                  rank_min=min(bk["rank"] for bk in bl), r=materials["matrices"][name]["r"],
                                  n_below=nb, n_below_max=max(nb),
                                  rank_below_r=(comps.get("rank_below_r") or {}).get(name))
            rows.append(dict(run_id=run["run_id"], batch=run["batch"], seed=run["seed"], step=p["step"],
                             tokens=p["tokens"], matrices=mats))
    return dict(format=FORMAT, rows=rows)


# ----------------------------------------------------------------------------- the figures

def _main_runs(runs):
    return {r["line"]: r for r in runs if r["batch"] == I5.MAIN_BATCH and r["seed"] == 2 and r["role"] == "required"}


def draw_main(runs, png, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 5.0), layout="constrained")
    main = _main_runs(runs)
    seed1 = {r["line"]: r for r in runs if r["batch"] == I5.MAIN_BATCH and r["seed"] == 1}
    tops = []
    bands = []
    for line in (1, 2, 3):
        run = main.get(line)
        if run is None:
            continue
        col = COLORS[line]
        pts = sorted((p for p in run["points"] if p["drawn"]), key=lambda p: p["step"])
        if not pts:
            continue
        xs = [p["step"] for p in pts]
        ys = [p["values"]["main_A_U"]["bnd_tau0p9"] for p in pts]
        ax.plot(xs, ys, "-o", color=col, ms=4, lw=1.4, label=LEGEND[line], zorder=3)
        tops += ys
        lo = [p["values"]["main_A_L"]["bnd_tau0p9"] if not p["band_to_top"] else None for p in pts]
        bands.append((xs, ys, lo, col))
        tops += [v for v in lo if v is not None]
        if line == 3:
            nk = [p["values"]["main_A_U_nokappa"]["bnd_tau0p9"] for p in pts]
            ax.plot(xs, nk, "--", color=col, lw=0.8, zorder=2)
            tops += nk
        s1 = seed1.get(line)
        if s1 is not None:
            steps2 = set(xs)
            q = sorted((p for p in s1["points"] if p["drawn"] and p["step"] in steps2), key=lambda p: p["step"])
            if q:
                ax.plot([p["step"] for p in q], [p["values"]["main_A_U"]["bnd_tau0p9"] for p in q], "o", mfc="white",
                        mec=col, ms=5, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if tops:
        top = max(tops) * 3
        ax.set_ylim(top=top)
        for xs, ys, lo, col in bands:
            ax.fill_between(xs, ys, [top if v is None else v for v in lo], color=col, alpha=0.15, lw=0, zorder=1)
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Bound-based CBS $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$ (tokens)")
    ax.set_title("Evolution of the bound-based critical batch size (Figure B)")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, png, pdf)


def _save(fig, png, pdf):
    import matplotlib.pyplot as plt
    fig.savefig(png, dpi=300, metadata={"Software": None})
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)


APPX_VERSIONS = (("main_A_U", "A (main constants)"), ("main_A2_U", "A2"), ("B_U", "B (no constants)"),
                 ("naganuma_U", "Naganuma et al. S1 GNS"), ("lemma4_A_U", "Lemma 4 interval constants"),
                 ("lemma4_rho_ba_A_U", r"$\rho_\ell = b/a$"), ("ceiling", "ceiling"))


def draw_appendix_runs(runs, png, pdf):
    """Line 3 at 65,536 (seed 2) and the appendix groups: the main value against tokens and against the raw val loss
    (every estimated point; excluded points hollow)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
    styles = {}
    for run in runs:
        if run["seed"] != 2:
            continue
        key = (run["line"], run["batch"])
        styles[key] = dict(color=COLORS[run["line"]], marker="osD^v<>"[sorted({r["batch"] for r in runs}).index(
            run["batch"]) % 7])
        pts = sorted((p for p in run["points"] if p["status"] == "estimated"
                      and not p["values"]["main_A_U"]["nonfinite"]), key=lambda p: p["step"])
        if not pts:
            continue
        lab = f"line {run['line']}, B = {run['batch']}"
        st = styles[key]
        xs = [p["tokens"] for p in pts]
        ys = [p["values"]["main_A_U"]["bnd_tau0p9"] for p in pts]
        axs[0].plot(xs, ys, "-", color=st["color"], lw=0.8, alpha=0.7)
        for ax, xv in ((axs[0], xs), (axs[1], [p["val_loss_raw"][0] if p["val_loss_raw"] else None for p in pts])):
            for x, y, p in zip(xv, ys, pts):
                if x is None:
                    continue
                ax.plot([x], [y], st["marker"], color=st["color"], mfc=st["color"] if p["drawn"] else "white", ms=4)
        axs[0].plot([], [], st["marker"] + "-", color=st["color"], label=lab, ms=4)
    for ax in axs:
        ax.set_yscale("log")
        ax.set_ylabel(r"$B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$ (tokens)")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Training tokens")
    axs[1].set_xlabel("Validation loss of the raw weights")
    axs[1].invert_xaxis()
    if axs[0].get_legend_handles_labels()[0]:
        fig.legend(loc="outside right upper", fontsize=7)
    fig.suptitle("Bound-based CBS of the seed-2 runs at every batch (appendix; hollow: not in the main figure)")
    _save(fig, png, pdf)


def draw_appendix_versions(runs, png, pdf):
    """The main runs' versions (A, A2, B, Naganuma et al., Lemma 4, rho = b/a, ceiling) as B_bnd(0.9), with the share
    of +inf points, and the bound quantity itself (the main value in tokens)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = _main_runs(runs)
    lines = [l for l in (1, 2, 3) if l in main]
    fig, axs = plt.subplots(1, max(len(lines), 1) + 1, figsize=(4.2 * (len(lines) + 1), 5.6), layout="constrained",
                            squeeze=False)
    axs = axs[0]
    cmap = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]
    for ax, line in zip(axs, lines):
        pts = sorted((p for p in main[line]["points"] if p["status"] == "estimated"), key=lambda p: p["step"])
        for (name, lab), col in zip(APPX_VERSIONS, cmap):
            q = [(p["step"], p["values"][name]["bnd_tau0p9"]) for p in pts if not p["values"][name]["nonfinite"]]
            share = (sum(1 for p in pts if p["values"][name]["infinite"]) / len(pts)) if pts else 0.0
            if q:
                ax.plot([s for s, _ in q], [v for _, v in q], "-o", color=col, ms=2.5, lw=0.9,
                        label=f"{lab} (+inf {100 * share:.0f}%)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_ylabel(r"$B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$ (tokens)")
        ax.set_title(LEGEND[line], fontsize=9)
        if ax.get_legend_handles_labels()[0]:  # below the axes, so it covers no line
            ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, framealpha=1)
    ax = axs[-1]
    for line in lines:
        pts = sorted((p for p in main[line]["points"] if p["status"] == "estimated"
                      and not p["values"]["main_A_U"]["nonfinite"]), key=lambda p: p["step"])
        if pts:
            ax.plot([p["step"] for p in pts], [p["values"]["main_A_U"]["token"] for p in pts], "-o", ms=2.5,
                    color=COLORS[line], label=LEGEND[line])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Bound quantity $\mathfrak{B}$ (tokens, no $\tau$ factor)")
    ax.set_title(r"$\mathfrak{B}$ itself", fontsize=9)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, framealpha=1)
    _save(fig, png, pdf)


def draw_appendix_matrices(runs, estimates, png, pdf):
    """Per-matrix values (main constants, U side) of the main runs' estimated points. A point the main figure leaves
    out (drawn false, whatever the reason) is kept: its values are hollow markers and the line segments that touch it
    are dotted and fainter; a point with non-finite weights has no values and is a dotted grey vertical line at its
    step. Each panel's title gives the number of matrices in the points' composites (versions.main.per_matrix.U), or
    "up to <largest>" when the points differ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    main = _main_runs(runs)
    lines = [l for l in (1, 2, 3) if l in main]
    fig, axs = plt.subplots(1, max(len(lines), 1), figsize=(4.4 * max(len(lines), 1), 4.2), layout="constrained",
                            squeeze=False)
    kinds = set()
    for ax, line in zip(axs[0], lines):
        run = main[line]
        series, counts, no_values = {}, [], []
        for p in sorted(run["points"], key=lambda p: p["step"]):
            if p["status"] == "nonfinite_weights":
                no_values.append(p["step"])
                continue
            if p["status"] != "estimated":
                continue
            prefix = Path(estimates) / run["run_id"] / f"step{p['step']:07d}"
            comps = json.loads(prefix.with_name(prefix.name + ".json").read_text())["composites"]
            factor = comps["bnd_factors"][BND]
            per = comps["versions"]["main"]["per_matrix"]["U"]
            counts.append(len(per))
            for name, e in per.items():
                v = num(e["token"])
                if not nonfinite(v):
                    series.setdefault(name, []).append((p["step"], v * factor, bool(p["drawn"])))
        col = COLORS[line]
        for name, q in series.items():
            piece = []
            for k, (s, v, d) in enumerate(q):
                if d:
                    piece.append((s, v))
                if not d or k == len(q) - 1:
                    if len(piece) > 1:
                        ax.plot([x for x, _ in piece], [y for _, y in piece], "-", color=col, lw=0.5, alpha=0.5)
                    piece = [(s, v)] if d else []
            for (s0, v0, d0), (s1, v1, d1) in zip(q, q[1:]):
                if not (d0 and d1):
                    ax.plot([s0, s1], [v0, v1], ":", color=col, lw=0.5, alpha=0.3)
            out = [(s, v) for s, v, d in q if not d]
            if out:
                ax.plot([s for s, _ in out], [v for _, v in out], "o", color=col, mfc="white", mew=0.5, ms=2.5,
                        ls="none", gid="appendix_matrices_left_out")
            if any(d for _, _, d in q):
                kinds.add("drawn")
            if out:
                kinds.add("left_out")
        for s in no_values:
            ax.axvline(s, color="0.5", ls=":", lw=0.8, gid="appendix_matrices_nonfinite_weights")
            kinds.add("nonfinite_weights")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_ylabel(r"Per-matrix $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$ (tokens)")
        if not counts:
            what = "no estimated point"
        elif min(counts) == max(counts):
            what = f"{counts[0]} matrices"
        else:
            what = f"up to {max(counts)} matrices"
        ax.set_title(f"{LEGEND[line]}: {what}", fontsize=9)
    handles = []
    if "drawn" in kinds:
        handles.append(Line2D([], [], color="0.3", lw=0.8, label="point drawn in the main figure"))
    if "left_out" in kinds:
        handles.append(Line2D([], [], color="0.3", lw=0.8, ls=":", marker="o", mfc="white", ms=3,
                              label="point left out of the main figure"))
    if "nonfinite_weights" in kinds:
        handles.append(Line2D([], [], color="0.5", lw=0.8, ls=":", label="non-finite weights (no values)"))
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=7, framealpha=1)
    _save(fig, png, pdf)


def draw_appendix_excluded(runs, png, pdf):
    """Every estimated point of the main runs (seed 2 and seed 1), drawn or excluded, marked by the reason."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.0), layout="constrained")
    marks = {"step < 100": "x", "after s_d": "s", "not a point of the sqrt(2) grid, common_step or the last step": "+"}
    used = set()
    for run in runs:
        if run["batch"] != I5.MAIN_BATCH:
            continue
        col = COLORS[run["line"]]
        for p in run["points"]:
            if p["status"] != "estimated" or p["values"]["main_A_U"]["nonfinite"]:
                continue
            y = p["values"]["main_A_U"]["bnd_tau0p9"]
            if p["drawn"]:
                ax.plot([p["step"]], [y], "o", color=col, mfc=col if run["seed"] == 2 else "white", ms=3.5)
            else:
                m = next((marks[w] for w in p["excluded_reasons"] if w in marks), "d")
                ax.plot([p["step"]], [y], m, color=col, ms=5)
                used.add(m)
    for (lab, m) in marks.items():
        if m in used:
            ax.plot([], [], m, color="0.3", label=f"excluded: {lab}")
    if "d" in used:
        ax.plot([], [], "d", color="0.3", label="excluded: other reason")
    for line in (1, 2, 3):
        ax.plot([], [], "o", color=COLORS[line], label=LEGEND[line])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Bound-based CBS $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$ (tokens)")
    ax.set_title("Every estimated point at batch 262,144 (appendix; filled: seed 2, hollow: seed 1)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, png, pdf)


FIGURES = ("figB_main", "figB_appendix_runs", "figB_appendix_versions", "figB_appendix_matrices",
           "figB_appendix_excluded")

CAPTION = r"""# Figure B (exp07 TODO5): bound-based CBS $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$

Main figure (figB_main): the bound-based CBS $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9) = \mathfrak{B}/(1-\sqrt{0.9})^2$
against the training step, for the seed-2 run of the selected setting at batch 262,144 of each line: "MuonH, exact
polar" (line 1), "MuonH, no momentum (NS5)" (line 2) and "MuonH, Nesterov $\beta$=0.95 (NS5)" (line 3). Solid lines
and markers: version A with the main constants $a^{\mathrm{eff}}$ and the denominator's $U$ side. Shaded bands: the same
run from the $U$ side to the $L$ side (a band reaching the top of the plot: the $L$ side alone is non-finite). Hollow
markers: the seed-1 run of the selected setting, only at steps where the seed-2 run has a point. Thin dashed line
(line 3): the value without the factor $\kappa_w$. Points: the $\sqrt{2}$-grid checkpoints, the checkpoint at
`common_step` and the last checkpoint, at step $\ge 100$; points with a non-finite $U$ side, with non-finite weights,
or after $s_d$ of a run that diverged after the target are left out (the appendix shows them).

1. The vertical axis is computed from the draft's lower-bound formula; it is not the saturation batch itself. In the
   draft's two examples it was larger than the measured local value by 30 to 170 times (one synthetic problem,
   appendix B.4) and by about 200 to 430 times (one checkpoint of an MLP, Table 1, a bias-free MLP trained with AdamW
   for 5 steps, a lower bound without the NS constants). It is not proven to be always larger: in the rank-4 signal
   example of appendix B.4, the ratio of the NS polynomial version saturates at about 0.29 and does not reach 0.9 (the
   draft does not give this example's lower-bound CBS). It is not a prediction of the training-level CBS.
2. The band is the range of the denominator's estimate, not a confidence interval. The numerator is biased low, so the
   true value is not said to lie in the band.
3. The constants are the gains on the actual inputs ($a^{\mathrm{eff}}$), outside Lemma 4's interval definition. They
   are measured with the training batch, and the minimum and maximum over 8 blocks stand in for "almost surely".
4. The way the matrices are combined is an extension not in the draft (design B, sec. 2.3). The AdamW layers are not
   included. The lower-bound formula has no level that corresponds to Figure A's $B_{\mathrm{crit}}$; the appendix
   gives $\mathfrak{B}$ itself (any other $\tau$ can be computed from it) and $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$.
5. $\kappa_w$ is a formula for fixed weights; during training its assumption does not hold.
6. The estimate uses 8,192 sequences not used in training; the training batches are contiguous sequences.
7. Seeds: one seed-2 run per line (solid) and the selected seed-1 run (hollow markers).
8. The differences between the lines are shown by measured values: the part due to $\kappa_w$ by the ratio to line 3's
   thin dashed line (the value without $\kappa_w$), the part due to the lower-bound constants by the ratio to version B
   in the appendix (the version without the constants, design B sec. 2.3); the rest includes the different
   trajectories (weights). With the same weights the draft's formula makes line 3's value about 1/33 of line 2's (the
   stationary $\kappa_w$ 0.0304), but lines 1 to 3 are separate runs with different weights, so the measured ratio may
   differ from this.
9. Each line has a handful of points, so only the direction of change (increase or decrease) can be read.

Appendix figures: figB_appendix_runs (line 3 at 65,536 and the other batches' seed-2 runs, against the training
tokens and against the raw weights' validation loss; hollow markers are points left out of the main figure),
figB_appendix_versions (versions A2, B, Naganuma et al.'s S1 GNS, Lemma 4's interval constants with the share of
$+\infty$ points, $\rho_\ell = b/a$, and the ceiling, each as $B^{\mathrm{bnd}}_{\mathrm{CBS}}(0.9)$; and
$\mathfrak{B}$ itself), figB_appendix_matrices (the per-matrix values; a point left out of the main figure is kept
as hollow markers with dotted, fainter segments to its neighbours, and a point with non-finite weights is a dotted grey
vertical line at its step) and figB_appendix_excluded (every point at
262,144, with the reason it was left out). Description 1 and description 2 (the comparison with Figure A's
training-level CBS) are not drawn: they are in figB_descriptions.json. Whether the ratios agree or not is not evidence
for or against the estimator, $\kappa_w$ or the draft. The two quantities can differ because (a) their definitions
differ (a lower bound of a one-step local quantity versus a quantity of the whole training), (b) the draft's formula
lowers line 3's value by $\kappa_w$ while the draft's sec. 8 says the training-level CBS can grow with momentum, (c)
$B_{\mathrm{crit}}$ is read from EWA copies, (d) the estimate is a window mean, (e) the lines' trajectories (weights)
differ, and (f) the weighting over training differs from McCandlish et al.'s quantity.
"""


# ----------------------------------------------------------------------------- the whole analysis

def analyze(root, estimates, figa, scope):
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    root = Path(root)
    fa, fa_inputs = read_figa(figa)
    L_star = fnum(fa["figA_groups.json"]["target"]["L_star"])
    groups = I5.read_groups(root)
    plan_runs, skipped = runs_of(groups, scope)
    runs, inputs, recs = [], list(fa_inputs), {}
    for r in plan_runs:
        run, rec, inp = read_run(root, estimates, r)
        runs.append(run)
        recs[r["run_id"]] = rec
        inputs += inp
        for name, sha in sorted(rec["sha256"].items()):
            inputs.append(dict(path=f"{I5.TODO4}/{r['run_id']}/{name}", sha256=sha))
    div, s_ds = [], {}
    for run in runs:
        g = group_of(fa["figA_groups.json"], run["line"], run["batch"])
        d = divergence(run, recs[run["run_id"]], g, L_star)
        div.append(d)
        s_ds[run["run_id"]] = d["s_d"]
        decide_drawn(run, d["s_d"])
    main_runs = _main_runs(runs)
    win_out, common = windows(main_runs, fa["figA_groups.json"], s_ds)
    return dict(fa=fa, runs=runs, skipped=skipped, div=div, win=win_out, common=common, inputs=inputs,
                main_runs=main_runs, L_star=L_star, groups=groups)


def build_files(res, estimates, out, scope):
    runs = res["runs"]
    files = {}
    pts = dict(format=FORMAT, scope=scope, skipped_runs=res["skipped"], runs=[
        dict(run_id=r["run_id"], line=r["line"], batch=r["batch"], seed=r["seed"], role=r["role"], order=r["order"],
             common_step=r["common_step"], last_step=r["last_step"], excluded_checkpoints=r["excluded_checkpoints"],
             counts=dict(points=len(r["points"]), drawn=sum(p["drawn"] for p in r["points"]),
                         nonfinite_weights=sum(p["status"] == "nonfinite_weights" for p in r["points"]),
                         not_estimated=sum(p["status"] == "not_estimated" for p in r["points"]),
                         U_nonfinite=sum(p["status"] == "estimated" and p["values"]["main_A_U"]["nonfinite"]
                                         for p in r["points"]),
                         L_only_nonfinite=sum(p["band_to_top"] for p in r["points"])),
             points=r["points"]) for r in runs])
    files["figB_points.json"] = FA.json_str(pts)
    files["figB_windows.json"] = FA.json_str(dict(format=FORMAT, scope=scope, lines=res["win"], common=res["common"]))
    files["figB_divergence.json"] = FA.json_str(dict(format=FORMAT, scope=scope, runs=res["div"]))
    Plines, copies = [], {}
    for line in MAIN_LINES:
        run = res["main_runs"].get(line)
        if run is None:
            continue
        g = group_of(res["fa"]["figA_groups.json"], line, I5.MAIN_BATCH)
        E = fnum(g["main"]["E2"])
        rec = P_record(run, E, estimates, Path(out), line)
        for tag in ("P1", "P2"):
            cp = rec[tag]["copies"]
            if cp:
                for name, c in cp.items():
                    copies[name] = c["data"]
                rec[tag]["copies"] = {name: dict(source=c["source"], sha256=c["sha256"]) for name, c in cp.items()}
        Plines.append(rec)
    files["figB_P.json"] = FA.json_str(dict(format=FORMAT, scope=scope, lines=Plines))
    files["figB_line1_singular.json"] = FA.json_str(line1_singular(runs, estimates))
    if scope == "all":
        files["figB_descriptions.json"] = FA.json_str(dict(format=FORMAT, **descriptions(
            res["win"], res["common"], res["fa"]["figA_lines.json"], res["fa"]["figA_ratios.json"])))
    files["figB_captions.md"] = CAPTION
    return files, copies


def write_all(out, res, estimates, scope, root, figa):
    out = Path(out)
    files, copies = build_files(res, estimates, out, scope)
    out.mkdir(parents=True, exist_ok=False)
    shas = {}
    for name, data in files.items():
        shas[name] = FA.write_file(out / name, data)
    (out / "P").mkdir()
    for name, data in sorted(copies.items()):
        sha = FA.write_file(out / name, data)
        if sha != C.sha256_bytes(data):
            raise ValueError(f"{name}: the copy's SHA-256 is not its source's")
        shas[name] = sha
    for fig in FIGURES:
        png, pdf = out / f"{fig}.png", out / f"{fig}.pdf"
        if fig == "figB_main":
            draw_main(res["runs"], png, pdf)
        elif fig == "figB_appendix_runs":
            draw_appendix_runs(res["runs"], png, pdf)
        elif fig == "figB_appendix_versions":
            draw_appendix_versions(res["runs"], png, pdf)
        elif fig == "figB_appendix_matrices":
            draw_appendix_matrices(res["runs"], estimates, png, pdf)
        else:
            draw_appendix_excluded(res["runs"], png, pdf)
        shas[png.name], shas[pdf.name] = C.sha256_file(png), C.sha256_file(pdf)
    tool = dict(todo5_figb_sha256=C.sha256_file(Path(__file__)), todo5_figa_sha256=C.sha256_file(HERE / "todo5_figa.py"),
                todo5_items_sha256=C.sha256_file(HERE / "todo5_items.py"),
                figb_estimate_sha256=C.sha256_file(HERE / "figb_estimate.py"),
                train_exp07_sha256=C.sha256_file(HERE / "train_exp07.py"), torch=torch.__version__,
                numpy=np.__version__)
    man = dict(format=FORMAT, scope=scope, tool=tool, root=str(root), estimates=str(estimates), figa=str(figa),
               inputs=res["inputs"], outputs={n: shas[n] for n in sorted(shas)},
               FOR_CD=FOR_CD_ALL if scope == "all" else FOR_CD_LINE3)
    C.write_checked(out / "manifest.json", C.json_text(man))
    shas["manifest.json"] = C.sha256_file(out / "manifest.json")
    return shas


# ----------------------------------------------------------------------------- compare-line3 (request 5.10)

def line3_parts(folder):
    """Line 3's parts of an output: the point rows of line 3's two runs, line 3's window, the s_d of those runs,
    line 3's P1 and P2 and the P/ copies."""
    folder = Path(folder)
    pts = json.loads((folder / "figB_points.json").read_text())
    win = json.loads((folder / "figB_windows.json").read_text())
    div = json.loads((folder / "figB_divergence.json").read_text())
    P = json.loads((folder / "figB_P.json").read_text())
    keys = {(3, I5.MAIN_BATCH, 2), (3, I5.LINE3_SMALL, 2)}
    parts = {}
    for r in pts["runs"]:
        if (r["line"], r["batch"], r["seed"]) in keys and r["role"] == "required":
            parts[f"figB_points.json/runs/{r['run_id']}"] = C.json_text(r).encode()
    for w in win["lines"]:
        if w["line"] == 3:
            parts["figB_windows.json/lines/3"] = C.json_text(w).encode()
    for d in div["runs"]:
        if (d["line"], d["batch"], d["seed"]) in keys:
            parts[f"figB_divergence.json/runs/{d['run_id']}"] = C.json_text(d).encode()
    for p in P["lines"]:
        if p["line"] == 3:
            parts["figB_P.json/lines/3"] = C.json_text(p).encode()
    for f in sorted((folder / "P").glob("l3_*")):
        parts[f"P/{f.name}"] = f.read_bytes()
    return parts


def compare_line3(partial, full):
    a, b = line3_parts(partial), line3_parts(full)
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return dict(format=FORMAT + "-compare-line3", passed=not differ and bool(a), items=sorted(set(a) | set(b)),
                differ=differ)


# ----------------------------------------------------------------------------- the command line

def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--root", required=True)
    p.add_argument("--estimates", required=True)
    p.add_argument("--figa", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scope", required=True, choices=SCOPES)
    q = sub.add_parser("compare-line3")
    q.add_argument("--partial", required=True)
    q.add_argument("--full", required=True)
    q.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.cmd == "compare-line3":
        try:
            rec = compare_line3(args.partial, args.full)
            C.write_checked(args.out, C.json_text(rec))
        except Exception as e:  # noqa: BLE001 - type and text only
            print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(f"compare-line3: {'passed' if rec['passed'] else 'not passed'}, {len(rec['items'])} items, "
              f"{len(rec['differ'])} differ")
        print(f"written: {Path(args.out).name} sha256 {C.sha256_file(args.out)}")
        return 0 if rec["passed"] else 1
    if Path(args.out).exists():
        print(f"ERROR: {Path(args.out).name} exists already; the output folder must be new", file=sys.stderr)
        return 1
    try:
        res = analyze(args.root, args.estimates, args.figa, args.scope)
        shas = write_all(args.out, res, args.estimates, args.scope, args.root, args.figa)
    except Exception as e:  # noqa: BLE001 - type and text only
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    n = sum(len(r["points"]) for r in res["runs"])
    print(f"figB ({args.scope}): complete, {len(res['runs'])} runs, {n} points")
    for name in sorted(shas):
        print(f"written: {name} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
