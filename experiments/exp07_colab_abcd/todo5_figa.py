"""exp07 TODO5's Figure A analysis (todo/todo5.md 図Aの解析 1 to 10; the part 15a request of 2026-12-26, sec. 4):
S re-read from val.jsonl and checked against production's records, the groups' values and marks, sigma-hat, the fits,
the intervals and their statements, the 1/sqrt(2) marker, the line differences, the copied decisions, the seed-2-only
refit, Figure A, its table and captions, and the files Figures C and D read.

    python -u todo5_figa.py --root <MyDrive/optim-cbs/exp07> --out <new folder>

No GPU. The screen shows the status, counts and the files written with their SHA-256, never a value (todo5 図Aの解析 8).
Every exception's text names run_ids, group ids, keys and files only.

Readings fixed by the request (sec. 4) where todo5 leaves a detail open:
  - columns of the resampling array: every group of the line, unreached and S_2-missing ones included, in ascending
    batch, so a column always belongs to one batch; each fit uses the columns of its own groups (the 4-point fit and
    the fit without the EWA-marked groups take theirs from the same array).
  - the 1/sqrt(2) marker: request 4.3's procedure (marker()).
  - the interior minimum at an end of the grid is replaced by that side's limit, then the three candidates are
    compared (ties: a limit; between the two limits: E_min = 0 first).
"""
import argparse
import csv
import importlib.util
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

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
R4 = _load("todo4_rules", "exp07_todo4_rules")
I5 = _load("todo5_items", "exp07_todo5_items")

INF = math.inf
FORMAT = "exp07-todo5-figA-1"
REREAD_REL = 1e-12  # todo5 図Aの解析 1
EWA_LIMIT = 0.05  # todo5 図Aの解析 1 の 5
GRID_N = 1000  # todo5 図Aの解析 3
GRID_SPAN = 1e6
GOLD_TOL = 1e-10
PHI = (math.sqrt(5.0) - 1.0) / 2.0
RANK_LO, RANK_HI = 250, 9751  # 1-based ranks of 10,000 (todo5 図Aの解析 4)
THRESH = 1.0 / math.sqrt(2.0)
R_LOW = 0.5
SEED_MAIN, SEED_SUB, SEED_SEED2 = 7000, 10, 7100
CHUNK = 250
LINES = (1, 2, 3)
RATIO_PAIRS = ((3, 2), (2, 1), (3, 1))
TARGETS = (0,) + tuple(range(1, len(I5.TARGET_DELTAS) + 1))  # 0: L*, k: L* + TARGET_DELTAS[k - 1]
LEGEND = {1: "MuonH, exact polar", 2: "MuonH, no momentum (NS5)", 3: "MuonH, Nesterov β=0.95 (NS5)"}
COLORS = {1: "#2a9d8f", 2: "#1d4e89", 3: "#c1272d"}
OUTPUTS = ("figA_groups.json", "figA_lines.json", "figA_ratios.json", "figA_copied.json", "figA_resamples.npz",
           "figA_seed2_refit.json", "figA_seed2_refit.npz", "figA_table.csv", "figA.png", "figA.pdf",
           "figA_captions.md", "manifest.json")
# The items of the change log's requirements Figures C and D read (todo5 図Aの解析 10), by requirement number:
# (file, path) as todo5_items.cd_lookup reads it.
FOR_CD = {
    "2": [("figA_groups.json", "target/L_star"),
          ("figA_groups.json", "groups/*/run_id_seed1"), ("figA_groups.json", "groups/*/run_id_seed2"),
          ("figA_groups.json", "groups/*/selected_point"), ("figA_groups.json", "groups/*/lr_ref"),
          ("figA_groups.json", "groups/*/version"),
          ("figA_groups.json", "groups/*/main/S1"), ("figA_groups.json", "groups/*/main/S2"),
          ("figA_groups.json", "groups/*/main/E1"), ("figA_groups.json", "groups/*/main/E2"),
          ("figA_groups.json", "groups/*/main/Sbar"), ("figA_groups.json", "groups/*/main/d"),
          ("figA_groups.json", "groups/*/main/marks"),
          ("figA_groups.json", "groups/*/sub_targets/*/S1"), ("figA_groups.json", "groups/*/sub_targets/*/S2"),
          ("figA_lines.json", "sigma/*/main"), ("figA_lines.json", "sigma/*/by_line"),
          ("figA_lines.json", "sigma/*/by_batch"),
          ("figA_lines.json", "lines/*/targets/*/fits/main/B_crit"),
          ("figA_lines.json", "lines/*/targets/*/fits/main/interval"),
          ("figA_lines.json", "lines/*/targets/*/fits/main/statement"),
          ("figA_lines.json", "lines/*/targets/*/fits/main/marks"),
          ("figA_lines.json", "lines/*/targets/*/marker"),
          ("figA_lines.json", "lines/*/targets/*/ewa_marked_batches"),
          ("figA_lines.json", "lines/[line=3]/targets/[k=0]/fits/main/marks"),
          ("figA_ratios.json", "targets/*/ratios"), ("figA_ratios.json", "targets/*/sub_ratios")],
    "9": [("figA_groups.json", "groups/[line=3,batch=262144]/main/E2"),
          ("figA_groups.json", "groups/[line=3,batch=262144]/main/E2_reason"),
          ("figA_lines.json", "lines/[line=2]/targets/[k=0]/fits/main/B_crit"),
          ("figA_lines.json", "lines/[line=2]/targets/[k=0]/fits/main/interval"),
          ("figA_lines.json", "lines/[line=2]/targets/[k=0]/fits/main/marks"),
          ("figA_lines.json", "lines/[line=3]/targets/[k=0]/fits/main/B_crit"),
          ("figA_lines.json", "lines/[line=3]/targets/[k=0]/fits/main/interval"),
          ("figA_lines.json", "lines/[line=3]/targets/[k=0]/fits/main/marks")],
}


def finite(x):
    return x is not None and math.isfinite(x)


def strict_S(x):
    """A record's S (null = +inf) as a float."""
    return INF if x is None else float(x)


def rel(x, y):
    if x == y:
        return 0.0
    return abs(x - y) / max(abs(x), abs(y))


def target_of(L_star, k):
    return L_star if k == 0 else L_star + I5.TARGET_DELTAS[k - 1]


def seed_of(line, k):
    return SEED_MAIN + line if k == 0 else SEED_MAIN + SEED_SUB * k + line


# ----------------------------------------------------------------------------- reading production's records

def read_target(root):
    """L* from todo3/decisions/target.json, whose SHA-256 must be todo4_items.INPUT_FILES["target"]'s."""
    path = Path(root) / I5.TARGET_FILE["path"]
    if not path.is_file():
        raise ValueError(f"{I5.TARGET_FILE['path']} is not there")
    sha = C.sha256_file(path)
    if sha != I5.TARGET_FILE["sha256"]:
        raise ValueError(f"{I5.TARGET_FILE['path']}: SHA-256 is not todo4_items.INPUT_FILES['target']'s")
    return float(C.read_json(path)["value"]["L_star"]), str(path), sha


class Runs:
    """Each run's records read once (todo5_items.run_records), with config.json's target_loss checked to be L*."""

    def __init__(self, root, L_star):
        self.root, self.L_star, self.recs = root, L_star, {}

    def get(self, run_id):
        if run_id not in self.recs:
            rec = I5.run_records(self.root, run_id)
            if rec["config"]["run"]["target_loss"] != self.L_star:
                raise ValueError(f"{run_id}: config.json's target_loss is not target.json's L_star")
            self.recs[run_id] = rec
        return self.recs[run_id]

    def inputs(self):
        out = []
        for rid in sorted(self.recs):
            for name, sha in sorted(self.recs[rid]["sha256"].items()):
                out.append(dict(path=f"{I5.TODO4}/{rid}/{name}", sha256=sha))
        return out


def best_S(rows, target, versions):
    """exp07_group.run_S's minimum and version (ties: the first of versions; +inf and None when none reached)."""
    per = T.crossing_steps(rows, target, versions)
    best, version = INF, None
    for v in versions:
        if per[v] is not None and per[v] < best:
            best, version = per[v], v
    return best, version


def S_of(rows, target, version):
    s = T.crossing_steps(rows, target, [version])[version]
    return INF if s is None else s


def check_same(what, rid, key, got, rec):
    if math.isinf(got) != math.isinf(rec):
        raise ValueError(f"{what} {rid}: {key} is finite in one and +inf in the other (re-read and record)")
    if finite(got) and rel(got, rec) > REREAD_REL:
        raise ValueError(f"{what} {rid}: re-read {key} differs from the record by more than {REREAD_REL:g} relative")


def reread(groups, runs, L_star):
    """todo5 図Aの解析 1: every point's S and version, seed 2's S and the selected S, checked against state.json's
    result; a nonfinite end after the target checked against the record's after_target_nonfinite."""
    for g in groups:
        res = g["result"] or {}
        for p in res.get("points") or []:
            rec = runs.get(p["run_id"])
            s, v = best_S(rec["val_rows"], L_star, rec["config"]["run"]["stop_versions"])
            check_same("point", p["run_id"], "S", s, strict_S(p.get("S")))
            if v != p.get("version"):
                raise ValueError(f"point {p['run_id']}: re-read version is not result.points' version")
            atn = rec["end"].get("status") == "nonfinite" and s < INF
            if bool(p.get("after_target_nonfinite")) != atn:
                raise ValueError(f"point {p['run_id']}: after_target_nonfinite is not end.json's status with S")
        sel = res.get("selected")
        if sel is None:
            continue
        rows = [p for p in res.get("points") or [] if p.get("point") == sel.get("point")]
        if len(rows) != 1:
            raise ValueError(f"{g['group_id']}: result.points has {len(rows)} rows at the selected point")
        check_same("selected", sel.get("run_id"), "S", strict_S(sel.get("S")), strict_S(rows[0].get("S")))
        if sel.get("version") != rows[0].get("version") or sel.get("run_id") != rows[0].get("run_id"):
            raise ValueError(f"{g['group_id']}: result.selected's version or run_id is not its point's row's")
        s2 = res.get("seed2")
        if s2 is None:
            continue
        rec = runs.get(s2["run_id"])
        s = S_of(rec["val_rows"], L_star, sel["version"])
        check_same("seed2", s2["run_id"], "S", s, strict_S(s2.get("S")))
        if s < INF and s2.get("version") != sel["version"]:
            raise ValueError(f"seed2 {s2['run_id']}: result.seed2's version is not result.selected's")
        atn = rec["end"].get("status") == "nonfinite" and s < INF
        if bool(s2.get("after_target_nonfinite")) != atn:
            raise ValueError(f"seed2 {s2['run_id']}: after_target_nonfinite is not end.json's status with S")


# ----------------------------------------------------------------------------- a group's values and marks

def grid_read(rows, target, version):
    """todo5 図Aの解析 1 の 6: the two points S was read from (crossing_steps' points: no extra row, the version not
    null, by step) and whether both are fine."""
    pts = sorted(((r["step"], r["versions"][version]["loss"], r["kinds"]) for r in rows
                  if "extra" not in r["kinds"] and r["versions"].get(version) is not None), key=lambda x: x[:2])
    for i, (s, L, kinds) in enumerate(pts):
        if L < target:
            if i == 0:
                return dict(grid="前の点なし", steps=[s], kinds=[kinds],
                            why="the first point is already below the target (S is its step)")
            s1, _, k1 = pts[i - 1]
            both = "fine" in k1 and "fine" in kinds
            return dict(grid="細かい" if both else "粗い", steps=[s1, s], kinds=[k1, kinds],
                        why="both points are fine" if both else "a point is not fine")
    return dict(grid=None, steps=[], kinds=[], why="the target is not reached")


def ewa_mark(cfg_run, version, S1):
    """todo5 図Aの解析 1 の 5: tau^max(S1 - W, 0) of the next larger tau at the selected radius."""
    taus = sorted(float(t) for t in cfg_run["ewa_taus"])
    W = cfg_run["warmup_steps"]
    if version == "raw":
        nxt, radius = taus[0], None
    else:
        tau_s, radius = version[len("ewa"):].split(":")
        i = taus.index(float(tau_s))
        if i == len(taus) - 1:
            return dict(candidate_tau=None, candidate_versions=[], weight=None, marked=False,
                        why="上の候補なし（上端）: the selected version has the largest tau")
        nxt = taus[i + 1]
    names = [v for v in T.version_names([nxt], cfg_run["ewa_radius"]) if v != "raw"]
    if radius is not None:
        names = [v for v in names if v.split(":")[1] == radius]
    if not finite(S1):
        return dict(candidate_tau=nxt, candidate_versions=names, weight=None, marked=False, why="S_1 is not finite")
    w = nxt ** max(S1 - W, 0)
    return dict(candidate_tau=nxt, candidate_versions=names, weight=w, marked=w >= EWA_LIMIT, warmup_steps=W,
                why="上端の判断が初期の重みで制限される" if w >= EWA_LIMIT else "below 5%")


def coarseness(points, sel_point, S_at):
    """todo5 図Aの解析 1 の 7 (request 4.1): the quadratic in x = ln LR_ref through the selected point p and p - 1, p +
    1 (y = ln S, each point's best version); its minimum's difference from y_p, or none with the reason."""
    by = {p["point"]: p for p in points}
    need = [sel_point - 1, sel_point, sel_point + 1]
    if any(q not in by for q in need):
        return dict(value=None, why="a neighbour was not run (the selected point is an end of the points run)")
    S = [S_at(by[q]) for q in need]
    if not all(finite(s) for s in S):
        return dict(value=None, why="a neighbour (or the point) did not reach the target")
    x = [math.log(by[q]["lr_ref"]) for q in need]
    y = [math.log(s) for s in S]
    a = ((y[2] - y[1]) / (x[2] - x[1]) - (y[1] - y[0]) / (x[1] - x[0])) / (x[2] - x[0])
    if not a > 0:
        return dict(value=None, why="the quadratic coefficient is not positive")
    b = (y[1] - y[0]) / (x[1] - x[0]) - a * (x[0] + x[1])
    c = y[0] - a * x[0] ** 2 - b * x[0]
    return dict(value=y[1] - (c - b * b / (4 * a)), why=None, x=x, y=y)


def group_target(g, runs, target, k, main_values=None):
    """A group's values at one target: S1, S2, E1, E2, Sbar, Ebar, d and the marks 1 to 7."""
    B, res = g["batch"], g["result"] or {}
    out = dict(k=k, target=target, delta=None if k == 0 else I5.TARGET_DELTAS[k - 1], S1=None, S2=None, E1=None,
               E2=None, Sbar=None, Ebar=None, d=None, reasons=[], marks={})
    marks = out["marks"]
    marks["unreached"] = g["state"] == "unreached"
    sel = res.get("selected")
    if marks["unreached"] or sel is None:
        out["reasons"].append("the group is unreached: no LR point reached the target (no selected point)")
        out["E2_reason"] = "the group is unreached"
        marks.update(S2_missing=True, after_target_nonfinite={"seed1": None, "seed2": None}, lr_edge=None,
                     ewa=None, grid_read=None, coarseness=dict(value=None, why="the group is unreached"))
        return out
    version = sel["version"]
    r1 = runs.get(sel["run_id"])
    S1 = S_of(r1["val_rows"], target, version)
    s2rec = res.get("seed2")
    r2 = runs.get(s2rec["run_id"]) if s2rec else None
    S2 = S_of(r2["val_rows"], target, version) if r2 else INF
    out["S1"], out["S2"] = S1 if finite(S1) else INF, S2 if finite(S2) else INF
    out["E1"] = S1 * B if finite(S1) else INF
    if finite(S2):
        out["E2"], out["E2_reason"] = S2 * B, None
    else:
        out["E2_reason"] = ("no seed-2 run" if r2 is None else
                            f"seed 2 did not reach the target (status {r2['end'].get('status')}, stop_reason "
                            f"{r2['end'].get('stop_reason')})")
    marks["S2_missing"] = not finite(S2)
    if finite(S1) and finite(S2):
        out["Sbar"] = math.sqrt(S1 * S2)
        out["Ebar"] = out["Sbar"] * B
        out["d"] = math.log(S1) - math.log(S2)
    else:
        out["reasons"].append("S_1 or S_2 is missing: Sbar, Ebar and d are not computed")
    marks["after_target_nonfinite"] = {
        "seed1": r1["end"].get("status") == "nonfinite" and finite(S1),
        "seed2": None if r2 is None else (r2["end"].get("status") == "nonfinite" and finite(S2))}
    pts = sorted(p["point"] for p in res.get("points") or [])
    marks["lr_edge"] = dict(point=sel["point"], lr_ref=sel.get("lr_ref"),
                            at_end=sel["point"] in (pts[0], pts[-1]),
                            which=("min" if sel["point"] == pts[0] else "") + ("max" if sel["point"] == pts[-1] else ""),
                            state_marks=list(g["marks"]))
    marks["ewa"] = ewa_mark(r1["config"]["run"], version, S1)
    marks["grid_read"] = dict(seed1=grid_read(r1["val_rows"], target, version),
                              seed2=None if r2 is None else grid_read(r2["val_rows"], target, version))

    def S_at(p):
        rec = runs.get(p["run_id"])
        return best_S(rec["val_rows"], target, rec["config"]["run"]["stop_versions"])[0]
    marks["coarseness"] = coarseness(res.get("points") or [], sel["point"], S_at)
    return out


def group_record(g, runs, L_star):
    res = g["result"] or {}
    sel = res.get("selected") or {}
    s2 = res.get("seed2") or {}
    rec = dict(line=g["line"], batch=g["batch"], group_id=g["group_id"], state=g["state"],
               run_id_seed1=sel.get("run_id"), run_id_seed2=s2.get("run_id"), selected_point=sel.get("point"),
               lr_ref=sel.get("lr_ref"), version=sel.get("version"))
    rec["main"] = group_target(g, runs, L_star, 0)
    rec["sub_targets"] = [group_target(g, runs, target_of(L_star, k), k) for k in TARGETS[1:]]
    return rec


# ----------------------------------------------------------------------------- sigma-hat

def sigma_of(ds):
    m = len(ds)
    if m == 0:
        return dict(sigma2=None, sigma=None, m=0, why="no group has both S_1 and S_2")
    s2 = sum(d * d for d in ds) / (2 * m)
    return dict(sigma2=s2, sigma=math.sqrt(s2), m=m, why=None)


def sigmas(grecs, k):
    """todo5 図Aの解析 2: the main sigma-hat (every group with both S), and the same by line and by batch."""
    vals = [(r["line"], r["batch"], tv(r, k)["d"]) for r in grecs if tv(r, k)["d"] is not None]
    return dict(k=k, main=sigma_of([d for _, _, d in vals]),
                by_line={str(l): sigma_of([d for ll, _, d in vals if ll == l]) for l in LINES},
                by_batch={str(b): sigma_of([d for _, bb, d in vals if bb == b])
                          for b in sorted({r["batch"] for r in grecs})})


def tv(rec, k):
    return rec["main"] if k == 0 else rec["sub_targets"][k - 1]


# ----------------------------------------------------------------------------- the fit (todo5 図Aの解析 3)

def _q_at(Y, lnB, x):
    """Q and log S_min at log B_crit x: Y (R, n), x (R, G) -> each (R, G)."""
    z = np.log1p(np.exp(x[:, :, None] - lnB[None, None, :]))
    r = Y[:, None, :] - z
    a = r.mean(axis=2)
    return np.square(r - a[:, :, None]).sum(axis=2), a


def fit_many(Y, B):
    """Each row of Y (R, n) = log Sbar at the batches B (n,): (logS, Bc, Q, how) with how 0 interior, 1 E_min = 0
    (B_crit = 0), 2 S_min = 0 (B_crit = +inf). Q and the solution of every row depend on that row alone."""
    Y = np.asarray(Y, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    lnB = np.log(B)
    R = Y.shape[0]
    grid = np.linspace(math.log(B.min() / GRID_SPAN), math.log(B.max() * GRID_SPAN), GRID_N)
    step = grid[1] - grid[0]
    n_iter = math.ceil(math.log(GOLD_TOL / (2 * step)) / math.log(PHI))
    out_x, out_q, out_a, out_k = (np.empty(R), np.empty(R), np.empty(R), np.empty(R, dtype=np.int64))
    for s in range(0, R, CHUNK):
        Yc = Y[s:s + CHUNK]
        Rc = Yc.shape[0]
        Qg, _ = _q_at(Yc, lnB, np.broadcast_to(grid, (Rc, GRID_N)))
        k = Qg.argmin(axis=1)
        a = grid[np.maximum(k - 1, 0)]
        b = grid[np.minimum(k + 1, GRID_N - 1)]
        c = b - PHI * (b - a)
        d = a + PHI * (b - a)
        fc = _q_at(Yc, lnB, c[:, None])[0][:, 0]
        fd = _q_at(Yc, lnB, d[:, None])[0][:, 0]
        for _ in range(n_iter):
            left = fc < fd
            a2, b2 = np.where(left, a, c), np.where(left, d, b)
            c2 = np.where(left, b2 - PHI * (b2 - a2), d)
            d2 = np.where(left, c, a2 + PHI * (b2 - a2))
            fnew = _q_at(Yc, lnB, np.where(left, c2, d2)[:, None])[0][:, 0]
            fc, fd = np.where(left, fnew, fd), np.where(left, fc, fnew)
            a, b, c, d = a2, b2, c2, d2
        x = (a + b) / 2
        q, av = _q_at(Yc, lnB, x[:, None])
        out_x[s:s + Rc], out_q[s:s + Rc], out_a[s:s + Rc], out_k[s:s + Rc] = x, q[:, 0], av[:, 0], k
    mean_y = Y.mean(axis=1)
    Q0 = np.square(Y - mean_y[:, None]).sum(axis=1)
    cS = (Y + lnB).mean(axis=1)
    Qi = np.square(Y + lnB - cS[:, None]).sum(axis=1)
    lim_how = np.where(Q0 <= Qi, 1, 2)
    lim_q = np.where(Q0 <= Qi, Q0, Qi)
    interior_ok = (out_k > 0) & (out_k < GRID_N - 1) & (out_q < lim_q)
    how = np.where(interior_ok, 0, lim_how)
    logS = np.where(how == 0, out_a, np.where(how == 1, mean_y, -np.inf))
    Bc = np.where(how == 0, np.exp(out_x), np.where(how == 1, 0.0, np.inf))
    Q = np.where(how == 0, out_q, lim_q)
    logE = np.where(how == 0, out_a + out_x, np.where(how == 1, -np.inf, cS))
    return dict(logS=logS, logE=logE, Bc=Bc, Q=Q, how=how, edge=(out_k == 0) | (out_k == GRID_N - 1))


HOW = {0: "interior", 1: "limit E_min = 0 (B_crit = 0)", 2: "limit S_min = 0 (B_crit = +inf)"}


def residuals(y, B, logS, logE, how):
    y, B = np.asarray(y, float), np.asarray(B, float)
    if how == 1:
        model = np.full_like(y, logS)
    elif how == 2:
        model = logE - np.log(B)
    else:
        model = np.logaddexp(logS, logE - np.log(B))
    return (y - model).tolist()


# ----------------------------------------------------------------------------- intervals and statements

def ends(values):
    """The 250th and 9,751st of 10,000 in ascending order (0 the smallest, +inf the largest; todo5 図Aの解析 4)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    return float(v[RANK_LO - 1]), float(v[RANK_HI - 1])


def statement(lo, hi, point, Bmin, Bmax):
    """todo5 図Aの解析 4 の 言い方, from the top."""
    if lo == 0 and hi == INF:
        return dict(kind="undetermined", text="決まらない（区間が[0,∞]）", bound=None, outside_measured_range=None)
    if hi == INF:
        return dict(kind="at_least", text="B_crit は下端以上", bound=lo, outside_measured_range=None)
    if lo == 0:
        return dict(kind="at_most", text="B_crit は上端以下", bound=hi, outside_measured_range=None)
    out = not (Bmin / 2 <= point <= 2 * Bmax)
    return dict(kind="interval", text="区間を報告する" + ("（測った範囲の外）" if out else ""), bound=None,
                outside_measured_range=out)


def fit_record(name, batches, y, noise_cols, noise, sigma, seed, sd):
    """One fit (todo5 図Aの解析 3 and 4): the point, residuals, the interval of 10,000 refits, the statement and the
    marks; the resamples' S_min, E_min and B_crit (None when there is no sigma-hat)."""
    rec = dict(name=name, batches=list(batches), n_points=len(batches), status=None, why=None, S_min=None,
               E_min=None, B_crit=None, Q=None, solved_by=None, residuals=None, B_min=None, B_max=None,
               interval=None, statement=None, marks=None, rng=None)
    if len(batches) < 3:
        rec.update(status="undetermined", why="fewer than 3 points (todo4.md 解析の規則 2)")
        return rec, None
    B = np.array(batches, dtype=np.float64)
    f = fit_many(np.array([y]), B)
    how = int(f["how"][0])
    logS, logE = float(f["logS"][0]), float(f["logE"][0])
    res = residuals(y, B, logS, logE, how)
    rec.update(status="fitted", S_min=math.exp(logS), E_min=math.exp(logE), B_crit=float(f["Bc"][0]),
               Q=float(f["Q"][0]), solved_by=HOW[how], residuals=[dict(batch=b, residual=r) for b, r in
                                                                zip(batches, res)],
               B_min=float(B.min()), B_max=float(B.max()))
    mx = max(abs(r) for r in res)
    if sigma is None:
        rec.update(interval=dict(status="undetermined", why="sigma-hat is not determined (m = 0)"),
                   statement=dict(kind="undetermined", text="決まらない（σ̂ がない）", bound=None,
                                  outside_measured_range=None),
                   marks=dict(max_abs_residual=mx, threshold=None, hyperbola_mismatch=None,
                              outside_measured_range=None))
        return rec, None
    Yr = np.array(y)[None, :] + noise[:, noise_cols]
    fr = fit_many(Yr, B)
    lo, hi = ends(fr["Bc"])
    st = statement(lo, hi, rec["B_crit"], rec["B_min"], rec["B_max"])
    thr = 3 * sigma / math.sqrt(2)
    rec.update(interval=dict(status="computed", lo=lo, hi=hi, rank_lo=RANK_LO, rank_hi=RANK_HI,
                             n_resample=I5.N_RESAMPLE),
               statement=st, rng=dict(seed=seed, sd=sd, columns=list(noise_cols)),
               marks=dict(max_abs_residual=mx, threshold=thr, hyperbola_mismatch=mx > thr,
                          outside_measured_range=st["outside_measured_range"]))
    return rec, dict(S_min=np.exp(fr["logS"]), E_min=np.exp(fr["logE"]), B_crit=fr["Bc"])


# ----------------------------------------------------------------------------- the 1/sqrt(2) marker (request 4.3)

def _interp(p0, p1, g0, g1):
    return math.exp(math.log(p0) + (0.0 - g0) * (math.log(p1) - math.log(p0)) / (g1 - g0))


def marker(positions, r):
    """r: the ratios at positions (None: unknown). Returns kind (value, le_min, ge_max, undetermined), value, the
    marks multiple and the sign changes."""
    n = len(r)
    g = [None if x is None else math.log(x) - math.log(THRESH) for x in r]
    j = next((i for i in range(n) if r[i] is not None and r[i] >= THRESH), None)
    unknown_before = any(x is None for x in (r[:j] if j is not None else r))
    changes = []
    for i in range(n - 1):
        if g[i] is not None and g[i + 1] is not None and (g[i] < 0) != (g[i + 1] < 0):
            changes.append(_interp(positions[i], positions[i + 1], g[i], g[i + 1]))
    if unknown_before:
        return dict(kind="undetermined", value=None, why="決まらない（欠けた組のため）", multiple=False,
                    crossings=changes)
    if j is None:
        kind, value, after = "ge_max", positions[-1], []
    elif j == 0:
        kind, value, after = "le_min", positions[0], r[1:]
    else:
        kind, value, after = "value", _interp(positions[j - 1], positions[j], g[j - 1], g[j]), r[j + 1:]
    multiple = any(x is not None and x < THRESH for x in after) or len(changes) >= 2
    why = {"ge_max": "最大の位置以上", "le_min": "最小の位置以下", "value": "interpolated"}[kind]
    return dict(kind=kind, value=value, why=why, multiple=multiple, crossings=changes)


def marker_ends(results, positions):
    """The marker's interval: lower end with le_min and undetermined smallest, upper end with ge_max and undetermined
    largest; the 250th and the 9,751st (todo5 図Aの解析 5)."""
    def key_lo(m):
        return -INF if m["kind"] in ("le_min", "undetermined") else (INF if m["kind"] == "ge_max" else m["value"])

    def key_hi(m):
        return INF if m["kind"] in ("ge_max", "undetermined") else (-INF if m["kind"] == "le_min" else m["value"])
    lo = sorted(results, key=key_lo)[RANK_LO - 1]
    hi = sorted(results, key=key_hi)[RANK_HI - 1]

    def end(m):
        return dict(kind=m["kind"], value=m["value"] if m["kind"] in ("value", "le_min", "ge_max") else None)
    elo, ehi = end(lo), end(hi)
    zero = elo["kind"] in ("le_min", "undetermined")
    inf = ehi["kind"] in ("ge_max", "undetermined")
    if zero and inf:
        st = dict(kind="undetermined", text="決まらない（区間が[0,∞]）")
    elif inf:
        st = dict(kind="at_least", text="目印は下端以上")
    elif zero:
        st = dict(kind="at_most", text="目印は上端以下")
    else:
        st = dict(kind="interval", text="区間を報告する")
    return dict(lo=elo, hi=ehi, rank_lo=RANK_LO, rank_hi=RANK_HI, statement=st)


def line_marker(batches, ybar, noise=None, cols=None):
    """ybar: log Sbar per batch of the line (None: missing), batches ascending. The point marker, the r < 0.5 marks
    and, with noise, the interval."""
    pos = [math.sqrt(batches[i] * batches[i + 1]) for i in range(len(batches) - 1)]

    def ratios(yv):
        return [None if yv[i] is None or yv[i + 1] is None else math.exp(yv[i + 1] - yv[i])
                for i in range(len(yv) - 1)]
    r = ratios(ybar)
    rec = dict(positions=pos, pairs=[[batches[i], batches[i + 1]] for i in range(len(pos))], r=r,
               out_of_formula=[x is not None and x < R_LOW for x in r], point=marker(pos, r), interval=None)
    if len(pos) == 0:
        rec["point"] = dict(kind="undetermined", value=None, why="no adjacent pair", multiple=False, crossings=[])
    if noise is not None and len(pos) > 0:
        res = []
        for row in noise[:, cols]:
            yv = [None if y is None else y + e for y, e in zip(ybar, row)]
            res.append(marker(pos, ratios(yv)))
        rec["interval"] = marker_ends(res, pos)
    elif len(pos) > 0:
        rec["interval"] = dict(status="undetermined", why="sigma-hat is not determined (m = 0)")
    return rec


# ----------------------------------------------------------------------------- the line differences (todo5 図Aの解析 6)

def ratio_conv(a, b):
    """(lower-end value, upper-end value, point or None when undetermined) of a / b by todo5's conventions."""
    if (a == 0 and b == 0) or (a == INF and b == INF):
        return 0.0, INF, None
    if a == INF or b == 0:
        return INF, INF, INF
    if b == INF or a == 0:
        return 0.0, 0.0, 0.0
    v = a / b
    return v, v, v


def ratio_record(name, fa, fb, ra, rb, note=None):
    rec = dict(name=name, point=None, point_status=None, interval=None, statement=None, note=note)
    if fa is None or fb is None or fa["status"] != "fitted" or fb["status"] != "fitted":
        rec.update(point_status="undetermined", statement=dict(kind="undetermined",
                   text="決まらない（どちらかの線が決まらない）"))
        return rec
    _, _, pt = ratio_conv(fa["B_crit"], fb["B_crit"])
    rec.update(point=pt, point_status="determined" if pt is not None else "undetermined (0/0 or inf/inf)")
    if ra is None or rb is None:
        rec.update(interval=dict(status="undetermined", why="sigma-hat is not determined (m = 0)"),
                   statement=dict(kind="undetermined", text="決まらない（σ̂ がない）"))
        return rec
    lows, highs = [], []
    for x, y in zip(ra["B_crit"], rb["B_crit"]):
        lo, hi, _ = ratio_conv(float(x), float(y))
        lows.append(lo)
        highs.append(hi)
    lo = float(np.sort(np.array(lows))[RANK_LO - 1])
    hi = float(np.sort(np.array(highs))[RANK_HI - 1])
    if lo > 1:
        kind, text = "a_larger", "線aのB_critが大きい（差がある）"
    elif hi < 1:
        kind, text = "b_larger", "線bのB_critが大きい（差がある）"
    else:
        kind, text = "indistinguishable", "区別できない"
    form = ("[0,∞]" if lo == 0 and hi == INF else "下端以上" if hi == INF else "上端以下" if lo == 0 else "区間")
    rec.update(interval=dict(status="computed", lo=lo, hi=hi, rank_lo=RANK_LO, rank_hi=RANK_HI),
               statement=dict(kind=kind, text=text, form=form))
    return rec


# ----------------------------------------------------------------------------- one target's analysis

def target_analysis(grecs, L_star, k, sig):
    """Lines, fits, intervals, markers and ratios at target k. Returns (lines, ratios, resamples)."""
    sigma = sig["main"]["sigma"]
    sd = None if sigma is None else math.sqrt(sig["main"]["sigma2"] / 2)
    lines, fits, rs, arrays = [], {}, {}, {}
    for line in LINES:
        gl = sorted((r for r in grecs if r["line"] == line), key=lambda r: r["batch"])
        batches = [r["batch"] for r in gl]
        seed = seed_of(line, k)
        noise = None
        if sd is not None:
            noise = np.random.default_rng(seed).normal(0.0, sd, size=(I5.N_RESAMPLE, len(gl)))
        use = [i for i, r in enumerate(gl) if tv(r, k)["Sbar"] is not None]
        ybar = [None if tv(r, k)["Sbar"] is None else math.log(tv(r, k)["Sbar"]) for r in gl]
        excluded = [dict(batch=r["batch"], why="unreached" if tv(r, k)["marks"]["unreached"] else "S_2 is missing")
                    for r in gl if tv(r, k)["Sbar"] is None]
        lf, lr = {}, {}
        lf["main"], lr["main"] = fit_record("main", [batches[i] for i in use], [ybar[i] for i in use], use, noise,
                                            sigma, seed, sd)
        added = [b for b in batches if b not in I4.BASE_BATCHES]
        if added:
            four = [i for i in use if batches[i] in I4.BASE_BATCHES]
            lf["four"], lr["four"] = fit_record("four", [batches[i] for i in four], [ybar[i] for i in four], four,
                                                noise, sigma, seed, sd)
        marked = [batches[i] for i in use if (tv(gl[i], k)["marks"].get("ewa") or {}).get("marked")]
        if marked:
            keep = [i for i in use if batches[i] not in marked]
            if len(keep) >= 3:
                lf["ewa_excl"], lr["ewa_excl"] = fit_record("ewa_excl", [batches[i] for i in keep],
                                                            [ybar[i] for i in keep], keep, noise, sigma, seed, sd)
        mk = line_marker(batches, ybar, noise, list(range(len(gl))))
        lines.append(dict(line=line, k=k, target=target_of(L_star, k), batches=batches, excluded_from_fit=excluded,
                          added_batches=added, ewa_marked_batches=marked, fits=lf, marker=mk,
                          rng=dict(seed=seed, sd=sd, columns=batches)))
        fits[line], rs[line] = lf, lr
        for name, arr in lr.items():
            if arr is not None:
                for q in ("S_min", "E_min", "B_crit"):
                    arrays[f"t{k}_l{line}_{name}_{q}"] = arr[q]
        arrays[f"t{k}_l{line}_seed"] = np.array(seed, dtype=np.int64)
    ratios, sub = [], []
    marked_lines = {l["line"] for l in lines if l["ewa_marked_batches"]}
    for a, b in RATIO_PAIRS:
        note = "EWAの上端の印の組を含む" if (a in marked_lines or b in marked_lines) else None
        ratios.append(dict(pair=[a, b], **ratio_record(f"{a}/{b}", fits[a]["main"], fits[b]["main"], rs[a]["main"],
                                                       rs[b]["main"], note)))
        if "four" in fits[a] or "four" in fits[b]:
            fa, fb = fits[a].get("four", fits[a]["main"]), fits[b].get("four", fits[b]["main"])
            ra, rb = rs[a].get("four", rs[a]["main"]), rs[b].get("four", rs[b]["main"])
            sub.append(dict(pair=[a, b], kind="four_point", **ratio_record(f"{a}/{b} (4 points)", fa, fb, ra, rb)))
        if "ewa_excl" in fits[a] or "ewa_excl" in fits[b]:
            fa, fb = fits[a].get("ewa_excl", fits[a]["main"]), fits[b].get("ewa_excl", fits[b]["main"])
            ra, rb = rs[a].get("ewa_excl", rs[a]["main"]), rs[b].get("ewa_excl", rs[b]["main"])
            sub.append(dict(pair=[a, b], kind="ewa_excl",
                            **ratio_record(f"{a}/{b} (without the EWA-marked groups)", fa, fb, ra, rb)))
    return lines, dict(k=k, ratios=ratios, sub_ratios=sub), arrays


def seed2_refit(grecs, sigma):
    """todo5 図Aの解析 10 (request 4.6): every line's fit of log S_2 (and the 4-point fit of a line with added
    batches), 10,000 refits with sd sigma-hat and seed 7100 + line; points and resamples only."""
    lines, arrays = [], {}
    for line in LINES:
        gl = sorted((r for r in grecs if r["line"] == line), key=lambda r: r["batch"])
        batches = [r["batch"] for r in gl]
        seed = SEED_SEED2 + line
        noise = None if sigma is None else np.random.default_rng(seed).normal(0.0, sigma, size=(I5.N_RESAMPLE,
                                                                                                 len(gl)))
        use = [i for i, r in enumerate(gl) if finite(r["main"]["S2"])]
        y = [math.log(gl[i]["main"]["S2"]) for i in use]
        recs = {}
        sets = [("main", use)]
        if any(b not in I4.BASE_BATCHES for b in batches):
            sets.append(("four", [i for i in use if batches[i] in I4.BASE_BATCHES]))
        for name, idx in sets:
            yy = [y[use.index(i)] for i in idx]
            rec = dict(name=name, batches=[batches[i] for i in idx], status=None, why=None, S_min_2=None,
                       E_min_2=None, B_crit=None, solved_by=None, rng=dict(seed=seed, sd=sigma, columns=batches))
            if len(idx) < 3:
                rec.update(status="undetermined", why="fewer than 3 points")
            else:
                Bv = np.array([batches[i] for i in idx], dtype=np.float64)
                f = fit_many(np.array([yy]), Bv)
                rec.update(status="fitted", S_min_2=float(np.exp(f["logS"][0])), E_min_2=float(np.exp(f["logE"][0])),
                           B_crit=float(f["Bc"][0]), solved_by=HOW[int(f["how"][0])])
                if noise is not None:
                    fr = fit_many(np.array(yy)[None, :] + noise[:, idx], Bv)
                    arrays[f"l{line}_{name}_S_min"] = np.exp(fr["logS"])
                    arrays[f"l{line}_{name}_E_min"] = np.exp(fr["logE"])
                else:
                    rec["why"] = "sigma-hat is not determined (m = 0): no resamples"
            recs[name] = rec
        arrays[f"l{line}_seed"] = np.array(seed, dtype=np.int64)
        lines.append(dict(line=line, fits=recs))
    return dict(format=FORMAT, sd=sigma, lines=lines), arrays


# ----------------------------------------------------------------------------- copied decisions and rule 13

COPIED = ("first_check", "stopping_check", "aux_rule", "aux_rule_l3_b1048576", "rule13_l1", "rule13_l2", "rule13_l3")


def copied(root, grecs):
    """todo5 図Aの解析 7 (request 4.5): the decisions' values and SHA-256; rule 13 recomputed from the re-read S_1 and
    S_2 must give the file's added and both sides' judged and add."""
    out, inputs = {}, []
    for name in COPIED:
        value, path, sha = I5.read_decision(root, name)
        if value is None:
            if name == "aux_rule_l3_b1048576":
                out[name] = dict(value=None, sha256=None, why="not written (no line 3 group at 1,048,576)")
                continue
            raise ValueError(f"decisions/{name}.json is not there")
        out[name] = dict(value=value, sha256=sha)
        inputs.append(dict(path=f"{I5.TODO4}/decisions/{name}.json", sha256=sha))
    sc = out["stopping_check"]["value"] or {}
    out["stopping_check_same"] = [dict(group_id=p.get("group_id"), same=p.get("same"))
                                  for p in sc.get("per_batch") or []]
    checks = []
    for line in LINES:
        S = {r["batch"]: (r["main"]["S1"], r["main"]["S2"]) for r in grecs
             if r["line"] == line and r["batch"] in I4.BASE_BATCHES}
        got = R4.rule13(S)
        want = out[f"rule13_l{line}"]["value"]
        same = (got["added"] == want.get("added") and
                all(got[s]["judged"] == (want.get(s) or {}).get("judged") and
                    got[s]["add"] == (want.get(s) or {}).get("add") for s in ("high", "low")))
        if not same:
            raise ValueError(f"decisions/rule13_l{line}.json: rule 13 from the re-read S is not the file's "
                             "(added, judged or add)")
        checks.append(dict(line=line, same=True, added=got["added"]))
    out["rule13_recheck"] = checks
    return out, inputs


# ----------------------------------------------------------------------------- the files

def npz_bytes(arrays):
    """An .npz whose bytes depend on the arrays alone (numpy.savez stamps the time in the zip entries)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            z.writestr(info, b.getvalue())
    return buf.getvalue()


def json_str(obj):
    return C.json_text(FE.jsonable(obj))


def write_bytes_checked(path, data):
    """exp07_common.write_checked for bytes: a temp file read back before the rename."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if tmp.read_bytes() != data:
        raise C.ToolError(f"{tmp.name} did not read back as written")
    os.replace(tmp, path)


def write_file(path, data):
    if isinstance(data, str):
        C.write_checked(path, data)
    else:
        write_bytes_checked(path, data)
    return C.sha256_file(path)


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "inf" if x == INF else ("nan" if math.isnan(x) else repr(x))
    return str(x)


def table_csv(grecs, lines_out, ratios_out):
    """todo5 図Aの解析 9's table (main target): groups, lines and line differences."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["section", "line", "batch", "pair", "field", "value"])
    for r in grecs:
        m = r["main"]
        for f in ("S1", "S2", "Sbar", "E2"):
            w.writerow(["group", r["line"], r["batch"], "", f, fmt(m[f])])
        flags = [n for n, on in (("unreached", m["marks"]["unreached"]), ("S2_missing", m["marks"]["S2_missing"]),
                                 ("ewa_upper", (m["marks"].get("ewa") or {}).get("marked")),
                                 ("lr_edge", (m["marks"].get("lr_edge") or {}).get("at_end"))) if on]
        w.writerow(["group", r["line"], r["batch"], "", "marks", ";".join(flags)])
    for ln in lines_out:
        if ln["k"] != 0:
            continue
        f = ln["fits"]["main"]
        w.writerow(["line", ln["line"], "", "", "B_crit", fmt(f["B_crit"])])
        iv = f.get("interval") or {}
        w.writerow(["line", ln["line"], "", "", "interval", f"{fmt(iv.get('lo'))}..{fmt(iv.get('hi'))}"])
        w.writerow(["line", ln["line"], "", "", "statement", (f.get("statement") or {}).get("text", f["why"] or "")])
        mk = f.get("marks") or {}
        w.writerow(["line", ln["line"], "", "", "marks", ";".join(n for n in ("hyperbola_mismatch",
                                                                          "outside_measured_range") if mk.get(n))])
        p = ln["marker"]["point"]
        w.writerow(["line", ln["line"], "", "", "marker", f"{p['kind']}:{fmt(p['value'])}"])
        mi = ln["marker"].get("interval") or {}
        if "lo" in mi:
            w.writerow(["line", ln["line"], "", "", "marker_interval",
                        f"{mi['lo']['kind']}:{fmt(mi['lo']['value'])}..{mi['hi']['kind']}:{fmt(mi['hi']['value'])}"])
    for r in ratios_out["targets"][0]["ratios"]:
        iv = r.get("interval") or {}
        w.writerow(["ratio", "", "", r["name"], "point", fmt(r["point"])])
        w.writerow(["ratio", "", "", r["name"], "interval", f"{fmt(iv.get('lo'))}..{fmt(iv.get('hi'))}"])
        w.writerow(["ratio", "", "", r["name"], "statement", (r.get("statement") or {}).get("text", "")])
    return buf.getvalue()


CAPTION = """# Figure A (exp07 TODO5): training-level CBS $B_{\\mathrm{crit}}$

Steps to the target validation loss, $\\bar S = \\sqrt{S_1 S_2}$, against the batch size (tokens), for three MuonH
lines, with each line's fit $S(B) = S_{\\min} + E_{\\min}/B$ (least squares on $\\log \\bar S$, $S_{\\min}, E_{\\min} \\ge 0$).

- Lines: "MuonH, exact polar" (line 1; the exact polar factor $UV^\\top$ is computed in float64 by the Newton-Schulz
  iteration $X_{k+1} = 1.5X_k - 0.5(X_kX_k^\\top)X_k$ from $X/\\lVert X\\rVert_F$, run until $\\lVert XX^\\top -
  I\\rVert_F$ is below a fixed tolerance: `ns_converged`), "MuonH, no momentum (NS5)" (line 2) and "MuonH, Nesterov
  $\\beta$=0.95 (NS5)" (line 3).
- $S_1$ is the step count of the selected learning rate and EWA version (seed 1), $S_2$ that of a second seed at the
  same setting. Every value is read from EWA copies of the weights where an EWA version was selected.
- Setting the momentum to 0 affects the matrices only: the auxiliary AdamW keeps its $\\beta_1$.
- $B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}$ is the training-level CBS. It is a different quantity from Figure B's
  bound-based CBS $B^{\\mathrm{bnd}}_{\\mathrm{CBS}}(0.9)$.
- Dashed vertical lines: each line's $B_{\\mathrm{crit}}$ (drawn only when finite and positive); an arrow marks a
  one-sided statement ("at least" points right, "at most" points left). The grey dotted line has slope $-1$.
- Open markers: groups whose second seed did not reach the target ($S_2$ missing); $S_1$ is drawn and the group is
  left out of the fit. Symbols next to points: "e" the selected learning rate is an end of the grid, "u" the EWA
  upper-end mark ($\\tau^{\\max(S_1-W,0)} \\ge 5\\%$ for the next larger $\\tau$), "d" divergence after the target.
- Intervals: 95% ranges of 10,000 refits with normal noise of variance $\\hat\\sigma^2/2$ added to each $\\log\\bar S$;
  the table (figA_table.csv) gives the intervals, statements, marks, the $1/\\sqrt2$ marker and the line differences.
"""


def draw(grecs, lines_out, png, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 5.0), layout="constrained")
    allB, allS = [], []
    for ln in lines_out:
        if ln["k"] != 0:
            continue
        line, col = ln["line"], COLORS[ln["line"]]
        gl = [r for r in grecs if r["line"] == line]
        xs = [r["batch"] for r in gl if r["main"]["Sbar"] is not None]
        ys = [r["main"]["Sbar"] for r in gl if r["main"]["Sbar"] is not None]
        ax.plot(xs, ys, "o", color=col, label=LEGEND[line], ms=6, zorder=3)
        ho = [(r["batch"], r["main"]["S1"]) for r in gl if r["main"]["Sbar"] is None and finite(r["main"]["S1"])]
        if ho:
            ax.plot([b for b, _ in ho], [s for _, s in ho], "o", mfc="white", mec=col, ms=6, zorder=3)
        for r in gl:
            m = r["main"]
            sym = "".join(c for c, on in (("e", (m["marks"].get("lr_edge") or {}).get("at_end")),
                                          ("u", (m["marks"].get("ewa") or {}).get("marked")),
                                          ("d", any(bool(v) for v in (m["marks"].get("after_target_nonfinite")
                                                                      or {}).values()))) if on)
            yv = m["Sbar"] if m["Sbar"] is not None else (m["S1"] if finite(m["S1"]) else None)
            if sym and yv is not None:
                ax.annotate(sym, (r["batch"], yv), textcoords="offset points", xytext=(5, 4), fontsize=7, color=col)
        allB += [r["batch"] for r in gl]
        allS += ys + [s for _, s in ho]
        f = ln["fits"]["main"]
        if f["status"] == "fitted" and xs:
            bb = np.geomspace(min(r["batch"] for r in gl) / 1.5, max(r["batch"] for r in gl) * 1.5, 200)
            ax.plot(bb, f["S_min"] + f["E_min"] / bb, "-", color=col, lw=1.2, zorder=2)
            if finite(f["B_crit"]) and f["B_crit"] > 0:
                ax.axvline(f["B_crit"], color=col, ls="--", lw=1.0, zorder=1)
            st = f.get("statement") or {}
            if st.get("kind") in ("at_least", "at_most") and finite(st.get("bound")) and st["bound"] > 0:
                y0 = min(ys)
                dx = 1.6 if st["kind"] == "at_least" else 1 / 1.6
                ax.annotate("", xy=(st["bound"] * dx, y0), xytext=(st["bound"], y0),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
    if allB and allS:
        b0 = min(allB) / 1.5
        s0 = max(allS) * 1.2
        bb = np.geomspace(b0, max(allB) * 1.5, 2)
        ax.plot(bb, s0 * b0 / bb, ":", color="0.5", lw=1.0, label="slope $-1$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch size (tokens)")
    ax.set_ylabel(r"Steps to target $\bar S$")
    ax.set_title(r"Training-level CBS $B_{\mathrm{crit}}$ (Figure A)")
    ax.legend(loc="upper right", fontsize=8, framealpha=1)
    fig.savefig(png, dpi=300, metadata={"Software": None})
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)


def tool_record():
    return dict(todo5_figa_sha256=C.sha256_file(Path(__file__)), todo5_items_sha256=C.sha256_file(HERE / "todo5_items.py"),
                train_exp07_sha256=C.sha256_file(HERE / "train_exp07.py"),
                todo4_rules_sha256=C.sha256_file(HERE / "todo4_rules.py"),
                todo4_items_sha256=C.sha256_file(HERE / "todo4_items.py"),
                figb_estimate_sha256=C.sha256_file(HERE / "figb_estimate.py"), numpy=np.__version__)


# ----------------------------------------------------------------------------- the whole analysis

def analyze(root):
    """Every output's content: {name: bytes} (the figures drawn later), and the inputs."""
    root = Path(root)
    L_star, tpath, tsha = read_target(root)
    groups = I5.read_groups(root)
    runs = Runs(root, L_star)
    reread(groups, runs, L_star)
    grecs = [group_record(g, runs, L_star) for g in groups]
    sig = {k: sigmas(grecs, k) for k in TARGETS}
    lines_out, ratios_t, arrays = [], [], {}
    for k in TARGETS:
        ln, rt, ar = target_analysis(grecs, L_star, k, sig[k])
        lines_out += ln
        ratios_t.append(rt)
        arrays.update(ar)
    cop, dec_inputs = copied(root, grecs)
    s2, s2_arrays = seed2_refit(grecs, sig[0]["main"]["sigma"])
    target = dict(L_star=L_star, file=I5.TARGET_FILE["path"], sha256=tsha, deltas=list(I5.TARGET_DELTAS),
                  targets=[dict(k=k, target=target_of(L_star, k)) for k in TARGETS])
    inputs = [dict(path=I5.TARGET_FILE["path"], sha256=tsha)]
    for g in groups:
        for name, sha in g["sha256"].items():
            inputs.append(dict(path=f"{I5.TODO4}/groups/{g['group_id']}/{name}", sha256=sha))
    inputs += dec_inputs + runs.inputs()
    by_line = []
    for line in LINES:
        by_line.append(dict(line=line, legend=LEGEND[line], targets=[x for x in lines_out if x["line"] == line]))
    files = {
        "figA_groups.json": json_str(dict(format=FORMAT, target=target, groups=grecs)),
        "figA_lines.json": json_str(dict(format=FORMAT, sigma=[sig[k] for k in TARGETS], lines=by_line)),
        "figA_ratios.json": json_str(dict(format=FORMAT, targets=ratios_t)),
        "figA_copied.json": json_str(dict(format=FORMAT, **cop)),
        "figA_resamples.npz": npz_bytes(arrays),
        "figA_seed2_refit.json": json_str(s2),
        "figA_seed2_refit.npz": npz_bytes(s2_arrays),
        "figA_table.csv": table_csv(grecs, lines_out, dict(targets=ratios_t)),
        "figA_captions.md": CAPTION,
    }
    return dict(files=files, grecs=grecs, lines=lines_out, inputs=inputs, n_groups=len(groups), n_runs=len(runs.recs))


def write_outputs(out, res, root):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    shas = {}
    for name, data in res["files"].items():
        shas[name] = write_file(out / name, data)
    draw(res["grecs"], res["lines"], out / "figA.png", out / "figA.pdf")
    for name in ("figA.png", "figA.pdf"):
        shas[name] = C.sha256_file(out / name)
    manifest = dict(format=FORMAT, tool=tool_record(), root=str(Path(root)), inputs=res["inputs"],
                    outputs={n: shas[n] for n in sorted(shas)}, FOR_CD=FOR_CD)
    C.write_checked(out / "manifest.json", C.json_text(manifest))
    shas["manifest.json"] = C.sha256_file(out / "manifest.json")
    return shas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if Path(args.out).exists():
        print(f"ERROR: {Path(args.out).name} exists already; the output folder must be new", file=sys.stderr)
        return 1
    try:
        res = analyze(args.root)
        shas = write_outputs(args.out, res, args.root)
    except Exception as e:  # noqa: BLE001 - the type and the text, which carry no value
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"figA: complete, {res['n_groups']} groups, {res['n_runs']} runs read")
    for name in OUTPUTS:
        print(f"written: {name} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
