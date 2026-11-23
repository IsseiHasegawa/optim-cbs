#!/usr/bin/env python3
"""The reference implementation of spec 11-4d-2a (stream M stage 3, the judgment core), written by the review AI
(観点3) from todo9.md's text and the spec (c49b131e..., with its appendix B 19f2544f..., B.1-B.6), apart from
scripts/track3_muonh_s3_judge.py (G14, sec. 15, appendices A and B).

run(snapshot_dir, repo_root, s2_plan_sha256) reads only the snapshot folder (appendix A.1) and, under repo_root,
stage 2's plan JSON (read_s2_plan's checks, its SHA-256 replaced by the argument, B.1) and the 4-point JSON; it writes
<snapshot>/out_ref/summary.json (A.2, B.2, B.3), out_ref/ref_detail.json (the intermediate values) and
out_ref/ref_meta.json (Python, numpy, platform), and stops if out_ref/ exists. It never looks at the time. The command
line (after t*, the Mac's main working tree, .venv) checks the clock, the snapshot's time, numpy 2.5.3 and a clean
working tree, then calls run() with the working tree and the plan tool's S2_PLAN_SHA256 (B.1):

    python -B scripts/track3_muonh_s3_judge_ref.py <snapshot folder>

P1 (sec. 15): the summary's `reason` and `diff` are null (A.2 allows it); the G10 differences are written to
ref_detail.json as a record only; the sensitivity (sigma 0.0019) and the 0.0013-only intervals are not computed
(records of judge.json, not in the summary).

Shared with the repo (sec. 15, G14): track3_muonh_s3_ledger.load_runs, copy_point, fixed_point, parse_run_id,
FIRST_TEN; track3_muonh_s3_plan.decide_row, read_s2_plan, S2_PLAN_SHA256; track3_sweep_plan.Fit. Written here from
the text: the counted runs and the calibration runs, the classes, the seeds and the draws and their pairing, D and
its grid, 3.2-3, F1, F2, the intervals, the causes, U and U', the words, G4, G8, G9, the main conclusion and the
environment check.
"""
import argparse
import datetime
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

# ----------------------------------------------------------------------------- constants (spec sec. 3, appendix B)
SCHEMA_SNAPSHOT = "track3_muonh_s3_judge snapshot v1"
SCHEMA_SUMMARY = "track3_muonh_s3_judge summary v1"
T_STAR_TEXT = "2026-11-30T23:59:59-05:00"
T_STAR = datetime.datetime.fromisoformat(T_STAR_TEXT)
TIME_UTC = "%Y-%m-%d %H:%M:%S UTC"
TARGET = 3.28
SIGMA = 0.0013
N_DRAWS = 10_000
B1 = 524_288  # 1x
K_EQ_MAX = 10_375  # the T rule's K_max (5,439,488,000 / 524,288)
T_FIRST = 1_703_936_000
LEVELS = ("0950", "0929", "0975")
MAIN_LEVELS = ("0929", "0975")
BASE_LEVEL = "0950"
CONFIG_ROLES = ("adapt_up", "adapt_s1", "simple")
MAIN_BATCHES = (131072, 262144, 524288, 1048576, 2097152)
ELL = {"0950": 0, "0929": 1, "0975": 2}
C_OF = {"adapt_up": 1, "adapt_s1": 2, "simple": 3}
ESTIMATOR = {"adapt_up": "muonh_up", "adapt_s1": "s1_d0", "rep_up": "muonh_up"}


def seed_fixed(level):
    return 20261025 + 100 * 1 + ELL[level]


def seed_adaptive(role, level):
    return 20261925 + 100 * 1 + 10 * C_OF[role] + ELL[level]


BETA1 = -0.151338259857905  # BETA1_TODO8
M_BOUND = 1.96 * SIGMA / abs(BETA1)  # G4's m
PER_OCT = 100_000
LN_B0 = math.log(131072)
H = math.log(2) / PER_OCT  # the grid's step in ln b
S2_PLAN_REL = "experiments/exp03_track3_baseline/results/todo9_s2_plan_20261101T1354.json"
BASE_JSON_REL = "experiments/exp03_track3_baseline/results/todo9_s3_base_batches.json"
BASE_JSON_SHA256 = "aa42a10fab0d7949e4792e90511ed78ab3ece7b266baac1ef71e418d47745e1a"
NUMPY_VERSION = "2.5.3"
ENV_LIMIT = 0.004
# B.4 f: scipy.stats.t.ppf(0.975, df), scipy 1.18.1, numpy 2.5.3 (repr)
T975 = {1: 12.706204736174694, 2: 4.302652729749462, 3: 3.1824463052837078, 4: 2.7764451051977934,
        5: 2.5705818356363146, 6: 2.4469118511449786, 7: 2.364624251592784, 8: 2.306004135204166,
        9: 2.262157162798205, 10: 2.228138851986274, 11: 2.200985160091639, 12: 2.1788128296672284,
        13: 2.1603686564627913, 14: 2.144786687917804, 15: 2.131449545559776, 16: 2.1199052992212546,
        17: 2.1098155778333156, 18: 2.1009220402410382, 19: 2.0930240544083087, 20: 2.085963447265864}
DATA_STATES = ("censored_above", "unidentified", "unfittable", "censored_below", "cannot_plan")
KSTAR_LESS = ("unidentified", "unfittable", "censored_below", "cannot_plan")
# B.2: the words
W_MAIN = dict(below="支持", above="否定", across="決まらない", no_interval="決まらない（未定が2.5%を超えた）",
              data="決まらない（データの理由）", g9="決まらない（曲線の点が2つ未満）", bound="否定")
W_EXPLORE = dict(below="内側", above="外側", across="区間が0をまたぐ", no_interval="未定が2.5%を超えて区間なし",
                 data="データの理由（3.2の6）", g9="データの理由（曲線の点が2つ未満）", bound="界の値で外側")
OUT, NOT_DONE = "出た", "行えなかった"
SUPPORTED, NOT_SUPPORTED, NOT_IN_TIME = "RQ3（主）は支持された", "支持されなかった", "2026-12-05までに行えなかった"


class RefError(Exception):
    pass


# ----------------------------------------------------------------------------- small parts

def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    try:
        return sha256_bytes(Path(path).read_bytes())
    except OSError as e:
        raise RefError(f"{path} cannot be read ({type(e).__name__})") from None


def inside(snap, rel):
    """The file rel of the snapshot folder; RefError if rel leaves the folder."""
    p = (snap / str(rel)).resolve()
    if snap.resolve() not in p.parents:
        raise RefError(f"{rel!r} is not a path inside the snapshot folder")
    return p


def parse_offset_time(text, what):
    """Sec. 5: an ISO 8601 time with its UTC offset (track3_ledger.now_text); RefError without one or unreadable."""
    if not isinstance(text, str):
        raise RefError(f"{what} {text!r} is not a time")
    try:
        t = datetime.datetime.fromisoformat(text)
    except ValueError:
        raise RefError(f"{what} {text!r} cannot be read as ISO 8601") from None
    if t.tzinfo is None or t.utcoffset() is None:
        raise RefError(f"{what} {text!r} has no UTC offset")
    return t


def parse_utc(text, what):
    try:
        return datetime.datetime.strptime(text, TIME_UTC).replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError):
        raise RefError(f"{what} {text!r} is not '{TIME_UTC}'") from None


def g3(entries):
    """G3: job id as a number, then run_id."""
    return sorted(entries, key=lambda e: (e["job"], e["run_id"]))


def role_kind(role, level):
    if role == "adapt_up":
        return "主" if level in MAIN_LEVELS else "記述"
    return "副" if role == "adapt_s1" else "探索"


def words_of(kind):
    return W_MAIN if kind in ("主", "副") else W_EXPLORE


def jfloat(x):
    return None if x is None else float(x)


# ----------------------------------------------------------------------------- the inputs (sec. 4, A.1, B.1, B.5)

def read_manifest(snap):
    path = snap / "manifest.json"
    try:
        raw = path.read_bytes()
        m = json.loads(raw)
    except (OSError, ValueError) as e:
        raise RefError(f"{path} cannot be read ({type(e).__name__})") from None
    if not isinstance(m, dict) or m.get("schema") != SCHEMA_SNAPSHOT:
        raise RefError(f"{path} is not a '{SCHEMA_SNAPSHOT}' manifest")
    if m.get("t_star") != T_STAR_TEXT:
        raise RefError(f"the manifest's t_star is {m.get('t_star')!r}, not {T_STAR_TEXT}")
    for f in m.get("files") or []:
        if sha256_file(inside(snap, f.get("copy"))) != f.get("sha256"):
            raise RefError(f"the copy {f.get('copy')} is not the file of the manifest (SHA-256), B.5")
    return m, sha256_bytes(raw)


def read_inputs(snap, manifest):
    """s3_inputs.json of the snapshot: {estimator: the version its failed recheck made} (as read_inputs' rechecks: the
    last recheck line of an estimator), the base_interval batches; each line's file checked (B.5)."""
    path = snap / "input" / "s3_inputs.json"
    try:
        lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise RefError(f"{path} cannot be read ({type(e).__name__})") from None
    imap = manifest.get("inputs_path_map") or {}
    rechecks, base_batches = {}, []
    for n, line in enumerate(lines):
        kind = line.get("kind")
        if kind not in ("calib", "recheck", "base_interval"):
            raise RefError(f"s3_inputs.json line {n} has the kind {kind!r}")
        if parse_utc(line.get("added_time_utc"), f"s3_inputs.json line {n} added_time_utc") > T_STAR:
            raise RefError(f"s3_inputs.json line {n} was added after t* (G12, B.5)")
        rel = imap.get(line.get("path"))
        if rel is None:
            raise RefError(f"s3_inputs.json line {n}: its path {line.get('path')!r} is not in inputs_path_map")
        f = inside(snap, rel)
        if sha256_file(f) != line.get("sha256"):
            raise RefError(f"s3_inputs.json line {n}: {rel} is not the file of the line (SHA-256), B.5")
        if kind == "recheck":
            rechecks[line.get("estimator")] = line
        elif kind == "base_interval":
            try:
                got = json.loads(f.read_text()).get("batches")
            except (OSError, ValueError, AttributeError):
                got = None
            for b in got if isinstance(got, list) else []:
                if b not in base_batches:
                    base_batches.append(b)
    new_version = {}
    for e, line in rechecks.items():
        if line.get("passed") is False:
            if not is_int(line.get("version")):
                raise RefError(f"the failed recheck of {e} has no version")
            new_version[e] = line["version"]
    return dict(new_version=new_version, base_batches=base_batches, n_lines=len(lines))


def read_repo(repo_root, s2_plan_sha256):
    """B.1: stage 2's plan through read_s2_plan (its SHA-256 replaced by the argument), its levels[].points, and the
    4-point JSON (SHA-256 checked)."""
    s2_path = Path(repo_root) / S2_PLAN_REL
    saved = P.S2_PLAN_SHA256
    try:
        P.S2_PLAN_SHA256 = s2_plan_sha256
        s2 = P.read_s2_plan(s2_path)
    except (P.PlanError, OSError, KeyError, TypeError, ValueError) as e:
        raise RefError(f"stage 2's plan {s2_path}: {type(e).__name__}: {e}") from None
    finally:
        P.S2_PLAN_SHA256 = saved
    raw = s2_path.read_bytes()
    if sha256_bytes(raw) != s2_plan_sha256:
        raise RefError(f"{s2_path} changed while it was read")
    data = json.loads(raw)
    points = {lv["level"]: list(lv.get("points") or []) for lv in data["levels"]}
    base_path = Path(repo_root) / BASE_JSON_REL
    raw = base_path.read_bytes() if base_path.is_file() else b""
    if sha256_bytes(raw) != BASE_JSON_SHA256:
        raise RefError(f"{base_path} is not the 4-point JSON (SHA-256 {BASE_JSON_SHA256[:8]}...)")
    batches = json.loads(raw)["batches"]
    if sorted(set(batches)) != list(batches) or any(b not in MAIN_BATCHES for b in batches):
        raise RefError(f"the 4-point JSON's batches {batches} are not batches of {MAIN_BATCHES}")
    return dict(kmax=dict(s2["k_max"]), points=points, base_batches=tuple(batches))


# ----------------------------------------------------------------------------- the counted runs (sec. 5, G8, B.4 b)

def is_calibration(role, plan_version, new_version):
    """Sec. 5: adapt_up, adapt_s1 or rep_up on a plan version below the one its estimator's failed recheck made."""
    if role not in ESTIMATOR:
        return False
    v = new_version.get(ESTIMATOR[role])
    return v is not None and is_int(plan_version) and plan_version < v


def collect_runs(snap, manifest, new_version):
    """(counted {label: entry}, diverged units, the not-counted runs and why)."""
    recs = L.load_runs(snap / "input" / "ledger")
    cmap = manifest.get("check_path_map") or {}
    counted, diverged, skipped = {}, set(), []
    for r in recs:
        rid = r.get("run_id")
        pr = L.parse_run_id(rid)
        if pr is None:
            raise RefError(f"a ledger has the run_id {rid!r}")
        role, level = pr["role"], pr["level"]
        unit = f"fixed_mu{level}_B{pr['batch_tokens']}" if role == "fixed" else f"{role}_mu{level}"
        if r.get("check_path") is not None:
            rel = cmap.get(r["check_path"])
            if rel is None:
                raise RefError(f"{rid}: its check_path {r['check_path']!r} is not in check_path_map (B.5)")
            r = dict(r, check_path=str(inside(snap, rel)))
        if r.get("start_time") is not None:
            parse_offset_time(r["start_time"], f"{rid} start_time")
        end = parse_offset_time(r["end_time"], f"{rid} end_time") if r.get("end_time") is not None else None
        ended = end is not None and end <= T_STAR
        if role == "fixed" and r.get("status") == "complete" and ended and r.get("check_exit") is None:
            raise RefError(f"{rid} is a complete fixed run ended by t* without check_exit (G12, B.5)")
        if r.get("invalid") is True:
            skipped.append((rid, "invalid"))
            continue
        if is_calibration(role, r.get("plan_version"), new_version):
            skipped.append((rid, "calibration run"))
            continue
        if r.get("diverged") is True:
            if ended:
                diverged.add(unit)
            skipped.append((rid, "diverged" + ("" if ended else " after t*")))
            continue
        if r.get("status") != "complete" or not ended:
            skipped.append((rid, f"{r.get('status')}, end_time {r.get('end_time')}"))
            continue
        pt = L.fixed_point(r) if role == "fixed" else L.copy_point(r)
        if pt is None:
            raise RefError(f"{rid} is complete by t*, no point, not invalid and no calibration run (G12, B.5)")
        label = pr["label"]
        if label in counted:
            raise RefError(f"two counted runs of {label}: {counted[label]['run_id']} and {rid} (sec. 5)")
        e = dict(label=label, run_id=rid, role=role, level=level, job=int(pr["job"]), end_time=r["end_time"])
        if role == "fixed":
            if pt["K"] != pr["train_steps"] or r.get("batch_tokens") != pr["batch_tokens"]:
                raise RefError(f"{rid}: its ledger's batch and K are not its run_id's")
            e.update(b=pr["batch_tokens"], K=pt["K"], L=pt["L"])
        else:
            if pt["T"] != pr["tokens"] or not is_int(pt["steps"]) or pt["steps"] <= 0:
                raise RefError(f"{rid}: its tokens are not its run_id's or it has no step count")
            e.update(T=pt["T"], steps=pt["steps"], L=pt["L"])
        counted[label] = e
    return counted, diverged, skipped


# ----------------------------------------------------------------------------- the curve and D (secs. 3, 8)

def node_index(b):
    """The grid index of a batch (131072 x 2^k): 100,000 k."""
    q, r = divmod(int(b), 131072)
    if r or q <= 0 or q & (q - 1):
        raise RefError(f"batch {b} is not 131072 times a power of 2")
    return (q.bit_length() - 1) * PER_OCT


def exclude(pts):
    """3.2-4: drop a point beaten in both ln tokens and ln steps (both <=, one <) by another. pts: [(b, ln K)]."""
    v = [(math.log(b) + lk, lk) for b, lk in pts]
    keep = []
    for i, (t, s) in enumerate(v):
        if not any(j != i and t2 <= t and s2 <= s and (t2 < t or s2 < s) for j, (t2, s2) in enumerate(v)):
            keep.append(pts[i])
    return keep


def segments(pts):
    """The pieces of the curve through pts (sorted by b): K = A + C/b between neighbours (b in tokens), a straight line
    in (ln tokens, ln steps) where A <= 0."""
    out = []
    for (b1, lk1), (b2, lk2) in zip(pts, pts[1:]):
        k1, k2 = math.exp(lk1), math.exp(lk2)
        a = (b2 * k2 - b1 * k1) / (b2 - b1)
        c = b1 * b2 * (k1 - k2) / (b2 - b1)
        out.append((node_index(b1), node_index(b2), b1, b2, lk1, lk2, a, c))
    return out


def curve_at(seg, i):
    """(ln tokens, ln steps) of the curve at grid index i of the piece seg; the measured K at the nodes."""
    i1, i2, b1, b2, lk1, lk2, a, c = seg
    if i == i1:
        return math.log(b1) + lk1, lk1
    if i == i2:
        return math.log(b2) + lk2, lk2
    if a > 0:
        lb = LN_B0 + i * H
        ls = math.log(a + c / math.exp(lb))
        return lb + ls, ls
    u = (i - i1) / (i2 - i1)
    t1, t2 = math.log(b1) + lk1, math.log(b2) + lk2
    return t1 + u * (t2 - t1), lk1 + u * (lk2 - lk1)


def best(idx, vals, lT, lS):
    """Sec. 8: (D, Q's index, side) over the given grid points (sorted by index; ties: the smaller ln b)."""
    fout = [min(lT - t, lS - s) for t, s in vals]
    q = max(range(len(idx)), key=lambda j: (fout[j], -j))
    if fout[q] > 0:
        return fout[q], idx[q], "out"
    fin = [min(t - lT, s - lS) for t, s in vals]
    q = max(range(len(idx)), key=lambda j: (fin[j], -j))
    if fin[q] > 0:
        return -fin[q], idx[q], "in"
    return None, None, "neither"


def d_fast(pts, lT, lS):
    """D on the grid of sec. 3, at the grid points around b-bar and the nodes only (A.3: on a curve after the exclusion,
    min(.,.) is unimodal along the grid with its top where ln b crosses ln b-bar, so this is the full grid's value)."""
    segs = segments(pts)
    xb = (lT - lS - LN_B0) / H
    cand = {}
    for seg in segs:
        for i in (seg[0], seg[1]):
            cand.setdefault(i, seg)
        if seg[0] - 4 <= xb <= seg[1] + 4:
            c = math.floor(xb)
            for i in range(c - 3, c + 5):
                if seg[0] <= i <= seg[1]:
                    cand.setdefault(i, seg)
    idx = sorted(cand)
    return best(idx, [curve_at(cand[i], i) for i in idx], lT, lS)


def d_full(pts, lT, lS):
    """D on every grid point of the curve's range (for the tests)."""
    idx, vals = [], []
    for n, seg in enumerate(segments(pts)):
        last = n == len(pts) - 2
        for i in range(seg[0], seg[1] + 1 if last else seg[1]):
            idx.append(i)
            vals.append(curve_at(seg, i))
    return best(idx, vals, lT, lS)


def d_rules(curve, klass, batches, lT, lS, d_of=d_fast):
    """One computation of D (sec. 8, 10): curve [(b, ln K*)] of the curve points (every one with a K*), klass {b: class}
    of the level's batches. (D, set()) or (None, causes) with causes {('m', b) | ('d', why)}."""
    pts = exclude(sorted(curve))
    if len(pts) < 2:
        return None, {("d", "F2")}
    d, qi, side = d_of(pts, lT, lS)
    kept = [b for b, _ in pts]
    if side == "neither":
        if math.log(kept[0]) <= lT - lS <= math.log(kept[-1]):
            return None, {("d", "F1")}
        lts = [math.log(b) + lk for b, lk in pts]
        lss = [lk for _, lk in pts]
        big = lT > max(lts) or lS < min(lss)
        small = lT < min(lts) or lS > max(lss)
        if big == small:
            return None, {("d", "ii both or neither end")}
        if big:
            beyond = [b for b in batches if klass[b] == "missing" and b > kept[-1]]
            near = min(beyond) if beyond else None
        else:
            beyond = [b for b in batches if klass[b] == "missing" and b < kept[0]]
            near = max(beyond) if beyond else None
        return None, ({("m", near)} if near is not None else {("d", "ii no missing point beyond the end")})
    causes = set()
    for b in batches:
        if klass[b] not in ("missing", "data"):
            continue
        left = [x for x in kept if x < b]
        right = [x for x in kept if x > b]
        if left and right and node_index(left[-1]) <= qi <= node_index(right[0]):
            causes.add(("m" if klass[b] == "missing" else "d", b))
    if causes:
        return None, causes
    return d, set()


# ----------------------------------------------------------------------------- fits and draws (secs. 6, 9)

def refit_lnk(fit, noise):
    """ln K* of each draw: the fit's values + the draw's columns, fitted again; nan where beta >= 0 (3.2-5)."""
    y = (fit.alpha + fit.beta * fit.x) + noise
    beta = ((y - y.mean(axis=1, keepdims=True)) * (fit.x - fit.xbar)).sum(axis=1) / fit.sxx
    alpha = y.mean(axis=1) - beta * fit.xbar
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(beta < 0, (TARGET - alpha) / beta, np.nan)


class StepsLine:
    """Sec. 6 (G6): ln steps by ln T between the two runs around T, the nearest two outside the runs' range."""

    def __init__(self, runs):
        pairs = sorted((math.log(e["T"]), math.log(e["steps"])) for e in runs)
        self.lt = np.array([p[0] for p in pairs])
        self.ls = np.array([p[1] for p in pairs])

    def at(self, x):
        i = np.clip(np.searchsorted(self.lt, x, side="right") - 1, 0, len(self.lt) - 2)
        x0, x1, y0, y1 = self.lt[i], self.lt[i + 1], self.ls[i], self.ls[i + 1]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def outside(self, x):
        return bool(x < self.lt[0] or x > self.lt[-1])


def fixed_draws(level, batches, fixed, counted):
    """Sec. 9 (G3, B.4 c): one generator per level, one normal(0, 0.0013, (10000, runs)) over the counted runs of the
    level's batches; {b: ln K* draws} of the curve points."""
    runs = g3([e for e in counted.values() if e["role"] == "fixed" and e["level"] == level and e["b"] in batches])
    rng = np.random.default_rng(seed_fixed(level))
    noise = rng.normal(0.0, SIGMA, size=(N_DRAWS, len(runs)))
    out = {}
    for b in batches:
        if fixed[b]["class"] != "curve":
            continue
        cols = [i for i, e in enumerate(runs) if e["b"] == b]
        fit = TP.Fit([runs[i]["K"] for i in cols], [runs[i]["L"] for i in cols])
        out[b] = refit_lnk(fit, noise[:, cols])
    return out, [e["run_id"] for e in runs]


def adaptive_draws(role, level, runs, fit, line, sigma_a, sigma_steps):
    """Sec. 9 (G2): normal(0, sigma_a, (10000, runs)), then normal(0, sigma_hat_steps, 10000), one generator."""
    rng = np.random.default_rng(seed_adaptive(role, level))
    noise = rng.normal(0.0, sigma_a, size=(N_DRAWS, len(runs)))
    snoise = rng.normal(0.0, sigma_steps, size=N_DRAWS)
    lT = refit_lnk(fit, noise) + math.log(B1)
    lS = line.at(lT) + snoise
    return lT, lS


# ----------------------------------------------------------------------------- G4 (sec. 10)

def bound_of(runs):
    """G4: (T_u, steps_u, T_low) of the configuration's counted runs, or None (no bound or a guard fails)."""
    rs = sorted(runs, key=lambda e: e["T"])
    t_low = min((e["T"] for e in rs if e["L"] <= TARGET), default=math.inf)
    ups = [e for e in rs if e["L"] > TARGET and e["T"] < t_low]
    if not ups:
        return None
    u = max(ups, key=lambda e: e["T"])
    upto = [e for e in rs if e["T"] <= u["T"]]
    if len(upto) >= 2 and any(b["L"] >= a["L"] for a, b in zip(upto, upto[1:])):
        return None
    if len(rs) >= 2 and any(b["steps"] <= a["steps"] for a, b in zip(rs, rs[1:])):
        return None
    return dict(T_u=u["T"], steps_u=u["steps"], T_low=t_low)


def bound_rejects(bound, curve_points):
    """A fixed point with its K* (before the exclusion) at or below both bounds times e^-m."""
    if bound is None:
        return False
    lt_u, ls_u = math.log(bound["T_u"]) - M_BOUND, math.log(bound["steps_u"]) - M_BOUND
    return any(math.log(b) + lk <= lt_u and lk <= ls_u for b, lk in curve_points)


# ----------------------------------------------------------------------------- the environment check (sec. 13)

def env_check(counted, s2_points):
    ds = []
    for level in MAIN_LEVELS:
        for b, k in L.FIRST_TEN[level]:
            if (b, k) == (B1, 3250):
                continue
            same = [p for p in s2_points.get(level, []) if p.get("batch_tokens") == b and p.get("K") == k]
            if len(same) != 1:
                raise RefError(f"stage 2's plan has {len(same)} points at level {level} B {b} K {k}, not one (B.4 e)")
            run = counted.get(f"fixed_mu{level}_B{b}_K{k}")
            if run is not None:
                ds.append((f"{level}_B{b}_K{k}", run["L"] - float(same[0]["L"])))
    n = len(ds)
    out = dict(n_pairs=n, mean_d=None, lo=None, hi=None, verdict="判定できない")
    if n == 0:
        return out, ds
    mean = math.fsum(d for _, d in ds) / n
    out["mean_d"] = mean
    if n < 2:
        return out, ds
    if n - 1 not in T975:
        raise RefError(f"{n} pairs: no t quantile for {n - 1} degrees of freedom (B.4 f)")
    s = math.sqrt(math.fsum((d - mean) ** 2 for _, d in ds) / (n - 1))
    half = T975[n - 1] * s / math.sqrt(n)
    out.update(lo=mean - half, hi=mean + half, verdict="合" if abs(mean) < ENV_LIMIT else "クラスタの不一致")
    return out, ds


# ----------------------------------------------------------------------------- the judgment

def judge_config(role, level, counted, diverged, fixed_level, sig, fixed_draw_cache, base_batches):
    key = f"{role}_mu{level}"
    kind = role_kind(role, level)
    W = words_of(kind)
    runs = g3([e for e in counted.values() if e["role"] == role and e["level"] == level])
    batches = base_batches if level == BASE_LEVEL else MAIN_BATCHES
    klass = {b: fixed_level[b]["class"] for b in batches}
    curve_pt = [(b, fixed_level[b]["ln_kstar"]) for b in batches if klass[b] == "curve"]
    n_missing = sum(1 for b in batches if klass[b] == "missing")
    if runs:
        state = P.decide_row([dict(K=e["T"] // B1, L=e["L"], run_id=e["label"]) for e in runs], K_EQ_MAX, B1,
                             key)["state"]
    else:
        state = "no_points"
    res = dict(role_kind=kind, state=state, case=None, outcome=None, word=None, reason=None, ln_T_star=None,
               ln_steps_star=None, D=None, lo=None, hi=None, n_undetermined=None, n_missing_only=None)
    det = dict(runs=[e["run_id"] for e in runs], diverged=key in diverged)
    if state == "identified":
        res["case"] = "a"
    elif state in DATA_STATES or (state in ("next", "no_points") and key in diverged):
        res["case"] = "b"
    elif state in ("next", "no_points"):
        res["case"] = "c"
    else:
        raise RefError(f"{key}: the T rule's state {state!r}")
    if res["case"] in ("b", "c"):
        bound = bound_of(runs)
        rejects = bound_rejects(bound, curve_pt)
        det.update(bound=bound, bound_rejects=rejects)
        if rejects:
            res.update(outcome=OUT, word=W["bound"])
        elif res["case"] == "b":
            res.update(outcome=OUT, word=W["data"])
        else:
            res["outcome"] = NOT_DONE
        return key, res, det
    # (a): T*, steps*, the point value
    fit = TP.Fit([e["T"] // B1 for e in runs], [e["L"] for e in runs])
    lT = (TARGET - fit.alpha) / fit.beta + math.log(B1)
    line = StepsLine(runs)
    lS = float(line.at(lT))
    res.update(ln_T_star=lT, ln_steps_star=lS)
    det.update(extrapolated_steps=line.outside(lT), n_curve=len(curve_pt), n_missing=n_missing)
    if len(curve_pt) >= 2:
        d, causes = d_rules(curve_pt, klass, batches, lT, lS)
        res["D"] = d
        det["point_causes"] = sorted(map(list, causes), key=str)
    if sig is None:  # B.4 a: 3 (sigma-hat) first
        res["outcome"] = NOT_DONE
        det["why"] = "no sigma-hat"
        return key, res, det
    if len(curve_pt) < 2:  # G9
        if len(curve_pt) + n_missing >= 2:
            res["outcome"] = NOT_DONE
        else:
            res.update(outcome=OUT, word=W["g9"])
        res["D"] = None
        det["why"] = "G9"
        return key, res, det
    if level not in fixed_draw_cache:
        fixed_draw_cache[level] = fixed_draws(level, batches, fixed_level, counted)
    lnk, fixed_cols = fixed_draw_cache[level]
    dT, dS = adaptive_draws(role, level, runs, fit, line, sig["sigma_a"], sig["sigma_hat_steps"])
    ident = [b for b in batches if klass[b] == "curve"]
    D = np.full(N_DRAWS, np.nan)
    und = mo = 0
    tally = {}
    for k in range(N_DRAWS):
        if not math.isfinite(dT[k]):
            causes = {("d", "T* (beta >= 0)")}
        else:
            curve = [(b, float(lnk[b][k])) for b in ident]
            if any(not math.isfinite(v) for _, v in curve):
                causes = {("d", "3.2-5")}
            else:
                d, causes = d_rules(curve, klass, batches, float(dT[k]), float(dS[k]))
                if d is not None:
                    D[k] = d
                    continue
        und += 1
        if all(c[0] == "m" for c in causes):
            mo += 1
        name = "+".join(sorted(f"{c[0]}:{c[1]}" for c in causes))
        tally[name] = tally.get(name, 0) + 1
    res.update(n_undetermined=und, n_missing_only=mo)
    det.update(fixed_columns=fixed_cols, causes=tally, draws=dict(lT=dT, lS=dS, D=D))
    outcome, word, lo, hi = verdict(kind, D, und, mo)
    res.update(outcome=outcome, word=word, lo=lo, hi=hi)
    return key, res, det


def verdict(kind, d_draws, und, mo):
    """Sec. 9-10 for (a): (outcome, word, lo, hi) from the draws' D (nan: undetermined), U and U'."""
    W = words_of(kind)
    if und * 40 <= N_DRAWS:  # U <= 2.5%: the interval of the determined draws
        lo, hi = np.percentile(d_draws[np.isfinite(d_draws)], [2.5, 97.5])
        lo, hi = float(lo), float(hi)
        return OUT, W["below"] if hi < 0 else W["above"] if lo > 0 else W["across"], lo, hi
    if (und - mo) * 40 <= N_DRAWS:  # U' <= 2.5%
        return NOT_DONE, None, None, None
    return OUT, W["no_interval"], None, None


def main_conclusion(a, b):
    out = [x["outcome"] == OUT for x in (a, b)]
    sup = [o and x["word"] == W_MAIN["below"] for o, x in zip(out, (a, b))]
    if all(sup):
        return SUPPORTED
    if all(out) or (any(out) and not any(sup)):
        return NOT_SUPPORTED
    return NOT_IN_TIME


def compute(snapshot_dir, repo_root, s2_plan_sha256):
    """Everything of the summary, without writing: (summary, detail)."""
    snap = Path(snapshot_dir)
    manifest, manifest_sha = read_manifest(snap)
    inputs = read_inputs(snap, manifest)
    repo = read_repo(repo_root, s2_plan_sha256)
    counted, diverged, skipped = collect_runs(snap, manifest, inputs["new_version"])
    # 6: the fixed batches
    fixed, fixed_by_level = {}, {}
    for level in LEVELS:
        batches = repo["base_batches"] if level == BASE_LEVEL else MAIN_BATCHES
        fixed_by_level[level] = {}
        for b in batches:
            unit = f"fixed_mu{level}_B{b}"
            runs = g3([e for e in counted.values() if e["role"] == "fixed" and e["level"] == level and e["b"] == b])
            if runs:
                state = P.decide_row([dict(K=e["K"], L=e["L"], run_id=e["run_id"]) for e in runs], repo["kmax"][b],
                                     b, unit)["state"]
            else:
                state = "no_points"
            if state == "identified":
                klass = "curve"
            elif state == "censored_above":
                klass = "excluded"
            elif state in KSTAR_LESS or (state in ("next", "no_points") and unit in diverged):
                klass = "data"
            elif state in ("next", "no_points"):
                klass = "missing"
            else:
                raise RefError(f"{unit}: the K rule's state {state!r}")
            lnk = None
            if klass == "curve":
                fit = TP.Fit([e["K"] for e in runs], [e["L"] for e in runs])
                lnk = (TARGET - fit.alpha) / fit.beta
            fixed[unit] = dict(state=state, **{"class": klass}, ln_kstar=lnk)
            fixed_by_level[level][b] = dict(state=state, ln_kstar=lnk, runs=[e["run_id"] for e in runs],
                                            diverged=unit in diverged, **{"class": klass})
    # 7: sigma-hat
    dl, dsteps, missing = [], [], []
    for level in ("0929", "0975", "0950"):
        rep, ada = counted.get(f"rep_up_mu{level}_T{T_FIRST}"), counted.get(f"adapt_up_mu{level}_T{T_FIRST}")
        if rep is None or ada is None:
            missing.append(level)
            continue
        dl.append(rep["L"] - ada["L"])
        dsteps.append(math.log(rep["steps"]) - math.log(ada["steps"]))
    rep_div = [lv for lv in LEVELS if f"rep_up_mu{lv}" in diverged]
    sig = None
    if not missing and not rep_div:
        sh = math.sqrt(math.fsum(x * x for x in dl) / 6)
        sig = dict(sigma_hat=sh, sigma_hat_steps=math.sqrt(math.fsum(x * x for x in dsteps) / 6),
                   sigma_a=max(SIGMA, sh))
    # 8-10: the nine configurations
    configs, cdetail, cache = {}, {}, {}
    for role in CONFIG_ROLES:
        for level in LEVELS:
            key, res, det = judge_config(role, level, counted, diverged, fixed_by_level[level], sig, cache,
                                         repo["base_batches"])
            configs[key] = res
            cdetail[key] = det
    env, ds = env_check(counted, repo["points"])
    # G10 (P2, a record of ref_detail.json only: A.2 leaves the summary's diff to null for the reference)
    diffs = {}
    for level in LEVELS:
        up = configs[f"adapt_up_mu{level}"]
        for other in ("adapt_s1", "simple"):
            x = configs[f"{other}_mu{level}"]
            name = f"D_up-D_{'S1' if other == 'adapt_s1' else 'simple'}_mu{level}"
            if not (up["case"] == x["case"] == "a" and up["lo"] is not None and x["lo"] is not None):
                diffs[name] = dict(computed=False, why="both configurations need (a) with an interval")
                continue
            d = cdetail[f"adapt_up_mu{level}"]["draws"]["D"] - cdetail[f"{other}_mu{level}"]["draws"]["D"]
            und = int(np.isnan(d).sum())
            lo = hi = None
            if und * 40 <= N_DRAWS:
                lo, hi = (float(v) for v in np.percentile(d[np.isfinite(d)], [2.5, 97.5]))
            point = None if up["D"] is None or x["D"] is None else up["D"] - x["D"]
            diffs[name] = dict(computed=True, point=point, lo=lo, hi=hi, n_undetermined=und)
    summary = {"schema": SCHEMA_SUMMARY, "manifest_sha256": manifest_sha,
               "sigma_hat": jfloat(sig and sig["sigma_hat"]), "sigma_hat_steps": jfloat(sig and sig["sigma_hat_steps"]),
               "sigma_a": jfloat(sig and sig["sigma_a"]),
               "fixed": {k: {"state": v["state"], "class": v["class"], "ln_kstar": jfloat(v["ln_kstar"])}
                         for k, v in fixed.items()},
               "configs": {k: {f: (jfloat(v) if f in ("ln_T_star", "ln_steps_star", "D", "lo", "hi") else v)
                               for f, v in res.items()} for k, res in configs.items()},
               "diff": None,
               "main_conclusion": main_conclusion(configs["adapt_up_mu0929"], configs["adapt_up_mu0975"]),
               "env_check": {k: (jfloat(v) if k in ("mean_d", "lo", "hi") else v) for k, v in env.items()}}
    detail = dict(counted={k: {f: v for f, v in e.items()} for k, e in sorted(counted.items())},
                  skipped=skipped, diverged=sorted(diverged), new_version=inputs["new_version"],
                  base_batches_inputs=inputs["base_batches"], base_batches_repo=list(repo["base_batches"]),
                  base_batches_differ=sorted(inputs["base_batches"]) != list(repo["base_batches"]),
                  sigma=dict(pairs_dl=dl, pairs_dsteps=dsteps, missing_levels=missing, rep_up_diverged=rep_div),
                  fixed=fixed_by_level, configs=cdetail, env_pairs=ds, diff_g10=diffs)
    return summary, detail


def plain(x):
    """The detail as JSON (numpy arrays left out: draws are kept in memory only)."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else repr(v)
    if isinstance(x, np.integer):
        return int(x)
    return x


def run(snapshot_dir, repo_root, s2_plan_sha256):
    """B.1: the reference judgment of a snapshot folder; writes <snapshot>/out_ref/ (never over an existing one)."""
    snap = Path(snapshot_dir)
    out = snap / "out_ref"
    if out.exists():
        raise RefError(f"{out} exists; it is not overwritten (A.1)")
    summary, detail = compute(snap, repo_root, s2_plan_sha256)
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    (out / "ref_detail.json").write_text(json.dumps(plain(detail), ensure_ascii=False, indent=1) + "\n")
    meta = dict(python=sys.version, numpy=np.__version__, platform=platform.platform(), machine=platform.machine(),
                ref_sha256=sha256_file(Path(__file__)), manifest_sha256=summary["manifest_sha256"],
                s2_plan_sha256=s2_plan_sha256, repo_root=str(Path(repo_root).resolve()),
                written_utc=datetime.datetime.now(datetime.timezone.utc).strftime(TIME_UTC))
    (out / "ref_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return summary, detail


# ----------------------------------------------------------------------------- the command line (B.1)

def guard(snapshot_dir, repo_root, now=None):
    """The command line's checks before run(): the clock and the snapshot's time after t*, numpy 2.5.3, a clean
    working tree (now is given by the tests only; the command line has no way to give it)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now <= T_STAR:
        raise RefError(f"the clock says {now.isoformat()}, not after t* {T_STAR_TEXT}: nothing is read (E4)")
    if np.__version__ != NUMPY_VERSION:
        raise RefError(f"numpy {np.__version__}, not {NUMPY_VERSION} (G11)")
    try:
        m = json.loads((Path(snapshot_dir) / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise RefError(f"the snapshot's manifest.json cannot be read ({type(e).__name__})") from None
    if parse_utc(m.get("snapshot_time_utc"), "the manifest's snapshot_time_utc") <= T_STAR:
        raise RefError("the snapshot was taken by t*, not after it (sec. 2)")
    try:
        st = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain"], cwd=repo_root,
                            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise RefError(f"git status of {repo_root} failed ({type(e).__name__})") from None
    if st.strip():
        raise RefError(f"the working tree {repo_root} is not clean")


def main(argv=None):
    ap = argparse.ArgumentParser(description="The reference implementation of spec 11-4d-2a (after t* only).")
    ap.add_argument("snapshot", help="the snapshot folder (appendix A.1); out_ref/ is written in it")
    args = ap.parse_args(argv)
    repo_root = HERE.parent
    try:
        guard(args.snapshot, repo_root)
        summary, _ = run(args.snapshot, repo_root, P.S2_PLAN_SHA256)
    except RefError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    print(f"main conclusion: {summary['main_conclusion']}")
    for k, v in summary["configs"].items():
        u = None if v["n_undetermined"] is None else (v["n_undetermined"] / N_DRAWS,
                                                      (v["n_undetermined"] - v["n_missing_only"]) / N_DRAWS)
        print(f"{k:18s} {v['role_kind']} {v['state']:15s} ({v['case']}) {v['outcome']} {v['word']} U,U'={u}")
    e = summary["env_check"]
    print(f"environment check: {e['verdict']} (pairs {e['n_pairs']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
