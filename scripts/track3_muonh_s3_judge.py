"""exp03 stream M stage 3, the judgment's core (spec 11-4d-2a and its addendum B, todo/todo9.md stage 2 commit 3 3.1-3.5
and stage 3's boundary): after t* (2026-11-30 23:59:59 EST) the inputs are copied on Anvil, and the judgment is computed
on the Mac from the copy only.

    snapshot  [--ledger-dir] [--submissions] [--inputs] [--out-root]   (Anvil, the tools' clone ~/soap-cbs-s3tools)
              The defaults are the plan tool's places under $PROJECT: ledger/runs, runs/exp03/s3_submissions.jsonl,
              runs/exp03/s3_inputs.json and runs/exp03/s3_judge. Refused before t* (nothing is read) and in the cases
              of sec. 4 (G12): a line of s3_inputs.json added after t*, a complete fixed run without check_exit, a
              complete run that is no point, not marked invalid and no calibration run. Writes
              <out root>/<UTC>/input/ and manifest.json (appendix A.1).
    judge     <snapshot dir>   (Mac, the main working tree, .venv): refused before t* (nothing is read), with a
              snapshot taken before t*, with numpy other than 2.5.3 and when the working tree is not clean; writes
              <snapshot dir>/out/ (judge.json, table.md, draws.npz, summary.json; an existing out/ is never
              overwritten) and prints the summary.
No argument changes the time (E4). run(snapshot_dir, repo_root, s2_plan_sha256) is the computation (addendum B.1): it
reads the copy and, under repo_root, stage 2's plan and the four batches' JSON only. Never read: the plans
s3_plan_v<k>.json (plan_path), the closed files (closed.tgz, s3_alg1.jsonl, cbs_probe.jsonl, metrics.jsonl), the queue
and W&B. Exit codes: 0 done, 1 refused or stopped (the reason is printed).
"""
import argparse
import bisect
import io
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_s2_bstar as BS  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402
from track3_ledger import LedgerError, sha256_file  # noqa: E402

REPO = P.REPO
SNAPSHOT_SCHEMA = "track3_muonh_s3_judge snapshot v1"
SUMMARY_SCHEMA = "track3_muonh_s3_judge summary v1"
T_STAR = P.VERDICT_AT  # 2026-11-30 23:59:59 EST
T_STAR_TEXT = "2026-11-30T23:59:59-05:00"
TARGET, SIGMA, SIGMA_SENS = TP.TARGET, TP.SIGMA, 0.0019  # sec. 3
N_DRAWS = BS.N_DRAWS  # 10,000
NUMPY_VERSION = "2.5.3"  # G11
B1 = P.B1  # 524,288 tokens, 1x
B_MIN = 131072
GRID = 100_000  # sec. 3: ln 131072 + i (ln 2) / 100,000
H = math.log(2) / GRID
LN_B0, LN_B1 = math.log(B_MIN), math.log(B1)
M_BOUND = 1.96 * SIGMA / abs(TP.BETA1_TODO8)  # G4: about 0.0168
SEED_ADAPT0 = 20261925  # 3.1: 20261925 + 100 m + 10 c + l
METHOD = {"adapt_up": 1, "adapt_s1": 2, "simple": 3}
BASE_BATCHES_FILE = "experiments/exp03_track3_baseline/results/todo9_s3_base_batches.json"
BASE_BATCHES_SHA256 = "aa42a10fab0d7949e4792e90511ed78ab3ece7b266baac1ef71e418d47745e1a"
LEVELS, MAIN_LEVELS, BASE_LEVEL = L.LEVEL_ORDER, L.MAIN_LEVELS, L.BASE_LEVEL
DATA_STATES = ("censored_above", "unidentified", "unfittable", "censored_below", "cannot_plan")
ENV_LIMIT = 0.004  # R2's 1: |mean d| < 0.004
# Addendum B.4 f: scipy.stats.t.ppf(0.975, df) (scipy 1.18.1, numpy 2.5.3)
T975 = {1: 12.706204736174694, 2: 4.302652729749462, 3: 3.1824463052837078, 4: 2.7764451051977934,
        5: 2.5705818356363146, 6: 2.4469118511449786, 7: 2.364624251592784, 8: 2.306004135204166,
        9: 2.262157162798205, 10: 2.228138851986274, 11: 2.200985160091639, 12: 2.1788128296672284,
        13: 2.1603686564627913, 14: 2.144786687917804, 15: 2.131449545559776, 16: 2.1199052992212546,
        17: 2.1098155778333156, 18: 2.1009220402410382, 19: 2.0930240544083087, 20: 2.085963447265864}

# The words (sec. 9, 10 and addendum B.2)
SUPPORT, NEGATE, UNDECIDED = "支持", "否定", "決まらない"
W_OVER, W_DATA, W_FEW = "決まらない（未定が2.5%を超えた）", "決まらない（データの理由）", "決まらない（曲線の点が2つ未満）"
X_IN, X_OUT, X_ACROSS = "内側", "外側", "区間が0をまたぐ"
X_OVER, X_DATA, X_FEW, X_BOUND = ("未定が2.5%を超えて区間なし", "データの理由（3.2の6）",
                                  "データの理由（曲線の点が2つ未満）", "界の値で外側")
OUT, CANNOT = "出た", "行えなかった"
DEADLINE, SU, DIVERGED = "期限", "SUの上限", "発散"
KIND_MAIN, KIND_SUB, KIND_EXPLORE, KIND_DESC = "主", "副", "探索", "記述"
CONC_YES, CONC_NO, CONC_CANNOT = "RQ3（主）は支持された", "支持されなかった", "2026-12-05までに行えなかった"
# Sec. 12: written with the main conclusion in judge.json, table.md and the console
NOT_NO_EFFECT = "「決まらない」は「効果がない」という意味ではない（段階2 commit 3の3.4）。"
R2_0813 = ("段階2のb*は3水準とも1×（524,288 tokens）の近くにあるので、主の判定は、推定量が水準のあいだのb*の変化を追えるかでは"
           "なく、各水準で適応方式が固定batchの曲線の内側に入るかを試すもの（「段階3のクラスタ・最後の投入の日・優先順位・SUの"
           "上限」の節の3、08:13 EST）。")
STATEMENTS = (
    "1. 「支持」でも、言えるのは「この規則の適応runが固定batchの曲線の内側にいた」までで、推定量の価値は副（3.3の2・3）で"
    "しか見ない（todo9 723行）。",
    "2. 曲線の局所の形（A＋C/b）が本当の曲線と違えば、Dに偏りが残る（膨らみが小さければ「否定」の側）（todo9 723行）。",
    "3. 適応runのσ̂は3組（自由度3）からで幅が広い（todo9 723行。本当のσはσ̂の約0.57〜3.7倍〔95%〕）。",
    "4. 固定batchのLRは1×で選んで√(b/b_1×)で移しただけで、各batchで調整し直したものではない（todo9 486行）。RQ3・H3・"
    "メンターの指示の「調整済みの固定batch」はこの意味。",
)


class JudgeError(Exception):
    pass


# ----------------------------------------------------------------------------- small parts

def read_json_file(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise JudgeError(f"{what} {path} cannot be read ({type(e).__name__})") from None


def read_lines(path, what):
    """A JSON Lines file that must exist (P.read_jsonl gives [] for a missing one)."""
    if not Path(path).is_file():
        raise JudgeError(f"{what} {path} is missing")
    try:
        lines = P.read_jsonl(path, what)
    except P.PlanError as e:
        raise JudgeError(str(e)) from None
    if any(not isinstance(x, dict) for x in lines):
        raise JudgeError(f"{what} {path} has a line that is not an object")
    return lines


def offset_time(text, what):
    """Sec. 5: an ISO 8601 time with its offset (track3_ledger.now_text's form); JudgeError otherwise."""
    try:
        t = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        raise JudgeError(f"{what} {text!r} cannot be read as a time") from None
    if t.tzinfo is None:
        raise JudgeError(f"{what} {text!r} has no offset")
    return t


def utc_time(text, what):
    """'%Y-%m-%d %H:%M:%S UTC' (inputs-add's added_time_utc, the record's time_utc)."""
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        raise JudgeError(f"{what} {text!r} is not '%Y-%m-%d %H:%M:%S UTC'") from None


def num(x):
    """A float for the JSON outputs; None for None and nan."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def lnb(i):
    return LN_B0 + i * H


def grid_index(b):
    """The grid number of a batch (sec. 3: measured batches are powers of 2, on multiples of 100,000)."""
    q, r = divmod(b, B_MIN)
    if r or q < 1 or q & (q - 1):
        raise JudgeError(f"batch {b} is not 131072 times a power of 2")
    return (q.bit_length() - 1) * GRID


def order_key(r):
    """G3: the job id as a number, then the run_id."""
    return int(r["job"]), r["run_id"]


def unit_of_label(label):
    """The unit (sec. 11) of a label: fixed_mu<l>_B<b>_K<K> -> fixed_mu<l>_B<b>, <role>_mu<l>_T<T> -> <role>_mu<l>."""
    p = L.parse_run_id(f"{L.GROUP}_{label}_j0") if isinstance(label, str) else None
    if p is None or p["label"] != label:
        raise JudgeError(f"no unit can be made of the label {label!r}")
    return P.unit_of(dict(role=p["role"], level=p["level"], batch_tokens=p["batch_tokens"]))


def seed_fixed(level):
    return BS.seed_for(BS.M_MUONH, BS.ELL[level])


def seed_adapt(role, level):
    return SEED_ADAPT0 + 100 * BS.M_MUONH + 10 * METHOD[role] + BS.ELL[level]


def role_kind(role, level):
    if role == "adapt_up":
        return KIND_MAIN if level in MAIN_LEVELS else KIND_DESC
    return KIND_SUB if role == "adapt_s1" else KIND_EXPLORE


def is_calibration(r, new_versions):
    """Sec. 5 (as the plan tool's Runs.is_calibration): adapt_*/rep_up on a plan version below the one the failed
    recheck of its estimator made."""
    if r["role"] not in ("adapt_up", "adapt_s1", "rep_up"):
        return False
    e = L.ESTIMATOR_OF[r["role"]]
    return e in new_versions and L.is_int(r["plan_version"]) and r["plan_version"] < new_versions[e]


# ----------------------------------------------------------------------------- the runs (secs. 4, 5)

def run_of(rec, snap=None, check_map=None):
    """A ledger as a run (its parts, times and point). With check_map its check_path is read from the copy (sec. 4)."""
    rid = rec.get("run_id")
    p = L.parse_run_id(rid) if isinstance(rid, str) else None
    if p is None:
        raise JudgeError(f"a ledger's run_id {rid!r} cannot be read")
    fixed = p["role"] == "fixed"
    have = (rec.get("role_name"), rec.get("level"), str(rec.get("job_id")), rec.get("run_label"),
            rec.get("stage3_copy"), (rec.get("batch_tokens"), rec.get("train_steps")) if fixed else rec.get("tokens"))
    want = (p["role"], p["level"], p["job"], p["label"], not fixed,
            (p["batch_tokens"], p["train_steps"]) if fixed else p["tokens"])
    if have != want:
        raise JudgeError(f"{rid}: the ledger's role, level, job, label, copy, batch, K or tokens are not its run_id's")
    t = {k: None if rec.get(k) is None else offset_time(rec[k], f"{rid} {k}") for k in ("start_time", "end_time")}
    if fixed and rec.get("check_path") is not None and check_map is not None:
        rel = check_map.get(rec["check_path"])
        if rel is None:
            raise JudgeError(f"{rid}: its check_path {rec['check_path']} is not in the manifest's check_path_map")
        rec = dict(rec, check_path=str(Path(snap) / rel))
    point = L.fixed_point(rec) if fixed else L.copy_point(rec)
    r = dict(run_id=rid, label=p["label"], job=p["job"], role=p["role"], level=p["level"], fixed=fixed,
             unit=P.unit_of(dict(role=p["role"], level=p["level"], batch_tokens=p["batch_tokens"])),
             status=rec.get("status"), start=t["start_time"], end=t["end_time"], invalid=SL.is_invalid(rec),
             diverged=rec.get("diverged") is True, plan_version=rec.get("plan_version"),
             check_exit=rec.get("check_exit"), point=point, batch=p["batch_tokens"], K=p["train_steps"],
             T=p["tokens"], L=None, steps=None, counted=False, calibration=False, why=None)
    if point is not None:
        r["L"] = point["L"]
        if not fixed:
            if not L.is_int(point["steps"]) or point["steps"] <= 0:
                raise JudgeError(f"{rid}: a run of the stage-3 copy without its number of steps")
            r["steps"] = point["steps"]
    return r


def inputs_problems(lines):
    """G12: the lines of s3_inputs.json added after t*."""
    return [f"s3_inputs.json line {i} ({line.get('kind')}) was added at {line.get('added_time_utc')}, after t*"
            for i, line in enumerate(lines) if utc_time(line.get("added_time_utc"), f"s3_inputs.json line {i}")
            > T_STAR]


def run_problems(runs, new_versions):
    """G12 and addendum B.5, B.7 a: a complete fixed run without check_exit (marked invalid or not), a complete run that
    is no point, not marked invalid and no calibration run (both ended by t*)."""
    out = []
    for r in runs:
        if r["status"] != "complete" or r["end"] is None or r["end"] > T_STAR:
            continue
        if r["fixed"] and r["check_exit"] is None:
            out.append(f"{r['run_id']}: a complete fixed run without check_exit (its s2_check is not recorded)")
        if r["point"] is None and not r["invalid"] and not is_calibration(r, new_versions):
            out.append(f"{r['run_id']}: complete but no point of sec. 5 and not marked invalid")
    return out


def count(runs, new_versions):
    """Sec. 5: the runs counted at t* and why the others are not (boundary 1 and 7)."""
    def before(t):
        return t is not None and t <= T_STAR

    counted = {}
    for r in runs:
        r["calibration"] = is_calibration(r, new_versions)
        if r["invalid"]:
            r["why"] = "無効の印"
        elif r["calibration"]:
            r["why"] = "較正のrun"
        elif r["end"] is None:
            r["why"] = "t*に走っていた（記録が閉じていない）" if before(r["start"]) else "t*に待っていた"
        elif r["end"] > T_STAR:
            r["why"] = "t*の後に終わった（" + ("t*に走っていた" if before(r["start"]) else "t*に待っていた") + "）"
        elif r["diverged"]:
            r["why"] = DIVERGED
        elif r["status"] != "complete":
            r["why"] = {"failed": "失敗", "stopped": "止まった"}.get(r["status"], f"status {r['status']}")
        else:
            if r["label"] in counted:
                raise JudgeError(f"{r['label']}: two counted runs ({counted[r['label']]} and {r['run_id']})")
            counted[r["label"]] = r["run_id"]
            r["counted"] = True
    return {r["unit"] for r in runs if r["diverged"] and before(r["end"]) and not r["invalid"]
            and not r["calibration"]}


def unledgered(subs, runs):
    """Sec. 5: the runs of the submitted jobs without a ledger (made at a run's start)."""
    have = {(r["label"], r["job"]) for r in runs}
    cancelled = {str(s.get("job_id")) for s in subs if s.get("kind") == "cancelled"}
    out = []
    for s in subs:
        if s.get("kind") not in ("submitted", "recovered"):
            continue
        job = str(s.get("job_id"))
        for e in s.get("runs") or []:
            if (e.get("label"), job) in have:
                continue
            have.add((e.get("label"), job))
            out.append(dict(label=e.get("label"), job=job, unit=unit_of_label(e.get("label")),
                            why="取り消された" if job in cancelled else "t*に待っていた（または失われた）"))
    return out


# ----------------------------------------------------------------------------- the snapshot (sec. 4, appendix A.1)

def snapshot(ledger_dir, submissions, inputs, out_root, now, head, host):
    """Copies the inputs into <out_root>/<UTC>/ and writes manifest.json; JudgeError (nothing written) if refused."""
    if not now > T_STAR:
        raise JudgeError(f"it is {now.isoformat()}, not after t* {T_STAR_TEXT}: nothing is read")
    ledger_dir = Path(ledger_dir)
    files = sorted(ledger_dir.glob(f"{L.GROUP}_*.json"))
    try:
        inp = P.read_inputs(inputs)
    except P.PlanError as e:
        raise JudgeError(str(e)) from None
    new_versions = {e: line["version"] for e, line in inp["rechecks"].items() if line["passed"] is False}
    recs = L.load_runs(ledger_dir)
    runs = [run_of(rec) for rec in recs]
    problems = inputs_problems(inp["lines"]) + run_problems(runs, new_versions)
    checks = [(rec["run_id"], rec["check_path"]) for rec in recs
              if rec.get("role_name") == "fixed" and rec.get("check_path") is not None]
    problems += [f"{rid}: its check_path {path} is not a file" for rid, path in checks if not Path(path).is_file()]
    problems += [f"{path} is missing" for path in (submissions, inputs) if not Path(path).is_file()]
    if problems:
        raise JudgeError("snapshot refused (sec. 4, G12):\n" + "\n".join(f"  {x}" for x in problems))
    root = Path(out_root) / now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if root.exists():
        raise JudgeError(f"{root} exists; it is not overwritten")
    root.mkdir(parents=True)
    listed, check_map, inputs_map = [], {}, {}

    def copy(src, rel):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        listed.append(dict(orig=str(Path(src).resolve()), copy=rel, sha256=sha256_file(dst)))

    for f in files:
        copy(f, f"input/ledger/{f.name}")
    for rid, path in checks:
        check_map[path] = f"input/check/{rid}.s2_check.json"
        copy(path, check_map[path])
    copy(submissions, "input/s3_submissions.jsonl")
    copy(inputs, "input/s3_inputs.json")
    for i, line in enumerate(inp["lines"]):
        inputs_map[line["path"]] = f"input/inputs_files/{i}_{Path(line['path']).name}"
        copy(line["path"], inputs_map[line["path"]])
    manifest = dict(schema=SNAPSHOT_SCHEMA, snapshot_time_utc=now.astimezone(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"), t_star=T_STAR_TEXT, tools_head=head, hostname=host, files=listed,
        check_path_map=check_map, inputs_path_map=inputs_map)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return root


# ----------------------------------------------------------------------------- reading the copy (run)

def read_manifest(snap):
    """Addendum A.1, B.5 and B.7 c: the manifest's schema and t*, every copy's SHA-256, no file outside it."""
    man = read_json_file(snap / "manifest.json", "manifest.json")
    if not isinstance(man, dict) or man.get("schema") != SNAPSHOT_SCHEMA or man.get("t_star") != T_STAR_TEXT:
        raise JudgeError("manifest.json's schema or t_star is not appendix A.1's")
    inside = (snap / "input").resolve()
    listed = set()
    for f in man.get("files") or []:
        path = (snap / f["copy"]).resolve()
        if inside not in path.parents or not path.is_file() or sha256_file(path) != f["sha256"]:
            raise JudgeError(f"the copy {f['copy']} is missing or is not the file of the manifest (SHA-256)")
        listed.add(f["copy"])
    extra = sorted(p.relative_to(snap).as_posix() for p in (snap / "input").rglob("*") if p.is_file()
                   and p.relative_to(snap).as_posix() not in listed)
    if extra:
        raise JudgeError(f"files of the copy that the manifest does not list: {extra}")
    for key in ("check_path_map", "inputs_path_map"):
        if not isinstance(man.get(key), dict) or any(v not in listed for v in man[key].values()):
            raise JudgeError(f"manifest.json's {key} names a file it does not list")
    return man


def read_stage2(repo_root, s2_plan_sha256):
    """Stage 2's plan under repo_root: read_s2_plan's checks with the SHA-256 given (addendum B.1), then the JSON."""
    path = Path(repo_root) / P.S2_PLAN
    keep, P.S2_PLAN_SHA256 = P.S2_PLAN_SHA256, s2_plan_sha256
    try:
        s2 = P.read_s2_plan(path)
    except (P.PlanError, OSError) as e:
        raise JudgeError(f"stage 2's plan: {e}") from None
    finally:
        P.S2_PLAN_SHA256 = keep
    return s2, read_json_file(path, "stage 2's plan")


def read_base_batches(repo_root):
    path = Path(repo_root) / BASE_BATCHES_FILE
    if not path.is_file() or sha256_file(path) != BASE_BATCHES_SHA256:
        raise JudgeError(f"{BASE_BATCHES_FILE} is missing or not the committed file (SHA-256 aa42a10f...)")
    return sorted(P.interval_batches(read_json_file(path, "the four batches"), "the four batches"))


def read_inputs_copy(snap, man):
    """s3_inputs.json of the copy, each line's path read as the copy's (sec. 4, O3) through the plan tool's
    read_inputs, which checks each file's SHA-256 again."""
    lines = read_lines(snap / "input" / "s3_inputs.json", "s3_inputs.json")
    problems = inputs_problems(lines)
    if problems:
        raise JudgeError("; ".join(problems))
    moved = []
    for i, line in enumerate(lines):
        if line.get("kind") not in ("calib", "recheck", "base_interval"):
            raise JudgeError(f"s3_inputs.json line {i} has the kind {line.get('kind')!r}")
        if line["kind"] == "recheck" and line.get("passed") is False and not L.is_int(line.get("version")):
            raise JudgeError(f"s3_inputs.json line {i}: a failed recheck without its version")
        rel = man["inputs_path_map"].get(line.get("path"))
        if rel is None:
            raise JudgeError(f"s3_inputs.json line {i}: its path {line.get('path')} is not in inputs_path_map")
        moved.append(dict(line, path=str(snap / rel)))
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "s3_inputs.json"
        f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in moved))
        try:
            return P.read_inputs(f)
        except P.PlanError as e:
            raise JudgeError(str(e)) from None


def read_runs(snap, man):
    try:
        recs = L.load_runs(snap / "input" / "ledger")
    except (OSError, ValueError) as e:
        raise JudgeError(f"a ledger of the copy cannot be read ({type(e).__name__})") from None
    return [run_of(rec, snap, man["check_path_map"]) for rec in recs]


# ----------------------------------------------------------------------------- the curve and D (secs. 3, 8, 10)

def undominated(nodes):
    """3.2's 4: the points (grid number, batch, ln K*) that lose to no other point in both ln tokens and ln steps."""
    tok = [lnb(i) + k for i, _, k in nodes]
    keep = []
    for a, (i, b, k) in enumerate(nodes):
        if not any(tok[a] >= tok[c] and k >= nodes[c][2] and (tok[a] > tok[c] or k > nodes[c][2])
                   for c in range(len(nodes)) if c != a):
            keep.append((i, b, k))
    return keep


def segment(n1, n2):
    """A and C of K*(b) = A + C / b between two points (b in units of 1x)."""
    x1, x2, k1, k2 = n1[1] / B1, n2[1] / B1, math.exp(n1[2]), math.exp(n2[2])
    return (x2 * k2 - x1 * k1) / (x2 - x1), x1 * x2 * (k1 - k2) / (x2 - x1)


class Curve:
    """The fixed curve of one draw (secs. 3 and 8): its points by batch after 3.2's 4, the segments, the groups of the
    batches without K* between two neighbours (3.2's 3) and the missing points beyond the ends (10's (ii))."""

    def __init__(self, nodes, gaps, missing):
        self.nodes = nodes
        self.idx = [n[0] for n in nodes]
        self.segs = [segment(a, c) for a, c in zip(nodes, nodes[1:])]
        self.groups = []
        for (i1, b1, _), (i2, b2, _) in zip(nodes, nodes[1:]):
            inside = frozenset(b for b in gaps if b1 < b < b2)
            if inside:
                self.groups.append((i1, i2, inside))
        self.below = sorted(b for b in missing if b < nodes[0][1])
        self.above = sorted(b for b in missing if b > nodes[-1][1])

    def ln_k(self, i):
        """ln K at grid number i: the measured value on a point, A + C / b, or the line in (ln tokens, ln steps)
        where A <= 0."""
        j = min(bisect.bisect_right(self.idx, i) - 1, len(self.idx) - 2)
        (i1, _, k1), (i2, _, k2) = self.nodes[j], self.nodes[j + 1]
        if i == i1:
            return k1
        if i == i2:
            return k2
        a, c = self.segs[j]
        if a > 0:
            return math.log(a + c / math.exp(lnb(i) - LN_B1))
        return k1 + (i - i1) / (i2 - i1) * (k2 - k1)

    def candidates(self, lnT, lnS):
        """Addendum B.7 e: the points of the curve and the grid numbers around b-bar = T* / steps*."""
        lo, hi = self.idx[0], self.idx[-1]
        f = math.floor((lnT - lnS - LN_B0) / H)
        return sorted(set(self.idx) | {i for i in range(f - 1, f + 3) if lo <= i <= hi})

    def d(self, lnT, lnS, full=False):
        """(D, Q, side) of 3.1 on the grid (the whole grid with full), None if neither D_out nor D_in is above 0;
        equal values go to the smaller ln b."""
        cand = range(self.idx[0], self.idx[-1] + 1) if full else self.candidates(lnT, lnS)
        best_in = best_out = -math.inf
        q_in = q_out = None
        for i in cand:
            k = self.ln_k(i)
            t = lnb(i) + k
            v_in, v_out = min(t - lnT, k - lnS), min(lnT - t, lnS - k)
            if v_in > best_in:
                best_in, q_in = v_in, i
            if v_out > best_out:
                best_out, q_out = v_out, i
        if best_out > 0:
            return best_out, q_out, "out"
        if best_in > 0:
            return -best_in, q_in, "in"
        return None


def curve_of(ctx, lnk):
    """The Curve of one draw, or the kind of a draw undetermined before D: 'kstar' (3.2's 5), 'F2'."""
    nodes = []
    for j, b in enumerate(ctx["batches"]):
        if ctx["cls"][b] == "curve":
            if math.isnan(lnk[j]):
                return "kstar"
            nodes.append((ctx["idx"][b], b, float(lnk[j])))
    nodes = undominated(nodes)
    if len(nodes) < 2:
        return "F2"
    return Curve(nodes, ctx["gaps"], ctx["missing"])


def edge_cause(curve, lnT, lnS):
    """10's (ii): the nearest missing point beyond the end P is beyond, or None (a data reason)."""
    (i0, _, k0), (i1, _, k1) = curve.nodes[0], curve.nodes[-1]
    high = lnT > lnb(i1) + k1 or lnS < k1
    low = lnT < lnb(i0) + k0 or lnS > k0
    if high and not low:
        return curve.above[0] if curve.above else None
    if low and not high:
        return curve.below[-1] if curve.below else None
    return None


def judge_draw(curve, lnT, lnS):
    """(D, Q, side, kind, causes) of one draw: kind None when D is determined; otherwise 'tstar', 'kstar', 'F2', 'F1',
    'edge' or 'between', with causes the batches that are the cause (None: a data reason)."""
    if math.isnan(lnT) or math.isnan(lnS):
        return math.nan, None, None, "tstar", None
    if isinstance(curve, str):
        return math.nan, None, None, curve, None
    got = curve.d(lnT, lnS)
    if got is None:
        if lnb(curve.idx[0]) <= lnT - lnS <= lnb(curve.idx[-1]):
            return math.nan, None, None, "F1", None
        b = edge_cause(curve, lnT, lnS)
        return math.nan, None, None, "edge", None if b is None else frozenset([b])
    d, q, side = got
    causes = frozenset().union(*[g for i1, i2, g in curve.groups if i1 <= q <= i2])
    if causes:
        return math.nan, q, side, "between", causes
    return d, q, side, None, None


def refit_lnk(fit, noise):
    """Stream W 5.4-1 as track3_muonh_s2_bstar.draw_lnk: the fitted values plus each row of noise, fitted again; ln K*
    of each row, nan where beta >= 0."""
    y = (fit.alpha + fit.beta * fit.x) + noise
    beta = ((y - y.mean(axis=1, keepdims=True)) * (fit.x - fit.xbar)).sum(axis=1) / fit.sxx
    alpha = y.mean(axis=1) - beta * fit.xbar
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.where(beta < 0, (TARGET - alpha) / beta, np.nan)


def steps_at(xs, ys, x):
    """Sec. 6: ln steps at ln T = x from the counted runs (xs ascending): between the two that hold x, else the
    nearest two (G6). Works on floats and arrays."""
    j = np.clip(np.searchsorted(xs, x, side="left") - 1, 0, len(xs) - 2)
    x0, x1, y0, y1 = np.asarray(xs)[j], np.asarray(xs)[j + 1], np.asarray(ys)[j], np.asarray(ys)[j + 1]
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def interval(values):
    """Sec. 9: no interval if undetermined x 40 > 10,000, else the 2.5% and 97.5% of the others (numpy's linear)."""
    und = int(np.isnan(values).sum())
    if und * 40 > len(values):
        return dict(n_undetermined=und, lo=None, hi=None)
    v = values[~np.isnan(values)]
    return dict(n_undetermined=und, lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))


def word_of(kind, lo, hi):
    if kind in (KIND_MAIN, KIND_SUB):
        return SUPPORT if hi < 0 else NEGATE if lo > 0 else UNDECIDED
    return X_IN if hi < 0 else X_OUT if lo > 0 else X_ACROSS


# ----------------------------------------------------------------------------- the units (secs. 6, 7)

def fit_params(fit, x, n):
    """Sec. 14's fit in judge.json (jsonable drops the TP.Fit object itself)."""
    return dict(x=x, alpha=float(fit.alpha), beta=float(fit.beta), n=n)


def fixed_rows(runs, s2, base_batches, diverged):
    """Sec. 6: each level's fixed batches (main levels FIXED_BATCHES, the base level the four), state and class."""
    rows = {}
    for level in LEVELS:
        batches = list(L.FIXED_BATCHES) if level in MAIN_LEVELS else list(base_batches)
        for b in batches:
            unit = f"fixed_mu{level}_B{b}"
            pts = sorted((r for r in runs if r["counted"] and r["fixed"] and r["level"] == level and r["batch"] == b),
                         key=order_key)
            row = dict(unit=unit, level=level, batch=b, runs=[r["run_id"] for r in pts], state="no_points",
                       decide=None, ln_kstar=None, diverged=unit in diverged, k_max=s2["k_max"][b], fit_params=None)
            if pts:
                d = P.decide_row([dict(K=r["K"], L=r["L"], run_id=r["run_id"]) for r in pts], s2["k_max"][b], b, unit)
                row.update(state=d["state"], decide=d)
                if d["state"] == "identified":
                    fit = TP.Fit([r["K"] for r in pts], [r["L"] for r in pts])
                    row["ln_kstar"] = (TARGET - fit.alpha) / fit.beta
                    row["fit_params"] = fit_params(fit, "ln K", len(pts))
            st = row["state"]
            row["class"] = ("curve" if st == "identified" else "excluded" if st == "censored_above" else "data"
                            if st in DATA_STATES or row["diverged"] else "missing")
            rows[unit] = row
    return rows


def level_context(level, rows, runs):
    mine = [row for row in rows.values() if row["level"] == level]
    batches = [row["batch"] for row in mine]
    cls = {row["batch"]: row["class"] for row in mine}
    return dict(level=level, batches=batches, cls=cls, idx={b: grid_index(b) for b in batches},
                gaps=[b for b in batches if cls[b] in ("data", "missing")],
                missing={b for b in batches if cls[b] == "missing"},
                n_curve=sum(c == "curve" for c in cls.values()), n_missing=sum(c == "missing" for c in cls.values()),
                runs=sorted((r for r in runs if r["counted"] and r["fixed"] and r["level"] == level
                             and r["batch"] in cls), key=order_key),
                point=[row["ln_kstar"] if row["ln_kstar"] is not None else math.nan for row in mine])


def fixed_draws(ctx, rows, sigma):
    """9: one generator per level, normal(0, sigma, (10,000, runs)) once, ln K* of each identified batch."""
    noise = np.random.default_rng(seed_fixed(ctx["level"])).normal(0.0, sigma, size=(N_DRAWS, len(ctx["runs"])))
    lnk = np.full((N_DRAWS, len(ctx["batches"])), np.nan)
    for j, b in enumerate(ctx["batches"]):
        if ctx["cls"][b] != "curve":
            continue
        cols = [i for i, r in enumerate(ctx["runs"]) if r["batch"] == b]
        fit = TP.Fit([ctx["runs"][i]["K"] for i in cols], [ctx["runs"][i]["L"] for i in cols])
        lnk[:, j] = refit_lnk(fit, noise[:, cols])
    return noise, lnk


def config_row(role, level, runs, diverged):
    """Sec. 6: the T rule on a configuration's counted runs, its case (boundary 2), T*, steps* and its fit."""
    unit = f"{role}_mu{level}"
    pts = sorted((r for r in runs if r["counted"] and r["role"] == role and r["level"] == level), key=order_key)
    row = dict(unit=unit, role=role, level=level, role_kind=role_kind(role, level), runs=[r["run_id"] for r in pts],
               pts=pts, state="no_points", decide=None, diverged=unit in diverged, ln_T_star=None, ln_steps_star=None,
               extrapolated=None, fit=None, residual_sigma=None, fit_params=None)
    if pts:
        d = P.decide_row([dict(K=r["T"] // B1, L=r["L"], run_id=r["label"]) for r in pts], P.K_EQ_MAX, B1, unit)
        row.update(state=d["state"], decide=d)
        if len(pts) >= 3:
            fit = TP.Fit([r["T"] // B1 for r in pts], [r["L"] for r in pts])
            rss = math.fsum((y - fit.alpha - fit.beta * x) ** 2 for x, y in zip(fit.x, fit.y))
            row["residual_sigma"] = math.sqrt(rss / (len(pts) - 2))
            row["fit_params"] = fit_params(fit, "ln(T // 524288)", len(pts))
    st = row["state"]
    row["case"] = "a" if st == "identified" else "b" if st in DATA_STATES or row["diverged"] else "c"
    if st == "identified":
        fit = TP.Fit([r["T"] // B1 for r in pts], [r["L"] for r in pts])
        by_t = sorted(pts, key=lambda r: r["T"])
        row["xs"] = [math.log(r["T"]) for r in by_t]
        row["ys"] = [math.log(r["steps"]) for r in by_t]
        row["fit"] = fit
        row["fit_params"] = fit_params(fit, "ln(T // 524288)", len(pts))
        row["ln_T_star"] = (TARGET - fit.alpha) / fit.beta + LN_B1
        row["ln_steps_star"] = float(steps_at(row["xs"], row["ys"], row["ln_T_star"]))
        row["extrapolated"] = not row["xs"][0] <= row["ln_T_star"] <= row["xs"][-1]
    return row


def sigma_hat(runs, diverged_runs):
    """3.5 and boundary 3: the three pairs (rep_up and the first-budget adapt_up of each level)."""
    by_label = {r["label"]: r for r in runs if r["counted"]}
    pairs, missing = [], []
    for level in LEVELS:
        rep, ada = (by_label.get(f"{role}_mu{level}_T{L.T_FIRST}") for role in ("rep_up", "adapt_up"))
        if rep is not None and ada is not None:
            pairs.append(dict(level=level, dL=rep["L"] - ada["L"], dlns=math.log(rep["steps"]) - math.log(ada["steps"]),
                              rep=rep["run_id"], adapt=ada["run_id"]))
        else:
            for role, r in (("rep_up", rep), ("adapt_up", ada)):
                if r is None:
                    label = f"{role}_mu{level}_T{L.T_FIRST}"
                    missing.append(dict(level=level, unit=f"{role}_mu{level}", label=label,
                                        diverged=label in diverged_runs))
    n = len(pairs)
    part = None if not n else dict(n=n, sigma_hat=math.sqrt(math.fsum(p["dL"] ** 2 for p in pairs) / (2 * n)),
                                   sigma_hat_steps=math.sqrt(math.fsum(p["dlns"] ** 2 for p in pairs) / (2 * n)))
    out = dict(pairs=pairs, missing=missing, partial=part, sigma_hat=None, sigma_hat_steps=None, sigma_a=None)
    if n == len(LEVELS):
        out.update(sigma_hat=part["sigma_hat"], sigma_hat_steps=part["sigma_hat_steps"],
                   sigma_a=max(SIGMA, part["sigma_hat"]))
    return out


def bound_of(row, ctx):
    """3.2's 6 (G4): the bound (T_u, steps_u) with its guards and whether a fixed point loses to it by e^-m."""
    pts = sorted(row["pts"], key=lambda r: r["T"])
    t_low = min((r["T"] for r in pts if r["L"] <= TARGET), default=math.inf)
    ups = [r for r in pts if r["L"] > TARGET and r["T"] < t_low]
    out = dict(T_u=None, steps_u=None, T_low=None if t_low == math.inf else t_low, used=False, guard=None,
               negated=False, by=None)
    if not ups:
        out["guard"] = "3.28より上でT_lowより小さいrunがない"
        return out
    u = max(ups, key=lambda r: r["T"])
    out.update(T_u=u["T"], steps_u=u["steps"])
    below = [r for r in pts if r["T"] <= u["T"]]
    if len(below) >= 2 and any(a["L"] <= c["L"] for a, c in zip(below, below[1:])):
        out["guard"] = "T_u以下のrunの最終lossがTの順に厳密に下がっていない"
        return out
    if len(pts) >= 2 and any(a["steps"] >= c["steps"] for a, c in zip(pts, pts[1:])):
        out["guard"] = "runのstep数がTの順に厳密に増えていない"
        return out
    out["used"] = True
    lim_t, lim_s = math.log(u["T"]) - M_BOUND, math.log(u["steps"]) - M_BOUND
    for b, k in zip(ctx["batches"], ctx["point"]):
        if ctx["cls"][b] == "curve" and lnb(ctx["idx"][b]) + k <= lim_t and k <= lim_s:
            out.update(negated=True, by=b)
            break
    return out


# ----------------------------------------------------------------------------- the reasons (sec. 11, G5)

ATTEMPTS = ("submitted", "recovered", "deferred", "refused", "cancelled")
SU_DEFERRED, SU_CODES = ("su", "su_below", "balance"), ("6", "7_low")


def last_lines(subs):
    """Sec. 11 (G5): {unit: the last line up to t* that holds it} of the five kinds of attempts (ack and retry_ok are
    no attempts; a refused line with code 4 is left out), in the file's order (times can be equal)."""
    of_job = {}
    for s in subs:
        if s.get("kind") in ("submitted", "recovered"):
            of_job.setdefault(str(s.get("job_id")), set()).update(unit_of_label(e.get("label"))
                                                                  for e in s.get("runs") or [])
    last = {}
    for i, s in enumerate(subs):
        kind = s.get("kind")
        if kind not in ATTEMPTS or (kind == "refused" and "4" in (s.get("codes") or [])):
            continue
        if utc_time(s.get("time_utc"), f"s3_submissions.jsonl line {i}") > T_STAR:
            continue
        line = dict(line=i, kind=kind, time_utc=s["time_utc"], detail=None, reason=DEADLINE)
        if kind == "deferred":
            why = {}
            for e in s.get("runs") or []:
                why.setdefault(e.get("unit"), []).append(e.get("reason"))
            for u, ws in why.items():
                last[u] = dict(line, detail=ws, reason=SU if all(w in SU_DEFERRED for w in ws) else DEADLINE)
        elif kind == "refused":
            codes = list(s.get("codes") or [])
            for u in {e.get("unit") for e in s.get("runs") or []}:
                last[u] = dict(line, detail=codes, reason=SU if codes and all(c in SU_CODES for c in codes)
                               else DEADLINE)
        else:
            units = (of_job.get(str(s.get("job_id")), set()) if kind == "cancelled"
                     else {unit_of_label(e.get("label")) for e in s.get("runs") or []})
            for u in units:
                last[u] = line
    return last


def reason_of(last, unit):
    """The reason of a unit (期限 or SUの上限) and its last line; no line at all is 期限."""
    return dict(last.get(unit) or dict(line=None, kind=None, time_utc=None, detail=None, reason=DEADLINE), unit=unit)


def combined(reasons):
    """One reason of several units: 発散, then 期限, then SUの上限 (judge.json and table.md list each unit's)."""
    return next((r for r in (DIVERGED, DEADLINE, SU) if r in reasons), None)


# ----------------------------------------------------------------------------- the judgment of a configuration

def draws_of(curves, lnT, lnS, missing):
    """D of every draw, the undetermined ones and their causes (secs. 8-10)."""
    D = np.full(N_DRAWS, np.nan)
    kinds, causes, causes_mo, missing_only = {}, {}, {}, 0
    for k in range(N_DRAWS):
        d, _, _, kind, why = judge_draw(curves[k], float(lnT[k]), float(lnS[k]))
        if kind is None:
            D[k] = d
            continue
        kinds[kind] = kinds.get(kind, 0) + 1
        if why is not None:
            for b in why:
                causes[b] = causes.get(b, 0) + 1
            if why <= missing:
                missing_only += 1
                for b in why:
                    causes_mo[b] = causes_mo.get(b, 0) + 1
    return D, dict(kinds=kinds, causes={str(b): n for b, n in sorted(causes.items())},
                   causes_missing_only={str(b): n for b, n in sorted(causes_mo.items())}, n_missing_only=missing_only)


def adapt_draws(row, sigma_a, sigma_steps):
    """9 (G2): normal(0, sigma_a, (10,000, runs)) then normal(0, sigma-hat_steps, 10,000) from one generator."""
    rng = np.random.default_rng(seed_adapt(row["role"], row["level"]))
    noise = rng.normal(0.0, sigma_a, size=(N_DRAWS, len(row["pts"])))
    steps_noise = rng.normal(0.0, sigma_steps, size=N_DRAWS)
    lnT = refit_lnk(row["fit"], noise) + LN_B1
    lnS = steps_at(row["xs"], row["ys"], lnT) + steps_noise
    return noise, steps_noise, lnT, lnS


def adapt_draws_0013(row):
    """3.5's interval of 0.0013 only (G2): a new generator of the same seed, normal(0, 0.0013, (10,000, runs)) only,
    no steps added."""
    noise = np.random.default_rng(seed_adapt(row["role"], row["level"])).normal(0.0, SIGMA,
                                                                                size=(N_DRAWS, len(row["pts"])))
    lnT = refit_lnk(row["fit"], noise) + LN_B1
    return noise, lnT, steps_at(row["xs"], row["ys"], lnT)


def record_interval(D, und):
    """An interval of the records (the sensitivity of 0.0019, 0.0013 only, the differences): no word."""
    iv = interval(D)
    return dict(lo=iv["lo"], hi=iv["hi"], n_undetermined=iv["n_undetermined"],
                n_missing_only=None if und is None else und["n_missing_only"])


def judge_config(row, lv, sig, last):
    """Boundary 2-6 and secs. 8-11 for one configuration: outcome, word, reason, D, interval, U and U', and the
    records (0.0013 only, the sensitivity of 0.0019). lv: the level's context and curves."""
    ctx, kind = lv["ctx"], row["role_kind"]
    res = dict(outcome=None, word=None, reason=None, reasons=[], D=None, Q=None, side=None, point_kind=None,
               lo=None, hi=None, n_undetermined=None, n_missing_only=None, undetermined=None, missing_causes=[],
               bound=None, why=None, only_0013=None, sens_0019=None)
    draws = {}
    if row["case"] in ("b", "c"):
        res["bound"] = b = bound_of(row, ctx)
        if b["negated"]:
            res.update(outcome=OUT, word=NEGATE if kind in (KIND_MAIN, KIND_SUB) else X_BOUND)
        elif row["case"] == "b":
            res.update(outcome=OUT, word=W_DATA if kind in (KIND_MAIN, KIND_SUB) else X_DATA)
        else:
            res.update(outcome=CANNOT, why="判定に要るrunが欠けた（境目の2の(c)）", reasons=[reason_of(last, row["unit"])])
        res["reason"] = combined([r["reason"] for r in res["reasons"]])
        return res, draws
    if ctx["n_curve"] >= 2:
        d, q, side, pkind, _ = judge_draw(lv["point_curve"], row["ln_T_star"], row["ln_steps_star"])
        res.update(D=num(d), Q=q, side=side, point_kind=pkind)
        _, lnT13, lnS13 = adapt_draws_0013(row)
        D13, und13 = draws_of(lv["curves"], lnT13, lnS13, ctx["missing"])
        res["only_0013"] = record_interval(D13, und13)
        draws.update(lnT_0013=lnT13, lnS_0013=lnS13, D_0013=D13)
    missing_units = [f"fixed_mu{ctx['level']}_B{b}" for b in sorted(ctx["missing"])]
    if sig["sigma_hat"] is None:
        res.update(outcome=CANNOT, why="σ̂がない（繰り返しの組が欠けた、境目の3）", reasons=sig["missing"],
                   reason=sig["reason"])
        return res, draws
    if ctx["n_curve"] < 2:
        if ctx["n_curve"] + ctx["n_missing"] >= 2:
            res.update(outcome=CANNOT, why="欠けた点のせいで曲線の点が2つ未満（G9）",
                       reasons=[reason_of(last, u) for u in missing_units])
            res["reason"] = combined([r["reason"] for r in res["reasons"]])
        else:
            res.update(outcome=OUT, word=W_FEW if kind in (KIND_MAIN, KIND_SUB) else X_FEW)
        return res, draws
    _, _, lnT, lnS = adapt_draws(row, sig["sigma_a"], sig["sigma_hat_steps"])
    D, und = draws_of(lv["curves"], lnT, lnS, ctx["missing"])
    D19, und19 = draws_of(lv["curves_0019"], lnT, lnS, ctx["missing"])
    draws.update(lnT=lnT, lnS=lnS, D=D, D_0019=D19)
    iv = interval(D)
    res.update(lo=iv["lo"], hi=iv["hi"], n_undetermined=iv["n_undetermined"], n_missing_only=und["n_missing_only"],
               undetermined=und, sens_0019=record_interval(D19, und19))
    res["missing_causes"] = [dict(reason_of(last, f"fixed_mu{ctx['level']}_B{b}"), n=n,
                                  n_missing_only=und["causes_missing_only"].get(b, 0))
                             for b, n in und["causes"].items() if int(b) in ctx["missing"]]
    if iv["lo"] is not None:
        res.update(outcome=OUT, word=word_of(kind, iv["lo"], iv["hi"]))
    elif (iv["n_undetermined"] - und["n_missing_only"]) * 40 <= N_DRAWS:
        res.update(outcome=CANNOT, why="未定が2.5%を超え、欠けた点を除けば2.5%以下（境目の4、U′）",
                   reasons=[m for m in res["missing_causes"] if m["n_missing_only"]])
        res["reason"] = combined([r["reason"] for r in res["reasons"]])
    else:
        res.update(outcome=OUT, word=W_OVER if kind in (KIND_MAIN, KIND_SUB) else X_OVER)
    return res, draws


def differences(configs, draws, level):
    """G10: D_up - D_S1 and D_up - D_simple of the same draw numbers, when both are (a) with an interval."""
    up = configs[f"adapt_up_mu{level}"]
    out = {}
    for name, role in (("up_minus_s1", "adapt_s1"), ("up_minus_simple", "simple")):
        other = configs[f"{role}_mu{level}"]
        bad = [c["unit"] for c in (up, other) if c["case"] != "a" or c["lo"] is None]
        if bad:
            out[name] = dict(computed=False, why=f"2の(a)で区間が出ていない：{'、'.join(bad)}")
            continue
        diff = draws[f"D_{up['unit']}"] - draws[f"D_{other['unit']}"]
        draws[f"diff_{name}_{level}"] = diff
        point = None if up["D"] is None or other["D"] is None else up["D"] - other["D"]
        out[name] = dict(computed=True, D=point, **record_interval(diff, None))
    return out


def main_conclusion(configs):
    """Sec. 12 (3.3's 1 and the 08:08 EST rule of 'starting the stage 3 preparation now', item 4)."""
    mains = [configs[f"adapt_up_mu{lv}"] for lv in MAIN_LEVELS]
    out = [c for c in mains if c["outcome"] == OUT]
    words = [c["word"] for c in out]
    counts = {SUPPORT: words.count(SUPPORT), NEGATE: words.count(NEGATE),
              UNDECIDED: sum(w.startswith(UNDECIDED) for w in words), CANNOT: len(mains) - len(out)}
    if len(out) == 2 and words == [SUPPORT, SUPPORT]:
        text = CONC_YES
    elif len(out) == 2 or (len(out) == 1 and words[0] != SUPPORT):
        text = CONC_NO
    else:
        text = CONC_CANNOT
    kinds = sorted({w for w in words if w.startswith(UNDECIDED)})
    return dict(text=text, counts=counts, undecided_kinds=kinds, configs={c["unit"]: dict(
        outcome=c["outcome"], word=c["word"]) for c in mains}, attachments=[NOT_NO_EFFECT, R2_0813],
        statements=list(STATEMENTS))


# ----------------------------------------------------------------------------- the check of the cluster (sec. 13)

def env_check(runs, s2, raw):
    """R2's 1 (and the four batches' section 7): d = L(Anvil) - L(Bridges-2) for the same (level, batch, K)."""
    pts = {}
    for lv in raw["levels"]:
        for p in lv.get("points") or []:
            pts.setdefault((lv["level"], p["batch_tokens"], p["K"]), []).append(p["L"])
    pairs = [(lv, b, k) for lv in MAIN_LEVELS for b, k in L.FIRST_TEN[lv] if (b, k) != (B1, 3250)]
    base = [(BASE_LEVEL, b, s2["levels"][BASE_LEVEL]["rows"][b]["k_first"]) for b in (131072, 262144, 1048576)]
    for key in pairs + base:
        if len(pts.get(key, [])) != 1:
            raise JudgeError(f"stage 2's plan has {len(pts.get(key, []))} points at (level, batch, K) {key}, not one")
    anvil = {r["label"]: r for r in runs if r["counted"] and r["fixed"]}

    def ds(keys):
        out = []
        for lv, b, k in keys:
            r = anvil.get(f"fixed_mu{lv}_B{b}_K{k}")
            if r is not None:
                out.append(dict(level=lv, batch=b, K=k, d=r["L"] - pts[(lv, b, k)][0], run_id=r["run_id"]))
        return out

    def stats(rows):
        d = np.array([x["d"] for x in rows])
        out = dict(n_pairs=len(rows), mean_d=float(d.mean()) if len(rows) else None, lo=None, hi=None, var_d=None)
        if len(rows) >= 2:
            if len(rows) - 1 not in T975:
                raise JudgeError(f"{len(rows) - 1} degrees of freedom are outside the table T975 (addendum B.4 f)")
            var = float(d.var(ddof=1))
            half = T975[len(rows) - 1] * math.sqrt(var / len(rows))
            out.update(lo=out["mean_d"] - half, hi=out["mean_d"] + half, var_d=var)
        return out

    main = ds(pairs)
    res = stats(main)
    res["verdict"] = ("判定できない" if res["n_pairs"] < 2 else "合" if abs(res["mean_d"]) < ENV_LIMIT
                      else "クラスタの不一致")
    res["pairs"] = main
    res["without_1x"] = stats([x for x in main if x["batch"] != B1])
    inner = None if res["var_d"] is None else res["var_d"] - SIGMA ** 2
    res["sigma_A"] = None if inner is None or inner <= 0 else math.sqrt(inner)
    res["sigma_A_note"] = None if inner is None or inner > 0 else "定義できない（根号の中が0以下）"
    res["base_pairs"] = ds(base)
    res["with_base"] = stats(main + res["base_pairs"])
    return res


# ----------------------------------------------------------------------------- run()

def run(snapshot_dir, repo_root, s2_plan_sha256):
    """The judgment of the copy (addendum B.1): reads the copy, stage 2's plan and the four batches' JSON only."""
    snap = Path(snapshot_dir)
    man = read_manifest(snap)
    s2, raw = read_stage2(repo_root, s2_plan_sha256)
    base_batches = read_base_batches(repo_root)
    inp = read_inputs_copy(snap, man)
    subs = read_lines(snap / "input" / "s3_submissions.jsonl", "s3_submissions.jsonl")
    new_versions = {e: line["version"] for e, line in inp["rechecks"].items() if line["passed"] is False}
    runs = read_runs(snap, man)
    problems = run_problems(runs, new_versions)
    if problems:
        raise JudgeError("the copy has what snapshot refuses (addendum B.5): " + "; ".join(problems))
    diverged = count(runs, new_versions)
    diverged_runs = {r["label"] for r in runs if r["why"] == DIVERGED}
    last = last_lines(subs)
    rows = fixed_rows(runs, s2, base_batches, diverged)
    for row in rows.values():
        row["reason"] = reason_of(last, row["unit"]) if row["class"] == "missing" else None
    sig = sigma_hat(runs, diverged_runs)
    for m in sig["missing"]:
        m.update(reason_of(last, m["unit"]))
        m["reason"] = DIVERGED if m["diverged"] else m["reason"]
    sig["reason"] = combined([m["reason"] for m in sig["missing"]])
    out_configs, out_draws, diffs = {}, {}, {}
    for level in LEVELS:
        ctx = level_context(level, rows, runs)
        _, lnk = fixed_draws(ctx, rows, SIGMA)
        _, lnk19 = fixed_draws(ctx, rows, SIGMA_SENS)
        lv = dict(ctx=ctx, curves=[curve_of(ctx, lnk[k]) for k in range(N_DRAWS)],
                  curves_0019=[curve_of(ctx, lnk19[k]) for k in range(N_DRAWS)],
                  point_curve=curve_of(ctx, ctx["point"]))
        out_draws[f"fixed_lnk_{level}"] = lnk
        out_draws[f"fixed_lnk_0019_{level}"] = lnk19
        for role in P.CONFIG_ROLES:
            row = config_row(role, level, runs, diverged)
            res, dr = judge_config(row, lv, sig, last)
            row.update(res)
            out_configs[row["unit"]] = row
            for name, arr in dr.items():
                out_draws[f"{name}_{row['unit']}"] = arr
        diffs[level] = differences(out_configs, out_draws, level)
    configs = {f"{role}_mu{lv}": out_configs[f"{role}_mu{lv}"] for role in P.CONFIG_ROLES for lv in LEVELS}
    conclusion = main_conclusion(configs)
    env = env_check(runs, s2, raw)
    conclusion["cluster_mismatch"] = None if env["verdict"] != "クラスタの不一致" else dict(mean_d=env["mean_d"])
    result = dict(
        schema="track3_muonh_s3_judge result v1", manifest_sha256=sha256_file(snap / "manifest.json"),
        snapshot_time_utc=man.get("snapshot_time_utc"), tools_head=man.get("tools_head"),
        constants=dict(t_star=T_STAR_TEXT, target=TARGET, sigma=SIGMA, sigma_sens=SIGMA_SENS, n_draws=N_DRAWS,
                       grid_h=H, m=M_BOUND, beta1=TP.BETA1_TODO8, k_eq_max=P.K_EQ_MAX, k_max=s2["k_max"],
                       base_batches=base_batches, seeds_fixed={lv: seed_fixed(lv) for lv in LEVELS},
                       seeds_adapt={f"{r}_mu{lv}": seed_adapt(r, lv) for r in P.CONFIG_ROLES for lv in LEVELS}),
        base_batches_of_inputs=inp["base_batches"], base_batches_differ=sorted(inp["base_batches"]) != base_batches,
        runs=[{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items() if k != "point"}
              for r in sorted(runs, key=order_key)],
        unledgered=unledgered(subs, runs), last_lines=last, fixed=rows, sigma=sig, configs=configs,
        differences=diffs, main_conclusion=conclusion, env_check=env)
    result["summary"] = summary_of(result)
    result["_draws"] = out_draws
    return result


def summary_of(res):
    """Appendix A.2 with the null rules of addendum B.3."""
    sig = res["sigma"]
    fixed = {u: dict(state=r["state"], **{"class": r["class"]}, ln_kstar=num(r["ln_kstar"]))
             for u, r in res["fixed"].items()}
    configs = {}
    for u, c in res["configs"].items():
        configs[u] = dict(role_kind=c["role_kind"], state=c["state"], case=c["case"], outcome=c["outcome"],
                          word=c["word"], reason=c["reason"], ln_T_star=num(c["ln_T_star"]),
                          ln_steps_star=num(c["ln_steps_star"]), D=c["D"], lo=num(c["lo"]), hi=num(c["hi"]),
                          n_undetermined=c["n_undetermined"], n_missing_only=c["n_missing_only"])
    env = res["env_check"]
    diff = {lv: {name: None if not d["computed"] else dict(D=num(d["D"]), lo=d["lo"], hi=d["hi"],
                                                            n_undetermined=d["n_undetermined"])
                 for name, d in ds.items()} for lv, ds in res["differences"].items()}
    return dict(schema=SUMMARY_SCHEMA, manifest_sha256=res["manifest_sha256"], sigma_hat=num(sig["sigma_hat"]),
                sigma_hat_steps=num(sig["sigma_hat_steps"]), sigma_a=num(sig["sigma_a"]), fixed=fixed,
                configs=configs, diff=diff, main_conclusion=res["main_conclusion"]["text"],
                env_check=dict(n_pairs=env["n_pairs"], mean_d=num(env["mean_d"]), lo=num(env["lo"]),
                               hi=num(env["hi"]), verdict=env["verdict"]))


# ----------------------------------------------------------------------------- outputs (sec. 14)

def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not str(k).startswith("_") and k not in ("pts", "fit")}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, float):
        return num(x)
    if isinstance(x, (np.floating, np.integer)):
        return jsonable(x.item())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def conclusion_lines(res):
    c = res["main_conclusion"]
    out = [f"主の結論：{c['text']}（支持 {c['counts'][SUPPORT]}、否定 {c['counts'][NEGATE]}、決まらない "
           f"{c['counts'][UNDECIDED]}、行えなかった {c['counts'][CANNOT]}）"]
    if c["undecided_kinds"]:
        out.append("「決まらない」の種類：" + "、".join(c["undecided_kinds"]))
    if res["env_check"]["verdict"] == "クラスタの不一致":
        out.append(f"クラスタの不一致：dの平均 {res['env_check']['mean_d']!r}")
    out += c["attachments"]
    out.append("事前に書いた言えないこと：")
    out += c["statements"]
    return out


def config_line(c):
    iv = "" if c["lo"] is None else f"、区間 [{c['lo']:.6f}, {c['hi']:.6f}]"
    u = "" if c["n_undetermined"] is None else (f"、U {c['n_undetermined'] / N_DRAWS:.4f}、U′ "
                                                f"{(c['n_undetermined'] - c['n_missing_only']) / N_DRAWS:.4f}")
    d = "" if c["D"] is None else f"、D {c['D']:.6f}"
    return (f"{c['unit']}（{c['role_kind']}）：{c['outcome']}" + (f"「{c['word']}」" if c["word"] else "")
            + (f"（理由 {c['reason']}）" if c["reason"] else "") + f"、状態 {c['state']}、{c['case']}" + d + iv + u)


def console_lines(res):
    env = res["env_check"]
    return (conclusion_lines(res) + ["9構成："] + [config_line(c) for c in res["configs"].values()]
            + [f"環境の確かめ：{env['verdict']}（{env['n_pairs']}組、dの平均 {env['mean_d']!r}）"])


UNDECIDED_KIND = {UNDECIDED: "区間が0をまたぐ", W_OVER: "未定が2.5%を超えた", W_DATA: "3.2の6のデータの理由",
                  W_FEW: "曲線の点が2つ未満"}


def iv_text(x):
    if x.get("lo") is None:
        return f"区間なし（未定 {x['n_undetermined']}）"
    return f"[{x['lo']!r}, {x['hi']!r}]（未定 {x['n_undetermined']}）"


def reason_text(r):
    last = "行なし" if r.get("kind") is None else f"{r['kind']} {r['time_utc']}" + (
        f" {r['detail']}" if r.get("detail") else "")
    return f"{r['unit']}：{r['reason']}（最後の行：{last}）"


def config_table(c, res):
    out = [f"### {c['unit']}（{c['role_kind']}）", "", f"- 判定：{config_line(c)}"]
    if c["word"] in UNDECIDED_KIND:
        out.append(f"- 「決まらない」の種類：{UNDECIDED_KIND[c['word']]}")
    if c["why"]:
        out.append(f"- 行えなかった：{c['why']}")
    out += [f"- 理由：{reason_text(r)}" for r in c["reasons"]]
    out.append(f"- Tの規則の状態：{c['state']}（{(c['decide'] or {}).get('rule')}）、2の({c['case']})")
    if c["ln_T_star"] is not None:
        f = (c["decide"] or {}).get("fieller") or [None, None]
        out.append(f"- ln T* {c['ln_T_star']!r}、ln steps* {c['ln_steps_star']!r}"
                   + ("（外挿、G6）" if c["extrapolated"] else "") + f"、FiellerのK_eq [{f[0]!r}, {f[1]!r}]")
    if c["D"] is not None or c["point_kind"] is not None:
        out.append(f"- Dの点の値 {c['D']!r}（Q {c['Q']}、側 {c['side']}、未定の種類 {c['point_kind']}）")
    if c["n_undetermined"] is not None:
        u = c["undetermined"]
        out.append(f"- 区間（2.5%・97.5%）：{iv_text(c)}、U {c['n_undetermined'] / N_DRAWS!r}、U′ "
                   f"{(c['n_undetermined'] - c['n_missing_only']) / N_DRAWS!r}、原因ごと {u['kinds']}、"
                   f"欠けた点だけ {c['n_missing_only']}")
        out += [f"- 欠けた点の原因：{m['unit']} {m['n']}回（欠けた点だけ {m['n_missing_only']}回）、{m['reason']}"
                for m in c["missing_causes"]]
        out.append(f"- σ＝0.0019の感度：{iv_text(c['sens_0019'])}")
    if c["only_0013"] is not None:
        out.append(f"- 0.0013だけの区間（記述）：{iv_text(c['only_0013'])}")
    if c["bound"] is not None:
        b = c["bound"]
        out.append(f"- T*の界：下界 T_u {b['T_u']}（steps_u {b['steps_u']}、"
                   + ("使う" if b["used"] else f"使わない：{b['guard']}") + f"）、上界 T_low {b['T_low']}"
                   + (f"、界の値で負けた固定の点 B{b['by']}" if b["negated"] else ""))
    if c["residual_sigma"] is not None:
        out.append(f"- ln Tの当てはめの残差のσ（記述）：{c['residual_sigma']!r}")
    out.append("- 数えたrun：" + ("なし" if not c["pts"] else ""))
    out += [f"  - T {r['T']}、step数 {r['steps']}、最終val loss {r['L']!r}、end_time {r['end'].isoformat()}"
            for r in sorted(c["pts"], key=lambda r: r["T"])]
    others = [r for r in res["runs"] if not r["counted"] and r["unit"] == c["unit"]]
    others += [u for u in res["unledgered"] if u["unit"] == c["unit"]]
    out += [f"- 数えなかったrun：{r.get('run_id') or r['label'] + ' job ' + r['job']}：{r['why']}" for r in others]
    return out + [""]


def table_lines(res):
    env, sig = res["env_check"], res["sigma"]
    e = res.get("environment") or {}
    out = ["# 流れM 段階3の判定（spec 11-4d-2a）", "", f"- manifestのSHA-256：{res['manifest_sha256']}",
           f"- snapshotの時刻：{res['snapshot_time_utc']}、道具のcloneのHEAD：{res['tools_head']}",
           f"- 計算の環境：numpy {e.get('numpy')}、Python {e.get('python')}、{e.get('platform')}、{e.get('machine')}、"
           f"HEAD {e.get('head')}"]
    if res["base_batches_differ"]:
        out.append(f"- 印：s3_inputs.jsonのbase_batches {res['base_batches_of_inputs']} は4点のJSONと違う"
                   "（判定はrepoの4点で行う）")
    out += ["", "## 主の結論", ""] + [f"- {x}" for x in conclusion_lines(res)] + ["", "## 9構成", ""]
    for c in res["configs"].values():
        out += config_table(c, res)
    out += ["## 差の区間（G10、記述）", ""]
    for lv, ds in res["differences"].items():
        for name, d in ds.items():
            out.append(f"- {lv} {name}：" + (d["why"] if not d["computed"] else f"点の値 {d['D']!r}、{iv_text(d)}"))
    out += ["", "## 固定batch", ""]
    for u, r in res["fixed"].items():
        d = r["decide"] or {}
        out.append(f"- {u}：状態 {r['state']}、分け方 {r['class']}、ln K* {r['ln_kstar']!r}、Fieller {d.get('fieller')}"
                   + ("、発散あり" if r["diverged"] else "") + (f"、{reason_text(r['reason'])}" if r["reason"] else "")
                   + f"、数えたrun {len(r['runs'])}本")
        others = [x for x in res["runs"] if not x["counted"] and x["unit"] == u]
        others += [x for x in res["unledgered"] if x["unit"] == u]
        out += [f"  - 数えなかったrun：{x.get('run_id') or x['label'] + ' job ' + x['job']}：{x['why']}"
                for x in others]
    out += ["", "## σ̂（3.5）", "", f"- σ̂ {sig['sigma_hat']!r}、σ̂_steps {sig['sigma_hat_steps']!r}、σ_a "
            f"{sig['sigma_a']!r}"]
    if sig["partial"] is not None and sig["sigma_hat"] is None:
        out.append(f"- そろった組だけ（記録、{sig['partial']['n']}組）：σ̂ {sig['partial']['sigma_hat']!r}、σ̂_steps "
                   f"{sig['partial']['sigma_hat_steps']!r}")
    out += [f"- 欠けた組：{m['label']}：{m['reason']}" for m in sig["missing"]]
    out += ["", "## 環境の確かめ（R2の1）", "", f"- {env['verdict']}：{env['n_pairs']}組、dの平均 {env['mean_d']!r}、"
            f"95%区間 [{env['lo']!r}, {env['hi']!r}]"]
    out += [f"  - {p['level']} B{p['batch']} K{p['K']}：d {p['d']!r}" for p in env["pairs"]]
    w = env["without_1x"]
    out.append(f"- 記録：1×を除く{w['n_pairs']}組の平均 {w['mean_d']!r}、区間 [{w['lo']!r}, {w['hi']!r}]")
    out.append(f"- 記録：σ_A {env['sigma_A']!r}" + (f"（{env['sigma_A_note']}、dの分散 {env['var_d']!r}）"
                                                    if env["sigma_A_note"] else ""))
    out += [f"- 記録：基準の水準 B{p['batch']} K{p['K']}：d {p['d']!r}" for p in env["base_pairs"]]
    out.append(f"- 記録：{env['with_base']['n_pairs']}組の平均 {env['with_base']['mean_d']!r}")
    out += ["", "## ledgerのないrun（t*の時点）", ""] + [f"- {u['label']} job {u['job']}：{u['why']}"
                                                       for u in res["unledgered"]]
    units = list(res["configs"]) + [f"{r}_mu{lv}" for r in ("rep_up", "nocal_up", "nocal_s1") for lv in LEVELS]
    units += list(res["fixed"]) + sorted(set(res["last_lines"]) - set(units) - set(res["fixed"]))
    out += ["", "## 単位ごとの最後の行（11節、t*以前、投入の試みの5種類、codesに4を含むrefusedを除く）", ""]
    out += [f"- {reason_text(reason_of(res['last_lines'], u))}" for u in units]
    return out


def write_outputs(out, res):
    """Sec. 14 takes the first out/ written as the one that counts, and judge never overwrites it, so out/ must
    appear only with all four files: they are made in memory, written into a temporary folder beside out and renamed
    to out. A killed judge may leave the temporary folder, but under a name that is never out."""
    judged = json.dumps(jsonable(res), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    table = "\n".join(table_lines(res)) + "\n"
    buf = io.BytesIO()
    np.savez(buf, **res["_draws"])
    summary = json.dumps(res["summary"], indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    files = (("judge.json", judged), ("table.md", table), ("draws.npz", buf.getvalue()), ("summary.json", summary))
    tmp = out.parent / f".{out.name}.partial-{os.getpid()}-{os.urandom(4).hex()}"
    tmp.mkdir()
    try:
        for name, data in files:
            with open(tmp / name, "w" if isinstance(data, str) else "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        # os.rename would replace an empty out/ on POSIX
        if out.exists():
            raise JudgeError(f"{out} exists; it is not overwritten")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def judge(snapshot_dir, now=None, numpy_version=None, porcelain=None, head=None):
    """The command judge: the guards of sec. 2 and addendum B.1, run() and the outputs."""
    now = now or datetime.now(timezone.utc)
    if not now > T_STAR:
        raise JudgeError(f"it is {now.isoformat()}, not after t* {T_STAR_TEXT}: nothing is read")
    version = np.__version__ if numpy_version is None else numpy_version
    if version != NUMPY_VERSION:
        raise JudgeError(f"numpy is {version}, not {NUMPY_VERSION} (G11)")
    porcelain = git("status", "--porcelain") if porcelain is None else porcelain
    if porcelain.strip():
        raise JudgeError("the working tree is not clean (git status --porcelain is not empty)")
    snap = Path(snapshot_dir)
    out = snap / "out"
    if out.exists():
        raise JudgeError(f"{out} exists; it is not overwritten")
    man = read_json_file(snap / "manifest.json", "manifest.json")
    if not utc_time(man.get("snapshot_time_utc") if isinstance(man, dict) else None, "the snapshot's time") > T_STAR:
        raise JudgeError(f"the snapshot was taken at {man.get('snapshot_time_utc')}, not after t*")
    res = run(snap, REPO, P.S2_PLAN_SHA256)
    res["environment"] = dict(numpy=version, python=platform.python_version(), platform=platform.platform(),
                              machine=platform.machine(), head=head or git("rev-parse", "HEAD").strip())
    write_outputs(out, res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot")
    for name in ("--ledger-dir", "--submissions", "--inputs", "--out-root"):
        p.add_argument(name)
    p = sub.add_parser("judge")
    p.add_argument("snapshot_dir")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "snapshot":
            now = datetime.now(timezone.utc)
            if not now > T_STAR:
                raise JudgeError(f"it is {now.isoformat()}, not after t* {T_STAR_TEXT}: nothing is read")
            project = os.environ.get("PROJECT")
            given = dict(ledger_dir=args.ledger_dir, submissions=args.submissions, inputs=args.inputs,
                         out_root=args.out_root)
            places = dict(ledger_dir="ledger/runs", submissions="runs/exp03/s3_submissions.jsonl",
                          inputs="runs/exp03/s3_inputs.json", out_root="runs/exp03/s3_judge")
            if not project and any(v is None for v in given.values()):
                raise JudgeError("PROJECT is not set: give every path")
            paths = {k: v if v is not None else f"{project}/{places[k]}" for k, v in given.items()}
            root = snapshot(**paths, now=now, head=git("rev-parse", "HEAD").strip(), host=socket.gethostname())
            print(f"snapshot: {root}")
        else:
            res = judge(args.snapshot_dir)
            print("\n".join(console_lines(res)))
            print(f"out: {Path(args.snapshot_dir) / 'out'}")
    except (JudgeError, P.PlanError, TP.PlanError, LedgerError, OSError, ValueError, KeyError, TypeError,
            subprocess.CalledProcessError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
