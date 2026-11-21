"""exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3", lines 647-965, and its revision 13; spec 14-8): the
analysis. K* of the 60 points, r(b) and the measured CBS of the 12 conditions, the WD and Hyperball comparisons, the
momentum, R14, B^, rho_meas and b_c, the spread of 3-2 and the sensitivity to sigma, the marks and what is recorded
only. numpy and the standard library (no torch, no scipy); the driver module is not imported.

    PROJECT=<dir> python scripts/track3_cmp_t12s33_fit.py --out-dir <dir> [--check-inputs]

Without --check-inputs it reads the production inputs ($PROJECT/ledger/runs_t12s33, $PROJECT/ledger/t12s33_plan,
$PROJECT/runs/exp03/t12s33). Before it opens any of them it refuses, with the one line "t12s33 fit: refused: <reason>"
and exit 2, while the time is at or before the cutoff (2026-11-26T04:59Z), while squeue -u $USER lists a job whose name
starts with t12s33- or whose comment has t12s33 as its second word, or if squeue fails (todo12.md revision 13 (3)).
main() reads the clock and squeue once each; only the arguments of run() replace them (the tests), never the command
line or the environment, and run() refuses replaced ones that come with a production place. --check-inputs reads the
check job's inputs ($PROJECT/ledger/runs_t12s33_check, $PROJECT/ledger/t12s33_check_plan,
$PROJECT/runs/exp03/t12s33_check; their values may be opened) without those refusals, and only the points with runs:
r(b), the comparisons, R14, 3-2 and the rest are then 「出ない」. --out-dir must be outside any git working tree and
absent or empty; the working tree of this repository must be clean (the list of marks is read from it).

Inputs (spec 14-8 sec. 2): the ledgers, the driver's records t12s33-<label>[r<n>]_j<job id>.jsonl in the order of
(n, job id) per label, unstop.jsonl, the lr table and the select copy as git show 1ad7d1f gives them, and
results/todo12_s33_marks.json. Each ledger is tied to the before line its t12s33.plan_log names; a ledger that does
not tie, a run counted against its after line's outcome (but a run marked invalid later), and the like stop before any
value is computed, with the handle (job id, serial), the names of the items and the points only (exit 2). The states
of a point follow sec. 3's table; the bootstrap families A-D (seeds 20261025-20261028, 10,000 draws each) draw one
draw x run matrix each, the counted runs in the order method, beta, batch, K, run_id.
Writes t12s33_runs.csv, t12s33_kstar.csv, t12s33_result.json and t12s33_q2_input.json (+inf written "+inf") to
--out-dir, and prints per condition the line of its measured CBS, then the four files with their SHA-256.
"""
import argparse
import csv
import datetime
import getpass
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_hparams as HP  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
import track3_sweep_fit as SF  # noqa: E402
import track3_sweep_plan as P  # noqa: E402
from track3_ledger import LedgerError  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LINE = "t12s33 fit:"
FROZEN_COMMIT = "1ad7d1ff43a63476437a7a994165fd18069e3a72"  # spec 14-6's merge: the lr table and select copy it froze
MARKS = "experiments/exp03_track3_baseline/results/todo12_s33_marks.json"
# Sec. 1: what is read under $PROJECT (ledgers, records, the runs' directories)
PLACES = {"job": ("ledger/runs_t12s33", "ledger/t12s33_plan", "runs/exp03/t12s33"),
          "check": ("ledger/runs_t12s33_check", "ledger/t12s33_check_plan", "runs/exp03/t12s33_check")}
OUT_FILES = ("t12s33_runs.csv", "t12s33_kstar.csv", "t12s33_result.json", "t12s33_q2_input.json")
KINDS = ("job_start", "before", "after", "skip", "point_end", "group_stop", "signal", "resume_plan", "exception",
         "stale_lock", "job_end")
NOT_JSON = "(読めない最後の行)"
# Sec. 3: the states of a point
IDENT, UNIDENT, UNFIT, CENS, CENS_MAX = "同定", "未同定", "当てはめ不能", "はさめず", "はさめず（届かず）"
INVALID, TIME, DIVERGED, CHECK, STOPPED, INCOMPLETE = ("誤りで無効", "時間で走らず", "発散", "確かめ未了", "止めた組の点",
                                                      "未完了")
UPPER, LOWER, BOTH = "上側", "下側", "両側"
# decide's final states as this analysis names them (state, side); cannot_plan has none
DECIDE_SAME = {"identified": (IDENT, None), "unfittable": (UNFIT, None), "unidentified": (UNIDENT, None),
               "censored_above": (CENS_MAX, UPPER), "censored_below": (CENS, LOWER)}
HOW = {"tested": "試した", "interpolated": "補間", "from_beta": "βから移した"}
# Sec. 4 (revision 13 (7))
N_BOOT = 10_000
SEEDS = {"A": 20261025, "B": 20261026, "C": 20261027, "D": 20261028}
FAIL_MAX = 0.025
R_LINE, R_HALF = 0.6, 0.5
# Sec. 6 (todo12.md 789-799): the two methods (the ratio is the second over the first), the band of the ratio, the
# band of the difference as a multiple of r, and the chance of a 区別できる among the 9 items with no difference
COMPARISONS = {"WD": ("muonw", "muon1", (0.993, 1.007), (-0.014, 0.014), "約27〜52%"),
               "Hyperball": ("muonh", "muon2", (0.993, 1.028), (-0.034, 0.035), "約17〜37%")}
X4 = 2097152
TESTED = (131072, PL.X1, X4)  # the batches whose lr 3-1 tried (todo12.md 694, 791)
LIMIT = 0.004  # 3-2 (todo12.md 814) and the comparison with Dang et al. (801)
KHAT_RANGE = (0.77, 1.3)  # todo12.md 786, revision 10 (8)
MARK_KINDS = ("区分B", "再現しなかった", "誤りで走らせ直した（3-1の誤り）", "誤りで走らせ直した（3-2・3-3の誤り）")
PAIRS = tuple((b, 2 * b) for b in PL.BATCHES[:-1])
NA = "出ない"
OUT_OF_RANGE = "範囲の外"


class Refused(Exception):
    """Refused before any input is opened (sec. 1): exit 2, one line, no number and no path."""


class Stopped(Exception):
    """Stopped before any value is computed (sec. 2, 9, 10): exit 2, handles, item names and point names only."""


# ----------------------------------------------------------------------------- small helpers

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True, text=True)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def handle(job, serial):
    return f"(job {job}, serial {f'{serial:03d}' if is_int(serial) else serial})"


def places_of(project, kind):
    p = Path(project)
    return dict(zip(("ledger", "plan", "runs"), (p / x for x in PLACES[kind])))


def all_points():
    return [pt for label in PL.JOBS for pt in PL.point_order(label)]


def label_of(pt):
    return next(label for label, conds in PL.JOBS.items() if (pt.method, pt.beta) in conds)


def ordered(points):
    return sorted(points, key=lambda pt: (PL.METHODS.index(pt.method), PL.BETAS.index(pt.beta), pt.batch))


def run_key(r):
    """The order of the run table and of the bootstrap's columns (revision 13 (7))."""
    pt = r["point"]
    return PL.METHODS.index(pt.method), PL.BETAS.index(pt.beta), pt.batch, r["K"], r["run_id"]


def clean(x):
    """For JSON: +inf as "+inf", numpy numbers as Python numbers, tuples as lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, float) and math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return x


def cell(x):
    if x is None:
        return ""
    if isinstance(x, dict):
        return json.dumps(clean(x), ensure_ascii=False, allow_nan=False)
    if isinstance(x, (list, tuple)):
        return "; ".join(cell(v) for v in x)
    if isinstance(x, float):
        return "+inf" if x == math.inf else repr(x)
    return str(x)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


# ----------------------------------------------------------------------------- sec. 1: the refusals

def squeue_text():
    """squeue -h -u <user> -o "%i|%j|%k", or None if it fails."""
    user = os.environ.get("USER") or getpass.getuser()
    try:
        res = subprocess.run(["squeue", "-h", "-u", user, "-o", "%i|%j|%k"], capture_output=True, text=True)
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


def queue_has_t12s33(text):
    """True if a job named t12s33-* or with t12s33 as the second word of its comment is listed; None if a line cannot
    be read."""
    for line in text.splitlines():
        if not line.strip():
            continue
        f = line.split("|", 2)
        if len(f) != 3:
            return None
        words = f[2].split()
        if f[1].strip().startswith("t12s33-") or (len(words) >= 2 and words[1] == "t12s33"):
            return True
    return False


def production_places():
    project = os.environ.get("PROJECT")
    return {p.resolve() for p in places_of(project, "job").values()} if project else set()


def refuse(places, now, queue, check_inputs, substituted):
    """Sec. 1, before any input is opened."""
    named = {Path(p).resolve() for p in places.values()} if places else set()
    prod = production_places()
    if check_inputs:
        if named & prod:
            raise Refused("a place of the check inputs is a production place")
    else:
        if substituted and named & prod:
            raise Refused("a replaced clock or queue with a production place")
        if now is None or not now > PL.CUTOFF:
            raise Refused("before the cutoff")
        if queue is None:
            raise Refused("squeue failed")
        got = queue_has_t12s33(queue)
        if got is None:
            raise Refused("squeue failed")
        if got:
            raise Refused("a 3-3 job is in the queue")
    if not places:
        raise Refused("PROJECT is not set")


def check_out_dir(out, repo):
    r = Path(out).resolve()
    top = Path(repo).resolve()
    if r == top or top in r.parents:
        raise Refused("the out-dir is inside the working tree")
    anc = r
    while not anc.exists():
        anc = anc.parent
    if anc.is_dir():
        res = git(anc, "rev-parse", "--is-inside-work-tree")
        if res.returncode == 0 and res.stdout.strip() == "true":
            raise Refused("the out-dir is inside a git working tree")
    if r.exists() and (not r.is_dir() or any(r.iterdir())):
        raise Refused("the out-dir is not an empty directory")


def head_of(repo):
    st = git(repo, "status", "--porcelain")
    if st.returncode != 0 or st.stdout.strip():
        raise Refused("the working tree is not clean")
    res = git(repo, "rev-parse", "HEAD")
    if res.returncode != 0:
        raise Refused("the working tree has no commit")
    return res.stdout.strip()


# ----------------------------------------------------------------------------- sec. 2: the inputs

class Record:
    """A driver's record: its label, resume number, job id, file, lines [(number, object or None)] and bytes. A last
    line that is not JSON (a job cut off while it wrote it) is counted and read as no line; another one stops."""

    def __init__(self, label, n, job, path):
        self.label, self.n, self.job, self.path = label, n, job, Path(path)
        self.data = self.path.read_bytes()
        texts = self.data.decode("utf-8", errors="replace").splitlines()
        self.n_lines, self.lines, self.unreadable = len(texts), [], 0
        for i, t in enumerate(texts, 1):
            obj = None
            if t.strip():
                try:
                    obj = json.loads(t)
                except ValueError:
                    if i != len(texts):
                        raise Stopped(f"a line of the record of (job {job}) other than its last is not JSON")
                    self.unreadable += 1
                if obj is not None and not isinstance(obj, dict):
                    raise Stopped(f"a line of the record of (job {job}) is not an object")
            self.lines.append((i, obj))

    def at(self, line):
        return self.lines[line - 1][1]

    def of(self, kind):
        return [(i, x) for i, x in self.lines if x is not None and x.get("kind") == kind]


def read_records(plan_dir, labels):
    """{label: [Record]} by (n, job id), as the driver's records_of_label orders them."""
    found = {label: [] for label in labels}
    files = sorted(Path(plan_dir).glob("t12s33-*_j*.jsonl")) if Path(plan_dir).is_dir() else []
    for p in files:
        for label in labels:
            m = re.fullmatch(rf"t12s33-{label}(?:r(?P<n>[1-9][0-9]?))?_j(?P<job>[0-9]+)\.jsonl", p.name)
            if m:
                found[label].append((int(m["n"] or 0), int(m["job"]), m["job"], p))
                break
    return {label: [Record(label, n, job, p) for n, _, job, p in sorted(items)] for label, items in found.items()}


def read_marks(repo):
    """(bytes, [mark]) of results/todo12_s33_marks.json (sec. 9): each mark has a kind of MARK_KINDS, points of the
    60, a text and a source."""
    try:
        data = (Path(repo) / MARKS).read_bytes()
    except OSError as e:
        raise Stopped(f"the list of marks cannot be read ({type(e).__name__})")
    try:
        obj = json.loads(data)
    except ValueError:
        raise Stopped("the list of marks is not JSON")
    if not isinstance(obj, dict) or set(obj) != {"marks"} or not isinstance(obj["marks"], list):
        raise Stopped("the list of marks is not {\"marks\": [...]}")
    names = {pt.name for pt in all_points()}
    for m in obj["marks"]:
        if not isinstance(m, dict) or set(m) != {"kind", "points", "text", "source"}:
            raise Stopped("a mark of the list does not have kind, points, text and source")
        if m["kind"] not in MARK_KINDS:
            raise Stopped("a mark of the list has an unknown kind")
        pts = m["points"] if isinstance(m["points"], list) and m["points"] else [None]
        bad = [str(p) for p in pts if p not in names]
        if bad:
            raise Stopped("a mark of the list names an unknown point: " + ", ".join(bad))
        if not isinstance(m["text"], str) or not (isinstance(m["source"], str) or is_int(m["source"])):
            raise Stopped("a mark of the list has no text or no source")
    return data, obj["marks"]


def expected_how(method, beta, batch):
    """todo12.md 694: where the lr of a point comes from."""
    if beta == PL.BASE_BETA:
        return "tested" if batch in TESTED else "interpolated"
    if method in ("muonw", "muonh"):
        return "tested" if batch in (PL.X1, X4) else "interpolated" if batch == 1048576 else "from_beta"
    return "tested" if batch == PL.X1 else "from_beta"


def check_table(table):
    """Sec. 6 and 9: every how as todo12.md 694 says, and both methods of each comparison tried at 1/4x, 1x and 4x."""
    bad = sorted(pt.name for pt, row in table.items() if row.get("how") != expected_how(*pt))
    if bad:
        raise Stopped("the lr table's how is not todo12.md 694's at " + ", ".join(bad))
    for a, b, *_ in COMPARISONS.values():
        for m in (a, b):
            for batch in TESTED:
                if table[PL.Point(m, PL.BASE_BETA, batch)].get("how") != "tested":
                    raise Stopped(f"the lr of {m}_{PL.BASE_BETA}_{batch} is not tested")


def git_show_of(repo):
    def show(commit, path):
        res = subprocess.run(["git", "-C", str(repo), "--no-optional-locks", "show", f"{commit}:{path}"],
                             capture_output=True)
        if res.returncode != 0:
            raise Stopped("git show at the frozen commit failed")
        return res.stdout
    return show


def frozen_inputs(git_show):
    """({select, lr_table: bytes}, {Point: row}, select) of spec 14-6's frozen commit (sec. 2)."""
    raw = {}
    for what, path in (("select", PL.SELECT_COPY), ("lr_table", PL.LR_TABLE)):
        try:
            raw[what] = git_show(FROZEN_COMMIT, path)
        except Stopped:
            raise
        except Exception as e:  # noqa: BLE001 - the type only
            raise Stopped(f"git show of the {what} at the frozen commit failed ({type(e).__name__})")
    if PL.sha256_bytes(raw["select"]) != PL.SELECT_SHA256:
        raise Stopped("the select copy's SHA-256 is not that of spec 14-6 sec. 1-4")
    try:
        select = PL.load_json(raw["select"], "the select copy")
        table = PL.check_lr_table(PL.load_json(raw["lr_table"], "the lr table"), select)
    except PL.PlanError as e:
        raise Stopped(str(e))
    check_table(table)
    return raw, table, select


def link(ledgers, records, plan_dir):
    """{(record file name, line): ledger}: each ledger's t12s33.plan_log names its before line (sec. 2)."""
    files = {r.path.name: r for rs in records.values() for r in rs}
    out = {}
    for rec in ledgers:
        t = rec.get("t12s33") if isinstance(rec.get("t12s33"), dict) else {}
        h = handle(rec.get("job_id"), t.get("run_serial"))
        log = t.get("plan_log") if isinstance(t.get("plan_log"), dict) else {}
        f, line = log.get("file"), log.get("line")
        if not isinstance(f, str) or not is_int(line):
            raise Stopped(f"{h}: t12s33.plan_log")
        if Path(f).parent.resolve() != Path(plan_dir).resolve():
            raise Stopped(f"{h}: t12s33.plan_log.file (another folder)")
        r = files.get(Path(f).name)
        if r is None:
            raise Stopped(f"{h}: t12s33.plan_log.file (no such record)")
        if not 1 <= line <= r.n_lines:
            raise Stopped(f"{h}: t12s33.plan_log.line")
        x = r.at(line)
        if x is None or x.get("kind") != "before":
            raise Stopped(f"{h}: t12s33.plan_log.line (not a before line)")
        if x.get("run_id") != rec.get("run_id"):
            raise Stopped(f"{h}: run_id")
        if not is_int(x.get("serial")) or t.get("run_serial") != f"{x['serial']:03d}":
            raise Stopped(f"{h}: t12s33.run_serial")
        if (r.path.name, line) in out:
            raise Stopped(f"{h}: two ledgers name one before line")
        out[(r.path.name, line)] = rec
    return out


BEFORE_TYPES = (("serial", is_int), ("K", is_int), ("seed", is_int), ("slot", lambda v: isinstance(v, str)),
                ("purpose", lambda v: isinstance(v, str)), ("run_id", lambda v: isinstance(v, str)),
                ("test", lambda v: isinstance(v, str)), ("saves", lambda v: isinstance(v, list)),
                ("lr_mult", lambda v: v is None or isinstance(v, str)))


def make_runs(records, linked, places, check_inputs):
    """The runs of the before lines (sec. 2): counted (PL.counted), the after line compared, the classes of the unused
    ones (PL.classify), in the order of run_key."""
    identity = not check_inputs
    runs = []
    for label, rs in records.items():
        for ri, r in enumerate(rs):
            afters = {x.get("serial"): x for _, x in r.of("after")}
            for line, x in r.of("before"):
                h = handle(r.job, x.get("serial"))
                bad = [k for k, ok in BEFORE_TYPES if not ok(x.get(k))]
                if bad:
                    raise Stopped(f"{h}: the before line's {', '.join(bad)}")
                try:
                    pt = PL.point_of(x.get("point"))
                except PL.PlanError:
                    raise Stopped(f"{h}: the before line's point")
                if not check_inputs and (pt.method, pt.beta) not in PL.JOBS[label]:
                    raise Stopped(f"{h}: the point {pt.name} is not one of {label}")
                led = linked.get((r.path.name, line))
                run = dict(label=label, rec_index=ri, line=line, job=r.job, serial=x["serial"], handle=h, point=pt,
                           slot=x["slot"], purpose=x["purpose"], K=x["K"], seed=x["seed"], run_id=x["run_id"],
                           planned=x, ledger=led, after=afters.get(x["serial"]), counted=False, names=[], L=None,
                           L_text=None, classes=None, marks=[])
                runs.append(run)
                if led is None:
                    run["names"] = ["ledgerがない"]
                    continue
                wd = led.get("work_dir")
                if not isinstance(wd, str) or Path(places["runs"]).resolve() not in Path(wd).resolve().parents:
                    raise Stopped(f"{h}: work_dir (not under the folder of the runs)")
                ok, names = PL.counted(led, x, places["ledger"], identity=identity)
                run.update(counted=ok, names=list(names), L_text=led.get("final_val_loss_text"))
                if ok:
                    try:
                        run["L"] = float(led["final_val_loss_text"])
                    except (TypeError, ValueError):
                        raise Stopped(f"{h}: final_val_loss_text")
                    if not math.isfinite(run["L"]):
                        raise Stopped(f"{h}: final_val_loss_text")
                    if not check_inputs and pt.base_1x and x["slot"] in ("F", "S2", "S3") and x["K"] != PL.K_BASE_1X:
                        raise Stopped(f"{h}: K of a slot of 3-2")
                a = run["after"]
                if a is None:
                    run["marks"].append("afterの行がない")
                elif (a.get("outcome") == "counted") != ok and not (a.get("outcome") == "counted"
                                                                    and names == ["invalid"]):
                    raise Stopped(f"{h}: the record's after line and the analysis differ on counted (items: "
                                  f"{', '.join(names) or 'none'})")
                if not ok:
                    try:
                        run["classes"] = list(PL.classify(led, x, places["ledger"], identity).rows)
                    except Exception as e:  # noqa: BLE001 - recorded only
                        run["classes"] = f"not told ({type(e).__name__})"
                if led.get("invalid") is True:
                    run["marks"].append(f"区分A：{led.get('invalid_reason')}")
                if x.get("seed_shift") is True:
                    run["marks"].append("seedのずれ")
    return sorted(runs, key=run_key)


# ----------------------------------------------------------------------------- sec. 3: the states of a point

OVERFLOW_MARK = "K*のexpが溢れた（K*は+inf、下に溢れれば0。ln K*とse(ln K*)はexpなしで記録）"
FIELLER_MARK = "Fiellerの区間の端が溢れた"


def ln_kstar(fit, target=P.TARGET):
    """ln K* = (target - alpha) / beta, without exp; None if beta >= 0 (spec 14-8 sec. 3, revision 1)."""
    return (target - fit.alpha) / fit.beta if fit.beta < 0 else None


def safe_kstar(fit, target=P.TARGET):
    """(K*, ln K*, whether exp left the floats): +inf where math.exp overflows; 0.0 where it underflows."""
    ln = ln_kstar(fit, target)
    if ln is None:
        return None, None, False
    try:
        k = math.exp(ln)
    except OverflowError:
        return math.inf, ln, True
    return k, ln, k == 0.0


def safe_se(fit, ln, sigma):
    """se(ln K*) from ln K* (Fit.se_ln_kstar's formula without exp and log)."""
    return sigma / abs(fit.beta) * math.sqrt(1 / fit.n + (ln - fit.xbar) ** 2 / fit.sxx)


def safe_fieller(fit, sigma):
    """(the Fieller interval or None, whether an end left the floats): an end that overflows, or that underflows to
    0, is read as not bounded (revision 1)."""
    try:
        iv = fit.fieller(sigma=sigma)
    except OverflowError:
        return None, True
    if iv is not None and not (iv[0] > 0 and math.isfinite(iv[1])):
        return None, True
    return iv, False


def own_record(pts, fit):
    """fit_batch's record where it fails on exp (revision 1): the residuals from P.ols, no window fit, K* at 3.28,
    3.29 and 3.27 through safe_kstar, at sigma 0.0013 as fit_batch."""
    k, ln, _ = safe_kstar(fit)
    iv, over = safe_fieller(fit, P.SIGMA) if k is not None else (None, False)
    res = [p["L"] - fit.at(p["K"]) for p in pts]
    side = {}
    for t in SF.SIDE_TARGETS:
        if any(p["L"] > t for p in pts) and any(p["L"] <= t for p in pts):
            kt, lt, _ = safe_kstar(fit, t)
            side[str(t)] = dict(kstar=kt, se_ln_kstar=None if lt is None else safe_se(fit, lt, P.SIGMA), ln_kstar=lt)
    return dict(n=fit.n, alpha=fit.alpha, beta=fit.beta, kstar=k, kstar_low=iv[0] if iv else None,
                kstar_high=iv[1] if iv else None, se_ln_kstar=None if ln is None else safe_se(fit, ln, P.SIGMA),
                residuals=[dict(K=p["K"], run_id=p["run_id"], residual=r) for p, r in zip(pts, res)],
                resid_sigma=math.sqrt(sum(r * r for r in res) / (fit.n - 2)) if fit.n >= 3 else None,
                outliers=[p["run_id"] for p, r in zip(pts, res) if abs(r) > SF.OUTLIER * P.SIGMA],
                kstar_window=None, side=side, made_here="fit_batchのexpが溢れたので、この道具で作った")


def fit_point(pt, counted, sigma):
    """The state of a point from its counted runs, in decide's ways (revision 13 (4)), and its fit. Where math.exp
    leaves the floats (a beta < 0 very near 0) K* is +inf (0 below), ln K* and se(ln K*) are made without exp, a
    Fieller end that leaves them makes the point 未同定, and the states are told as before (spec 14-8 sec. 3,
    revision 1)."""
    pts = [dict(K=r["K"], L=r["L"], run_id=r["run_id"]) for r in counted]
    ks = sorted({p["K"] for p in pts})
    out = dict(n=len(pts), n_k=len(ks), side=None, state=None, alpha=None, beta=None, kstar=None, ln_kstar=None,
               low=None, high=None, se=None, kstar_extrapolated=None, record=None, fit=None, marks=[])
    if not pts:
        return out
    upper = [p for p in pts if p["L"] > P.TARGET]
    lower = [p for p in pts if p["L"] <= P.TARGET]
    kmax = PL.KMAX[pt.batch]
    if len(ks) >= 2:
        try:
            fit, rec = SF.fit_batch(pts)
        except (OverflowError, ValueError):  # math.exp overflows, or math.log(0) after it underflows
            fit = P.ols(pts)
            rec = own_record(pts, fit)
        k, ln, left = safe_kstar(fit)
        out.update(alpha=fit.alpha, beta=fit.beta, record=rec, fit=fit, ln_kstar=ln)
        if left:
            out["marks"].append(OVERFLOW_MARK)
    if len(ks) == 1:  # one K: the side by the mean (decide)
        above = sum(p["L"] for p in pts) / len(pts) > P.TARGET
        out.update(side=UPPER if above else LOWER, state=CENS_MAX if above and ks[0] == kmax else CENS)
    elif upper and lower:
        out["side"] = BOTH
        if fit.beta >= 0:
            out["state"] = UNFIT
        else:
            iv, over = safe_fieller(fit, sigma)
            if over:
                out["marks"].append(FIELLER_MARK)
            out.update(state=IDENT if iv else UNIDENT, kstar=k, se=safe_se(fit, ln, sigma) if left
                       else fit.se_ln_kstar(sigma=sigma), low=iv[0] if iv else None, high=iv[1] if iv else None)
    else:
        above = bool(upper)
        out.update(side=UPPER if above else LOWER, state=CENS_MAX if above and kmax in ks else CENS,
                   kstar_extrapolated=out["record"]["kstar"])  # recorded only
    return out


def last_point_end(pt, recs):
    """The point's last point_end: after its last before line if it has one (sec. 3), by (record, line)."""
    befores = [(ri, i) for ri, r in enumerate(recs) for i, x in r.of("before") if x.get("point") == pt.name]
    ends = [(ri, i, x) for ri, r in enumerate(recs) for i, x in r.of("point_end") if x.get("point") == pt.name]
    last_b = max(befores) if befores else None
    if last_b:
        ends = [e for e in ends if e[:2] > last_b]
    return (max(ends, key=lambda e: e[:2])[2] if ends else None), (recs[last_b[0]].at(last_b[1]) if last_b else None)


def zero_state(pt, runs_pt, recs, unstop, ledger_dir):
    """Sec. 3's table for a point without a counted run: (state, marks), the first row that holds."""
    if any(r["ledger"] is not None and r["names"] == ["invalid"] for r in runs_pt):
        return INVALID, []
    end, before = last_point_end(pt, recs)
    s = end.get("state") if end else None
    if s == "time":
        return TIME, []
    if s == "diverged_out":
        return DIVERGED, []
    if s == "check_pending":
        return CHECK, []
    if s in ("incomplete", "failed_wait"):
        return INCOMPLETE, []
    if s == "stopped_wait" and (before or {}).get("run_id") not in unstop:
        return STOPPED, []
    if not recs:
        return TIME, []
    last = recs[-1]
    job_end = last.of("job_end")
    reason = job_end[-1][1].get("reason") if job_end else None
    if reason in ("time", "cutoff", "usr1"):
        return TIME, []
    if reason == "group_stop":
        return (STOPPED if PL.group_stops(ledger_dir, pt.pair, unstop) else TIME), []
    if reason in ("job_stop", "config"):
        return INCOMPLETE, []
    if not job_end:
        return (TIME, []) if last.of("signal") else (INCOMPLETE, ["job_endの行がない"])
    return INCOMPLETE, [f"表にない組み合わせ：point_end {s or 'なし'}, job_end {reason}"]


def label_notes(pt, recs):
    """Sec. 3's notes of a point: its last point_end (why: the text, or state and rule), the label's group_stop lines
    and its last job_end's reason."""
    end, _ = last_point_end(pt, recs)
    pe = None
    if end is not None:
        w = end.get("why")
        pe = dict(state=end.get("state"),
                  why={k: w.get(k) for k in ("state", "rule")} if isinstance(w, dict) else w)
    stops = [dict(pair=x.get("pair"), runs=[dict(kind=s.get("kind"), run_id=s.get("run_id"))
                                            for s in x.get("runs") or [] if isinstance(s, dict)])
             for r in recs for _, x in r.of("group_stop")]
    job_end = recs[-1].of("job_end") if recs else []
    return dict(point_end=pe, group_stops=stops, job_end=job_end[-1][1].get("reason") if job_end else None)


# ----------------------------------------------------------------------------- sec. 4: the bootstrap

def refit(fit, ks, noise, sigma):
    """track3_sweep_fit.bootstrap's draws of one point: K* per draw (inf beyond floats, nan where beta >= 0), se(ln K*)
    and beta >= 0."""
    x = np.log(np.asarray(ks, dtype=float))
    y = np.asarray([fit.at(k) for k in ks]) + noise
    xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    beta = ((y - y.mean(axis=1, keepdims=True)) * (x - xbar)).sum(axis=1) / sxx
    alpha = y.mean(axis=1) - beta * xbar
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xs = np.where(beta < 0, (P.TARGET - alpha) / beta, np.nan)
        kst = np.exp(xs)
        ses = sigma / np.abs(beta) * np.sqrt(1 / len(ks) + (xs - xbar) ** 2 / sxx)
    return kst, ses, beta >= 0


def family(seed, sigma, n_boot, columns, states):
    """{Point: (K* per draw, nan where it has none; se; beta >= 0; K* as drawn)} of the identified points, from one draw
    x run matrix (sec. 4): a run uses the same noise for every quantity of the family."""
    noise = np.random.default_rng(seed).normal(0.0, sigma, size=(n_boot, len(columns)))
    col = {r["run_id"]: i for i, r in enumerate(columns)}
    out = {}
    for pt, st in states.items():
        if st["state"] != IDENT:
            continue
        runs = [r for r in columns if r["point"] == pt]
        kst, ses, nonneg = refit(st["fit"], [r["K"] for r in runs], noise[:, [col[r["run_id"]] for r in runs]], sigma)
        out[pt] = (np.where(np.isfinite(kst), kst, np.nan), ses, nonneg, kst)
    return out


def _at(v, q, upper):
    """np.percentile's linear value at q of the sorted v; where one of the two values it interpolates between is
    infinite, the outer one."""
    n = len(v)
    h = (n - 1) * q  # numpy's 'linear' virtual index (_QuantileMethods, _get_indexes)
    if h >= n - 1:
        return float(v[-1])
    i = int(math.floor(h))
    t = h - i
    a, b = float(v[i]), float(v[i + 1])
    if t == 0:
        return a
    if math.isfinite(a) and math.isfinite(b):
        d = b - a
        return a + d * t if t < 0.5 else b - d * (1 - t)  # numpy's _lerp
    return b if upper else a


def interval(values):
    """(2.5%, 97.5%) of the draws (sec. 4): np.percentile (linear) if every value is finite, else _at. None if there is
    no value."""
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) == 0:
        return None
    if np.all(np.isfinite(v)):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)
    return _at(v, 0.025, False), _at(v, 0.975, True)


def divide(a, b):
    """Revision 13 (7) on arrays of values >= 0 or +inf: (a / b, undefined), +inf / +inf and 0 / 0 counted as 1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    undefined = ((a == math.inf) & (b == math.inf)) | ((a == 0) & (b == 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(b == math.inf, 0.0, np.where(b == 0, math.inf, np.where(a == math.inf, math.inf, a / b)))
    return np.where(undefined, 1.0, q), undefined


def summary(values, ok, n_boot):
    """The interval of a quantity from the draws that have it, and the draws that failed (sec. 4)."""
    v = np.asarray(values, dtype=float)[np.asarray(ok, dtype=bool)]
    failed = n_boot - len(v)
    frac = failed / n_boot if n_boot else 0.0
    iv = interval(v)
    return dict(interval=None if iv is None else list(iv), n_ok=len(v), failed=failed, failed_fraction=frac,
                failed_mark=frac > FAIL_MAX)


def straddles(iv, line):
    """Sec. 4: low <= line <= high; no interval counts as straddling."""
    return iv is None or iv[0] <= line <= iv[1]


# ----------------------------------------------------------------------------- sec. 5: r(b) and the measured CBS

def pair_rows(method, beta, states, fam, n_boot):
    rows = []
    for b, b2 in PAIRS:
        p1, p2 = PL.Point(method, beta, b), PL.Point(method, beta, b2)
        s1, s2 = states[p1], states[p2]
        row = dict(pair=SF.r_name(b), b=b, method=method, beta=beta,
                   out=s1["state"] == IDENT and s2["state"] == IDENT, r=None, interval=None, reason=None)
        if not row["out"]:
            row["reason"] = ", ".join(f"{P.b_text(x)}x {s['state']}" for x, s in ((b, s1), (b2, s2))
                                      if s["state"] != IDENT)
        else:
            row["r"] = s2["kstar"] / s1["kstar"]
            k1, k2 = fam[p1][0], fam[p2][0]
            with np.errstate(invalid="ignore"):
                row.update(summary(k2 / k1, np.isfinite(k1) & np.isfinite(k2), n_boot))
        rows.append(row)
    return rows


def leading(rows):
    """The pairs from the smallest on while they are out."""
    out = []
    for x in rows:
        if not x["out"]:
            break
        out.append(x)
    return out


def cbs(rows):
    """The main result of the measured CBS (todo12.md 778-782, revision 13 (1) and (7); spec 14-8 sec. 5, revision 1):
    straddle holds the pairs whose interval spans 0.6, no_interval those with no interval; either makes 誤差の範囲で決ま
    らない (with 「（区間が作れない組がある）」 for the second), in case 3 too, where the case stays 3."""
    missing = [dict(pair=x["pair"], reason=x["reason"]) for x in rows if not x["out"]]
    run = leading(rows)

    def st(xs):
        return [x["pair"] for x in xs if x["interval"] is not None and straddles(x["interval"], R_LINE)]

    def noiv(xs):
        return [x["pair"] for x in xs if x["interval"] is None]

    def undetermined(ni):
        return "誤差の範囲で決まらない" + ("（区間が作れない組がある）" if ni else "")

    def listed(s, ni):
        return (f"。またいだ組：{', '.join(s)}" if s else "") + (f"。区間が作れない組：{', '.join(ni)}" if ni else "")

    if not rows[0]["out"]:
        ref = next((x["pair"] for x in rows if x["out"] and x["r"] > R_LINE), None)
        status = "決まらない（小さいバッチの組が欠けている）"
        text = status + "。欠けた組：" + ", ".join(f"{m['pair']}（{m['reason']}）" for m in missing) + (
            f"。参考：{ref}" if ref else "")
        return dict(case=1, status=status, pair=None, straddle=[], no_interval=[], missing=missing,
                    reference=[ref] if ref else [], text=text)
    first = next((i for i, x in enumerate(run) if x["r"] > R_LINE), None)
    if first is not None:
        s, ni, pair = st(run[:first + 1]), noiv(run[:first + 1]), run[first]["pair"]
        if s or ni:
            status = undetermined(ni)
            text = f"{status}。最初に超えた組：{pair}" + listed(s, ni)
        else:
            status, text = "決まる", pair
        return dict(case=2, status=status, pair=pair, straddle=s, no_interval=ni, missing=missing, reference=[],
                    text=text)
    s, ni = st(run), noiv(run)
    if len(run) < len(rows):
        last = run[-1]["pair"]
        ref = [x["pair"] for x in rows[len(run):] if x["out"] and x["r"] > R_LINE]
        lacking = f"決まらない（{last}より上の組が欠けている）"
        status = undetermined(ni) if ni else lacking
        text = ((f"{status}。" if ni else "") + f"{lacking}。{last}までの組は0.6以下"
                + (f"。区間が0.6をまたぐ組：{', '.join(s)}" if s else "")
                + (f"。区間が作れない組：{', '.join(ni)}" if ni else "") + (f"。参考：{', '.join(ref)}" if ref else ""))
        return dict(case=3, status=status, pair=None, lacking=lacking, below=f"{last}までの組は0.6以下", straddle=s,
                    no_interval=ni, missing=missing, reference=ref, text=text)
    if s or ni:
        status = undetermined(ni)
        text = f"{status}。4つの組はすべて0.6以下" + listed(s, ni)
    else:
        status = text = "測った範囲（4×まで）で0.6を超えない"
    return dict(case=4, status=status, pair=None, straddle=s, no_interval=ni, missing=[], reference=[], text=text)


def secondary(rows):
    """Sec. 5: the pairs whose whole interval is above 0.5."""
    return [x["pair"] for x in rows if x["out"] and x["interval"] is not None and x["interval"][0] > R_HALF]


def todo8_flags(rows, c):
    """Recorded only (spec 14-8 sec. 5): TODO8's flags, every pair out whose interval spans 0.6, and a sentence when
    they are not the pairs the main result looked at (revision 13 (1))."""
    flags = [x["pair"] for x in rows if x["out"] and x["interval"] is not None
             and x["interval"][0] <= R_LINE <= x["interval"][1]]
    if set(flags) == set(c["straddle"]):  # straddle: the pairs with an interval (revision 1)
        return flags, None
    return flags, (f"TODO8の形の印（すべての組）は{', '.join(flags) or 'なし'}がまたぐ。主の結果は場合{c['case']}の範囲"
                   "の組だけを見る（改定13の1）")


# ----------------------------------------------------------------------------- sec. 6: the comparisons

def state_of(iv, point, band, zero):
    """Sec. 6 (todo12.md 790): 区別できない (the interval holds 1, or 0 for a difference; also with no interval),
    区別できるが格子の偏りの範囲 (the point estimate in the band, both ends included), 区別できる (above or below)."""
    if iv is None:
        return "区別できない（区間なし）", None
    if iv[0] <= zero <= iv[1]:
        return "区別できない", None
    if band[0] <= point <= band[1]:
        return "区別できるが格子の偏りの範囲", None
    return "区別できる", "帯の上" if point > band[1] else "帯の下"


def effect(name, ratios):
    """todo12.md 791: the sentence of the effect, from the K* ratios of the tested batches only."""
    dirs = [x["direction"] for x in ratios if x["batch"] in TESTED and x["state"] == "区別できる"]
    up, down = dirs.count("帯の上"), dirs.count("帯の下")
    if (up >= 2 and down >= 1) or (down >= 2 and up >= 1):
        return "バッチによって向きが変わる"
    if up >= 2:
        return f"{name}の効果（帯の上）"
    if down >= 2:
        return f"{name}の効果（帯の下）"
    return None


def comparison(name, states, fam, cbs_of, n_boot):
    m1, m2, band_r, band_d, chance = COMPARISONS[name]
    beta = PL.BASE_BETA
    ratios, diffs = [], []
    for b in PL.BATCHES:
        p1, p2 = PL.Point(m1, beta, b), PL.Point(m2, beta, b)
        row = dict(batch=b, b=P.b_text(b), tested=b in TESTED)
        bad = [f"{p.name} {states[p]['state']}" for p in (p1, p2) if states[p]["state"] != IDENT]
        if bad:
            row.update(value=NA, reason=", ".join(bad), state=NA, direction=None)
        else:
            point = states[p2]["kstar"] / states[p1]["kstar"]
            k1, k2 = fam[p1][0], fam[p2][0]
            with np.errstate(invalid="ignore"):
                row.update(value=point, band=list(band_r), **summary(k2 / k1, np.isfinite(k1) & np.isfinite(k2),
                                                                     n_boot))
            row["state"], row["direction"] = state_of(row["interval"], point, band_r, 1.0)
        ratios.append(row)
    for b, b2 in PAIRS:
        pts = [PL.Point(m, beta, x) for m in (m1, m2) for x in (b, b2)]
        row = dict(pair=SF.r_name(b))
        bad = [f"{p.name} {states[p]['state']}" for p in pts if states[p]["state"] != IDENT]
        if bad:
            row.update(value=NA, reason=", ".join(bad), state=NA, direction=None)
        else:
            r1 = states[pts[1]]["kstar"] / states[pts[0]]["kstar"]
            r2 = states[pts[3]]["kstar"] / states[pts[2]]["kstar"]
            ks = [fam[p][0] for p in pts]
            ok = np.isfinite(ks[0]) & np.isfinite(ks[1]) & np.isfinite(ks[2]) & np.isfinite(ks[3])
            with np.errstate(invalid="ignore"):
                d = ks[3] / ks[2] - ks[1] / ks[0]
            r = (r1 + r2) / 2
            band = (r * band_d[0], r * band_d[1])
            row.update(value=r2 - r1, r_mean=r, band=list(band), **summary(d, ok, n_boot))
            row["state"], row["direction"] = state_of(row["interval"], r2 - r1, band, 0.0)
        diffs.append(row)
    return dict(name=name, ratio_of=f"{m2}÷{m1}", difference_of=f"{m2}−{m1}", ratio=ratios, r_difference=diffs,
                effect=effect(name, ratios), items=len(ratios) + len(diffs),
                items_compared=sum(1 for x in ratios + diffs if x["state"] != NA),
                multiple_comparison=f"差がなくても9項目のどれかが「区別できる」になる見込みは{chance}（todo12.md 799）",
                cbs={m: cbs_of[(m, beta)]["text"] for m in (m1, m2)})


def momentum(method, states, fam_c, rows_a, cbs_of, n_boot):
    out = dict(method=method, ratio={}, r={}, cbs={},
               note="区間が1を含む・含まないは記述で、判定ではない（todo12.md 798）")
    for beta in PL.BETAS:
        out["r"][beta] = [{k: x.get(k) for k in ("pair", "r", "interval", "reason")} for x in rows_a[(method, beta)]]
        out["cbs"][beta] = cbs_of[(method, beta)]["text"]
        if beta == PL.BASE_BETA:
            continue
        rows = []
        for b in PL.BATCHES:
            p0, p1 = PL.Point(method, PL.BASE_BETA, b), PL.Point(method, beta, b)
            row = dict(batch=b, b=P.b_text(b))
            bad = [f"{p.name} {states[p]['state']}" for p in (p0, p1) if states[p]["state"] != IDENT]
            if bad:
                row.update(value=NA, reason=", ".join(bad))
            else:
                k0, k1 = fam_c[p0][0], fam_c[p1][0]
                with np.errstate(invalid="ignore"):
                    row.update(value=states[p1]["kstar"] / states[p0]["kstar"],
                               **summary(k1 / k0, np.isfinite(k0) & np.isfinite(k1), n_boot))
                row["includes_1"] = None if row["interval"] is None else row["interval"][0] <= 1 <= row["interval"][1]
            rows.append(row)
        out["ratio"][beta] = rows
    return out


# ----------------------------------------------------------------------------- sec. 7: R14, B^, rho_meas, b_c

def b_hat(r14):
    """(1 - R14) / (R14 - 1/4); +inf at or below 1/4, 0 at or above 1 (todo12.md 805-808)."""
    r = np.asarray(r14, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r <= 0.25, math.inf, np.where(r >= 1, 0.0, (1 - r) / (r - 0.25)))


def interp_bc(i, r_prev, r_now):
    """Tokens where r = 0.6, linear in log2 b between the previous pair's b (= b / 2, r_prev <= 0.6) and the b of pair
    i (r_now > 0.6) (todo12.md 809)."""
    x0, x1 = math.log2(PAIRS[i - 1][0]), math.log2(PAIRS[i][0])
    return 2 ** (x0 + (R_LINE - r_prev) / (r_now - r_prev) * (x1 - x0))


def bc_draws(rows, fam_d, n_boot):
    """b_c per draw (sec. 7): through the pairs out from the smallest on, 0 if r(1/4) > 0.6, interpolated at the first
    pair above 0.6, +inf if the 4 pairs are out and none is above; nan (failed) if a needed r(b) is missing or the
    pairs out end before one is above."""
    run = leading(rows)
    rs = []
    for x in run:
        k1 = fam_d[PL.Point(x["method"], x["beta"], x["b"])][0]
        k2 = fam_d[PL.Point(x["method"], x["beta"], 2 * x["b"])][0]
        with np.errstate(invalid="ignore"):
            rs.append(k2 / k1)
    out = np.full(n_boot, np.nan)
    for d in range(n_boot):
        for i, r in enumerate(rs):
            v = float(r[d])
            if not math.isfinite(v):
                break
            if v > R_LINE:
                out[d] = 0.0 if i == 0 else interp_bc(i, float(rs[i - 1][d]), v)
                break
        else:
            if len(run) == len(rows):
                out[d] = math.inf
    return out


def sides_of(num, den, kind, beta):
    """Which side is 出ない or 範囲の外, and why (spec 14-8 sec. 7, revision 1)."""
    return "; ".join(f"{who}：{x.get('reason') or kind}"
                     for who, x in ((f"βの側（0.{beta}）", num), (f"基準のβの側（0.{PL.BASE_BETA}）", den))
                     if x.get("value") == kind)


def ratio_of(num, den, dn, dd, n_boot, beta):
    """rho_meas or the ratio of b_c (sec. 7): 出ない if either is, else 範囲の外 if either is, else the value, the
    side and its reason written for the first two; the interval from the draws where both are, an undefined draw
    counted as 1 (todo12.md 808-809)."""
    if NA in (num.get("value"), den.get("value")):
        return dict(value=NA, reason=sides_of(num, den, NA, beta))
    if OUT_OF_RANGE in (num.get("value"), den.get("value")):
        out = dict(value=OUT_OF_RANGE, reason=sides_of(num, den, OUT_OF_RANGE, beta))
    else:
        out = dict(value=num["value"] / den["value"])
    if dn is None or dd is None:
        return out
    (a, oka), (b, okb) = dn, dd
    ok = oka & okb
    q, undefined = divide(np.where(ok, a, 1.0), np.where(ok, b, 1.0))
    out.update(summary(q, ok, n_boot), undefined_counted_as_1=int(np.sum(undefined & ok)))
    out["includes_1"] = None if out["interval"] is None else out["interval"][0] <= 1 <= out["interval"][1]
    return out


def r14_rows(states, fam_d, rows_a, cbs_of, n_boot):
    """Per method and beta: R14, B^, b_c, and for beta 0.975 and 0.929 rho_meas and the ratio of b_c (todo12.md
    803-809; spec 14-8 sec. 7)."""
    out, draws = {}, {}
    for method in PL.METHODS:
        for beta in PL.BETAS:
            p1, p4 = PL.Point(method, beta, PL.X1), PL.Point(method, beta, X4)
            row = dict(method=method, beta=beta,
                       marks=["4×のLRがβから移した値"] if method in ("muon1", "muon2") and beta != PL.BASE_BETA else [])
            bad = [f"{p.name} {states[p]['state']}" for p in (p1, p4) if states[p]["state"] != IDENT]
            bh_draws = None
            if bad:
                why = ", ".join(bad)
                row.update(r14=dict(value=NA, reason=why), b_hat=dict(value=NA, reason=why))
            else:
                r14 = states[p4]["kstar"] / states[p1]["kstar"]
                k1, k4 = fam_d[p1][0], fam_d[p4][0]
                ok = np.isfinite(k1) & np.isfinite(k4)
                with np.errstate(invalid="ignore"):
                    rd = k4 / k1
                bh = b_hat(rd)
                inside = 0.25 < r14 < 1
                bpt = (1 - r14) / (r14 - 0.25) if inside else OUT_OF_RANGE
                row["r14"] = dict(value=r14, **summary(rd, ok, n_boot))
                row["b_hat"] = dict(value=bpt, tokens=bpt * PL.X1 if inside else OUT_OF_RANGE, unit_tokens=PL.X1,
                                    reason=None if inside else "R14の点推定が(1/4, 1)の外", **summary(bh, ok, n_boot))
                bh_draws = (bh, ok)
            c, rows = cbs_of[(method, beta)], rows_a[(method, beta)]
            bc, bc_d = dict(value=None, reason=None), None
            if c["case"] in (1, 3):
                bc.update(value=NA, reason=f"実測CBSの主の結果が場合{c['case']}（{c['status']}）")
            elif c["case"] == 2:
                i = [x["pair"] for x in rows].index(c["pair"])
                if i == 0:
                    bc.update(value=OUT_OF_RANGE, side="下", reason="r(1/4)の点推定が0.6を超える")
                else:
                    bc["value"] = interp_bc(i, rows[i - 1]["r"], rows[i]["r"])
            else:
                bc.update(value=OUT_OF_RANGE, side="上", reason="4つの組がすべて0.6以下")
            if bc["value"] != NA:
                d = bc_draws(rows, fam_d, n_boot)
                bc_d = (d, ~np.isnan(d))
                bc.update(summary(d, bc_d[1], n_boot))
            row["b_c"] = bc
            out[(method, beta)], draws[(method, beta)] = row, (bh_draws, bc_d)
    for method in PL.METHODS:
        base, (bh0, bc0) = out[(method, PL.BASE_BETA)], draws[(method, PL.BASE_BETA)]
        for beta in PL.BETAS[1:]:
            row, (bh1, bc1) = out[(method, beta)], draws[(method, beta)]
            row["rho_meas"] = ratio_of(row["b_hat"], base["b_hat"], bh1, bh0, n_boot, beta)
            row["b_c_ratio"] = ratio_of(row["b_c"], base["b_c"], bc1, bc0, n_boot, beta)
    for row in out.values():
        for k in ("r14", "b_hat", "b_c", "rho_meas", "b_c_ratio"):
            q = row.get(k)
            v, iv = (q or {}).get("value"), (q or {}).get("interval")
            if isinstance(v, float) and iv is not None and not iv[0] <= v <= iv[1]:
                q["mark"] = "点推定が区間の外"
    return out


# ----------------------------------------------------------------------------- sec. 8: 3-2 and sigma

def s32(runs):
    """Per method the counted runs of slots F, S2 and S3 at the base beta's 1x (revision 13 (5)), and the two
    comparisons, |difference| / sqrt(1/n1 + 1/n2) >= 0.004."""
    per = {}
    for m in PL.METHODS:
        rs = [r for r in runs if r["counted"] and r["point"] == PL.Point(m, PL.BASE_BETA, PL.X1)
              and r["slot"] in ("F", "S2", "S3")]
        Ls = [r["L"] for r in rs]
        n = len(Ls)
        mean = sum(Ls) / n if n else None
        per[m] = dict(n=n, mean=mean if n else NA, sd=math.sqrt(sum((x - mean) ** 2 for x in Ls) / (n - 1))
                      if n >= 2 else None, L=[r["L_text"] for r in rs], handles=[r["handle"] for r in rs],
                      marks=[] if n == 3 else [f"nが3でない（{n}）"])
    comps = {}
    for name, (m1, m2, *_) in COMPARISONS.items():
        a, b = per[m1], per[m2]
        if not a["n"] or not b["n"]:
            comps[name] = dict(value=NA, reason=", ".join(f"{m}のnが0" for m in (m1, m2) if not per[m]["n"]))
            continue
        stat = abs(b["mean"] - a["mean"]) / math.sqrt(1 / a["n"] + 1 / b["n"])
        comps[name] = dict(value=stat, difference=b["mean"] - a["mean"], difference_of=f"{m2}−{m1}",
                           verdict="区別できる" if stat >= LIMIT else "区別できない",
                           marks=[] if a["n"] == b["n"] == 3 else ["nが3でない手法がある（式は√(1/n₁＋1/n₂)）"])
    return dict(methods=per, comparisons=comps)


def chi2_point(p, dof):
    """x with track3_sweep_fit.chi2_sf(x, dof) = p, by bisection."""
    lo, hi = 0.0, max(1.0, float(dof))
    while SF.chi2_sf(hi, dof) > p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if SF.chi2_sf(mid, dof) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sigma_hat(runs, states):
    """Revision 13 (6): the deviations of 3-2 from each method's mean and the residuals of the points with two or more
    K and three or more counted runs (any state; the base beta's 1x left out)."""
    ss, dof, parts = 0.0, 0, []
    for m in PL.METHODS:
        Ls = [r["L"] for r in runs if r["counted"] and r["point"] == PL.Point(m, PL.BASE_BETA, PL.X1)
              and r["slot"] in ("F", "S2", "S3")]
        if Ls:
            mean = sum(Ls) / len(Ls)
            ss += sum((x - mean) ** 2 for x in Ls)
            dof += len(Ls) - 1
    for pt, st in states.items():
        if pt.base_1x or st["n_k"] < 2 or st["n"] < 3:
            continue
        ss += sum(e["residual"] ** 2 for e in st["record"]["residuals"])
        dof += st["n"] - 2
        parts.append(pt.name)
    if dof == 0:
        return dict(value=NA, reason="自由度が0", dof=0, points=parts)
    lo, hi = chi2_point(0.975, dof), chi2_point(0.025, dof)
    return dict(value=math.sqrt(ss / dof), dof=dof, sum_of_squares=ss, chi2_0_025=lo, chi2_0_975=hi,
                interval=[math.sqrt(ss / hi), math.sqrt(ss / lo)], points=parts)


# ----------------------------------------------------------------------------- the analysis at one sigma

R_FIELDS = ("pair", "out", "r", "interval", "n_ok", "failed", "failed_fraction", "failed_mark", "reason")
CONDITIONS = tuple((m, b) for m in PL.METHODS for b in PL.BETAS)


def analyse(runs, points, zero, sigma, n_boot, check_inputs):
    """Sec. 3 to 7 at sigma: the states, the families, r(b), the CBS, the secondary and S6 of each condition, the
    comparisons, the momentum and R14."""
    states = {}
    for pt in points:
        st = fit_point(pt, [r for r in runs if r["counted"] and r["point"] == pt], sigma)
        if not st["n"]:
            st["state"] = zero[pt][0]
        states[pt] = st
    if check_inputs:
        return dict(states=states)
    columns = [r for r in runs if r["counted"]]
    fams = {f: family(seed, sigma, n_boot, columns, states) for f, seed in SEEDS.items()}
    rows_a = {(m, b): pair_rows(m, b, states, fams["A"], n_boot) for m in PL.METHODS for b in PL.BETAS}
    cbs_of = {k: cbs(v) for k, v in rows_a.items()}
    conditions = {k: dict(method=k[0], beta=k[1], r=[{f: x.get(f) for f in R_FIELDS} for x in rows_a[k]],
                          cbs=cbs_of[k], secondary=secondary(rows_a[k]),
                          s6=s6_rows(k[0], k[1], rows_a[k], states, runs)) for k in CONDITIONS}
    return dict(states=states, fams=fams, rows_a=rows_a, cbs=cbs_of, conditions=conditions, columns=len(columns),
                comparisons={n: comparison(n, states, fams["B"], cbs_of, n_boot) for n in COMPARISONS},
                momentum={m: momentum(m, states, fams["C"], rows_a, cbs_of, n_boot) for m in PL.METHODS},
                r14=r14_rows(states, fams["D"], rows_a, cbs_of, n_boot))


def point_table(st):
    return {k: st[v] for k, v in (("state", "state"), ("side", "side"), ("kstar", "kstar"), ("kstar_low", "low"),
                                  ("kstar_high", "high"), ("se_ln_kstar", "se"))}


def kind_of(q):
    """出ない, 範囲の外 (with its side for b_c) or a value."""
    v = q.get("value")
    if v == NA:
        return NA
    if v == OUT_OF_RANGE:
        return OUT_OF_RANGE + (f"（{q['side']}）" if q.get("side") else "")
    return "値"


def differences(main, other):
    """Sec. 8 (revision 1): where the table at sigma^ says something else than the main one: a point's state; a
    condition's case, status and pair of the CBS, its secondary and S6 pairs; a comparison's state and the sentence of
    the effect; 出ない and 範囲の外 of R14, B^, rho_meas, b_c and the ratio of b_c, and whether the intervals of rho_meas
    and of the ratio of b_c hold 1. Values and intervals are listed in the tables, not marked (with another sigma they
    always differ)."""
    out = []
    for pt, st in main["states"].items():
        if other["states"][pt]["state"] != st["state"]:
            out.append(dict(what="点の状態", where=pt.name, main=st["state"], sigma_hat=other["states"][pt]["state"]))
    for key, c in main["conditions"].items():
        o, where = other["conditions"][key], f"{key[0]}_{key[1]}"
        a = {k: c["cbs"][k] for k in ("case", "status", "pair")}
        b = {k: o["cbs"][k] for k in ("case", "status", "pair")}
        if a != b:
            out.append(dict(what="実測CBSの場合・状態・組", where=where, main=a, sigma_hat=b))
        if c["secondary"] != o["secondary"]:
            out.append(dict(what="副の組", where=where, main=c["secondary"], sigma_hat=o["secondary"]))
        s6a, s6b = [x["pair"] for x in c["s6"]], [x["pair"] for x in o["s6"]]
        if s6a != s6b:
            out.append(dict(what="S6の組", where=where, main=s6a, sigma_hat=s6b))
    for name, c in main["comparisons"].items():
        o = other["comparisons"][name]
        for part, item in (("ratio", "b"), ("r_difference", "pair")):
            for x, y in zip(c[part], o[part]):
                if (x["state"], x.get("direction")) != (y["state"], y.get("direction")):
                    out.append(dict(what="比べ方の状態", where=f"{name} {x[item]}",
                                    main=[x["state"], x.get("direction")], sigma_hat=[y["state"], y.get("direction")]))
        if c["effect"] != o["effect"]:
            out.append(dict(what="効果の文", where=name, main=c["effect"], sigma_hat=o["effect"]))
    for key, row in main["r14"].items():
        o, where = other["r14"][key], f"{key[0]}_{key[1]}"
        for q in ("r14", "b_hat", "rho_meas", "b_c", "b_c_ratio"):
            if q not in row:
                continue
            if kind_of(row[q]) != kind_of(o[q]):
                out.append(dict(what=f"{q}の「出ない」「範囲の外」", where=where, main=kind_of(row[q]),
                                sigma_hat=kind_of(o[q])))
            if q in ("rho_meas", "b_c_ratio") and row[q].get("includes_1") != o[q].get("includes_1"):
                out.append(dict(what=f"{q}の区間が1を含むか", where=where, main=row[q].get("includes_1"),
                                sigma_hat=o[q].get("includes_1")))
    return out


# ----------------------------------------------------------------------------- sec. 9: what is recorded only

def border(method, beta, states, fam_a, n_boot):
    """Bcrit and B* of the condition (recorded only; track3_sweep_fit's border_fit and border_values), their interval
    from family A, with TODO3's failures."""
    ident = [b for b in PL.BATCHES if states[PL.Point(method, beta, b)]["state"] == IDENT]
    if len(ident) < 2:
        return dict(value=NA, reason=f"同定のバッチが{len(ident)}つ")
    pts = [PL.Point(method, beta, b) for b in ident]
    out = dict(batches=ident)
    got = SF.border_fit(ident, [states[p]["kstar"] for p in pts], [states[p]["se"] for p in pts])
    if got is None:
        out["fit"] = "収束しない"
    else:
        out.update(a_steps=got[0], c_tokens_steps=got[1], chi2=got[2])
        if got[0] != 0:
            out["bcrit_tokens"], out["bstar_tokens"] = SF.border_values(got[0], got[1])
    fails = dict(beta_nonneg=0, kstar_not_finite=0, fit_failed=0, a_nonpos=0, c_nonpos=0)
    bc, bs = [], []
    for i in range(n_boot):
        if any(fam_a[p][2][i] for p in pts):
            fails["beta_nonneg"] += 1
            continue
        if any(not math.isfinite(fam_a[p][3][i]) for p in pts):
            fails["kstar_not_finite"] += 1
            continue
        g = SF.border_fit(ident, [float(fam_a[p][3][i]) for p in pts], [float(fam_a[p][1][i]) for p in pts])
        if g is None:
            fails["fit_failed"] += 1
            continue
        if g[0] <= 0 or g[1] <= 0:
            fails["a_nonpos" if g[0] <= 0 else "c_nonpos"] += 1
            continue
        x, y = SF.border_values(g[0], g[1])
        bc.append(x)
        bs.append(y)
    out.update(failures=fails, n_ok=len(bc), failed_fraction=(n_boot - len(bc)) / n_boot,
               bcrit_interval=interval(bc), bstar_interval=interval(bs))
    return out


def khat(select):
    """K^*/K = exp((3.28 - L) / beta_1) of 3-1's chosen points (todo12.md 786, revision 13 (8)), outside [0.77, 1.3]
    marked, and where case C's came from."""
    out = []
    for c in select.get("conditions") or []:
        dl = c.get("downstream_loss") or {}
        row = dict(condition=c.get("condition"), method=c.get("method"), beta=c.get("beta"), batch=c.get("batch"),
                   K=c.get("K"), L_text=dl.get("value"))
        if not isinstance(dl.get("value"), str) or not is_int(c.get("K")):
            row["value"] = NA
        else:
            try:
                v = math.exp((P.TARGET - float(dl["value"])) / P.BETA1_TODO8)
            except OverflowError:  # revision 1: as K* in sec. 3
                v = math.inf
            row.update(value=v, outside=not KHAT_RANGE[0] <= v <= KHAT_RANGE[1])
        if c.get("case_c"):
            row["source"] = dict(cluster=dl.get("cluster"), job_id=dl.get("job_id"))
        out.append(row)
    return out


def dang(runs, states, s32_out):
    """todo12.md 801 (recorded only), the base beta's MuonW and MuonH: at 1x the counted run of slot F, |difference| /
    sqrt(2) and whether it is below 0.004, and the mean of 3-2 (its difference only); at every batch the line at Dang
    et al.'s K. Marks: a seed other than 1, two or more counted runs of slot F (the earliest in the records is used);
    a note on a row whose ref_steps is not Dang et al.'s (MuonH's 1/2x, revision 1)."""
    rows = []
    for method, table in (("muonw", HP.TABLE_W), ("muonh", HP.TABLE_H)):
        for b in PL.BATCHES:
            row = table.get(("dang", b))
            pt = PL.Point(method, PL.BASE_BETA, b)
            x = dict(point=pt.name, dang_steps=row.ref_steps if row else "表にない",
                     dang_val_loss=row.ref_val_loss if row and row.ref_val_loss is not None else "表にない")
            if row is not None and row.ref_val_loss is None:
                x["note"] = "このバッチのref_stepsはDangらの表の値でなく計画の値"
            if b == PL.X1:
                f = sorted((r for r in runs if r["counted"] and r["point"] == pt and r["slot"] == "F"),
                           key=lambda r: (r["rec_index"], r["line"]))
                if f:
                    r = f[0]
                    x["first"] = dict(handle=r["handle"], L_text=r["L_text"], seed=r["seed"],
                                      marks=([] if r["seed"] == 1 else ["seedが1でない"])
                                      + ([f"枠Fの数えるrunが{len(f)}本ある（記録で最も早いものを使う）"] if len(f) >= 2
                                         else []))
                    if isinstance(x["dang_val_loss"], float):
                        d = r["L"] - x["dang_val_loss"]
                        x["first"].update(difference=d, abs_over_sqrt2=abs(d) / math.sqrt(2),
                                          below_0_004=abs(d) / math.sqrt(2) < LIMIT)
                m = s32_out["methods"][method]
                x["s32_mean"], x["s32_n"] = m["mean"], m["n"]
                if m["n"] and isinstance(x["dang_val_loss"], float):
                    x["s32_mean_difference"] = m["mean"] - x["dang_val_loss"]
            if states[pt]["fit"] is not None and row is not None:
                x["line_at_dang_steps"] = states[pt]["fit"].at(row.ref_steps)
            rows.append(x)
    return dict(rows=rows, note="3-3のLは`final_val_loss_text`（5桁）。TODO3・TODO8の照合は`final_val_loss_full`")


def s6_rows(method, beta, rows, states, runs):
    """todo8.md 76 for the pairs whose whole interval is below 0.5: (1) K* / Dang et al.'s length and (4) the widths;
    (2) and (3) are a person's, after the values are open."""
    out = []
    table = HP.TABLE_W if CL_PAIR[method] == "w" else HP.TABLE_H
    for x in rows:
        if not x["out"] or x["interval"] is None or not x["interval"][1] < R_HALF:
            continue
        sides = []
        for b in (x["b"], 2 * x["b"]):
            pt, row = PL.Point(method, beta, b), table.get(("dang", b))
            st = states[pt]
            sides.append(dict(point=pt.name, dang_steps=row.ref_steps if row else "表にない",
                              kstar_over_dang_steps=st["kstar"] / row.ref_steps if row else "表にない",
                              note=None if row is None or row.ref_val_loss is not None
                              else "このバッチの長さはDangらの表の値でない（計画の値）",
                              kstar_interval_width=st["high"] - st["low"],
                              handles=[r["handle"] for r in runs if r["counted"] and r["point"] == pt]))
        out.append(dict(pair=x["pair"], r=x["r"], interval=x["interval"],
                        r_interval_width=x["interval"][1] - x["interval"][0], batches=sides,
                        by_a_person="(2)・(3)は値を開いた後に人が確かめる（上のrunの取っ手）"))
    return out


CL_PAIR = {"muonw": "w", "muon1": "w", "muonh": "h", "muon2": "h"}


def q2_condition(key, t, point_marks):
    """One condition of t12s33_q2_input.json (todo12.md revision 13 (9); spec 14-8 sec. 10, revision 1): the main
    result of the measured CBS with the tokens of its pair, R14, B^, b_c, rho_meas and the ratio of b_c, and the state
    and every mark of the 1x and 4x points."""
    c = t["cbs"][key]
    b = next((x["b"] for x in t["rows_a"][key] if x["pair"] == c["pair"]), None)
    row = t["r14"][key]
    return dict(method=key[0], beta=key[1],
                cbs=dict({q: c[q] for q in ("case", "status", "pair", "straddle", "no_interval", "missing", "text")},
                         pair_tokens=None if b is None else [b, 2 * b]),
                marks=row["marks"], **{q: row[q] for q in ("r14", "b_hat", "b_c", "rho_meas", "b_c_ratio") if q in row},
                points={pt.name: dict(state=t["states"][pt]["state"], marks=point_marks.get(pt, []))
                        for pt in (PL.Point(key[0], key[1], PL.X1), PL.Point(key[0], key[1], X4))})


# ----------------------------------------------------------------------------- the whole (sec. 1 to 10)

def run(out_dir, places=None, now=None, queue=None, check_inputs=False, substituted=True, repo=REPO, git_show=None,
        n_boot=N_BOOT):
    """The lines to print. now and queue are the clock and squeue's output, which main() reads once each;
    substituted is True unless main() calls it."""
    refuse(places, now, queue, check_inputs, substituted)
    check_out_dir(out_dir, repo)
    head = head_of(repo)
    labels = ("check",) if check_inputs else tuple(PL.JOBS)
    marks_bytes, marks = read_marks(repo)
    raw, table, select = frozen_inputs(git_show or git_show_of(repo))
    plan_dir, ledger_dir = Path(places["plan"]), Path(places["ledger"])
    records = read_records(plan_dir, labels)
    try:
        unstop = PL.read_unstop(plan_dir / "unstop.jsonl")
    except (ValueError, KeyError, TypeError) as e:
        raise Stopped(f"unstop.jsonl cannot be read ({type(e).__name__})")
    try:
        ledgers = PL.ledgers(ledger_dir) if ledger_dir.is_dir() else []
    except ValueError as e:
        raise Stopped(f"a ledger is not JSON ({type(e).__name__})")
    linked = link(ledgers, records, plan_dir)
    runs = make_runs(records, linked, places, check_inputs)
    points = ordered({r["point"] for r in runs}) if check_inputs else ordered(all_points())
    label = {pt: "check" if check_inputs else label_of(pt) for pt in points}

    # the marks of the points (sec. 2 and 9)
    sha_sel, sha_lr = PL.sha256_bytes(raw["select"]), PL.sha256_bytes(raw["lr_table"])
    point_marks = {pt: [] for pt in points}

    def mark(pt, text):
        if pt in point_marks and text not in point_marks[pt]:
            point_marks[pt].append(text)

    kinds, unknown = {}, {}
    for lab, rs in records.items():
        mine = [pt for pt in points if label[pt] == lab]
        for r in rs:
            for _, x in r.lines:
                if x is not None:
                    k = str(x.get("kind"))
                    kinds[k] = kinds.get(k, 0) + 1
                    if x.get("kind") not in KINDS:
                        unknown[k] = unknown.get(k, 0) + 1
            if r.unreadable:
                kinds[NOT_JSON] = kinds.get(NOT_JSON, 0) + r.unreadable
                for pt in mine:
                    mark(pt, f"記録の最後の行が読めない（job {r.job}）")
            for _, x in r.of("job_start"):
                s = x.get("sha256") if isinstance(x.get("sha256"), dict) else {}
                km = x.get("k_max") if isinstance(x.get("k_max"), dict) else {}
                for pt in mine:
                    if s.get("select") != sha_sel or s.get("lr_table") != sha_lr:
                        mark(pt, f"LRの表の版が違う（job {r.job}のjob_start）")
                    if km.get(str(pt.batch)) != PL.KMAX[pt.batch]:
                        mark(pt, f"K_maxが違う（job {r.job}のjob_start）")
            for _, x in r.of("skip"):
                if x.get("point") in {pt.name for pt in mine}:
                    mark(PL.point_of(x["point"]), f"始めなかった枠：{x.get('slot')}（{x.get('why')}）")
    for r in runs:
        led = r["ledger"]
        if led is not None and (led.get("t12s33") or {}).get("lr_table_sha256") != sha_lr:
            r["marks"].append("LRの表の版が違う")
        for m in r["marks"]:
            mark(r["point"], f"{r['handle']} {m}")
    for m in marks:
        for name in m["points"]:
            mark(PL.point_of(name), f"{m['kind']}：{m['text']}（{m['source']}）")

    zero = {}
    for pt in points:
        runs_pt = [r for r in runs if r["point"] == pt]
        zero[pt] = (None, []) if any(r["counted"] for r in runs_pt) else zero_state(pt, runs_pt, records[label[pt]],
                                                                                  unstop, ledger_dir)
    notes = {pt: label_notes(pt, records[label[pt]]) for pt in points}
    main_t = analyse(runs, points, zero, P.SIGMA, n_boot, check_inputs)
    for pt in points:
        st, row, pe = main_t["states"][pt], table[pt], notes[pt]["point_end"]
        for m in zero[pt][1] + st["marks"]:
            mark(pt, m)
        if row.get("case_c"):
            mark(pt, "案Cの注記（Anvilで広げた）")
        if row.get("check_status") == "waiting":
            mark(pt, "確かめ未了（LRの表のcheck_status）")
        if st["n"] and pe and pe["state"] in P.FINAL + ("cannot_plan",):
            same = DECIDE_SAME.get(pe["state"])
            if same is None or same[0] != st["state"] or (same[1] and same[1] != st["side"]):
                why = "driverの最後の状態ではない" if pe["state"] == "cannot_plan" else "driverのdecideは3-2の枠を入れない"
                mark(pt, f"driverのdecideの状態 {pe['state']} が主の状態と違う（{why}）")

    sha = {f"git show {FROZEN_COMMIT}:{PL.SELECT_COPY}": sha_sel, f"git show {FROZEN_COMMIT}:{PL.LR_TABLE}": sha_lr,
           MARKS: PL.sha256_bytes(marks_bytes)}
    for rs in records.values():
        for r in rs:
            sha[str(r.path)] = PL.sha256_bytes(r.data)
    if (plan_dir / "unstop.jsonl").exists():
        sha[str(plan_dir / "unstop.jsonl")] = PL.sha256_bytes((plan_dir / "unstop.jsonl").read_bytes())
    for led in ledgers:
        p = ledger_dir / f"{led['run_id']}.json"
        sha[str(p)] = PL.sha256_bytes(p.read_bytes())
    result = dict(tool="scripts/track3_cmp_t12s33_fit.py", spec="14-8", mode="check inputs" if check_inputs
                  else "production", generated_at=now.isoformat() if now else None, head=head,
                  frozen_commit=FROZEN_COMMIT, places={k: str(v) for k, v in places.items()}, cluster="anvil（すべて）",
                  sigma=P.SIGMA, target=P.TARGET, n_boot=n_boot, record_kinds=kinds, unknown_kinds=unknown,
                  inputs_sha256=sha)

    kstar_rows, point_out = [], []
    for pt in points:
        st, nt, row = main_t["states"][pt], notes[pt], table[pt]
        rec = st["record"] or {}
        side = rec.get("side") or {}
        x = dict(point=pt.name, method=pt.method, beta=pt.beta, batch=pt.batch, label=label[pt], state=st["state"],
                 side=st["side"], n=st["n"], n_k=st["n_k"], alpha=st["alpha"], beta_hat=st["beta"],
                 kstar=st["kstar"], ln_kstar=st["ln_kstar"], kstar_low=st["low"], kstar_high=st["high"],
                 se_ln_kstar=st["se"],
                 kstar_extrapolated=st["kstar_extrapolated"], resid_sigma=rec.get("resid_sigma"),
                 outliers=rec.get("outliers"), kstar_window=rec.get("kstar_window"),
                 kstar_3p29=side.get("3.29", {}).get("kstar"), kstar_3p27=side.get("3.27", {}).get("kstar"),
                 lr_how=f"{row.get('how')}（{HOW.get(row.get('how'), '?')}）", lr_sources=row.get("sources"),
                 case_c=row.get("case_c"), check_status=row.get("check_status"), last_point_end=nt["point_end"],
                 job_end=nt["job_end"], marks=point_marks[pt])
        kstar_rows.append(x)
        point_out.append(dict(x, group_stops=nt["group_stops"], residuals=rec.get("residuals"), side_targets=side,
                              runs=[r["handle"] for r in runs if r["point"] == pt and r["counted"]]))
    result["points"] = point_out
    result["unused_runs"] = [dict(handle=r["handle"], run_id=r["run_id"], point=r["point"].name, slot=r["slot"],
                                  purpose=r["purpose"], classes=r["classes"], counted_fails=r["names"],
                                  after_outcome=(r["after"] or {}).get("outcome")) for r in runs if not r["counted"]]
    result["marks_list"] = marks

    conds = [(m, b) for m in PL.METHODS for b in PL.BETAS]
    if check_inputs:
        for key in ("conditions", "comparisons", "momentum", "r14", "s32", "sigma", "sigma_hat_tables", "khat",
                    "dang", "bootstrap"):
            result[key] = dict(value=NA, reason="check inputs")
        lines = ["check inputs"] + [f"{m} β0.{b}: {NA}（check inputs）" for m, b in conds]
        q2 = dict(value=NA, reason="check inputs")
    else:
        result["conditions"] = []
        for key in conds:
            flags, sentence = todo8_flags(main_t["rows_a"][key], main_t["cbs"][key])
            result["conditions"].append(dict(
                main_t["conditions"][key], todo8_flags=flags, todo8_sentence=sentence,
                border=border(key[0], key[1], main_t["states"], main_t["fams"]["A"], n_boot)))
        result["comparisons"] = main_t["comparisons"]
        result["momentum"] = main_t["momentum"]
        result["r14"] = list(main_t["r14"].values())
        s32_out = s32(runs)
        result["s32"] = s32_out
        sig = sigma_hat(runs, main_t["states"])
        result["sigma"] = sig
        result["sigma_hat_tables"] = None
        if sig["value"] != NA and sig["interval"][0] > P.SIGMA:
            other = analyse(runs, points, zero, sig["value"], n_boot, False)
            result["sigma_hat_tables"] = dict(
                sigma=sig["value"], differences=differences(main_t, other),
                points={pt.name: point_table(other["states"][pt]) for pt in points},
                conditions=[other["conditions"][k] for k in conds], comparisons=other["comparisons"],
                momentum=other["momentum"], r14=list(other["r14"].values()))
        result["khat"] = khat(select)
        result["dang"] = dang(runs, main_t["states"], s32_out)
        result["bootstrap"] = {f: dict(
            seed=SEEDS[f], n=n_boot, n_columns=main_t["columns"],
            columns=[r["run_id"] for r in runs if r["counted"]],
            draws_without_kstar={pt.name: int(np.sum(np.isnan(v[0]))) for pt, v in main_t["fams"][f].items()},
            failures="each quantity's failed and failed_fraction") for f in SEEDS}
        lines = [f"{m} β0.{b}: {main_t['cbs'][(m, b)]['text']}" for m, b in conds]
        q2 = dict(spec="14-8 sec. 10, todo12.md revision 13 (9)", tool="scripts/track3_cmp_t12s33_fit.py",
                  head=head, conditions=[q2_condition(k, main_t, point_marks) for k in conds])

    run_rows = [dict(handle=r["handle"], label=r["label"], job_id=r["job"], serial=r["serial"], run_id=r["run_id"],
                     point=r["point"].name, slot=r["slot"], purpose=r["purpose"], K=r["K"], seed=r["seed"],
                     L=r["L_text"], counted=r["counted"], unused_reason="" if r["counted"] else ", ".join(r["names"]),
                     after_outcome=(r["after"] or {}).get("outcome"), classes=r["classes"], marks=r["marks"])
                for r in runs]
    return write(Path(out_dir), run_rows, kstar_rows, result, q2, lines)


RUN_COLS = ("handle", "label", "job_id", "serial", "run_id", "point", "slot", "purpose", "K", "seed", "L", "counted",
            "unused_reason", "after_outcome", "classes", "marks")
KSTAR_COLS = ("point", "method", "beta", "batch", "label", "state", "side", "n", "n_k", "alpha", "beta_hat", "kstar",
              "ln_kstar", "kstar_low", "kstar_high", "se_ln_kstar", "kstar_extrapolated", "resid_sigma", "outliers",
              "kstar_window", "kstar_3p29", "kstar_3p27", "lr_how", "lr_sources", "case_c", "check_status",
              "last_point_end", "job_end", "marks")


def write(out, run_rows, kstar_rows, result, q2, lines):
    """The four files of sec. 10 (never over a file), and the lines with their SHA-256."""
    data = {}
    for name, cols, rows in (("t12s33_runs.csv", RUN_COLS, run_rows), ("t12s33_kstar.csv", KSTAR_COLS, kstar_rows)):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: cell(r.get(k)) for k in cols})
        data[name] = buf.getvalue().encode()
    for name, obj in (("t12s33_result.json", result), ("t12s33_q2_input.json", q2)):
        data[name] = (json.dumps(clean(obj), indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    for name in OUT_FILES:
        with open(out / name, "xb") as f:
            f.write(data[name])
    return lines + [f"{name} {PL.sha256_bytes(data[name])}" for name in OUT_FILES]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-inputs", action="store_true")
    args = ap.parse_args(argv)
    now = utc_now()
    queue = None if args.check_inputs else squeue_text()
    project = os.environ.get("PROJECT")
    places = places_of(project, "check" if args.check_inputs else "job") if project else None
    try:
        lines = run(Path(args.out_dir), places=places, now=now, queue=queue, check_inputs=args.check_inputs,
                    substituted=False)
    except Refused as e:
        print(f"{LINE} refused: {e}", file=sys.stderr)
        return 2
    except Stopped as e:
        print(f"{LINE} stopped: {e}", file=sys.stderr)
        return 2
    except (LedgerError, PL.PlanError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"{LINE} error: {type(e).__name__}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
