"""exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3", spec 14-6 sec. 8): the plan of the six Anvil jobs:
the points and their order, the lr table, the first K and the next K (scripts/track3_sweep_plan.py's rules, imported,
not copied), the seeds, the saves, the runs counted, the time rule and the stops of a pair. numpy and the standard
library (no torch). The driver, the tool and the analysis read it; the frozen ledger's functions are called inside
track3_cmp_ledger_t12s33.patched() only.

    python scripts/track3_cmp_t12s33_plan.py frozen-check [--first <commit> | --no-first]

frozen-check (spec 14-6 sec. 5, 11 and 23): the 27 files of revision 7 (7) against c3e6025, the 4 frozen files of
stage 3-1 against 53afcca, and the files of sec. 0: --first <commit> compares them with that commit, --no-first says
there is no submission yet, and with neither they are compared with each submit_commit of the run ledgers in
$PROJECT/ledger/runs_t12s33 (sec. 23, todo12.md revision 15; not compared while there is no ledger; sacct is not
read). One line per check; exit 1 if a file changed, $PROJECT is not set or a ledger has no submit_commit of 40
hexadecimal digits; exit 2 with the type of the error only if a ledger is still not JSON when it is read again 5 s
later (spec 14-6 sec. 21-2, K6).
"""
import argparse
import datetime
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_t12s33 as LW  # noqa: E402
import track3_sweep_plan as P  # noqa: E402
from track3_ledger import LedgerError  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DIR = "experiments/exp03_track3_baseline"
# Spec 14-6 sec. 13: the three JSON files, read with git show <SUBMIT_COMMIT>:<path>
SELECT_COPY = f"{DIR}/results/todo12_s31_select.json"
LR_TABLE = f"{DIR}/results/todo12_s33_lr_table.json"
SB_TABLE = f"{DIR}/results/todo12_s33_step_seconds.json"
SELECT_SHA256 = "ba04135b845b038d5ab6e126a81d2ff287eb3d984e9a48c89685a518735ecb20"  # sec. 1-4
MATCHER = "scripts/track3_cmp_s33_lr_match.py"
# Sec. 2: the 27 files (track3_cmp_s31.SWITCH_FILES) against c3e6025, the 4 frozen files of 3-1 against 53afcca
SWITCH_BASE, FROZEN4_BASE = "c3e6025", "53afcca"
FROZEN4 = ("scripts/track3_cmp_s31_anvil.py", "scripts/track3_cmp_ledger_anvil.py",
           f"{DIR}/todo12_s31_anvil_submit.sh", f"{DIR}/todo12_anvil_train.sbatch")
FROZEN = LW.FROZEN  # sec. 0
SACCT_START = "2026-11-16"  # no t12s33 job was submitted before spec 14-6

# Sec. 8-1 (todo12.md 728-750): the conditions of each job (A, B), the batches, the order
METHODS = ("muonw", "muon1", "muonh", "muon2")
BETAS = ("95", "975", "929")
BASE_BETA = "95"
BATCHES = (131072, 262144, 524288, 1048576, 2097152)
X1 = 524288
TEST_OF = {"95": "q95", "975": "q975", "929": "q929"}  # sec. 3
MU_OF = {"95": None, "975": "0.975", "929": "0.929"}  # todo12.md 673: no CMP_MU for beta 0.95
JOBS = {"w1": (("muonw", "95"), ("muon1", "95")), "h1": (("muonh", "95"), ("muon2", "95")),
        "w2": (("muonw", "975"), ("muonw", "929")), "h2": (("muonh", "975"), ("muonh", "929")),
        "w3": (("muon1", "975"), ("muon1", "929")), "h3": (("muon2", "975"), ("muon2", "929"))}
LABELS = tuple(JOBS)  # the order of submission (todo12.md 750)
PAIR_METHODS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}
# todo12.md 731 and 749: 1x first, then the others from the smallest; A and B alternate per batch
ORDER = ((X1, "AB"), (131072, "BA"), (262144, "AB"), (1048576, "BA"), (2097152, "AB"))
# Sec. 8-3 and 8-4 (todo12.md 713-719)
K_BASE_1X = 3250
K_DEFAULT = {131072: 13000, 262144: 6500, 1048576: 1625, 2097152: 1275}
KMAX = {131072: 78125, 262144: 39050, 524288: 19475, 1048576: 9725, 2097152: 4800}
# The 24 conditions of stage 3-1 (track3_cmp_s31.CONDITIONS): the base beta at 1/4x, 1x and 4x for the four methods,
# the other betas at 1x for the four, and at 4x for muonw and muonh. Their points other than the base beta's 1x have
# a point chosen in 3-1 (the 20 of sec. 8-3).
S31_CONDITIONS = frozenset(
    [(m, BASE_BETA, b) for m in METHODS for b in (131072, X1, 2097152)]
    + [(m, beta, X1) for m in METHODS for beta in ("975", "929")]
    + [(m, beta, 2097152) for m in ("muonw", "muonh") for beta in ("975", "929")])
# Sec. 8-6 (todo12.md 725-726)
SEED_FIRST, SEEDS_S32, SEEDS_ADDED = 1, (2, 3), tuple(range(11, 21))
N_SAVES = 8  # sec. 8-7: ceil(K j / 8), j = 1..8
# Sec. 8-8 (todo12.md 775; spec 14-5 sec. 7-4's values for Anvil, revision 7 (3)(iv)(v))
ANVIL = dict(cluster="anvil", pip_freeze_sha256="d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0",
             torch_version="2.14.0+cu130", cuda_version="13.0", triton_version="3.8.0",
             gpu_model="NVIDIA H100 80GB HBM3")
SOFTWARE = dict(cudnn=92400, nccl="2.30.7")
MANIFEST_SHA256 = "a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28"
# Sec. 8-9 (todo12.md 760-765): r of case C's timing, the margin, 47.5 h of the job, the cutoff 2026-11-25 23:59 EST
R_ANVIL, MARGIN_TIME, JOB_HOURS = 0.9987, 1.2, 47.5
CUTOFF = datetime.datetime(2026, 11, 26, 4, 59, tzinfo=datetime.timezone.utc)
CHECK_STATUSES = ("not_needed", "done", "waiting")
PURPOSES = LW.PURPOSES
# The states that end a point for good (sec. 9-6): decide's final states, cannot_plan, and the states of the spec
# (発散, 未完了, 時間, 確かめ未了)
FINAL_STATES = P.FINAL + ("cannot_plan", "diverged_out", "incomplete", "time", "check_pending")
# Sec. 9-4: the classes that stop the job, and their kind in an unstop record (sec. 20-1 2)
JOB_STOP_ROWS = (1, 2, 5, 9)
STOP_KIND = {2: "unreadable", 5: "tree_changed", 9: "other"}
REREAD_S = 5  # sec. 20-2 (K8): a ledger another job is writing is read again once, after 5 s


class PlanError(Exception):
    pass


class Point(NamedTuple):
    """A point of 3-3: a condition (method, beta text) and a batch."""
    method: str
    beta: str
    batch: int

    @property
    def name(self):
        """The name of its lock (sec. 9-7) and of T12S33_POINT."""
        return f"{self.method}_{self.beta}_{self.batch}"

    @property
    def pair(self):
        return CL.PAIR_OF[self.method]

    @property
    def test(self):
        return TEST_OF[self.beta]

    @property
    def mu(self):
        return MU_OF[self.beta]

    @property
    def base_1x(self):
        return self.beta == BASE_BETA and self.batch == X1

    @property
    def u9(self):
        """U9's exception (todo12.md 772): the base beta of muonw and muonh."""
        return self.method in ("muonw", "muonh") and self.beta == BASE_BETA


def point_of(text):
    m = LW.POINT.fullmatch(text or "")
    if m is None:
        raise PlanError(f"{text!r} is not a point <method>_<beta>_<batch tokens>")
    return Point(m["method"], m["beta"], int(m["batch"]))


def point_order(label):
    """Sec. 8-1: the 10 points of a job in the order they run (todo12.md 749)."""
    if label not in JOBS:
        raise PlanError(f"unknown job label {label!r} (only {', '.join(LABELS)})")
    a, b = JOBS[label]
    return [Point(*(a if who == "A" else b), batch) for batch, order in ORDER for who in order]


def partner(label, pt):
    """The point of the other condition of the job at the same batch (sec. 8-6, the record of a seed shift)."""
    a, b = JOBS[label]
    other = b if (pt.method, pt.beta) == a else a
    return Point(*other, pt.batch)


def label_of(pt):
    return next(label for label, conds in JOBS.items() if (pt.method, pt.beta) in conds)


def all_points():
    return [pt for label in LABELS for pt in point_order(label)]


def save_steps(K):
    """ceil(K j / 8) for j = 1..8 (sec. 8-7, TODO8's form)."""
    return tuple(-(-K * j // N_SAVES) for j in range(1, N_SAVES + 1))


def saves_of(pt, slot, K):
    """Sec. 8-7: the saves of a run of the point's slot (F: the first run, S2/S3: 3-2's seed 2 and 3, K<n>: the K rule;
    a slot's retries keep it). The first run at 1x of every condition, and 3-2's runs of the base beta's MuonH."""
    if pt.batch == X1 and (slot == "F" or (slot in ("S2", "S3") and pt.method == "muonh" and pt.beta == BASE_BETA)):
        return save_steps(K)
    return ()


# ----------------------------------------------------------------------------- the lr table (sec. 8-2)

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_json(data, what):
    try:
        return json.loads(data)
    except ValueError as e:
        raise PlanError(f"{what} is not JSON ({type(e).__name__})")


def check_lr_table(table, select):
    """{Point: entry} of the lr table (sec. 8-2): 60 rows, select_sha256 the value of sec. 1-4, each m the same text as
    the select copy's row, check_status one of CHECK_STATUSES; PlanError if not."""
    if not isinstance(table, dict) or table.get("select_sha256") != SELECT_SHA256:
        raise PlanError(f"the lr table's select_sha256 is not {SELECT_SHA256} (spec 14-6 sec. 1-4)")
    rows = table.get("entries")
    if not isinstance(rows, list) or len(rows) != 60:
        raise PlanError("the lr table does not have 60 rows")
    sel = {}
    for e in (select.get("lr_table") or {}).get("entries") or []:
        sel.setdefault((e.get("method"), e.get("beta"), e.get("batch")), []).append(e)
    out = {}
    for row in rows:
        try:
            pt = Point(row["method"], row["beta"], row["batch"])
        except (KeyError, TypeError):
            raise PlanError("a row of the lr table has no method, beta or batch")
        if pt.method not in METHODS or pt.beta not in BETAS or pt.batch not in BATCHES or pt in out:
            raise PlanError(f"the lr table has an unknown or a second row {pt.name}")
        same = sel.get(tuple(pt), [])
        if len(same) != 1 or not isinstance(row.get("m"), str) or same[0].get("m") != row["m"]:
            raise PlanError(f"the m of {pt.name} in the lr table is not the select copy's m of the same row")
        if row.get("check_status") not in CHECK_STATUSES:
            raise PlanError(f"the check_status of {pt.name} is not one of {', '.join(CHECK_STATUSES)}")
        out[pt] = row
    return out


# ----------------------------------------------------------------------------- K (sec. 8-3 to 8-5)

def kmax_table(data_dir):
    """{batch: K_max(b)} from the shards (sec. 8-4); PlanError unless it is todo12.md 719's."""
    try:
        sizes = P.shard_tokens(data_dir)
        got = {b: P.k_max(sizes, b)[0] for b in BATCHES}
    except P.PlanError as e:
        raise PlanError(f"K_max cannot be made from the shards: {e}")
    if got != KMAX:
        raise PlanError("K_max of the shards is not todo12.md 719's (spec 14-6 sec. 8-4)")
    return got


def first_k(pt, select, kmax):
    """(K, what the record keeps) of the point's first run (sec. 8-3)."""
    if pt.base_1x:
        return K_BASE_1X, dict(rule="the base beta at 1x: 3,250 (todo12.md 715)")
    if (pt.method, pt.beta, pt.batch) not in S31_CONDITIONS:
        return K_DEFAULT[pt.batch], dict(rule="no point in 3-1: Dang et al.'s length, 1,275 at 4x (todo12.md 716)")
    rows = [r for r in select.get("conditions") or []
            if (r.get("method"), r.get("beta"), r.get("batch")) == (pt.method, pt.beta, pt.batch)]
    if len(rows) != 1:
        raise PlanError(f"the select copy has {len(rows)} conditions of {pt.name} (1 expected; spec 14-6 sec. 8-3)")
    K0 = rows[0].get("K")
    text = (rows[0].get("downstream_loss") or {}).get("value")
    if not isinstance(K0, int) or isinstance(K0, bool) or not isinstance(text, str):
        raise PlanError(f"the select copy's condition {pt.name} has no K or no downstream_loss value")
    L0 = float(text)
    # decide's comparison (track3_sweep_plan): a float above TARGET; Fraction("3.28000") > 3.28 would be true
    l_aim = P.TARGET - P.MARGIN if L0 > P.TARGET else P.TARGET + P.MARGIN
    k, raw, note = P.next_k(K0, L0, l_aim, P.BETA1_TODO8, kmax, ())
    if k is None:
        raise PlanError(f"the first K of {pt.name} cannot be made: {note}")
    return k, dict(rule="3-1's point (todo12.md 714)", K0=K0, L0_text=text, l_aim=l_aim, k_formula=raw)


def k_rule(batch, points, kmax):
    """decide of track3_sweep_plan (sec. 8-5) with the constant beta_1 of TODO8; points are not empty."""
    if not points:
        raise PlanError("decide is not called without a point (spec 14-6 sec. 8-5)")
    return P.decide(batch, points, kmax, {"value": P.BETA1_TODO8})


def next_seed(used):
    """The smallest of 11..20 not used (sec. 8-6), or None."""
    return next((s for s in SEEDS_ADDED if s not in used), None)


# ----------------------------------------------------------------------------- the time rule (sec. 8-9)

def epoch(dt):
    return dt.timestamp()


def end_estimate(K, batch, now, s_table):
    return now + K * s_table[batch] * R_ANVIL * MARGIN_TIME


def fits(K, batch, now, t0, s_table):
    """now + K s(b) r 1.2 <= min(t0 + 47.5 h, cutoff); times in seconds since the epoch."""
    return end_estimate(K, batch, now, s_table) <= min(t0 + JOB_HOURS * 3600, epoch(CUTOFF))


def check_sb_table(data):
    """{batch: s(b)} of the s(b) table (sec. 13); PlanError unless it has a positive finite s for each batch."""
    s = data.get("s") if isinstance(data, dict) else None
    try:
        out = {b: float(s[str(b)]) for b in BATCHES}
    except (KeyError, TypeError, ValueError):
        raise PlanError("the s(b) table has no s for each of the 5 batches")
    if not all(math.isfinite(v) and v > 0 for v in out.values()):
        raise PlanError("an s(b) of the table is not a positive finite number")
    return out


# ----------------------------------------------------------------------------- the runs counted (sec. 8-8)

def parse_time(text):
    try:
        t = datetime.datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _is(got, want):
    return type(got) is type(want) and got == want


def counted(rec, planned, ledger_dir, identity=True):
    """(True, []) if the run counts (sec. 8-8), else (False, [the names of the items that fail]); no value is named.
    planned: the record's line before the run (point, test, K, seed, saves, lr_mult). The Track 3 log is read inside
    patched() (NaN or Inf). identity=False leaves the identity out (the check job, sec. 12)."""
    bad = []
    path = Path(ledger_dir) / f"{rec.get('run_id')}.json"
    if not path.is_file():
        bad.append("ledger_dir")
    if rec.get("invalid") is True:
        bad.append("invalid")
    for k, want in (("stage", 3), ("setting", "dang"), ("record_matrix", True)):
        if not _is(rec.get(k), want):
            bad.append(k)
    if identity:
        pt = point_of(planned["point"])
        mu = None if pt.mu is None else float(pt.mu)
        lr = float(planned["lr_mult"]) if planned.get("lr_mult") is not None else 1.0
        for k, want in (("cmp_method", pt.method), ("test", planned["test"]), ("mu", mu),
                        ("batch_tokens", pt.batch), ("lr_mult", lr), ("train_steps", planned["K"]),
                        ("seed", planned["seed"]), ("save_steps", list(planned["saves"]))):
            if not _is(rec.get(k), want):
                bad.append(k)
    for k, want in ANVIL.items():
        if not _is(rec.get(k), want):
            bad.append(k)
    sw = rec.get("software") if isinstance(rec.get("software"), dict) else {}
    bad += [f"software.{k}" for k, want in SOFTWARE.items() if not _is(sw.get(k), want)]
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    bad += [f"code_sha256.{p}" for p, sha in CL.TRAIN_CODE_SHA256_S3.items() if code.get(p) != sha]
    if rec.get("manifest_sha256") != MANIFEST_SHA256:
        bad.append("manifest_sha256")
    if rec.get("status") != "complete":
        bad.append("status")
    for k in ("run_check_ok", "code_in_log_matches"):
        if rec.get(k) is not True:
            bad.append(k)
    if rec.get("matrix_rows") != rec.get("train_steps"):
        bad.append("matrix_rows")
    for k in ("tree_changed", "diverged"):
        if rec.get(k) is True:
            bad.append(k)
    try:
        with LW.patched():
            if CL.log_state(rec).nonfinite:
                bad.append("log_nonfinite")
    except (LedgerError, KeyError, TypeError):
        bad.append("log")
    end = parse_time(rec.get("end_time"))
    if end is None or end > CUTOFF:
        bad.append("end_time")
    return not bad, bad


def origin_purpose(rec, by_id):
    """The purpose of the run a fail_retry retried, followed back through retry_of (the same identity): a fail_retry of
    3-2's seed 2 or 3 is 3-2's run."""
    seen = set()
    while rec.get("t12s33", {}).get("purpose") == "fail_retry" and rec.get("retry_of") in by_id:
        if rec["run_id"] in seen:
            break
        seen.add(rec["run_id"])
        rec = by_id[rec["retry_of"]]
    return rec.get("t12s33", {}).get("purpose")


# ----------------------------------------------------------------------------- the stops of a pair (sec. 8-10)

def ledgers(ledger_dir, sleep=time.sleep):
    """The training ledgers of the 3-3 ledger directory, valid and invalid. A ledger that is not JSON (another job may
    be writing it) is read again once after REREAD_S seconds (sec. 20-2, K8); then ValueError goes on."""
    try:
        return CL.train_runs(ledger_dir, valid_only=False)
    except ValueError:
        sleep(REREAD_S)
        return CL.train_runs(ledger_dir, valid_only=False)


def count_runs(ledger_dir):
    """The number of 3-3 ledgers (the submit script refuses all unless it is 0; sec. 10, K12)."""
    return len(ledgers(ledger_dir)) if Path(ledger_dir).exists() else 0


def point_of_rec(rec):
    beta = {v: k for k, v in TEST_OF.items()}.get(rec.get("test"))
    return Point(rec.get("cmp_method"), beta, rec.get("batch_tokens")) if beta else None


def read_unstop(path, sleep=time.sleep):
    """The run_ids of the unstop records (<plan dir>/unstop.jsonl). A line that cannot be read (the tool may be
    writing it) is read again once after REREAD_S seconds (sec. 21-2, K6); then the error goes on, and the driver
    stops the job."""
    path = Path(path)
    if not path.exists():
        return set()
    try:
        return unstop_ids(path)
    except (ValueError, KeyError, TypeError):
        sleep(REREAD_S)
        return unstop_ids(path)


def unstop_ids(path):
    return {json.loads(line)["run_id"] for line in Path(path).read_text().splitlines() if line.strip()}


def group_stops(ledger_dir, pair, unstopped):
    """[{run_id, job_id, kind, why}] of the runs that stop the pair (sec. 8-10): D4 (run_check_ok false, step K, and not
    diverged or the tree changed), U9's exception (muonw or muonh, no mu, diverged or NaN or Inf in its log, 3-2's runs
    included, whatever tree_changed says), or a run whose log cannot be read where it is needed (a stop too). An invalid
    mark does not release a stop; only an unstop record does."""
    out = []
    try:
        runs = ledgers(ledger_dir)
    except ValueError as e:  # still not JSON after the second reading: a stop (sec. 20-2, K8)
        return [dict(run_id=None, job_id=None, kind="unreadable_ledger",
                     why=f"a ledger is not JSON: {type(e).__name__}")]
    for r in runs:
        if r.get("cmp_method") not in PAIR_METHODS[pair] or r.get("run_id") in unstopped:
            continue
        base = dict(run_id=r["run_id"], job_id=r.get("job_id"))
        if (r.get("run_check_ok") is False and r.get("final_step") == r.get("train_steps")
                and (r.get("diverged") is not True or r.get("tree_changed") is True)):
            out.append(dict(base, kind="D4", why="run_check_ok false at step K"))
        if r.get("cmp_method") in ("muonw", "muonh") and r.get("mu") is None:
            if r.get("diverged") is True:
                out.append(dict(base, kind="U9", why="diverged (the ledger's mark)"))
                continue
            try:
                with LW.patched():
                    nonfinite = CL.log_state(r).nonfinite
            except (LedgerError, KeyError, TypeError) as e:
                out.append(dict(base, kind="unreadable", why=f"its log cannot be read: {type(e).__name__}"))
                continue
            if nonfinite:
                out.append(dict(base, kind="U9", why="NaN or Inf in its Track 3 log"))
    return out


def pair_stopped(ledger_dir, plan_dir, pair):
    """Whether a run stops the pair (sec. 8-10), with the unstop records of plan_dir (sec. 10, K12)."""
    if not Path(ledger_dir).exists():
        return False
    return bool(group_stops(ledger_dir, pair, read_unstop(Path(plan_dir) / "unstop.jsonl")))


class Cls(NamedTuple):
    """The classes of sec. 9-4 of a run after its copy ended, what came of it, the names counted fails on (no value),
    and whether step K is seen somewhere."""
    rows: list
    outcome: str  # counted, time, diverged, failed, nolerger, other
    names: list
    reached: bool


def classify(rec, planned, ledger_dir, identity=True):
    """Sec. 9-4: the classes (from the top, all that hold), with sec. 20-2: 6 (stopped) and 8 (failed) exclusive."""
    if rec is None:
        return Cls([1], "nolerger", [], False)
    with LW.patched():
        st = CL.step_k_state(rec)
    rows = []
    if (st.unreadable and not st.where) or st.log is None:
        rows.append(2)
    div = rec.get("diverged") is True or (st.log is not None and bool(st.log.nonfinite))
    if div:
        rows.append(3)
    if (rec.get("run_check_ok") is False and rec.get("final_step") == rec.get("train_steps")
            and (rec.get("diverged") is not True or rec.get("tree_changed") is True)):
        rows.append(4)
    if rec.get("tree_changed") is True:
        rows.append(5)
    if rec.get("stopped_cap") is True:
        rows.append(6)
    ok, names = counted(rec, planned, ledger_dir, identity)
    if ok:
        rows.append(7)
    if not st.where and not div and 6 not in rows:
        rows.append(8)
    if not rows:
        rows.append(9)
    outcome = ("counted" if 7 in rows else "time" if 6 in rows else "diverged" if 3 in rows
               else "failed" if 8 in rows else "other")
    return Cls(rows, outcome, names, bool(st.where))


def stop_kind(rec, planned, ledger_dir, unstopped):
    """The kind an unstop record gets for the run (sec. 20-1 2): its stop of the pair (D4, U9, unreadable; sec. 8-10)
    or the class that stopped a job (unreadable, tree_changed, other: classes 2, 5, 9); None if it stops nothing."""
    pair = CL.PAIR_OF.get(rec.get("cmp_method"))
    kinds = [s["kind"] for s in (group_stops(ledger_dir, pair, unstopped) if pair else [])
             if s["run_id"] == rec.get("run_id")]
    if kinds:
        return kinds[0]
    rows = classify(rec, planned, ledger_dir).rows
    return next((STOP_KIND[r] for r in (2, 5, 9) if r in rows), None)


# ----------------------------------------------------------------------------- frozen-check (sec. 5 and 11)

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True, text=True)


def switch_files():
    import track3_cmp_s31 as S  # the 27 files of revision 7 (7); imported only here (no torch: track3_cmp_hparams)
    return S.SWITCH_FILES


# first_commit_of, check_first_commit and sacct_jobs_text are no longer used by frozen-check (sec. 23: Anvil's sacct
# does not show the comment of a pending or just started job); they stay for their tests.
def first_commit_of(sacct_text):
    """The head of the comment of the earliest submitted production job (sec. 11), or None before the first
    submission. sacct lines: JobID|JobName|Comment|Submit. PlanError if such a job's comment cannot be read."""
    rows = []
    for line in sacct_text.splitlines():
        if not line.strip():
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) != 4:
            raise PlanError(f"a sacct line has {len(f)} fields, not 4")
        jid, name, comment, submit = f
        m = re.fullmatch(r"t12s33-(?P<label>[wh][123])(r[1-9][0-9]?)?", name)
        if m is None:
            continue
        w = comment.split()
        if len(w) != 3 or not re.fullmatch(r"[0-9a-f]{40}", w[0]) or w[1] != "t12s33" or w[2] != m["label"]:
            raise PlanError(f"sacct: job {jid} {name} has a comment that is not '<HEAD> t12s33 {m['label']}'")
        rows.append((submit, int(jid.split("_")[0].split(".")[0]), w[0]))
    return min(rows)[1:] if rows else None


def check_first_commit(first, ledger_dir, sleep=time.sleep):
    """As spec 14-5 sec. 2 reads it: the head of the first job's comment, checked against the submit_commit of that
    job's ledgers if it made any. first: (job id, head) or None. A ledger that is not JSON (a running job may be
    writing it) is read again once after REREAD_S seconds (sec. 21-2, K6); then ValueError goes on."""
    if first is None:
        return None
    job, head = first
    if Path(ledger_dir).is_dir():
        try:
            recs = CL.load_all(ledger_dir)
        except ValueError:
            sleep(REREAD_S)
            recs = CL.load_all(ledger_dir)
        for r in recs:
            if r.get("job_id") == str(job) and r.get("submit_commit") != head:
                raise PlanError(f"job {job}: its comment names {head}, its ledgers' submit_commit is "
                                f"{r.get('submit_commit')}")
    return head


def sacct_jobs_text():
    user = os.environ.get("USER") or getpass.getuser()
    res = subprocess.run(["sacct", "-X", "-n", "-P", "-u", user, "-S", SACCT_START, "-o",
                          "JobID,JobName%40,Comment%80,Submit"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"})
    if res.returncode != 0:
        raise PlanError(f"sacct failed (exit {res.returncode}); the first submission's commit cannot be told")
    return res.stdout


def submit_commits(ledger_dir, sleep=time.sleep):
    """The submit_commit of the run ledgers of 3-3 (sec. 23), without repeats, in the order of their text; none without
    the directory. A ledger that is not JSON (a running job may be writing it) is read again once after REREAD_S
    seconds (sec. 21-2, K6); then ValueError goes on. PlanError if a ledger has no submit_commit of 40 hexadecimal
    digits (no run_id or value in the message)."""
    if not Path(ledger_dir).is_dir():
        return []
    try:
        recs = CL.load_all(ledger_dir)
    except ValueError:
        sleep(REREAD_S)
        recs = CL.load_all(ledger_dir)
    commits = set()
    for r in recs:
        c = r.get("submit_commit")
        if not isinstance(c, str) or not re.fullmatch(r"[0-9a-f]{40}", c):
            raise PlanError("a run ledger of 3-3 has no submit_commit of 40 hexadecimal digits (spec 14-6 sec. 23)")
        commits.add(c)
    return sorted(commits)


def frozen_problems(repo, first, commits=None):
    """(lines, problems) of sec. 2 and 0: the 27 files, the 4 files, and the files of sec. 0 since each of commits (the
    submit_commit of the run ledgers, sec. 23) or, with commits None (--first, --no-first), since the first commit."""
    lines, bad = [], []
    for what, base, files in (("the 27 files of revision 7 (7)", SWITCH_BASE, switch_files()),
                              ("the 4 frozen files of stage 3-1", FROZEN4_BASE, FROZEN4)):
        res = git(repo, "diff", "--quiet", base, "HEAD", "--", *files)
        if res.returncode == 0:
            lines.append(f"{what}: unchanged since {base}")
        else:
            bad.append(f"{what} changed since {base} (git diff exit {res.returncode})")
    if commits is not None:
        if not commits:
            lines.append("the files of spec 14-6 sec. 0: no run yet, not compared")
        for c in commits:
            res = git(repo, "diff", "--quiet", c, "HEAD", "--", *FROZEN)
            if res.returncode == 0:
                lines.append(f"the files of spec 14-6 sec. 0: unchanged since {c} (a commit of the runs so far)")
            else:
                bad.append(f"the files of spec 14-6 sec. 0 changed since {c} (git diff exit {res.returncode})")
    elif first is None:
        lines.append("the files of spec 14-6 sec. 0: no submission yet, not compared")
    else:
        res = git(repo, "diff", "--quiet", first, "HEAD", "--", *FROZEN)
        if res.returncode == 0:
            lines.append(f"the files of spec 14-6 sec. 0: unchanged since the first submission's commit {first}")
        else:
            bad.append(f"the files of spec 14-6 sec. 0 changed since the first submission's commit {first} (git diff "
                       f"exit {res.returncode})")
    return lines, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fc = sub.add_parser("frozen-check")
    g = fc.add_mutually_exclusive_group()
    g.add_argument("--first")
    g.add_argument("--no-first", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.no_first or args.first:
            lines, bad = frozen_problems(REPO, args.first)
        else:
            project = os.environ.get("PROJECT")
            if not project:
                raise PlanError("PROJECT is not set; the run ledgers of 3-3 cannot be read (spec 14-6 sec. 23)")
            try:
                commits = submit_commits(Path(project) / "ledger" / LW.LEDGER_SUB["job"])
            except ValueError as e:  # still not JSON after the second reading: the type only (sec. 21-2, K6)
                print(f"ERROR: {type(e).__name__}", file=sys.stderr)
                return 2
            lines, bad = frozen_problems(REPO, None, commits)
    except PlanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except OSError as e:  # the type only: a path may hold a run_id (sec. 20-2, K7)
        print(f"ERROR: {type(e).__name__}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    for b in bad:
        print(f"ERROR: {b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
