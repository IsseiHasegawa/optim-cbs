"""exp03 TODO12 stage 3-1 (spec 14-4 sec. 5 and 7, todo/todo12.md "段階3-1"): the conditions and points of the lr check
with Dang et al.'s settings, the choice of each condition's lr, the lr table of stages 3-2 and 3-3, and what the submit
script (experiments/exp03_track3_baseline/todo12_s31_submit.sh) asks. Standard library only; the training code is not
imported. Run on a Bridges-2 login node in ~/soap-cbs-muoncmp with $PROJECT/envs/soap/bin/python.

    plan-all --pairs <w|h|w,h>
        the first 3 points (c, n1, p1) of each condition and the 2 dref runs, in the order of U16, one per line:
        <method> <B> <K> <test> <mu> <lr_mult>, mu and lr_mult as the strings given to track3_cmp_ledger.py train-env
        (and that train-env prints back); - for the table's mu (the base beta) and for lr_mult 1 (the centre, dref)
    check-s2 --verdict <path>
        the pairs of stage 2's verdict whose pairs.<p>.to_stage3 is true and the file's SHA-256; the file must be
        tracked by git and unchanged against HEAD (V5); no such pair stops
    status --ledger-dir <d> --pairs <...>
        each condition's mark or state and its chosen point, each point's state and run (no loss value, V3); for a
        stopped pair its PENDING stage 3-1 jobs and the scancel the user runs (D4); for a condition that needs a rerun
        the jobs to mark invalid and the command (D3)
    plan-ext --ledger-dir <d> --pairs <...>
        the outer points of the needs_ext conditions that have no counted run and no queued job, as plan-all (D5)
    plan-missing --ledger-dir <d> --pairs <...>
        the points of plan-all with no counted run and no queued job, out of blocked conditions, needs_rerun conditions
        and stopped pairs (the submit script's all and missing)
    plan-retry --ledger-dir <d> --pairs <...> --job <id>
        the point of that job's stage 3-1 run, as plan-all, unless its condition is blocked or needs a rerun, its pair
        stopped or a job of the point is queued (the submit script's retry; train-precheck --retry-of-job is run by the
        submit script)
        plan-ext, plan-missing and plan-retry stop after DEADLINE (V6, as the submit script; spec 14-4 revision 1, R3)
    blocked --ledger-dir <d> [--pairs <...>]
        the conditions (and dref runs) not to submit and why, one per line: the generation (spec 14-4 sec. 6) and the
        stopped pairs
    select --ledger-dir <d> --s2-verdict <path> --out <path>
        sec. 7: the choice, the lr table, Muon1's fixed-lr batches, E5's list, E4's checks; the output is never
        overwritten and holds loss values only when complete (V3)
    switch-check --for <3-2|3-3> --to <commit> --ledger-dir <d> [--pairs <...>]
        E1: exit 0 only if the wave's conditions are all decided, no stage 3-1 job (dref included) is PENDING or
        running, and <commit> (fetched by the user with git fetch beforehand) changes none of the files the stage 3-1
        jobs and the choice read. No job is cancelled and nothing is pulled
    ledgers --ledger-dir <d>
        the stage 3-1 ledgers, one per line: valid|invalid <job> <method> <B> <test> <status> <run_id>
    consts
        THRESHOLD, THRESHOLD_CONFIRMED, DEADLINE, whether it has passed, CAP_MIN and TIME (for the submit script)

A stage 3-1 run: a training ledger with todo=todo12, stage=3 and a test of track3_cmp_ledger.is_s31_test
(lr<beta><point> or dref). A condition is (method, B, beta); its runs and their generation are counted per condition
(V4). The queue is squeue -u $USER -h -o "%i|%j|%T|%k"; a stage 3-1 job is told by its name exp03-todo12-s3-<test> and
its --comment "<HEAD> <method> B<B> <test>". What cannot be read (the queue, a log, an invalidated_at) stops status,
plan-*, blocked, select and switch-check (exit 2) with nothing written.

The point's states and the condition's marks follow todo12.md stage 3-1 "選び方" and spec 14-4 sec. 7:
  - counted runs: valid, in the condition's current generation, the point's identity (dang, B, K, seed 0, mu, lr_mult,
    the record on, no saves); every counted run must have cluster bridges2 and TRAIN_CODE_SHA256_S3 (V9), else stop.
    Of a point's counted runs, one that did not reach step K and did not diverge is left out if a later counted run of
    the point exists (a retry or a duplicate; spec 14-4 sec. 7 as revised 2026-11-05 11:0x EST); of the rest the
    smallest job id is used whatever its state, the others are duplicates (the review's S1).
  - the used run's state: waiting (its job, or for a run that did not end a job of the point, is queued), usable
    (complete, run_check_ok, code_in_log_matches, K matrix rows, tree not changed; the value is final_val_loss_text),
    diverged (the ledger's mark or NaN / Inf in its Track 3 log, the tree not changed), check_failed (step K reached and
    run_check_ok false), unusable (step K reached or diverged, none of these), retryable or exhausted (step K not
    reached, not diverged, fewer than 3 or 3 runs of the identity in the generation); absent with no counted run and no
    queued job. A run the ledger does not mark diverged whose Track 3 log cannot tell whether it diverged stops, step K
    reached or not (revision 1, R6).
  - a pair is stopped (U9, D4) if a counted run of the base beta's muonw or muonh centre diverged or a counted run of
    the pair (dref included) is check_failed, the used run or one left out as a duplicate (revision 1, R1); that
    condition is stopped. Then: needs_rerun before the deadline if a point is unusable (D3; nothing of it is submitted
    until its runs are marked invalid, revision 1, R8);
    incomplete if a first point is exhausted (before the deadline) or not usable nor diverged (after it, with no job of
    the condition queued: D1); waiting until the first 3 are usable or diverged; unselectable if all 3 diverged; else
    the lower of n1 and p1 that is below the centre by more than THRESHOLD (a tie: n1, V2; a diverged point is worse
    than any finite one, U9), or the centre (inside). An edge chosen asks for its outer point: chosen (edge) only if
    below the edge by more than THRESHOLD, else the edge stays (inside, a diverged outer point too); an outer point that
    is exhausted, or after the deadline not usable nor diverged, gives edge_not_extended; before the deadline needs_ext.
"""
import argparse
import datetime
import getpass
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_ledger as CL  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import LedgerError, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCRIPT = "scripts/track3_cmp_s31.py"

# Spec 14-4 sec. 5 (todo12.md stage 3-1: U1, U5, U6, U8, U15, U17, E2, E3, V1, V6)
SETTING, SEED, RECORD, STAGE = "dang", 0, 1, 3  # no saves (U5)
CAP_MIN, TIME = 150, "02:30:00"
S31_TEST, DREF_TEST, JOB_PREFIX = CL.S31_TEST, CL.DREF_TEST, CL.S31_JOB_PREFIX  # one rule for the ledger and here
BETAS = {"95": None, "975": 0.975, "929": 0.929}  # None: the table's 0.95, and CMP_MU is not given
BASE_BETA = "95"
BASE_BATCHES = (131072, 524288, 2097152)
BETA_BATCH = 524288
ALL_BATCHES = (131072, 262144, 524288, 1048576, 2097152)
# E2: 1/4x and 1x run Dang et al.'s length (the table's ref_steps, checked below); 4x runs 1,275, TODO8's MuonW K* at 4x
# (1,280) rounded to 25, not the table's 813
K_S31 = {131072: 13000, 524288: 3250, 2097152: 1275}
DREF_B = 2097152  # E2: muonw and muonh at 4x, centre, base beta, K = the table's ref_steps (813); not for the choice
MULT_R2 = {"n2": "0.5", "n1": "0.7071067811865476", "c": "1", "p1": "1.4142135623730951", "p2": "2"}
MULT_2 = {"n2": "0.25", "n1": "0.5", "c": "1", "p1": "2", "p2": "4"}  # muon2 (the plan's lr range, 2026-11-02)
START = ("c", "n1", "p1")
OUTER = {"n1": "n2", "p1": "p2"}
POINTS = ("c", "n1", "p1", "n2", "p2")
THRESHOLD = Fraction(1, 500)
# V1: the submit script refuses to submit while this is False; it is set True in its own commit after the user
# confirms the threshold just before submitting: confirmed by the user 2026-11-05 14:12 EST (todo12.md revision 5)
THRESHOLD_CONFIRMED = True
DEADLINE = "2026-11-07T23:59:00-05:00"  # V6: Bridges-2's last submission (U11)
PAIR_METHODS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}
DANG_METHODS = ("muonw", "muonh")  # the methods Dang et al. tuned: U9's stop, the dref runs, E3, E4
# E4 (TODO8's E2): d^2 / 2 >= (1/250)^2 is |d| / sqrt(2) >= 0.004 without a square root
E4_BOUND = Fraction(1, 250) ** 2
DECIDED = ("inside", "edge", "edge_not_extended")
UNDECIDED = ("waiting", "needs_ext", "needs_rerun")
# E1 (iv): every file of the repository the stage 3-1 jobs and the choice read (spec 14-4 revision 1, R4, the list
# decided 2026-11-05 13:3x EST), so that the points before and after the switch run the same code, are recorded the
# same way and chosen by the same rules: the 13 of spec 14-4 sec. 5; the modules they import; the two files train-start
# hashes into the ledger (track3_cmp_ledger.train_code_files and code_digest); SHA256SUMS of third_party and the six
# files it lists (todo12_train.sbatch runs sha256sum -c); stage 2's verdict (check-s2 and select). tests/test_cmp_s31.py
# checks the imports, train_code_files and SHA256SUMS against this list
SWITCH_FILES = (*CL.TRAIN_CODE_SHA256_S3, "experiments/exp03_track3_baseline/todo12_train.sbatch",
                "scripts/track3_cmp_ledger.py", "scripts/track3_cmp_run_check.py", "scripts/upload_track3_cmp_wandb.py",
                SCRIPT, "experiments/exp03_track3_baseline/todo12_s31_submit.sh",
                "scripts/track3_sweep_ledger.py", "scripts/track3_ledger.py", "scripts/track3_log.py",
                "scripts/track3_sweep_check.py",
                "scripts/track3_probe.py", "scripts/track3_probe_compare.py",
                "third_party/modded_nanogpt/SHA256SUMS", "third_party/modded_nanogpt/track3_12_muonw.py",
                "third_party/modded_nanogpt/track3_19_klsoap_h.py", "third_party/modded_nanogpt/cached_fineweb10B.py",
                "third_party/modded_nanogpt/LICENSE", "third_party/modded_nanogpt/track3_36_muon.py",
                "third_party/modded_nanogpt/track3_37_muonh.py",
                "experiments/exp03_track3_baseline/results/todo12_s2_check.json")


class S31Error(Exception):
    """What stops this script with nothing written: a state that cannot be told or a check that does not hold."""


class Cond(NamedTuple):
    """A condition of stage 3-1: the method, the batch tokens and the beta text (95, 975 or 929)."""
    method: str
    batch: int
    beta: str

    @property
    def name(self):
        return f"{self.method}_B{self.batch}_b{self.beta}"

    @property
    def pair(self):
        return CL.PAIR_OF[self.method]

    @property
    def key(self):
        """track3_cmp_ledger.s31_condition of its runs."""
        return (self.method, SETTING, self.batch, BETAS[self.beta])


class Dref(NamedTuple):
    """A run checked against Dang et al.'s value at 4x (E2)."""
    method: str

    @property
    def name(self):
        return f"{self.method}_B{DREF_B}_dref"

    @property
    def pair(self):
        return CL.PAIR_OF[self.method]


def _c(method, batch, beta=BASE_BETA):
    return Cond(method, batch, beta)


# Spec 14-4 sec. 5, the order of U16 (with E3 in step 3 and the dref runs after step 2's conditions)
ORDER = (
    # 1. the base beta at 1x, the four methods (what 3-2 waits for)
    _c("muonw", 524288), _c("muonh", 524288), _c("muon1", 524288), _c("muon2", 524288),
    # 2. muonw and muonh at 1/4x and 4x, then the two dref runs
    _c("muonw", 131072), _c("muonw", 2097152), _c("muonh", 131072), _c("muonh", 2097152), Dref("muonw"), Dref("muonh"),
    # 3. muonw and muonh with beta 0.975 and 0.929 at 1x, then at 4x (E3)
    _c("muonw", 524288, "975"), _c("muonw", 524288, "929"), _c("muonh", 524288, "975"), _c("muonh", 524288, "929"),
    _c("muonw", 2097152, "975"), _c("muonw", 2097152, "929"), _c("muonh", 2097152, "975"), _c("muonh", 2097152, "929"),
    # 4. the rest of muon1
    _c("muon1", 131072), _c("muon1", 2097152), _c("muon1", 524288, "975"), _c("muon1", 524288, "929"),
    # 5. the rest of muon2
    _c("muon2", 131072), _c("muon2", 2097152), _c("muon2", 524288, "975"), _c("muon2", 524288, "929"),
)
CONDITIONS = tuple(u for u in ORDER if isinstance(u, Cond))
CONDITION_SET = frozenset(CONDITIONS)
BY_KEY = {c.key: c for c in CONDITIONS}


def mults(method):
    return MULT_2 if method == "muon2" else MULT_R2


def test_name(beta, point):
    return f"lr{beta}{point}"


def center(method, batch):
    """The centre of the matrix lr (spec 14-4 sec. 5): muon1 inherits MuonW's, muon2 has MUON2_BASE_LR (U2)."""
    if method in ("muonw", "muon1"):
        return H.TABLE_W[(SETTING, batch)].muon_lr
    if method == "muonh":
        return H.TABLE_H[(SETTING, batch)].muon_lr
    return H.MUON2_BASE_LR[(SETTING, batch)]


def dref_k():
    return H.TABLE_W[(SETTING, DREF_B)].ref_steps


def check_constants():
    """K_S31 at 1/4x and 1x and the dref runs' K are the table's ref_steps in both pairs (spec 14-4 sec. 5)."""
    for b in (131072, 524288):
        w, h = H.TABLE_W[(SETTING, b)].ref_steps, H.TABLE_H[(SETTING, b)].ref_steps
        if not K_S31[b] == w == h:
            raise S31Error(f"K_S31[{b}] is {K_S31[b]}, the table's ref_steps are {w} (w) and {h} (h)")
    w, h = H.TABLE_W[(SETTING, DREF_B)].ref_steps, H.TABLE_H[(SETTING, DREF_B)].ref_steps
    if not w == h == 813:
        raise S31Error(f"the dref runs' K is the table's ref_steps at {DREF_B}, 813 in both pairs, not {w} and {h}")


def mu_text(beta):
    return "-" if BETAS[beta] is None else repr(BETAS[beta])


def lr_text(method, point):
    """The CMP_LR_MULT string of a point (repr of the float, as train-env prints it), - for the centre."""
    return "-" if point == "c" else repr(float(mults(method)[point]))


def plan_line(method, batch, steps, test, mu, lr):
    return f"{method} {batch} {steps} {test} {mu} {lr}"


def cond_line(c, point):
    return plan_line(c.method, c.batch, K_S31[c.batch], test_name(c.beta, point), mu_text(c.beta),
                     lr_text(c.method, point))


def dref_line(method):
    return plan_line(method, DREF_B, dref_k(), DREF_TEST, "-", "-")


def point_tid(c, point):
    """The identity of a condition's point (spec 14-4 sec. 7, "数える点")."""
    mu = None if BETAS[c.beta] is None else repr(BETAS[c.beta])
    lr = None if point == "c" else mults(c.method)[point]
    return CL.train_id(STAGE, test_name(c.beta, point), c.method, SETTING, SEED, c.batch, K_S31[c.batch], RECORD, mu,
                       lr)


def dref_tid(method):
    return CL.train_id(STAGE, DREF_TEST, method, SETTING, SEED, DREF_B, dref_k(), RECORD)


def units_of(pairs):
    return [u for u in ORDER if u.pair in pairs]


def parse_pairs(text):
    pairs = [p for p in text.split(",") if p]
    if not pairs or any(p not in PAIR_METHODS for p in pairs) or len(set(pairs)) != len(pairs):
        raise S31Error(f"--pairs must be w, h or w,h, not {text!r}")
    return tuple(p for p in PAIR_METHODS if p in pairs)


def plan_all(pairs):
    out = []
    for u in units_of(pairs):
        out += [cond_line(u, p) for p in START] if isinstance(u, Cond) else [dref_line(u.method)]
    return out


# ----------------------------------------------------------------------------- git, stage 2's verdict, the clock

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def repo_path(path, repo):
    """path (absolute, or relative to the current directory) relative to the repository root."""
    p = Path(path)
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    try:
        return p.relative_to(Path(repo).resolve())
    except ValueError:
        raise S31Error(f"{path} is not inside the repository {repo}")


def check_s2(path, repo=None):
    """(pairs whose to_stage3 is true, SHA-256) of stage 2's verdict (V5, U13); S31Error unless the file is tracked by
    git and unchanged against HEAD and at least one pair goes on."""
    repo = Path(repo or REPO)
    rel = repo_path(path, repo)
    if git(repo, "ls-files", "--error-unmatch", "--", str(rel)).returncode != 0:
        raise S31Error(f"{rel} is not tracked by git; stage 2's verdict is read only from a committed file (V5)")
    res = git(repo, "diff", "--quiet", "HEAD", "--", str(rel))
    if res.returncode != 0:
        raise S31Error(f"{rel} differs from HEAD (git diff exit {res.returncode}); stage 2's verdict is read only as "
                       "committed (V5)")
    full = repo / rel
    try:
        data = json.loads(full.read_text())
    except (OSError, ValueError) as e:
        raise S31Error(f"{rel} cannot be read: {type(e).__name__}: {e}")
    got = data.get("pairs") if isinstance(data, dict) else None
    pairs = tuple(p for p in PAIR_METHODS if isinstance(got, dict) and isinstance(got.get(p), dict)
                  and got[p].get("to_stage3") is True)
    if not pairs:
        raise S31Error(f"no pair of {rel} has to_stage3 true; stage 3-1 is not submitted (U13)")
    return pairs, sha256_file(full)


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def deadline():
    return datetime.datetime.fromisoformat(DEADLINE)


def deadline_passed(now):
    return now > deadline()


# ----------------------------------------------------------------------------- the queue

class QJob(NamedTuple):
    job_id: str
    name: str
    state: str
    comment: str
    test: str | None  # the test of a stage 3-1 job (is_s31_test), else None
    method: str | None
    batch: int | None


def parse_queue(text):
    """[QJob] of squeue -o "%i|%j|%T|%k" lines; S31Error if a line, or the comment of a stage 3-1 job, cannot be read
    (then the job's condition and point cannot be told)."""
    jobs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split("|", 3)]
        if len(parts) != 4:
            raise S31Error(f"the squeue line {line!r} cannot be read")
        jid, name, state, comment = parts
        test = name[len(JOB_PREFIX):] if name.startswith(JOB_PREFIX) else None
        if not CL.is_s31_test(test):
            jobs.append(QJob(jid, name, state, comment, None, None, None))
            continue
        words = comment.split()
        if (len(words) != 4 or words[1] not in CL.PAIR_OF or not re.fullmatch(r"B[1-9][0-9]*", words[2])
                or words[3] != test):
            raise S31Error(f"the queued job {jid} {name} has the comment {comment!r}, not '<HEAD> <method> B<B> "
                           f"{test}'; its condition and point cannot be told")
        jobs.append(QJob(jid, name, state, comment, test, words[1], int(words[2][1:])))
    return jobs


def read_queue():
    """[QJob] of this user's jobs; S31Error if squeue cannot tell (spec 14-4 sec. 7: then nothing is decided)."""
    user = os.environ.get("USER") or getpass.getuser()
    try:
        res = subprocess.run(["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%k"], capture_output=True, text=True)
    except OSError as e:
        raise S31Error(f"squeue cannot be run ({type(e).__name__}: {e}); the stage 3-1 jobs in the queue are unknown")
    if res.returncode != 0:
        raise S31Error(f"squeue -u {user} failed (exit {res.returncode}: {res.stderr.strip()}); the stage 3-1 jobs in "
                       "the queue are unknown")
    return parse_queue(res.stdout)


# ----------------------------------------------------------------------------- the points (spec 14-4 sec. 7)

class PointResult(NamedTuple):
    state: str
    run: dict | None  # the run used, if any
    why: str  # never a loss value (V3)
    value: Fraction | None  # final_val_loss_text of a usable run
    # (run, state, why) of every counted run whose job is not queued, the used one and those left out (run_state),
    # so that a pair stops on any of them (D4, U9; spec 14-4 revision 1, R1)
    counted: tuple = ()


def not_usable(rec):
    """Why the run is not a usable point (empty if it is): status complete, run_check_ok, code_in_log_matches, K rows
    of the matrix record, the tree not changed, a final value that can be read."""
    K = rec.get("train_steps")
    why = []
    if rec.get("status") != "complete":
        why.append(f"status {rec.get('status')}")
    if rec.get("run_check_ok") is not True:
        why.append(f"run_check_ok {rec.get('run_check_ok')!r}")
    if rec.get("code_in_log_matches") is not True:
        why.append(f"code_in_log_matches {rec.get('code_in_log_matches')!r}")
    if rec.get("matrix_rows") != K:
        why.append(f"matrix_rows {rec.get('matrix_rows')!r}, not {K}")
    if rec.get("tree_changed") is True:
        why.append(f"tree_changed ({rec.get('tree_changed_note')})")
    try:
        if not math.isfinite(Fraction(rec.get("final_val_loss_text"))):
            why.append("final_val_loss_text is not finite")
    except (TypeError, ValueError, ZeroDivisionError):
        why.append("final_val_loss_text cannot be read as a number")
    return why


def run_facts(rec, repo):
    """(reached step K, diverged) of a run whose job is not in the queue; S31Error, so that no choice is made (spec 14-4
    sec. 7, the choice's 4: ask the user), if neither shows and something that should be there cannot be read, or if
    the ledger does not mark it diverged and its Track 3 log cannot tell whether it did (revision 1, R6), step K reached
    or not: a log that cannot be read, or none for a run that reached step K (its step K val line is written there)."""
    st = CL.step_k_state(rec, repo)
    marked = rec.get("diverged") is True
    diverged = marked or (st.log is not None and bool(st.log.nonfinite))
    reached = bool(st.where)
    if not reached and not diverged and st.unreadable:
        raise S31Error(f"{rec['run_id']}: {'; '.join(st.unreadable)}; whether it reached step {rec.get('train_steps')} "
                       "or diverged cannot be told, so no choice is made: ask the user (spec 14-4 sec. 7)")
    if not marked and (st.log is None or (reached and not st.log.logs)):
        why = next((u for u in st.unreadable if u.startswith("the Track 3 log")), None) if st.log is None else (
            f"its run directory {rec.get('work_dir')} has no Track 3 log although it reached step "
            f"{rec.get('train_steps')}")
        raise S31Error(f"{rec['run_id']}: {why}; its ledger's diverged is {rec.get('diverged')!r}, so whether it "
                       "diverged cannot be told, so no choice is made: ask the user (spec 14-4 sec. 7, revision 1 R6)")
    return reached, diverged


def run_state(rec, facts):
    """(state, why) of one counted run whose job is not in the queue, facts its run_facts (spec 14-4 sec. 7): usable,
    diverged, check_failed, unusable, or None if it did not reach step K and did not diverge (the point tells retryable
    or exhausted). why never holds a loss value (V3): run_check_note is made of track3_cmp_run_check.py's reasons and
    train-finish's, which name steps, counts, settings and files only."""
    reached, diverged = facts
    bad = not_usable(rec)
    if not bad:
        return "usable", ""
    if diverged and rec.get("tree_changed") is not True:
        why = "diverged (the ledger's mark, or NaN or Inf in its Track 3 log)"
        if rec.get("run_check_ok") is False:
            why += f"; run_check_ok false: {rec.get('run_check_note')}"  # revision 1, R7
        return "diverged", why
    if reached and rec.get("run_check_ok") is False:
        return "check_failed", f"reached step K, run_check_ok false: {rec.get('run_check_note')}"
    if reached or diverged:
        what = "reached step K" if reached else "diverged with the tree changed"
        return "unusable", f"{what}, but {'; '.join(bad)}"
    return None, ""


def check_counted(rec):
    """V9: a counted run ran on Bridges-2 with stage 3's code; else an inconsistency of the implementation or the
    environment, and nothing is chosen (ask the user)."""
    if rec.get("cluster") != CL.CLUSTER:
        raise S31Error(f"{rec['run_id']} ran on cluster {rec.get('cluster')!r}, not {CL.CLUSTER}; no choice is made, "
                       "ask the user (V9)")
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    differ = sorted(p for p, sha in CL.TRAIN_CODE_SHA256_S3.items() if code.get(p) != sha)
    if differ:
        raise S31Error(f"{rec['run_id']}: code_sha256 of {', '.join(differ)} is not TRAIN_CODE_SHA256_S3's; no choice "
                       "is made, ask the user (V9)")


class Book:
    """The runs used and left out while the points are told."""

    def __init__(self):
        self.excluded, self.accounted = [], set()

    def exclude(self, rec, why):
        if rec["run_id"] not in self.accounted:
            self.accounted.add(rec["run_id"])
            self.excluded.append(dict(run_id=rec["run_id"], job_id=rec.get("job_id"), reason=why))

    def use(self, rec):
        self.accounted.add(rec["run_id"])


def eval_point(tid, gen, qjobs, queued_ids, repo, book):
    """PointResult of one point from the runs of its condition's (or dref method's) current generation."""
    mine = [r for r in gen if r.get("test") == tid.test and not SL.is_invalid(r)]
    counted = []
    for r in mine:
        if CL.ledger_train_id(r) == tid:
            counted.append(r)
        else:
            book.exclude(r, f"its identity {tuple(CL.ledger_train_id(r))} is not the point's {tuple(tid)}")
    for r in counted:
        check_counted(r)
    counted.sort(key=lambda r: int(r["job_id"]))
    facts = {r["run_id"]: None if r["job_id"] in queued_ids else run_facts(r, repo) for r in counted}
    told = tuple((r, *run_state(r, facts[r["run_id"]])) for r in counted if facts[r["run_id"]] is not None)
    kept = []
    for r in counted:
        f = facts[r["run_id"]]
        if f is not None and not any(f) and any(int(x["job_id"]) > int(r["job_id"]) for x in counted):
            book.exclude(r, "a later run of the same point exists (a retry or a duplicate); it did not reach step K "
                            "and did not diverge (spec 14-4 sec. 7)")
        else:
            kept.append(r)
    for r in kept[1:]:
        book.exclude(r, f"duplicate: {kept[0]['run_id']} of the same point has the smallest job id (spec 14-4 sec. 7, "
                        "the review's S1)")
    jobs = [q.job_id for q in qjobs if (q.method, q.batch, q.test) == (tid.cmp_method, tid.batch_tokens, tid.test)]
    if not kept:
        if jobs:
            return PointResult("waiting", None, f"job {', '.join(jobs)} of the point is in the queue", None)
        return PointResult("absent", None, "no counted run and no queued job", None)
    used = kept[0]
    book.use(used)
    f = facts[used["run_id"]]
    if f is None:
        return PointResult("waiting", used, f"its job {used['job_id']} is in the queue", None, told)
    state, why = run_state(used, f)
    if state == "usable":
        return PointResult("usable", used, "", Fraction(used["final_val_loss_text"]), told)
    if state is not None:
        return PointResult(state, used, why, None, told)
    if jobs:
        return PointResult("waiting", used, f"it did not reach step K; job {', '.join(jobs)} of the point is in the "
                                            "queue", None, told)
    same = sorted((r for r in gen if CL.ledger_train_id(r) == tid), key=lambda r: int(r["job_id"]))
    names = ", ".join(r["run_id"] for r in same)
    if len(same) <= CL.MAX_RETRIES:
        why = (f"did not reach step K and did not diverge; {len(same)} of at most {CL.MAX_RETRIES + 1} runs of the "
               f"point in the generation ({names})")
        return PointResult("retryable", used, why, None, told)
    return PointResult("exhausted", used, f"the same point ran {len(same)} times in the generation and none reached "
                                          f"step K ({names}); at most {CL.MAX_RETRIES + 1} (U12)", None, told)


def generation_of(runs, method, repo, what):
    """(runs of the current generation, since) as track3_cmp_ledger.train_generation counts it, over runs."""
    counted = CL.counted_invalid(runs, method, repo)
    if not counted:
        return runs, None
    try:
        last = CL.latest_mark(counted, what)
    except LedgerError as e:
        raise S31Error(str(e))
    t = CL.epoch_of(last["invalidated_at"])
    return [r for r in runs if CL.started_after(r, t)], last["invalidated_at"]


def eval_cond(c, runs, ledger_dir, qjobs, queued_ids, repo, book):
    try:
        gen, since = CL.s31_generation(ledger_dir, c.key, repo)
    except LedgerError as e:
        raise S31Error(str(e))
    ids = {r["run_id"] for r in gen}
    tests = {test_name(c.beta, p) for p in POINTS}
    for r in runs:
        if CL.s31_condition(r) == c.key and not SL.is_invalid(r):
            if r["run_id"] not in ids:
                book.exclude(r, f"not in the condition's current generation (it began after {since}; spec 14-4 sec. 6)")
            elif r.get("test") not in tests:
                book.exclude(r, f"its test {r.get('test')} is not one of {c.name} (its mu is {r.get('mu')!r})")
    return {p: eval_point(point_tid(c, p), gen, qjobs, queued_ids, repo, book) for p in POINTS}


def eval_dref(d, runs, qjobs, queued_ids, repo, book):
    mine = [r for r in runs if r.get("test") == DREF_TEST and r.get("cmp_method") == d.method]
    gen, since = generation_of(mine, d.method, repo, "the dref runs' generation cannot be counted")
    ids = {r["run_id"] for r in gen}
    for r in mine:
        if not SL.is_invalid(r) and r["run_id"] not in ids:
            book.exclude(r, f"not in the current generation of {d.name} (it began after {since})")
    return {"dref": eval_point(dref_tid(d.method), gen, qjobs, queued_ids, repo, book)}


def choose(vals):
    """The point of the first 3 (spec 14-4 sec. 7, the choice's 5): of n1 and p1, those below the centre by more than
    THRESHOLD, the lower (a tie: n1, the lower lr, V2); else the centre. vals: {point: Fraction, None if diverged}."""
    c = vals["c"]
    lower = [p for p in ("n1", "p1") if vals[p] is not None and (c is None or c - vals[p] > THRESHOLD)]
    if not lower:
        return "c"
    best = min(vals[p] for p in lower)
    return next(p for p in ("n1", "p1") if p in lower and vals[p] == best)


def mark_of(c, pts, stopped, deadline_mode):
    """{mark, selected, m, reason} of a condition (spec 14-4 sec. 7; D1, D3, U9-U12, V2); stopped: why the pair stops
    at this condition (empty if it does not)."""
    st = {p: pts[p].state for p in POINTS}

    def out(mark, why, selected=None):
        m = float(mults(c.method)[selected]) if selected else None
        return dict(mark=mark, selected=selected, m=m, reason=why)

    if stopped:
        return out("stopped", "the pair is stopped here (U9, D4): " + "; ".join(stopped))
    first = {p: st[p] for p in START}
    if not deadline_mode:
        bad = [p for p in POINTS if st[p] == "unusable"]
        if bad:
            return out("needs_rerun", f"unusable point(s) {', '.join(bad)}: rerun all the condition's points after a "
                                      "revision record, the earlier runs marked invalid (D3)")
        gone = [p for p in START if st[p] == "exhausted"]
        if gone:
            return out("incomplete", f"first point(s) {', '.join(gone)} ran 3 times without reaching step K; ask the "
                                     "user (U12)")
        if not all(s in ("usable", "diverged") for s in first.values()):
            return out("waiting", "first points: " + ", ".join(f"{p} {s}" for p, s in first.items()))
    elif not all(s in ("usable", "diverged") for s in first.values()):
        return out("incomplete", "after the deadline, a first point is neither usable nor diverged (D1): " + ", ".join(
            f"{p} {s}" for p, s in first.items()))
    if all(s == "diverged" for s in first.values()):
        return out("unselectable", "the first 3 points all diverged (the choice's 6): ask the user")
    vals = {p: pts[p].value if st[p] == "usable" else None for p in POINTS}
    pick = choose(vals)
    if pick == "c":
        return out("inside", "the centre is chosen", "c")
    o = OUTER[pick]
    if st[o] in ("usable", "diverged"):
        if st[o] == "usable" and vals[pick] - vals[o] > THRESHOLD:
            return out("edge", f"{pick} was chosen and its outer point {o} is lower by more than THRESHOLD (U10, "
                               "U11)", o)
        return out("inside", f"{pick} was chosen and its outer point {o} is not lower by more than THRESHOLD (U10)",
                   pick)
    if st[o] == "exhausted":
        rid = pts[o].run["run_id"] if pts[o].run else "-"
        return out("edge_not_extended", f"{pick} was chosen; its outer point {o} ran 3 times and none ran to its end "
                                        f"({rid}; spec 14-4 sec. 7 as revised 2026-11-05 11:0x EST)", pick)
    if deadline_mode:
        return out("edge_not_extended", f"{pick} was chosen; after the deadline its outer point {o} is {st[o]} (D1)",
                   pick)
    return out("needs_ext", f"{pick} was chosen; its outer point {o} is {st[o]} (D5: ext submits it)", pick)


class Evaluation(NamedTuple):
    pairs: tuple
    points: dict  # Cond or Dref: {point: PointResult}
    marks: dict  # Cond: mark_of(...)
    stopped: dict  # pair: [why]
    excluded: list
    queue: list  # the stage 3-1 jobs (QJob) in the queue, dref included
    now: datetime.datetime
    runs: list  # every stage 3-1 ledger read

    def used(self):
        return [pt.run for pts in self.points.values() for pt in pts.values() if pt.run is not None]


def stage31_runs(ledger_dir):
    return [r for r in CL.train_runs(ledger_dir, valid_only=False)
            if r.get("stage") == STAGE and CL.is_s31_test(r.get("test"))]


def evaluate(ledger_dir, pairs, queue, now, repo=None):
    """Every point's state and every condition's mark of the given pairs (spec 14-4 sec. 7)."""
    check_constants()
    repo = Path(repo or REPO)
    runs = stage31_runs(ledger_dir)
    qjobs = [q for q in queue if q.test is not None]
    queued_ids = {q.job_id for q in queue}
    book = Book()
    points = {}
    for u in units_of(pairs):
        if isinstance(u, Cond):
            points[u] = eval_cond(u, runs, ledger_dir, qjobs, queued_ids, repo, book)
        else:
            points[u] = eval_dref(u, runs, qjobs, queued_ids, repo, book)
    # D4 and U9 over every counted run of the current generation, the used one and those left out as duplicates (spec
    # 14-4 revision 1, R1; stage 2's stops() looks at every valid run too)
    stopped, stops = {}, {}
    for u, pts in points.items():
        for p, pt in pts.items():
            for rec, state, _ in pt.counted:
                left = "" if pt.run is not None and rec["run_id"] == pt.run["run_id"] else " (left out as a duplicate)"
                if state == "check_failed":
                    why = f"{u.name} {p}: {rec['run_id']}{left} reached step K and its record check did not pass (D4)"
                elif (state == "diverged" and p == "c" and isinstance(u, Cond) and u.beta == BASE_BETA
                      and u.method in DANG_METHODS):
                    why = f"{u.name} c: {rec['run_id']}{left} diverged (U9)"
                else:
                    continue
                stopped.setdefault(u.pair, []).append(why)
                stops.setdefault(u, []).append(why)
    passed = deadline_passed(now)
    marks = {}
    for u, pts in points.items():
        if isinstance(u, Cond):
            busy = any((q.method, q.batch, CL.s31_beta(q.test)) == (u.method, u.batch, u.beta) for q in qjobs)
            marks[u] = mark_of(u, pts, stops.get(u, []), passed and not busy)
    for r in runs:
        if not SL.is_invalid(r) and r["run_id"] not in book.accounted:
            book.exclude(r, "not a point of the conditions and dref runs looked at (its pair is not given, or its "
                            "identity is no point's)")
    return Evaluation(tuple(pairs), points, marks, stopped, book.excluded, qjobs, now, runs)


# ----------------------------------------------------------------------------- 3-2 and 3-3 (spec 14-4 sec. 7)

INTERP = {262144: (131072, 524288), 1048576: (524288, 2097152)}  # the batches between those tried


def _gm(a, b):
    return None if a is None or b is None else math.sqrt(a * b)


def multiplier(method, beta, batch, msel):
    """(m, how, sources) of a method, beta and batch (todo12.md stage 3-1, "3-2・3-3への移し方"): tested, the geometric
    mean of the neighbours' multipliers (the base beta at 1/2x and 2x; muonw's and muonh's other betas at 2x, E3), or
    from_beta, m_base(b) x m_beta(1x) / m_base(1x) (reading 3 of the plan's sentence). msel: {Cond: m} of the decided
    conditions; m is None where a source is not decided."""
    c = Cond(method, batch, beta)
    if c in CONDITION_SET:
        return msel.get(c), "tested", [c]
    if batch in INTERP and (beta == BASE_BETA or (method in DANG_METHODS and batch == 1048576)):
        lo, hi = (multiplier(method, beta, b, msel) for b in INTERP[batch])
        return _gm(lo[0], hi[0]), "interpolated", lo[2] + hi[2]
    base_b = multiplier(method, BASE_BETA, batch, msel)
    beta_1x = multiplier(method, beta, BETA_BATCH, msel)
    base_1x = multiplier(method, BASE_BETA, BETA_BATCH, msel)
    parts = (base_b[0], beta_1x[0], base_1x[0])
    m = None if None in parts else parts[0] * parts[1] / parts[2]
    return m, "from_beta", list(dict.fromkeys(base_b[2] + beta_1x[2] + base_1x[2]))


def lr_table(ev, flagged):
    """The table of every pair, method, beta and batch (spec 14-4 sec. 7); flagged: {(pair, batch)} of E4."""
    msel = {c: mk["m"] for c, mk in ev.marks.items() if mk["mark"] in DECIDED}
    entries, withheld = [], []
    for pair in ev.pairs:
        if pair in ev.stopped:
            withheld.append(dict(pair=pair, why="pair_stopped: " + "; ".join(ev.stopped[pair])))
            continue
        for method in PAIR_METHODS[pair]:
            for beta in BETAS:
                for b in ALL_BATCHES:
                    m, how, srcs = multiplier(method, beta, b, msel)
                    undecided = [f"{s.name} {ev.marks[s]['mark']}" for s in srcs if ev.marks[s]["mark"] not in DECIDED]
                    marks = sorted({ev.marks[s]["mark"] for s in srcs} & {"edge", "edge_not_extended"})
                    entries.append(dict(
                        pair=pair, method=method, beta=beta, batch=b, how=how,
                        m=None if undecided else repr(m), lr=None if undecided else center(method, b) * m,
                        centre=center(method, b), marks=marks,
                        needs_setting_check=any((pair, x) in flagged for x in {b, *(s.batch for s in srcs)}),
                        sources=[s.name for s in srcs],
                        reason=("from " + ", ".join(undecided)) if undecided else None))
    return entries, withheld


def muon1_fixed(entries):
    """Muon1's fixed-lr curves (the plan's 3-3): the base beta's batches whose m is not 1."""
    rows = [e for e in entries if e["method"] == "muon1" and e["beta"] == BASE_BETA]
    return dict(batches=[dict(batch=e["batch"], m=e["m"], how=e["how"]) for e in rows
                         if e["m"] is not None and float(e["m"]) != 1.0],
                undetermined=[e["batch"] for e in rows if e["m"] is None])


def e5_list(ev):
    """E5: the conditions whose m at 524288 with beta 0.975 or 0.929 is not the base beta's m at 524288; none of a
    stopped pair, whose values are not given (as the lr table)."""
    out, undetermined = [], []
    for c, mk in ev.marks.items():
        if c.batch != BETA_BATCH or c.beta == BASE_BETA or c.pair in ev.stopped:
            continue
        base = ev.marks.get(Cond(c.method, BETA_BATCH, BASE_BETA))
        if base is None or mk["mark"] not in DECIDED or base["mark"] not in DECIDED:
            undetermined.append(c.name)
        elif mk["m"] != base["m"]:
            out.append(dict(condition=c.name, m_beta=repr(mk["m"]), m_base=repr(base["m"])))
    return dict(differs=out, undetermined=undetermined)


def e4_checks(ev, complete):
    """E4 (and U14's record): muonw's and muonh's lr95c runs at 1/4x and 1x and dref runs at 4x against Dang et al.'s
    values (the table's ref_val_loss). ([{pair, batch}] needing the check, [rows]); values only when complete (V3)."""
    needed, rows = [], []
    for m in DANG_METHODS:
        pair = CL.PAIR_OF[m]
        if pair not in ev.pairs:
            continue
        table = H.TABLE_W if pair == "w" else H.TABLE_H
        for b, unit, point in ((131072, Cond(m, 131072, BASE_BETA), "c"), (524288, Cond(m, 524288, BASE_BETA), "c"),
                               (DREF_B, Dref(m), "dref")):
            pt = ev.points[unit][point]
            dang = Fraction(repr(table[(SETTING, b)].ref_val_loss))
            row = dict(pair=pair, method=m, batch=b, run=unit.name + ("" if point == "dref" else f" {point}"),
                       run_id=pt.run["run_id"] if pt.run else None, state=pt.state)
            if pt.state == "waiting":
                row.update(check="waiting", reason=pt.why)
            elif pt.state != "usable":
                row.update(check="dang_check_unavailable", reason=f"the run is {pt.state}: {pt.why}")
            else:
                d = pt.value - dang
                need = d * d / 2 >= E4_BOUND
                row.update(check="dang_check_needed" if need else "within", reason=None)
                if need:
                    needed.append(dict(pair=pair, batch=b))
                if complete:
                    row.update(ours=pt.run["final_val_loss_text"], dang=repr(table[(SETTING, b)].ref_val_loss),
                               diff=str(d), diff_float=float(d))
            rows.append(row)
    return needed, rows


def recorded_only(c, pts):
    """V8 (recorded only, never used by the choice): the lowest point without the threshold, and whether the centre was
    the worst of the first 3 (a diverged point counts as worse than any finite one)."""
    vals = {p: pts[p].value for p in POINTS if pts[p].state == "usable"}
    lowest = sorted(p for p in vals if vals[p] == min(vals.values())) if vals else []
    first = {p: pts[p].state for p in START}
    worst = None
    if all(s in ("usable", "diverged") for s in first.values()):
        inf = [p for p in START if first[p] == "diverged"]
        if "c" in inf:
            worst = len(inf) == 1
        else:
            worst = not inf and all(vals["c"] > vals[p] for p in ("n1", "p1"))
    return dict(lowest_without_threshold=lowest, centre_was_worst=worst)


# ----------------------------------------------------------------------------- what the submit script and the user ask

def blocked_units(ev, ledger_dir, repo=None):
    """{unit: why} not to submit (spec 14-4 sec. 6 and 7): conditions whose generation blocks them, dref runs whose
    method train-blocked names for the test dref, and every condition and dref run of a stopped pair."""
    repo = Path(repo or REPO)
    out = {}
    try:
        for key, why in CL.s31_blocked(ledger_dir, repo).items():
            out[BY_KEY.get(key, key)] = why
        for m, why in CL.train_blocked(ledger_dir, STAGE, DREF_TEST, repo).items():
            out[Dref(m)] = why
    except LedgerError as e:
        raise S31Error(str(e))
    for pair, whys in ev.stopped.items():
        for u in units_of((pair,)):
            out.setdefault(u, f"pair {pair} is stopped (U9, D4): {'; '.join(whys)}")
    return out


def unit_name(u):
    return u.name if isinstance(u, (Cond, Dref)) else repr(u)


def unit_lines(u):
    """[(point, plan line)] of plan-all for a unit."""
    if isinstance(u, Cond):
        return [(p, cond_line(u, p)) for p in START]
    return [("dref", dref_line(u.method))]


def rerun_note(c, mk):
    """Why nothing of a needs_rerun condition is submitted (spec 14-4 revision 1, R8): D3 marks every run of it invalid
    after a revision record and submits its points anew; a job before that is a wasted run, and while it is queued
    invalidate refuses the condition (V4)."""
    return (f"{c.name}: nothing submitted: needs_rerun ({mk['reason']}); after the revision record and the invalid "
            "marks its points are submitted anew with missing (D3)")


def plan_missing(ev, blocked, ledger_dir, repo=None):
    """(lines, notes): the points of plan-all with no counted run and no queued job (absent), out of blocked units and
    needs_rerun conditions; a point whose identity already ran 3 times in its generation is left out too
    (train-precheck would refuse it)."""
    lines, notes = [], []
    for u in units_of(ev.pairs):
        if u in blocked:
            notes.append(f"{unit_name(u)}: nothing submitted: {blocked[u]}")
            continue
        if isinstance(u, Cond) and ev.marks[u]["mark"] == "needs_rerun":
            notes.append(rerun_note(u, ev.marks[u]))
            continue
        for p, line in unit_lines(u):
            if ev.points[u][p].state != "absent":
                continue
            tid = point_tid(u, p) if isinstance(u, Cond) else dref_tid(u.method)
            try:
                CL.train_precheck(ledger_dir, tid, None, repo=Path(repo or REPO))
            except LedgerError as e:
                notes.append(f"{line}: not submitted: {e}")
                continue
            lines.append(line)
    return lines, notes


def plan_ext(ev, blocked):
    """(lines, notes): the outer point of each needs_ext condition whose outer point has no counted run and no queued
    job (D5: all of them, none chosen)."""
    lines, notes = [], []
    for c in (u for u in units_of(ev.pairs) if isinstance(u, Cond)):
        mk = ev.marks[c]
        if mk["mark"] == "needs_rerun":
            notes.append(rerun_note(c, mk))
        if mk["mark"] != "needs_ext":
            continue
        if c in blocked:
            notes.append(f"{c.name}: its outer point is not submitted: {blocked[c]}")
            continue
        o = OUTER[mk["selected"]]
        pt = ev.points[c][o]
        if pt.state == "absent":
            lines.append(cond_line(c, o))
        else:
            notes.append(f"{c.name} {o}: {pt.state}, not submitted here ({pt.why})")
    return lines, notes


def plan_retry(ev, blocked, job):
    """The plan line of job's stage 3-1 run, to submit again with --retry-of-job; S31Error if it is not one, its pair is
    not given, its unit is blocked or a job of the point is queued."""
    recs = [r for r in ev.runs if r.get("job_id") == str(job) and not SL.is_invalid(r)]
    if len(recs) != 1:
        raise S31Error(f"job {job} has {len(recs)} valid stage 3-1 ledgers (1 expected)")
    rec = recs[0]
    if rec["test"] == DREF_TEST:
        u, p, tid, line = Dref(rec["cmp_method"]), "dref", dref_tid(rec["cmp_method"]), dref_line(rec["cmp_method"])
    else:
        u = BY_KEY.get(CL.s31_condition(rec))
        if u is None:
            raise S31Error(f"{rec['run_id']} is not a run of a stage 3-1 condition")
        p = S31_TEST.fullmatch(rec["test"])[2]
        tid, line = point_tid(u, p), cond_line(u, p)
    if u.pair not in ev.pairs:
        raise S31Error(f"{rec['run_id']} is of pair {u.pair}, which is not given (--pairs)")
    if CL.ledger_train_id(rec) != tid:
        raise S31Error(f"{rec['run_id']}: its identity is not the point's; ask the user")
    if u in blocked:
        raise S31Error(f"{unit_name(u)}: not retried: {blocked[u]}")
    if isinstance(u, Cond) and ev.marks[u]["mark"] == "needs_rerun":
        raise S31Error(f"not retried: {rerun_note(u, ev.marks[u])}")
    pt = ev.points[u][p]
    if pt.state == "waiting":
        raise S31Error(f"{unit_name(u)} {p}: {pt.why}; wait for it to end")
    return line


def status_lines(ev, ledger_dir):
    out = [f"pairs {','.join(ev.pairs)}; deadline {DEADLINE} ({'passed' if deadline_passed(ev.now) else 'not passed'});"
           f" THRESHOLD {THRESHOLD} (confirmed: {THRESHOLD_CONFIRMED}); no loss value is shown (V3)"]
    for pair in ev.pairs:
        if pair not in ev.stopped:
            out.append(f"pair {pair}: going on")
            continue
        out.append(f"pair {pair}: STOPPED (U9, D4): {'; '.join(ev.stopped[pair])}")
        mine = [q for q in ev.queue if CL.PAIR_OF[q.method] == pair]
        pend = [q.job_id for q in mine if q.state == "PENDING"]
        if pend:
            out.append(f"  PENDING stage 3-1 jobs of pair {pair}: {' '.join(pend)}; the user cancels them (D4, "
                       f"protocol 13.3; this script cancels nothing): scancel {' '.join(pend)}")
        else:
            out.append(f"  no PENDING stage 3-1 job of pair {pair}")
        running = [f"{q.job_id} ({q.state})" for q in mine if q.state != "PENDING"]
        if running:
            out.append(f"  started jobs of pair {pair}: {', '.join(running)}: they run to their end and are not used "
                       "until the cause is known (D4)")
    for u in units_of(ev.pairs):
        pts = ev.points[u]
        if isinstance(u, Dref):
            pt = pts["dref"]
            out.append(f"{u.name}: {pt.state} {pt.run['run_id'] if pt.run else '-'}"
                       + (f" ({pt.why})" if pt.why else ""))
            continue
        mk = ev.marks[u]
        sel = f", point {mk['selected']} (x{mults(u.method)[mk['selected']]})" if mk["selected"] else ""
        out.append(f"{u.name}: {mk['mark']}{sel}: {mk['reason']}")
        for p in POINTS:
            pt = pts[p]
            if p in START or pt.state != "absent":
                out.append(f"    {p} x{mults(u.method)[p]}: {pt.state} {pt.run['run_id'] if pt.run else '-'}"
                           + (f" ({pt.why})" if pt.why else ""))
    for c, mk in ev.marks.items():
        if mk["mark"] != "needs_rerun":
            continue
        jobs = sorted({r["job_id"] for r in ev.runs if CL.s31_condition(r) == c.key and not SL.is_invalid(r)}, key=int)
        out.append(f"needs_rerun {c.name}: after a revision record, every valid run of the condition is marked invalid "
                   "(D3) and missing submits its points anew; the commands:")
        out += [f"    $PROJECT/envs/soap/bin/python scripts/track3_cmp_ledger.py invalidate --job {j} --reason "
                f"'<why, with the revision record>' --ledger-dir {ledger_dir}" for j in jobs]
    out += [f"excluded {x['run_id']}: {x['reason']}" for x in ev.excluded]
    out.append("stage 3-1 jobs in the queue: " + (", ".join(f"{q.job_id} {q.name} {q.state}" for q in ev.queue)
                                                  or "none"))
    return out


def ledger_lines(ledger_dir):
    return [f"{'invalid' if SL.is_invalid(r) else 'valid'} {r.get('job_id')} {r.get('cmp_method')} "
            f"{r.get('batch_tokens')} {r.get('test')} {r.get('status')} {r.get('run_id')}"
            for r in sorted(stage31_runs(ledger_dir), key=lambda r: int(r.get("job_id") or 0))]


def blocked_lines(blocked):
    return [f"{unit_name(u)} {why}" for u, why in blocked.items()]


def ledger_sha(ledger_dir, run_id):
    return sha256_file(Path(ledger_dir) / f"{run_id}.json")


def check_script_unchanged(ev, repo):
    """V9 (the review's S3): this file is the same at every used run's commit and in the working tree, so that the runs
    are chosen with the threshold and the rules they were submitted under."""
    if git(repo, "ls-files", "--error-unmatch", "--", SCRIPT).returncode != 0:
        raise S31Error(f"{SCRIPT} is not tracked by git")
    res = git(repo, "diff", "--quiet", "HEAD", "--", SCRIPT)
    if res.returncode != 0:
        raise S31Error(f"{SCRIPT} in the working tree differs from HEAD (git diff exit {res.returncode}); nothing is "
                       "chosen (V9)")
    for commit in sorted({r.get("commit") for r in ev.used()}, key=str):
        res = git(repo, "diff", "--quiet", str(commit), "HEAD", "--", SCRIPT)
        if res.returncode == 1:
            raise S31Error(f"{SCRIPT} at HEAD differs from the commit {commit} a used run ran from; the threshold and "
                           "the rules must be those the runs were submitted under (V9); nothing is chosen")
        if res.returncode != 0:
            raise S31Error(f"{SCRIPT} cannot be compared with commit {commit!r} (git diff exit {res.returncode}: "
                           f"{res.stderr.strip()})")


def script_commit(repo):
    res = git(repo, "rev-parse", "HEAD")
    return res.stdout.strip() if res.returncode == 0 else None


def select(ledger_dir, s2_verdict, out, repo=None, queue=None, now=None):
    """Spec 14-4 sec. 7: the output (never overwritten) and the lines to show (no loss value)."""
    repo = Path(repo or REPO)
    out = Path(out)
    if out.exists():
        raise S31Error(f"{out} exists; the output is never overwritten")
    pairs, s2_sha = check_s2(s2_verdict, repo)
    ev = evaluate(ledger_dir, pairs, read_queue() if queue is None else queue, now or now_utc(), repo)
    check_script_unchanged(ev, repo)
    complete = not ev.queue and not any(mk["mark"] in UNDECIDED for mk in ev.marks.values())
    needed, e4 = e4_checks(ev, complete)
    flagged = {(x["pair"], x["batch"]) for x in needed}
    entries, withheld = lr_table(ev, flagged)
    conds = []
    for c in (u for u in units_of(pairs) if isinstance(u, Cond)):
        mk, pts = ev.marks[c], ev.points[c]
        row = dict(condition=c.name, pair=c.pair, method=c.method, batch=c.batch, beta=c.beta, mu=BETAS[c.beta],
                   K=K_S31[c.batch], centre=center(c.method, c.batch), mark=mk["mark"], selected=mk["selected"],
                   m=None if mk["m"] is None else repr(mk["m"]), reason=mk["reason"],
                   points={p: dict(mult=mults(c.method)[p], state=pts[p].state, why=pts[p].why,
                                   run_id=pts[p].run["run_id"] if pts[p].run else None) for p in POINTS})
        if complete:
            for p in POINTS:
                if pts[p].state == "usable":
                    row["points"][p]["value"] = pts[p].run["final_val_loss_text"]
            row["recorded_only"] = recorded_only(c, pts)
        conds.append(row)
    used = ev.used()
    data = dict(
        spec="14-4 sec. 7", todo="todo12.md stage 3-1",
        script=dict(path=SCRIPT, commit=script_commit(repo), sha256=sha256_file(repo / SCRIPT)),
        inputs=dict(ledger_dir=str(ledger_dir), s2_verdict=dict(path=str(s2_verdict), sha256=s2_sha, pairs=list(pairs)),
                    runs=[dict(run_id=r["run_id"], ledger_sha256=ledger_sha(ledger_dir, r["run_id"])) for r in used]),
        threshold=str(THRESHOLD), threshold_confirmed=THRESHOLD_CONFIRMED, deadline=DEADLINE,
        now=ev.now.isoformat(), deadline_passed=deadline_passed(ev.now), complete=complete,
        queued_stage31_jobs=[dict(job_id=q.job_id, name=q.name, state=q.state) for q in ev.queue],
        pairs={p: dict(stopped=p in ev.stopped, why=ev.stopped.get(p, [])) for p in pairs},
        conditions=conds,
        dref=[dict(name=d.name, method=d.method, batch=DREF_B, K=dref_k(), state=ev.points[d]["dref"].state,
                   run_id=ev.points[d]["dref"].run["run_id"] if ev.points[d]["dref"].run else None,
                   why=ev.points[d]["dref"].why) for d in units_of(pairs) if isinstance(d, Dref)],
        excluded_runs=ev.excluded,
        lr_table=dict(partial=not complete, entries=entries, withheld=withheld),
        muon1_lr_fixed=muon1_fixed(entries), e5=e5_list(ev),
        e4=dict(dang_check_needed=needed, checks=e4),
        recorded_only=[dict(run_id=r["run_id"], step_seconds=r.get("step_seconds"),
                            gpu_memory_used_max_mib=r.get("gpu_memory_used_max_mib"), elapsed_s=r.get("elapsed_s"),
                            wandb_status=r.get("wandb_status"), commit=r.get("commit"), cluster=r.get("cluster"))
                       for r in used],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        f.write(json.dumps(data, indent=1, allow_nan=False) + "\n")
    shown = [f"complete: {complete}" + ("" if complete else " (no loss value is written until it is, V3)")]
    shown += [f"{x['condition']}: {x['mark']}" + (f", point {x['selected']} (x{x['points'][x['selected']]['mult']})"
                                                   if x["selected"] else "") for x in conds]
    shown.append("dang_check_needed (E4): " + (", ".join(f"pair {x['pair']} B{x['batch']}" for x in needed) or "none"))
    return data, shown


def switch_check(wave, to, ledger_dir, pairs, repo=None, queue=None, now=None):
    """E1: (ready, lines). Nothing is cancelled, fetched or pulled."""
    repo = Path(repo or REPO)
    ev = evaluate(ledger_dir, pairs, read_queue() if queue is None else queue, now or now_utc(), repo)
    ready, lines = True, []
    for m, b in ({"3-2": [(m, BETA_BATCH) for m in ("muonw", "muonh", "muon1", "muon2")],
                  "3-3": [(m, b) for m in DANG_METHODS for b in BASE_BATCHES]}[wave]):
        c = Cond(m, b, BASE_BETA)
        if c.pair not in pairs:
            continue
        mk = ev.marks[c]["mark"]
        ok = mk not in UNDECIDED
        ready &= ok
        lines.append(f"(i) {c.name}: {mk}{'' if ok else ' (not decided yet)'}")
    pend = [q.job_id for q in ev.queue if q.state == "PENDING"]
    if pend:
        ready = False
        lines.append(f"(ii) PENDING stage 3-1 jobs (dref included): {' '.join(pend)}; the user cancels them, whatever "
                     f"their values (E1, a reason of time): scancel {' '.join(pend)}")
    else:
        lines.append("(ii) no PENDING stage 3-1 job")
    running = [f"{q.job_id} {q.name} ({q.state})" for q in ev.queue if q.state != "PENDING"]
    if running:
        ready = False
        lines.append(f"(iii) stage 3-1 jobs that started (dref included): {', '.join(running)}; wait for them to end")
    else:
        lines.append("(iii) no stage 3-1 job running")
    if git(repo, "cat-file", "-e", f"{to}^{{commit}}").returncode != 0:
        raise S31Error(f"commit {to!r} is not known in {repo}; fetch it first with git fetch (it moves neither the "
                       "working tree nor HEAD)")
    res = git(repo, "diff", "--quiet", "HEAD", to, "--", *SWITCH_FILES)
    if res.returncode == 1:
        ready = False
        names = git(repo, "diff", "--name-only", "HEAD", to, "--", *SWITCH_FILES).stdout.split()
        lines.append(f"(iv) {to} changes files the stage 3-1 jobs and the choice read: {', '.join(names)}")
    elif res.returncode != 0:
        raise S31Error(f"git diff HEAD {to} failed (exit {res.returncode}: {res.stderr.strip()})")
    else:
        lines.append(f"(iv) {to} changes none of the {len(SWITCH_FILES)} files the stage 3-1 jobs and the choice read")
    lines.append(f"switch to {wave}: {'ready' if ready else 'not ready'}")
    return ready, lines


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan-all").add_argument("--pairs", required=True)
    sub.add_parser("check-s2").add_argument("--verdict", required=True)
    for name in ("status", "plan-ext", "plan-missing", "plan-retry", "blocked", "switch-check"):
        p = sub.add_parser(name)
        p.add_argument("--ledger-dir", required=True)
        p.add_argument("--pairs", required=name not in ("blocked", "switch-check"), default="w,h")
        if name == "plan-retry":
            p.add_argument("--job", required=True)
        if name == "switch-check":
            p.add_argument("--for", dest="wave", required=True, choices=["3-2", "3-3"])
            p.add_argument("--to", required=True)
    se = sub.add_parser("select")
    for name in ("--ledger-dir", "--s2-verdict", "--out"):
        se.add_argument(name, required=True)
    sub.add_parser("ledgers").add_argument("--ledger-dir", required=True)
    sub.add_parser("consts")
    args = ap.parse_args(argv)
    try:
        check_constants()
        if args.cmd == "plan-all":
            print("\n".join(plan_all(parse_pairs(args.pairs))))
        elif args.cmd == "check-s2":
            pairs, sha = check_s2(args.verdict)
            print(f"pairs {','.join(pairs)}")
            print(f"sha256 {sha}")
        elif args.cmd == "ledgers":
            lines = ledger_lines(args.ledger_dir)
            if lines:
                print("\n".join(lines))
        elif args.cmd == "consts":
            print(f"THRESHOLD {THRESHOLD}")
            print(f"THRESHOLD_CONFIRMED {THRESHOLD_CONFIRMED}")
            print(f"DEADLINE {DEADLINE}")
            print(f"DEADLINE_PASSED {deadline_passed(now_utc())}")
            print(f"CAP_MIN {CAP_MIN}")
            print(f"TIME {TIME}")
        elif args.cmd == "select":
            _, shown = select(args.ledger_dir, args.s2_verdict, args.out)
            print("\n".join(shown + [f"written: {args.out}"]))
        elif args.cmd == "switch-check":
            ready, lines = switch_check(args.wave, args.to, args.ledger_dir, parse_pairs(args.pairs))
            print("\n".join(lines))
            return 0 if ready else 1
        else:
            pairs = parse_pairs(args.pairs)
            now = now_utc()
            # V6 here too, besides the submit script's check (spec 14-4 revision 1, R3); the clock is not settable
            if args.cmd in ("plan-missing", "plan-ext", "plan-retry") and deadline_passed(now):
                raise S31Error(f"{args.cmd}: the deadline {DEADLINE} has passed; nothing more is submitted for "
                               "stage 3-1 (V6, U11)")
            ev = evaluate(args.ledger_dir, pairs, read_queue(), now)
            if args.cmd == "status":
                print("\n".join(status_lines(ev, args.ledger_dir)))
                return 0
            blocked = blocked_units(ev, args.ledger_dir)
            if args.cmd == "blocked":
                lines = blocked_lines(blocked)
                if lines:
                    print("\n".join(lines))
            elif args.cmd == "plan-retry":
                print(plan_retry(ev, blocked, args.job))
            else:
                lines, notes = (plan_ext(ev, blocked) if args.cmd == "plan-ext"
                                else plan_missing(ev, blocked, args.ledger_dir))
                for n in notes:
                    print(f"note: {n}", file=sys.stderr)
                if lines:
                    print("\n".join(lines))
    except (S31Error, LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
