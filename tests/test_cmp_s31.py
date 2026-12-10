"""Spec 14-4 sec. 9, 1 (exp03 TODO12 stage 3-1): the table's new rows, the code SHA-256 per stage and seed_role, the
conditions and points, the choice and the lr table (scripts/track3_cmp_s31.py) on synthetic ledgers, switch-check, the
generation and invalidate of stage 3-1 (scripts/track3_cmp_ledger.py), the submit script (DRY_RUN and stand-ins for
Slurm) and what the displays leave out. CPU only, no GPU, no network."""
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cmp_s2 as T2  # noqa: E402  (the Tree, the Slurm stand-ins and the stage 2 helpers)
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_s31 as S  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
C40 = "c" * 40
EST = datetime.timezone(datetime.timedelta(hours=-5))
T0 = datetime.datetime(2026, 11, 5, 12, tzinfo=EST).timestamp()  # the synthetic runs start at T0 + 60 s x their job id
BEFORE = datetime.datetime(2026, 11, 6, 12, tzinfo=EST)  # before the deadline
AFTER = datetime.datetime(2026, 11, 8, 0, 30, tzinfo=EST)  # after it
# The clock of the scripts that the tests run (added 2026-12-09): track3_cmp_s31.py reads the real clock (now_utc), and
# the tests were written before DEADLINE (2026-11-07 23:59 EST, V6), so after it they failed on the date alone. Each
# Tree31 puts this sitecustomize on the PYTHONPATH of its python stand-in and of s31(): datetime.datetime.now() gives
# BEFORE. The scripts are not changed.
CLOCK_PY = '''"""Test-only clock of tests/test_cmp_s31.py: datetime.datetime.now() gives {now}."""
import datetime as _dt

_NOW = _dt.datetime.fromisoformat("{now}")


class _Clock(_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return _NOW.astimezone(tz) if tz is not None else _NOW.astimezone().replace(tzinfo=None)


_dt.datetime = _Clock
'''
VERDICT = "experiments/exp03_track3_baseline/results/todo12_s2_check.json"
STAGE2_TABLE_SHA = "4d8c38950c3142851ebe1645783d1a571229fe97cb238c0c16cd67d457eea67a"  # spec 14-3 sec. 1


def at(seconds):
    return datetime.datetime.fromtimestamp(T0 + seconds, EST).isoformat()


# ----------------------------------------------------------------------------- 1. the table (spec 14-4 sec. 3)

def ccfg(method, setting="dang", mu=None, lr_mult=1.0):
    return SimpleNamespace(method=method, setting=setting, mu=mu, lr_mult=lr_mult, restore=False)


def test_the_table_rows_of_sec3():
    row = H.TABLE_H[("dang", 262144)]
    assert tuple(row) == (262144, 0.0127279, 0.95, 0.424264, 0.00441942, 0.0141421, 0.83182, 0.98738, 1e-10, 0, 0.4,
                          1.0, 6500, None)
    assert {b: H.MUON2_BASE_LR[("dang", b)] for b in S.ALL_BATCHES} == {
        131072: 0.0125, 262144: 0.0176777, 524288: 0.025, 1048576: 0.0353553, 2097152: 0.05}


@pytest.mark.parametrize("batch", S.ALL_BATCHES)
def test_resolve_gives_pair_h_at_every_dang_batch(batch):
    for method in ("muonh", "muon2"):
        hp, src = H.resolve("h", ccfg(method), batch)
        assert hp.batch_tokens == batch and src["row"] == H.TABLE_H[("dang", batch)]._asdict()
        if method == "muon2":
            assert hp.muon_lr == H.MUON2_BASE_LR[("dang", batch)] == S.center("muon2", batch)
            assert hp.hyperball is False
    # muon2's matrix lr is the centre times the point's multiplier, the auxiliary lrs are not multiplied
    for point, mult in S.MULT_2.items():
        hp, _ = H.resolve("h", ccfg("muon2", lr_mult=float(mult)), batch)
        assert hp.muon_lr == S.center("muon2", batch) * float(mult)
        assert hp.adam_lr_embed == H.TABLE_H[("dang", batch)].adam_lr_embed


def test_no_code_reads_ref_val_loss_as_a_number():
    """Spec 14-4 sec. 3: ref_val_loss None (the 1/2x row of pair h) is only carried, never computed with: the copies,
    the common part, the record check, the ledger, the upload and the analyses name it nowhere but the table."""
    files = ["scripts/track3_cmp_w.py", "scripts/track3_cmp_h.py", "scripts/track3_cmp_common.py",
             "scripts/track3_cmp_run_check.py", "scripts/track3_cmp_ledger.py", "scripts/upload_track3_cmp_wandb.py",
             "scripts/track3_cmp_s1_check.py", "scripts/track3_cmp_s2_check.py",
             "experiments/exp03_track3_baseline/todo12_s2_curves.py"]
    for rel in files:
        assert "ref_val_loss" not in (REPO / rel).read_text(), rel
    # track3_cmp_s31.py reads it only for E4 and U14, at the batches with Dang et al.'s value (1/4x, 1x, 4x)
    assert all(H.TABLE_W[("dang", b)].ref_val_loss is not None and H.TABLE_H[("dang", b)].ref_val_loss is not None
               for b in S.BASE_BATCHES)


# ----------------------------------------------------------------------------- 2. the code per stage (sec. 4)

def ledger_cli(*args, cwd=REPO):
    return subprocess.run([sys.executable, "scripts/track3_cmp_ledger.py", *args], cwd=cwd, capture_output=True,
                          text=True)


def test_train_code_sha256_per_stage():
    table = "scripts/track3_cmp_hparams.py"
    assert CL.TRAIN_CODE_SHA256[table] == STAGE2_TABLE_SHA
    assert {k: v for k, v in CL.TRAIN_CODE_SHA256_S3.items() if k != table} == {
        k: v for k, v in CL.TRAIN_CODE_SHA256.items() if k != table}
    assert CL.TRAIN_CODE_SHA256_S3[table] == hashlib.sha256((REPO / table).read_bytes()).hexdigest()
    assert CL.TRAIN_CODE_SHA256_S3[table] != STAGE2_TABLE_SHA
    assert CL.TRAIN_CODE_BY_STAGE == {2: CL.TRAIN_CODE_SHA256, 3: CL.TRAIN_CODE_SHA256_S3}
    res = ledger_cli("train-code-check", "--stage", "3")
    assert res.returncode == 0 and res.stdout.count(": OK") == 7, res.stderr
    res = ledger_cli("train-code-check", "--stage", "2")
    assert res.returncode == 1 and res.stdout.count(": OK") == 6
    assert f"{table}: DIFFERS" in res.stdout and "TRAIN_CODE_SHA256, the table of stage 2" in res.stderr
    res = ledger_cli("train-code-check")
    assert res.returncode == 2 and "--stage" in res.stderr
    with pytest.raises(TypeError):
        CL.train_code_check()
    with pytest.raises(CL.LedgerError, match="no table"):
        CL.train_code_check(1)


def start_rec(tmp, stage, test, method="muonw", batch=524288, steps=3250, mu=None, lr=None):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "m.json").write_text("{}\n")
    (tmp / "p.txt").write_text("torch==2.14.0\n")
    t = CL.train_id(stage, test, method, "dang" if stage == 3 else "rec", 0, batch, steps, 1, mu, lr)
    name = CL.train_job_name(stage, test)
    return CL.train_start_record(t, "77", name, C40, C40, "NVIDIA H100", 150, tmp / "m.json", T2.VERSIONS,
                                 tmp / "p.txt", tmp / f"{name}_j77" / "run", "node1", tmp / "project", tmp / "led",
                                 tree_clean=True, environ=T2.slurm("77"))


def test_seed_role_is_development_for_stage31_runs(tmp_path):
    assert start_rec(tmp_path / "a", 3, "lr975n1", mu="0.975", lr="0.7071067811865476")["seed_role"] == "development"
    assert start_rec(tmp_path / "b", 3, "dref", batch=2097152, steps=813)["seed_role"] == "development"
    assert start_rec(tmp_path / "c", 3, "lr")["seed_role"] == "repeat"  # another stage 3 test
    assert start_rec(tmp_path / "d", 2, "repro")["seed_role"] == "repeat"


# ----------------------------------------------------------------------------- 3. the conditions and points (sec. 5)

def test_conditions_and_the_order_of_u16():
    conds = S.CONDITIONS
    assert len(conds) == 24 and len(set(conds)) == 24
    want = {(m, b, "95") for m in ("muonw", "muon1", "muonh", "muon2") for b in S.BASE_BATCHES}
    want |= {(m, 524288, beta) for m in ("muonw", "muon1", "muonh", "muon2") for beta in ("975", "929")}
    want |= {(m, 2097152, beta) for m in ("muonw", "muonh") for beta in ("975", "929")}  # E3
    assert {tuple(c) for c in conds} == want
    assert all(sum(c.pair == p for c in conds) == 12 for p in ("w", "h"))
    names = [u.name for u in S.ORDER]
    assert names[:4] == ["muonw_B524288_b95", "muonh_B524288_b95", "muon1_B524288_b95", "muon2_B524288_b95"]
    assert names[4:10] == ["muonw_B131072_b95", "muonw_B2097152_b95", "muonh_B131072_b95", "muonh_B2097152_b95",
                           "muonw_B2097152_dref", "muonh_B2097152_dref"]
    assert names[10:18] == ["muonw_B524288_b975", "muonw_B524288_b929", "muonh_B524288_b975", "muonh_B524288_b929",
                            "muonw_B2097152_b975", "muonw_B2097152_b929", "muonh_B2097152_b975",
                            "muonh_B2097152_b929"]  # step 3: E3's 12 runs among them
    assert names[18:22] == ["muon1_B131072_b95", "muon1_B2097152_b95", "muon1_B524288_b975", "muon1_B524288_b929"]
    assert names[22:] == ["muon2_B131072_b95", "muon2_B2097152_b95", "muon2_B524288_b975", "muon2_B524288_b929"]


def test_plan_all_is_74_runs_with_their_k_mu_and_lr():
    lines = S.plan_all(("w", "h"))
    assert len(lines) == 74 and len(set(lines)) == 74
    rows = [line.split() for line in lines]
    assert rows[0] == ["muonw", "524288", "3250", "lr95c", "-", "-"]
    assert rows[1] == ["muonw", "524288", "3250", "lr95n1", "-", "0.7071067811865476"]
    assert rows[2] == ["muonw", "524288", "3250", "lr95p1", "-", "1.4142135623730951"]
    assert rows[10] == ["muon2", "524288", "3250", "lr95n1", "-", "0.5"]
    assert rows[11] == ["muon2", "524288", "3250", "lr95p1", "-", "2.0"]
    assert ["muonw", "2097152", "813", "dref", "-", "-"] in rows
    assert ["muonh", "2097152", "813", "dref", "-", "-"] in rows
    assert [r[3] for r in rows if r[3] != "dref"] == [S.test_name(c.beta, p) for c in S.CONDITIONS for p in S.START]
    for m, b, k, test, mu, lr in rows:
        assert int(k) == (813 if test == "dref" else S.K_S31[int(b)])
        assert CL.is_s31_test(test) and len(test) <= CL.MAX_TEST
        assert mu == ("-" if test == "dref" else S.mu_text(S.S31_TEST.fullmatch(test)[1]))
    assert S.K_S31 == {131072: 13000, 524288: 3250, 2097152: 1275} and S.dref_k() == 813
    assert len(S.plan_all(("w",))) == 37 and all(r.split()[0] in ("muonw", "muon1") for r in S.plan_all(("w",)))


@pytest.mark.parametrize("line", S.plan_all(("w", "h")))
def test_each_planned_run_names_and_environment(line, tmp_path):
    m, b, k, test, mu, lr = line.split()
    t = CL.train_id(3, test, m, "dang", 0, b, k, 1, None if mu == "-" else mu, None if lr == "-" else lr)
    rid = CL.tid_run_id(t, "12345678")  # an 8-digit job id
    assert len(rid) <= 64
    env = CL.train_env(t, tmp_path / "run", "12345678", tmp_path)
    assert env.get("CMP_MU", "-") == mu and env.get("CMP_LR_MULT", "-") == lr
    assert (env["SWEEP_BATCH_TOKENS"], env["SWEEP_TRAIN_STEPS"], env["CMP_SETTING"], env["CMP_SEED"],
            env["CMP_RECORD_MATRIX"]) == (b, k, "dang", "0", "1")
    assert "SWEEP_SAVE_STEPS" not in env  # no saves (U5)


def test_the_longest_run_id_has_64_characters():
    # todo12.md stage 3-1, U17 says 63 [calculation]; it is 64, which still fits MAX_ID
    t = CL.train_id(3, "lr975n1", "muon2", "dang", 0, 2097152, 1275, 1, "0.975", "0.5")
    assert len(CL.tid_run_id(t, "12345678")) == 64 == CL.MAX_ID


def test_tests_that_are_not_stage31():
    for test in ("lr", "lr95", "lr95c1", "lrx", "lr96c", "lr95n3", "repro", "drefx", "lr95C"):
        assert not CL.is_s31_test(test), test
        assert CL.s31_condition(dict(stage=3, test=test, cmp_method="muonw", setting="dang", batch_tokens=524288,
                                     mu=None)) is None
    for test in ("lr95c", "lr975n1", "lr929p2", "dref"):
        assert CL.is_s31_test(test)
    assert not CL.is_s31_condition_test("dref")
    assert CL.s31_condition(dict(stage=2, test="lr95c", cmp_method="muonw", setting="dang", batch_tokens=524288,
                                 mu=None)) is None


# ----------------------------------------------------------------------------- synthetic stage 3-1 ledgers

def unit_of(unit, point):
    """(test, method, B, K, mu, lr_mult) of a condition's point or a dref run."""
    if isinstance(unit, S.Dref):
        return "dref", unit.method, S.DREF_B, 813, None, 1.0
    return (S.test_name(unit.beta, point), unit.method, unit.batch, S.K_S31[unit.batch], S.BETAS[unit.beta],
            float(S.mults(unit.method)[point]))


def s31_rec(led, repo, unit, point, job, kind="usable", value="3.28000", commit=C40, track3=True, **over):
    """A stage 3-1 ledger in led, its run directory under led/../runs and its job's Slurm output under repo/logs. kind:
    usable (complete, the value at step K); failed (stopped before step K); diverged (stopped before step K with the
    ledger's mark); diverged_k (NaN at step K, run_check_ok false); tree (complete, the tree changed); check (complete
    but run_check_ok false); finish (step K in the Slurm output, train-finish never ran: status running). A run that
    reached step K has its Track 3 log (run/logs/<uuid>.txt) with the step K val line unless track3 is False; one that
    did not has no logs directory (it stopped before training)."""
    test, method, B, K, mu, lr = unit_of(unit, point)
    rid = CL.train_run_id(3, test, method, B, K, 0, str(job))
    name = f"exp03-todo12-s3-{test}"
    work = Path(led).parent / "runs" / f"{name}_j{job}" / "run"
    work.mkdir(parents=True, exist_ok=True)
    reached = kind in ("usable", "tree", "check", "diverged_k", "finish")
    shown = "nan" if kind == "diverged_k" else value
    val_k = f"step:{K}/{K} val_loss:{shown} train_time:1.000s step_avg:1.00ms\n"
    (Path(repo) / "logs").mkdir(parents=True, exist_ok=True)
    (Path(repo) / "logs" / f"{name}-{job}.out").write_text(val_k if reached else "job output\n")
    if reached and track3:
        (work / "logs").mkdir(exist_ok=True)
        (work / "logs" / f"{job:0>8}-uuid.txt").write_text("code\n====\n" + val_k)
    rec = dict(
        experiment="exp03", todo="todo12", stage=3, test=test, role=f"step6_muoncmp_s3_{test}", run_id=rid,
        job_id=str(job), job_name=name, work_dir=str(work), sweep_out=str(work / "sweep"), cmp_method=method,
        pair=CL.PAIR_OF[method], setting="dang", cluster="bridges2", batch_tokens=B, train_steps=K, seed=0, mu=mu,
        lr_mult=lr, record_matrix=True, save_steps=[], code_sha256=dict(CL.TRAIN_CODE_SHA256_S3),
        code_in_log_matches=True, run_check_ok=True, run_check_note=None, tree_changed=False, tree_changed_note=None,
        status="complete", diverged=False, final_step=K, final_val_loss_text=value, matrix_rows=K, commit=commit,
        wandb_status="ok", step_seconds=1.1, gpu_memory_used_max_mib=36000, elapsed_s=4000.0, retry_of=None,
        seed_role="development", start_epoch=T0 + 60 * int(job), start_time=at(60 * int(job)),
        end_time=at(60 * int(job) + 3600))
    if kind in ("failed", "diverged"):
        rec.update(status="failed", final_step=K // 2, final_val_loss_text=None, run_check_ok=False,
                   matrix_rows=K // 2, stopped_cap=kind == "failed", diverged=kind == "diverged")
    elif kind == "diverged_k":
        rec.update(status="failed", final_val_loss_text="nan", run_check_ok=False, diverged=True,
                   run_check_note="val_loss nan")
    elif kind == "tree":
        rec.update(tree_changed=True, tree_changed_note="HEAD moved")
    elif kind == "check":
        rec.update(run_check_ok=False, run_check_note="1 lr value differs")
    elif kind == "finish":
        rec.update(status="running", final_step=None, final_val_loss_text=None, run_check_ok=None, matrix_rows=None,
                   end_time=None)
    rec.update(over)
    Path(led).mkdir(parents=True, exist_ok=True)
    (Path(led) / f"{rid}.json").write_text(json.dumps(rec))
    return rec


def qjob(job, unit, point="c", state="PENDING", commit=C40):
    """A line of squeue -o "%i|%j|%T|%k" for a stage 3-1 job."""
    test, method, B, *_ = unit_of(unit, point)
    return f"{job}|exp03-todo12-s3-{test}|{state}|{commit} {method} B{B} {test}"


def queue(*lines):
    return S.parse_queue("\n".join(lines))


def write_verdict(path, w=True, h=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(pairs=dict(w=dict(method="muonw", to_stage3=w), h=dict(method="muonh",
                                                                                            to_stage3=h)))) + "\n")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


class G:
    """A git repository with track3_cmp_s31.py and stage 2's verdict committed, and a ledger directory beside it."""

    def __init__(self, tmp):
        self.tmp, self.repo, self.led = tmp, tmp / "repo", tmp / "project" / "ledger" / "runs"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy(REPO / S.SCRIPT, self.repo / S.SCRIPT)
        write_verdict(self.repo / VERDICT)
        (self.repo / ".gitignore").write_text("logs/\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "x")
        self.head = git(self.repo, "rev-parse", "HEAD")
        self.job = 1000

    def rec(self, unit, point, kind="usable", value="3.28000", job=None, **over):
        if job is None:
            self.job += 1
            job = self.job
        return s31_rec(self.led, self.repo, unit, point, job, kind, value, commit=self.head, **over)

    def cond(self, c, values):
        """The points of c with values {point: value text or a kind}."""
        out = {}
        for p, v in values.items():
            out[p] = self.rec(c, p, v) if v in ("failed", "diverged", "diverged_k", "tree", "check", "finish") else (
                self.rec(c, p, "usable", v))
        return out

    def ev(self, q=(), now=BEFORE, pairs=("w", "h")):
        return S.evaluate(self.led, pairs, list(q), now, self.repo)

    def mark(self, c, **kw):
        return self.ev(**kw).marks[c]

    def select(self, name="o.json", q=(), now=BEFORE):
        return S.select(self.led, self.repo / VERDICT, self.tmp / name, repo=self.repo, queue=list(q), now=now)


@pytest.fixture
def g(tmp_path):
    return G(tmp_path)


W1 = S.Cond("muonw", 524288, "95")  # the base beta of muonw at 1x
W4 = S.Cond("muonw", 2097152, "95")
H1 = S.Cond("muonh", 524288, "95")
M1 = S.Cond("muon1", 524288, "95")
M1Q = S.Cond("muon1", 131072, "95")
M2 = S.Cond("muon2", 524288, "95")
W975 = S.Cond("muonw", 524288, "975")


# ----------------------------------------------------------------------------- 4. the choice (sec. 7)

def test_the_centre_stays_and_a_point_moves_by_more_than_the_threshold(g):
    g.cond(W1, dict(c="3.28000", n1="3.27800", p1="3.28500"))  # exactly 0.002 lower: not more than THRESHOLD
    mk = g.mark(W1)
    assert (mk["mark"], mk["selected"], mk["m"]) == ("inside", "c", 1.0)
    g.cond(M1, dict(c="3.28000", n1="3.28100", p1="3.27799"))  # 0.00201 lower: p1, an edge, its outer point is needed
    mk = g.mark(M1)
    assert (mk["mark"], mk["selected"]) == ("needs_ext", "p1") and "p2 is absent" in mk["reason"]
    g.cond(M2, dict(c="3.28000", n1="3.27500", p1="3.27600"))  # both lower: the lower one
    assert g.mark(M2)["selected"] == "n1"


def test_a_tie_goes_to_the_lower_lr(g):
    g.cond(W1, dict(c="3.28000", n1="3.27700", p1="3.27700"))
    assert g.mark(W1)["selected"] == "n1"  # V2
    assert S.choose(dict(c=Fraction("3.28"), n1=Fraction("3.277"), p1=Fraction("3.277"))) == "n1"


def test_the_outer_point_chosen_not_chosen_or_diverged(g):
    g.cond(M1, dict(c="3.28000", n1="3.27700", p1="3.29000", n2="3.27400"))  # 0.003 lower than n1: the outer, edge
    mk = g.mark(M1)
    assert (mk["mark"], mk["selected"], mk["m"]) == ("edge", "n2", 0.5)
    g.cond(M2, dict(c="3.28000", n1="3.29000", p1="3.27700", p2="3.27500"))  # 0.002 lower than p1: the edge stays
    mk = g.mark(M2)
    assert (mk["mark"], mk["selected"], mk["m"]) == ("inside", "p1", 2.0)
    c = S.Cond("muon1", 2097152, "95")
    g.cond(c, dict(c="3.38000", n1="3.37000", p1="3.39000", n2="diverged"))  # a diverged outer point: inside
    assert (g.mark(c)["mark"], g.mark(c)["selected"]) == ("inside", "n1")


def test_the_dang_methods_centre_diverged_stops_the_pair_first(g):
    g.cond(W1, dict(c="diverged", n1="diverged", p1="diverged"))  # also unselectable, but stopped comes first
    ev = g.ev()
    assert ev.marks[W1]["mark"] == "stopped" and "w" in ev.stopped and "h" not in ev.stopped
    assert ev.marks[M1]["mark"] == "waiting"  # the pair's other conditions keep their own marks
    assert "U9" in ev.stopped["w"][0]
    c = S.Cond("muonh", 131072, "95")
    g.cond(c, dict(c="diverged_k", n1="3.28000", p1="3.28100"))  # diverged at step K is diverged, not check_failed
    ev = g.ev()
    assert ev.points[c]["c"].state == "diverged" and ev.marks[c]["mark"] == "stopped" and "h" in ev.stopped


def test_another_conditions_centre_diverged_is_worse_than_any_value(g):
    g.cond(M1, dict(c="diverged", n1="3.29000", p1="3.30000"))
    mk = g.mark(M1)
    assert (mk["mark"], mk["selected"]) == ("needs_ext", "n1")
    g.cond(M2, dict(c="diverged", n1="diverged", p1="diverged"))
    assert g.mark(M2)["mark"] == "unselectable"
    c = S.Cond("muon1", 2097152, "95")
    g.cond(c, dict(c="3.38000", n1="diverged", p1="diverged"))
    assert (g.mark(c)["mark"], g.mark(c)["selected"]) == ("inside", "c")


def test_a_failed_record_check_stops_the_pair(g):
    g.cond(M2, dict(c="3.28000", n1="check", p1="3.28100"))
    ev = g.ev()
    assert ev.points[M2]["n1"].state == "check_failed" and ev.marks[M2]["mark"] == "stopped"
    assert "h" in ev.stopped and "D4" in ev.stopped["h"][0] and "w" not in ev.stopped
    # a dref run whose record check failed stops its pair too
    g2 = G(g.tmp / "second")
    g2.rec(S.Dref("muonw"), "dref", "check")
    assert "w" in g2.ev().stopped


def test_an_unusable_point_needs_a_rerun_before_the_deadline_and_is_incomplete_after(g):
    g.cond(M1, dict(c="3.28000", n1="tree", p1="3.28100"))
    assert g.mark(M1)["mark"] == "needs_rerun"
    assert g.mark(M1, now=AFTER)["mark"] == "incomplete"
    g.cond(M2, dict(c="3.28000", n1="finish", p1="3.28100"))  # step K seen, train-finish never ran
    assert g.ev().points[M2]["n1"].state == "unusable" and g.mark(M2)["mark"] == "needs_rerun"
    # a diverged run whose tree changed is unusable
    c = S.Cond("muon1", 2097152, "95")
    g.cond(c, dict(c="3.38000", n1="3.38100", p1="diverged"))
    g.rec(S.Cond("muon2", 2097152, "95"), "c", "diverged", tree_changed=True)
    assert g.ev().points[S.Cond("muon2", 2097152, "95")]["c"].state == "unusable"


def test_a_first_point_that_ran_three_times_is_incomplete(g):
    g.cond(M1, dict(c="3.28000", p1="3.28100"))
    for _ in range(3):
        g.rec(M1, "n1", "failed")
    ev = g.ev()
    assert ev.points[M1]["n1"].state == "exhausted" and ev.marks[M1]["mark"] == "incomplete"
    g.rec(M2, "c", "failed")
    g.rec(M2, "c", "failed")
    assert g.ev().points[M2]["c"].state == "retryable"


def test_a_retry_in_the_queue_is_waiting(g):
    g.cond(M1, dict(c="3.28000", p1="3.28100"))
    g.rec(M1, "n1", "failed")
    assert g.ev().points[M1]["n1"].state == "retryable"
    ev = g.ev(q=queue(qjob(5000, M1, "n1")))  # the retry waits in the queue
    assert ev.points[M1]["n1"].state == "waiting" and ev.marks[M1]["mark"] == "waiting"
    rec = g.rec(M1, "n1", "usable", "3.27500")  # it ran
    ev = g.ev()
    assert ev.points[M1]["n1"].run["run_id"] == rec["run_id"] and ev.marks[M1]["selected"] == "n1"


def test_a_run_whose_job_is_in_the_queue_is_waiting(g):
    rec = g.rec(M1, "c", "finish")
    ev = g.ev(q=queue(qjob(rec["job_id"], M1, "c", state="RUNNING")))
    assert ev.points[M1]["c"].state == "waiting"


def test_duplicates_use_the_smallest_job_id_whatever_its_state(g):
    first = g.rec(M1, "c", "tree")
    second = g.rec(M1, "c", "usable", "3.27000")
    g.cond(M1, dict(n1="3.28000", p1="3.28100"))
    ev = g.ev()
    assert ev.points[M1]["c"].run["run_id"] == first["run_id"] and ev.points[M1]["c"].state == "unusable"
    assert [x for x in ev.excluded if x["run_id"] == second["run_id"]][0]["reason"].startswith("duplicate:")
    # two usable runs: the smaller job id, not the lower value
    a = g.rec(M2, "c", "usable", "3.29000")
    b = g.rec(M2, "c", "usable", "3.27000")
    ev = g.ev()
    assert ev.points[M2]["c"].run["run_id"] == a["run_id"]
    assert any(x["run_id"] == b["run_id"] for x in ev.excluded)


def test_a_retried_run_gives_way_to_the_later_run(g):
    """Spec 14-4 sec. 7 as revised 2026-11-05 11:0x EST: a counted run that did not reach step K and did not diverge is
    left out when a later counted run of the point exists, with or without retry_of."""
    old = g.rec(M1, "c", "failed")
    new = g.rec(M1, "c", "usable", "3.27000", retry_of=old["run_id"])
    old2 = g.rec(M2, "c", "failed")
    new2 = g.rec(M2, "c", "usable", "3.27000")  # a duplicate without retry_of
    ev = g.ev()
    for o, n, c in ((old, new, M1), (old2, new2, M2)):
        assert ev.points[c]["c"].run["run_id"] == n["run_id"] and ev.points[c]["c"].state == "usable"
        reason = [x for x in ev.excluded if x["run_id"] == o["run_id"]][0]["reason"]
        assert reason.startswith("a later run of the same point exists (a retry or a duplicate)")
    # a run that reached step K or diverged is not left out for a later one
    d = S.Cond("muon1", 2097152, "95")
    dv = g.rec(d, "c", "diverged")
    g.rec(d, "c", "usable", "3.37000")
    assert g.ev().points[d]["c"].run["run_id"] == dv["run_id"]
    # whether the earlier run reached step K cannot be told: no choice
    e = S.Cond("muon2", 2097152, "95")
    unk = g.rec(e, "c", "failed")
    g.rec(e, "c", "usable", "3.37000")
    (g.repo / "logs" / f"exp03-todo12-s3-lr95c-{unk['job_id']}.out").unlink()
    with pytest.raises(S.S31Error, match="cannot be told"):
        g.ev()


@pytest.mark.parametrize("change, match", [(dict(cluster="anvil"), "cluster"),
                                           (dict(code_sha256=dict(CL.TRAIN_CODE_SHA256)), "TRAIN_CODE_SHA256_S3"),
                                           (dict(code_sha256=None), "TRAIN_CODE_SHA256_S3")])
def test_a_counted_run_of_another_cluster_or_code_stops(g, change, match):
    g.rec(M1, "c", "usable", **change)
    with pytest.raises(S.S31Error, match=match):
        g.ev()
    out = g.tmp / "o.json"
    with pytest.raises(S.S31Error):
        g.select()
    assert not out.exists()


def test_after_the_deadline_the_four_rows_of_d1(g):
    g.cond(M1, dict(c="3.28000", n1="failed", p1="3.28100"))  # a first point not usable nor diverged
    assert g.mark(M1, now=AFTER)["mark"] == "incomplete"
    g.cond(M2, dict(c="3.28000", n1="3.28100", p1="3.28200"))  # the centre: inside
    assert g.mark(M2, now=AFTER)["mark"] == "inside"
    c = S.Cond("muon1", 2097152, "95")
    g.cond(c, dict(c="3.38000", n1="3.37000", p1="3.39000", n2="3.36000"))  # an edge and its outer point: rule 7
    assert (g.mark(c, now=AFTER)["mark"], g.mark(c, now=AFTER)["selected"]) == ("edge", "n2")
    for kind in (None, "failed", "tree"):  # absent, did not end, unusable
        d = S.Cond("muon2", 2097152, "95")
        gg = G(g.tmp / f"d1_{kind}")
        gg.cond(d, dict(c="3.38000", n1="3.37000", p1="3.39000"))
        if kind:
            gg.rec(d, "n2", kind)
        mk = gg.mark(d, now=AFTER)
        assert (mk["mark"], mk["selected"], mk["m"]) == ("edge_not_extended", "n1", 0.5), kind
        assert "D1" in mk["reason"]
        if kind == "tree":
            assert gg.mark(d)["mark"] == "needs_rerun"  # before the deadline, an unusable outer point: rerun (D3)
    # a job of the condition still in the queue after the deadline: not marked yet
    assert g.mark(M1, now=AFTER, q=queue(qjob(7000, M1, "n1")))["mark"] == "waiting"


def test_an_outer_point_that_ran_three_times_is_edge_not_extended_before_the_deadline(g, capsys):
    """Spec 14-4 sec. 7 as revised 2026-11-05 11:0x EST."""
    g.cond(M1, dict(c="3.28000", n1="3.27700", p1="3.28100"))
    runs = [g.rec(M1, "n2", "failed") for _ in range(3)]
    ev = g.ev()
    mk = ev.marks[M1]
    assert (mk["mark"], mk["selected"]) == ("edge_not_extended", "n1")
    assert runs[-1]["run_id"] in mk["reason"] and "ran 3 times and none ran to its end" in mk["reason"]
    lines = S.status_lines(ev, g.led)
    line = next(x for x in lines if x.startswith("muon1_B524288_b95: "))
    assert "edge_not_extended" in line and runs[-1]["run_id"] in line
    n2 = next(x for x in lines if x.strip().startswith("n2 "))
    assert "exhausted" in n2 and all(r["run_id"] in n2 for r in runs)


def test_what_cannot_be_read_stops(g):
    rec = g.rec(M1, "c", "failed")
    (g.repo / "logs" / f"exp03-todo12-s3-lr95c-{rec['job_id']}.out").unlink()
    with pytest.raises(S.S31Error, match="cannot be told"):
        g.ev()
    with pytest.raises(S.S31Error, match="its condition and point cannot be told"):
        S.parse_queue("1|exp03-todo12-s3-lr95c|PENDING|abc muonw")  # a stage 3-1 job's comment
    assert S.parse_queue("2|other|RUNNING|(null)")[0].test is None


# ----------------------------------------------------------------------------- 4 and 5. select and the lr table

def dang_text(method, batch):
    table = H.TABLE_W if CL.PAIR_OF[method] == "w" else H.TABLE_H
    return f"{table[('dang', batch)].ref_val_loss:.5f}"


def plus(a, d):
    return f"{float(Fraction(a) + Fraction(d)):.5f}"


def fill(g, overrides=None, skip=(), dref=True):
    """Every condition's first 3 points (the centre chosen, unless overrides change a condition's points) and the 2
    dref runs; muonw's and muonh's lr95c at 1/4x and 1x and the dref runs at Dang et al.'s values."""
    overrides = overrides or {}
    for c in S.CONDITIONS:
        if c in skip:
            continue
        near = c.method in S.DANG_METHODS and c.beta == "95" and c.batch in (131072, 524288)
        base = dang_text(c.method, c.batch) if near else "3.30000"
        vals = dict(c=base, n1=plus(base, "0.001"), p1=plus(base, "0.001"))
        vals.update(overrides.get(c, {}))
        g.cond(c, vals)
    if dref:
        for m in S.DANG_METHODS:
            g.rec(S.Dref(m), "dref", "usable", dang_text(m, 2097152))


def entry(data, method, beta, batch):
    return next(e for e in data["lr_table"]["entries"] if (e["method"], e["beta"], e["batch"]) == (method, beta, batch))


def test_select_complete_writes_the_values_and_the_table(g, monkeypatch):
    fill(g)
    monkeypatch.setattr(S, "THRESHOLD_CONFIRMED", False)  # the output carries the value, whatever the file has
    data, shown = g.select()
    assert data["complete"] is True and data["lr_table"]["partial"] is False
    assert {x["mark"] for x in data["conditions"]} == {"inside"} and len(data["conditions"]) == 24
    assert len(data["lr_table"]["entries"]) == 2 * 2 * 3 * 5 and data["lr_table"]["withheld"] == []
    assert all(e["m"] == "1.0" and e["lr"] == e["centre"] for e in data["lr_table"]["entries"])
    assert entry(data, "muon2", "95", 262144)["centre"] == 0.0176777  # U2
    assert entry(data, "muonh", "95", 262144)["centre"] == 0.0127279  # U3
    assert entry(data, "muon1", "95", 131072)["centre"] == 0.0176777  # muon1 inherits MuonW's
    hows = {(e["method"], e["beta"], e["batch"]): e["how"] for e in data["lr_table"]["entries"]}
    assert hows[("muonw", "95", 262144)] == hows[("muonw", "95", 1048576)] == "interpolated"
    assert hows[("muonw", "975", 1048576)] == "interpolated"  # E3: from 1x and 4x
    assert hows[("muonw", "975", 2097152)] == "tested" and hows[("muon1", "975", 2097152)] == "from_beta"
    assert hows[("muonw", "975", 131072)] == hows[("muonw", "929", 262144)] == "from_beta"
    assert {k for k, v in hows.items() if v == "tested"} == {(c.method, c.beta, c.batch) for c in S.CONDITIONS}
    w1 = next(x for x in data["conditions"] if x["condition"] == "muonw_B524288_b95")
    assert w1["points"]["c"]["value"] == dang_text("muonw", 524288) and w1["recorded_only"] == dict(
        lowest_without_threshold=["c"], centre_was_worst=False)
    assert data["e4"]["dang_check_needed"] == [] and {r["check"] for r in data["e4"]["checks"]} == {"within"}
    assert len(data["e4"]["checks"]) == 6 and all("ours" in r for r in data["e4"]["checks"])
    assert data["muon1_lr_fixed"] == dict(batches=[], undetermined=[]) and data["e5"]["differs"] == []
    assert data["threshold"] == "1/500" and data["threshold_confirmed"] is False
    assert data["inputs"]["s2_verdict"]["pairs"] == ["w", "h"] and len(data["inputs"]["runs"]) == 74
    assert data["script"]["sha256"] == hashlib.sha256((REPO / S.SCRIPT).read_bytes()).hexdigest()
    assert not any(v in "\n".join(shown) for v in ("3.2656", "3.27", "3.30"))  # the display has no loss value
    with pytest.raises(S.S31Error, match="never overwritten"):
        g.select()


def test_the_transfer_rules(g):
    """todo12.md stage 3-1 "3-2・3-3への移し方": interpolation, from_beta (reading 3: the base beta's 1x multiplier is
    not applied twice) and the marks inherited from any source."""
    r2 = math.sqrt(2)
    over = {M1: dict(c="3.30000", n1="3.30100", p1="3.29700", p2="3.29800"),  # p1, inside: m_base(1x) = sqrt(2)
            M1Q: dict(c="3.30000", n1="3.29700", p1="3.30100", n2="3.29400"),  # n2, edge: m_base(1/4x) = 1/2
            S.Cond("muonw", 524288, "975"): dict(c="3.30000", n1="3.29700", p1="3.30100", n2="3.29900")}
    fill(g, over)
    data, _ = g.select()
    assert data["complete"] is True
    m = lambda meth, beta, b: float(entry(data, meth, beta, b)["m"])  # noqa: E731
    assert m("muon1", "95", 524288) == pytest.approx(r2) and m("muon1", "95", 131072) == 0.5
    assert m("muon1", "95", 262144) == pytest.approx(math.sqrt(0.5 * r2))  # the geometric mean
    assert m("muon1", "95", 1048576) == pytest.approx(math.sqrt(r2 * 1.0))
    # from_beta: m_base(b) x m_beta(1x) / m_base(1x); at 1x it gives back the tested m_beta(1x) (= 1)
    assert m("muon1", "975", 524288) == 1.0
    assert m("muon1", "975", 131072) == pytest.approx(0.5 * 1.0 / r2)
    assert m("muon1", "975", 2097152) == pytest.approx(1.0 * 1.0 / r2)
    # E3: muonw's other beta at 2x from its 1x (1/sqrt(2)) and 4x (1); at 1/4x from the base beta
    assert m("muonw", "975", 1048576) == pytest.approx(math.sqrt((1 / r2) * 1.0))
    assert m("muonw", "975", 131072) == pytest.approx(1.0 * (1 / r2) / 1.0)
    e = entry(data, "muon1", "95", 131072)
    assert e["marks"] == ["edge"] and e["lr"] == pytest.approx(0.0176777 * 0.5)
    assert entry(data, "muon1", "95", 262144)["marks"] == ["edge"]  # any source
    assert entry(data, "muon1", "975", 131072)["marks"] == ["edge"]
    assert entry(data, "muon1", "95", 1048576)["marks"] == []
    assert entry(data, "muon1", "95", 524288)["marks"] == []  # inside
    # Muon1's fixed-lr batches: m not 1 at the base beta
    assert data["muon1_lr_fixed"]["batches"] == [
        dict(batch=131072, m="0.5", how="tested"), dict(batch=262144, m=repr(math.sqrt(0.5 * r2)), how="interpolated"),
        dict(batch=524288, m=repr(r2), how="tested"), dict(batch=1048576, m=repr(math.sqrt(r2)), how="interpolated")]
    # E5: muonw's beta 0.975 at 1x (1/sqrt(2)) is not the base beta's (1); muon1's 0.975 (1) is not its base's (sqrt(2))
    assert {x["condition"] for x in data["e5"]["differs"]} == {"muonw_B524288_b975", "muon1_B524288_b975",
                                                               "muon1_B524288_b929"}


def test_values_not_made_and_why(g):
    over = {S.Cond("muon2", 2097152, "95"): dict(c="3.30000", n1="failed", p1="3.30100")}
    fill(g, over)
    data, _ = g.select(now=AFTER)  # after the deadline the condition is incomplete, a final mark
    assert data["complete"] is True
    e = entry(data, "muon2", "95", 1048576)
    assert e["m"] is None and e["lr"] is None and e["reason"] == "from muon2_B2097152_b95 incomplete"
    assert entry(data, "muon2", "975", 2097152)["m"] is None and entry(data, "muon2", "975", 524288)["m"] == "1.0"
    assert data["muon1_lr_fixed"]["undetermined"] == []
    # a stopped pair: none of its values
    g2 = G(g.tmp / "stopped")
    fill(g2, {S.Cond("muonh", 131072, "95"): dict(c="diverged", n1="3.30000", p1="3.30000")})
    data, _ = g2.select()
    assert data["pairs"]["h"]["stopped"] is True and [x["pair"] for x in data["lr_table"]["withheld"]] == ["h"]
    assert {e["pair"] for e in data["lr_table"]["entries"]} == {"w"}
    assert data["e5"]["undetermined"] == [] and data["muon1_lr_fixed"]["undetermined"] == []
    g3 = G(g.tmp / "stopped_e5")
    fill(g3, {S.Cond("muonh", 131072, "95"): dict(c="diverged", n1="3.30000", p1="3.30000"),
              S.Cond("muonh", 524288, "975"): dict(c="3.30000", n1="3.29000", p1="3.31000", n2="3.30000")})
    data, _ = g3.select()
    assert data["e5"] == dict(differs=[], undetermined=[])  # muonh's 0.975 differs, but its pair is stopped


def test_e4_the_bound_and_the_values_it_marks(g):
    """E4: |d| / sqrt(2) >= 0.004, d^2 / 2 >= (1/250)^2 exactly; 0.004 x sqrt(2) = 0.0056568...: 0.00565 is within,
    0.00566 is not; the batch's values and those made from it are marked."""
    over = {S.Cond("muonw", 131072, "95"): dict(c=plus(dang_text("muonw", 131072), "0.00566"), n1="3.40000",
                                                p1="3.40000"),
            S.Cond("muonh", 131072, "95"): dict(c=plus(dang_text("muonh", 131072), "-0.00565"), n1="3.40000",
                                                p1="3.40000")}
    fill(g, over)
    data, shown = g.select()
    assert data["e4"]["dang_check_needed"] == [dict(pair="w", batch=131072)]
    rows = {(r["method"], r["batch"]): r for r in data["e4"]["checks"]}
    assert rows[("muonw", 131072)]["check"] == "dang_check_needed" and rows[("muonh", 131072)]["check"] == "within"
    assert Fraction(rows[("muonw", 131072)]["diff"]) == Fraction("0.00566")
    flagged = {(e["method"], e["beta"], e["batch"]) for e in data["lr_table"]["entries"] if e["needs_setting_check"]}
    want = {(m, beta, b) for m in ("muonw", "muon1") for beta in ("95", "975", "929") for b in (131072, 262144)}
    assert flagged == want  # 1/4x, 1/2x (interpolated from it) and the other betas moved from them; nothing of pair h
    assert "pair w B131072" in "\n".join(shown)


def test_e4_without_a_dref_run_and_while_it_waits(g):
    fill(g, dref=False)
    g.rec(S.Dref("muonw"), "dref", "usable", dang_text("muonw", 2097152))
    data, _ = g.select()
    rows = {(r["method"], r["batch"]): r for r in data["e4"]["checks"]}
    assert rows[("muonh", 2097152)]["check"] == "dang_check_unavailable" and "absent" in rows[("muonh", 2097152)][
        "reason"]
    assert data["complete"] is True  # a dref run is not a condition
    # the dref job still in the queue: waiting, and nothing is complete (no value written)
    data, shown = g.select("o2.json", q=queue(qjob(9100, S.Dref("muonh"), "dref", state="RUNNING")))
    rows = {(r["method"], r["batch"]): r for r in data["e4"]["checks"]}
    assert rows[("muonh", 2097152)]["check"] == "waiting" and data["complete"] is False
    assert "value" not in json.dumps(data["conditions"]) and not any("ours" in r for r in data["e4"]["checks"])
    assert data["lr_table"]["partial"] is True and "recorded_only" not in data["conditions"][0]


def test_an_incomplete_select_writes_no_loss_value(g):
    fill(g, skip=(S.Cond("muon2", 524288, "929"),))
    g.cond(S.Cond("muon2", 524288, "929"), dict(c="3.30000", n1="3.30100"))
    data, shown = g.select()
    assert data["complete"] is False and data["lr_table"]["partial"] is True
    text = json.dumps(data)
    assert '"value"' not in text and '"ours"' not in text and "recorded_only\": {" not in text
    for v in ("3.30000", "3.30100", dang_text("muonw", 524288)):
        assert v not in text and v not in "\n".join(shown)
    assert entry(data, "muon2", "929", 524288)["m"] is None and entry(data, "muon2", "95", 524288)["m"] == "1.0"
    w = next(x for x in data["conditions"] if x["condition"] == "muon2_B524288_b929")
    assert w["mark"] == "waiting"
    # a stage 3-1 job in the queue: not complete either
    g2 = G(g.tmp / "queued")
    fill(g2)
    data, _ = g2.select(q=queue(qjob(9200, M2, "p2")))
    assert data["complete"] is False and '"value"' not in json.dumps(data)


def test_select_stops_if_this_file_changed_since_the_runs(g):
    fill(g)
    (g.repo / S.SCRIPT).write_text((g.repo / S.SCRIPT).read_text() + "\n")
    with pytest.raises(S.S31Error, match="working tree differs from HEAD"):
        g.select()
    git(g.repo, "commit", "-q", "-am", "a later rule")
    with pytest.raises(S.S31Error, match="differs from the commit"):
        g.select()
    assert not (g.tmp / "o.json").exists()


def test_select_reads_only_a_committed_verdict(g):
    fill(g)
    (g.repo / VERDICT).write_text((g.repo / VERDICT).read_text() + " ")
    with pytest.raises(S.S31Error, match="differs from HEAD"):
        g.select()
    git(g.repo, "checkout", "-q", "--", VERDICT)
    write_verdict(g.repo / VERDICT, w=False, h=False)
    git(g.repo, "commit", "-q", "-am", "no pair")
    with pytest.raises(S.S31Error, match="no pair"):
        S.check_s2(g.repo / VERDICT, g.repo)
    other = g.repo / "results" / "untracked.json"
    write_verdict(other)
    with pytest.raises(S.S31Error, match="not tracked"):
        S.check_s2(other, g.repo)
    write_verdict(g.repo / VERDICT, h=False)
    git(g.repo, "commit", "-q", "-am", "pair w only")
    assert S.check_s2(g.repo / VERDICT, g.repo)[0] == ("w",)


# ----------------------------------------------------------------------------- 5a. switch-check (E1)

def decided_for(g, wave):
    for m, b in ([(m, 524288) for m in ("muonw", "muonh", "muon1", "muon2")] if wave == "3-2"
                 else [(m, b) for m in S.DANG_METHODS for b in S.BASE_BATCHES]):
        base = dang_text(m, b) if m in S.DANG_METHODS and b != 2097152 else "3.30000"
        g.cond(S.Cond(m, b, "95"), dict(c=base, n1=plus(base, "0.001"), p1=plus(base, "0.001")))


def child_commit(g, rel, text="x\n"):
    (g.repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (g.repo / rel).write_text(text)
    git(g.repo, "add", "-A")
    git(g.repo, "commit", "-q", "-m", f"change {rel}")
    commit = git(g.repo, "rev-parse", "HEAD")
    git(g.repo, "reset", "-q", "--hard", "HEAD~1")  # the tree stays at the old HEAD; the commit is only fetched
    return commit


@pytest.mark.parametrize("wave", ["3-2", "3-3"])
def test_switch_check_ready_and_each_reason_it_is_not(g, wave, monkeypatch):
    calls = []
    real = subprocess.run
    monkeypatch.setattr(S.subprocess, "run", lambda argv, **kw: calls.append(list(argv)) or real(argv, **kw))
    decided_for(g, wave)
    good = child_commit(g, "README.md")  # a file no stage 3-1 job reads
    ok, lines = S.switch_check(wave, good, g.led, ("w", "h"), repo=g.repo, queue=[], now=BEFORE)
    assert ok and lines[-1] == f"switch to {wave}: ready", lines
    # (i) a condition the wave needs is not decided (muonw at 1x chose n1 and waits for its outer point)
    need = S.Cond("muonw", 524288, "95")
    over = G(g.tmp / "ext")
    for c in ([S.Cond(m, 524288, "95") for m in ("muonw", "muonh", "muon1", "muon2")] if wave == "3-2"
              else [S.Cond(m, b, "95") for m in S.DANG_METHODS for b in S.BASE_BATCHES]):
        vals = dict(c="3.40000", n1="3.30000", p1="3.40000") if c == need else dict(c="3.30000", n1="3.30100",
                                                                                      p1="3.30100")
        over.cond(c, vals)
    gc = child_commit(over, "README.md")
    ok, lines = S.switch_check(wave, gc, over.led, ("w", "h"), repo=over.repo, queue=[], now=BEFORE)
    assert not ok and "(i) muonw_B524288_b95: needs_ext (not decided yet)" in lines
    # (ii) a PENDING stage 3-1 job, dref included: the scancel to run, nothing cancelled here
    q = queue(qjob(8001, S.Dref("muonh"), "dref"), qjob(8002, M2, "p2"))
    ok, lines = S.switch_check(wave, good, g.led, ("w", "h"), repo=g.repo, queue=q, now=BEFORE)
    assert not ok and any(x.startswith("(ii)") and "scancel 8001 8002" in x for x in lines)
    # (iii) a running dref job
    q = queue(qjob(8003, S.Dref("muonw"), "dref", state="RUNNING"))
    ok, lines = S.switch_check(wave, good, g.led, ("w", "h"), repo=g.repo, queue=q, now=BEFORE)
    assert not ok and any(x.startswith("(iii)") and "8003" in x for x in lines)
    # (iv) the commit changes a file the jobs or the choice read
    bad = child_commit(g, "scripts/track3_cmp_ledger.py")
    ok, lines = S.switch_check(wave, bad, g.led, ("w", "h"), repo=g.repo, queue=[], now=BEFORE)
    assert not ok and any(x.startswith("(iv)") and "scripts/track3_cmp_ledger.py" in x for x in lines)
    with pytest.raises(S.S31Error, match="git fetch"):
        S.switch_check(wave, "f" * 40, g.led, ("w", "h"), repo=g.repo, queue=[], now=BEFORE)
    assert not any("scancel" in " ".join(a) for a in calls)


# ----------------------------------------------------------------------------- 6. the generation (sec. 6)

def mark_invalid(g, rec, seconds):
    """rec marked invalid at T0 + seconds, as track3_cmp_ledger.invalidate writes it."""
    path = g.led / f"{rec['run_id']}.json"
    data = json.loads(path.read_text())
    data.update(invalid=True, invalid_reason="test", invalidated_at=at(seconds))
    path.write_text(json.dumps(data))


def test_the_generation_is_counted_per_condition(g):
    W1Q = S.Cond("muonw", 131072, "95")
    a = g.cond(W1, dict(c="3.28000", n1="3.28100", p1="3.28200"))
    b = g.rec(W1Q, "c", "failed")  # the same test lr95c at another batch
    e = g.rec(W975, "c", "failed")  # the same method and batch, another beta
    mark_invalid(g, a["c"], 600_000)  # reached step K, marked after every run began
    gen, since = CL.s31_generation(g.led, W1.key, g.repo)
    assert gen == [] and since == at(600_000)
    assert [r["run_id"] for r in CL.s31_generation(g.led, W1Q.key, g.repo)[0]] == [b["run_id"]]
    assert [r["run_id"] for r in CL.s31_generation(g.led, W975.key, g.repo)[0]] == [e["run_id"]]
    blocked = CL.s31_blocked(g.led, g.repo)
    assert list(blocked) == [W1.key] and a["n1"]["run_id"] in blocked[W1.key]
    for p in ("n1", "p1"):
        mark_invalid(g, a[p], 600_100)
    assert CL.s31_blocked(g.led, g.repo) == {}  # every earlier run marked: the new generation may begin
    # the new generation's runs count anew (U12): three of one point, then no more
    later = 700_000
    tid = S.point_tid(W1, "c")
    for k in range(3):
        rec = g.rec(W1, "c", "failed", start_epoch=T0 + later + k, start_time=at(later + k))
        if k < 2:
            got = CL.train_precheck(g.led, tid, rec["job_id"], lambda j: False, repo=g.repo)
            assert got[0].startswith(f"retry of {rec['run_id']}") and got[0].endswith(f"retry {k + 1} of at most 2")
    with pytest.raises(CL.LedgerError, match=r"3 runs, valid and invalid, since .*todo12.md stage 3-1, U12"):
        CL.train_precheck(g.led, tid, str(g.job), lambda j: False, repo=g.repo)
    # the same test at another batch is another condition: one run there, no refusal from these
    assert CL.train_precheck(g.led, S.point_tid(W1Q, "c"), b["job_id"], lambda j: False, repo=g.repo)[0].startswith(
        f"retry of {b['run_id']}")
    # an invalidated_at that cannot be read stops the count and blocks the condition
    mark_invalid(g, b, 0)
    path = g.led / f"{b['run_id']}.json"
    data = json.loads(path.read_text())
    data.update(invalidated_at="yesterday", status="complete", final_step=13000, final_val_loss_text="3.3")
    path.write_text(json.dumps(data))
    with pytest.raises(CL.LedgerError, match="cannot be read"):
        CL.s31_generation(g.led, W1Q.key, g.repo)
    assert "cannot be read" in CL.s31_blocked(g.led, g.repo)[W1Q.key]


def test_the_dref_runs_keep_stage_2s_count(g):
    d = S.Dref("muonw")
    runs = [g.rec(d, "dref", "failed") for _ in range(3)]
    with pytest.raises(CL.LedgerError, match="todo12.md stage 2, spec 14-3 revision 4 R19"):
        CL.train_precheck(g.led, S.dref_tid("muonw"), runs[-1]["job_id"], lambda j: False, repo=g.repo)


def stage2_state(led, repo):
    out = {}
    for m in ("muonw", "muonh"):
        gen, since = CL.train_generation(led, T2.tid(m, 0), repo)
        out[m] = ([r["run_id"] for r in gen], since)
    return out, CL.train_blocked(led, 2, "repro", repo)


def test_stage_2s_generation_and_blocked_do_not_change(g):
    old = T2.write_train_ledger(g.led, "muonw", 0, 40, repo=g.repo, status="complete", final_step=3250)
    T2.write_train_ledger(g.led, "muonw", 1, 41, repo=g.repo)
    mark_invalid(g, old, 50_000)
    before = stage2_state(g.led, g.repo)
    assert before[0]["muonw"][1] == at(50_000) and "muonw" in before[1]
    a = g.cond(S.Cond("muonw", 524288, "95"), dict(c="3.28000", n1="3.28100"))
    mark_invalid(g, a["c"], 90_000)
    g.rec(S.Dref("muonw"), "dref", "usable")
    assert stage2_state(g.led, g.repo) == before


def test_invalidate_a_stage31_ledger_only_while_its_condition_has_no_queued_job(g, monkeypatch):
    monkeypatch.setattr(CL.SL, "add_wandb_tag", lambda ids: [])
    rec = g.rec(W1, "c", "usable")
    path = g.led / f"{rec['run_id']}.json"
    text = path.read_text()
    same = [("exp03-todo12-s3-lr95n1", f"{C40} muonw B524288 lr95n1")]
    with pytest.raises(CL.LedgerError, match="same stage 3-1 condition"):
        CL.invalidate(g.led, rec["job_id"], "x", queue_names=lambda: pytest.fail("names"), queue_jobs=lambda: same)
    assert path.read_text() == text
    with pytest.raises(CL.LedgerError, match="nothing is written"):
        CL.invalidate(g.led, rec["job_id"], "x", queue_jobs=lambda: (_ for _ in ()).throw(CL.LedgerError("no squeue")))
    with pytest.raises(CL.LedgerError, match="cannot be told"):
        CL.invalidate(g.led, rec["job_id"], "x", queue_jobs=lambda: [("exp03-todo12-s3-lr95c", "(null)")])
    assert path.read_text() == text
    others = [("exp03-todo12-s3-lr95c", f"{C40} muonw B131072 lr95c"),  # another batch
              ("exp03-todo12-s3-lr975c", f"{C40} muonw B524288 lr975c"),  # another beta
              ("exp03-todo12-s3-lr95c", f"{C40} muonh B524288 lr95c"),  # another method
              ("exp03-todo12-s3-dref", f"{C40} muonw B2097152 dref"), ("exp03-todo12-s2-repro", "x muonw s0")]
    CL.invalidate(g.led, rec["job_id"], "x", queue_names=lambda: pytest.fail("names"), queue_jobs=lambda: others)
    assert json.loads(path.read_text())["invalid"] is True
    # a dref ledger: its stage and test, as before
    d = g.rec(S.Dref("muonw"), "dref", "failed")
    with pytest.raises(CL.LedgerError, match="exp03-todo12-s3-dref job is in the queue"):
        CL.invalidate(g.led, d["job_id"], "x", queue_names=lambda: ["exp03-todo12-s3-dref"],
                      queue_jobs=lambda: pytest.fail("comments"))
    # a stage 2 ledger: as before, the comments are not read
    s2 = T2.write_train_ledger(g.led, "muonh", 0, 55, repo=g.repo)
    with pytest.raises(CL.LedgerError, match="exp03-todo12-s2-repro job is in the queue"):
        CL.invalidate(g.led, "55", "x", queue_names=lambda: ["exp03-todo12-s2-repro"],
                      queue_jobs=lambda: pytest.fail("comments"))
    CL.invalidate(g.led, "55", "x", queue_names=lambda: ["exp03-todo12-s3-lr95c"],
                  queue_jobs=lambda: pytest.fail("comments"))
    assert json.loads((g.led / f"{s2['run_id']}.json").read_text())["invalid"] is True


def test_queue_name_comments_reads_squeue(monkeypatch):
    seen = []

    def fake(argv, **kw):
        seen.append(argv)
        return SimpleNamespace(stdout="exp03-todo12-s3-lr95c|abc muonw B524288 lr95c\n\nother|(null)\n", stderr="",
                               returncode=0)

    monkeypatch.setattr(CL.subprocess, "run", fake)
    monkeypatch.setenv("USER", "u")
    assert CL.queue_name_comments() == [("exp03-todo12-s3-lr95c", "abc muonw B524288 lr95c"), ("other", "(null)")]
    assert seen == [["squeue", "-u", "u", "-h", "-o", "%j|%k"]]
    monkeypatch.setattr(CL.subprocess, "run", lambda argv, **kw: SimpleNamespace(stdout="", stderr="down",
                                                                                 returncode=1))
    with pytest.raises(CL.LedgerError, match="failed"):
        CL.queue_name_comments()


# ----------------------------------------------------------------------------- 7. the submit script (sec. 8)

# squeue for stage 3-1: FAKE_JOBS has one job per line, id|name|state|work dir|comment, printed in the format asked for.
# With FAKE_LATER (a marker path) the second "%i %j %Z %k" call (the submit script's, after the answer) switches to
# FAKE_JOBS_LATER and copies FAKE_LEDGER_LATER into FAKE_LEDGER_DIR: what came in while the script waited.
FAKE_SQUEUE31 = """#!/bin/sh
fmt=""; job=""
while [ $# -gt 0 ]; do
    case "$1" in -o) fmt=$2; shift ;; -j) job=$2; shift ;; -u) shift ;; esac
    shift
done
if [ "$fmt" = "%l" ]; then echo "${FAKE_LIMIT:-2:30:00}"; exit 0; fi
[ -z "$FAKE_SQUEUE_FAIL" ] || { echo "squeue: error" >&2; exit 1; }
src=$FAKE_JOBS
if [ -n "$FAKE_LATER" ]; then
    if [ "$fmt" = "%i %j %Z %k" ]; then
        if [ -e "$FAKE_LATER" ]; then
            : > "$FAKE_LATER.now"
            [ -z "$FAKE_LEDGER_LATER" ] || cp "$FAKE_LEDGER_LATER" "$FAKE_LEDGER_DIR/"
        else
            : > "$FAKE_LATER"
        fi
    fi
    [ -e "$FAKE_LATER.now" ] && src=$FAKE_JOBS_LATER
fi
[ -n "$src" ] || exit 0
printf '%s\\n' "$src" | awk -F'|' -v f="$fmt" -v j="$job" '
    j != "" && $1 != j { next }
    f == "%i %j %Z %k" { print $1 " " $2 " " $4 " " $5; next }
    f == "%i|%j|%T|%k" { print $1 "|" $2 "|" $3 "|" $5; next }
    f == "%j|%k" { print $2 "|" $5; next }
    f == "%j" { print $2; next }
    { print $1 }'
"""


class Tree31(T2.Tree):
    """test_cmp_s2's Tree with today's table, track3_cmp_s31.py (THRESHOLD_CONFIRMED as confirmed says, whatever the
    file has, DEADLINE as given), the stage 3-1 submit script and stage 2's verdict committed, and the squeue above."""

    def __init__(self, tmp, confirmed=True, deadline=None, w=True, h=True):
        super().__init__(tmp, stage3=True)
        self.clock = tmp / "clock"  # BEFORE as the scripts' clock (CLOCK_PY)
        self.clock.mkdir()
        (self.clock / "sitecustomize.py").write_text(CLOCK_PY.format(now=BEFORE.isoformat()))
        py = self.project / "envs" / "soap" / "bin" / "python"
        exe = f'exec {sys.executable} -B "$@"'
        assert py.read_text().count(exe) == 1
        py.write_text(py.read_text().replace(exe, f'export PYTHONPATH="{self.clock}"\n{exe}'))
        text = (REPO / S.SCRIPT).read_text()
        text, n = re.subn(r"^THRESHOLD_CONFIRMED = (True|False)$", f"THRESHOLD_CONFIRMED = {bool(confirmed)}", text,
                          flags=re.M)
        assert n == 1
        if deadline:
            text = text.replace(f'DEADLINE = "{S.DEADLINE}"', f'DEADLINE = "{deadline}"')
        (self.repo / S.SCRIPT).write_text(text)
        shutil.copy(EXP / "todo12_s31_submit.sh", self.repo / "experiments/exp03_track3_baseline/todo12_s31_submit.sh")
        write_verdict(self.repo / VERDICT, w=w, h=h)
        (self.bin / "squeue").write_text(FAKE_SQUEUE31)
        self.commit("stage 3-1")
        self.job, self.led = 2000, self.ledger

    def rec(self, unit, point, kind="usable", value="3.28000", job=None, **over):
        if job is None:
            self.job += 1
            job = self.job
        return s31_rec(self.ledger, self.repo, unit, point, job, kind, value, commit=self.head, **over)

    cond = G.cond

    def jobs(self, *rows):
        """FAKE_JOBS lines: (id, unit, point, state) of stage 3-1 jobs from this tree, or a whole line."""
        out = []
        for r in rows:
            if isinstance(r, str):
                out.append(r)
            else:
                job, unit, point, state = r
                test, method, B, *_ = unit_of(unit, point)
                out.append(f"{job}|exp03-todo12-s3-{test}|{state}|{self.repo}|{self.head} {method} B{B} {test}")
        return "\n".join(out)

    def submit(self, *args, verdict=VERDICT, dry=True, stdin="", **extra):
        tail = ["--s2-verdict", verdict] if verdict else []
        return self.run("todo12_s31_submit.sh", *args, *tail, dry=dry, stdin=stdin, **extra)

    def s31(self, *args, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_")}
        env.update(PATH=f"{self.bin}:{os.environ['PATH']}", USER="u", PYTHONPATH=str(self.clock), **extra)
        return subprocess.run([sys.executable, S.SCRIPT, *args], cwd=self.repo, capture_output=True, text=True,
                              env=env)


@pytest.fixture
def t31(tmp_path):
    return Tree31(tmp_path)


def submitted(out):
    """[(opts, {K: V} of --export, script)] of the 'to submit: sbatch ...' lines."""
    got = []
    for line in out.splitlines():
        if line.startswith("to submit: sbatch "):
            words = shlex.split(line[len("to submit: "):])
            opts = dict(w[2:].split("=", 1) for w in words[1:-1])
            env = dict(x.split("=", 1) for x in opts["export"].split(",")[1:])
            got.append((opts, env, words[-1]))
    return got


def test_submit_dry_run_all_shows_the_74_jobs(t31):
    sacct = "\n".join(["7|exp03-todo12-s2-repro|01:00:00|gres/gpu:h100-80=1",
                       "8|exp03-todo12-s3-lr95c|00:30:00|gres/gpu:h100-80=1", "9|exp03-todo8-B1|05:00:00|gres/gpu=1"])
    res = t31.submit("all", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display (pytest -s)
    got = submitted(res.stdout)
    plan = [x.split() for x in S.plan_all(("w", "h"))]
    assert len(got) == 74 and [(e["CMP_METHOD"], e["T12_B"], e["T12_TEST"]) for _, e, _ in got] == [
        (m, b, t) for m, b, _, t, _, _ in plan]
    head = t31.head
    for (opts, env, script), (m, b, k, test, mu, lr) in zip(got, plan):
        assert opts["job-name"] == f"exp03-todo12-s3-{test}" and opts["time"] == "02:30:00"
        assert opts["comment"] == f"{head} {m} B{b} {test}" and script == f"{EXP.relative_to(REPO)}/todo12_train.sbatch"
        assert opts["export"].startswith("ALL,")
        want = dict(T12_STAGE="3", T12_TEST=test, CMP_METHOD=m, CMP_SETTING="dang", CMP_SEED="0", CMP_RECORD_MATRIX="1",
                    T12_B=b, T12_K=k, CAP_MIN="150", SUBMIT_COMMIT=head, RETRY_OF="")
        if mu != "-":
            want["CMP_MU"] = mu
        if lr != "-":
            want["CMP_LR_MULT"] = lr
        assert env == want
    out = res.stdout
    assert "THRESHOLD 1/500 (THRESHOLD_CONFIRMED True" in out and "to_stage3 for pair(s) w,h" in out
    assert "stage 3-1 jobs so far (sacct, JobName of a stage 3-1 test): 1, caps 5 SU" in out
    assert "with this submission 75 of 108 jobs and 375 SU of stage 3-1's cap of 540 SU (E6)" in out
    assert "spent: 3.00 SU" in out  # the TODO12 jobs only
    # 36 runs at 1x (2.35 SU), 12 at 1/4x (2.5), 24 at 4x (3.5), 2 dref (2.4): 203.4 SU, below the watch of 300
    assert ("stage 3-1 SU against D5's watch [guess]: used so far 1.00 (sacct; running jobs their time so far) + left "
            "of the queued jobs 0.00 + this submission 203.40 = 204.40 SU, against the watch of 300 SU") in out
    assert "WARNING" not in out
    assert "DRY_RUN: nothing was submitted" in out and t31.calls() == []
    for line in ("REMINDER: do not pull in ~/soap-cbs-muoncmp while a stage 3-1 job is running or waiting",
                 "REMINDER: 3-2 and 3-3 are submitted only by E1's switch, once scripts/track3_cmp_s31.py switch-check "
                 "exits 0"):
        assert line in out


def test_submit_warns_at_the_caps(t31):
    rows = [f"{k}|exp03-todo12-s3-lr95c|01:00:00|gres/gpu:h100-80=1" for k in range(40)]
    rows.append("99|exp03-todo12-s3-dref|6-06:00:00|gres/gpu:h100-80=1")  # 150 h: 300 SU
    res = t31.submit("all", FAKE_SACCT="\n".join(rows))
    assert res.returncode == 0, res.stderr
    assert "WARNING: more than stage 3-1's cap of 108 jobs and 540 SU" in res.stdout
    assert "WARNING: stage 3-1's use may pass 300 SU: propose cutting from the end of U16's order" in res.stdout


def test_the_threshold_must_be_confirmed(tmp_path):
    t = Tree31(tmp_path, confirmed=False)
    res = t.submit("all")
    assert res.returncode == 0 and "REFUSED (DRY_RUN goes on): THRESHOLD_CONFIRMED is False" in res.stdout
    assert len(submitted(res.stdout)) == 74 and "and without DRY_RUN nothing would be" in res.stdout
    res = t.submit("all", dry=False, stdin="yes\n")
    assert res.returncode == 1 and "THRESHOLD_CONFIRMED is False" in res.stderr and t.calls() == []
    assert "to submit" not in res.stdout


def test_a_real_submission_and_the_check_after_the_answer(t31):
    fill(t31, skip=(M2,))
    t31.cond(M2, dict(c="3.30000"))  # n1 and p1 are missing
    later = t31.jobs((9500, M2, "n1", "PENDING"))
    res = t31.submit("missing", dry=False, stdin="yes\n", FAKE_LATER=str(t31.tmp / "later"), FAKE_JOBS_LATER=later)
    assert res.returncode == 1, res.stderr
    assert "ERROR: muon2 524288 3250 lr95n1 - 0.5: not in the plan of missing now" in res.stderr
    calls = t31.calls()
    assert len(calls) == 1 and "--job-name=exp03-todo12-s3-lr95p1" in calls[0] and "muon2 B524288 lr95p1 9001" in (
        res.stdout)
    res = t31.submit("missing", dry=False, stdin="no\n")
    assert res.returncode == 1 and "nothing was submitted" in res.stdout


def test_jobs_from_this_tree(t31):
    s32 = f"7001|exp03-todo12-s3-cmp1|RUNNING|{t31.repo}|{t31.head} muonw B524288 s1"  # E1: 3-2 from HEAD
    res = t31.submit("all", FAKE_JOBS=s32)
    assert res.returncode == 0, res.stderr
    old = f"7002|exp03-todo12-s3-cmp1|PENDING|{t31.repo}|{'d' * 40} muonw B524288 s1"
    res = t31.submit("all", FAKE_JOBS=old)
    assert res.returncode == 1 and "submitted from commit " + "d" * 40 in res.stderr
    s2 = f"7003|exp03-todo12-s2-repro|PENDING|{t31.repo}|{t31.head} muonw s0"
    res = t31.submit("all", FAKE_JOBS=s2)
    assert res.returncode == 1 and "not a TODO12 stage 3 training job" in res.stderr
    elsewhere = f"7004|exp03-todo9-x|RUNNING|/elsewhere|(null)"
    assert t31.submit("all", FAKE_JOBS=elsewhere).returncode == 0
    res = t31.submit("all", FAKE_JOBS=t31.jobs((7005, M1, "c", "PENDING")))
    assert res.returncode == 1 and "a stage 3-1 job is in the queue" in res.stderr


def test_stage_2s_verdict(t31):
    res = t31.submit("all", verdict=None)
    assert res.returncode == 1 and "usage" in res.stderr
    write_verdict(t31.repo / "logs" / "v.json")  # logs/ is gitignored: the tree stays clean
    res = t31.submit("all", verdict="logs/v.json")
    assert res.returncode == 1 and "not tracked by git" in res.stderr
    (t31.repo / VERDICT).write_text((t31.repo / VERDICT).read_text() + " ")
    res = t31.submit("all")
    assert res.returncode == 1 and "working tree is not clean" in res.stderr  # the tree check comes first
    write_verdict(t31.repo / VERDICT, w=False, h=False)
    t31.commit("no pair")
    res = t31.submit("all")
    assert res.returncode == 1 and "no pair" in res.stderr
    write_verdict(t31.repo / VERDICT, h=False)
    t31.commit("pair w only")
    res = t31.submit("all")
    assert res.returncode == 0 and len(submitted(res.stdout)) == 37
    assert {e["CMP_METHOD"] for _, e, _ in submitted(res.stdout)} == {"muonw", "muon1"}


def test_the_verdict_changed_against_head_is_refused(t31):
    res = t31.s31("check-s2", "--verdict", VERDICT)
    assert res.returncode == 0 and res.stdout.splitlines()[0] == "pairs w,h"
    (t31.repo / VERDICT).write_text((t31.repo / VERDICT).read_text() + " ")
    res = t31.s31("check-s2", "--verdict", VERDICT)
    assert res.returncode == 2 and "differs from HEAD" in res.stderr


@pytest.mark.parametrize("mode", [["ext"], ["missing"], ["retry", "2001"]])
def test_after_the_deadline_only_all_is_not_refused(tmp_path, mode):
    t = Tree31(tmp_path, deadline="2026-11-01T00:00:00-05:00")
    t.rec(M1, "c", "failed")
    res = t.submit(*mode)
    assert res.returncode == 1 and "refused after the deadline" in res.stderr
    res = t.submit("all")
    assert "refused after the deadline" not in res.stderr and "valid stage 3-1 ledgers exist" in res.stderr


def test_ext_submits_every_outer_point(t31):
    fill(t31, {M1: dict(c="3.30000", n1="3.29000", p1="3.31000"), M2: dict(c="3.30000", n1="3.31000", p1="3.29000"),
               W975: dict(c="3.30000", n1="3.29000", p1="3.31000")})
    queued = t31.jobs((9600, W975, "n2", "PENDING"))
    res = t31.submit("ext", FAKE_JOBS=queued)
    assert res.returncode == 0, res.stderr
    got = [(e["CMP_METHOD"], e["T12_TEST"], e.get("CMP_LR_MULT"), e.get("CMP_MU")) for _, e, _ in submitted(res.stdout)]
    assert got == [("muon1", "lr95n2", "0.5", None), ("muon2", "lr95p2", "4.0", None)]
    assert "note: muonw_B524288_b975 n2: waiting, not submitted here" in res.stderr
    res = t31.s31("plan-ext", "--ledger-dir", str(t31.ledger), "--pairs", "w,h", FAKE_JOBS=queued)
    assert res.stdout.splitlines() == ["muon1 524288 3250 lr95n2 - 0.5", "muon2 524288 3250 lr95p2 - 4.0"]
    res = t31.s31("plan-ext", "--ledger-dir", str(t31.ledger), "--pairs", "w,h")  # no queued job: all three
    assert res.stdout.splitlines()[-1] == "muonw 524288 3250 lr975n2 0.975 0.5"


def test_missing_and_a_new_generation(t31):
    fill(t31, skip=(M1, W4))
    t31.cond(M1, dict(c="3.30000", n1="3.30100"))  # p1 missing
    old = t31.cond(W4, dict(c="3.30000", n1="3.30100", p1="3.30200"))
    res = t31.submit("missing", FAKE_JOBS=t31.jobs((9700, S.Cond("muonw", 131072, "95"), "c", "RUNNING")))
    assert [(e["CMP_METHOD"], e["T12_B"], e["T12_TEST"]) for _, e, _ in submitted(res.stdout)] == [
        ("muon1", "524288", "lr95p1")]
    # D3: every run of muonw at 4x marked invalid; its three points are submitted anew
    for p, rec in old.items():
        path = t31.ledger / f"{rec['run_id']}.json"
        data = json.loads(path.read_text())
        data.update(invalid=True, invalid_reason="D3", invalidated_at=at(900_000))
        path.write_text(json.dumps(data))
    res = t31.submit("missing")
    assert res.returncode == 0, res.stderr
    assert [(e["CMP_METHOD"], e["T12_B"], e["T12_TEST"]) for _, e, _ in submitted(res.stdout)] == [
        ("muon1", "524288", "lr95p1"), ("muonw", "2097152", "lr95c"), ("muonw", "2097152", "lr95n1"),
        ("muonw", "2097152", "lr95p1")]  # the order of U16
    # a blocked condition: a valid run left from before the mark
    keep = json.loads((t31.ledger / f"{old['p1']['run_id']}.json").read_text())
    keep.pop("invalid")
    keep.pop("invalidated_at")
    (t31.ledger / f"{old['p1']['run_id']}.json").write_text(json.dumps(keep))
    res = t31.submit("missing")
    assert [e["T12_TEST"] for _, e, _ in submitted(res.stdout) if e["T12_B"] == "2097152"] == []
    assert "note: muonw_B2097152_b95: nothing submitted:" in res.stderr


def test_retry(t31):
    fill(t31, skip=(M1,))
    t31.cond(M1, dict(c="3.30000", p1="3.30100"))
    bad = t31.rec(M1, "n1", "failed")
    res = t31.submit("retry", bad["job_id"])
    assert res.returncode == 0, res.stderr
    (opts, env, _), = submitted(res.stdout)
    assert env["RETRY_OF"] == bad["job_id"] and env["T12_TEST"] == "lr95n1"
    assert env["CMP_LR_MULT"] == "0.7071067811865476"
    assert f"retry of {bad['run_id']}" in res.stdout
    usable = next(json.loads(p.read_text()) for p in t31.ledger.glob("*lr95c_muon1_B524288*"))
    res = t31.submit("retry", usable["job_id"])
    assert res.returncode == 1 and "cannot be retried" in res.stderr
    res = t31.submit("retry", bad["job_id"], FAKE_JOBS=t31.jobs((9800, M1, "n1", "PENDING")))
    assert res.returncode == 1 and "wait for it to end" in res.stderr


@pytest.mark.parametrize("extra, err", [(dict(FAKE_SCONTROL="ClusterName = anvil"), "ClusterName is anvil"),
                                        (dict(FAKE_SCONTROL_EXIT="1"), "gave no ClusterName"),
                                        (dict(CMP_MU="0.9"), "this shell has CMP_MU"),
                                        (dict(T12_TEST="x"), "this shell has T12_TEST"),
                                        (dict(WANDB_MODE="offline"), "this shell has WANDB_MODE")])
def test_the_cluster_and_the_shell(t31, extra, err):
    res = t31.submit("all", **extra)
    assert res.returncode == 1 and err in res.stderr and t31.calls() == []


# ----------------------------------------------------------------------------- 8. the displays (V3, D4)

def test_status_and_plan_ext_show_no_loss_value(t31):
    fill(t31, {M1: dict(c="3.31234", n1="3.29876", p1="3.32345"),
               S.Cond("muonh", 131072, "95"): dict(c="diverged", n1="3.30000", p1="3.30000")})
    pending = t31.jobs((9900, S.Cond("muon2", 131072, "95"), "n2", "PENDING"), (9901, S.Dref("muonh"), "dref",
                                                                                     "RUNNING"),
                       (9902, M1, "n2", "PENDING"))
    res = t31.s31("status", "--ledger-dir", str(t31.ledger), "--pairs", "w,h", FAKE_JOBS=pending)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    print(out)
    for v in ("3.31234", "3.29876", "3.32345", "3.30000", dang_text("muonw", 524288)):
        assert v not in out
    assert "pair h: STOPPED (U9, D4)" in out and "pair w: going on" in out
    assert "PENDING stage 3-1 jobs of pair h: 9900; the user cancels them (D4, protocol 13.3; this script cancels " \
           "nothing): scancel 9900" in out
    assert "started jobs of pair h: 9901 (RUNNING)" in out
    res = t31.s31("plan-ext", "--ledger-dir", str(t31.ledger), "--pairs", "w,h", FAKE_JOBS=pending)
    assert res.returncode == 0 and res.stdout == "" and "3.29876" not in res.stderr
    res = t31.s31("blocked", "--ledger-dir", str(t31.ledger), FAKE_JOBS=pending)
    assert res.returncode == 0 and "muon2_B524288_b95 pair h is stopped (U9, D4)" in res.stdout
    res = t31.s31("status", "--ledger-dir", str(t31.ledger), "--pairs", "w,h", FAKE_SQUEUE_FAIL="1")
    assert res.returncode == 2 and "squeue -u u failed" in res.stderr


def test_status_lists_the_runs_to_mark_invalid_for_a_rerun(t31):
    fill(t31, {M1: dict(c="3.30000", n1="tree", p1="3.30100")})
    res = t31.s31("status", "--ledger-dir", str(t31.ledger), "--pairs", "w,h")
    lines = res.stdout.splitlines()
    i = lines.index("needs_rerun muon1_B524288_b95: after a revision record, every valid run of the condition is "
                    "marked invalid (D3) and missing submits its points anew; the commands:")
    jobs = sorted(int(json.loads(p.read_text())["job_id"]) for p in t31.ledger.glob("*lr95*_muon1_B524288*"))
    assert [re.search(r"--job (\d+)", x)[1] for x in lines[i + 1:i + 4]] == [str(j) for j in jobs]


def test_the_command_line_of_select_and_consts(t31):
    fill(t31)
    out = t31.tmp / "out" / "todo12_s31_select.json"
    res = t31.s31("select", "--ledger-dir", str(t31.ledger), "--s2-verdict", VERDICT, "--out", str(out))
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0] == "complete: True" and f"written: {out}" in res.stdout
    assert "muonw_B524288_b95: inside, point c (x1)" in res.stdout and "3.2" not in res.stdout
    data = json.loads(out.read_text())
    assert data["complete"] is True and data["script"]["commit"] == t31.head
    res = t31.s31("select", "--ledger-dir", str(t31.ledger), "--s2-verdict", VERDICT, "--out", str(out))
    assert res.returncode == 2 and "never overwritten" in res.stderr
    res = t31.s31("consts")
    assert res.stdout.splitlines() == ["THRESHOLD 1/500", "THRESHOLD_CONFIRMED True",
                                       "DEADLINE 2026-11-07T23:59:00-05:00", "DEADLINE_PASSED False", "CAP_MIN 150",
                                       "TIME 02:30:00"]
    assert (S.CAP_MIN, S.TIME, S.SETTING, S.SEED, S.RECORD, S.STAGE) == (150, "02:30:00", "dang", 0, 1, 3)
    assert t31.s31("plan-all", "--pairs", "w,x").returncode == 2


# ----------------------------------------------------------------------------- spec 14-4 revision 1 (R1-R8)

def test_r1_a_duplicate_whose_record_check_failed_stops_the_pair(g):
    """R1 (a): the used run is usable, a duplicate (the larger job id) reached step K and its record check failed."""
    used = g.rec(M2, "c", "usable", job=1001)
    dup = g.rec(M2, "c", "check", job=1004)
    ev = g.ev()
    assert ev.points[M2]["c"].run["run_id"] == used["run_id"] and ev.points[M2]["c"].state == "usable"
    assert "h" in ev.stopped and "w" not in ev.stopped and ev.marks[M2]["mark"] == "stopped"
    (why,) = ev.stopped["h"]
    assert dup["run_id"] in why and "left out as a duplicate" in why and "D4" in why and "3.28" not in why
    assert why in ev.marks[M2]["reason"]
    assert [x["reason"] for x in ev.excluded if x["run_id"] == dup["run_id"]][0].startswith("duplicate:")
    # a dref run's duplicate too
    g2 = G(g.tmp / "dref")
    g2.rec(S.Dref("muonw"), "dref", "usable")
    d = g2.rec(S.Dref("muonw"), "dref", "check")
    ev = g2.ev()
    assert "w" in ev.stopped and d["run_id"] in ev.stopped["w"][0] and ev.points[S.Dref("muonw")]["dref"].state == (
        "usable")


def test_r1_a_diverged_duplicate_of_the_base_betas_centre_stops_the_pair(g):
    """R1 (b): muonw's and muonh's centre at the base beta, a usable run and a duplicate that diverged."""
    g.rec(W1, "c", "usable")
    dup = g.rec(W1, "c", "diverged")
    ev = g.ev()
    assert ev.points[W1]["c"].state == "usable" and ev.marks[W1]["mark"] == "stopped" and "h" not in ev.stopped
    assert dup["run_id"] in ev.stopped["w"][0] and "U9" in ev.stopped["w"][0]
    g.rec(H1, "c", "usable")
    dk = g.rec(H1, "c", "diverged_k")  # NaN at step K: diverged, not check_failed
    ev = g.ev()
    assert dk["run_id"] in ev.stopped["h"][0] and "U9" in ev.stopped["h"][0]
    # a duplicate that diverged with the tree changed is not diverged (unusable): nothing stops
    g3 = G(g.tmp / "tree")
    g3.rec(W1, "c", "usable")
    g3.rec(W1, "c", "diverged", tree_changed=True)
    assert not g3.ev().stopped


def test_r1_a_diverged_duplicate_elsewhere_is_only_left_out(g):
    """R1 (c): another beta of muonw, muon1, or another point of the base beta's centre: left out, nothing stops."""
    for c, p in ((W975, "c"), (M1, "c"), (W1, "n1")):
        g.rec(c, p, "usable")
        dup = g.rec(c, p, "diverged")
        ev = g.ev()
        assert not ev.stopped and ev.points[c][p].state == "usable", (c, p)
        assert [x["reason"] for x in ev.excluded if x["run_id"] == dup["run_id"]][0].startswith("duplicate:")


def test_r2_the_watch_counts_what_is_left_of_the_queued_jobs(t31):
    fill(t31, skip=(M2,))
    t31.cond(M2, dict(c="3.30000"))  # n1 and p1 to submit at 1x: 2 x 2.35 SU
    used = ["50|exp03-todo12-s3-lr95c|6-01:00:00|gres/gpu:h100-80=1",  # 145 h: 290 SU
            "9101|exp03-todo12-s3-lr95n2|00:30:00|gres/gpu:h100-80=1"]  # the running job below: 1 SU so far
    running = (9101, M1Q, "n2", "RUNNING")  # 1/4x: 2.5 expected, 1.5 left
    pending = (9102, W4, "n2", "PENDING")  # 4x: 3.5 expected, all of it left
    res = t31.submit("missing", FAKE_SACCT="\n".join(used), FAKE_JOBS=t31.jobs(running, pending))
    assert res.returncode == 0, res.stderr
    out = res.stdout
    for line in ("  9101 exp03-todo12-s3-lr95n2 RUNNING B131072 K13000: expected 2.50, so far 1.00 (sacct), left "
                 "1.50 SU", "  9102 exp03-todo12-s3-lr95n2 PENDING B2097152 K1275: expected 3.50, so far 0.00 (sacct), "
                 "left 3.50 SU"):
        assert line in out
    assert ("used so far 291.00 (sacct; running jobs their time so far) + left of the queued jobs 5.00 + this "
            "submission 4.70 = 300.70 SU, against the watch of 300 SU") in out
    assert "WARNING: stage 3-1's use may pass 300 SU" in out
    # without the PENDING job: 297.20 SU, no warning
    res = t31.submit("missing", FAKE_SACCT="\n".join(used), FAKE_JOBS=t31.jobs(running))
    assert "left of the queued jobs 1.50 + this submission 4.70 = 297.20 SU" in res.stdout
    assert "WARNING: stage 3-1's use" not in res.stdout
    # a started job past its expected use leaves 0; a dref job's K is 813 (2.4 SU)
    late = (9103, M1, "n2", "RUNNING")
    sacct = [used[0], "9103|exp03-todo12-s3-lr95n2|02:00:00|gres/gpu:h100-80=1"]  # 4 SU so far, 2.35 expected
    res = t31.submit("missing", FAKE_SACCT="\n".join(sacct),
                     FAKE_JOBS=t31.jobs(late, (9104, S.Dref("muonh"), "dref", "PENDING")))
    assert "  9103 exp03-todo12-s3-lr95n2 RUNNING B524288 K3250: expected 2.35, so far 4.00 (sacct), left 0.00 SU" in (
        res.stdout)
    assert "  9104 exp03-todo12-s3-dref PENDING B2097152 K813: expected 2.40, so far 0.00 (sacct), left 2.40 SU" in (
        res.stdout)
    assert "used so far 294.00 (sacct; running jobs their time so far) + left of the queued jobs 2.40" in res.stdout
    assert "= 301.10 SU" in res.stdout and "WARNING: stage 3-1's use may pass 300 SU" in res.stdout


def consts_then_passed(tree):
    """The env's python stand-in, made to say DEADLINE_PASSED True from the second consts on: the clock passes the
    deadline while the submit script waits for its answer (only in the tests; the script has no clock to set)."""
    py = tree.project / "envs" / "soap" / "bin" / "python"
    mark = tree.tmp / "consts_read"
    head, rest = py.read_text().split("\n", 1)
    py.write_text(f"""{head}
if [ "$1" = scripts/track3_cmp_s31.py ] && [ "$2" = consts ]; then
    if [ -e "{mark}" ]; then
        PYTHONPATH="{tree.clock}" {sys.executable} -B "$@" | sed 's/^DEADLINE_PASSED False$/DEADLINE_PASSED True/'
        exit 0
    fi
    : > "{mark}"
fi
{rest}""")


def test_r3_the_deadline_is_read_again_after_the_answer(t31):
    fill(t31, skip=(M2,))
    t31.cond(M2, dict(c="3.30000"))
    consts_then_passed(t31)
    res = t31.submit("missing", dry=False, stdin="yes\n")
    assert res.returncode == 1 and "deadline 2026-11-07T23:59:00-05:00 (passed: False)" in res.stdout
    assert len(submitted(res.stdout)) == 2  # planned before the answer
    assert "after the answer, the deadline 2026-11-07T23:59:00-05:00 has passed" in res.stderr and t31.calls() == []
    # all is not refused by it (its plan-missing runs on the tree's clock, BEFORE, here)
    (t31.tmp / "second").mkdir()
    t = Tree31(t31.tmp / "second")
    consts_then_passed(t)
    res = t.submit("all", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert len(t.calls()) == 74


@pytest.mark.parametrize("cmd", [["plan-missing"], ["plan-ext"], ["plan-retry", "--job", "1001"]])
def test_r3_the_plans_stop_after_the_deadline(g, monkeypatch, capsys, cmd):
    g.rec(M1, "c", "failed", job=1001)
    monkeypatch.setattr(S, "read_queue", lambda: [])
    monkeypatch.setattr(S, "now_utc", lambda: AFTER)
    assert S.main([cmd[0], "--ledger-dir", str(g.led), "--pairs", "w,h", *cmd[1:]]) == 2
    err = capsys.readouterr().err
    assert f"ERROR: {cmd[0]}: the deadline 2026-11-07T23:59:00-05:00 has passed" in err
    monkeypatch.setattr(S, "now_utc", lambda: BEFORE)
    monkeypatch.setattr(S, "REPO", g.repo)
    S.main([cmd[0], "--ledger-dir", str(g.led), "--pairs", "w,h", *cmd[1:]])
    assert "deadline" not in capsys.readouterr().err
    # status is not a plan: it still tells the states after the deadline
    monkeypatch.setattr(S, "now_utc", lambda: AFTER)
    assert S.main(["status", "--ledger-dir", str(g.led), "--pairs", "w,h"]) == 0


def test_r4_switch_files_hold_every_file_the_stage31_jobs_and_the_choice_read():
    """E1 (iv), the list decided 2026-11-05 13:3x EST: a new import on the stage 3-1 path (the jobs' ledger, record
    check and upload, and the choice), a new file train-start hashes or a new file of SHA256SUMS fails here until it is
    added to SWITCH_FILES. The imports are read in a new interpreter, so that the other tests' imports do not count."""
    code = """
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import track3_cmp_s31, track3_cmp_ledger, track3_cmp_run_check, upload_track3_cmp_wandb
root = Path("scripts").resolve()
for m in list(sys.modules.values()):
    f = getattr(m, "__file__", None)
    if f and root in Path(f).resolve().parents:
        print(Path(f).resolve().relative_to(root.parent).as_posix())
"""
    res = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    mods = set(res.stdout.split())
    assert {"scripts/track3_cmp_s31.py", "scripts/track3_sweep_ledger.py", "scripts/track3_ledger.py",
            "scripts/track3_log.py", "scripts/track3_sweep_check.py", "scripts/track3_cmp_hparams.py"} <= mods
    assert mods <= set(S.SWITCH_FILES), sorted(mods - set(S.SWITCH_FILES))
    # the files train-start hashes into the ledger, with either copy
    hashed = {k for copy in CL.COPIES.values() for k in CL.train_code_files(copy)}
    assert {"scripts/track3_probe.py", "scripts/track3_probe_compare.py"} <= hashed
    assert hashed <= set(S.SWITCH_FILES), sorted(hashed - set(S.SWITCH_FILES))
    # SHA256SUMS of third_party and every file it lists (todo12_train.sbatch: sha256sum -c), as read now
    sums = "third_party/modded_nanogpt/SHA256SUMS"
    listed = {line.split()[1] for line in (REPO / sums).read_text().splitlines() if line.strip()}
    assert len(listed) == 6 and {sums, *listed} <= set(S.SWITCH_FILES), sorted({sums, *listed} - set(S.SWITCH_FILES))
    # stage 2's verdict, which check-s2 and select read
    assert VERDICT in S.SWITCH_FILES and (REPO / VERDICT).is_file()
    assert len(S.SWITCH_FILES) == len(set(S.SWITCH_FILES)) == 27
    assert all((REPO / p).is_file() for p in S.SWITCH_FILES)


def test_r6_whether_a_run_that_reached_step_k_diverged_cannot_be_told(t31):
    """R6: step K seen in the ledger, no Track 3 log and the ledger's diverged empty: status and select stop."""
    fill(t31, skip=(M1,))
    t31.cond(M1, dict(c="3.30000", p1="3.30100"))
    rec = t31.rec(M1, "n1", "usable", "3.30200", track3=False, diverged=None)
    out = t31.tmp / "out.json"
    for args in (["status", "--ledger-dir", str(t31.ledger), "--pairs", "w,h"],
                 ["select", "--ledger-dir", str(t31.ledger), "--s2-verdict", VERDICT, "--out", str(out)]):
        res = t31.s31(*args)
        assert res.returncode == 2 and rec["run_id"] in res.stderr and "R6" in res.stderr, args
        assert "has no Track 3 log although it reached step 3250" in res.stderr and "3.302" not in res.stderr
    assert not out.exists()


def test_r6_the_cases_around_it(g):
    rec = g.rec(M1, "c", "usable", track3=False, diverged=False)  # diverged false is not true either
    with pytest.raises(S.S31Error, match="R6"):
        g.ev()
    g2 = G(g.tmp / "gone")
    rec = g2.rec(M1, "c", "usable")
    shutil.rmtree(Path(rec["work_dir"]))  # the run directory is gone: the log cannot be read
    with pytest.raises(S.S31Error, match="the Track 3 log: .* is not there"):
        g2.ev()
    g3 = G(g.tmp / "marked")
    g3.rec(M1, "c", "diverged_k", track3=False)  # the ledger's mark: diverged, as before
    assert g3.ev().points[M1]["c"].state == "diverged"
    g4 = G(g.tmp / "before")
    g4.rec(M1, "c", "failed")  # stopped before training (no logs directory): retryable, as before
    assert g4.ev().points[M1]["c"].state == "retryable"


def test_r7_a_diverged_points_why_has_the_record_checks_note(g):
    g.rec(M1, "c", "diverged_k")
    ev = g.ev()
    pt = ev.points[M1]["c"]
    assert pt.state == "diverged" and pt.why.endswith("; run_check_ok false: val_loss nan")
    assert any(line.strip().startswith("c x1: diverged") and "run_check_ok false: val_loss nan" in line
               for line in S.status_lines(ev, g.led))
    g.rec(M2, "c", "diverged", run_check_ok=True)  # no note when the record check passed
    assert "run_check_ok" not in g.ev().points[M2]["c"].why


def test_r8_nothing_of_a_condition_that_needs_a_rerun_is_submitted(t31):
    fill(t31, skip=(M1,))
    t31.cond(M1, dict(c="3.30000", n1="tree"))  # n1 unusable: needs_rerun; p1 absent
    plan = ["plan-missing", "--ledger-dir", str(t31.ledger), "--pairs", "w,h"]
    res = t31.s31(*plan)
    assert res.returncode == 0 and res.stdout == "", res.stderr
    assert "note: muon1_B524288_b95: nothing submitted: needs_rerun (unusable point(s) n1" in res.stderr
    res = t31.s31("plan-ext", "--ledger-dir", str(t31.ledger), "--pairs", "w,h")
    assert res.returncode == 0 and "note: muon1_B524288_b95: nothing submitted: needs_rerun" in res.stderr
    bad = t31.rec(M1, "p1", "failed")  # a retryable point of it
    res = t31.s31("plan-retry", "--ledger-dir", str(t31.ledger), "--pairs", "w,h", "--job", bad["job_id"])
    assert res.returncode == 2 and "not retried: muon1_B524288_b95: nothing submitted: needs_rerun" in res.stderr
    res = t31.submit("retry", bad["job_id"])
    assert res.returncode == 1 and submitted(res.stdout) == [] and "needs_rerun" in res.stderr
    # D3: after the revision record every run of the condition is marked invalid; missing gives its three points
    for p in t31.ledger.glob("*lr95*_muon1_B524288*"):
        mark_invalid(t31, json.loads(p.read_text()), 900_000)
    res = t31.s31(*plan)
    assert res.returncode == 0 and res.stdout.splitlines() == [S.cond_line(M1, p) for p in S.START], res.stderr
    res = t31.submit("missing")
    assert [(e["CMP_METHOD"], e["T12_B"], e["T12_TEST"]) for _, e, _ in submitted(res.stdout)] == [
        ("muon1", "524288", t) for t in ("lr95c", "lr95n1", "lr95p1")]
