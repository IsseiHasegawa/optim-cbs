"""Spec 14-7 part 1 addition sec. 16 with revisions 1 and 2 (sec. 19, 20) (exp03 TODO12 Q2): aggregate and upload
(scripts/track3_cmp_q2_aggregate.py). The measured cluster's records are written as the driver and the tool write them
(write_ledger, Q.new_points_dir, Q.submit_log_submitted and Q.submit_log_settle); Anvil's contents and _final.json as
select --final writes them; the two 14-8 outputs in their production form in a temporary clone of the tools (and once
from the real 14-8 tool); the chain test runs the real select --final, stage-transfer, localize and driver. CPU only,
no network, W&B replaced in sys.modules, every clock and squeue an argument."""
import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cbs_probe as P  # noqa: E402
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_aggregate as A  # noqa: E402
import track3_cmp_q2_probe as D  # noqa: E402
import track3_cmp_t12s33_fit as FIT  # noqa: E402
from track3_ledger import write_ledger  # noqa: E402
from test_q2_probe import data_dir, small  # noqa: E402,F401  (the fixtures of the chain test)
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)

UTC = datetime.timezone.utc
AT_CUTOFF = datetime.datetime(2026, 11, 26, 4, 59, tzinfo=UTC)
AFTER = datetime.datetime(2026, 11, 26, 5, 0, tzinfo=UTC)
LATE = datetime.datetime(2026, 12, 1, 5, 0, tzinfo=UTC)
WHEN = "2026-11-26T00:00:00-05:00"
MEASURED_AT = "2026-11-27T00:00:00-05:00"
END_OK = "2026-11-27T01:00:00-05:00"
END_AT_DEADLINE = "2026-11-30T23:59:00-05:00"
END_LATE = "2026-12-01T00:30:00-05:00"
K = 3250
CF = 0.5
X1 = 524288
H40 = "a" * 40
GPU = "NVIDIA GH200 120GB"
DRIVER_SHA = hashlib.sha256((REPO / A.DRIVER).read_bytes()).hexdigest()
SUB = "/".join(A.RESULTS) + "/todo12_s33"
SENTINEL = 98765.4321
SCALE_UP = {"95": 100.0, "975": 50.0, "929": 150.0}
SCALE_S1 = {"muonh": {"95": 10.0, "975": 6.0, "929": 13.0}, "other": {"95": 10.0, "975": 8.0, "929": 12.0}}
MUONH_FORMS = {"up": 1.0, "lo": 1.2, "d0t0": 0.9, "dit0": 1.1}
RHO = {"975": (0.45, [0.40, 0.52]), "929": (1.6, [1.45, 1.8])}


# ----------------------------------------------------------------------------- the files a gate must not open

_WATCH, _SEEN = [], []


def _audit(event, args):
    if not _WATCH or event not in ("open", "os.listdir", "os.scandir") or not args:
        return
    p = args[0]
    if p is None or isinstance(p, int):
        return
    try:
        s = os.fsdecode(p)
    except TypeError:
        return
    if any(s == w or s.startswith(w + os.sep) for w in _WATCH):
        _SEEN.append((event, s))


sys.addaudithook(_audit)


@contextlib.contextmanager
def watching(project):
    """Records every open or listing under the measured cluster's point records, driver logs and measurement
    ledgers."""
    pl = Q.places(project)
    dirs = [pl["points"], pl["logs"], pl["ledger"]]
    _WATCH[:] = sorted({str(d) for d in dirs} | {os.path.realpath(d) for d in dirs})
    _SEEN.clear()
    try:
        yield _SEEN
    finally:
        _WATCH.clear()


def no_number_or_path(text):
    """No number but in the fixed names (14-8, Q2, 3-3, R14, includes_1) and no path."""
    rest = text
    for token in ("14-8", "Q2", "3-3", "R14", "includes_1"):
        rest = rest.replace(token, "")
    return not re.search(r"[0-9]", rest) and "/" not in rest


# ----------------------------------------------------------------------------- the 14-8 outputs

def measured(value, iv, **over):
    q = dict(value=value, interval=iv, n_ok=300, failed=0, failed_fraction=0.0, failed_mark=False,
             undefined_counted_as_1=0)
    lo_hi = A.interval_of(iv) if iv is not None else None
    q["includes_1"] = None if lo_hi is None else lo_hi[0] <= 1 <= lo_hi[1]
    q.update(over)
    return q


def condition(m, b):
    c = dict(method=m, beta=b,
             cbs=dict(case=2, status="決まる", pair="1/2", straddle=[], no_interval=[], missing=[], text="1/2",
                      pair_tokens=[262144, 524288]),
             marks=["4×のLRがβから移した値"] if m in ("muon1", "muon2") and b != "95" else [],
             r14=dict(value=0.5, interval=[0.45, 0.55], n_ok=300, failed=0, failed_fraction=0.0, failed_mark=False),
             b_hat=dict(value=2.0, tokens=2.0 * X1, unit_tokens=X1, reason=None, interval=[1.5, 2.6], n_ok=300,
                        failed=0, failed_fraction=0.0, failed_mark=False),
             b_c=dict(value=200000.0, reason=None, interval=[150000.0, 250000.0], n_ok=300, failed=0,
                      failed_fraction=0.0, failed_mark=False),
             points={f"{m}_{b}_524288": dict(state="同定", marks=[]),
                     f"{m}_{b}_2097152": dict(state="同定", marks=[f"mark of {m} {b}"])})
    if b != "95":
        v, iv = RHO[b]
        c["rho_meas"] = measured(v, iv)
        c["b_c_ratio"] = measured(v, iv)
    return c


def q2_input():
    return dict(spec="14-8 sec. 10, todo12.md revision 13 (9)", tool="scripts/track3_cmp_t12s33_fit.py", head="b" * 40,
                conditions=[condition(m, b) for m in Q.METHODS for b in Q.BETAS])


def sigma_table():
    rows = []
    for m in Q.METHODS:
        for b in Q.BETAS:
            c = condition(m, b)
            rows.append({k: c[k] for k in ("method", "beta", "marks", "r14", "b_hat", "b_c", "rho_meas", "b_c_ratio")
                         if k in c})
    return dict(sigma=0.002, differences=[], points={}, conditions=[], comparisons={}, momentum={}, r14=rows)


def result(sigma=None):
    return dict(tool="scripts/track3_cmp_t12s33_fit.py", spec="14-8", mode="production", head="b" * 40,
                sigma=dict(value=0.0012), sigma_hat_tables=sigma)


def cond_of(q2, m, b):
    return next(c for c in q2["conditions"] if (c["method"], c["beta"]) == (m, b))


def sig_of(res, m, b):
    return next(c for c in res["sigma_hat_tables"]["r14"] if (c["method"], c["beta"]) == (m, b))


# ----------------------------------------------------------------------------- the tools' clone

def git(r, *a):
    return subprocess.run(["git", "-C", str(r), *a], capture_output=True, text=True, check=True)


def commit(r):
    git(r, "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x")


def write_14_8(repo, q2, res):
    d = repo / SUB
    d.mkdir(parents=True, exist_ok=True)
    for name, obj in ((A.Q2_INPUT, q2), (A.RESULT, res)):
        (d / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def make_repo(repo, q2, res):
    write_14_8(repo, q2, res)
    (repo / "scripts").mkdir()
    shutil.copyfile(REPO / A.DRIVER, repo / A.DRIVER)
    git(repo, "init", "-q")
    commit(repo)


# ----------------------------------------------------------------------------- the records

def estimates(up, s1, j, factor=1.0):
    b_up, b_s1 = up * j * factor, s1 * j * factor
    m = 1.0 + j
    return dict(muonh_up=dict(N=1.0, D=1.0, n=b_up * m, m=m, note=None, invalid=False, b_seq=b_up,
                              b_tokens=b_up * 1024),
                s1=dict(d0=dict(D=1.0, note=None, b_s1_seq=b_s1, b_s1_tokens=b_s1 * 1024, N_s1=1.0, n=b_s1 * m, m=m),
                        di=dict(D=1.0, note=None, b_s1_seq=1.1 * b_s1, b_s1_tokens=1.1 * b_s1 * 1024, N_s1=1.0, n=1.0,
                                m=1.0)),
                muonh={f: dict(D=1.0, note=None, b_core_seq=1.0, b_core_tokens=1024.0, b_muonh_seq=k * b_up,
                               b_muonh_tokens=k * b_up * 1024) for f, k in MUONH_FORMS.items()},
                simple=dict(tr_sigma=1.0, grad_sq=1.0, b_simple_seq=7.0, b_simple_tokens=7168.0),
                radial=dict(up=0.1, lo=0.2, up_over_d0=0.01, lo_over_di=0.02), width=1.2, kappa_w=0.0304,
                kappa_stationary=0.0304, invalid=False, invalid_reason=None, null_forms=[])


_JOBS = iter(range(9100001, 9199999))


class World:
    """Anvil's PROJECT (contents and _final.json), the measured cluster's PROJECT (localized contents, measurements,
    the submit record) and the tools' clone with the 14-8 outputs."""

    def __init__(self, tmp, monkeypatch, selected=Q.ORDER, measure=True, settle=True, q2=None, res=None, scale=None,
                 localized=True):
        self.tmp = Path(tmp)
        self.anvil, self.delta, self.out, self.repo = (self.tmp / x for x in ("anvil", "delta", "out", "tools"))
        self.t12s33 = self.repo / SUB
        self.scale = dict(scale or {})
        self.sacct_rows = []
        self.contents, self.m_contents = {}, {}
        make_repo(self.repo, q2 or q2_input(), res if res is not None else result())
        self.a_sel, self.d_sel = Q.places(self.anvil)["select"], Q.places(self.delta)["select"]
        self.a_sel.mkdir(parents=True)
        self.d_sel.mkdir(parents=True)
        groups = {}
        for name in Q.ORDER:
            if name in selected:
                c = self.anvil_content(name)
                Q.write_new(self.a_sel / f"{name}.json", c)
                self.contents[name] = c
                groups[name] = dict(selected=True, run_id=c["run_id"],
                                    select_sha256=Q.sha256_of(self.a_sel / f"{name}.json"))
            else:
                groups[name] = dict(selected=False, reason=Q.NO_RUN)
        Q.write_new(self.a_sel / Q.FINAL_NAME, dict(spec="14-7 part 2b sec. 2", final=True, written_at=WHEN,
                                                    groups=groups, n_selected=len(self.contents)))
        self.final_sha = Q.sha256_of(self.a_sel / Q.FINAL_NAME)
        shutil.copyfile(self.a_sel / Q.FINAL_NAME, self.d_sel / Q.FINAL_NAME)
        for name in self.contents:
            self.localize(name, localized=localized if isinstance(localized, bool) else name not in localized)
        self.chosen = {}
        monkeypatch.setattr(Q, "choose", self.choose)
        if measure:
            for name in self.contents:
                self.measure(name)
        if settle:
            self.settle()

    # --- the contents
    def anvil_content(self, name):
        g = Q.BY_NAME[name]
        run_id = f"exp03-run-{name}"
        points = [dict(j=j, s=-(-K * j // 8), path=f"/anvil/p/checkpoints/{run_id}/step{-(-K * j // 8):06d}.pt",
                       sha256=hashlib.sha256(f"{name} {j}".encode()).hexdigest(), bytes=1000 + j) for j in range(1, 9)]
        return dict(spec="14-7 part 1", group=name, kind="q2", method=g.method, beta=g.beta,
                    beta_value=Q.BETA_VALUE[g.beta], mu=Q.MU_OF[g.beta], seed_of_name=g.seed, seed=g.seed,
                    setting="dang", batch_tokens=X1, lr_mult=1.0, run_id=run_id, job_id="40000001", K_run=K,
                    points=points, code_file="scripts/track3_cmp_h.py", code_sha256="c" * 64, common_sha256="d" * 64,
                    selected_at=WHEN, slot=g.slot, purpose="first" if g.seed == 1 else "s32", serial=1,
                    plan_file="t12s33-x_j1.jsonl", ledger_sha256="e" * 64)

    def localize(self, name, localized=True):
        a = self.contents[name]
        ck = self.delta / "q2_transfer" / "checkpoints" / a["run_id"]
        m = dict(a, points=[dict(p, path=str(ck / Path(p["path"]).name), ledger_path=p["path"]) for p in a["points"]])
        if localized:
            m["localized"] = dict(from_sha256=Q.sha256_of(self.a_sel / f"{name}.json"), final_sha256=self.final_sha,
                                  from_dir=str(self.delta / "q2_transfer"), ckpt_dir=str(ck.parent), at=WHEN)
        Q.write_new(self.d_sel / f"{name}.json", m)
        self.m_contents[name] = m

    def choose(self, group, plan, runs):
        if group.name in self.chosen:
            got = self.chosen[group.name]
            if isinstance(got, Exception):
                raise got
            return got
        c = self.contents.get(group.name)
        return None if c is None else (None, dict(run_id=c["run_id"]), "x")

    def scales(self, name):
        g = Q.BY_NAME[name]
        seed = 1 + 0.1 * (g.seed - 1)
        up = self.scale.get((name, "up"), SCALE_UP[g.beta] * seed)
        s1 = self.scale.get((name, "s1"), SCALE_S1["muonh" if g.method == "muonh" else "other"][g.beta] * seed)
        return up, s1

    # --- the measurements
    def record(self, name, job, j, skipped=False):
        g = Q.BY_NAME[name]
        content = self.m_contents[name]
        p = content["points"][j - 1]
        base = dict(spec="14-7 part 1 sec. 3-4", group=name, kind="q2", run_id=content["run_id"], method=g.method,
                    beta=g.beta, beta_value=Q.BETA_VALUE[g.beta], seed=content["seed"], j=j, s=p["s"], K_run=K,
                    job_id=job, save=dict(path=p["path"], sha256=p["sha256"]))
        if skipped:
            return dict(base, invalid=True, skipped=True, null_forms=None, measured_at=MEASURED_AT,
                        invalid_reason="not measured: --skip-j (NaN or Inf at this j twice, spec 14-7 sec. 3-8)")
        up, s1 = self.scales(name)
        return dict(base, invalid=False, invalid_reason=None, null_forms=[], skipped=False,
                    save=dict(base["save"], keys_as_recorder_save=True), lr_mult=D.lr_mult(p["s"], K, CF),
                    cooldown_frac=CF, progress=p["s"] / K, probe=dict(seqs=65536, loss_mean=3.5 + 0.01 * j),
                    w_frob=[1.0], estimates={part: estimates(up, s1, j) for part in A.PARTS},
                    seconds=dict(load=1.0, forward_backward=200.0, copy_accumulate=10.0, decomposition=50.0,
                                 estimate=5.0, total=266.0 + j),
                    first_call=j == 1, gpu_memory=dict(max_allocated_mib=1000.0, max_reserved_mib=2000.0),
                    cluster="deltaai", gpu_name=GPU, torch_version="2.14.0+cu130", driver_sha256=DRIVER_SHA,
                    commit=H40, measured_at=MEASURED_AT)

    def measure(self, name, status="complete", skip=(), skip_records=None, stop=None, end=END_OK, js=None,
                submit=True, submit_skip="auto", edit=None, led_edit=None, job=None, sacct=True):
        """One measurement of the group as the driver leaves it, its submitted row and its sacct line."""
        job = job or str(next(_JOBS))
        pl = Q.places(self.delta)
        folder = Q.new_points_dir(pl["points"], name)
        skip_records = skip if skip_records is None else skip_records
        js = range(1, 9) if js is None else js
        for j in js:
            rec = self.record(name, job, j, skipped=j in skip_records)
            if edit is not None:
                rec = edit(j, rec) or rec
            write_ledger(folder / f"j{j}.json", rec, create=True)
        m = self.m_contents[name]
        led = dict(spec="14-7 part 1 sec. 2", group=name, kind="q2", job_id=job, status=status, start_time=WHEN,
                   end_time=None if status == "running" else end, points_dir=folder.name, skip_j=sorted(skip),
                   measure_halves=True, block0_sha256_constant=D.BLOCK0_SHA256, points_measured=len(list(js)),
                   points_invalid=len(skip), stop=stop, seconds={}, cluster="deltaai", gpu_name=GPU,
                   device="cuda:0", torch_version="2.14.0+cu130", cuda_version="13.0", driver_sha256=DRIVER_SHA,
                   commit=H40, tree_clean=True, select_sha256=Q.sha256_of(self.d_sel / f"{name}.json"),
                   run_id=m["run_id"], reselect="skipped (final)", final_sha256=self.final_sha,
                   block=dict(sha256=D.BLOCK0_SHA256, file_name="fineweb_train_000096.bin"), cooldown_frac=CF)
        if led_edit is not None:
            led_edit(led)
        pl["ledger"].mkdir(parents=True, exist_ok=True)
        write_ledger(pl["ledger"] / f"{name}_j{job}.json", led, create=True)
        if submit:
            sk = (skip[0] if skip else "-") if submit_skip == "auto" else submit_skip
            Q.submit_log_submitted(self.delta, WHEN, "deltaai", "run", name, job, H40, "01:31:00", str(sk))
        if sacct:
            self.sacct_rows.append(f"{job}|{name}|{'RUNNING' if status == 'running' else 'COMPLETED'}|100|gres/gpu=1\n")
        return job, folder

    def submit_only(self, name, state="PENDING"):
        """A submitted row of the group whose job has made no measurement yet; its sacct line (none if state is
        None: the job is not in sacct)."""
        job = str(next(_JOBS))
        Q.submit_log_submitted(self.delta, WHEN, "deltaai", "run", name, job, H40, "01:31:00", "-")
        if state:
            self.sacct_rows.append(f"{job}|{name}|{state}|0|gres/gpu=1\n")
        return job

    def measure_check(self, method):
        """A measurement of a check group (stage 1's B6, one point), as check-groups and the driver write it."""
        name = f"q2chk_{method}"
        if not (self.d_sel / f"{name}.json").exists():
            Q.write_new(self.d_sel / f"{name}.json", dict(group=name, kind="q2chk", method=method, beta="95", seed=0,
                                                         run_id=f"b6-{method}", K_run=500, batch_tokens=X1,
                                                         points=[dict(j=1, s=250, sha256="f" * 64)]))
        job = str(next(_JOBS))
        pl = Q.places(self.delta)
        folder = Q.new_points_dir(pl["points"], name)
        rec = dict(group=name, kind="q2chk", run_id=f"b6-{method}", j=1, s=250, K_run=500, job_id=job, invalid=False,
                   skipped=False, lr_mult=1.0, progress=0.5, estimates={p: estimates(3.0, 2.0, 1) for p in A.PARTS},
                   probe=dict(loss_mean=4.0), seconds=dict(total=300.0), cluster="deltaai", gpu_name=GPU,
                   measured_at=MEASURED_AT)
        write_ledger(folder / "j1.json", rec, create=True)
        pl["ledger"].mkdir(parents=True, exist_ok=True)
        write_ledger(pl["ledger"] / f"{name}_j{job}.json",
                     dict(group=name, kind="q2chk", job_id=job, status="complete", points_dir=folder.name,
                          end_time=END_OK, cluster="deltaai", gpu_name=GPU, commit=H40, cooldown_frac=CF,
                          block=dict(sha256=D.BLOCK0_SHA256)), create=True)
        return job, folder

    def settle(self, now=AFTER):
        lines, code = Q.submit_log_settle(self.delta, "deltaai", WHEN, now, "".join(self.sacct_rows), head=H40)
        assert code == 0 and lines[0].endswith("written"), lines
        return json.loads(Q.submit_log_path(self.delta).read_text().splitlines()[-1])

    # --- edits after the fact
    def ledger_path(self, folder):
        return next(p for p in Q.places(self.delta)["ledger"].glob("*.json")
                    if json.loads(p.read_text()).get("points_dir") == folder.name)

    def edit_ledger(self, folder, **fields):
        path = self.ledger_path(folder)
        led = json.loads(path.read_text())
        led.update(fields)
        write_ledger(path, led)

    def set_14_8(self, q2=None, res=None):
        old_q2 = json.loads((self.t12s33 / A.Q2_INPUT).read_text())
        old_res = json.loads((self.t12s33 / A.RESULT).read_text())
        write_14_8(self.repo, q2 if q2 is not None else old_q2, res if res is not None else old_res)
        commit(self.repo)

    def folder(self, name, n=0):
        return Q.places(self.delta)["points"] / (name if n == 0 else f"{name}_r{n}")

    # --- aggregate
    def run(self, **kw):
        args = dict(project=str(self.anvil), measured=str(self.delta), t12s33=str(self.t12s33), out_dir=str(self.out),
                    now=AFTER, queue="", repo=self.repo)
        args.update(kw)
        return A.aggregate(args["project"], args["measured"], args["t12s33"], args["out_dir"], args["now"],
                           args["queue"], repo=args["repo"])

    def doc(self, out=None):
        return json.loads(((out or self.out) / A.OUT_FILES[0]).read_text())


def group(doc, name):
    return next(g for g in doc["groups"] if g["group"] == name)


def level(doc, name, form, agg="G0"):
    return next(r for r in doc["levels"] if r["group"] == name and r["form"] == form and r.get("aggregation") == agg)


def c3(doc, m, b, pred, key="rho_meas"):
    return next(r for r in doc["comparison3"] if (r["method"], r["beta"], r["predictor"], r["measured"])
                == (m, b, pred, key))


def c2(doc, m, b, form):
    return next(r for r in doc["comparison2"] if (r["method"], r["beta"], r["estimator"]) == (m, b, form))


def used(doc):
    return [g["group"] for g in doc["groups"] if g["used"]]


def outputs_bytes(out):
    return b"".join((out / n).read_bytes() for n in A.OUT_FILES)


# ============================================================================= 1. the gate

def g_project(w):
    return dict(project=None)


def g_cutoff(w):
    return dict(now=AT_CUTOFF)


def g_no_clock(w):
    return dict(now=None)


def g_squeue_failed(w):
    return dict(queue=None)


def g_squeue_unreadable(w):
    return dict(queue="x\n")


def g_job_33(w):
    return dict(queue="1|t12s33-w1|x\n")


def g_comment_33(w):
    return dict(queue="1|other|HEAD t12s33 run\n")


def g_prod_measured(w):
    return dict(measured="/work/hdd/bjyc/ihasegawa/q2_deltaai")


def g_prod_project(w):
    return dict(project="/anvil/projects/x-cis261753")


def g_dirty(w):
    (w.repo / "x.txt").write_text("x")


def g_no_commit(w):
    r = w.tmp / "empty"
    r.mkdir()
    git(r, "init", "-q")
    return dict(repo=r)


def g_missing(w):
    (w.t12s33 / A.Q2_INPUT).unlink()
    commit(w.repo)


def g_outside(w):
    shutil.copytree(w.t12s33, w.tmp / "elsewhere")
    return dict(t12s33=str(w.tmp / "elsewhere"))


def g_not_results(w):
    shutil.copytree(w.t12s33, w.repo / "other")
    commit(w.repo)
    return dict(t12s33=str(w.repo / "other"))


def g_untracked(w):
    results = w.repo / "/".join(A.RESULTS)
    shutil.copytree(w.t12s33, results / "ignored")
    (results / ".gitignore").write_text("ignored/\n")
    commit(w.repo)
    return dict(t12s33=str(results / "ignored"))


def g_not_head(w):
    git(w.repo, "update-index", "--assume-unchanged", f"{SUB}/{A.RESULT}")
    with open(w.t12s33 / A.RESULT, "a") as f:
        f.write(" ")
    assert git(w.repo, "status", "--porcelain").stdout == ""


def g_check_inputs(w):
    w.set_14_8(q2=dict(value=A.NA, reason="check inputs"))


def g_eleven(w):
    q = q2_input()
    q["conditions"].pop()
    w.set_14_8(q2=q)


def g_twice(w):
    q = q2_input()
    q["conditions"][1] = dict(q["conditions"][0])
    w.set_14_8(q2=q)


def g_no_sigma_key(w):
    r = result()
    del r["sigma_hat_tables"]
    w.set_14_8(res=r)


def g_sigma_rows(w):
    t = sigma_table()
    t["r14"].pop()
    w.set_14_8(res=result(sigma=t))


def g_sigma_check_inputs(w):
    w.set_14_8(res=result(sigma=dict(value=A.NA, reason="check inputs")))


def g_minus_inf(w):
    q = q2_input()
    q["conditions"][0]["b_hat"]["interval"] = ["-inf", 3.0]
    w.set_14_8(q2=q)


def g_includes_1(w):
    q = q2_input()
    cond_of(q, "muonh", "975")["rho_meas"]["includes_1"] = True
    w.set_14_8(q2=q)


def g_includes_1_sigma(w):
    t = sigma_table()
    next(r for r in t["r14"] if (r["method"], r["beta"]) == ("muon2", "929"))["b_c_ratio"]["includes_1"] = True
    w.set_14_8(res=result(sigma=t))


def g_includes_1_missing(w):
    q = q2_input()
    del cond_of(q, "muonw", "929")["b_c_ratio"]["includes_1"]
    w.set_14_8(q2=q)


def g_unit(w):
    q = q2_input()
    cond_of(q, "muon1", "95")["b_hat"]["unit_tokens"] = 262144
    w.set_14_8(q2=q)


def g_out_not_empty(w):
    w.out.mkdir()
    (w.out / "x").write_text("x")


def g_out_in_tree(w):
    return dict(out_dir=str(w.repo / "out"))


def g_no_final(w):
    (w.a_sel / Q.FINAL_NAME).unlink()


def g_not_final(w):
    data = json.loads((w.a_sel / Q.FINAL_NAME).read_text())
    data["final"] = False
    (w.a_sel / Q.FINAL_NAME).write_text(json.dumps(data))


def log_lines(w):
    return Q.submit_log_path(w.delta).read_text().splitlines()


def write_log(w, lines):
    Q.submit_log_path(w.delta).write_text("".join(x + "\n" for x in lines))


def g_no_row(w):
    write_log(w, log_lines(w)[:-1])


def g_two_rows(w):
    write_log(w, log_lines(w) + log_lines(w)[-1:])


def g_row_anvil(w):
    lines = log_lines(w)
    row = json.loads(lines[-1])
    row["cluster"] = "anvil"
    write_log(w, lines[:-1] + [json.dumps(row)])


def g_row_groups(w):
    lines = log_lines(w)
    row = json.loads(lines[-1])
    del row["groups"][Q.ORDER[3]]
    write_log(w, lines[:-1] + [json.dumps(row)])


def g_submitted_after(w):
    Q.submit_log_submitted(w.delta, WHEN, "deltaai", "run", Q.ORDER[0], "999", H40, "01:31:00", "-")


def g_log_unreadable(w):
    write_log(w, log_lines(w) + ["{"])


def g_measured_final(w):
    (w.d_sel / Q.FINAL_NAME).write_bytes((w.a_sel / Q.FINAL_NAME).read_bytes() + b" ")


def g_measured_final_missing(w):
    (w.d_sel / Q.FINAL_NAME).unlink()


GATES = [
    (g_project, "PROJECT is not set"),
    (g_cutoff, "before the cutoff"), (g_no_clock, "before the cutoff"),
    (g_squeue_failed, "squeue failed"), (g_squeue_unreadable, "squeue failed"),
    (g_job_33, "a 3-3 job is in the queue"), (g_comment_33, "a 3-3 job is in the queue"),
    (g_prod_measured, "a replaced clock or queue with a production place"),
    (g_prod_project, "a replaced clock or queue with a production place"),
    (g_dirty, "the working tree is not clean"), (g_no_commit, "the working tree has no commit"),
    (g_missing, "the 14-8 outputs are not in the folder given"),
    (g_outside, "the 14-8 outputs are not in the repository"),
    (g_not_results, "the 14-8 outputs are not under the results folder"),
    (g_untracked, "the 14-8 outputs are not tracked"),
    (g_not_head, "the 14-8 outputs are not the bytes of HEAD"),
    (g_check_inputs, "the Q2 input is the output of check inputs"),
    (g_eleven, "the Q2 input does not have each condition once"),
    (g_twice, "the Q2 input does not have each condition once"),
    (g_no_sigma_key, "the 14-8 result has no sigma_hat_tables"),
    (g_sigma_rows, "the sigma-hat table does not have each row of R14 once"),
    (g_sigma_check_inputs, "the sigma-hat table does not have each row of R14 once"),
    (g_minus_inf, 'a 14-8 output has "-inf"'),
    (g_includes_1, "includes_1 of a 14-8 output is not what its interval gives"),
    (g_includes_1_sigma, "includes_1 of a 14-8 output is not what its interval gives"),
    (g_includes_1_missing, "includes_1 of a 14-8 output is not what its interval gives"),
    (g_unit, "B-hat of a 14-8 output is not in the base batch's units"),
    (g_out_not_empty, "the out-dir is not an empty directory"),
    (g_out_in_tree, "the out-dir is inside the working tree"),
    (g_no_final, "no final file"), (g_not_final, "the final file is not final"),
    (g_no_row, "the submit record has no settled or closed row"),
    (g_two_rows, "the submit record has more than one settled or closed row"),
    (g_row_anvil, "the settled or closed row is not of deltaai"),
    (g_row_groups, "the settled or closed row does not have the groups of the order"),
    (g_submitted_after, "a submission follows the settled or closed row"),
    (g_log_unreadable, "the submit record cannot be read"),
    (g_measured_final, "the measured cluster's final file is not Anvil's"),
    (g_measured_final_missing, "the measured cluster's final file is not Anvil's"),
]


@pytest.mark.parametrize("change,why", GATES, ids=[f.__name__ for f, _ in GATES])
def test_1_each_gate_refuses_before_any_point_record_is_opened(tmp_path, monkeypatch, change, why):
    w = World(tmp_path, monkeypatch)
    kw = change(w) or {}

    def opened(*a, **k):
        raise AssertionError("a reader of the records was called")
    for name in ("measurements_of", "ledger_of_points", "measured", "points_dirs"):
        monkeypatch.setattr(Q, name, opened)
    monkeypatch.setattr(A, "read_points", opened)
    with watching(w.delta) as seen:
        with pytest.raises(Q.Refused) as e:
            w.run(**kw)
    assert str(e.value) == why and no_number_or_path(why)
    assert seen == []
    out = Path(kw.get("out_dir", w.out))
    assert not out.exists() or [p.name for p in out.iterdir()] == (["x"] if change is g_out_not_empty else [])


def test_1_the_gate_passes_and_only_then_the_records_are_read(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    with watching(w.delta) as seen:
        w.run()
    assert any(s.endswith("j1.json") for _, s in seen) and any("runs_q2" in s for _, s in seen)
    assert sorted(p.name for p in w.out.iterdir()) == sorted(A.OUT_FILES)


def test_1_main_reads_the_clock_and_squeue_once_and_refuses_with_one_line(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(A, "utc_now", lambda: calls.append("clock") or AT_CUTOFF)
    monkeypatch.setattr(FIT, "squeue_text", lambda: calls.append("squeue") or "")
    monkeypatch.setattr(A, "REPO", w.repo)
    monkeypatch.setenv("PROJECT", str(w.anvil))
    argv = ["aggregate", "--measured", str(w.delta), "--t12s33", str(w.t12s33), "--out-dir", str(w.out)]
    with watching(w.delta) as seen:
        assert A.main(argv) == 2
    assert calls == ["clock", "squeue"] and seen == []
    out = capsys.readouterr()
    assert out.out == "" and out.err == "aggregate: refused: before the cutoff\n" and not w.out.exists()
    calls.clear()
    monkeypatch.setattr(A, "utc_now", lambda: calls.append("clock") or AFTER)
    assert A.main(argv) == 0
    assert calls == ["clock", "squeue"]
    printed = capsys.readouterr().out.splitlines()
    assert printed[-6:] == [f"aggregate: wrote {n} {hashlib.sha256((w.out / n).read_bytes()).hexdigest()}"
                            for n in A.OUT_FILES]
    monkeypatch.delenv("PROJECT")
    assert A.main(argv) == 2 and capsys.readouterr().err == "aggregate: refused: PROJECT is not set\n"


def test_1_a_failure_after_the_gate_writes_nothing_and_says_only_the_type(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, monkeypatch)
    monkeypatch.setattr(A, "utc_now", lambda: AFTER)
    monkeypatch.setattr(FIT, "squeue_text", lambda: "")
    monkeypatch.setattr(A, "REPO", w.repo)
    monkeypatch.setenv("PROJECT", str(w.anvil))
    monkeypatch.setattr(A, "comparison3", lambda *a: 1 / 0)
    argv = ["aggregate", "--measured", str(w.delta), "--t12s33", str(w.t12s33), "--out-dir", str(w.out)]
    assert A.main(argv) == 1
    assert capsys.readouterr().err == "aggregate: error: ZeroDivisionError\n" and not w.out.exists()


# ============================================================================= 2. the measurement to use

def test_2_settled_and_complete_every_group_is_used(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run()
    doc = w.doc()
    assert used(doc) == list(Q.ORDER) and doc["submit_record"]["outcome"] == "settled"
    for name in Q.ORDER:
        g = group(doc, name)
        assert g["measurement"] == name and g["cluster"] == "deltaai" and g["commit"] == H40 and g["reason"] is None
    roles = {(e["group"], e["folder"]): e["role"] for e in doc["measurements"]}
    assert set(roles.values()) == {A.USED} and len(roles) == 14
    assert doc["marks"] == [] and doc["clusters"] == {n: "deltaai" for n in Q.ORDER}


def sentinel_edit(j, rec):
    """Every form's value in every part, their n and m, and the probe's loss: the mark of a value not to list."""
    for part in A.PARTS:
        est = rec["estimates"][part]
        for path in A.VALUE_AT.values():
            A.get(est, *path[:-1])[path[-1]] = SENTINEL
        for path in A.NM_AT.values():
            A.get(est, *path).update(n=SENTINEL, m=SENTINEL)
    rec["probe"]["loss_mean"] = SENTINEL
    return rec


def test_2_closed_with_the_last_running_and_a_complete_one_after_the_deadline(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    running, late, early = "q2_muonw_975_s1", "q2_muon2_929_s1", "q2_muon1_95_s1"
    for name in w.contents:
        if name == running:
            _, f_run = w.measure(name, status="running", edit=sentinel_edit)
        elif name == early:
            _, f_early = w.measure(name, status="running", edit=sentinel_edit)
        elif name == late:
            _, f_late = w.measure(name, end=END_LATE, edit=sentinel_edit)
        else:
            w.measure(name)
    row = w.settle(now=LATE)
    assert row["outcome"] == "closed" and row["groups"][running]["measurements"][0]["state"] == "running"
    # the running job ends after the deadline: its ledger is complete now; the other's ledger says it ended before
    # the deadline, but it was running in the closed row (sec. 7): neither is listed
    w.edit_ledger(f_run, status="complete", end_time=END_LATE)
    w.edit_ledger(f_early, status="complete", end_time=END_OK)
    w.run()
    doc = w.doc()
    assert group(doc, running)["reason"] == f"{A.DEADLINE_TEXT}：a job is waiting or running"
    assert group(doc, early)["reason"] == f"{A.DEADLINE_TEXT}：a job is waiting or running"
    assert group(doc, late)["reason"] == A.DEADLINE_TEXT
    assert len(used(doc)) == 11
    for folder in (f_run, f_early, f_late):
        e = next(x for x in doc["measurements"] if x["folder"] == folder.name)
        assert e["late"] is True and e["marks"] == [A.LATE] and "points" not in e and "ledger" not in e
        assert e["job_id"] == json.loads(w.ledger_path(folder).read_text())["job_id"]
    assert str(SENTINEL).encode() not in outputs_bytes(w.out)
    for name in (running, early, late):
        assert all(r["estimate_tokens"] is None and r["reasons"] for r in doc["comparison2"] if r["group"] == name)
    # upload sends their config and mark only
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    (tmp_path / "wandb").mkdir()
    A.upload(str(w.anvil), str(w.out), AFTER, "", str(tmp_path / "wandb"))
    for folder in (f_run, f_early, f_late):
        run = next(r for r in fake.runs if r.kw["name"] == folder.name)
        assert run.logged == [] and run.kw["config"]["late"] is True and run.kw["config"]["marks"] == [A.LATE]
    assert str(SENTINEL) not in repr([r.logged for r in fake.runs]) + repr([r.kw for r in fake.runs])


def test_2_a_complete_measurement_at_the_deadline_is_used(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        w.measure(name, end=END_AT_DEADLINE if name == Q.ORDER[0] else END_OK)
    w.settle(now=LATE)
    w.run()
    assert used(w.doc()) == list(Q.ORDER)


def test_2_closed_not_submitted_not_localized_not_selected_and_the_rules(tmp_path, monkeypatch):
    after, unloc, unsel, rules = "q2_muon1_95_s1", "q2_muon1_975_s1", "q2_muon2_95_s1", "q2_muonw_929_s1"
    w = World(tmp_path, monkeypatch, selected=[n for n in Q.ORDER if n != unsel], measure=False, settle=False,
              localized={unloc})
    for name in w.contents:
        if name == rules:
            w.measure(name, submit=False)  # a measurement whose job is not in the submit record
        elif name not in (after, unloc):
            w.measure(name)
    row = w.settle(now=LATE)
    assert row["outcome"] == "closed"
    w.run()
    doc = w.doc()
    assert group(doc, after)["reason"] == f"{A.DEADLINE_TEXT}：not submitted: after the deadline"
    assert group(doc, unloc)["reason"] == f"{A.DEADLINE_TEXT}：not localized"
    assert group(doc, unsel)["reason"] == f"{A.NOT_SELECTED}：{Q.NO_RUN}"
    assert group(doc, rules)["reason"] == f"{A.RULES}rule 1: a measurement's job is not in the submit record"
    assert len(used(doc)) == 10


def test_2_gpu_hours_cap_in_a_settled_record(tmp_path, monkeypatch):
    cap = "q2_muon2_929_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name != cap:
            w.measure(name)
    w.sacct_rows.append("1|q2-check|COMPLETED|108000|gres/gpu=1\n")
    assert w.settle()["outcome"] == "settled"
    w.run()
    assert group(w.doc(), cap)["reason"] == A.CAP


def test_2_the_record_changed_after_the_row_or_a_folder_more(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.edit_ledger(w.folder(Q.ORDER[1]), end_time="2026-11-27T02:00:00-05:00")
    Q.new_points_dir(Q.places(w.delta)["points"], Q.ORDER[2])  # a folder the row does not list
    w.run()
    doc = w.doc()
    assert group(doc, Q.ORDER[1])["reason"] == A.MISMATCH and group(doc, Q.ORDER[2])["reason"] == A.MISMATCH
    assert len(used(doc)) == 12
    extra = next(e for e in doc["measurements"] if e["folder"] == f"{Q.ORDER[2]}_r1")
    assert extra["late"] is True and extra["marks"] == [A.UNKNOWN_END] and extra["role"] == A.UNUSED


def test_2_the_third_measurement_after_two_nan_stops_is_used_and_its_skipped_j_is_invalid(tmp_path, monkeypatch):
    name = "q2_muonh_975_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for n in w.contents:
        if n != name:
            w.measure(n)
    nan = dict(code="nan", j=3, detail="x")
    w.measure(name, status="stopped", stop=nan, js=[1, 2])
    w.measure(name, status="stopped", stop=nan, js=[1, 2])
    _, third = w.measure(name, skip=(3,))
    w.settle()
    w.run()
    doc = w.doc()
    g = group(doc, name)
    assert g["used"] and g["measurement"] == third.name == f"{name}_r2"
    e = next(x for x in doc["measurements"] if x["folder"] == third.name)
    p3 = next(p for p in e["points"] if p["j"] == 3)
    assert p3["skipped"] and p3["invalid"] and all(v["state"] == A.INVALID for part in p3["values"].values()
                                                   for v in part.values())
    assert p3["lr_mult"] == D.lr_mult(-(-K * 3 // 8), K, CF) == 1.0  # the ledger's cooldown_frac, the driver's rule
    lv = level(doc, name, "muonh_up")
    assert (lv["n"], lv["n_invalid"], lv["n_below_eta_min"], lv["n_null"]) == (6, 1, 1, 0)
    assert lv["value_seq"] == pytest.approx(50.0 * (1 + 2 + 4 + 5 + 6 + 7) / 6)
    before = [x for x in doc["measurements"] if x["group"] == name and x["folder"] != third.name]
    assert [x["reason"] for x in before] == [A.BEFORE_USED] * 2 and all(len(x["points"]) == 2 for x in before)


# ============================================================================= 3. the chain (and revision 1)

def ch_anvil_missing(w, name):
    (w.a_sel / f"{name}.json").unlink()


def ch_anvil_sha(w, name):
    (w.a_sel / f"{name}.json").write_text(json.dumps(dict(w.contents[name], extra=1), indent=1) + "\n")


def ch_choose_other(w, name):
    w.chosen[name] = (None, dict(run_id="another"), "x")


def ch_choose_none(w, name):
    w.chosen[name] = None


def ch_choose_raises(w, name):
    w.chosen[name] = OSError("x")


def rewrite_measured(w, name, fn):
    path = w.d_sel / f"{name}.json"
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data, indent=1) + "\n")


def ch_measured_missing(w, name):
    (w.d_sel / f"{name}.json").unlink()


def ch_no_localized(w, name):
    rewrite_measured(w, name, lambda d: d.pop("localized"))


def ch_from_sha(w, name):
    rewrite_measured(w, name, lambda d: d["localized"].update(from_sha256="0" * 64))


def ch_final_sha(w, name):
    rewrite_measured(w, name, lambda d: d["localized"].update(final_sha256="0" * 64))


def ch_run_id(w, name):
    rewrite_measured(w, name, lambda d: d.update(run_id="another"))


def ch_point_s(w, name):
    rewrite_measured(w, name, lambda d: d["points"][4].update(s=d["points"][4]["s"] + 1))


def ch_point_sha(w, name):
    rewrite_measured(w, name, lambda d: d["points"][6].update(sha256="0" * 64))


def ch_point_bytes(w, name):
    rewrite_measured(w, name, lambda d: d["points"][0].update(bytes=1))


def ch_final_chain(w, name):
    real = Q.final_chain

    def chain(group_name, content, select_dir):
        if group_name == name:
            raise Q.ToolError("the final file selects another run")
        return real(group_name, content, select_dir)
    w.mp.setattr(Q, "final_chain", chain)


def led_change(**fields):
    def change(w, name):
        w.edit_ledger(w.folder(name), **fields)
    return change


def ch_point_unreadable(w, name):
    (w.folder(name) / "j4.json").write_text("{")


def rec_change(which, **fields):
    def change(w, name):
        path = w.folder(name) / f"j{which}.json"
        rec = json.loads(path.read_text())
        for k, v in fields.items():
            if k == "save_sha256":
                rec["save"]["sha256"] = v
            else:
                rec[k] = v
        write_ledger(path, rec)
    return change


CHAINS = [
    (ch_anvil_missing, "Anvilの中身がない"), (ch_anvil_sha, "Anvilの中身が_final.jsonと合わない"),
    (ch_choose_other, "選び直したrunが中身のrunと違う"), (ch_choose_none, "選び直したrunが中身のrunと違う"),
    (ch_choose_raises, "選び直しができない"),
    (ch_measured_missing, "測ったクラスタの中身がない"), (ch_no_localized, "測ったクラスタの中身にlocalizedがない"),
    (ch_from_sha, "測ったクラスタの中身のlocalizedがAnvilの中身・_final.jsonと合わない"),
    (ch_final_sha, "測ったクラスタの中身のlocalizedがAnvilの中身・_final.jsonと合わない"),
    (ch_run_id, "測ったクラスタの中身のrunがAnvilの中身と違う"),
    (ch_point_s, "測ったクラスタの中身の8点がAnvilの中身と違う"),
    (ch_point_sha, "測ったクラスタの中身の8点がAnvilの中身と違う"),
    (ch_point_bytes, "測ったクラスタの中身の8点がAnvilの中身と違う"),
    (ch_final_chain, "測ったクラスタの中身の_final.jsonへの鎖が通らない（the final file selects another run）"),
    (led_change(select_sha256="0" * 64), "ledgerの中身のSHA-256が測ったクラスタの中身と違う"),
    (led_change(run_id="another"), "ledgerのrunがAnvilの中身と違う"),
    (led_change(reselect="done"), "ledgerの選び直しの記録が_final.jsonと合わない"),
    (led_change(final_sha256="0" * 64), "ledgerの選び直しの記録が_final.jsonと合わない"),
    (led_change(block=dict(sha256="0" * 64)), "ledgerの区画0のSHA-256がdriverの定数と違う"),
    (led_change(block0_sha256_constant=None), "ledgerの区画0のSHA-256がdriverの定数と違う"),
    (led_change(measure_halves=False), "ledgerのmeasure_halvesが真でない"),
    (led_change(tree_clean=False), "ledgerのtree_cleanが真でない"),
    (led_change(cluster="anvil"), "ledgerのクラスタがdeltaaiでない"),
    (led_change(driver_sha256="0" * 64), "ledgerのdriverのSHA-256がHEADのdriverと違う"),
    (ch_point_unreadable, "点の記録が読めない"),
    (rec_change(2, group="q2_muon2_95_s1"), "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う"),
    (rec_change(3, run_id="another"), "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う"),
    (rec_change(4, j=5), "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う"),
    (rec_change(5, s=1), "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う"),
    (rec_change(6, save_sha256="0" * 64), "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う"),
    (rec_change(7, job_id="1"), "点の記録のjob idがledgerと違う"),
    (rec_change(1, driver_sha256="0" * 64), "点の記録のdriver・commit・クラスタがledgerと違う"),
    (rec_change(2, commit="b" * 40), "点の記録のdriver・commit・クラスタがledgerと違う"),
    (rec_change(8, cluster="anvil"), "点の記録のdriver・commit・クラスタがledgerと違う"),
]


@pytest.mark.parametrize("change,why", CHAINS, ids=[f"{i}-{w[:12]}" for i, (_, w) in enumerate(CHAINS)])
def test_3_each_check_of_the_chain_drops_that_group_only(tmp_path, monkeypatch, change, why):
    name = "q2_muonh_929_s1"
    w = World(tmp_path, monkeypatch)
    w.mp = monkeypatch
    change(w, name)
    w.run()
    doc = w.doc()
    assert group(doc, name)["reason"] == f"{A.CHAIN}{why}"
    assert used(doc) == [n for n in Q.ORDER if n != name]
    e = next(x for x in doc["measurements"] if x["group"] == name)
    assert e["role"] == A.UNUSED and e["reason"] == f"{A.CHAIN}{why}"


def test_3_revision_1_the_skipped_points(tmp_path, monkeypatch):
    """Sec. 19: a skipped point needs no driver, commit or cluster (one it has must be the ledger's); the skipped js
    are exactly the ledger's skip_j; a non-skipped point's commit is the ledger's."""
    name = "q2_muon1_975_s1"

    def build(tmp, **third):
        w = World(tmp, monkeypatch, measure=False, settle=False)
        for n in w.contents:
            if n != name:
                w.measure(n)
        nan = dict(code="nan", j=6, detail="x")
        w.measure(name, status="stopped", stop=nan, js=range(1, 6))
        w.measure(name, status="stopped", stop=nan, js=range(1, 6))
        w.measure(name, skip=(6,), **third)
        w.settle()
        w.run()
        return group(w.doc(), name)
    assert build(tmp_path / "a")["used"] is True
    # the skipped point carries the ledger's commit: still used; another commit: not
    same = build(tmp_path / "b", edit=lambda j, r: dict(r, commit=H40, cluster="deltaai") if j == 6 else r)
    assert same["used"] is True
    other = build(tmp_path / "c", edit=lambda j, r: dict(r, commit="b" * 40) if j == 6 else r)
    assert other["reason"] == f"{A.CHAIN}飛ばした点の記録のdriver・commit・クラスタがledgerと違う"
    # skip_j [6] but the record of j6 measured (not skipped), or another j skipped
    assert build(tmp_path / "d", skip_records=())["reason"] == f"{A.CHAIN}飛ばした点のjがledgerのskip_jと違う"
    assert build(tmp_path / "e", skip_records=(6, 7))["reason"] == f"{A.CHAIN}飛ばした点のjがledgerのskip_jと違う"
    not_invalid = build(tmp_path / "f", edit=lambda j, r: dict(r, invalid=False) if j == 6 else r)
    assert not_invalid["reason"] == f"{A.CHAIN}飛ばした点の記録が無効でない"
    commit_other = build(tmp_path / "g", edit=lambda j, r: dict(r, commit="b" * 40) if j == 2 else r)
    assert commit_other["reason"] == f"{A.CHAIN}点の記録のdriver・commit・クラスタがledgerと違う"


def test_3_a_commit_that_differs_between_groups_marks_every_comparison(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name == "q2_muon2_95_s1":
            w.measure(name, edit=lambda j, r: dict(r, commit="b" * 40), led_edit=lambda d: d.update(commit="b" * 40))
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    assert used(doc) == list(Q.ORDER) and doc["marks"] == [A.COMMIT_MARK]
    assert all(A.COMMIT_MARK in r["marks"] for r in doc["comparison3"])
    assert all(r["marks"]["commit"] == A.COMMIT_MARK for r in doc["comparison2"])
    assert A.COMMIT_MARK in doc["main_judgment"]["notes"]
    assert all(e["marks"] == [A.COMMIT_MARK] for e in doc["measurements"])  # comparison 1
    import csv
    rows = list(csv.DictReader((w.out / "q2_points.csv").read_text().splitlines()))
    assert rows and all(r["marks"] == A.COMMIT_MARK for r in rows)


# ============================================================================= 4. the values of the points

def raw_record(j=1, lr=1.0, **parts):
    est = {part: estimates(100.0, 10.0, j) for part in A.PARTS}
    for part, fn in parts.items():
        fn(est[part])
    return dict(j=j, s=407 * j, lr_mult=lr, invalid=False, skipped=False, estimates=est, nonfinite_fields=[])


def test_4_the_place_of_each_forms_value():
    rec = raw_record(j=2)
    est = rec["estimates"]["whole"]
    est["muonh_up"]["b_seq"], est["s1"]["d0"]["b_s1_seq"], est["s1"]["di"]["b_s1_seq"] = 1.0, 2.0, 3.0
    for i, f in enumerate(("up", "lo", "d0t0", "dit0")):
        est["muonh"][f]["b_muonh_seq"] = 4.0 + i
    got = {f: A.form_state(rec, f, "whole") for f in A.FORMS}
    assert got == {"muonh_up": (A.VALUE, 1.0), "s1_d0": (A.VALUE, 2.0), "s1_di": (A.VALUE, 3.0),
                   "muonh.up": (A.VALUE, 4.0), "muonh.lo": (A.VALUE, 5.0), "muonh.d0t0": (A.VALUE, 6.0),
                   "muonh.dit0": (A.VALUE, 7.0)}
    p = A.point_of(rec, K, CF)
    assert p["nm"]["whole"]["muonh_up"] == (est["muonh_up"]["n"], est["muonh_up"]["m"])
    assert p["nm"]["whole"]["s1_d0"] == (est["s1"]["d0"]["n"], est["s1"]["d0"]["m"])
    assert A.point_entry(p)["values"]["first_half"]["s1_d0"] == dict(state=A.VALUE, seq=20.0, tokens=20.0 * 1024)


def test_4_invalid_null_and_the_halves():
    def written(rec):
        """As write_ledger writes it: non-finite numbers null and named in nonfinite_fields."""
        found = []
        from track3_ledger import finite_or_null
        out = finite_or_null({k: v for k, v in rec.items() if k != "nonfinite_fields"}, "", found)
        out["nonfinite_fields"] = found
        return out
    r = written(raw_record(whole=lambda e: e["muonh_up"].update(b_seq=math.inf)))
    assert A.form_state(r, "muonh_up", "whole") == (A.INVALID, None)
    assert A.form_state(r, "muonh_up", "first_half") == (A.INVALID, None)  # the whole is invalid
    assert A.form_state(r, "s1_d0", "whole")[0] == A.VALUE
    r = written(raw_record(first_half=lambda e: e["s1"]["d0"].update(b_s1_seq=math.nan)))
    assert A.form_state(r, "s1_d0", "first_half") == (A.INVALID, None)
    assert A.form_state(r, "s1_d0", "whole")[0] == A.VALUE and A.form_state(r, "s1_d0", "second_half")[0] == A.VALUE
    r = raw_record(second_half=lambda e: e.update(invalid=True))
    assert [A.form_state(r, f, "second_half")[0] for f in A.FORMS] == [A.INVALID] * 7
    assert A.form_state(r, "muonh_up", "whole")[0] == A.VALUE
    r = raw_record(whole=lambda e: e["s1"]["d0"].update(b_s1_seq=None))
    assert A.form_state(r, "s1_d0", "whole") == (A.NULL, None)
    r = dict(raw_record(), invalid=True)
    assert {A.form_state(r, f, p)[0] for f in A.FORMS for p in A.PARTS} == {A.INVALID}
    skipped = dict(j=3, s=1219, invalid=True, skipped=True, nonfinite_fields=[])
    p = A.point_of(skipped, K, CF)
    assert {v[0] for part in p["values"].values() for v in part.values()} == {A.INVALID}
    assert p["lr_mult"] == D.lr_mult(1219, K, CF) and p["progress"] == 1219 / K
    assert A.point_of(dict(skipped, s=3250), K, CF)["lr_mult"] == 0.0


def test_4_g0_is_the_shared_level_mean_of_the_same_points(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name == "q2_muonh_95_s1":
            def edit(j, r):
                if j == 2:
                    r["invalid"] = True
                if j == 4:
                    r["estimates"]["whole"]["muonh_up"]["b_seq"] = None
                return r
            w.measure(name, edit=edit)
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    recs = [json.loads((w.folder("q2_muonh_95_s1") / f"j{j}.json").read_text()) for j in range(1, 9)]
    direct = P.level_mean([{"lr_mult": r["lr_mult"], "status": "invalid" if r["invalid"] else "ok",
                            "estimates": {"muonh": {"up": {
                                "b_muonh_seq": r["estimates"]["whole"]["muonh_up"]["b_seq"]}}}} for r in recs], "up")
    lv = level(doc, "q2_muonh_95_s1", "muonh_up")
    assert (lv["value_seq"], lv["n"], lv["n_below_eta_min"], lv["n_invalid"], lv["n_null"]) == (
        direct["mean"], direct["n"], direct["n_below_eta_min"], direct["n_invalid"], direct["n_null"]) == (
        100.0 * (1 + 3 + 5 + 6 + 7) / 5, 5, 1, 1, 1)
    assert lv["value_tokens"] == lv["value_seq"] * 1024


# ============================================================================= 5. the aggregations

def pt(j, b, lr=1.0, n=None, m=None, state=A.VALUE, half=None, half_state=A.VALUE):
    v = (state, b if state == A.VALUE else None)
    h = (half_state, half if half_state == A.VALUE else None) if half is not None or half_state != A.VALUE else v
    return dict(j=j, lr_mult=lr, values={"whole": {"s1_d0": v}, "first_half": {"s1_d0": h},
                                         "second_half": {"s1_d0": v}},
                nm={"whole": {"s1_d0": (n, m)}})


def test_5_g1_to_g4_and_the_largest_share_by_hand():
    pts = [pt(1, 2.0, n=4.0, m=2.0), pt(2, 4.0, n=12.0, m=3.0), pt(3, 6.0, n=6.0, m=1.0), pt(4, 8.0, n=40.0, m=5.0),
           pt(5, 100.0, lr=0.05, n=100.0, m=1.0), pt(6, 7.0, state=A.INVALID), pt(7, 9.0, state=A.NULL)]
    B = 512.0
    g = {agg: A.group_level(pts, "s1_d0", agg, B) for agg in A.GROUP_AGGS}
    assert g["G0"]["value_seq"] == 5.0 and g["G0"]["js"] == [1, 2, 3, 4]
    assert (g["G0"]["n_below_eta_min"], g["G0"]["n_invalid"], g["G0"]["n_null"]) == (1, 1, 1)
    assert g["G1"]["value_seq"] == (2 + 4 + 6 + 8 + 100) / 5 and g["G1"]["js"] == [1, 2, 3, 4, 5]
    assert (g["G1"]["n_below_eta_min"], g["G1"]["n_invalid"], g["G1"]["n_null"]) == (None, 1, 1)
    w = [1 / (1 + b / B) for b in (2.0, 4.0, 6.0, 8.0)]
    assert g["G2"]["value_seq"] == pytest.approx((w[0] * 2 + w[1] * 4 + w[2] * 6 + w[3] * 8) / sum(w), rel=1e-15)
    assert g["G3"]["value_seq"] == (4 + 12 + 6 + 40) / (2 + 3 + 1 + 5)
    assert g["G4"]["value_seq"] == 5.0  # even: the mean of the middle two (4 and 6)
    assert g["G0"]["max_share"] == 8.0 / 20.0
    assert A.group_level(pts[:3], "s1_d0", "G4", B)["value_seq"] is None  # odd, but fewer than 4
    assert A.group_level(pts[:4] + [pt(8, 5.0)], "s1_d0", "G4", B)["value_seq"] == 5.0


def test_5_ratios_common_js_mean_at_most_0_and_g5():
    x = [pt(j, 2.0 * j, n=2.0 * j, m=1.0) for j in range(1, 7)]
    base = [pt(j, float(j), n=float(j), m=1.0) for j in range(1, 7)]
    for agg in A.AGGS:
        got = A.ratio(agg, x, base, "s1_d0", 512.0, 512.0)
        assert got["common"] == [1, 2, 3, 4, 5, 6] and got["reason"] is None
        if agg != "G2":
            assert got["value"] == pytest.approx(2.0, rel=1e-15), agg
    # G0 by level_mean over the common js only
    x2 = x[:3] + [pt(4, 2.0 * 4, state=A.INVALID)] + x[4:]
    got = A.ratio("G0", x2, base, "s1_d0", 512.0, 512.0)
    assert got["common"] == [1, 2, 3, 5, 6] and got["value"] == pytest.approx(
        P.level_mean([{"lr_mult": 1.0, "status": "ok", "estimates": {"muonh": {"up": {"b_muonh_seq": 2.0 * j}}}}
                      for j in (1, 2, 3, 5, 6)], "up")["mean"] / ((1 + 2 + 3 + 5 + 6) / 5))
    # a j one group has and the other does not is left out of both means
    base6 = base[:5] + [pt(6, 6.0, n=6.0, m=1.0, state=A.INVALID)]
    for agg in ("G0", "G1", "G3", "G4", "G5"):
        assert A.ratio(agg, x, base6, "s1_d0", 512.0, 512.0) == dict(value=pytest.approx(2.0, rel=1e-15), reason=None,
                                                                      common=[1, 2, 3, 4, 5]), agg
        assert A.ratio(agg, base6, x, "s1_d0", 512.0, 512.0)["value"] == pytest.approx(0.5, rel=1e-15), agg
    # fewer than 4 common js
    few = A.ratio("G0", x[:3] + [pt(j, 1.0, lr=0.0) for j in (4, 5, 6)], base, "s1_d0", 512.0, 512.0)
    assert few == dict(value=None, reason=A.FEW_COMMON, common=[1, 2, 3])
    # G1 keeps the points below the LR rule
    assert A.ratio("G1", x[:3] + [pt(j, 1.0, lr=0.0) for j in (4, 5, 6)], base, "s1_d0", 512.0, 512.0)["common"] == [
        1, 2, 3, 4, 5, 6]
    # a mean at most 0
    zero = [pt(j, 0.0, n=0.0, m=1.0) for j in range(1, 7)]
    for agg in ("G0", "G1", "G2", "G3", "G4"):
        assert A.ratio(agg, zero, base, "s1_d0", 512.0, 512.0)["reason"] == A.NONPOS, agg
        assert A.ratio(agg, base, zero, "s1_d0", 512.0, 512.0)["reason"] == A.NONPOS, agg
    # G5: a ratio at most 0 at one j, or a base of 0
    one_zero = [pt(1, 0.0)] + x[1:]
    assert A.ratio("G5", one_zero, base, "s1_d0", 512.0, 512.0)["reason"] == A.NONPOS_RATIO
    assert A.ratio("G0", one_zero, base, "s1_d0", 512.0, 512.0)["value"] > 0
    assert A.ratio("G5", x, [pt(1, 0.0)] + base[1:], "s1_d0", 512.0, 512.0)["reason"] == A.UNDEF_RATIO
    # G5 by hand
    y = [pt(j, b) for j, b in zip(range(1, 5), (1.0, 4.0, 2.0, 8.0))]
    one = [pt(j, 1.0) for j in range(1, 5)]
    assert A.ratio("G5", y, one, "s1_d0", 512.0, 512.0)["value"] == pytest.approx((1 * 4 * 2 * 8) ** 0.25)
    # G3 without n or m at a point
    assert A.ratio("G3", [pt(j, 1.0) for j in range(1, 5)], one, "s1_d0", 512.0, 512.0)["reason"] == A.NO_NM


# ============================================================================= 6. the note of the first half

def test_6_the_note_of_the_first_half():
    def pts(ratio):
        return [pt(j, 10.0, half=10.0 * ratio) for j in range(1, 6)]
    assert A.half_note(pts(1.11), "s1_d0")["note"] == A.HALF_NOTE
    assert A.half_note(pts(0.89), "s1_d0")["note"] == A.HALF_NOTE
    assert A.half_note(pts(1.09), "s1_d0")["note"] is None
    assert A.half_note(pts(0.91), "s1_d0")["note"] is None
    # a point whose first half is invalid is left out; the LR rule is not used
    mixed = pts(1.0) + [pt(6, 10.0, half_state=A.INVALID), pt(7, 10.0, lr=0.0, half=10.0)]
    got = A.half_note(mixed, "s1_d0")
    assert got["first_half"] == dict(median=1.0, n=6) and got["note"] is None
    assert A.half_note([pt(1, 10.0, state=A.NULL)], "s1_d0")["note"] == A.NA
    assert A.half_note([], "s1_d0")["first_half"] == dict(median=None, n=0)


def test_6_the_note_in_the_levels(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name == "q2_muon2_975_s1":
            def edit(j, r):
                r["estimates"]["first_half"]["s1"]["d0"]["b_s1_seq"] *= 1.2
                return r
            w.measure(name, edit=edit)
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    lv = level(doc, "q2_muon2_975_s1", "s1_d0")
    assert lv["half_note"] == A.HALF_NOTE and lv["first_half_median"] == pytest.approx(1.2)
    assert level(doc, "q2_muon2_95_s1", "s1_d0")["half_note"] is None
    assert lv["second_half_median"] == 1.0 and lv["second_half_n"] == 8


# ============================================================================= 7. comparison 2

def test_7_comparison_2(tmp_path, monkeypatch):
    q = q2_input()
    cond_of(q, "muonw", "95")["b_hat"] = dict(value=A.NA, reason="muonw_95_524288 未同定")
    cond_of(q, "muonw", "975")["b_hat"].update(value=A.OUT, tokens=A.OUT, reason="R14の点推定が(1/4, 1)の外")
    cond_of(q, "muon1", "929")["cbs"]["pair_tokens"] = None
    # B-hat tokens 40,960: the estimate of 409,600 tokens is exactly 10 times it
    cond_of(q, "muon2", "95")["b_hat"].update(value=0.078125, tokens=0.078125 * X1, interval=[0.05, "+inf"])
    w = World(tmp_path, monkeypatch, q2=q, measure=False, settle=False,
              scale={("q2_muon2_95_s1", "s1"): 100.0, ("q2_muon1_95_s1", "s1"): 0.0})
    for name in w.contents:
        if name == "q2_muon2_975_s1":
            w.measure(name, edit=lambda j, r: dict(r, invalid=True) if j <= 5 else r)
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    r = c2(doc, "muonh", "95", "muonh_up")
    assert r["estimate_tokens"] == 400.0 * 1024 and r["b_hat_tokens"] == 2 * X1
    assert r["ratio"] == 400.0 * 1024 / (2 * X1) and r["verdict"] == A.ORDER_OK
    assert r["b_hat_interval_tokens"] == [1.5 * X1, 2.6 * X1]
    assert r["pair"]["over_pair"] == [409600 / 524288, 409600 / 262144]
    assert r["pair"]["over_geometric"] == 409600 / (math.sqrt(2) * 262144) and r["pair"]["status"] == "決まる"
    assert c2(doc, "muonh", "95", "s1_d0")["verdict"] == A.ORDER_NG
    assert c2(doc, "muonw", "95", "s1_d0")["verdict"] is None and c2(doc, "muonw", "95", "s1_d0")["reasons"] == [
        "B̂が出ない：muonw_95_524288 未同定"]
    assert c2(doc, "muonw", "975", "s1_d0")["reasons"] == ["B̂が範囲の外：R14の点推定が(1/4, 1)の外"]
    assert c2(doc, "muon1", "929", "s1_d0")["pair"]["text"] == A.NO_PAIR
    edge = c2(doc, "muon2", "95", "s1_d0")
    assert edge["ratio"] == 10.0 and edge["verdict"] == A.ORDER_OK and edge["b_hat_interval_tokens"][1] == "+inf"
    few = c2(doc, "muon2", "975", "s1_d0")
    assert few["verdict"] is None and few["reasons"] == [A.FEW]
    assert c2(doc, "muon1", "95", "s1_d0")["reasons"] == [A.NONPOS]
    base = c2(doc, "muonh", "975", "muonh_up")["base_common"]
    assert base == dict(value_tokens=50.0 * 4 * 1024, reason=None, common=[1, 2, 3, 4, 5, 6, 7])
    assert c2(doc, "muonw", "929", "s1_d0")["marks"]["points"] == cond_of(q, "muonw", "929")["points"]
    assert '"+inf"' in (w.out / A.OUT_FILES[0]).read_text()


def test_7_outside_one_tenth_is_not_of_the_same_order(tmp_path, monkeypatch):
    q = q2_input()
    cond_of(q, "muonh", "929")["b_hat"].update(value=0.078125 * 101, tokens=0.078125 * 101 * X1)
    w = World(tmp_path, monkeypatch, q2=q, scale={("q2_muonh_929_s1", "s1"): 100.0})
    w.run()
    r = c2(w.doc(), "muonh", "929", "s1_d0")
    assert r["ratio"] == pytest.approx(10 / 101) and r["ratio"] < 0.1 and r["verdict"] == A.ORDER_NG


# ============================================================================= 8. comparison 3

def meas_(value, iv, **kw):
    return measured(value, iv, **kw)


@pytest.mark.parametrize("rho,meas,direction", [
    (0.5, meas_(0.45, [0.4, 1.2]), A.UNDETERMINED),
    (0.5, meas_(0.45, None), A.NO_INTERVAL),
    (0.5, {k: v for k, v in meas_(0.45, None).items() if k != "includes_1"}, A.NO_INTERVAL),
    (1.0, meas_(0.45, [0.4, 0.5]), A.NO_DIRECTION),
    (1.0, meas_(1.45, [1.2, 1.7]), A.NO_DIRECTION),
    (1.01, meas_(1.45, [1.2, "+inf"]), A.AGREE),
    (0.99, meas_(0.45, [0.3, 0.5]), A.AGREE),
    (0.99, meas_(1.45, [1.2, 1.7]), A.OPPOSITE),
    (1.5, meas_(0.45, [0.3, 0.5]), A.OPPOSITE),
])
def test_8_the_direction(rho, meas, direction):
    got = A.judge(rho, None, meas, False)
    assert got["judged"] and got["direction"] == direction


@pytest.mark.parametrize("rho,mag", [(2.0, A.WITHIN), (0.5, A.WITHIN), (2.0000001, A.BEYOND), (0.4999999, A.BEYOND),
                                     (1.0, A.WITHIN)])
def test_8_the_factor_and_its_bounds(rho, mag):
    got = A.judge(rho, None, meas_(1.0, [0.5, 1.5]), False)
    assert got["factor"] == rho and got["magnification"] == mag


def test_8_no_judgment():
    na = A.judge(0.5, None, dict(value=A.NA, reason="βの側（0.975）：x"), False)
    assert not na["judged"] and na["reasons"] == ["実測が出ない：βの側（0.975）：x"] and na["direction"] is None
    out = A.judge(0.5, None, dict(value=A.OUT, reason="y", interval=[0.1, 0.2], includes_1=False), False)
    assert out["reasons"] == ["実測が範囲の外：y"]
    assert A.judge(None, A.FEW_COMMON, meas_(0.45, [0.4, 0.5]), False)["reasons"] == [A.FEW_COMMON]
    assert A.judge(0.5, None, meas_(0.45, [0.4, 0.5]), True)["reasons"] == [A.MIXED]


def test_8_kappa():
    assert round(A.kappa_ratio("929"), 4) == 1.5193 and round(A.kappa_ratio("975"), 4) == 0.4566
    b = 0.929
    assert A.kappa(b) == (1 - b * b) ** 2 + (1 - b) * b ** 4 / (1 + b)


def test_8_comparison_3_default_world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run()
    doc = w.doc()
    rows = doc["comparison3"]
    assert len(rows) == 2 * (3 + 2 + 2 + 2) * 2
    r = c3(doc, "muonh", "975", "muonh_up")
    assert r["rho_est"] == pytest.approx(0.5) and r["common"] == [1, 2, 3, 4, 5, 6, 7]
    assert r["judgment"]["direction"] == A.AGREE and r["judgment"]["magnification"] == A.WITHIN
    assert r["judgment"]["factor"] == pytest.approx(0.5 / 0.45) and r["measured_interval"] == [0.40, 0.52]
    assert r["marks"] == [] and set(r["by_aggregation"]) == {"G1", "G2", "G3", "G4", "G5"}
    k = c3(doc, "muon1", "929", "kappa", "b_c_ratio")
    assert k["rho_est"] == A.kappa_ratio("929") and k["by_aggregation"] is None
    assert k["marks_14_8"]["condition"]["marks"] == ["4×のLRがβから移した値"]
    assert k["marks_14_8"]["base_condition"]["points"]["muon1_95_2097152"]["marks"] == ["mark of muon1 95"]
    assert k["marks_14_8"]["measured"] == dict(failed_mark=False, undefined_counted_as_1=0)
    s1 = c3(doc, "muonw", "929", "s1_d0")
    assert s1["rho_est"] == pytest.approx(12.0 / 10.0) and s1["judgment"]["direction"] == A.AGREE


def test_8_the_measured_not_given_or_out_of_range_and_kappa_without_groups(tmp_path, monkeypatch):
    q = q2_input()
    cond_of(q, "muonh", "929")["rho_meas"] = dict(value=A.NA, reason="βの側（0.929）：x")
    cond_of(q, "muonw", "975")["rho_meas"] = dict(value=A.OUT, reason="z", interval=[0.1, 0.3], includes_1=False,
                                                  mark="点推定が区間の外")
    w = World(tmp_path, monkeypatch, q2=q, selected=[n for n in Q.ORDER if n != "q2_muon2_95_s1"],
              measure=True, settle=True)
    w.run()
    doc = w.doc()
    assert c3(doc, "muonh", "929", "muonh_up")["judgment"]["reasons"] == ["実測が出ない：βの側（0.929）：x"]
    r = c3(doc, "muonw", "975", "s1_d0")
    assert r["judgment"]["reasons"] == ["実測が範囲の外：z"] and r["marks_14_8"]["measured"]["mark"] == "点推定が区間の外"
    gone = c3(doc, "muon2", "975", "s1_d0")
    assert not gone["judgment"]["judged"] and gone["rho_est"] is None
    assert gone["judgment"]["reasons"] == [f"出ない（q2_muon2_95_s1を使わない：{A.NOT_SELECTED}：{Q.NO_RUN}）"]
    k = c3(doc, "muon2", "975", "kappa")
    assert k["judgment"]["judged"] and k["rho_est"] == A.kappa_ratio("975")


def test_8_clusters_mixed():
    g = A.Groups.__new__(A.Groups)
    pts = [pt(j, 10.0) for j in range(1, 6)]
    g.points = {"q2_muonw_95_s1": pts, "q2_muonw_975_s1": pts}
    g.r = {n: dict(cluster="deltaai", reason=None, _content=dict(batch_tokens=X1)) for n in Q.ORDER}
    g.r["q2_muonw_975_s1"]["cluster"] = "anvil"
    g.commit_mark = None
    conds = {(c["method"], c["beta"]): c for c in q2_input()["conditions"]}
    rows = A.comparison3(g, conds, None)
    r = A.find(rows, "muonw", "975", "s1_d0", "rho_meas")
    assert r["rho_est"] == 1.0 and r["judgment"]["reasons"] == [A.MIXED]
    assert A.find(rows, "muonw", "975", "kappa", "rho_meas")["judgment"]["judged"]


def test_8_robustness(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name == "q2_muonh_975_s1":  # j8 (LR 0): only G1 takes it, and turns rho_est above 1
            def edit(j, r):
                if j == 8:
                    r["estimates"]["whole"]["muonh_up"]["b_seq"] = 1e6
                return r
            w.measure(name, edit=edit)
        elif name == "q2_muonh_929_s1":  # no n at one point: G3 not given
            def edit(j, r):
                if j == 2:
                    r["estimates"]["whole"]["s1"]["d0"]["n"] = None
                return r
            w.measure(name, edit=edit)
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    r = c3(doc, "muonh", "975", "muonh_up")
    assert r["judgment"]["direction"] == A.AGREE and r["by_aggregation"]["G1"]["judgment"]["direction"] == A.OPPOSITE
    assert A.NOT_ROBUST in r["marks"]
    s = c3(doc, "muonh", "929", "s1_d0")
    assert s["judgment"]["judged"] and s["by_aggregation"]["G3"]["reason"] == A.NO_NM
    assert not s["by_aggregation"]["G3"]["judgment"]["judged"] and A.NOT_ROBUST in s["marks"]
    assert A.NOT_ROBUST not in c3(doc, "muonw", "975", "s1_d0")["marks"]
    assert A.NOT_ROBUST in doc["main_judgment"]["notes"]


def test_8_sigma_hat(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run()
    doc = w.doc()
    assert all(r["sigma_hat"] is None and A.SIGMA_CHANGES not in r["marks"] for r in doc["comparison3"])
    t = sigma_table()
    sig_row = next(r for r in t["r14"] if (r["method"], r["beta"]) == ("muonh", "975"))
    sig_row["rho_meas"] = measured(0.45, [0.3, 1.2])  # the interval holds 1 at sigma-hat
    w2 = World(tmp_path / "b", monkeypatch, res=result(sigma=t))
    w2.run()
    doc = w2.doc()
    r = c3(doc, "muonh", "975", "muonh_up")
    assert A.SIGMA_CHANGES in r["marks"] and r["sigma_hat"]["judgment"]["direction"] == A.UNDETERMINED
    assert r["judgment"]["direction"] == A.AGREE  # the main table stays at sigma 0.0013
    k = c3(doc, "muonh", "975", "kappa")
    assert A.SIGMA_CHANGES in k["marks"]
    assert A.SIGMA_CHANGES not in c3(doc, "muonh", "929", "muonh_up")["marks"]
    assert c3(doc, "muonh", "929", "muonh_up")["sigma_hat"]["judgment"]["direction"] == A.AGREE
    assert doc["main_judgment"]["notes"] == [A.SIGMA_CHANGES] and doc["main_judgment"]["text"].startswith(
        A.MAIN_DIRECTION)
    # a row the sigma-hat table does not have (the gate makes it have all 12)
    g = A.Groups.__new__(A.Groups)
    g.points, g.r, g.commit_mark = {}, {n: dict(cluster=None, reason="x") for n in Q.ORDER}, None
    conds = {(c["method"], c["beta"]): c for c in q2_input()["conditions"]}
    rows = A.comparison3(g, conds, {})
    assert all(A.SIGMA_NO_ROW in r["marks"] for r in rows)


# ============================================================================= 9. the main judgment

def main_world(tmp_path, monkeypatch, **meas):
    q = q2_input()
    for b, m in meas.items():
        cond_of(q, "muonh", b)["rho_meas"] = m
    w = World(tmp_path, monkeypatch, q2=q)
    w.run()
    return w.doc()["main_judgment"]


def test_9_the_main_judgment(tmp_path, monkeypatch):
    mj = main_world(tmp_path / "a", monkeypatch)
    assert mj["text"] == f"{A.MAIN_DIRECTION}。{A.MAIN_FACTOR}" and mj["notes"] == []
    mj = main_world(tmp_path / "b", monkeypatch, **{"929": measured(0.7, [1.45, 1.8])})
    assert mj["text"] == A.MAIN_DIRECTION and mj["rows"]["0.929"]["magnification"] == A.BEYOND
    mj = main_world(tmp_path / "c", monkeypatch, **{"975": measured(0.45, [1.1, 1.3])})
    assert mj["counts"] == dict(direction={A.AGREE: 1, A.OPPOSITE: 1}, magnification={A.WITHIN: 2})
    assert mj["text"] == (f"向き：β0.975 {A.OPPOSITE}、β0.929 {A.AGREE}（{A.AGREE} 1、{A.OPPOSITE} 1）。倍率："
                          f"β0.975 {A.WITHIN}、β0.929 {A.WITHIN}（{A.WITHIN} 2）")
    mj = main_world(tmp_path / "d", monkeypatch, **{"929": dict(value=A.OUT, reason="w"),
                                                    "975": measured(0.45, [0.4, 1.2])})
    assert mj["text"] == A.NA and mj["rows"]["0.929"]["reasons"] == ["実測が範囲の外：w"]
    assert mj["rows"]["0.975"]["judged"] and mj["rows"]["0.975"]["direction"] == A.UNDETERMINED


def test_9_not_given_when_a_group_is_not_used(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, selected=[n for n in Q.ORDER if n != "q2_muonh_929_s1"])
    w.run()
    mj = w.doc()["main_judgment"]
    assert mj["text"] == A.NA and mj["rows"]["0.975"]["judged"]
    assert mj["rows"]["0.929"]["reasons"] == [f"出ない（q2_muonh_929_s1を使わない：{A.NOT_SELECTED}：{Q.NO_RUN}）"]


# ============================================================================= 10. B_MuonH against S1

def s1_world(tmp_path, monkeypatch, scale=None, **meas):
    q = q2_input()
    for b, m in meas.items():
        cond_of(q, "muonh", b)["rho_meas"] = m
    w = World(tmp_path, monkeypatch, q2=q, scale=scale)
    w.run()
    return w.doc()["s1_comparison"]


def test_10_written_only_when_every_condition_holds(tmp_path, monkeypatch):
    s = s1_world(tmp_path / "a", monkeypatch)
    assert s["written"] and s["text"] == A.BETTER["muonh_up"]
    lv = {x["beta"]: x for x in s["levels"]}
    assert lv["975"]["abs_log2"]["muonh_up"] == pytest.approx(abs(math.log2(0.5 / 0.45)))
    assert lv["975"]["geometric_mean"] == pytest.approx(math.sqrt(0.5 * 0.6))
    # S1 the smaller at one level
    s = s1_world(tmp_path / "b", monkeypatch, scale={("q2_muonh_929_s1", "s1"): 16.0})
    assert s["written"] and s["text"] is None and {x["smaller"] for x in s["levels"]} == {"muonh_up", "s1_d0"}
    # the smaller one's direction not "agree" at one level
    s = s1_world(tmp_path / "c", monkeypatch, **{"975": measured(0.45, [1.1, 1.3])})
    assert s["text"] is None and s["levels"][0]["smaller"] == "muonh_up"
    # the interval holds the geometric mean at one level
    s = s1_world(tmp_path / "d", monkeypatch, **{"975": measured(0.45, [0.40, 0.56])})
    assert s["text"] is None and s["levels"][0]["interval_has_geometric_mean"] is True
    # rho_meas not given at one level: not written
    s = s1_world(tmp_path / "e", monkeypatch, **{"929": dict(value=A.NA, reason="x")})
    assert s == dict(written=False, text=None, reason=[f"β0.929：ρ_measが{A.NA}"], levels=None)


# ============================================================================= 11. the seeds

def test_11_the_seeds_range_without_a_seed_not_given(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, selected=[n for n in Q.ORDER if n != "q2_muonh_95_s2"])
    w.run()
    sd = w.doc()["seeds"]["muonh_up"]
    assert sd["seeds"]["q2_muonh_95_s1"] == dict(value_tokens=400.0 * 1024, reason=None)
    assert sd["seeds"]["q2_muonh_95_s2"]["value_tokens"] is None
    assert sd["seeds"]["q2_muonh_95_s3"]["value_tokens"] == pytest.approx(480.0 * 1024)
    assert sd["range_tokens"] == [400.0 * 1024, pytest.approx(480.0 * 1024)]


# ============================================================================= 12, 13. the outputs and the screen

def test_12_the_six_files_twice_the_same_bytes_and_the_manifest(tmp_path, monkeypatch):
    q = q2_input()
    cond_of(q, "muonh", "929")["b_hat"]["interval"] = [1.5, "+inf"]
    w = World(tmp_path, monkeypatch, q2=q)
    w.measure_check("muonh")
    lines = w.run()
    second = tmp_path / "out2"
    assert w.run(out_dir=str(second))[:-6] == lines[:-6]
    for n in A.OUT_FILES:
        assert (w.out / n).read_bytes() == (second / n).read_bytes(), n
    man = json.loads((w.out / "manifest.json").read_text())
    assert man["outputs"] == {n: hashlib.sha256((w.out / n).read_bytes()).hexdigest() for n in A.OUT_FILES[:5]}
    assert man["head"] == git(w.repo, "rev-parse", "HEAD").stdout.strip()
    whats = {x["what"] for x in man["inputs"]}
    assert whats >= {"14-8 t12s33_q2_input.json", "14-8 t12s33_result.json", "Anvil _final.json",
                     "measured _final.json", "submit_log.jsonl", "Anvil content", "measured content",
                     "measurement ledger", "point record", "HEAD's driver", "check content"}
    driver = next(x for x in man["inputs"] if x["what"] == "HEAD's driver")
    assert driver["sha256"] == DRIVER_SHA
    assert len([x for x in man["inputs"] if x["what"] == "point record"]) == 14 * 8 + 1

    def no_constant(x):
        raise AssertionError(x)
    for n in ("q2_aggregate.json", "manifest.json"):
        json.loads((w.out / n).read_text(), parse_constant=no_constant)
    text = (w.out / "q2_aggregate.json").read_text()
    assert '"+inf"' in text and "NaN" not in text and "Infinity" not in text
    for n in A.OUT_FILES:
        assert str(w.out) not in (w.out / n).read_text()
    pts = (w.out / "q2_points.csv").read_text().splitlines()
    assert pts[0].split(",") == list(A.POINT_COLS) and len(pts) == 1 + (14 * 8 + 1) * 3 * 7
    assert (w.out / "q2_levels.csv").read_text().splitlines()[0].split(",") == list(A.LEVEL_COLS)
    assert (w.out / "q2_comparisons.csv").read_text().splitlines()[0].split(",") == list(A.COMP_COLS)
    chk = next(e for e in w.doc()["measurements"] if e["group"] == "q2chk_muonh")
    assert chk["role"] == A.CHECK and chk["marks"] == [A.CHECK_MARK] and chk["points"][0]["j"] == 1
    with pytest.raises(Q.Refused, match="not an empty directory"):
        w.run()


def test_13_the_screen_after_writing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, selected=[n for n in Q.ORDER if n != "q2_muon1_975_s1"])
    lines = w.run()
    doc = w.doc()
    sha = {n: hashlib.sha256(b).hexdigest() for n, b in (
        (A.Q2_INPUT, (w.t12s33 / A.Q2_INPUT).read_bytes()), (A.RESULT, (w.t12s33 / A.RESULT).read_bytes()),
        ("final", (w.a_sel / Q.FINAL_NAME).read_bytes()), ("log", Q.submit_log_path(w.delta).read_bytes()))}
    assert lines[:5] == [f"aggregate: input {A.Q2_INPUT} {sha[A.Q2_INPUT]}",
                         f"aggregate: input {A.RESULT} {sha[A.RESULT]}",
                         f"aggregate: input Anvil _final.json {sha['final']}",
                         f"aggregate: input submit_log.jsonl {sha['log']}",
                         "aggregate: the submit record is settled; the sigma-hat table none"]
    assert lines[5] == f"aggregate: not used: q2_muon1_975_s1: {A.NOT_SELECTED}：{Q.NO_RUN}"
    c3_lines = [x for x in lines if x.startswith("aggregate: comparison 3: ")]
    assert len(c3_lines) == 18
    assert "aggregate: comparison 3: muonh β0.975 muonh_up ρ_est 0.5 ρ_meas 0.45 向きが合う、2倍以内で合う marks no" \
        in c3_lines
    assert any(x.startswith("aggregate: comparison 3: muon1 β0.975 s1_d0 ρ_est 出ない") and "判定なし" in x
               for x in c3_lines)
    assert lines[-7] == f"aggregate: main judgment: {doc['main_judgment']['text']}"
    assert [x.split()[2] for x in lines[-6:]] == list(A.OUT_FILES)
    assert (w.out / "q2_summary.txt").read_text() == "\n".join(lines[:-6]) + "\n"
    assert len(lines) <= 32


# ============================================================================= 14. upload

class FakeRun:
    def __init__(self, kw):
        self.kw, self.logged, self.summary, self.artifacts, self.finished = kw, [], {}, [], False

    def log(self, data, step=None):
        self.logged.append((step, data))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        self.finished = True


class FakeWandb(types.ModuleType):
    def __init__(self, existing=()):
        super().__init__("wandb")
        self.runs, self.existing = [], set(existing)

        class Table:
            def __init__(self, columns, data):
                self.columns, self.data = columns, data

        class Artifact:
            def __init__(self, name, type):
                self.name, self.type, self.files = name, type, []

            def add_file(self, path, name=None):
                self.files.append((path, name))
        self.Table, self.Artifact = Table, Artifact

    def init(self, **kw):
        if kw.get("id") in self.existing:
            raise RuntimeError("a run with this id exists")
        run = FakeRun(kw)
        self.runs.append(run)
        return run


def uploaded(tmp_path, monkeypatch, w, existing=()):
    fake = FakeWandb(existing)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    wd = tmp_path / "wandb"
    wd.mkdir(exist_ok=True)
    return fake, A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))


def test_14_upload_runs_ids_and_marks(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, selected=[n for n in Q.ORDER if n != "q2_muonw_95_s1"], measure=False,
              settle=False)
    for name in w.contents:
        if name == "q2_muonh_95_s2":  # used, muonh_up null in the whole at every point
            w.measure(name, edit=lambda j, r: (r["estimates"]["whole"]["muonh_up"].update(b_seq=None), r)[1])
        elif name == "q2_muon1_929_s1":  # two complete measurements: rule 2, not used
            w.measure(name)
            w.measure(name)
        else:
            w.measure(name)
    w.measure_check("muonw")
    w.settle()
    w.run()
    short = hashlib.sha256((w.out / "q2_aggregate.json").read_bytes()).hexdigest()[:8]
    fake, lines = uploaded(tmp_path, monkeypatch, w)
    names = [r.kw["name"] for r in fake.runs]
    doc = w.doc()
    assert names == [e["folder"] for e in doc["measurements"]] + [f"q2-aggregate-{short}"]
    for r in fake.runs:
        assert r.kw["resume"] == "never" and r.kw["project"] == A.WANDB_PROJECT and r.kw["entity"] == A.WANDB_ENTITY
        assert r.finished and r.kw["dir"] == str(tmp_path / "wandb")
        assert r.kw["id"] == (r.kw["name"] if r.kw["name"].startswith("q2-aggregate-") else f"{r.kw['name']}-{short}")
    # a measurement not used: its reason; the check group: its mark
    rule2 = f"{A.RULES}rule 2: a measurement before the last did not stop or end running"
    for folder in ("q2_muon1_929_s1", "q2_muon1_929_s1_r1"):
        r = next(r for r in fake.runs if r.kw["name"] == folder)
        assert r.kw["config"]["role"] == A.UNUSED and r.kw["config"]["reason"] == rule2 and len(r.logged) == 8
    chk = next(r for r in fake.runs if r.kw["name"] == "q2chk_muonw")
    assert chk.kw["config"]["role"] == A.CHECK and chk.kw["config"]["marks"] == [A.CHECK_MARK]
    one = next(r for r in fake.runs if r.kw["name"] == "q2_muonh_975_s1")
    assert [s for s, _ in one.logged] == list(range(1, 9))
    step3 = one.logged[2][1]
    assert step3["whole/muonh_up/b_seq"] == 150.0 and step3["whole/muonh_up/b_tokens"] == 150.0 * 1024
    assert step3["s"] == -(-K * 3 // 8) and step3["invalid"] == 0 and step3["seconds/total"] == 269.0
    assert one.kw["config"]["content"]["run_id"] == "exp03-run-q2_muonh_975_s1"
    assert one.kw["config"]["measurement"]["cluster"] == "deltaai"
    nulls = next(r for r in fake.runs if r.kw["name"] == "q2_muonh_95_s2")
    assert nulls.kw["config"]["role"] == A.USED
    assert all("whole/muonh_up/b_seq" not in d and "whole/s1_d0/b_seq" in d for _, d in nulls.logged)
    summary = fake.runs[-1]
    assert summary.summary["main_judgment"] == doc["main_judgment"]["text"]
    assert [list(d)[0] for _, d in summary.logged] == ["comparison2", "comparison3"]
    assert len(summary.logged[1][1]["comparison3"].data) == len(
        [x for x in (w.out / "q2_comparisons.csv").read_text().splitlines()[1:] if x.startswith("3,")])
    art = summary.artifacts[0]
    assert art.type == "q2-aggregate" and [n for _, n in art.files] == list(A.OUT_FILES)
    assert lines[-1] == f"upload: q2-aggregate-{short} sent"


def test_14_upload_refuses_and_stops(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run()
    short = hashlib.sha256((w.out / "q2_aggregate.json").read_bytes()).hexdigest()[:8]
    wd = tmp_path / "wandb"
    wd.mkdir()
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    for kw, why in ((dict(now=AT_CUTOFF), "before the cutoff"), (dict(queue=None), "squeue failed"),
                    (dict(wandb_dir=None), "WANDB_DIR is not a folder"),
                    (dict(wandb_dir=str(tmp_path / "none")), "WANDB_DIR is not a folder"),
                    (dict(project=None), "PROJECT is not set"),
                    (dict(project="/anvil/projects/x-cis261753"), "a replaced clock or queue with a production place")):
        args = dict(project=str(w.anvil), from_dir=str(w.out), now=AFTER, queue="", wandb_dir=str(wd))
        args.update(kw)
        with pytest.raises(Q.Refused, match=re.escape(why)):
            A.upload(**args)
    with open(w.out / "q2_levels.csv", "a") as f:
        f.write("x\n")
    with pytest.raises(Q.Refused, match="an output's hash is not the manifest's"):
        A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))
    assert fake.runs == []
    # a run with the same id stops the upload, nothing after it is sent
    w2 = World(tmp_path / "b", monkeypatch)
    w2.run()
    short = hashlib.sha256((w2.out / "q2_aggregate.json").read_bytes()).hexdigest()[:8]
    fake = FakeWandb(existing={f"{Q.ORDER[2]}-{short}"})
    monkeypatch.setitem(sys.modules, "wandb", fake)
    with pytest.raises(Q.ToolError, match=re.escape(f"{Q.ORDER[2]}: wandb.init failed (RuntimeError)")):
        A.upload(str(w2.anvil), str(w2.out), AFTER, "", str(wd))
    assert [r.kw["name"] for r in fake.runs] == list(Q.ORDER[:2])


def test_14_upload_main(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, monkeypatch)
    w.run()
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    (tmp_path / "wandb").mkdir()
    monkeypatch.setattr(A, "utc_now", lambda: AFTER)
    monkeypatch.setattr(FIT, "squeue_text", lambda: "")
    monkeypatch.setenv("PROJECT", str(w.anvil))
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    assert A.main(["upload", "--from", str(w.out)]) == 0
    assert len(fake.runs) == 15
    monkeypatch.setattr(FIT, "squeue_text", lambda: None)
    assert A.main(["upload", "--from", str(w.out)]) == 2
    assert capsys.readouterr().err == "upload: refused: squeue failed\n"


# ============================================================================= 15. the chain to aggregate

def test_15_select_final_stage_transfer_localize_the_driver_settle_and_aggregate(small, capfd, tmp_path,  # noqa: F811
                                                                                  data_dir, frozen_files,  # noqa: F811
                                                                                  monkeypatch):
    """Sec. 16-15: 3-3 records select can choose -> select --final -> stage-transfer -> (Globus) -> localize -> the
    driver's run() on DeltaAI -> the submitted row -> submit-log --settle (sacct replaced) -> (Globus) -> aggregate on
    Anvil: the group is used and its values are level_mean of its point records."""
    import test_q2_part2b as T2B
    import test_q2_probe as TQ
    name = "q2_muonh_95_s1"
    anvil, delta = tmp_path / "anvil", tmp_path / "delta"
    T2B.make_run(anvil, name, torch_saves=True)
    assert Q.select_final(anvil, WHEN, AFTER, "")[1] == 0
    assert Q.stage_transfer(anvil)[1] == 0
    shutil.copytree(anvil / Q.TRANSFER, delta / Q.TRANSFER)
    assert T2B.localize(delta)[1] == 0
    monkeypatch.setattr(D, "BLOCK0_SHA256", None)
    block = D.probe_data(data_dir)["block"]["sha256"]
    monkeypatch.setattr(D, "BLOCK0_SHA256", block)  # block 0 of the small data as the driver's constant
    monkeypatch.setattr(D, "git_text", lambda *a: H40 + "\n" if a[0] == "rev-parse" else "")
    monkeypatch.setattr(D, "now_text", lambda: MEASURED_AT)  # the ledger's end_time, before the deadline
    code, out, err = TQ.run_driver(capfd, delta, data_dir, name, job="7001", extra=("--cluster", "deltaai"))
    assert code == 0 and out.splitlines()[-1] == f"q2 {name} end"
    Q.submit_log_submitted(delta, WHEN, "deltaai", "run", name, "7001", H40, "01:31:00", "-")
    lines, code = Q.submit_log_settle(delta, "deltaai", WHEN, AFTER, f"7001|{name}|COMPLETED|100|gres/gpu=1\n",
                                      head=H40)
    assert (lines, code) == (["submit-log: settled written"], 0)
    repo = tmp_path / "tools"
    make_repo(repo, q2_input(), result())
    out_dir = tmp_path / "out"
    A.aggregate(str(anvil), str(delta), str(repo / SUB), str(out_dir), AFTER, "", repo=repo)
    doc = json.loads((out_dir / "q2_aggregate.json").read_text())
    g = group(doc, name)
    assert g["used"] and g["measurement"] == name and g["cluster"] == "deltaai" and g["job_id"] == "7001"
    assert [x["reason"] for x in doc["groups"] if x["group"] != name] == [f"{A.NOT_SELECTED}：{Q.NO_RUN}"] * 13
    recs = [json.loads((Q.places(delta)["points"] / name / f"j{j}.json").read_text()) for j in range(1, 9)]
    for form in ("muonh_up", "s1_d0"):
        path = A.VALUE_AT[form]
        place = "estimates.whole." + ".".join(path)
        direct = P.level_mean([{"lr_mult": r["lr_mult"], "status": "invalid" if r["invalid"] else "ok",
                                "estimates": {"muonh": {"up": {"b_muonh_seq": None if place in r["nonfinite_fields"]
                                                               else A.get(r["estimates"]["whole"], *path)}}}}
                               for r in recs], "up")
        lv = level(doc, name, form)
        assert (lv["n"], lv["n_below_eta_min"], lv["n_invalid"], lv["n_null"]) == (
            direct["n"], direct["n_below_eta_min"], direct["n_invalid"], direct["n_null"])
        assert lv["value_seq"] == (direct["mean"] if direct["n"] >= 4 and direct["mean"] > 0 else None)
    e = next(x for x in doc["measurements"] if x["folder"] == name)
    for p, r in zip(e["points"], recs):
        assert p["s"] == r["s"] and p["lr_mult"] == r["lr_mult"]
        assert p["values"]["whole"]["muonh_up"]["seq"] == (None if r["invalid"] else r["estimates"]["whole"][
            "muonh_up"]["b_seq"])
    assert doc["main_judgment"]["text"] == A.NA  # the two other levels are not selected


# ============================================================================= the real 14-8 outputs pass the gate

def test_the_real_14_8_outputs_with_a_sigma_hat_table_pass_the_content_gate(tmp_path, monkeypatch,
                                                                             frozen_files):  # noqa: F811
    import test_t12s33_driver as TD
    import test_t12s33_fit as TF
    monkeypatch.delenv("PROJECT", raising=False)
    repo = tmp_path / "tools_clone"
    (repo / FIT.MARKS).parent.mkdir(parents=True)
    (repo / FIT.MARKS).write_text('{"marks": []}\n')
    git(repo, "init", "-q")
    commit(repo)

    def scenario(env, pt_, K_):
        L = float(TD.loss(pt_, K_)) + (0.012 if env["CMP_SEED"] == "2" else -0.012 if env["CMP_SEED"] == "3" else 0)
        return ("complete", f"{L:.5f}")
    w = TF.full(tmp_path / "w", monkeypatch, scenario=scenario)
    _, res, out = TF.fit(w, repo)
    assert res["sigma_hat_tables"] is not None
    files = {n: (n, (out / n).read_bytes()) for n in (A.Q2_INPUT, A.RESULT)}
    q2, res2, conds, sig = A.read_14_8(files)
    assert sorted(conds) == sorted((m, b) for m in Q.METHODS for b in Q.BETAS) and sorted(sig) == sorted(conds)
    for c in conds.values():
        assert set(c) >= {"cbs", "b_hat", "marks", "points"}
        assert ("rho_meas" in c) is (c["beta"] != "95")


# ============================================================================= revision 2 (sec. 20)

def test_20_1_closed_groups_that_waited_without_a_measurement(tmp_path, monkeypatch):
    pending, missing, foreign = "q2_muon1_95_s1", "q2_muon1_975_s1", "q2_muon1_929_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        if name == pending:
            w.submit_only(name)
        elif name == missing:
            w.submit_only(name, state=None)
        elif name != foreign:
            w.measure(name)
    w.sacct_rows.append(f"999|{foreign}|RUNNING|5|gres/gpu=1\n")  # a job of its name not in the submit record
    row = w.settle(now=LATE)
    assert [(row["groups"][n]["next"], row["groups"][n]["why"]) for n in (pending, missing, foreign)] == [
        ("wait", "a job is waiting or running"), ("wait", "a submitted job is not in sacct"),
        ("wait", "a job not in the submit record")]
    w.run()
    doc = w.doc()
    assert group(doc, pending)["reason"] == f"{A.DEADLINE_TEXT}：a job is waiting or running"
    assert group(doc, missing)["reason"] == f"{A.DEADLINE_TEXT}：a submitted job is not in sacct"
    assert group(doc, foreign)["reason"] == f"{A.DEADLINE_TEXT}：a job not in the submit record"
    assert group(doc, foreign)["marks"] == [A.NOT_IN_RECORD_MARK] and group(doc, pending)["marks"] == []
    assert len(used(doc)) == 11


def test_20_1_closed_a_running_last_measurement_out_of_the_rules_is_the_deadline(tmp_path, monkeypatch):
    """Sec. 3-3: in a closed row, a last measurement still running gives the deadline's reason before the rules'."""
    name = "q2_muon2_929_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for n in w.contents:
        # its job is not in the submit record (rule 1) and still runs at the deadline
        w.measure(n, status="running", submit=False) if n == name else w.measure(n)
    g = w.settle(now=LATE)["groups"][name]
    assert (g["ok"], g["next"], g["measurements"][0]["state"]) == (False, "none", "running")
    w.run()
    assert group(w.doc(), name)["reason"] == f"{A.DEADLINE_TEXT}：{g['reason']}"
    assert g["reason"] == "rule 1: a measurement's job is not in the submit record"


def test_20_1_closed_wait_with_the_last_complete_is_used_by_its_end_time(tmp_path, monkeypatch):
    a, b, late_a, late_b = "q2_muonw_95_s1", "q2_muonw_975_s1", "q2_muonw_929_s1", "q2_muon2_95_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    folders = {}
    for name in w.contents:
        late = name in (late_a, late_b)
        _, folders[name] = w.measure(name, end=END_LATE if late else END_OK, edit=sentinel_edit if late else None)
        if name in (a, late_a):
            w.submit_only(name)  # another job of the group still waits
        elif name in (b, late_b):
            w.submit_only(name, state=None)  # a submitted job sacct does not list
    row = w.settle(now=LATE)
    for n in (a, late_a):
        assert (row["groups"][n]["next"], row["groups"][n]["why"]) == ("wait", "a job is waiting or running")
    for n in (b, late_b):
        assert (row["groups"][n]["next"], row["groups"][n]["why"]) == ("wait", "a submitted job is not in sacct")
    w.run()
    doc = w.doc()
    assert group(doc, a)["used"] and group(doc, b)["used"] and len(used(doc)) == 12
    assert group(doc, late_a)["reason"] == group(doc, late_b)["reason"] == A.DEADLINE_TEXT
    assert str(SENTINEL).encode() not in outputs_bytes(w.out)
    for n in (late_a, late_b):
        e = next(x for x in doc["measurements"] if x["folder"] == folders[n].name)
        assert e["late"] and e["marks"] == [A.LATE] and "points" not in e


def test_20_1_a_job_not_in_the_record_marks_the_group_which_is_used(tmp_path, monkeypatch):
    name = "q2_muonh_975_s1"
    w = World(tmp_path, monkeypatch, settle=False)
    w.sacct_rows.append(f"999|{name}|RUNNING|5|gres/gpu=1\n")
    row = w.settle(now=LATE)
    assert (row["groups"][name]["why"], row["groups"][name]["ok"]) == ("a job not in the submit record", True)
    w.run()
    doc = w.doc()
    g = group(doc, name)
    assert g["used"] and g["marks"] == [A.NOT_IN_RECORD_MARK] and used(doc) == list(Q.ORDER)
    assert A.NOT_IN_RECORD_MARK in c3(doc, "muonh", "975", "muonh_up")["marks"]
    assert A.NOT_IN_RECORD_MARK in c3(doc, "muonh", "975", "kappa", "b_c_ratio")["marks"]
    assert A.NOT_IN_RECORD_MARK not in c3(doc, "muonh", "929", "muonh_up")["marks"]
    assert c2(doc, "muonh", "975", "s1_d0")["marks"]["group"] == [A.NOT_IN_RECORD_MARK]
    assert c2(doc, "muonh", "95", "s1_d0")["marks"]["group"] == []
    assert A.NOT_IN_RECORD_MARK in doc["main_judgment"]["notes"]
    assert [e["marks"] for e in doc["measurements"] if e["group"] == name] == [[A.NOT_IN_RECORD_MARK]]


def test_20_1_measurements_after_a_closed_row_are_after_the_deadline(tmp_path, monkeypatch):
    known, foreign, noledger = "q2_muonw_95_s1", "q2_muon1_95_s1", "q2_muon2_95_s1"
    w = World(tmp_path, monkeypatch, settle=False)
    pending = w.submit_only(known)  # waits in the queue at the deadline, starts after the closed row
    row = w.settle(now=LATE)
    assert row["outcome"] == "closed" and row["groups"][known]["next"] == "wait"
    _, f_known = w.measure(known, job=pending, submit=False, sacct=False, edit=sentinel_edit, end=END_LATE)
    _, f_foreign = w.measure(foreign, submit=False, sacct=False, edit=sentinel_edit, end=END_LATE)
    f_none = Q.new_points_dir(Q.places(w.delta)["points"], noledger)  # no ledger: its job is not known
    w.run()
    doc = w.doc()
    assert used(doc) == list(Q.ORDER)  # each group's measurement to use is the one its row lists
    assert group(doc, known)["marks"] == [] and group(doc, foreign)["marks"] == [A.NOT_IN_RECORD_MARK]
    assert group(doc, noledger)["marks"] == [A.NOT_IN_RECORD_MARK]
    for f in (f_known, f_foreign, f_none):
        e = next(x for x in doc["measurements"] if x["folder"] == f.name)
        assert e["late"] and e["marks"] == [A.LATE] and e["role"] == A.UNUSED and e["reason"] == A.LATE
        assert "points" not in e
    assert str(SENTINEL).encode() not in outputs_bytes(w.out)
    fake, _ = uploaded(tmp_path, monkeypatch, w)
    for f in (f_known, f_foreign, f_none):
        run = next(r for r in fake.runs if r.kw["name"] == f.name)
        assert run.logged == [] and run.kw["config"]["late"] is True
    assert str(SENTINEL) not in repr([(r.kw, r.logged) for r in fake.runs])


@pytest.mark.parametrize("what", ["ledger", "folder", "not complete", "seven records", "unreadable ledger"])
def test_20_2_returned_records_missing_stop_with_nothing_written(tmp_path, monkeypatch, what):
    name = "q2_muonw_929_s1"
    w = World(tmp_path, monkeypatch)
    f = w.folder(name)
    if what == "ledger":
        w.ledger_path(f).unlink()
    elif what == "folder":
        shutil.rmtree(f)
    elif what == "not complete":
        w.edit_ledger(f, status="running", end_time=None)
    elif what == "seven records":
        (f / "j5.json").unlink()
    else:
        w.ledger_path(f).write_text("{")
    with pytest.raises(Q.ToolError) as e:
        w.run()
    assert str(e.value) == f"the returned records are incomplete: {name}" and not w.out.exists()


def test_20_2_main_exit_1_and_a_measurement_before_the_last(tmp_path, monkeypatch, capsys):
    name = "q2_muon2_975_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for n in w.contents:
        if n == name:
            _, first = w.measure(n, status="stopped", stop=dict(code="nan", j=2, detail="x"), js=[1])
        w.measure(n)
    w.settle()
    # a ledger whose content differs: that group only is not used
    w.edit_ledger(w.folder("q2_muonh_95_s1"), end_time="2026-11-27T02:00:00-05:00")
    w.run()
    assert group(w.doc(), "q2_muonh_95_s1")["reason"] == A.MISMATCH and len(used(w.doc())) == 13
    # the ledger of the stopped measurement before the last is missing: exit 1
    w.ledger_path(first).unlink()
    out2 = tmp_path / "out2"
    monkeypatch.setattr(A, "utc_now", lambda: AFTER)
    monkeypatch.setattr(FIT, "squeue_text", lambda: "")
    monkeypatch.setattr(A, "REPO", w.repo)
    monkeypatch.setenv("PROJECT", str(w.anvil))
    assert A.main(["aggregate", "--measured", str(w.delta), "--t12s33", str(w.t12s33), "--out-dir", str(out2)]) == 1
    assert capsys.readouterr().err == f"aggregate: failed: the returned records are incomplete: {name}\n"
    assert not out2.exists()


def test_20_2_a_no_ledger_measurement_needs_its_folder_only(tmp_path, monkeypatch):
    name = "q2_muon1_929_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for n in w.contents:
        if n != name:
            w.measure(n)
    folder = Q.new_points_dir(Q.places(w.delta)["points"], name)  # the driver stopped before its ledger had it
    row = w.settle()
    assert row["groups"][name]["measurements"][0]["state"] == "no-ledger"
    w.run()
    assert group(w.doc(), name)["reason"] == f"{A.RULES}rule 1: a measurement folder has no ledger"
    assert len(used(w.doc())) == 13
    folder.rmdir()
    with pytest.raises(Q.ToolError, match=re.escape(f"the returned records are incomplete: {name}")):
        w.run(out_dir=str(tmp_path / "out2"))
    assert not (tmp_path / "out2").exists()


class FailAt(FakeWandb):
    """W&B that fails at the n-th wandb.init (the network, not an existing id)."""

    def __init__(self, n):
        super().__init__()
        self.n, self.calls = n, 0

    def init(self, **kw):
        self.calls += 1
        if self.calls == self.n:
            raise ConnectionError("x")
        return super().init(**kw)


def test_20_4_an_upload_run_again_sends_only_what_was_not_sent(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run()
    short = hashlib.sha256((w.out / "q2_aggregate.json").read_bytes()).hexdigest()[:8]
    wd = tmp_path / "wandb"
    wd.mkdir()
    monkeypatch.setitem(sys.modules, "wandb", FailAt(3))
    with pytest.raises(Q.ToolError, match=re.escape(f"{Q.ORDER[2]}: wandb.init failed (ConnectionError)")):
        A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))
    record = wd / f"q2_upload_{short}.jsonl"
    assert [json.loads(x)["id"] for x in record.read_text().splitlines()] == [f"{n}-{short}" for n in Q.ORDER[:2]]
    # W&B has the two runs: init of them would fail; they are skipped
    second = FakeWandb(existing={f"{n}-{short}" for n in Q.ORDER[:2]})
    monkeypatch.setitem(sys.modules, "wandb", second)
    lines = A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))
    assert lines[:2] == [f"upload: {n} already sent" for n in Q.ORDER[:2]]
    assert [r.kw["name"] for r in second.runs] == list(Q.ORDER[2:]) + [f"q2-aggregate-{short}"]
    assert len(record.read_text().splitlines()) == 15 and sorted(A.OUT_FILES) == sorted(
        p.name for p in w.out.iterdir())
    third = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", third)
    lines = A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))
    assert third.runs == [] and len(lines) == 15 and all(x.endswith(" already sent") for x in lines)
    # a run sent but not in the record (it stopped before the record): W&B refuses its id, the upload stops
    record.write_text("".join(x + "\n" for x in record.read_text().splitlines()[1:]))
    fourth = FakeWandb(existing={f"{Q.ORDER[0]}-{short}"})
    monkeypatch.setitem(sys.modules, "wandb", fourth)
    with pytest.raises(Q.ToolError, match=re.escape(f"{Q.ORDER[0]}: wandb.init failed (RuntimeError)")):
        A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))
    record.write_text("{\n")
    with pytest.raises(Q.Refused, match="the record of the runs sent cannot be read"):
        A.upload(str(w.anvil), str(w.out), AFTER, "", str(wd))


def test_20_5_minus_inf_only_in_what_aggregate_reads(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    r = result()
    r["comparisons"] = dict(WD=dict(r_difference=dict(value="-inf", interval=["-inf", 0.1])))
    w.set_14_8(res=r)
    w.run()
    assert used(w.doc()) == list(Q.ORDER)
    t = sigma_table()
    t["differences"] = [dict(what="r", value="-inf")]
    w.set_14_8(res=result(sigma=t))
    with pytest.raises(Q.Refused, match='a 14-8 output has "-inf"'):
        w.run(out_dir=str(tmp_path / "out2"))


def test_20_6_a_point_whose_lr_multiplier_cannot_be_made(tmp_path, monkeypatch):
    no_lr, skipped, has_cf = "q2_muonw_95_s1", "q2_muon1_95_s1", "q2_muon2_95_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)

    def drop_lr(j, r):
        if j == 2:
            r.pop("lr_mult")
        return r

    def drop_cf(d):
        d.pop("cooldown_frac")
    nan = dict(code="nan", j=3, detail="x")
    for name in w.contents:
        if name == no_lr:
            w.measure(name, edit=drop_lr, led_edit=drop_cf)
        elif name == skipped:
            w.measure(name, status="stopped", stop=nan, js=[1, 2])
            w.measure(name, status="stopped", stop=nan, js=[1, 2])
            w.measure(name, skip=(3,), led_edit=drop_cf)
        elif name == has_cf:
            w.measure(name, edit=drop_lr)
        else:
            w.measure(name)
    w.settle()
    w.run()
    doc = w.doc()
    assert group(doc, no_lr)["reason"] == group(doc, skipped)["reason"] == f"{A.CHAIN}{A.NO_LR}"
    assert group(doc, has_cf)["used"] and len(used(doc)) == 12
    e = next(x for x in doc["measurements"] if x["folder"] == has_cf)
    assert next(p for p in e["points"] if p["j"] == 2)["lr_mult"] == D.lr_mult(-(-K * 2 // 8), K, CF)


def test_20_7_bounds_with_computed_values():
    ten, tenth = (0.1 + 0.2) / 0.3 * 10, 0.3 / 3
    two, half = (0.1 + 0.2) / 0.15, 0.15 / (0.1 + 0.2)
    assert ten > 10 and tenth < 0.1 and two > 2 and half < 0.5  # off the bounds by the floats' error
    for x in (ten, tenth, 10.0, 0.1):
        assert A.within(x, 0.1, 10), x
    for x in (10 * (1 + 1e-8), 0.1 * (1 - 1e-8)):
        assert not A.within(x, 0.1, 10), x
    meas = meas_(1.0, [0.5, 1.5])
    for rho in (two, half, 2.0, 0.5):
        assert A.judge(rho, None, meas, False)["magnification"] == A.WITHIN, rho
    for rho in (2 * (1 + 1e-8), 0.5 * (1 - 1e-8)):
        assert A.judge(rho, None, meas, False)["magnification"] == A.BEYOND, rho
    # the note of the first half: 1.1 and 0.9, also as computed, are not more than 10% off
    up, down = (0.1 + 0.2) * 1.1 / 0.3, 0.3 * 9 / 3.0
    assert up > 1.1 and down < 0.9
    for b, h in ((1.0, 1.1), (1.0, 0.9), (0.3, (0.1 + 0.2) * 1.1), (3.0, 0.3 * 9)):
        assert A.half_note([pt(j, b, half=h) for j in range(1, 6)], "s1_d0")["note"] is None, (b, h)
    for h in (1.1 * (1 + 1e-8), 0.9 * (1 - 1e-8)):
        assert A.half_note([pt(j, 1.0, half=h) for j in range(1, 6)], "s1_d0")["note"] == A.HALF_NOTE, h
    # rho_est within the relative 1e-9 of 1 is 1: no direction
    assert A.judge(1 + 1e-12, None, meas_(0.45, [0.3, 0.5]), False)["direction"] == A.NO_DIRECTION
    assert A.judge(1 + 1e-8, None, meas_(1.45, [1.2, 1.7]), False)["direction"] == A.AGREE


def test_20_7_comparison_2_at_ten_through_the_floats(tmp_path, monkeypatch):
    q = q2_input()
    v_in, v_out = 0.078125 * (1 - 1e-12), 0.078125 * (1 - 1e-7)
    cond_of(q, "muon2", "95")["b_hat"].update(value=v_in, tokens=v_in * X1)
    cond_of(q, "muon2", "975")["b_hat"].update(value=v_out, tokens=v_out * X1)
    w = World(tmp_path, monkeypatch, q2=q, scale={("q2_muon2_95_s1", "s1"): 100.0, ("q2_muon2_975_s1", "s1"): 100.0})
    w.run()
    doc = w.doc()
    r_in, r_out = c2(doc, "muon2", "95", "s1_d0"), c2(doc, "muon2", "975", "s1_d0")
    assert r_in["ratio"] > 10 and r_in["verdict"] == A.ORDER_OK
    assert r_out["ratio"] > 10 and r_out["verdict"] == A.ORDER_NG


def test_20_8_a_failed_write_leaves_no_file_and_every_measured_content_is_recorded(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        w.measure(name, end=END_LATE if name == "q2_muonw_95_s1" else END_OK)
    w.settle(now=LATE)
    real, calls = A._write_bytes, []

    def write(f, data):
        calls.append(1)
        if len(calls) == 4:
            raise OSError("disk full")
        real(f, data)
    monkeypatch.setattr(A, "_write_bytes", write)
    why = "writing the outputs failed (OSError); the files written are removed"
    with pytest.raises(Q.ToolError, match=re.escape(why)):
        w.run()
    assert not w.out.exists()  # the out-dir this run made is removed too
    w.out.mkdir()  # an empty out-dir given: kept, left empty
    calls.clear()
    with pytest.raises(Q.ToolError, match=re.escape(why)):
        w.run()
    assert w.out.is_dir() and list(w.out.iterdir()) == []
    monkeypatch.setattr(A, "_write_bytes", real)
    w.run()
    man = json.loads((w.out / "manifest.json").read_text())
    assert len([x for x in man["inputs"] if x["what"] == "measured content"]) == 14
    assert group(w.doc(), "q2_muonw_95_s1")["reason"] == A.DEADLINE_TEXT  # it did not reach the chain


@pytest.mark.parametrize("first,second", [(g_cutoff, g_dirty), (g_project, g_squeue_failed), (g_dirty, g_no_row),
                                          (g_unit, g_out_not_empty), (g_minus_inf, g_no_final),
                                          (g_no_final, g_measured_final), (g_two_rows, g_measured_final)],
                         ids=lambda f: f.__name__)
def test_20_two_gates_fail_and_the_first_refuses(tmp_path, monkeypatch, first, second):
    w = World(tmp_path, monkeypatch)
    kw = dict(second(w) or {})
    kw.update(first(w) or {})
    why = dict(GATES)[first]
    with watching(w.delta) as seen:
        with pytest.raises(Q.Refused) as e:
            w.run(**kw)
    assert str(e.value) == why and seen == []


def test_20_the_deadline_one_second_before_and_after(tmp_path, monkeypatch):
    before, after = "q2_muonw_95_s1", "q2_muonw_975_s1"
    ends = {before: "2026-11-30T23:58:59-05:00", after: "2026-11-30T23:59:01-05:00"}
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    for name in w.contents:
        w.measure(name, end=ends.get(name, END_OK))
    w.settle(now=LATE)
    w.run()
    doc = w.doc()
    assert group(doc, before)["used"] and group(doc, after)["reason"] == A.DEADLINE_TEXT
    assert len(used(doc)) == 13


def test_20_a_skipped_point_in_the_middle_of_the_cooldown(tmp_path, monkeypatch):
    p = A.point_of(dict(j=8, s=2925, invalid=True, skipped=True, nonfinite_fields=[]), 3250, 0.2)
    assert p["lr_mult"] == D.lr_mult(2925, 3250, 0.2) == pytest.approx(0.5)  # progress 0.9, cooldown_frac 0.2
    name = "q2_muonh_929_s1"
    w = World(tmp_path, monkeypatch, measure=False, settle=False)
    nan = dict(code="nan", j=7, detail="x")
    for n in w.contents:
        if n == name:
            w.measure(n, status="stopped", stop=nan, js=range(1, 7))
            w.measure(n, status="stopped", stop=nan, js=range(1, 7))
            _, third = w.measure(n, skip=(7,), led_edit=lambda d: d.update(cooldown_frac=0.2))
        else:
            w.measure(n)
    w.settle()
    w.run()
    doc = w.doc()
    e = next(x for x in doc["measurements"] if x["folder"] == third.name)
    p7 = next(x for x in e["points"] if x["j"] == 7)
    assert p7["skipped"] and p7["lr_mult"] == D.lr_mult(-(-K * 7 // 8), K, 0.2) and 0.1 < p7["lr_mult"] < 1
    lv = level(doc, name, "muonh_up")
    assert (lv["n"], lv["n_invalid"], lv["n_below_eta_min"]) == (6, 1, 1)
