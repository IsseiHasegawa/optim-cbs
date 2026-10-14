"""Tests for spec 1-7 (specs/exp01/1-7_p1b_jobs_and_check.md sec. 5): the P1b job scripts and p1b_check.py.

CPU only, synthetic ledgers and checkpoints, fake W&B and a fake git for the job scripts; nothing is submitted. T5
checks the DRY_RUN commands against a table written out here from the README conditions, not derived from the
scripts. T6 trains a tiny model 10 steps per stage-2 run, so that the optimizer states have the real layout.
"""
import importlib.util
import json
import math
import os
import shlex
import subprocess
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torch._dynamo

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = load_module(JOBS_DIR / "p1b_check.py", "p1b_check")
T = P.PC.T  # the train module p1b_check maps names with (the preflight_passes fixture patches it)
HAS_KL = (REPO / "third_party" / "kl_opt.py").exists()
S1_JOBS, S2_JOB = [11, 12, 13, 14], 15
COMMIT = "0123456789abcdef0123456789abcdef01234567"  # = conftest CLEAN_COMMIT


def pair(method, cond, p, d, w=0.0):
    return dict(method=method, condition=cond, pair=p, d=d, weight_max_rel_diff=w, weight_tensor="model.w",
                run_ids=[f"{method}-{cond}-{p}-r1", f"{method}-{cond}-{p}-r2"])


def kl_pairs(ds):
    return [pair("klsoap", c, i + 1, d) for c, values in ds.items() for i, d in enumerate(values)]


# ----------------------------------------------------------------------------- T1: stage 1 ratios

def test_t1_ratios_and_classification():
    above = math.nextafter(0.2, 1)  # median 0.2 + 1 ulp: R just above 0.1
    ds = dict(B0=[4.0, 1.0, 2.0], B1=[0.1, 0.4, 0.2], B2=[above, 0.3, 0.1], B3=[2.0, 2.0, 2.0], B4=[0.0, 0.0, 0.0],
              B5=[1.0, 1.0, 1.0])
    soap = [pair("soap", c, 1, 0.001 * (k + 1)) for k, c in enumerate(P.CONDITIONS)]
    out = P.ratios(kl_pairs(ds) + soap)
    r = out["by_condition"]
    assert r["B1"]["median_d_B0"] == 2.0 and r["B1"]["median_d"] == 0.2
    assert r["B1"]["R"] == 0.1 and r["B1"]["classification"] == "condition strongly involved"
    assert r["B2"]["R"] == math.nextafter(0.1, 1) and r["B2"]["classification"] == "not strongly involved"
    assert (r["B3"]["R"], r["B4"]["R"], r["B5"]["R"]) == (1.0, 0.0, 0.5)
    assert r["B4"]["classification"] == "condition strongly involved"
    assert out["overall"]["none_strongly_involved"] is False
    assert out["soap_d_alongside"] == {c: 0.001 * (k + 1) for k, c in enumerate(P.CONDITIONS)}

    none = P.ratios(kl_pairs(dict(ds, B1=[1.0] * 3, B2=[1.0] * 3, B4=[1.0] * 3)))
    assert none["overall"] == dict(none_strongly_involved=True, note="intrinsic amplification by KL-SOAP remains as "
                                   "the explanation (to be tested by stage 2)")
    zero = P.ratios(kl_pairs(dict(ds, B0=[0.0, 0.0, 1.0])))
    assert zero["by_condition"]["B1"]["R"] is None and zero["by_condition"]["B1"]["note"] == "median d of B0 is 0"


# ----------------------------------------------------------------------------- stage-1 inputs on disk

def write_run(root, rid, status="complete", steps=100, full=7.0, model=None, failure=None):
    (root / "ledger").mkdir(parents=True, exist_ok=True)
    (root / "ledger" / f"{rid}.json").write_text(json.dumps(dict(
        run_id=rid, status=status, protocol_revision=COMMIT, failure_reason=failure, final_val_loss_full_fp32=full,
        throughput=dict(steps_done=steps))))
    if model is not None:
        (root / "ckpt" / rid).mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model), root / "ckpt" / rid / "final.pt")


def stage1_args(root):
    return types.SimpleNamespace(s1_jobs=S1_JOBS, s2_job=S2_JOB, ledger_dir=root / "ledger", ckpt_dir=root / "ckpt",
                                 log_dir=root / "logs")


def write_b4(root, change=None):
    """The four B4 pairs (KL-SOAP job 3, SOAP job 4), identical unless change(method, pair, tag) returns
    (status, full, model, failure) for a run."""
    for method, job, n in (("klsoap", S1_JOBS[2], 3), ("soap", S1_JOBS[3], 1)):
        for p in range(1, n + 1):
            for r in (1, 2):
                tag = f"B4p{p}r{r}"
                status, full, model, failure = (change and change(method, p, r)) or (
                    "complete", 7.0, {"w": torch.tensor([1.0, 2.0])}, None)
                write_run(root, P.run_id(P.S1_GROUP, method, job, tag), status=status, full=full, model=model,
                          failure=failure)


# ----------------------------------------------------------------------------- T2: B4 criterion

def test_t2_b4_pass_fail_error(tmp_path):
    write_b4(tmp_path / "pass")
    b4 = P.b4_criterion(P.stage1_pairs(P.Files(), stage1_args(tmp_path / "pass"), None))
    assert b4["verdict"] == "PASS" and [r["verdict"] for r in b4["pairs"]] == ["PASS"] * 4

    one_value = lambda m, p, r: ("complete", 7.0, {"w": torch.tensor([1.0, 2.0 + 2 ** -20])}, None) \
        if (m, p, r) == ("klsoap", 2, 2) else None
    write_b4(tmp_path / "fail", one_value)
    b4 = P.b4_criterion(P.stage1_pairs(P.Files(), stage1_args(tmp_path / "fail"), None))
    assert b4["verdict"] == "FAIL" and [r["verdict"] for r in b4["pairs"]] == ["PASS", "FAIL", "PASS", "PASS"]

    reason = "RuntimeError('cumsum_cuda_kernel does not have a deterministic implementation')"
    failed = lambda m, p, r: ("failed", None, None, reason) if (m, p, r) == ("soap", 1, 1) else None
    root = tmp_path / "error"
    write_b4(root, failed)
    (root / "logs").mkdir()
    (root / "logs" / f"exp01-P1b-S1-J4-{S1_JOBS[3]}.out").write_text(
        "run 8 B3p1r2 soap exit 0\nTraceback (most recent call last):\n"
        "RuntimeError: cumsum_cuda_kernel does not have a deterministic implementation\nrun 9 B4p1r1 soap exit 1\n")
    b4 = P.b4_criterion(P.stage1_pairs(P.Files(), stage1_args(root), None))
    assert b4["verdict"] == "ERROR" and [r["verdict"] for r in b4["pairs"]] == ["PASS", "PASS", "PASS", "ERROR"]
    note = b4["pairs"][3]["note"]
    assert reason in note and "exit 1" in note
    assert "last error line: RuntimeError: cumsum_cuda_kernel does not have a deterministic implementation" in note


# ----------------------------------------------------------------------------- T3: stage-2 definitions

SAVED = range(5, 101, 5)


def curve(rate, scale=1e-6, steps=SAVED):
    return [(s, scale * math.exp(rate * s)) for s in steps]


def stage2(rates, near_a=None, near_b=None, other_near=None):
    """Per-step quantities of one method, as stage2_method collects them: block matrix n differs by
    1e-6 exp(rates[n] s) (rates[n] may be a function of the step); one side of matrix n has a near-zero eigenvalue in
    run A from step near_a[n] on, and in run B from near_b[n] on; other_near: the step from which a non-block side
    (the embedding) of run A has one. Returns what derive() makes of them."""
    near_a, near_b = near_a or {}, near_b or {}
    rate = {n: r if callable(r) else (lambda s, r=r: r * s) for n, r in rates.items()}
    steps = []
    for s in SAVED:
        diffs = {n: 1e-6 * math.exp(rate[n](s)) for n in rates}
        on = lambda table, n: n in table and s >= table[n]
        sides = [dict(parameter=n, block=True, side=0, frac_tiny={"A": 0.01 if on(near_a, n) else 0.0,
                                                                  "B": 0.01 if on(near_b, n) else 0.0})
                 for n in rates]
        sides.append(dict(parameter="embed.weight", block=False, side=1,
                          frac_tiny={"A": 0.01 if other_near is not None and s >= other_near else 0.0, "B": 0.0}))
        steps.append(dict(step=s, weight_diff=diffs, median_weight_diff=float(np.median(list(diffs.values()))),
                          sides=sides))
    return P.derive(steps)


SOAP = dict(w1=0.1, w2=0.1, w3=0.1, w4=0.1)  # growth rate 0.1 at every step


def test_t3_s_sep_growth_s_zero():
    v = curve(0.2)  # 1e-6 e^(0.2 s) >= 0.01 first at s = 50 (46.05 is not a saved step)
    sep = P.first_step(v, lambda x: x >= P.SEP_LEVEL)
    assert sep == dict(status="reached", step=50)
    g = P.growth_rate(v, sep)
    assert g["steps"] == list(range(5, 51, 5)) and g["value"] == pytest.approx(0.2, rel=1e-9)
    slow = curve(0.05)  # never reaches 0.01: the slope over all saved steps
    assert P.first_step(slow, lambda x: x >= P.SEP_LEVEL) == dict(status="not reached", step=None)
    assert P.growth_rate(slow, dict(status="not reached", step=None))["value"] == pytest.approx(0.05, rel=1e-9)
    first = P.growth_rate(curve(2.0), P.first_step(curve(2.0), lambda x: x >= P.SEP_LEVEL))
    assert first["value"] is None and "a slope needs 2" in first["note"]  # s_sep = 5: one point
    gap = [(s, None if s == 15 else x) for s, x in v]
    assert P.first_step(gap, lambda x: x >= P.SEP_LEVEL)["status"] == "null"
    kl = stage2(dict(w1=0.2, w2=0.2, w3=0.2), near_a=dict(w2=35))
    assert kl["s_sep"]["step"] == 50 and kl["s_zero"] == dict(status="reached", step=35)
    assert kl["near_zero_at_s_sep"] == dict(A=["w2"], B=[])


def test_t3_matrix_growth_window_q3_ii():
    # w1 grows at 0.4 up to step 25 and not after; its rate is taken over the method's window, up to s_sep = 25.
    kl = stage2(dict(w1=lambda s: 0.4 * min(s, 25), w2=0.4, w3=0.2, w4=0.2))
    assert kl["s_sep"]["step"] == 25
    assert kl["matrix_growth"]["w1"] == pytest.approx(0.4, rel=1e-9)
    assert kl["matrix_growth"]["w3"] == pytest.approx(0.2, rel=1e-9)
    assert kl["growth_rate"]["steps"] == [5, 10, 15, 20, 25]


def test_t3_classification_branches():
    soap = stage2(SOAP)
    fast_near = stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2), near_a=dict(w1=10, w2=10))  # s_sep 25, s_zero 10
    out = P.classify(fast_near, soap)
    assert out["kl_s_sep"]["step"] == 25 and out["condition_1"] and out["condition_2"] and out["condition_3"]
    assert out["classification"] == "supports the hypothesis"
    assert out["condition_3_detail"]["median_growth_near_zero"] == pytest.approx(0.4, rel=1e-9)
    slow_near = stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2), near_a=dict(w3=10, w4=10))
    out = P.classify(slow_near, soap)
    assert out["condition_3"] is False and out["classification"] == "undecided"
    equal = P.classify(stage2(dict(w1=0.3, w2=0.3, w3=0.3, w4=0.3), near_a=dict(w1=10, w2=10)), soap)
    assert equal["condition_3"] is False and equal["classification"] == "undecided"  # "larger than": strict
    by1 = P.classify(stage2(dict(w1=0.15, w2=0.15, w3=0.15, w4=0.15), near_a=dict(w1=10)), soap)
    assert by1["classification"] == "contradicts the hypothesis" and by1["note"] == "(1) fails"
    early = P.classify(stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2), near_a=dict(w1=60)), soap)  # 25 < 60
    assert early["classification"] == "contradicts the hypothesis" and early["note"] == "for KL-SOAP s_sep < s_zero"
    other = P.classify(stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2)), soap)
    assert other["classification"] == "other finding" and other["condition_1"] is True


def test_t3_q1_other_finding_whatever_condition_1():
    soap = stage2(SOAP)
    out = P.classify(stage2(dict(w1=0.15, w2=0.15, w3=0.15, w4=0.15)), soap)  # (1) fails, s_sep reached
    assert out["classification"] == "other finding" and out["condition_1"] is False


def test_t3_q2_s_sep_not_reached():
    soap = stage2(dict(w1=0.02, w2=0.02, w3=0.02, w4=0.02))
    holds = P.classify(stage2(dict(w1=0.05, w2=0.05, w3=0.05, w4=0.05), near_a=dict(w1=20)), soap)
    assert holds["kl_s_sep"]["status"] == "not reached" and holds["condition_1"] is True
    assert holds["classification"] == "undecided" and "condition_2" not in holds
    fails = P.classify(stage2(dict(w1=0.03, w2=0.03, w3=0.03, w4=0.03), near_a=dict(w1=20)), soap)
    assert fails["condition_1"] is False and fails["classification"] == "contradicts the hypothesis"


def test_t3_q3_i_run_a_only_and_q3_iii_empty_group():
    soap = stage2(SOAP)
    # Near-zero sides on the fast matrices in run B only, on the slow ones in run A: run A decides -> (3) fails.
    out = P.classify(stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2), near_a=dict(w3=10, w4=10),
                            near_b=dict(w1=10, w2=10)), soap)
    assert out["condition_3_detail"]["n_near_zero"] == 2 and out["classification"] == "undecided"
    every = P.classify(stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2), near_a=dict(w1=10, w2=10, w3=10, w4=10)), soap)
    assert every["condition_3"] is None and every["classification"] == "undecided"
    assert "a group of block matrices is empty" in every["note"]


def test_t3_q4_scope_of_near_zero():
    soap = stage2(SOAP)
    rates = dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2)
    # Near-zero eigenvalues in run B, on the embedding of run A, or in SOAP do not count: s_zero is not reached.
    soap_near = stage2(SOAP, near_a=dict(w1=5))
    out = P.classify(stage2(rates, near_b=dict(w1=5, w2=5), other_near=5), soap_near)
    assert out["kl_s_zero"]["status"] == "not reached" and out["classification"] == "other finding"


# ----------------------------------------------------------------------------- T4: missing runs

def test_t4_missing_run_gives_null(tmp_path):
    args = types.SimpleNamespace(s1_jobs=S1_JOBS, s2_job=S2_JOB, ledger_dir=tmp_path / "ledger",
                                 ckpt_dir=tmp_path / "ckpt", log_dir=tmp_path / "logs")
    kl = P.stage2_method(P.Files(), args, None, "klsoap")
    assert kl["s_sep"]["status"] == "null" and kl["growth_rate"]["value"] is None
    assert "ledger missing" in kl["s_sep"]["note"] and "0 Slurm logs" in kl["s_sep"]["note"]
    out = P.classify(kl, stage2(SOAP))
    assert out["classification"] is None and "ledger missing" in out["note"]
    soap = P.stage2_method(P.Files(), args, None, "soap")  # also with a KL-SOAP that would be "other finding"
    out = P.classify(stage2(dict(w1=0.4, w2=0.4, w3=0.2, w4=0.2)), soap)
    assert out["classification"] is None and out["note"].startswith("a stage-2 run failed or is missing")
    pairs = P.stage1_pairs(P.Files(), args, None)
    assert len(pairs) == 3 * 6 + 6 and all(p["d"] is None and "ledger missing" in p["note"] for p in pairs)
    r = P.ratios(pairs)
    assert all(v["R"] is None for v in r["by_condition"].values()) and r["overall"]["none_strongly_involved"] is None
    assert P.b4_criterion(pairs)["verdict"] == "ERROR"
    # One missing pair of three is enough: the median of the three pairs is not taken over the other two.
    ds = dict(B0=[1.0, 2.0, 3.0], B1=[0.1, None, 0.3], B2=[1.0] * 3, B3=[1.0] * 3, B4=[1.0] * 3, B5=[1.0] * 3)
    one = P.ratios(kl_pairs(ds))
    assert one["by_condition"]["B1"]["R"] is None and one["by_condition"]["B2"]["R"] == 0.5
    assert one["overall"]["none_strongly_involved"] is None
    base = P.ratios(kl_pairs(dict(ds, B0=[1.0, None, 3.0], B1=[1.0] * 3)))
    assert all(v["R"] is None for v in base["by_condition"].values())


# ----------------------------------------------------------------------------- T5: job scripts

PY = "<PROJECT>/envs/soap/bin/python"
S1_COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
             "--wandb-group", "exp01-pilot-P1b-s1-r1", "--data-dir", "<PROJECT>/data/test_small", "--global-batch",
             "16", "--micro-batch", "16", "--max-steps", "100", "--horizon-ot", "1", "--eval-divisions", "2000",
             "--warmup-steps", "20", "--save-final", "--est-gpu-hours", "0.05"]
# README "P1b: setup", stage 1: (environment, extra train.py arguments, LR) per condition.
CONDITION = {"B0": ([], [], "3e-3"), "B1": ([], ["--no-compile"], "3e-3"),
             "B2": (["env", "TORCH_COMPILE_DISABLE=1"], [], "3e-3"), "B3": ([], ["--precision", "fp32"], "3e-3"),
             "B4": ([], ["--deterministic"], "3e-3"), "B5": ([], [], "1e-3")}
# Spec 1-7 sec. 3.1, the runs of each job in order, written out.
S1_TABLE = {
    "p1b_s1_j1": ("klsoap", ["B0p1r1", "B0p1r2", "B0p2r1", "B0p2r2", "B0p3r1", "B0p3r2",
                             "B1p1r1", "B1p1r2", "B1p2r1", "B1p2r2", "B1p3r1", "B1p3r2"]),
    "p1b_s1_j2": ("klsoap", ["B2p1r1", "B2p1r2", "B2p2r1", "B2p2r2", "B2p3r1", "B2p3r2",
                             "B3p1r1", "B3p1r2", "B3p2r1", "B3p2r2", "B3p3r1", "B3p3r2"]),
    "p1b_s1_j3": ("klsoap", ["B4p1r1", "B4p1r2", "B4p2r1", "B4p2r2", "B4p3r1", "B4p3r2",
                             "B5p1r1", "B5p1r2", "B5p2r1", "B5p2r2", "B5p3r1", "B5p3r2"]),
    "p1b_s1_j4": ("soap", ["B0p1r1", "B0p1r2", "B1p1r1", "B1p1r2", "B2p1r1", "B2p1r2",
                           "B3p1r1", "B3p1r2", "B4p1r1", "B4p1r2", "B5p1r1", "B5p1r2"]),
}
S2_COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
             "--wandb-group", "exp01-pilot-P1b-s2-r1", "--data-dir", "<PROJECT>/data/test_small", "--global-batch",
             "16", "--max-steps", "100", "--horizon-ot", "1", "--eval-divisions", "2000", "--warmup-steps", "20",
             "--save-final", "--est-gpu-hours", "0.05", "--cap-gpu-hours", "0.25", "--lr", "3e-3", "--precision",
             "fp32", "--deterministic", "--no-compile", "--save-every", "5", "--log-every", "1"]
S2_TABLE = [("soap", "A", "16"), ("soap", "B", "8"), ("klsoap", "A", "16"), ("klsoap", "B", "8")]


def expected():
    jobs = {}
    for job, (opt, tags) in S1_TABLE.items():
        cmds = []
        for i, tag in enumerate(tags):
            env, extra, lr = CONDITION[tag[:2]]
            cmds.append((env, [PY, "scripts/train.py"], ["--optimizer", opt, "--lr", lr, "--run-tag", tag,
                                                         "--cap-gpu-hours", "0.25" if i == 0 else "0.1",
                                                         *S1_COMMON, *extra]))
        jobs[job] = cmds
    jobs["p1b_s2_j1"] = [([], [PY, "scripts/train.py"], ["--optimizer", opt, "--run-tag", tag, "--micro-batch", mb,
                                                         *S2_COMMON]) for opt, tag, mb in S2_TABLE]
    jobs["p1b_analysis"] = [([], [PY, "experiments/exp01_pilot/p1b_check.py"],
                             ["--s1-jobs", "11", "12", "13", "14", "--s2-job", "15", "--commit", "f" * 40,
                              "--out-dir", "<PROJECT>/exp01/P1b/analysis_4242"])]
    return jobs


def groups(tokens):
    out = []
    for t in tokens:
        if t.startswith("--"):
            out.append([t])
        else:
            out[-1].append(t)
    return sorted(map(tuple, out))


def dry_run(name, tmp_path, *args):
    repo, bin_dir, project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
    for path in (repo / "scripts" / "train.py", repo / "third_party" / "kl_opt.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    bin_dir.mkdir(exist_ok=True)
    git = bin_dir / "git"  # a clean tree at a fixed commit, without a repository
    git.write_text('#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + "f" * 40 + ' ;; esac\nexit 0\n')
    git.chmod(0o755)
    env = dict(os.environ, DRY_RUN="1", SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID="4242", PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}")
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / f"{name}.sbatch"), *args], capture_output=True, text=True,
                         env=env, cwd=tmp_path)
    lines = [shlex.split(x[len("DRY_RUN: "):].replace(str(project), "<PROJECT>")) for x in res.stdout.splitlines()
             if x.startswith("DRY_RUN: ") and x != "DRY_RUN: nothing was run"]
    return res, lines


@pytest.mark.parametrize("name", ["p1b_s1_j1", "p1b_s1_j2", "p1b_s1_j3", "p1b_s1_j4", "p1b_s2_j1", "p1b_analysis"])
def test_t5_job_scripts(name, tmp_path):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / f"{name}.sbatch")]).returncode == 0
    res, lines = dry_run(name, tmp_path, *(["11", "12", "13", "14", "15"] if name == "p1b_analysis" else []))
    assert res.returncode == 0, res.stdout + res.stderr
    want = expected()[name]
    assert len(lines) == len(want)
    for got, (env, prog, opts) in zip(lines, want):
        n = len(env)
        assert got[:n] == env and got[n:n + 2] == prog
        assert groups(got[n + 2:]) == groups(opts)  # same options and values, none other, none twice
        assert len({g[0] for g in groups(got[n + 2:])}) == len(groups(got[n + 2:]))


def test_t5_analysis_needs_five_ids(tmp_path):
    res, lines = dry_run("p1b_analysis", tmp_path, "11", "12")
    assert res.returncode == 1 and lines == [] and "usage" in res.stderr


# ----------------------------------------------------------------------------- T6: outputs and figures

@pytest.fixture
def restore_torch_flags(monkeypatch):
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the original state for the teardown
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    yield
    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark) = saved[:3]
    torch.use_deterministic_algorithms(saved[3], warn_only=saved[4])


def write_tokens(path, n_tokens, seed=0):
    np.random.default_rng(seed).integers(0, 32, n_tokens, dtype=np.uint16).tofile(path)


@pytest.fixture
def world(tmp_path, monkeypatch, preflight_passes, restore_torch_flags):
    """Stage 1: synthetic ledgers and final weights of all 48 runs. Stage 2: four tiny runs of 10 steps (saved at 5
    and 10), trained through train.py with the stage-2 setting."""
    monkeypatch.setattr(torch._dynamo.config, "disable", True)  # kl_opt.py's @torch.compile cannot build here
    monkeypatch.setattr(P, "S2_STEPS", 10)
    root = tmp_path / "in"
    wandb1, wandb2 = {}, {}
    for (method, conds, n), job in zip(P.S1_JOBS, S1_JOBS):
        for c in conds:
            for p in range(1, n + 1):
                d = 0.0 if c == "B4" else 0.01 * (P.CONDITIONS.index(c) + 1) * p
                for r in (1, 2):
                    rid = P.run_id(P.S1_GROUP, method, job, f"{c}p{p}r{r}")
                    write_run(root, rid, full=7.0 + (d if r == 2 else 0.0),
                              model={"w": torch.tensor([1.0, 2.0 + (d if r == 2 else 0.0)])})
                    wandb1[rid] = [{0: None, 1: 10.0, 10: 9.0 + (d if r == 2 else 0.0)}]
    data = tmp_path / "data"
    data.mkdir()
    write_tokens(data / "train.bin", 200 * 16 + 1)
    write_tokens(data / "dev.bin", 20 * 16 + 1, seed=1)
    (data / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    for method in P.METHODS:
        for tag, micro in (("A", "4"), ("B", "2")):
            rid = P.run_id(P.S2_GROUP, method, S2_JOB, tag)
            T.train(T.parse_args([
                "--experiment", "exp01", "--wandb-group", "exp01-t", "--role", "test", "--seed", "7",
                "--seed-role", "test", "--horizon-ot", "0", "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1",
                "--global-batch", "4", "--micro-batch", micro, "--optimizer", method, "--lr", "3e-3", "--eval-seqs",
                "4", "--data-dir", str(data), "--ledger-dir", str(root / "ledger"), "--ckpt-dir", str(root / "ckpt"),
                "--run-id", rid, "--max-steps", "10", "--save-every", "5", "--save-final", "--no-wandb", "--precision",
                "fp32", "--deterministic", "--no-compile", "--n-layer", "1", "--d-model", "32", "--n-head", "2",
                "--d-ff", "64", "--vocab", "256", "--seq-len", "16"]))
            wandb2[rid] = [{0: None, **{s: 5.0 - 0.1 * s + (2.0 ** -(20 - s) if tag == "B" else 0.0)
                                        for s in range(1, 11)}}]
    groups_ = {P.S1_GROUP: wandb1, P.S2_GROUP: wandb2}
    monkeypatch.setattr(P, "read_wandb", lambda entity, project, group: groups_[group])
    return root


@pytest.mark.skipif(not HAS_KL, reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")
def test_t6_outputs_and_figures(world, tmp_path, capsys):
    out = tmp_path / "analysis"
    code = P.main(["--s1-jobs", *map(str, S1_JOBS), "--s2-job", str(S2_JOB), "--commit", COMMIT, "--out-dir", str(out),
                   "--ledger-dir", str(world / "ledger"), "--ckpt-dir", str(world / "ckpt"), "--log-dir",
                   str(world / "logs")])
    assert code == 0, capsys.readouterr().out
    res = json.loads((out / "p1b_check.json").read_text())
    assert res["stage1"]["b4"]["verdict"] == "PASS" and res["protocol_revision_not_commit"] == []
    assert res["stage1"]["by_condition"]["B4"]["R"] == 0.0
    for m in P.METHODS:
        v = res["stage2"]["methods"][m]
        assert [x["step"] for x in v["steps"]] == [5, 10] and all(x["median_weight_diff"] > 0 for x in v["steps"])
        assert len(v["steps"][0]["weight_diff"]) == 5  # the block matrices of the one-block model
        assert v["train_loss_diff"] and v["wandb_steps_without_train_loss"]
    assert all(res["inputs"].values())  # every file read is listed with its sha256
    for name in P.FIGURES:
        assert (out / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and (out / f"{name}.csv").exists()
    meta = dict(s1_jobs=S1_JOBS, s2_job=S2_JOB, commit=COMMIT, wandb=True)
    for name, (fig, header, rows) in P.make_figures(res, meta).items():
        assert fig.get_suptitle().strip() and rows, name
        for ax in fig.axes:
            assert ax.get_title().strip() and ax.get_xlabel().strip() and ax.get_ylabel().strip(), name
            assert "(" in ax.get_ylabel() and ")" in ax.get_ylabel(), name  # a unit or "dimensionless"
        sources = [t.get_text() for t in fig.texts if t.get_text().startswith("exp01 P1b, ")]
        assert len(sources) == 1, name
        assert sources[0].startswith(f"exp01 P1b, stage-1 jobs 11/12/13/14, stage-2 job 15, commit {COMMIT[:7]}, ")
        assert P.PF.text_problems(fig) == [], name
        plt.close(fig)
