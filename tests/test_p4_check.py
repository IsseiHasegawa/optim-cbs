"""Tests for spec 4-1 (specs/exp01/4-1_p4_eval_and_check.md sec. 5, T2-T6, with the decisions of sec. 6a):
experiments/exp01_pilot/p4_check.py applies README "P4: setup" steps 1-5 to synthetic inputs.

CPU only, no network, no W&B, no Slurm. The world is synthetic: P3 curves L(u) = 3.5 + A exp(-5 u / S) + shifts at the
token points of train.py, J-eval rows from the same curves plus a known offset per setting, upper-end runs, job logs and
sacct. p2_verdict.json is the committed P2 result (read only). The code check and the "committed" check are replaced by
stand-ins (the real ones run git; the code check has its own test in tests/test_p3_check.py).
"""
import importlib.util
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
SCRIPT = JOBS_DIR / "p4_check.py"
P2_VERDICT = JOBS_DIR / "results" / "p2_verdict.json"
COMMIT, ANALYSIS, P3_COMMIT = "4" * 40, "a" * 40, "8" * 40
METHODS = ("adamw", "soap", "muon", "klsoap")
# README "P3: results" and "P4: setup", spec 4-1 F6-F7, written out.
CENTRE = {("adamw", 16): "1e-3", ("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 16): "1e-3",
          ("soap", 256): "3e-3", ("soap", 4096): "3e-3", ("muon", 16): "0.006", ("muon", 256): "0.02",
          ("muon", 4096): "0.06", ("klsoap", 16): "1e-3", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
P2_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
P3_R2_JOBS = dict(adamw="49499450", soap="49499451", muon="49499452", klsoap="49499453")
S_K_N = {16: (40_846, 4_085, 2_043), 256: (2_553, 255, 128), 4096: (160, 16, 8), 512: (1_276, 128, 64),
         1024: (638, 64, 32), 2048: (319, 32, 16)}
SETTINGS = ("256 bf16", "256 fp32", "1024 bf16", "1024 fp32", "2048 bf16", "2048 fp32", "all bf16", "all fp32")
CELLS = [(m, b) for m in METHODS for b in (16, 256, 4096)]
CELL_SHIFT = {cell: 0.01 * i for i, cell in enumerate(CELLS)}
R1_JOBS = {cell: str(49492460 + i) for i, cell in enumerate(CELLS)}
JEVAL, REEVAL = "50000001", "50000002"
UPPER_JOBS = {m: str(50000011 + i) for i, m in enumerate(METHODS)}
RERUN = "50000021"
DEV_SEQS = 11_791
# Spec 4-1 sec. 3.2 (LR with 6 significant digits) and the estimate formula, computed independently: 256 bf16.
UPPER_256 = [("adamw", "2048", "0.00040536", "0.38", "0.57"), ("adamw", "1024", "0.000547723", "0.21", "0.31"),
             ("adamw", "512", "0.000740083", "0.21", "0.31"), ("soap", "2048", "0.003", "0.38", "0.57"),
             ("soap", "1024", "0.003", "0.21", "0.32"), ("soap", "512", "0.003", "0.22", "0.33"),
             ("muon", "2048", "0.0455901", "0.38", "0.57"), ("muon", "1024", "0.034641", "0.21", "0.31"),
             ("muon", "512", "0.0263215", "0.21", "0.32"), ("klsoap", "2048", "0.00131607", "0.38", "0.57"),
             ("klsoap", "1024", "0.00173205", "0.21", "0.32"), ("klsoap", "512", "0.00227951", "0.22", "0.33")]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return load_module(SCRIPT, "p4_check")


@pytest.fixture(autouse=True)
def stand_ins(P, tmp_path, monkeypatch):
    real = dict(make_figures=P.make_figures, committed=P.committed)
    monkeypatch.setattr(P, "UPPER_TSV", tmp_path / "p4_upper_runs.tsv")
    monkeypatch.setattr(P, "committed", lambda repo, path: True)
    monkeypatch.setattr(P.P3, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(P, "make_figures", lambda *a: {})
    return real


def rid3(m, b, job, tag):
    return f"exp01-pilot-P3-r1_{m}_B{b}_ot1_s101_j{job}_{tag}"


def rid4(m, b, job, tag):
    return f"exp01-pilot-P4_{m}_B{b}_ot1_s101_j{job}_{tag}"


def cmd_line(n, row, tag=None):
    """The line p4_upper.sbatch prints before run n of a run-list row: the train.py command quoted as printf %q does
    (shlex.join gives the same text for these arguments); tag replaces the row's tag (a rerun)."""
    m, b, lr, row_tag, seqs, precision, compile_, est, cap = row
    tag = tag or row_tag
    argv = ["/ocean/projects/x/envs/soap/bin/python", "scripts/train.py", "--optimizer", m, "--lr", lr,
            "--global-batch", b, "--micro-batch", "32", "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag",
            tag, "--experiment", "exp01", "--role", "pilot", "--wandb-group", "exp01-pilot-P4", "--eval-seqs", seqs,
            "--eval-precision", precision, "--eval-compile" if compile_ == "on" else "--no-eval-compile"]
    return f"cmd {n} {tag} {shlex.join(argv)}"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + "\n")


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def p3_cell_runs(m, b):
    """(tag, round, job, shift) of the valid centre-LR runs of a P3 cell, as in P3: the round-1 run, its _r2 repeat
    where the centre is the P2 LR, and the round-2 centre run (the reference)."""
    c = CENTRE[(m, b)]
    runs = [(f"lr{c}", 1, R1_JOBS[(m, b)], 0.002)]
    if c == P2_LR[m]:
        runs.append((f"lr{c}_r2", 1, R1_JOBS[(m, b)], 0.004))
    return runs + [(f"lr{c}_c", 2, P3_R2_JOBS[m], 0.0)]


class World:
    """Synthetic P3 copies (--p3-dir, --p3-verdict), P4 outputs (--in-dir) and a repository root (--repo)."""

    def __init__(self, P, root, ranges=None, amplitude=None, extra4096=1.5, base=None):
        self.P, self.root = P, root
        self.p3_dir, self.in_dir, self.repo = root / "p3", root / "p4", root / "repo"
        self.results = self.repo / "experiments" / "exp01_pilot" / "results"
        self.decisions = self.repo / "experiments" / "exp01_pilot" / "p4_user_decisions.tsv"
        self.ranges = dict({s: 0.001 for s in SETTINGS}, **{"all fp32": 0.0}, **(ranges or {}))
        self.base = base or {s: 0.0005 * i for i, s in enumerate(SETTINGS)}
        self.base["256 bf16"] = 0.0  # the J-eval 256 bf16 value equals the P3 curve at the same step
        self.amplitude = amplitude or {}
        self.extra4096 = extra4096
        self.v1_bump = {}
        self.sacct = ["JobID|JobName|State|ExitCode|Elapsed|NodeList"]
        self.write_p3()

    def curve(self, m, b, u, shift=0.0, cell=None):
        S = S_K_N[b][0]
        v = 3.5 + self.amplitude.get((m, b), 3.0) * math.exp(-5 * u / S) + CELL_SHIFT[cell or (m, b)] + shift
        return v + (self.extra4096 if b == 4096 else 0.0)

    def points(self, m, b, loss, seqs=256, precision="bf16"):
        T = self.P.T
        S = S_K_N[b][0]
        pts = T.token_points(S * b * 1024, b * 1024)
        return [{"kind": "point", "step": u, "tokens": u * b * 1024, "k_first": ks[0], "k_last": ks[-1],
                 "val/loss": loss(u), "eval_seqs": seqs, "eval_precision": precision, "nonfinite_fields": []}
                for u, ks in sorted(pts.items())]

    def write_p3(self):
        cells = {}
        for ci, (m, b) in enumerate(CELLS):
            S = S_K_N[b][0]
            runs = []
            for tag, rnd, job, shift in p3_cell_runs(m, b):
                rid = rid3(m, b, job, tag)
                write_jsonl(self.p3_dir / "ckpt" / rid / "eval_curve.jsonl",
                            self.points(m, b, lambda u: self.curve(m, b, u, shift)))
                norms = 1.0 + 0.1 * ci + 0.01 * (np.arange(S) % 7)
                norms[:20] = 5.0  # warmup updates 1-20
                np.save(self.p3_dir / "ckpt" / rid / "grad_norms.npy", norms.astype(np.float32))
                write_json(self.p3_dir / "ledger" / f"{rid}.json",
                           dict(run_id=rid, horizon_steps=S, grad_norms_first_step=1, protocol_revision=P3_COMMIT,
                                final_val_loss_full_fp32=self.curve(m, b, S, shift) - 0.01))
                runs.append(dict(run_id=rid, tag=tag, lr=CENTRE[(m, b)], round=rnd, origin_round=rnd, job=job,
                                 replaced_by=None, **{"class": "valid"}))
            cells[f"{m} B{b}"] = {"round2": {"centre": CENTRE[(m, b)]}, "runs": runs}
        self.p3_verdict = self.root / "p3_verdict.json"
        write_json(self.p3_verdict, {"cells": cells})

    def jeval_loss(self, m, b, k, setting):
        N = S_K_N[b][2]
        bump = self.ranges[setting] if (m, b, k) == ("adamw", 16, 7) else 0.0
        return self.curve(m, b, k * N) + self.base[setting] + bump + self.v1_bump.get((m, b, k, setting), 0.0)

    def jeval(self, drop=0):
        part1, part2 = [], []
        for m in METHODS:
            for b in (16, 256):
                rid = rid3(m, b, P3_R2_JOBS[m], f"lr{CENTRE[(m, b)]}_c")
                N = S_K_N[b][2]
                for k in range(1, 11):
                    for s in SETTINGS:
                        size, prec = s.split()
                        part1.append(dict(run_id=rid, step=k * N, size=size, precision=prec, compile=False,
                                          eval_seqs=DEV_SEQS if size == "all" else int(size), tf32=prec == "bf16",
                                          loss=self.jeval_loss(m, b, k, s), nonfinite_fields=[]))
                for size in ("2048", "all"):
                    for prec in ("bf16", "fp32"):
                        part2.append(dict(run_id=rid, step=5 * N, size=size, precision=prec, compile=True,
                                          eval_seqs=DEV_SEQS if size == "all" else int(size), tf32=prec == "bf16",
                                          loss=self.jeval_loss(m, b, 5, f"{size} {prec}") + 1e-4,
                                          nonfinite_fields=[]))
        write_jsonl(self.in_dir / f"jeval_{JEVAL}.jsonl", part1[:len(part1) - drop])
        write_jsonl(self.in_dir / f"jeval_compile_{JEVAL}.jsonl", part2)
        self.job(JEVAL, "exp01-P4-jeval", "01:30:00")

    def job(self, job, name, elapsed, lines=()):
        log = self.in_dir / "slurm" / f"{name}-{job}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join([f"job {job} on w001, commit {COMMIT}", *lines]) + "\n")
        self.sacct.append(f"{job}|{name}|COMPLETED|0:0|{elapsed}|w001")
        (self.in_dir / "sacct.txt").write_text("\n".join(self.sacct) + "\n")

    def reeval(self, setting, low=False):
        size, prec, comp = setting.split()
        lines = []
        for m in METHODS:
            rid = rid3(m, 4096, P3_R2_JOBS[m], f"lr{CENTRE[(m, 4096)]}_c")
            for k in range(1, 19):
                loss = self.curve(m, 4096, 8 * k) + self.base[f"{size} {prec}"] - (3.0 if low else 0.0)
                lines.append(dict(run_id=rid, step=8 * k, size=size, precision=prec, compile=comp == "on",
                                  loss=loss, nonfinite_fields=[]))
        write_jsonl(self.in_dir / f"reeval4096_{REEVAL}.jsonl", lines)
        self.job(REEVAL, "exp01-P4-reeval4096", "00:30:00")

    def upper(self, rows, extra=None, status=None, seqs=256, precision="bf16"):
        """The upper-end runs of the run list: ledgers, curves (point evaluations with seqs and precision), gradient
        norms, job logs (the cmd line from the row, then the exit line). extra[(m, B)] raises a curve (a failing run);
        status[(m, B)] gives a ledger status other than complete."""
        for m in METHODS:
            job, lines = UPPER_JOBS[m], []
            for n, r in enumerate([r for r in rows if r[0] == m], 1):
                b, tag = int(r[1]), r[3]
                S = S_K_N[b][0]
                rid = rid4(m, b, job, tag)
                add = (extra or {}).get((m, b), 0.0)
                loss = lambda u: self.curve(m, b, u, add, cell=(m, 256))
                write_jsonl(self.in_dir / "ckpt" / rid / "eval_curve.jsonl", self.points(m, b, loss, seqs, precision))
                norms = np.full(S, 1.5)
                norms[:20] = 3.0 + n
                np.save(self.in_dir / "ckpt" / rid / "grad_norms.npy", norms.astype(np.float32))
                st = (status or {}).get((m, b), "complete")
                rec = {k: f"value of {k}" for k in self.P.T.REQUIRED_AT_START}
                rec.update(run_id=rid, protocol_revision=COMMIT, method=m, global_sequences=b, slurm_job_id=job,
                           status=st, horizon_steps=S, grad_norms_first_step=1, nonfinite_fields=[],
                           failure_reason=None if st == "complete" else "non-finite loss at step 9",
                           final_val_loss_full_fp32=loss(S) - 0.01 if st == "complete" else None,
                           throughput=dict(steps_done=S if st == "complete" else 9, first_train_loss=10.9,
                                           final_train_loss=loss(S), peak_vram_reserved_gb=26.1))
                write_json(self.in_dir / "ledger" / f"{rid}.json", rec)
                lines += [cmd_line(n, r), f"run {n} {tag} {m} exit 0"]
            self.job(job, f"exp01-P4-upper-{m}", "00:45:00", lines)

    def decide(self, **values):
        self.decisions.parent.mkdir(parents=True, exist_ok=True)
        self.decisions.write_text("key\tvalue\tdecided_at\tnote\n" + "".join(
            f"{k}\t{v}\t2026-10-21 10:00 EDT\ttest\n" for k, v in values.items()))


def run_stage(P, w, tmp_path, capsys, stage, jobs, out=None, commit=ANALYSIS):
    """Runs a stage; returns (exit code, the JSON written: the final name, or else the decide name, text)."""
    out_dir = out or (w.results if stage == 1 else tmp_path / f"out{stage}")
    code = P.main(["--stage", str(stage), "--jobs", *jobs, "--commit", commit, "--in-dir", str(w.in_dir),
                   "--p3-dir", str(w.p3_dir), "--p3-verdict", str(w.p3_verdict), "--p2-verdict", str(P2_VERDICT),
                   "--user-decisions", str(w.decisions), "--repo", str(w.repo), "--out-dir", str(out_dir),
                   "--fig-dir", str(tmp_path / f"figs{stage}")])
    text = capsys.readouterr().out
    names = {1: "p4_stage1.json", 2: "p4_upper4096.json", 3: "p4_verdict.json"}
    path = out_dir / names[stage]
    if not path.exists():
        path = out_dir / names[stage].replace(".json", f"_decide_{commit[:7]}.json")
    return code, json.loads(path.read_text()) if path.exists() else None, text


def expected_delta(w):
    """README step 1: per reference run (loss at the first point at >= 20% - at >= 30% of the horizon tokens) / the
    number of intervals between them; the minimum over the 8 runs. Points k = 40 and 60 at B = 16 and 256."""
    out = []
    for m in METHODS:
        for b in (16, 256):
            S = S_K_N[b][0]
            u40, u60 = -(-40 * S // 200), -(-60 * S // 200)
            out.append((w.curve(m, b, u40) - w.curve(m, b, u60)) / 20)
    return min(out)


# ----------------------------------------------------------------------------- T2: step 1

def test_t2_p3_setting_chosen(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.jeval()
    code, st1, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    assert code == 0 and ev["chosen"] == "256 bf16" and not ev["needs_compile_decision"]
    assert ev["delta"]["value"] == pytest.approx(expected_delta(w)) and ev["delta"]["value"] > 0.001
    assert ev["ranges"]["256 bf16"] == pytest.approx(0.001) and ev["ranges"]["all fp32"] == 0
    assert ev["passes_3_10_alone"]["256 bf16"] and ev["ranges_3_10"]["256 bf16"] == pytest.approx(0.0)
    p = ev["delta"]["per_run"]["adamw B16"]
    assert (p["p1"]["step"], p["p1"]["k"], p["p2"]["step"], p["p2"]["k"]) == (8170, 40, 12254, 60)
    assert all(c["diff"] == pytest.approx(1e-4) for c in ev["compile_diffs"]) and len(ev["compile_diffs"]) == 32
    agree = ev["agreement"]["rows"]  # B16 k = 1 and B256 k = 1, 2 coincide with point evaluations
    assert sorted((r["batch"], r["k"]) for r in agree if r["run_id"].startswith("exp01-pilot-P3-r1_adamw")) == [
        (16, 1), (256, 1), (256, 2)] and all(r["diff"] == pytest.approx(0, abs=1e-12) for r in agree)
    assert out.splitlines()[-1] == "P4 stage 1: OK (chosen 256 bf16, compile off)"


@pytest.mark.parametrize("ranges, chosen, code", [
    ({"256 bf16": 0.03, "256 fp32": 0.03, "1024 bf16": 0.03, "1024 fp32": 0.005}, "1024 fp32", 0),
    ({s: 0.03 for s in SETTINGS[:4]} | {"2048 bf16": 0.005}, "2048 bf16", 1),
    ({"256 bf16": 0.03, "256 fp32": 0.005, "1024 bf16": 0.004}, "256 fp32", 0),  # cost order, not the smallest range
    ({s: 0.03 for s in SETTINGS[:7]}, "all fp32", 1)])  # the reference itself (d = 0): size all -> compile
def test_t2_choice(P, tmp_path, capsys, ranges, chosen, code):
    w = World(P, tmp_path, ranges=ranges)
    w.jeval()
    got, _, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    assert (got, ev["chosen"]) == (code, chosen)
    if code:
        assert ev["needs_compile_decision"] and "compile" in out.splitlines()[-1]


def test_t2_none_passes(P, tmp_path, capsys):
    """delta <= 0 (flat curves between 20 and 30%): no setting passes, not even the reference (range 0 < delta
    fails)."""
    w = World(P, tmp_path, amplitude={(m, b): 0.0 for m in METHODS for b in (16, 256)})
    w.jeval()
    code, _, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    assert code == 1 and ev["delta"]["value"] == 0 and ev["chosen"] is None
    assert "no setting passes" in out.splitlines()[-1]


def test_t2_smaller_drop_sets_delta(P, tmp_path, capsys):
    w = World(P, tmp_path, amplitude={("soap", 256): 1.5})
    w.jeval()
    run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    S = 2553
    want = 1.5 * (math.exp(-5 * 511 / S) - math.exp(-5 * 766 / S)) / 20
    assert ev["delta"]["value"] == pytest.approx(want) == pytest.approx(expected_delta(w))


@pytest.mark.parametrize("case", ["missing row", "non-finite", "extra job name", "repeated job"])
def test_t2_incomplete_input_exit_3(P, tmp_path, capsys, case):
    w = World(P, tmp_path)
    w.jeval(drop=1 if case == "missing row" else 0)
    jobs = [JEVAL]
    if case == "non-finite":
        path = w.in_dir / f"jeval_{JEVAL}.jsonl"
        lines = path.read_text().splitlines()
        row = json.loads(lines[5])
        row.update(loss=None, nonfinite_fields=["loss"])
        lines[5] = json.dumps(row)
        path.write_text("\n".join(lines) + "\n")
    elif case == "extra job name":
        w.job("123", "exp01-P4-something", "00:01:00")
        jobs.append("123")
    elif case == "repeated job":
        w.job("124", "exp01-P4-jeval", "00:01:00")
        jobs.append("124")
    with pytest.raises(P.ScriptError):
        run_stage(P, w, tmp_path, capsys, 1, jobs)
    assert not (w.results / "p4_eval.json").exists()


# ----------------------------------------------------------------------------- T3: step 2

def synthetic_cells(P, special=None):
    """12 cells x 2 runs; warmup updates 1-20 at 1e6 in every run (excluded); after the warmup each cell pools
    1..1000 (run a 1..500, run b 501..1000), special cells 2 x that."""
    p3 = {}
    for m in METHODS:
        for b in (16, 256, 4096):
            factor = 2.0 if (m, b) == special else 1.0
            runs = []
            for name, values in (("a", np.arange(1, 501)), ("b", np.arange(501, 1001))):
                norms = np.concatenate([np.full(20, 1e6), factor * values]).astype(np.float64)
                runs.append(dict(run_id=f"{m}{b}{name}", norms=norms, first=1))
            p3[(m, b)] = runs
    return p3


def test_t3_tau(P):
    tau = P.step2(synthetic_cells(P, special=("soap", 4096)))
    # numpy linear quantile of 2 x (1..1000) at 0.999: position 998.001 -> 1998 + 0.001 x 2.
    assert tau["value"] == pytest.approx(1998.002) and tau["cell"] == "soap B4096"
    assert tau["cells"]["adamw B16"]["quantiles"]["q0.999"] == pytest.approx(999.001)
    assert tau["set_by"] == [dict(run_id="soap4096b", update=20 + 499, norm=1998.0),
                             dict(run_id="soap4096b", update=20 + 500, norm=2000.0)]
    f = tau["firing"]["soap B4096"]
    assert f["x1"]["cell"]["after_warmup"]["fired"] == 1 and f["x1"]["cell"]["after_warmup"]["n"] == 1000
    assert f["x1"]["cell"]["after_warmup"]["shrink_min"] == pytest.approx(1998.002 / 2000)
    assert f["x0.5"]["cell"]["after_warmup"]["fired"] == 501 and f["x2"]["cell"]["after_warmup"]["fired"] == 0
    assert f["x1"]["cell"]["during_warmup"] == dict(n=40, fired=40, rate=1.0, shrink_min=pytest.approx(1998.002 / 1e6),
                                                    shrink_mean=pytest.approx(1998.002 / 1e6))
    assert f["x1"]["runs"]["soap4096a"]["after_warmup"]["fired"] == 0


def test_t3_warmup_excluded(P):
    """Without the exclusion every cell's 0.999 quantile would be 1e6."""
    tau = P.step2(synthetic_cells(P))
    assert tau["value"] == pytest.approx(999.001) and tau["cell"] == "adamw B16"  # ties: the first cell


# ----------------------------------------------------------------------------- T4: step 3

def test_t4_targets_v1_v2_sigma_m(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.jeval()
    code, st1, _ = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    v = st1["values"]
    for s in SETTINGS:  # the highest of the 8 reference runs at checkpoints 3, 5, 10 (klsoap B256 has the top shift)
        for p, k in (("0.15", 3), ("0.25", 5), ("0.5", 10)):
            want = max(w.jeval_loss(m, b, k, s) for m in METHODS for b in (16, 256))
            assert v["targets"][s][p] == pytest.approx(want)
    assert code == 0 and v["v1"]["256 bf16"]["passes"] and v["v2"]["passes"]
    # sigma_m: cross-job pairs only, reach = the first point at or below the P3-setting primary target.
    t3 = v["targets"]["256 bf16"]["0.25"]
    T = P.T

    def reach_step(m, b, shift):
        S = S_K_N[b][0]
        return next(u for u in T.token_point_steps(S * b * 1024, b * 1024) if w.curve(m, b, u, shift) <= t3)

    for m in METHODS:
        rel = []
        for b in (16, 256):
            ref = reach_step(m, b, 0.0)
            for tag, rnd, _, shift in p3_cell_runs(m, b):
                if rnd == 1:
                    s1 = reach_step(m, b, shift)
                    rel.append(abs(s1 - ref) / min(s1, ref))
        assert v["sigma_m"][m] == pytest.approx(max(rel))
    # m_m: last point at or before S - K, cross-job pairs at B = 256 and 4096 (shifts 0.002 and 0.004): the _r2 run
    # of a P2-LR centre gives 0.004; same-job pairs (0.002 apart) are recorded only.
    assert v["m_m"] == dict(adamw=pytest.approx(0.004), soap=pytest.approx(0.004), muon=pytest.approx(0.004),
                            klsoap=pytest.approx(0.004))
    same = [p for p in v["pairs"] if p["kind"] == "same-job" and p["scale"] == "m"]
    assert same and all(p["value"] == pytest.approx(0.002) for p in same)


def test_t4_v1_fails(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.v1_bump[("muon", 256, 1, "256 bf16")] = -10.0  # checkpoint 1 below target(0.15)
    w.jeval()
    code, st1, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    assert code == 1 and not st1["values"]["v1"]["256 bf16"]["passes"] and "V1 failed" in out.splitlines()[-1]


def test_t4_v2_fails(P, tmp_path, capsys):
    """A round-1 run that never gets down to the P3-setting primary target before S - K."""
    w = World(P, tmp_path)
    rid = rid3("soap", 16, R1_JOBS[("soap", 16)], "lr1e-3")
    path = w.p3_dir / "ckpt" / rid / "eval_curve.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for x in lines:
        x["val/loss"] += 2.0
    write_jsonl(path, lines)
    w.jeval()
    code, st1, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    assert code == 1 and not st1["values"]["v2"]["runs"][rid]["reached"] and "V2 failed" in out.splitlines()[-1]
    assert st1["values"]["sigma_m"]["soap"] is None  # that run never reaches: no sigma_m


def test_t4_reach(P):
    pts = [(10, 5.0), (20, 4.5), (30, 4.0), (40, 3.9)]
    assert P.reach(pts, 4.0) == dict(reached=True, step=30, above=20, first_point=False)
    assert P.reach(pts, 6.0)["first_point"] is True
    assert P.reach(pts, 3.0) == dict(reached=False, step=None, above=40, first_point=False, censored_at=40)
    assert P.reach(pts, 4.0, end=25)["reached"] is False


# ----------------------------------------------------------------------------- T5: stages 2 and 3

def stage1_ok(P, w, tmp_path, capsys):
    w.jeval()
    code, _, out = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    assert code == 0, out


def primary_target(w):
    """target(0.25) in the P3 setting: the highest J-eval 256 bf16 loss of the 8 reference runs at checkpoint 5."""
    return max(w.jeval_loss(m, b, 5, "256 bf16") for m in METHODS for b in (16, 256))


def tsv_rows(path):
    return [tuple(x.split("\t")) for x in path.read_text().splitlines() if not x.startswith("#")]


def test_t5_b4096_fails_run_list_written(P, tmp_path, capsys):
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    v = res["values"]
    assert code == 0 and not v["b4096"]["passes"] and v["b4096"]["source"] == "P3 curves"
    rows = tsv_rows(P.UPPER_TSV)
    assert [(r[0], r[1], r[2], r[7], r[8]) for r in rows] == UPPER_256
    assert all(r[3] == f"lr{r[2]}_B{r[1]}" and r[4:7] == ("256", "bf16", "off") for r in rows)
    assert P.UPPER_TSV.read_text().splitlines()[0] == f"# written_by p4_check.py {ANALYSIS}"
    b = v["budget"]
    assert b["use_su"]["total"] == pytest.approx(3.0) and b["planned_su"] == pytest.approx(6.44)
    assert "upper-end run list written (12 rows" in out.splitlines()[-1]


def test_t5_margin(P, tmp_path, capsys):
    """B = 4096 passes without the margin but not with it: the target minus m_m (0.004) decides."""
    w = World(P, tmp_path, extra4096=0.0)
    target = primary_target(w)
    # Lift every B = 4096 curve so that its lowest point up to update 144 sits 0.002 below the target (before stage 1:
    # the B = 4096 pairs enter m_m, which is then 0.004 from B = 256).
    for m in METHODS:
        for tag, _, job, shift in p3_cell_runs(m, 4096):
            path = w.p3_dir / "ckpt" / rid3(m, 4096, job, tag) / "eval_curve.jsonl"
            lines = [json.loads(x) for x in path.read_text().splitlines()]
            low = min(x["val/loss"] for x in lines if x["step"] <= 144)
            for x in lines:
                x["val/loss"] += target - 0.002 - low
            write_jsonl(path, lines)
    stage1_ok(P, w, tmp_path, capsys)
    code, res, _ = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    m4096 = res["values"]["b4096"]["methods"]
    assert code == 0 and not res["values"]["b4096"]["passes"]
    assert all(not r["passes"] and r["min_loss_to_end"] == pytest.approx(target - 0.002)
               for v in m4096.values() for r in v["runs"].values())


def test_t5_b4096_passes_at_exactly_s_minus_k(P, tmp_path, capsys):
    """Every B = 4096 run reaches target - m_m first at update 144 = S - K (included): U = 4096, no run list; at 145 it
    would not count."""
    w = World(P, tmp_path, extra4096=0.0)
    target = primary_target(w)
    for m in METHODS:
        for tag, _, job, shift in p3_cell_runs(m, 4096):
            path = w.p3_dir / "ckpt" / rid3(m, 4096, job, tag) / "eval_curve.jsonl"
            lines = [json.loads(x) for x in path.read_text().splitlines()]
            for x in lines:
                x["val/loss"] = target - 0.01 if x["step"] == 144 else target + 1.0
            write_jsonl(path, lines)
    stage1_ok(P, w, tmp_path, capsys)
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    assert code == 0 and res["values"]["b4096"]["passes"] and res["values"]["upper_end"] == 4096
    assert not P.UPPER_TSV.exists() and "U = 4096" in out.splitlines()[-1]
    assert P.passes_margin([(145, 0.0)], 1.0, 0.0, 144)["passes"] is False


def test_t5_reevaluated_centre_runs_pass(P, tmp_path, capsys):
    w = World(P, tmp_path, ranges={"256 bf16": 0.05})  # 256 bf16 fails: 256 fp32 is chosen
    stage1_ok(P, w, tmp_path, capsys)
    w.reeval("256 fp32 off", low=True)
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL, REEVAL])
    assert code == 1 and res["values"]["b4096"]["source"] == "re-evaluation" and res["values"]["b4096"]["passes"]
    assert "spec 4-1b" in out.splitlines()[-1] and not P.UPPER_TSV.exists()


def test_t5_reevaluated_centre_run_fails(P, tmp_path, capsys):
    w = World(P, tmp_path, ranges={"256 bf16": 0.05})
    stage1_ok(P, w, tmp_path, capsys)
    w.reeval("256 fp32 off")
    code, res, _ = run_stage(P, w, tmp_path, capsys, 2, [JEVAL, REEVAL])
    rows = tsv_rows(P.UPPER_TSV)
    assert code == 0 and not res["values"]["b4096"]["passes"] and {r[5] for r in rows} == {"fp32"}


def test_t5_budget_stop(P, tmp_path, capsys):
    """6a Q1: use (sacct) + 2 x the estimates > 16 SU stops before the run list."""
    w = World(P, tmp_path)
    w.jeval()
    w.sacct[-1] = w.sacct[-1].replace("01:30:00", "05:00:00")  # J-eval used 10 SU; + 6.44 > 16
    (w.in_dir / "sacct.txt").write_text("\n".join(w.sacct) + "\n")
    code, _, _ = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    assert code == 0
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    assert code == 1 and "budget_over_16" in out.splitlines()[-1] and not P.UPPER_TSV.exists()
    assert res["values"]["budget"]["total_su"] == pytest.approx(16.44) and res["values"]["verdict"] == "DECIDE"
    assert not (tmp_path / "out2" / "p4_upper4096.json").exists()


@pytest.mark.parametrize("case", ["no file", "compile undecided", "v1 not accepted"])
def test_t5_missing_decision(P, tmp_path, capsys, case):
    ranges = {s: 0.03 for s in SETTINGS[:4]} | {"2048 bf16": 0.005} if case != "v1 not accepted" else None
    w = World(P, tmp_path, ranges=ranges)
    if case == "v1 not accepted":
        w.v1_bump[("muon", 256, 1, "256 bf16")] = -10.0
    w.jeval()
    assert run_stage(P, w, tmp_path, capsys, 1, [JEVAL])[0] == 1
    if case == "compile undecided":
        w.decide(accept_v1="yes")
    elif case == "v1 not accepted":
        w.decide(accept_v1="no")
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    assert code == 1 and res["values"]["missing"] and "USER DECISION NEEDED" in out.splitlines()[-1]
    assert not (tmp_path / "out2" / "p4_upper4096.json").exists()  # only the decide name (review item 2)
    assert ("accept_v1" if case == "v1 not accepted" else "compile") in out.splitlines()[-1]


def test_t5_committed_values_differ(P, tmp_path, capsys):
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    path = w.results / "p4_eval.json"
    data = json.loads(path.read_text())
    data["values"]["delta"]["value"] += 1e-9
    path.write_text(json.dumps(data))
    with pytest.raises(P.ScriptError, match="differ from the values computed again"):
        run_stage(P, w, tmp_path, capsys, 2, [JEVAL])


def full_run(P, w, tmp_path, capsys, extra=None, status=None, decide=None):
    stage1_ok(P, w, tmp_path, capsys)
    assert run_stage(P, w, tmp_path, capsys, 2, [JEVAL])[0] == 0
    w.upper(tsv_rows(P.UPPER_TSV), extra=extra, status=status)
    if decide:
        w.decide(**decide)
    return run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])


@pytest.mark.parametrize("failing, upper_b", [((), 2048), ((512,), 256), ((512, 1024), 256), ((2048,), 1024),
                                              ((1024, 512), 256)])
def test_t5_monotone_rule(P, tmp_path, capsys, failing, upper_b):
    """512 fails, 1024 passes -> 256; all pass -> 2048; only 2048 fails -> 1024 (2048 alone passing gives 256)."""
    w = World(P, tmp_path)
    extra = {("klsoap", b): 2.0 for b in failing}
    code, res, out = full_run(P, w, tmp_path, capsys, extra=extra)
    v = res["values"]
    assert code == 0 and v["upper_end"] == upper_b and out.splitlines()[-1] == "P4: COMPLETE"
    assert {b: v["b_states"][str(b)] for b in (512, 1024, 2048)} == {
        b: "fail" if b in failing else "pass" for b in (512, 1024, 2048)}
    assert v["w_over_s_minus_k"]["value"] == pytest.approx(20 / (S_K_N[upper_b][0] - S_K_N[upper_b][1]))


def test_t5_diverged_run(P, tmp_path, capsys):
    """6a Q6: a diverged upper-end run leaves its B and U open (exit 1) until the user decides."""
    w = World(P, tmp_path)
    code, res, out = full_run(P, w, tmp_path, capsys, status={("muon", 1024): "diverged"})
    v = res["values"]
    assert code == 1 and v["upper_end"] is None and v["b_states"]["1024"] == "pending"
    assert "without a decision" in out.splitlines()[-1]
    rid = rid4("muon", 1024, UPPER_JOBS["muon"], "lr0.034641_B1024")
    w.decide(**{f"upper_run_{rid}": "fails_b"})
    # The analysis after the decision writes the final name in the same directory (review item 2).
    code, res, _ = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()], commit="b" * 40)
    assert code == 0 and res["values"]["upper_end"] == 512 and res["values"]["b_states"]["1024"] == "fail"


def test_t5_rerun_replaces(P, tmp_path, capsys):
    w = World(P, tmp_path)
    full_run(P, w, tmp_path, capsys, status={("soap", 2048): "diverged"},
             decide={f"upper_run_{rid4('soap', 2048, UPPER_JOBS['soap'], 'lr0.003_B2048')}": "rerun"})
    rid = rid4("soap", 2048, RERUN, "lr0.003_B2048_rerun")
    S = S_K_N[2048][0]
    loss = lambda u: w.curve("soap", 2048, u, cell=("soap", 256))
    write_jsonl(w.in_dir / "ckpt" / rid / "eval_curve.jsonl", w.points("soap", 2048, loss))
    np.save(w.in_dir / "ckpt" / rid / "grad_norms.npy", np.full(S, 1.5, dtype=np.float32))
    rec = {k: "x" for k in P.T.REQUIRED_AT_START}
    rec.update(run_id=rid, protocol_revision=COMMIT, method="soap", global_sequences=2048, slurm_job_id=RERUN,
               status="complete", horizon_steps=S, grad_norms_first_step=1, nonfinite_fields=[],
               final_val_loss_full_fp32=loss(S), throughput=dict(steps_done=S, first_train_loss=10.0,
                                                                  final_train_loss=4.0, peak_vram_reserved_gb=26.0))
    write_json(w.in_dir / "ledger" / f"{rid}.json", rec)
    row = next(x for x in tsv_rows(P.UPPER_TSV) if x[:2] == ("soap", "2048"))
    w.job(RERUN, "exp01-P4-rerun-soap", "00:20:00",
          [cmd_line(1, row, "lr0.003_B2048_rerun"), "run 1 lr0.003_B2048_rerun soap exit 0"])
    code, res, _ = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values(), RERUN], out=tmp_path / "o3")
    v = res["values"]
    replaced = next(r for r in v["upper_runs"] if r["tag"] == "lr0.003_B2048")
    assert code == 0 and v["upper_end"] == 2048 and replaced["replaced_by"] == rid


def test_t5_failed_check_of_a_valid_run(P, tmp_path, capsys):
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    w.upper(tsv_rows(P.UPPER_TSV))
    rid = rid4("adamw", 512, UPPER_JOBS["adamw"], "lr0.000740083_B512")
    path = w.in_dir / "ledger" / f"{rid}.json"
    rec = json.loads(path.read_text())
    rec["throughput"]["peak_vram_reserved_gb"] = 70.01
    write_json(path, rec)
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    assert code == 1 and out.splitlines()[-1].startswith("P4: FAIL") and "70 GiB" in out.splitlines()[-1]


# ----------------------------------------------------------------------------- T6: knee

def r(step, above):
    return dict(reached=True, step=step, above=above, first_point=above is None)


@pytest.mark.parametrize("b1, b2, lin, sat", [(16, 256, 307.84, 13.31), (256, 512, 1465.61, 89.43),
                                              (256, 1024, 2147.70, 122.06), (256, 2048, 3218.78, 162.88),
                                              (256, 4096, 4925.48, 212.89)])
def test_t6_bcrit_thresholds(P, b1, b2, lin, sat):
    """README step 5: e >= 0.8 iff Bcrit >= 308 / 1,466 / 2,148 / 3,219 / 4,926 (these thresholds rounded up) and
    e <= 0.2 iff Bcrit <= 13 / 89 / 122 / 163 / 213 (README; rounded down, 162 and 212 at 2048 and 4096)."""
    assert P.bcrit_threshold(0.8, b1, b2) == pytest.approx(lin, abs=0.01)
    assert P.bcrit_threshold(0.2, b1, b2) == pytest.approx(sat, abs=0.01)


def test_t6_bracket_ends(P):
    s = P.segment(16, r(20000, 19800), 256, r(1250, 1240), 0.05)
    ln = math.log(16)
    assert s["e_min"] == pytest.approx(math.log(19800 / 1250) / ln)
    assert s["e_max"] == pytest.approx(math.log(20000 / 1240) / ln)
    assert s["delta_e"] == pytest.approx(2 * math.log(1.05) / ln) and s["e_above_1"] and not s["e_below_0"]


@pytest.mark.parametrize("segs, want", [
    ([(r(20000, 19800), r(1250, 1240)), (r(1250, 1240), r(312, 310))], "all linear-scaling"),
    ([(r(1000, 990), r(1000, 990)), (r(1000, 990), r(1000, 990))], "all saturation"),
    ([(r(20000, 19800), r(1250, 1240)), (r(1250, 1240), r(700, 690))], "passes"),
    ([(r(10000, 9000), r(1100, 1000)), (r(1100, 1000), r(360, 330))], "undetermined")])  # both straddle 0.8
def test_t6_outcomes(P, segs, want):
    bs = [(16, 256), (256, 1024)]
    out = [P.segment(b1, a, b2, c, 0.01) for (b1, b2), (a, c) in zip(bs, segs)]
    assert P.outcome(out) == want


def test_t6_e_below_0_one_segment_and_first_point(P):
    s = P.segment(16, r(1000, 990), 256, r(4000, 3990), 0.0)  # S grows with B
    assert s["e_below_0"] and s["e_max"] < 0 and P.outcome([s]) == "all saturation"  # U = 256: one segment
    first = P.segment(16, r(1000, 990), 256, dict(reached=True, step=13, above=None, first_point=True), 0.0)
    assert first["undetermined"] and first["e_min"] is None and "first point" in first["note"]
    assert P.outcome([first]) == "undetermined"
    cens = P.segment(16, r(1000, 990), 256, dict(reached=False, step=None, above=2553, first_point=False,
                                                 censored_at=2553), 0.0)
    assert cens["undetermined"] and "censored" in cens["note"]


def test_t6_knee_on_token_points(P):
    """Reach brackets on curves at train.py's 200 point steps; a sensitivity target that is not reached is censored."""
    T = P.T
    sources = {}
    for b in (16, 256, 1024):
        S, K, _ = S_K_N[b]
        steps = T.token_point_steps(S * b * 1024, b * 1024)
        assert len(steps) == 200 and steps[-1] == S
        sources[b] = dict(points=[(u, 5.0 - 2.0 * u / S) for u in steps], S=S, K=K, source="synthetic",
                          targets={"0.15": 4.7, "0.25": 4.5, "0.5": 2.5})
    k = P.knee("adamw", sources, 1024, 0.01)
    assert k["0.25"]["reaches"]["16"]["step"] == next(u for u in T.token_point_steps(40846 * 16 * 1024, 16 * 1024)
                                                      if 5.0 - 2.0 * u / 40846 <= 4.5)
    assert [(s["B1"], s["B2"]) for s in k["0.25"]["segments"]] == [(16, 256), (256, 1024)]
    assert k["0.25"]["outcome"] == "all linear-scaling"  # S(B) proportional to 1/B
    assert k["0.5"]["reaches"]["256"]["reached"] is False and k["0.5"]["outcome"] == "undetermined"


def test_t6_stage3_knee_and_records(P, tmp_path, capsys):
    w = World(P, tmp_path)
    code, res, _ = full_run(P, w, tmp_path, capsys)
    v = res["values"]
    assert code == 0 and v["upper_end"] == 2048 and set(v["knee"]) == set(METHODS)
    for m in METHODS:
        k = v["knee"][m]["0.25"]
        assert [(s["B1"], s["B2"]) for s in k["segments"]] == [(16, 256), (256, 2048)]
        assert [(s["B1"], s["B2"]) for s in k["chain"]] == [(16, 256), (256, 512), (512, 1024), (1024, 2048)]
    rec = next(iter(v["warmup_records"].values()))
    assert rec["warmup_grad_norm_max"] >= 4.0 and set(rec["firing"]) == {"x0.5", "x1", "x2"}
    assert len(v["last_point_minus_final"]) == 12 + 30 and v["criteria"][4]["verdict"] == "PASS"  # 30 P3 runs


# ----------------------------------------------------------------------------- figures and exit 3 as a script

def test_figures(P, tmp_path, capsys, stand_ins, monkeypatch):
    monkeypatch.setattr(P, "make_figures", stand_ins["make_figures"])
    w = World(P, tmp_path)
    w.jeval()
    code, st1, _ = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    figs = st1["figures"]
    assert code == 0
    assert [f["figure"] for f in figs] == ["p4_fig_a_eval_offsets", "p4_fig_b_grad_norms_tau"]
    assert all(f["text_problems"] == [] for f in figs), figs
    run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    w.upper(tsv_rows(P.UPPER_TSV))
    code, res, _ = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    figs = res["values"]["figures"]
    assert code == 0 and [f["figure"] for f in figs] == ["p4_fig_c_reach_vs_b"] and figs[0]["text_problems"] == []
    for name in ("p4_fig_a_eval_offsets", "p4_fig_b_grad_norms_tau"):
        assert (tmp_path / "figs1" / f"{name}.png").stat().st_size > 10_000
    assert (tmp_path / "figs3" / "p4_fig_c_reach_vs_b.csv").read_text().count("\n") > 5


def test_existing_output_exit_3(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.jeval()
    w.results.mkdir(parents=True)
    (w.results / "p4_eval.json").write_text("{}")
    with pytest.raises(SystemExit) as e:
        run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    assert e.value.code == 3 and (w.results / "p4_eval.json").read_text() == "{}"


def test_exit_3_as_a_script(P, tmp_path):
    w = World(P, tmp_path)
    w.jeval(drop=1)
    res = subprocess.run([sys.executable, str(SCRIPT), "--stage", "1", "--jobs", JEVAL, "--commit", ANALYSIS,
                          "--in-dir", str(w.in_dir), "--p3-dir", str(w.p3_dir), "--p3-verdict", str(w.p3_verdict),
                          "--repo", str(w.repo), "--out-dir", str(tmp_path / "o"), "--fig-dir", str(tmp_path / "f")],
                         capture_output=True, text=True)
    assert res.returncode == 3 and "rows missing" in res.stderr and not (tmp_path / "o").exists()


# ----------------------------------------------------------------------------- review of the implementation (6c)

def test_a_band_is_checkpoints_3_to_10(P, tmp_path, capsys):
    """(a) d large at checkpoints 1 and 2 (0.5) and small at 3-10: step 1 takes the band 3-10 only."""
    w = World(P, tmp_path)
    for m in METHODS:
        for b in (16, 256):
            for k in (1, 2):
                w.v1_bump[(m, b, k, "256 bf16")] = 0.5
    w.jeval()
    code, _, _ = run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    assert code == 0 and ev["chosen"] == "256 bf16" and ev["ranges"]["256 bf16"] == pytest.approx(0.001)
    assert ev["band"] == list(range(3, 11)) and {k.rsplit(" ", 1)[1] for k in ev["offsets"]["256 bf16"]} == {
        f"k{k}" for k in range(3, 11)}


def test_b_reference_reach_from_checkpoints(P, tmp_path, capsys):
    """(b) P-1 (a): the setting is not 256 bf16 (256 fp32 chosen), so the reference reach steps come from the J-eval
    checkpoints 1-10 in that setting (steps k x N); B = 4096 from the re-evaluated checkpoints."""
    w = World(P, tmp_path, ranges={"256 bf16": 0.05})
    w.jeval()
    assert run_stage(P, w, tmp_path, capsys, 1, [JEVAL])[0] == 0
    w.reeval("256 fp32 off")
    assert run_stage(P, w, tmp_path, capsys, 2, [JEVAL, REEVAL])[0] == 0
    w.upper(tsv_rows(P.UPPER_TSV), precision="fp32", extra={("soap", 2048): 2.0})
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, REEVAL, *UPPER_JOBS.values()])
    v = res["values"]
    assert code == 0 and v["setting"] == "256 fp32" and v["upper_end"] == 1024, out
    for m in METHODS:
        reaches = v["knee"][m]["0.25"]["reaches"]
        for b in ("16", "256"):
            assert reaches[b]["source"] == "J-eval checkpoints 1-10 (256 fp32, P-1 (a))"
            assert reaches[b]["step"] % S_K_N[int(b)][2] == 0 and reaches[b]["above"] % S_K_N[int(b)][2] == 0
        assert reaches["4096"]["source"] == "re-evaluated checkpoints 1-18 (256 fp32), above U"


def test_c_upper_end_4096(P, tmp_path, capsys):
    """(c) B = 4096 passes in the P3 setting: U = 4096 without upper-end runs; the knee uses the P3 4096 curve."""
    w = World(P, tmp_path, extra4096=-1.0)
    stage1_ok(P, w, tmp_path, capsys)
    code, res, _ = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    assert code == 0 and res["values"]["upper_end"] == 4096 and not P.UPPER_TSV.exists()
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL])
    v = res["values"]
    assert code == 0 and out.splitlines()[-1] == "P4: COMPLETE" and v["upper_end"] == 4096
    assert all(c["verdict"] == "PASS" for c in v["criteria"]) and v["upper_runs"] == []
    for m in METHODS:
        k = v["knee"][m]["0.25"]
        assert [(s["B1"], s["B2"]) for s in k["segments"]] == [(16, 256), (256, 4096)] and k["above_U"] == []
    assert v["w_over_s_minus_k"]["value"] == pytest.approx(20 / 144)


def test_d_not_complete_unless_every_criterion_passes(P, tmp_path, capsys):
    """(d) Criterion 3 not met (sigma_m of SOAP not computable: a round-1 run never reaches the target), V2 accepted:
    stage 3 waits for the user (exit 1), not P4: COMPLETE, although U and the knee are determined."""
    w = World(P, tmp_path)
    rid = rid3("soap", 16, R1_JOBS[("soap", 16)], "lr1e-3")
    path = w.p3_dir / "ckpt" / rid / "eval_curve.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for x in lines:
        x["val/loss"] += 2.0
    write_jsonl(path, lines)
    w.jeval()
    assert run_stage(P, w, tmp_path, capsys, 1, [JEVAL])[0] == 1
    w.decide(accept_v2="yes")
    assert run_stage(P, w, tmp_path, capsys, 2, [JEVAL])[0] == 0
    w.upper(tsv_rows(P.UPPER_TSV))
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    v = res["values"]
    assert code == 1 and v["verdict"] == "DECIDE" and v["upper_end"] == 2048
    assert [c["verdict"] for c in v["criteria"]] == ["PASS", "PASS", "FAIL", "PASS", "PASS"]
    assert "criterion 3" in out.splitlines()[-1] and "sigma_m not computable for soap" in out.splitlines()[-1]
    assert not (tmp_path / "out3" / "p4_verdict.json").exists()
    assert (tmp_path / "out3" / f"p4_verdict_decide_{ANALYSIS[:7]}.json").exists()


def test_e_undetermined_when_every_low_end_is_at_most_0_2(P):
    """(e) The other undetermined branch: e_min - delta_e <= 0.2 on every segment, not all saturation."""
    segs = [P.segment(16, r(2000, 1320), 256, r(1000, 500), 0.01),
            P.segment(256, r(1000, 500), 1024, r(406, 380), 0.01)]
    assert all(s["low"] <= 0.2 for s in segs) and any(s["high"] > 0.2 for s in segs)
    assert not all(s["high"] >= 0.8 for s in segs)
    assert P.outcome(segs) == "undetermined"


def test_f_decide_output_does_not_block_the_analysis_after_the_decision(P, tmp_path, capsys):
    """(f) Stage 2 stops at the 16 SU limit (decide name); after budget_over_16 = proceed the final name and the run
    list are written in the same directory; budget_over_16 = stop ends with exit 1, nothing final."""
    w = World(P, tmp_path)
    w.jeval()
    w.sacct[-1] = w.sacct[-1].replace("01:30:00", "05:00:00")
    (w.in_dir / "sacct.txt").write_text("\n".join(w.sacct) + "\n")
    assert run_stage(P, w, tmp_path, capsys, 1, [JEVAL])[0] == 0
    code, res, _ = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    out2 = tmp_path / "out2"
    assert code == 1 and (out2 / f"p4_upper4096_decide_{ANALYSIS[:7]}.json").exists()
    assert not (out2 / "p4_upper4096.json").exists() and not P.UPPER_TSV.exists()
    w.decide(budget_over_16="stop")
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL], commit="b" * 40)
    assert code == 1 and res["values"]["verdict"] == "STOP" and not (out2 / "p4_upper4096.json").exists()
    w.decide(budget_over_16="proceed")
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL], commit="c" * 40)
    b = res["values"]["budget"]
    assert code == 0 and (out2 / "p4_upper4096.json").exists() and len(tsv_rows(P.UPPER_TSV)) == 12
    assert b["over"] and b["decision"]["value"] == "proceed" and "budget_over_16 = proceed" in out.splitlines()[-1]


def test_g_use_from_sacct(P, tmp_path, capsys):
    """(g) P4 use is the sum over every exp01-P4- row of sacct (a J-eval submitted again counts); the --jobs total is
    recorded separately; other jobs are not counted."""
    w = World(P, tmp_path)
    w.jeval()
    w.sacct += ["50000009|exp01-P4-jeval|FAILED|1:0|00:30:00|w001",
                "49499999|exp01-P3-r2-soap|COMPLETED|0:0|01:00:00|w001"]
    (w.in_dir / "sacct.txt").write_text("\n".join(w.sacct) + "\n")
    assert run_stage(P, w, tmp_path, capsys, 1, [JEVAL])[0] == 0
    code, res, _ = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    use = res["values"]["budget"]["use_su"]
    assert code == 0 and use["total"] == pytest.approx(4.0) and use["jobs_listed_total"] == pytest.approx(3.0)
    assert [r["job"] for r in use["jobs"]] == ["50000001", "50000009"]


def test_tf32_recorded_and_checked(P, tmp_path, capsys):
    """Review item 5: the tf32 counts in p4_eval.json; a bf16 row without tf32 is no verdict."""
    w = World(P, tmp_path)
    w.jeval()
    run_stage(P, w, tmp_path, capsys, 1, [JEVAL])
    ev = json.loads((w.results / "p4_eval.json").read_text())["values"]
    assert ev["tf32"] == {"bf16 tf32=True": 8 * 10 * 4 + 16, "fp32 tf32=False": 8 * 10 * 4 + 16}
    path = w.in_dir / f"jeval_{JEVAL}.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    next(x for x in lines if x["precision"] == "bf16")["tf32"] = False
    write_jsonl(path, lines)
    with pytest.raises(P.ScriptError, match="unexpected tf32 state"):
        run_stage(P, w, tmp_path / "again", capsys, 1, [JEVAL], out=tmp_path / "again_out")


@pytest.mark.parametrize("seqs, precision", [(512, "bf16"), (256, "fp32")])
def test_upper_runs_in_the_chosen_setting(P, tmp_path, capsys, seqs, precision):
    """Review item 4: the upper-end point evaluations must use the chosen size and precision (exit 3 otherwise)."""
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    w.upper(tsv_rows(P.UPPER_TSV), seqs=seqs, precision=precision)
    with pytest.raises(P.ScriptError, match="the chosen setting is"):
        run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])


def upper_ready(P, w, tmp_path, capsys):
    """Stages 1 and 2 (B = 4096 fails: the 256 bf16 run list), then the upper-end runs with their job logs."""
    stage1_ok(P, w, tmp_path, capsys)
    assert run_stage(P, w, tmp_path, capsys, 2, [JEVAL])[0] == 0
    w.upper(tsv_rows(P.UPPER_TSV))


def edit_log(w, m, edit):
    log = w.in_dir / "slurm" / f"exp01-P4-upper-{m}-{UPPER_JOBS[m]}.out"
    log.write_text("\n".join(edit(log.read_text().splitlines())) + "\n")


MUON_1024 = "cmd 2 lr0.034641_B1024 "  # the cmd line of run 2 of the muon job


def test_cmd_lines_agree_with_the_run_list(P, tmp_path, capsys):
    """Review item 4 (compile): stage 3 reads every upper-end run's train.py command from its cmd line; all agree with
    the run list, the verdict is unchanged and the values are recorded."""
    w = World(P, tmp_path)
    upper_ready(P, w, tmp_path, capsys)
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    runs = res["values"]["upper_runs"]
    assert code == 0 and out.splitlines()[-1] == "P4: COMPLETE" and len(runs) == 12
    assert all(r["cmd"] == dict(lr=r["lr"], tag=r["tag"], eval_seqs="256", eval_precision="bf16", eval_compile="off")
               for r in runs)


@pytest.mark.parametrize("old, new, message", [
    ("--no-eval-compile", "--eval-compile", "eval_compile on (run list off)"),
    (" --no-eval-compile", "", "eval_compile None (run list off)"),
    ("--no-eval-compile", "--no-eval-compile --eval-compile", "eval_compile None (run list off)"),
    ("--eval-seqs 256", "--eval-seqs 512", "eval_seqs 512 (run list 256)"),
    ("--eval-precision bf16", "--eval-precision fp32", "eval_precision fp32 (run list bf16)"),
    ("--lr 0.034641", "--lr 0.0346410", "lr 0.0346410 (run list 0.034641)"),
    ("--run-tag lr0.034641_B1024", "--run-tag lr0.034641_B1024_x",
     "tag lr0.034641_B1024_x (run list lr0.034641_B1024)")],
    ids=["compile on", "no compile flag", "both compile flags", "eval-seqs", "eval-precision", "lr", "run-tag"])
def test_cmd_line_differs_exit_3(P, tmp_path, capsys, old, new, message):
    """Review item 4 (compile): a cmd line that differs from the run list in the compile flag (or in another compared
    option) is no verdict (exit 3)."""
    w = World(P, tmp_path)
    upper_ready(P, w, tmp_path, capsys)
    edit_log(w, "muon", lambda lines: [x.replace(old, new) if x.startswith(MUON_1024) else x for x in lines])
    with pytest.raises(P.ScriptError, match=re.escape(f"differs from p4_upper_runs.tsv: {message}")):
        run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])


@pytest.mark.parametrize("case, message", [
    ("no cmd line", "0 job-log lines 'cmd <n> lr0.034641_B1024 <command>'"),
    ("two cmd lines", "2 job-log lines 'cmd <n> lr0.034641_B1024 <command>'"),
    ("no job log", "0 job-log lines 'cmd <n> lr0.0455901_B2048 <command>'")])
def test_cmd_line_missing_exit_3(P, tmp_path, capsys, case, message):
    """Review item 4 (compile): a run with a ledger needs exactly one cmd line in its job log (a missing log has none,
    and run 1 is reported first), else no verdict (exit 3)."""
    w = World(P, tmp_path)
    upper_ready(P, w, tmp_path, capsys)
    if case == "no job log":
        (w.in_dir / "slurm" / f"exp01-P4-upper-muon-{UPPER_JOBS['muon']}.out").unlink()
    else:
        k = 0 if case == "no cmd line" else 2
        edit_log(w, "muon", lambda lines: [y for x in lines for y in [x] * (k if x.startswith(MUON_1024) else 1)])
    with pytest.raises(P.ScriptError, match=re.escape(message)):
        run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])


def test_run_not_started_needs_no_cmd_line(P, tmp_path, capsys):
    """A job stopped before its last run (no ledger, no cmd line, no exit line): that run is not checked on a cmd line;
    it stays incomplete and waits for the user's decision (exit 1)."""
    w = World(P, tmp_path)
    upper_ready(P, w, tmp_path, capsys)
    rid = rid4("muon", 512, UPPER_JOBS["muon"], "lr0.0263215_B512")
    (w.in_dir / "ledger" / f"{rid}.json").unlink()
    edit_log(w, "muon", lambda lines: [x for x in lines if "lr0.0263215_B512" not in x])
    code, res, out = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    run = next(r for r in res["values"]["upper_runs"] if r["run_id"] == rid)
    assert code == 1 and run["class"] == "incomplete" and run["cmd"] is None
    assert "without a decision" in out.splitlines()[-1]


def test_segments_above_u_recorded_only(P, tmp_path, capsys):
    """Review item 6: U = 1024 (2048 fails); the segments 1024 -> 2048 -> 4096 are recorded with the mark above_U and
    do not change the outcome."""
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    w.upper(tsv_rows(P.UPPER_TSV))
    # The klsoap 2048 run gets down to target - 0.002: it reaches target(0.25) but not target - m_m (m_m = 0.004).
    path = w.in_dir / "ckpt" / rid4("klsoap", 2048, UPPER_JOBS["klsoap"], "lr0.00131607_B2048") / "eval_curve.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for x in lines:
        x["val/loss"] = max(x["val/loss"], primary_target(w) - 0.002)
    write_jsonl(path, lines)
    code, res, _ = run_stage(P, w, tmp_path, capsys, 3, [JEVAL, *UPPER_JOBS.values()])
    v = res["values"]
    assert code == 0 and v["upper_end"] == 1024
    for m in METHODS:
        k = v["knee"][m]["0.25"]
        assert [(s["B1"], s["B2"]) for s in k["above_U"]] == [(1024, 2048), (2048, 4096)]
        assert all(s["above_U"] for s in k["above_U"]) and k["reaches"]["2048"]["above_U"]
        assert [(s["B1"], s["B2"]) for s in k["segments"]] == [(16, 256), (256, 1024)]
    kl = v["knee"]["klsoap"]["0.25"]["above_U"][0]
    assert kl["e_min"] is not None  # the klsoap 2048 run reaches target(0.25) but not with the margin: e recorded
    sources = {b: dict(points=[(u, 5.0 - u / s) for u in range(1, s + 1)], targets={"0.15": 4.8, "0.25": 4.6,
                                                                                    "0.5": 4.0},
                       S=s, K=s // 10, source="t") for b, s in ((16, 4000), (256, 250), (1024, 63), (2048, 32))}
    a = P.knee("adamw", sources, 1024, 0.01, above=[2048])
    b = P.knee("adamw", {k: v for k, v in sources.items() if k != 2048}, 1024, 0.01)
    assert a["0.25"]["outcome"] == b["0.25"]["outcome"] and a["0.25"]["segments"] == b["0.25"]["segments"]


def test_uncommitted_decisions_not_used(P, tmp_path, capsys, monkeypatch):
    """Review item 7: a p4_user_decisions.tsv that is not committed stops stages 2 and 3 with exit 1; nothing is
    written."""
    w = World(P, tmp_path)
    stage1_ok(P, w, tmp_path, capsys)
    w.decide(accept_v1="yes")
    monkeypatch.setattr(P, "committed", lambda repo, path: Path(path) != w.decisions)
    code, res, out = run_stage(P, w, tmp_path, capsys, 2, [JEVAL])
    assert code == 1 and res is None and "is not committed" in out.splitlines()[-1] and not P.UPPER_TSV.exists()
