"""Tests for spec 3-1 (specs/exp01/3-1_p3_jobs_and_check.md sec. 6, T1-T11 and T13, with the decisions of sec. 6a):
experiments/exp01_pilot/p3_check.py applies the P3 selection rule and completion criteria of the README to synthetic
inputs, and the round-2 run list it writes goes through p3_r2.sbatch and p3_submit.sh 2 (T13).

CPU only, no network, no W&B, no Slurm. The job ids and losses are synthetic; p2_verdict.json is the committed P2
result (read only). The expected run lists are written out here from README "P3: setup" and spec 3-1 sec. 3-4, not
derived from the script. The code check is replaced by a stand-in except in its own test, which uses a temporary git
repository.
"""
import importlib.util
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
SCRIPT = JOBS_DIR / "p3_check.py"
P2_VERDICT = JOBS_DIR / "results" / "p2_verdict.json"
COMMIT_R1, COMMIT_R2, COMMIT_RERUN, ANALYSIS = "1" * 40, "2" * 40, "3" * 40, "a" * 40
METHODS = ("adamw", "soap", "muon", "klsoap")
BATCHES = (16, 256, 4096)
# README "P3: setup" and spec 3-1 sec. 3-4, written out.
GRID = dict(adamw=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"), soap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"),
            muon=("0.002", "0.006", "0.02", "0.06", "0.2"), klsoap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"))
OUTWARD = dict(adamw=("3e-5", "3e-2"), soap=("3e-5", "3e-2"), muon=("0.0006", "0.6"), klsoap=("3e-5", "3e-2"))
P2_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
S_K_N = {16: (40_846, 4_085, 2_043), 256: (2_553, 255, 128), 4096: (160, 16, 8)}
# (est cold, est warm, cap cold, cap warm), spec 3-1 sec. 3.2.
EST_CAP = {("adamw", 16): ("0.40", "0.23", "0.60", "0.34"), ("adamw", 256): ("0.38", "0.21", "0.57", "0.31"),
           ("adamw", 4096): ("0.38", "0.21", "0.56", "0.31"), ("soap", 16): ("0.75", "0.58", "1.12", "0.87"),
           ("soap", 256): ("0.40", "0.23", "0.60", "0.34"), ("soap", 4096): ("0.38", "0.21", "0.56", "0.31"),
           ("muon", 16): ("0.55", "0.38", "0.83", "0.57"), ("muon", 256): ("0.39", "0.22", "0.58", "0.33"),
           ("muon", 4096): ("0.38", "0.21", "0.56", "0.31"), ("klsoap", 16): ("0.80", "0.63", "1.20", "0.94"),
           ("klsoap", 256): ("0.40", "0.23", "0.60", "0.35"), ("klsoap", 4096): ("0.38", "0.21", "0.56", "0.31")}
CELLS = [(m, b) for m in METHODS for b in BATCHES]
R1_JOBS = {cell: 49_300_001 + i for i, cell in enumerate(CELLS)}
R2_JOBS = {m: 49_400_001 + i for i, m in enumerate(METHODS)}
RERUN_JOB = 49_500_001
BASE = {16: 4.6, 256: 4.2, 4096: 4.4}
# The best LR of each cell in the synthetic U-shaped losses of T1 (inside the grid).
T1_BEST = {("adamw", 16): "3e-4", ("adamw", 256): "1e-3", ("adamw", 4096): "3e-3", ("soap", 16): "1e-3",
           ("soap", 256): "1e-3", ("soap", 4096): "3e-3", ("muon", 16): "0.02", ("muon", 256): "0.06",
           ("muon", 4096): "0.06", ("klsoap", 16): "3e-4", ("klsoap", 256): "1e-3", ("klsoap", 4096): "1e-3"}
# Round-2 and repeat runs differ from their configuration's value by these amounts: s = 0.001, s_c = 0.002.
OFFSET = {"_r2": 0.001, "_c": 0.002, "_r3": 0.003}
ENV = dict(python="3.12.14", torch="2.14.0+cu130", torch_cuda="13.0", cudnn=92400, numpy="2.5.3", wandb="0.30.0",
           nvidia_driver="610.57.04", gpu_uuid="GPU-x", node_jobs_at_start=3, node_own_jobs_at_start=1,
           node_jobs_at_end=3, node_own_jobs_at_end=1, TORCHINDUCTOR_CACHE_DIR="/var/tmp/i",
           TRITON_CACHE_DIR="/var/tmp/t",
           TORCH_COMPILE_DISABLE=None, tf32_matmul=True, tf32_cudnn=True,
           muon_commit="f98f1cacc0263b04290753e32be8d498c1efc806")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return load_module(SCRIPT, "p3_check")


@pytest.fixture(autouse=True)
def stand_ins(P, tmp_path, monkeypatch):
    """The run list in tmp_path; the code check passes; no figures (T11 puts the real ones back)."""
    real = dict(code_check=P.code_check, make_figures=P.make_figures)
    monkeypatch.setattr(P, "TSV", tmp_path / "p3_round2_runs.tsv")
    monkeypatch.setattr(P, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(P, "make_figures", lambda *a: {})
    return real


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def edit_json(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    write_json(path, obj)


def rid(m, b, job, tag):
    return f"exp01-pilot-P3-r1_{m}_B{b}_ot1_s101_j{job}_{tag}"


def base(tag):
    while tag.endswith("_rerun"):
        tag = tag[:-len("_rerun")]
    return tag


def u_shape(best=T1_BEST, override=None):
    """Final loss U-shaped in log LR around best[cell]; repeats and round-2 runs offset by OFFSET; override[(m, b,
    tag)] replaces a value."""
    def loss(m, b, lr, tag):
        if override and (m, b, base(tag)) in override:
            return override[(m, b, base(tag))]
        v = BASE[b] + 0.2 * math.log10(float(lr) / float(best[(m, b)])) ** 2
        return v + next((d for s, d in OFFSET.items() if base(tag).endswith(s)), 0.0)
    return loss


class World:
    """Synthetic P3 outputs under root: ledgers, eval curves, gradient norms, job logs, sacct.txt, ckpt_stat.txt."""

    def __init__(self, P, root, loss):
        self.P, self.root, self.loss = P, root, loss
        self.sacct = ["JobID|JobName|State|ExitCode|Elapsed|NodeList"]
        self.stat = []

    def run(self, m, b, job, lr, tag, commit, save):
        S, K, _ = S_K_N[b]
        r, loss = rid(m, b, job, tag), self.loss(m, b, lr, tag)
        rec = {k: f"value of {k}" for k in self.P.T.REQUIRED_AT_START}
        rec.update(run_id=r, protocol_revision=commit, role="pilot", method=m, experiment="exp01", global_sequences=b,
                   status="complete", slurm_job_id=str(job), final_val_loss_full_fp32=loss, failure_reason=None,
                   optimizer_config=dict(lr=float(lr), optimizer=m), horizon_steps=S,
                   lr_schedule=dict(warmup_steps=20, decay_frac=0.1, final_lr_frac=0.0, horizon_steps=S,
                                    decay_steps=K),
                   nonfinite_fields=[], grad_norms_first_step=1, horizon_fraction_reached=1.0, env=dict(ENV),
                   klsoap_clamp_fraction_mean=0.01 if m == "klsoap" else None,
                   throughput=dict(steps_done=S, first_train_loss=10.9, final_train_loss=loss + 0.05,
                                   tokens_per_s=1.0e6, peak_vram_reserved_gb=12.8 if b == 16 else 26.1))
        write_json(self.root / "ledger" / f"{r}.json", rec)
        points = sorted({max(1, S * k // 20) for k in range(1, 21)})
        curve = [{"kind": "point", "step": u, "tokens": u * b * 1024, "val/loss": loss + 3.0 * (1 - u / S),
                  "eval_seqs": 256, "eval_precision": "bf16", "eval_seconds": 0.3, "nonfinite_fields": []}
                 for u in points]
        curve.append({"kind": "final_dev_full_fp32", "step": S, "tokens": S * b * 1024, "val/loss": loss,
                      "eval_seqs": 11_791, "eval_precision": "fp32", "eval_seconds": 26.0, "nonfinite_fields": []})
        (self.root / "ckpt" / r).mkdir(parents=True, exist_ok=True)
        (self.root / "ckpt" / r / "eval_curve.jsonl").write_text("".join(json.dumps(e) + "\n" for e in curve))
        scale = 1 + METHODS.index(m) * 0.5
        np.save(self.root / "ckpt" / r / "grad_norms.npy",
                (scale * (0.4 + 0.3 * np.abs(np.sin(np.arange(S))))).astype(np.float32))
        self.stat.append(f"/ocean/x/checkpoints/{r}/final.pt 401600000")
        self.stat += [f"/ocean/x/checkpoints/{r}/step_{k * save:07d}.pt 401600000" for k in range(1, 20) if save]
        return r

    def job(self, job, name, commit, runs):
        """runs: (method, B, n, LR, tag, save_every) in job order."""
        log = [f"job {job} on w001, commit {commit}"]
        for m, b, n, lr, tag, save in runs:
            r = self.run(m, b, job, lr, tag, commit, save)
            log += [f"run {r}: P=33,460,992 params", f"run {n} {tag} {m} exit 0"]
        (self.root / "slurm").mkdir(parents=True, exist_ok=True)
        (self.root / "slurm" / f"{name}-{job}.out").write_text("\n".join(log) + "\n")
        self.sacct.append(f"{job}|{name}|COMPLETED|0:0|00:30:00|w001")
        self.flush()

    def flush(self):
        (self.root / "sacct.txt").write_text("\n".join(self.sacct) + "\n")
        (self.root / "ckpt_stat.txt").write_text("\n".join(self.stat) + "\n")

    def ledger(self, m, b, job, tag):
        return self.root / "ledger" / f"{rid(m, b, job, tag)}.json"

    def log(self, name, job):
        return self.root / "slurm" / f"{name}-{job}.out"


def round1(w, commit=COMMIT_R1, commits=None):
    for cell, job in R1_JOBS.items():
        m, b = cell
        runs = [(lr, f"lr{lr}") for lr in GRID[m]] + [(P2_LR[m], f"lr{P2_LR[m]}_r2")]
        w.job(job, f"exp01-P3-r1-{m}-B{b}", (commits or {}).get(cell, commit),
              [(m, b, n, lr, tag, 0) for n, (lr, tag) in enumerate(runs, 1)])


def read_rows(path):
    return [tuple(line.split("\t")) for line in path.read_text().splitlines() if not line.startswith("#")]


def round2(w, rows, commit=COMMIT_R2):
    for m in METHODS:
        mine = [r for r in rows if r[0] == m]
        if mine:
            w.job(R2_JOBS[m], f"exp01-P3-r2-{m}", commit,
                  [(m, int(r[1]), n, r[2], r[3], int(r[4])) for n, r in enumerate(mine, 1)])


def r1_jobs():
    return list(R1_JOBS.values())


def all_jobs():
    return r1_jobs() + list(R2_JOBS.values())


def check(P, tmp_path, capsys, round_, jobs, *extra, out=None):
    out = Path(out or tmp_path / ("p3_round1.json" if round_ == 1 else "p3_verdict.json"))
    args = ["--round", str(round_), "--jobs", *map(str, jobs), "--commit", ANALYSIS, "--in-dir", str(tmp_path / "in"),
            "--out", str(out), "--fig-dir", str(tmp_path / "figs"), "--p2-verdict", str(P2_VERDICT),
            "--p2-ledger-dir", str(tmp_path / "no_p2"), "--user-classes", str(tmp_path / "user_classes.tsv"),
            "--repo", str(tmp_path), *extra]
    code = P.main(args)
    text = capsys.readouterr().out
    return code, json.loads(out.read_text()), text


def expected_rows(per_cell):
    """The round-2 rows written out from spec 3-1 sec. 4.1: per cell [(lr, tag, reason)] in the order centre, edge,
    noise; save_every N for centre rows; est and cap warm, cold for the first row of each method."""
    rows = []
    for m in METHODS:
        first = True
        for b in BATCHES:
            est_cold, est_warm, cap_cold, cap_warm = EST_CAP[(m, b)]
            for lr, tag, reason in per_cell.get((m, b), []):
                rows.append((m, str(b), lr, tag, str(S_K_N[b][2] if reason == "centre" else 0),
                             est_cold if first else est_warm, cap_cold if first else cap_warm, reason))
                first = False
    return rows


def tsv_text(rows, round1_commit=COMMIT_R1):
    return (f"# round1_commit {round1_commit}\n# written_by p3_check.py {ANALYSIS}\n"
            + "".join("\t".join(r) + "\n" for r in rows))


T1_ROWS = expected_rows({cell: [(lr, f"lr{lr}_c", "centre")] for cell, lr in T1_BEST.items()})
# The worst case: every cell gets a centre, an edge and a noise run (best at the lowest grid point, gap < s).
WORST_ROWS = expected_rows({(m, b): [(GRID[m][0], f"lr{GRID[m][0]}_c", "centre"),
                                     (OUTWARD[m][0], f"lr{OUTWARD[m][0]}", "edge"),
                                     (GRID[m][1], f"lr{GRID[m][1]}_r2", "noise")] for m, b in CELLS})


def worst_case_loss(m, b, lr, tag):
    """Best at the lowest grid point, the next point 0.01 worse, the P2-LR repeat 0.05 apart (s = 0.05 > gap)."""
    return BASE[b] + 0.01 * GRID[m].index(lr) + (0.05 if base(tag) == f"lr{P2_LR[m]}_r2" else 0.0)


def cell_rows(rows, m, b):
    return [r for r in rows if (r[0], r[1]) == (m, str(b))]


def run_of(res, m, b, tag):
    hits = [r for r in res["runs"] if (r["method"], r["batch"], r["tag"]) == (m, b, tag)]
    assert len(hits) == 1, (m, b, tag)
    return hits[0]


def diverge(rec):
    rec.update(status="diverged", failure_reason="non-finite loss at step 57", final_val_loss_full_fp32=None,
               nonfinite_fields=["throughput.final_train_loss"])
    rec["throughput"].update(steps_done=57, final_train_loss=None)


# ----------------------------------------------------------------------------- T1, T2, T3: round 1

def test_t1_centres_only(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0, out
    assert P.TSV.read_text() == tsv_text(T1_ROWS)  # 12 centre rows; adamw B16 0.40 / 0.60 cold, B256 0.21 / 0.31 ...
    assert len(T1_ROWS) == 12 and [r[4] for r in T1_ROWS[:3]] == ["2043", "128", "8"]
    for (m, b), best in T1_BEST.items():
        r1 = res["cells"][f"{m} B{b}"]["round1"]
        assert r1["best"] == best and r1["triggers"] == dict(edge=False, noise=False) and r1["flags"] == []
        assert r1["s"] == pytest.approx(0.001) and r1["gap"] > r1["s"]
    assert res["round1_commit"] == COMMIT_R1 and res["overall"]["verdict"] == "OK"
    assert res["criteria_summary"]["criterion 1"]["passed"] == 72 == res["criteria_summary"]["criterion 2"]["passed"]
    assert out.splitlines()[-2] == "P3 round 1: round-2 run list written (12 rows)"


@pytest.mark.parametrize("cell, best, outward", [(("adamw", 256), "1e-4", "3e-5"), (("klsoap", 16), "1e-2", "3e-2"),
                                                 (("muon", 16), "0.002", "0.0006"), (("muon", 4096), "0.2", "0.6")])
def test_t2_edge(P, tmp_path, capsys, cell, best, outward):
    centres = {**T1_BEST, cell: best}
    w = World(P, tmp_path / "in", u_shape(centres))
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    rows = read_rows(P.TSV)
    per_cell = {c: [(lr, f"lr{lr}_c", "centre")] for c, lr in centres.items()}
    per_cell[cell].append((outward, f"lr{outward}", "edge"))
    assert code == 0 and len(rows) == 13 and P.TSV.read_text() == tsv_text(expected_rows(per_cell))
    m, b = cell
    if b != 16:  # not the first row of its method: warm est and cap, no saves
        assert cell_rows(rows, *cell)[1][4:7] == ("0", *EST_CAP[cell][1:4:2])
    assert res["cells"][f"{m} B{b}"]["round1"]["triggers"] == dict(edge=True, noise=False)


def test_t3_noise_gap_below_s(P, tmp_path, capsys):
    # adamw B16: best 3e-4, second 1e-4 (0.0455 above); the P2-LR repeat 0.2 apart, so gap < s.
    loss = u_shape(override={("adamw", 16, "lr1e-3_r2"): BASE[16] + 0.2 * math.log10(1e-3 / 3e-4) ** 2 + 0.2})
    w = World(P, tmp_path / "in", loss)
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"]["adamw B16"]["round1"]
    assert code == 0 and r1["s"] == pytest.approx(0.2) and r1["second"] == "1e-4" and r1["gap"] < r1["s"]
    assert [r[3] for r in cell_rows(read_rows(P.TSV), "adamw", 16)] == ["lr3e-4_c", "lr1e-4_r2"]
    assert cell_rows(read_rows(P.TSV), "adamw", 16)[1][7] == "noise"


def test_t3_noise_s_null(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("adamw", 16, R1_JOBS[("adamw", 16)], "lr1e-3_r2"), diverge)
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"]["adamw B16"]["round1"]
    assert code == 0 and r1["s"] is None and r1["triggers"]["noise"] and r1["scores"]["1e-3"] is None
    assert [r[3] for r in cell_rows(read_rows(P.TSV), "adamw", 16)] == ["lr3e-4_c", "lr1e-4_r2"]
    assert [x["tag"] for x in r1["report_before_round2"]] == ["lr1e-3_r2"] and "report before round 2" in out


def test_t3_single_scored_lr(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    for tag in ("lr0.002", "lr0.006", "lr0.02", "lr0.2", "lr0.02_r2"):  # only 0.06 stays scored
        edit_json(w.ledger("muon", 256, R1_JOBS[("muon", 256)], tag), diverge)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"]["muon B256"]["round1"]
    assert code == 0 and r1["best"] == "0.06" and r1["second"] is None and r1["flags"] == ["single_scored_lr"]
    assert [r[3] for r in cell_rows(read_rows(P.TSV), "muon", 256)] == ["lr0.06_c"]


def test_t3_noise_tag_skips_used_suffix(P, tmp_path, capsys):
    # adamw B256: best 3e-4, second the P2 LR 1e-3 (mean 0.035 above, its pair 0.05 apart): the noise run is _r3.
    loss = u_shape(override={("adamw", 256, "lr3e-4"): 4.0, ("adamw", 256, "lr1e-3"): 4.01,
                             ("adamw", 256, "lr1e-3_r2"): 4.06})
    w = World(P, tmp_path / "in", loss)
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0 and res["cells"]["adamw B256"]["round1"]["second"] == "1e-3"
    assert [r[3] for r in cell_rows(read_rows(P.TSV), "adamw", 256)] == ["lr3e-4_c", "lr1e-3_r3"]


# ----------------------------------------------------------------------------- T4, T5: classes, ties, holds

@pytest.mark.parametrize("status", ["stopped_cap", "running", "complete without final loss", "failed"])
def test_t4_incomplete_holds(P, tmp_path, capsys, status):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)

    def edit(rec):
        rec.update(final_val_loss_full_fp32=None)
        if status != "complete without final loss":
            reason = "RuntimeError('linalg.eigh failed')" if status == "failed" else None
            rec.update(status=status, failure_reason=reason)
    edit_json(w.ledger("soap", 256, R1_JOBS[("soap", 256)], "lr1e-2"), edit)
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 2 and not P.TSV.exists() and res["overall"]["verdict"] == "HOLD"
    assert res["cells"]["soap B256"]["holds"]
    assert all(not c["holds"] for k, c in res["cells"].items() if k != "soap B256")
    assert run_of(res, "soap", 256, "lr1e-2")["class"] == "incomplete"
    if status == "failed":
        assert "linalg.eigh failed" in out and "not classed by the user yet" in out


def test_t4_diverged_is_unstable(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("soap", 256, R1_JOBS[("soap", 256)], "lr1e-2"), diverge)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0 and run_of(res, "soap", 256, "lr1e-2")["class"] == "unstable"
    assert res["cells"]["soap B256"]["round1"]["scores"]["1e-2"] is None and P.TSV.exists()


@pytest.mark.parametrize("cls", ["unstable", "incomplete"])
def test_t4_user_class(P, tmp_path, capsys, cls):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    path = w.ledger("klsoap", 4096, R1_JOBS[("klsoap", 4096)], "lr1e-2")
    edit_json(path, lambda rec: rec.update(status="failed", final_val_loss_full_fp32=None,
                                           failure_reason="RuntimeError('linalg.eigh failed to converge')"))
    (tmp_path / "user_classes.tsv").write_text(f"run_id\tclass\tdecided_at\tnote\n{path.stem}\t{cls}\t"
                                               "2026-10-21 10:00 EDT\tlinear-algebra error at the highest LR\n")
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert run_of(res, "klsoap", 4096, "lr1e-2")["class"] == cls and "failed to converge" in out
    assert (code, P.TSV.exists()) == ((0, True) if cls == "unstable" else (2, False))


def test_t4_user_class_of_a_run_that_did_not_fail(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    path = w.ledger("klsoap", 4096, R1_JOBS[("klsoap", 4096)], "lr1e-2")
    (tmp_path / "user_classes.tsv").write_text(f"run_id\tclass\tdecided_at\tnote\n{path.stem}\tunstable\tx\ty\n")
    with pytest.raises(P.ScriptError, match="not a failed P3 run"):
        check(P, tmp_path, capsys, 1, r1_jobs())


def test_t5_tie_goes_to_the_smaller_lr(P, tmp_path, capsys):
    loss = u_shape(override={("soap", 256, "lr3e-4"): 4.0, ("soap", 256, "lr1e-3"): 4.0})
    w = World(P, tmp_path / "in", loss)
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"]["soap B256"]["round1"]
    assert code == 0 and (r1["best"], r1["second"], r1["gap"]) == ("3e-4", "1e-3", 0.0)


def test_t5_one_valid_one_diverged_is_unscored(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("muon", 16, R1_JOBS[("muon", 16)], "lr0.02_r2"), diverge)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"]["muon B16"]["round1"]
    assert code == 0 and r1["scores"]["0.02"] is None and r1["best"] != "0.02"


def test_t5_cell_without_score_holds(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    for lr in GRID["klsoap"]:
        edit_json(w.ledger("klsoap", 16, R1_JOBS[("klsoap", 16)], f"lr{lr}"), diverge)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 2 and not P.TSV.exists()
    assert res["cells"]["klsoap B16"]["holds"] == ["no scored LR in round 1"]


# ----------------------------------------------------------------------------- T6: round 2

def two_rounds(P, tmp_path, capsys, loss, edit_r1=None, edit_r2=None):
    w = World(P, tmp_path / "in", loss)
    round1(w)
    if edit_r1:
        edit_r1(w)
    code, _, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0, out
    round2(w, read_rows(P.TSV))
    if edit_r2:
        edit_r2(w)
    return w, check(P, tmp_path, capsys, 2, all_jobs())


def test_t6_complete(P, tmp_path, capsys):
    _, (code, res, out) = two_rounds(P, tmp_path, capsys, u_shape())
    assert code == 0 and res["overall"]["verdict"] == "COMPLETE" and out.splitlines()[-2] == "P3: COMPLETE"
    for (m, b), best in T1_BEST.items():
        r2 = res["cells"][f"{m} B{b}"]["round2"]
        assert r2["centre"] == best and r2["flags"] == [] and r2["s_c"] == pytest.approx(0.002)
    assert res["criteria_summary"]["criterion 3"]["cells_without_centre"] == []


def test_t6_centre_moves(P, tmp_path, capsys):
    # adamw B4096: round 1 best 3e-3, second 1e-3 (pair 4.41 / 4.45: s = 0.04 > gap 0.03); round 2 moves the centre.
    loss = u_shape(override={("adamw", 4096, "lr3e-3"): 4.40, ("adamw", 4096, "lr1e-3"): 4.41,
                             ("adamw", 4096, "lr1e-3_r2"): 4.45, ("adamw", 4096, "lr3e-3_c"): 4.50,
                             ("adamw", 4096, "lr1e-3_r3"): 4.40})
    _, (code, res, _) = two_rounds(P, tmp_path, capsys, loss)
    r2 = res["cells"]["adamw B4096"]["round2"]
    assert code == 0 and r2["centre"] == "1e-3" and r2["flags"] == ["noisy", "centre_moved"]
    assert r2["scores"]["1e-3"] == pytest.approx((4.41 + 4.45 + 4.40) / 3)


def test_t6_bounded_by_instability(P, tmp_path, capsys):
    best = {**T1_BEST, ("soap", 256): "1e-4"}
    _, (code, res, _) = two_rounds(P, tmp_path, capsys, u_shape(best), edit_r2=lambda w: edit_json(
        w.ledger("soap", 256, R2_JOBS["soap"], "lr3e-5"), diverge))
    r2 = res["cells"]["soap B256"]["round2"]
    assert code == 0 and r2["centre"] == "1e-4" and r2["flags"] == ["bounded_by_instability"]


def test_t6_diverged_centre_run(P, tmp_path, capsys):
    _, (code, res, _) = two_rounds(P, tmp_path, capsys, u_shape(), edit_r2=lambda w: edit_json(
        w.ledger("muon", 16, R2_JOBS["muon"], "lr0.02_c"), diverge))
    r2 = res["cells"]["muon B16"]["round2"]
    assert code == 0 and r2["scores"]["0.02"] is None and r2["centre"] == "0.06" and "centre_moved" in r2["flags"]
    assert r2["s_c"] is None


def test_t6_cell_without_score_holds(P, tmp_path, capsys):
    def only_3e_3(w):
        for tag in ("lr1e-4", "lr3e-4", "lr1e-3", "lr1e-2"):
            edit_json(w.ledger("klsoap", 4096, R1_JOBS[("klsoap", 4096)], tag), diverge)
    _, (code, res, out) = two_rounds(P, tmp_path, capsys, u_shape(), edit_r1=only_3e_3, edit_r2=lambda w: edit_json(
        w.ledger("klsoap", 4096, R2_JOBS["klsoap"], "lr3e-3_c"), diverge))
    cell = res["cells"]["klsoap B4096"]
    assert code == 2 and out.splitlines()[-2].startswith("P3: HOLD") and cell["round1"]["flags"] == ["single_scored_lr"]
    assert cell["holds"] == ["no scored LR after round 2 (criterion 3)"]
    assert res["criteria_summary"]["criterion 3"]["cells_without_centre"] == ["klsoap B4096"]


# ----------------------------------------------------------------------------- T7: realistic noise

# Same-configuration spreads from the records: P1b stage 1, KL-SOAP pairs 0.036 / 0.046 / 0.364 at 3e-3 (B0) and
# 0.004-0.010 at 1e-3 (B5); P2 AdamW B16 final losses 6.567 (r1), 6.529 (r2), 6.280 (nodiag): a repeat pair 0.038
# apart, but deviations up to 0.287 in the same configuration.
T7_CASES = {
    # (a) KL-SOAP-like, wrong best below the true best (3e-3): 1e-3 observed 0.005 low, the 3e-3 pair +0.25 / -0.11.
    "a_lower": (("klsoap", 16), {"lr1e-4": 6.20, "lr3e-4": 5.90, "lr1e-3": 5.745, "lr3e-3": 5.95, "lr3e-3_r2": 5.59,
                                 "lr1e-2": 5.95, "lr1e-3_c": 5.758, "lr3e-3_r3": 5.68},
                "1e-3", "3e-3", "lr3e-3_r3"),
    # (a) wrong best above the true best (1e-3): the 3e-3 pair -0.24 / +0.12 around its true 5.74.
    "a_higher": (("klsoap", 16), {"lr1e-4": 6.10, "lr3e-4": 5.85, "lr1e-3": 5.708, "lr3e-3": 5.50, "lr3e-3_r2": 5.86,
                                  "lr1e-2": 6.00, "lr3e-3_c": 5.80, "lr1e-3_r2": 5.702},
                 "3e-3", "1e-3", "lr1e-3_r2"),
    # (b) AdamW-like, wrong best below the true best (3e-3, observed 0.12 high); the P2 pair 0.038 apart.
    "b_lower": (("adamw", 16), {"lr1e-4": 6.70, "lr3e-4": 6.45, "lr1e-3": 6.319, "lr1e-3_r2": 6.281, "lr3e-3": 6.37,
                                "lr1e-2": 6.50},
                "1e-3", None, None),
    # (b) wrong best above the true best (3e-4, observed 0.12 high).
    "b_higher": (("adamw", 16), {"lr1e-4": 6.60, "lr3e-4": 6.37, "lr1e-3": 6.319, "lr1e-3_r2": 6.281, "lr3e-3": 6.45,
                                 "lr1e-2": 6.70},
                 "1e-3", None, None),
}


@pytest.mark.parametrize("case", list(T7_CASES))
def test_t7_realistic_noise(P, tmp_path, capsys, case):
    """(a) the round-1 order is wrong and gap < s: the noise run is added, and round 2 restores the true best. (b) the
    order is wrong but s < gap: no noise run, so the wrong best stays the centre. (b) is a known limit of the rule
    (s is measured at the P2 LR only; P3-C7), recorded here, not a failure of the code."""
    (m, b), values, wrong_best, true_best, noise = T7_CASES[case]
    loss = u_shape(override={(m, b, tag): v for tag, v in values.items()})
    w = World(P, tmp_path / "in", loss)
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    r1 = res["cells"][f"{m} B{b}"]["round1"]
    assert code == 0 and r1["best"] == wrong_best
    tags = [r[3] for r in cell_rows(read_rows(P.TSV), m, b)]
    if noise:
        assert r1["gap"] < r1["s"] and r1["triggers"]["noise"] and tags == [f"lr{wrong_best}_c", noise]
        round2(w, read_rows(P.TSV))
        code, res, _ = check(P, tmp_path, capsys, 2, all_jobs())
        r2 = res["cells"][f"{m} B{b}"]["round2"]
        assert code == 0 and r2["centre"] == true_best and r2["flags"] == ["noisy", "centre_moved"]
    else:
        assert r1["s"] == pytest.approx(0.038) and r1["gap"] > r1["s"] and not r1["triggers"]["noise"]
        assert tags == [f"lr{wrong_best}_c"]


# ----------------------------------------------------------------------------- T8: completion criteria

def failed_ids(res):
    return res["failed_criteria"]


def test_t8_missing_ledger_holds(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    w.ledger("soap", 4096, R1_JOBS[("soap", 4096)], "lr1e-4").unlink()
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    run = run_of(res, "soap", 4096, "lr1e-4")
    assert code == 2 and run["class"] == "incomplete" and run["criteria"][0]["verdict"] == "FAIL"
    assert "missing" in run["criteria"][0]["note"] and failed_ids(res) == []  # incomplete: HOLD, not FAIL


@pytest.mark.parametrize("case", ["commit", "log line", "steps", "required", "nonfinite", "memory", "memory 70.0"])
def test_t8_criterion_fails(P, tmp_path, capsys, case):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    job = R1_JOBS[("muon", 256)]
    path = w.ledger("muon", 256, job, "lr0.006")
    edits = {"commit": lambda rec: rec.update(protocol_revision="f" * 40),
             "steps": lambda rec: rec["throughput"].update(steps_done=S_K_N[256][0] - 1),
             "required": lambda rec: rec.update(data_manifest_hash=None),
             "nonfinite": lambda rec: rec.update(nonfinite_fields=["throughput.final_train_loss"]),
             "memory": lambda rec: rec["throughput"].update(peak_vram_reserved_gb=70.01),
             "memory 70.0": lambda rec: rec["throughput"].update(peak_vram_reserved_gb=70.0)}
    if case == "log line":
        log = w.log("exp01-P3-r1-muon-B256", job)
        log.write_text(log.read_text().replace("run 2 lr0.006 muon exit 0\n", ""))
    else:
        edit_json(path, edits[case])
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    if case == "memory 70.0":
        assert code == 0 and failed_ids(res) == []
        return
    criterion = 1 if case in ("commit", "log line") else 2
    assert code == 1 and not P.TSV.exists() and failed_ids(res) == [f"{criterion} muon B256 lr0.006"]
    assert res["overall"]["line"].startswith("P3: FAIL")


def test_t8_same_tag_twice_in_one_round2_job(P, tmp_path, capsys):
    # soap: the centre is 1e-3 at B = 16 and at B = 256, so lr1e-3_c is run twice in the soap round-2 job (n = 1, 2).
    w, (code, res, _) = two_rounds(P, tmp_path, capsys, u_shape())
    assert code == 0 and run_of(res, "soap", 16, "lr1e-3_c")["n"] == 1
    assert run_of(res, "soap", 256, "lr1e-3_c")["n"] == 2
    log = w.log("exp01-P3-r2-soap", R2_JOBS["soap"])
    log.write_text(log.read_text().replace("run 2 lr1e-3_c soap exit 0\n", ""))
    (tmp_path / "p3_verdict.json").unlink()
    code, res, _ = check(P, tmp_path, capsys, 2, all_jobs())
    assert code == 1 and failed_ids(res) == ["1 soap B256 lr1e-3_c"]


def test_t8_centre_run_with_18_checkpoints(P, tmp_path, capsys):
    def drop_one(w):
        r = rid("adamw", 256, R2_JOBS["adamw"], "lr1e-3_c")
        w.stat.remove(f"/ocean/x/checkpoints/{r}/step_{7 * 128:07d}.pt 401600000")
        w.flush()
    _, (code, res, _) = two_rounds(P, tmp_path, capsys, u_shape(), edit_r2=drop_one)
    c2 = run_of(res, "adamw", 256, "lr1e-3_c")["criteria"][1]
    assert code == 1 and failed_ids(res) == ["2 adamw B256 lr1e-3_c"] and c2["value"]["checkpoints"] == 18
    assert "1 of 19 checkpoints missing (steps [896])" in c2["note"]


def test_t8_fail_wins_over_hold_only_for_runs_not_incomplete(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("soap", 16, R1_JOBS[("soap", 16)], "lr1e-4"),
              lambda rec: rec.update(status="stopped_cap", final_val_loss_full_fp32=None,
                                     protocol_revision="f" * 40))  # incomplete and failing criterion 1
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 2 and failed_ids(res) == []
    edit_json(w.ledger("soap", 16, R1_JOBS[("soap", 16)], "lr3e-4"), lambda rec: rec.update(data_manifest_hash=None))
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs(), out=tmp_path / "p3_round1_b.json")
    assert code == 1 and failed_ids(res) == ["2 soap B16 lr3e-4"]


# ----------------------------------------------------------------------------- T9: numbers, refusals, exit 3

def test_t9_horizon_and_estimates(P):
    assert P.horizon() == S_K_N
    assert P.T.horizon_steps(33_460_992, 2048, 1024, 1, 0.1) == (319, 32)  # S - K = 287 (P3-C1)
    assert P.estimates(json.loads(P2_VERDICT.read_text()), P.horizon()) == EST_CAP


def test_t9_estimate_table_differs(P, monkeypatch):
    monkeypatch.setitem(P.EST_CAP_README, ("muon", 256), ("0.39", "0.22", "0.58", "0.34"))
    with pytest.raises(P.ScriptError, match="differs from its recomputation"):
        P.estimates(json.loads(P2_VERDICT.read_text()), P.horizon())


def test_t9_interpolated_centres(P):
    centres = {cell: None for cell in CELLS}
    centres.update({("adamw", 16): "1e-3", ("adamw", 256): "4e-3", ("adamw", 4096): "1.6e-2", ("muon", 16): "0.02"})
    got = P.interpolated(centres)
    assert got["adamw"]["64"] == pytest.approx(2e-3) and got["adamw"]["1024"] == pytest.approx(8e-3)
    assert got["adamw"]["2048"] == pytest.approx(4e-3 ** 0.25 * 1.6e-2 ** 0.75)
    assert got["muon"] == {"64": None, "1024": None, "2048": None}


def synthetic_run(lr, tag, loss, origin_round=1, cls="valid"):
    return dict(run_id=tag, lr=lr, tag=tag, final_loss=loss, origin_round=origin_round, replaced_by=None,
                class_note="", **{"class": cls})


def test_t9_s_c(P):
    runs = [synthetic_run("1e-4", "lr1e-4", 5.30), synthetic_run("3e-4", "lr3e-4", 5.10),
            synthetic_run("1e-3", "lr1e-3", 5.00), synthetic_run("3e-3", "lr3e-3", 5.20),
            synthetic_run("1e-2", "lr1e-2", 5.40), synthetic_run("1e-3", "lr1e-3_r2", 5.03),
            synthetic_run("1e-3", "lr1e-3_c", 5.01, origin_round=2)]
    r1 = P.round1_cell("adamw", runs)
    assert r1["best"] == "1e-3" and r1["s"] == pytest.approx(0.03)
    r2 = P.round2_cell("adamw", runs, r1)
    assert r2["s_c"] == pytest.approx(0.01) and r2["s_c_r2"] == pytest.approx(0.02)
    assert r2["gap"] == pytest.approx(5.10 - (5.00 + 5.03 + 5.01) / 3)
    assert (r2["gap_lt_s_c"], r2["gap_lt_s_c_r2"]) == (False, False)
    # With a second-best 0.015 above the centre, the gap is below s_c but not below s_c_r2 (two flags, 6a-e).
    runs[1] = synthetic_run("3e-4", "lr3e-4", (5.00 + 5.03 + 5.01) / 3 + 0.015)
    r2 = P.round2_cell("adamw", runs, P.round1_cell("adamw", runs))
    assert (r2["gap_lt_s_c"], r2["gap_lt_s_c_r2"]) == (False, True)
    # The round-1 best x not the P2 LR: s_c only.
    runs = [synthetic_run("1e-4", "lr1e-4", 5.30), synthetic_run("3e-4", "lr3e-4", 5.00),
            synthetic_run("1e-3", "lr1e-3", 5.10), synthetic_run("1e-3", "lr1e-3_r2", 5.13),
            synthetic_run("3e-3", "lr3e-3", 5.20), synthetic_run("1e-2", "lr1e-2", 5.40),
            synthetic_run("3e-4", "lr3e-4_c", 5.04, origin_round=2)]
    r1 = P.round1_cell("adamw", runs)
    r2 = P.round2_cell("adamw", runs, r1)
    assert r1["best"] == "3e-4" and r2["s_c"] == pytest.approx(0.04) and r2["s_c_r2"] is None


@pytest.mark.parametrize("what", ["out", "tsv", "figure"])
def test_t9_existing_files(P, tmp_path, capsys, what):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    target = {"out": tmp_path / "p3_round1.json", "tsv": P.TSV,
              "figure": tmp_path / "figs" / "p3_fig1_loss_vs_lr_round1.png"}[what]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old")
    with pytest.raises(SystemExit) as e:
        check(P, tmp_path, capsys, 1, r1_jobs())
    assert e.value.code == 3 and target.read_text() == "old"


@pytest.mark.parametrize("case", ["off grid", "tag LR", "method and B", "unexpected ledger", "job name", "round-2 job",
                                  "not in sacct", "S"])
def test_t9_mismatches(P, tmp_path, capsys, case):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    jobs, job = r1_jobs(), R1_JOBS[("adamw", 256)]
    path = w.ledger("adamw", 256, job, "lr3e-4")
    if case == "off grid":
        edit_json(path, lambda rec: rec["optimizer_config"].update(lr=2e-3))
    elif case == "tag LR":
        edit_json(path, lambda rec: rec["optimizer_config"].update(lr=1e-3))
    elif case == "method and B":
        edit_json(path, lambda rec: rec.update(global_sequences=4096))
    elif case == "unexpected ledger":
        w.run("adamw", 256, job, "3e-4", "lr3e-4_extra", COMMIT_R1, 0)
    elif case == "job name":
        w.sacct[1] = w.sacct[1].replace("exp01-P3-r1-adamw-B16", "exp01-P3-adamw")
        w.flush()
    elif case == "round-2 job":
        w.job(R2_JOBS["adamw"], "exp01-P3-r2-adamw", COMMIT_R2, [])
        jobs = jobs + [R2_JOBS["adamw"]]
    elif case == "not in sacct":
        jobs = jobs + [12345]
    elif case == "S":
        edit_json(path, lambda rec: rec.update(horizon_steps=2552))
    with pytest.raises(P.ScriptError):
        check(P, tmp_path, capsys, 1, jobs)
    assert not (tmp_path / "p3_round1.json").exists() and not P.TSV.exists()


def test_t9_committed_tsv_differs(P, tmp_path, capsys):
    def edit(w):
        P.TSV.write_text(P.TSV.read_text().replace("\t0.21\t0.31\tcentre", "\t0.22\t0.31\tcentre", 1))
    with pytest.raises(P.ScriptError, match="differ from the rows recomputed"):
        two_rounds(P, tmp_path, capsys, u_shape(), edit_r2=edit)


def test_t9_exit_3_as_a_script(P, tmp_path):
    """The script as run on the Mac, from a copy in a temporary repository root: since 5b4b231 the repository holds the
    committed run list experiments/exp01_pilot/p3_round2_runs.tsv, which would stop the script earlier (an existing
    output) and hide the off-grid LR this test is about."""
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("adamw", 256, R1_JOBS[("adamw", 256)], "lr3e-4"),
              lambda rec: rec["optimizer_config"].update(lr=2e-3))
    root = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "third_party").mkdir()
    shutil.copy(REPO / "third_party" / "soap.py", root / "third_party")
    pilot = root / "experiments" / "exp01_pilot"
    (pilot / "results").mkdir(parents=True)
    for name in ("p1_check.py", "p1_figures.py", "p3_check.py"):
        shutil.copy(JOBS_DIR / name, pilot)
    shutil.copy(JOBS_DIR / "results" / "p2_verdict.json", pilot / "results")
    res = subprocess.run([sys.executable, str(pilot / "p3_check.py"), "--round", "1", "--jobs", *map(str, r1_jobs()),
                          "--commit", ANALYSIS, "--in-dir", str(tmp_path / "in"), "--out", str(tmp_path / "out.json"),
                          "--fig-dir", str(tmp_path / "figs")], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 3 and "not on the grid" in res.stderr and not (tmp_path / "out.json").exists()
    assert not (pilot / "p3_round2_runs.tsv").exists()


def test_t9_round1_commits_differ(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w, commits={("klsoap", 4096): "4" * 40})
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 1 and not P.TSV.exists() and res["round1_commit"] is None
    assert "the round-1 jobs ran at different commits" in res["overall"]["line"]


def test_t9_code_check_difference(P, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(P, "code_check", lambda repo, commits: {c: c != COMMIT_R1 for c in commits})
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 1 and not P.TSV.exists() and res["code_check"]["commits"] == {COMMIT_R1: False}


def test_t9_code_check_with_git(P, tmp_path, stand_ins, monkeypatch):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True,
                                    text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    for rel in ("scripts/train.py", "third_party/soap.py", "README.md"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("v1\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base_commit = git("rev-parse", "HEAD")
    (tmp_path / "README.md").write_text("v2\n")
    git("commit", "-qam", "readme")
    same = git("rev-parse", "HEAD")
    (tmp_path / "third_party" / "soap.py").write_text("v2\n")
    git("commit", "-qam", "soap")
    changed = git("rev-parse", "HEAD")
    monkeypatch.setattr(P, "CODE_BASE", base_commit)
    real = stand_ins["code_check"]
    assert real(tmp_path, [same, changed, same + "-dirty"]) == {same: True, changed: False, same + "-dirty": False}
    with pytest.raises(P.ScriptError, match="exit 128"):
        real(tmp_path, ["0" * 40])


def p2_copy(P, tmp_path, env_edit=None):
    """A copy of p2_verdict.json whose 24 ledger hashes are those of synthetic P2 ledgers in tmp_path/p2."""
    p2 = json.loads(P2_VERDICT.read_text())
    for r in p2["runs"]:
        path = tmp_path / "p2" / f"{r['run_id']}.json"
        write_json(path, dict(run_id=r["run_id"], env=dict(ENV, **(env_edit or {}))))
        p2["inputs"]["sha256"][f"ledger/{r['run_id']}.json"] = P.PC.sha256_file(path)
    write_json(tmp_path / "p2_verdict.json", p2)
    return tmp_path / "p2_verdict.json"


@pytest.mark.parametrize("case", ["compared", "hash mismatch", "missing directory"])
def test_t9_env_against_p2(P, tmp_path, capsys, case):
    p2 = p2_copy(P, tmp_path, env_edit=dict(torch="2.13.0+cu130", gpu_uuid="GPU-y"))
    if case == "hash mismatch":
        next((tmp_path / "p2").glob("*.json")).write_text("{}")
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    p2_dir = tmp_path / ("p2" if case != "missing directory" else "nothing")
    code, res, out = check(P, tmp_path, capsys, 1, r1_jobs(), "--p2-verdict", str(p2), "--p2-ledger-dir", str(p2_dir))
    env = res["recorded"]["env"]
    assert code == 0  # recorded only (6a-d)
    if case == "compared":
        assert env["status"] == "compared" and env["p2_ledgers"] == 24 and env["differences"] == ["torch"]
        assert env["node"]["gpu_uuid"] == dict(p2=["GPU-y"], p3=["GPU-x"])
    else:
        assert env["status"] == "not compared" and env["reason"]


def test_t9_recorded_values(P, tmp_path, capsys):
    _, (code, res, _) = two_rounds(P, tmp_path, capsys, u_shape())
    rec = res["recorded"]
    assert code == 0 and len(rec["vs_p2"]["runs"]) == 72 + 12 and "not a like-for-like" in rec["vs_p2"]["label"]
    row = next(r for r in rec["vs_p2"]["runs"] if (r["method"], r["batch"]) == ("adamw", 16))
    assert row["peak_vram_reserved_gb_p2"] == pytest.approx(12.748046875) and row["memory_growth_judged"] is False
    q = [x for x in rec["grad_norm_quantiles"] if (x["method"], x["batch"]) == ("muon", 4096)]
    assert {x["tag"] for x in q} == {"lr0.06", "lr0.06_c"} and all(x["steps"] == 160 - 20 for x in q)
    assert len(rec["klsoap_clamp_fraction_mean"]) == 18 + 3
    assert rec["su"]["round1_su"] == pytest.approx(12 * 1.0) and rec["su"]["round2_su"] == pytest.approx(4 * 1.0)


# ----------------------------------------------------------------------------- T10: reruns

def test_t10_rerun_replaces_a_stopped_run(P, tmp_path, capsys):
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    old = w.ledger("adamw", 256, R1_JOBS[("adamw", 256)], "lr3e-3")
    edit_json(old, lambda rec: rec.update(status="stopped_cap", final_val_loss_full_fp32=None,
                                          failure_reason="hard GPU-hour cap reached"))
    code, _, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 2
    w.job(RERUN_JOB, "exp01-P3-rerun-adamw", COMMIT_RERUN, [("adamw", 256, 1, "3e-3", "lr3e-3_rerun", 0)])
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs() + [RERUN_JOB], out=tmp_path / "p3_round1_b.json")
    assert code == 0 and P.TSV.read_text() == tsv_text(T1_ROWS)  # round1_commit: the 12 round-1 jobs' (6a-b)
    replaced, rerun = run_of(res, "adamw", 256, "lr3e-3"), run_of(res, "adamw", 256, "lr3e-3_rerun")
    assert replaced["class"] == "incomplete" and replaced["replaced_by"] == rerun["run_id"]
    assert rerun["replaces"] == replaced["run_id"] and rerun["criteria"][0]["verdict"] == "PASS"
    assert res["cells"]["adamw B256"]["round1"]["scores"]["3e-3"] == pytest.approx(rerun["final_loss"])
    assert set(res["code_check"]["commits"]) == {COMMIT_R1, COMMIT_RERUN}
    assert res["recorded"]["su"]["rerun_su"] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- T11: figures

def test_t11_figures(P, tmp_path, capsys, stand_ins, monkeypatch):
    kept = {}

    def keep(*a):
        figs = stand_ins["make_figures"](*a)
        kept.update(figs)
        return figs

    monkeypatch.setattr(P, "make_figures", keep)
    monkeypatch.setattr(P.PF.plt, "close", lambda fig: None)
    w = World(P, tmp_path / "in", u_shape())
    round1(w)
    edit_json(w.ledger("soap", 256, R1_JOBS[("soap", 256)], "lr1e-2"), diverge)  # an unstable mark in figure 1
    code, res, _ = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0 and [f["figure"] for f in res["figures"]] == ["p3_fig1_loss_vs_lr_round1"]
    round2(w, read_rows(P.TSV))
    code, res, out = check(P, tmp_path, capsys, 2, all_jobs())
    names = ["p3_fig1_loss_vs_lr_verdict", "p3_fig2_curves_verdict", "p3_fig3_grad_norms_verdict",
             "p3_fig4_memory_verdict"]
    assert code == 0 and [f["figure"] for f in res["figures"]] == names
    for name in ["p3_fig1_loss_vs_lr_round1", *names]:
        assert (tmp_path / "figs" / f"{name}.png").stat().st_size > 10_000
        assert (tmp_path / "figs" / f"{name}.csv").read_text().count("\n") > 2
    assert all(f["text_problems"] == [] for f in res["figures"]) and "layout problems" not in out
    for name, (fig, header, rows) in kept.items():
        assert fig._suptitle is not None and fig._suptitle.get_text().startswith("P3: "), name
        source = [t.get_text() for t in fig.texts if t.get_text().startswith("exp01 P3, round-1 jobs")]
        assert len(source) == 1 and "49300001-49300012" in source[0] and ANALYSIS[:7] in source[0], name
        for ax in fig.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel(), name
        assert P.PF.text_problems(fig) == [], name
        P.PF.plt.close(fig)


def test_t11_figure_names_follow_the_out_stem(P):
    assert P.figure_names(1, "results/p3_round1_b.json") == ["p3_fig1_loss_vs_lr_round1_b"]
    assert P.figure_names(2, "results/p3_verdict.json")[3] == "p3_fig4_memory_verdict"


# ----------------------------------------------------------------------------- T13: round trip through the scripts

PY = "<PROJECT>/envs/soap/bin/python"
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
          "--wandb-group", "exp01-pilot-P3-r1", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--horizon-ot", "1",
          "--eval-divisions", "200", "--warmup-steps", "20", "--decay-frac", "0.10", "--final-lr-frac", "0",
          "--save-final"]
TIME_T1 = dict(adamw="01:29:00", soap="02:02:00", muon="01:44:00", klsoap="02:07:00")
TIME_WORST = dict(adamw="03:24:00", soap="05:04:00", muon="04:09:00", klsoap="05:19:00")


def groups(tokens):
    out = []
    for t in tokens:
        if t.startswith("--") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return sorted(tuple(g) for g in out)


def written_tsv(P, tmp_path, capsys, loss):
    """The run list p3_check.py writes for the round-1 world with these losses."""
    w = World(P, tmp_path / "in", loss)
    round1(w)
    code, _, out = check(P, tmp_path, capsys, 1, r1_jobs())
    assert code == 0, out
    return P.TSV.read_text()


def script_tree(tmp_path, tsv, diff=""):
    """A repository root with the run list, copies of the round-2 scripts, logs/; bin/ with a fake git (clean tree,
    git diff --stat printing diff), nvidia-smi, sbatch, and a fake python."""
    repo, bin_dir, project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
    jobs = repo / "experiments" / "exp01_pilot"
    jobs.mkdir(parents=True)
    for name in ("p3_r2.sbatch", "p3_submit.sh"):
        shutil.copy(JOBS_DIR / name, jobs)
    if tsv is not None:
        (jobs / "p3_round2_runs.tsv").write_text(tsv)
    for rel in ("scripts/train.py", "third_party/kl_opt.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("")
    (repo / "logs").mkdir()
    bin_dir.mkdir()
    (bin_dir / "git").write_text('#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + "f" * 40 + ' ;;\n'
                                 f'*" diff "*) printf "%s" "{diff}" ;; esac\nexit 0\n')
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA H100 80GB HBM3'\n")
    (bin_dir / "sbatch").write_text('#!/bin/sh\necho "$*" >> "$CALLS"\necho "Submitted batch job 777"\n')
    py = project / "envs" / "soap" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/sh\necho "$*" >> "$PROJECT/calls.txt"\nexit 0\n')
    for f in (bin_dir / "git", bin_dir / "nvidia-smi", bin_dir / "sbatch", py):
        f.chmod(0o755)
    return repo, bin_dir, project


def run_bash(tmp_path, repo, bin_dir, project, args, dry=True, **env_extra):
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID="4243", PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}", CALLS=str(tmp_path / "sbatch_calls.txt"), **env_extra)
    env.pop("DRY_RUN", None)
    if dry:
        env["DRY_RUN"] = "1"
    return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=repo)


def expected_r2(rows, m):
    out = []
    for _, b, lr, tag, save, est, cap, _ in [r for r in rows if r[0] == m]:
        cmd = ["--optimizer", m, "--lr", lr, "--global-batch", b, "--micro-batch", str(min(int(b), 32)),
               "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag", tag, *COMMON]
        out.append(cmd + (["--save-every", save] if save != "0" else []))
    return out


@pytest.mark.parametrize("which", ["t1", "worst"])
def test_t13_round_trip(P, tmp_path, capsys, which):
    loss, rows, times = ((u_shape(), T1_ROWS, TIME_T1) if which == "t1" else
                         (worst_case_loss, WORST_ROWS, TIME_WORST))
    tsv = written_tsv(P, tmp_path, capsys, loss)
    assert tsv == tsv_text(rows) and len(rows) == (12 if which == "t1" else 36)
    repo, bin_dir, project = script_tree(tmp_path, tsv)
    for m in METHODS:
        res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_r2.sbatch", m])
        assert res.returncode == 0, res.stderr
        lines = [shlex.split(x[len("DRY_RUN: "):].replace(str(project), "<PROJECT>")) for x in res.stdout.splitlines()
                 if x.startswith("DRY_RUN: ") and x != "DRY_RUN: nothing was run"]
        want = expected_r2(rows, m)
        assert len(lines) == len(want) and all(line[:2] == [PY, "scripts/train.py"] for line in lines)
        assert [groups(line[2:]) for line in lines] == [groups(c) for c in want]  # rows in order
        assert f"git diff --stat {COMMIT_R1} HEAD -- scripts third_party: (empty)" in res.stdout
    res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_submit.sh", "2"])
    assert res.returncode == 0, res.stderr
    printed = [shlex.split(x[len("DRY_RUN: "):]) for x in res.stdout.splitlines() if x.startswith("DRY_RUN: sbatch")]
    assert printed == [["sbatch", "--job-name", f"exp01-P3-r2-{m}", "--time", times[m],
                        "experiments/exp01_pilot/p3_r2.sbatch", m] for m in METHODS]
    total = "4.23 GPU-hours = 8.46 SU" if which == "t1" else "11.33 GPU-hours = 22.66 SU"
    assert f"total: estimates {total}" in res.stdout and not (tmp_path / "sbatch_calls.txt").exists()


def test_t13_over_25_su_refused(P, tmp_path):
    rows = [r[:5] + ("0.40",) + r[6:] for r in WORST_ROWS]  # 36 x 0.40 GPU-hours = 28.8 SU
    repo, bin_dir, project = script_tree(tmp_path, tsv_text(rows))
    for dry in (True, False):
        res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_submit.sh", "2"], dry=dry)
        assert res.returncode == 1 and "28.80 SU > 25 SU" in res.stderr and "sbatch" not in res.stdout
        assert not (tmp_path / "sbatch_calls.txt").exists()


def test_t13_submit_round2(P, tmp_path):
    repo, bin_dir, project = script_tree(tmp_path, tsv_text(T1_ROWS))
    res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_submit.sh", "2"], dry=False)
    assert res.returncode == 0, res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("exp01-P3-r2-")] == [
        f"exp01-P3-r2-{m} 777" for m in METHODS]
    assert (tmp_path / "sbatch_calls.txt").read_text().splitlines()[0] == (
        "--job-name exp01-P3-r2-adamw --time 01:29:00 experiments/exp01_pilot/p3_r2.sbatch adamw")


@pytest.mark.parametrize("case", ["no tsv", "no row", "diff", "job name", "malformed"])
def test_t13_r2_job_refuses(P, tmp_path, case):
    rows = [r for r in T1_ROWS if r[0] != "muon"] if case == "no row" else T1_ROWS
    tsv = None if case == "no tsv" else tsv_text(rows)
    if case == "malformed":
        tsv = tsv.replace("\tcentre\n", "\n", 1)
    diff = " scripts/train.py | 2 +-" if case == "diff" else ""
    repo, bin_dir, project = script_tree(tmp_path, tsv, diff)
    extra = dict(SLURM_JOB_NAME="p3_r2.sbatch") if case == "job name" else {}
    res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_r2.sbatch", "muon"],
                   dry=case != "job name", **extra)
    assert res.returncode == 1 and "DRY_RUN: " not in res.stdout and not (project / "calls.txt").exists()
    assert {"no tsv": "missing", "no row": "no row for muon", "diff": "changed since the round-1 commit",
            "job name": "is not exp01-P3-r2-muon", "malformed": "malformed row"}[case] in res.stderr


def test_t13_r2_job_runs_rows_in_order(P, tmp_path):
    """The non-DRY_RUN path: log lines numbered by the row's position among the method's rows, which the analysis
    matches by (job, n, tag, method) (soap runs lr1e-3_c twice, at B = 16 and 256)."""
    repo, bin_dir, project = script_tree(tmp_path, tsv_text(T1_ROWS))
    res = run_bash(tmp_path, repo, bin_dir, project, ["experiments/exp01_pilot/p3_r2.sbatch", "soap"], dry=False,
                   SLURM_JOB_NAME="exp01-P3-r2-soap")
    assert res.returncode == 0, res.stderr
    lines = [x for x in res.stdout.splitlines() if x.startswith("run ") and " exit " in x]
    assert lines == ["run 1 lr1e-3_c soap exit 0", "run 2 lr1e-3_c soap exit 0", "run 3 lr3e-3_c soap exit 0"]
    calls = (project / "calls.txt").read_text().splitlines()
    assert [c.split("--save-every ")[1] for c in calls] == ["2043", "128", "8"]
