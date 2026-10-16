"""Tests for spec 2-1 (specs/exp01/2-1_p2_jobs_and_check.md sec. 5, T1-T7): experiments/exp01_pilot/p2_check.py
applies the P2 criteria of the README (with clarifications C1-C10) to a synthetic input directory.

CPU only, no network, no W&B. The job ids are synthetic, so no real P2 output is read.
"""
import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments" / "exp01_pilot" / "p2_check.py"
JOBS = dict(adamw=11111111, soap=22222222, muon=33333333, klsoap=44444444)
COMMIT = "0123456789abcdef" * 2 + "01234567"
# Synthetic tokens/s per method and B (the 2026-09-25 values for adamw, soap, muon, so that the ratio is 1).
TPS = dict(adamw=(974_813, 1_078_471, 1_084_750, 1_086_026, 1_084_578),
           soap=(340_449, 715_286, 969_839, 1_056_765, 1_080_548),
           muon=(543_346, 889_399, 1_036_914, 1_073_622, 1_085_161),
           klsoap=(300_000, 650_000, 900_000, 1_000_000, 1_050_000))
BATCHES = (16, 64, 256, 1024, 4096)
POINTS = {16: 0, 64: 0, 256: 2, 1024: 8, 4096: 34}
EVAL_SIZES = ("256", "256", "1024", "2048", "all", "all")
DEV_SEQS = 11_791


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return load_module(SCRIPT, "p2_check")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def edit_json(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    write_json(path, obj)


def tokens_per_s(method, batch, tag):
    # K check runs: nodiag 1% faster than r1 = r2, so the overhead is 1% and the spread 0.
    tps = TPS[method][BATCHES.index(batch)]
    return tps * 1.01 if tag == "nodiag" else tps


def throughput(method, batch, tag):
    tps = tokens_per_s(method, batch, tag)
    step = batch * 1024 / tps
    refresh = method in ("soap", "klsoap")
    return dict(steps_done=220, tokens_seen=220 * batch * 1024, first_train_loss=10.9, final_train_loss=7.2,
                final_val_loss=7.3, startup_s=40.0, import_s=8.0, measured_steps=200, tokens_per_s=tps,
                step_time_median_s=step * 0.98, step_time_p90_s=step * 1.2, opt_step_median_s=0.005,
                soap_refresh_opt_step_median_s=0.2 if refresh else None, soap_refresh_count=20 if refresh else 0,
                peak_vram_allocated_gb=4.0 + batch / 400, peak_vram_reserved_gb=6.0 + batch / 300,
                eval_time_total_s=25.0 + POINTS[batch] * 0.4, checkpoint_time_total_s=0.6,
                wall_time_s=80.0 + 220 * step, loop_time_s=60.0 + 220 * step)


def make_inputs(P, root):
    """An input directory that meets every P2 criterion, with K = 5 staying (overheads 1%, spreads 0)."""
    stat, sacct = [], ["JobID|JobName|State|ExitCode|Elapsed|NodeList"]
    for i, m in enumerate(P.METHODS, 1):
        job = JOBS[m]
        log = [f"job {job} on w00{i}, commit {COMMIT}"]
        for n, batch, tag in P.job_runs(m):
            rid = P.run_id(m, batch, job, tag)
            rec = {k: f"value of {k}" for k in P.T.REQUIRED_AT_START}
            rec.update(run_id=rid, protocol_revision=COMMIT, role="pilot", method=m, experiment="exp01",
                       status="complete", slurm_job_id=str(job), host=f"w00{i}", nonfinite_fields=[],
                       final_eval_seconds=20.0, final_val_loss_full_fp32=7.3, actual_gpu_hours=0.05,
                       peak_vram_before_final_eval_gb=5.0, peak_vram_after_final_eval_gb=5.5,
                       env=dict(node_jobs_at_start=2, node_jobs_at_end=3),
                       throughput=throughput(m, batch, tag))
            write_json(root / "ledger" / f"{rid}.json", rec)
            curve = [{"kind": "point", "step": 5 * (j + 1), "eval_seconds": 0.4, "eval_seqs": 256,
                      "nonfinite_fields": []} for j in range(POINTS[batch])]
            curve += [{"kind": "final_subset", "step": 220, "eval_seconds": 0.45, "eval_seqs": 256,
                       "nonfinite_fields": []},
                      {"kind": "final_dev_full_fp32", "step": 220, "eval_seconds": 20.0, "eval_seqs": DEV_SEQS,
                       "nonfinite_fields": []}]
            write_jsonl(root / "ckpt" / rid / "eval_curve.jsonl", curve)
            stat.append(f"/ocean/projects/x/ihasegaw/checkpoints/{rid}/final.pt 401600000")
            log += [f"run {rid}: P=33,460,992 params", f"run {n} {tag or '-'} {m} exit 0"]
        if m == "adamw":
            log.append("eval exit 0")
        (root / "slurm").mkdir(parents=True, exist_ok=True)
        (root / "slurm" / f"{P.JOB_NAMES[m]}-{job}.out").write_text("\n".join(log) + "\n")
        sacct.append(f"{job}|{P.JOB_NAMES[m]}|COMPLETED|0:0|00:30:00|w00{i}")
    (root / "final_pt_stat.txt").write_text("\n".join(stat) + "\n")
    (root / "sacct.txt").write_text("\n".join(sacct) + "\n")
    lines = []
    for comp in (False, True):
        for prec in ("bf16", "fp32"):
            for j, size in enumerate(EVAL_SIZES):
                n = DEV_SEQS if size == "all" else int(size)
                warm = j in (0, 4)
                lines.append(dict(run_id=P.run_id("adamw", 1024, JOBS["adamw"]), step=220, tokens=220 * 1024 * 1024,
                                  size=size, eval_seqs=n, precision=prec, compile=comp, loss=7.3,
                                  seconds=n * 0.002 + (5.0 if warm else 0.0), peak_vram_gb=3.0, nonfinite_fields=[]))
    write_jsonl(root / "eval_checkpoint.jsonl", lines)


@pytest.fixture
def root(P, tmp_path):
    r = tmp_path / "in"
    make_inputs(P, r)
    return r


def ledger(P, root, m, batch, tag=None):
    return root / "ledger" / f"{P.run_id(m, batch, JOBS[m], tag)}.json"


def check(P, root, tmp_path, capsys, *extra):
    out = tmp_path / "verdict.json"
    code = P.main(["--in-dir", str(root), "--jobs", *map(str, JOBS.values()), "--commit", COMMIT, "--out", str(out),
                   "--fig-dir", str(tmp_path / "figs"), *extra])
    text = out.read_text()
    res = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))
    return code, res, capsys.readouterr().out


@pytest.fixture
def no_figures(P, monkeypatch):
    """The figures take seconds per call; T7 covers them, the other tests check the verdict only."""
    monkeypatch.setattr(P, "write_figures", lambda res, meta, fig_dir: [])


def failed(res):
    return res["overall"]["failed"]


# ----------------------------------------------------------------------------- T1

def test_t1_all_pass(P, root, tmp_path, capsys):
    code, res, out = check(P, root, tmp_path, capsys)
    assert code == 0 and res["overall"]["verdict"] == "PASS", out
    assert out.splitlines()[-2] == "P2: PASS"
    assert len(res["runs"]) == 24 and all(r["verdict"] == "PASS" for r in res["runs"])
    assert res["k_check"]["decision"] == "K = 5 stays"
    assert res["evaluation"]["status"] == "complete" and res["overall"]["evaluation_measurement"] == "complete"
    assert res["expected_point_evaluations"] == {str(b): n for b, n in POINTS.items()}
    assert res["protocol_revision_not_commit"] == [] and res["nonfinite_fields"] == []
    assert set(res["inputs"]["sha256"]) >= {"sacct.txt", "final_pt_stat.txt", "eval_checkpoint.jsonl"}
    assert all(v is not None for v in res["inputs"]["sha256"].values())
    (tmp_path / "t1_stdout.txt").write_text(out)


def test_t1_command_line(P, root, tmp_path):
    """The script as run on the Mac: a subprocess, exit code 0."""
    import subprocess
    import sys
    res = subprocess.run([sys.executable, str(SCRIPT), "--in-dir", str(root), "--jobs", *map(str, JOBS.values()),
                          "--commit", COMMIT, "--out", str(tmp_path / "v.json"), "--fig-dir", str(tmp_path / "f")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "P2: PASS" in res.stdout


# ----------------------------------------------------------------------------- T2: one failure at a time

def set_tp(key, value):
    return lambda rec: rec["throughput"].__setitem__(key, value)


def set_field(key, value):
    return lambda rec: rec.__setitem__(key, value)


T2_CASES = [
    ("log exit 1", None, "adamw B64 -: 1"),
    ("stopped_cap", set_field("status", "stopped_cap"), "adamw B64 -: 1"),
    ("steps_done 219", set_tp("steps_done", 219), "adamw B64 -: 1"),
    ("measured_steps 199", set_tp("measured_steps", 199), "adamw B64 -: 1"),
    ("nonfinite_fields", set_field("nonfinite_fields", ["throughput.wall_time_s"]), "adamw B64 -: 1"),
    ("null REQUIRED_AT_START", set_field("gpu_model", None), "adamw B64 -: 2"),
    ("null step_time_p90_s", set_tp("step_time_p90_s", None), "adamw B64 -: 2"),
    ("null final_eval_seconds", set_field("final_eval_seconds", None), "adamw B64 -: 2"),
    ("soap refresh 19", set_tp("soap_refresh_count", 19), "soap B64 -: 2"),
    ("peak 70.01", set_tp("peak_vram_reserved_gb", 70.01), "adamw B64 -: 3"),
]


@pytest.mark.usefixtures("no_figures")
@pytest.mark.parametrize("name, change, cid", T2_CASES, ids=[c[0] for c in T2_CASES])
def test_t2_one_failure(P, root, tmp_path, capsys, name, change, cid):
    m = cid.split()[0]
    if change is None:
        log = root / "slurm" / f"{P.JOB_NAMES[m]}-{JOBS[m]}.out"
        log.write_text(log.read_text().replace(f"run 4 - {m} exit 0", f"run 4 - {m} exit 1"))
    else:
        edit_json(ledger(P, root, m, 64), change)
    code, res, out = check(P, root, tmp_path, capsys)
    assert code == 1 and res["overall"]["verdict"] == "FAIL"
    assert failed(res) == [cid], failed(res)
    assert f"P2: FAIL (failed: {cid})" in out


@pytest.mark.usefixtures("no_figures")
def test_t2_peak_70_passes(P, root, tmp_path, capsys):
    edit_json(ledger(P, root, "adamw", 64), set_tp("peak_vram_reserved_gb", 70.0))
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 0 and failed(res) == []


@pytest.mark.usefixtures("no_figures")
def test_t2_null_peak_fails_2_and_3(P, root, tmp_path, capsys):
    edit_json(ledger(P, root, "adamw", 64), set_tp("peak_vram_reserved_gb", None))
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == ["adamw B64 -: 2", "adamw B64 -: 3"]


@pytest.mark.usefixtures("no_figures")
def test_t2_non_finite_loss(P, root, tmp_path, capsys):
    edit_json(ledger(P, root, "muon", 256), set_tp("final_train_loss", None))
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == ["muon B256 -: 1"]


@pytest.mark.usefixtures("no_figures")
def test_t2_duplicate_log_line(P, root, tmp_path, capsys):
    log = root / "slurm" / f"{P.JOB_NAMES['soap']}-{JOBS['soap']}.out"
    log.write_text(log.read_text() + "run 2 - soap exit 0\n")
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == ["soap B64 -: 1"]


# ----------------------------------------------------------------------------- T3, T3b: K check

def test_t3_decision_boundaries(P):
    assert P.k_decision([0.03, 0.01], [0.0, 0.0]) == "K = 5 stays"
    assert P.k_decision([math.nextafter(0.03, 1), 0.01], [0.0, 0.0]) == "K = 10 repeat needed"
    assert P.k_decision([0.01, 0.02], [0.01, 0.01]) == "K = 5 stays"  # spread 0.01: decided
    assert P.k_decision([0.01, 0.02], [0.0, math.nextafter(0.01, 1)]) == "K check inconclusive"
    assert P.k_decision([0.10, 0.01], [math.nextafter(0.01, 1), 0.0]) == "K check inconclusive"  # spread first
    assert P.k_decision([-0.01, -0.02], [0.0, 0.0]) == "K = 5 stays"


def test_t3_arithmetic(P):
    assert P.k_overhead(100.0, 100.0, 103.0) == pytest.approx(0.03, abs=1e-15)
    assert P.k_overhead(98.0, 102.0, 100.0) == 0.0
    assert P.spread(99.0, 101.0) == pytest.approx(0.02, abs=1e-15)


def set_k(P, root, m, r1, r2, nodiag):
    for tag, v in (("r1", r1), ("r2", r2), ("nodiag", nodiag)):
        edit_json(ledger(P, root, m, 16, tag), set_tp("tokens_per_s", v))


@pytest.mark.usefixtures("no_figures")
@pytest.mark.parametrize("larger", ["adamw", "klsoap"])
def test_t3_larger_decides(P, root, tmp_path, capsys, larger):
    other = "klsoap" if larger == "adamw" else "adamw"
    set_k(P, root, larger, 1e6, 1e6, 1.05e6)
    set_k(P, root, other, 1e6, 1e6, 1.01e6)
    code, res, out = check(P, root, tmp_path, capsys)
    k = res["k_check"]
    assert k["methods"][larger]["overhead"] == pytest.approx(0.05) and k["larger_overhead"] == pytest.approx(0.05)
    assert code == 4 and res["overall"]["verdict"] == "PENDING (K = 10 repeat)" and failed(res) == []
    assert "P2: PENDING (K = 10 repeat)" in out


@pytest.mark.usefixtures("no_figures")
def test_t3_inconclusive(P, root, tmp_path, capsys):
    set_k(P, root, "klsoap", 0.99e6, 1.01e6, 1.0e6)  # spread 2%, overhead 0
    code, res, out = check(P, root, tmp_path, capsys)
    assert res["k_check"]["methods"]["klsoap"]["spread"] == pytest.approx(0.02)
    assert code == 4 and res["overall"]["verdict"] == "PENDING (K check inconclusive)"
    assert "P2: PENDING (K check inconclusive)" in out


@pytest.mark.usefixtures("no_figures")
def test_t3_failure_wins_over_pending(P, root, tmp_path, capsys):
    set_k(P, root, "adamw", 1e6, 1e6, 1.05e6)
    edit_json(ledger(P, root, "muon", 64), set_field("status", "failed"))
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and res["overall"]["verdict"] == "FAIL" and res["k_check"]["decision"] == "K = 10 repeat needed"


def stats_as_train(step_times, batch, measure_skip=20):
    """tokens_per_s and step_time_median_s as train.py computes them (scripts/train.py lines 1388-1399)."""
    measured = step_times[measure_skip:]
    return dict(tokens_per_s=len(measured) * batch * 1024 / sum(measured),
                step_time_median_s=statistics.median(measured), measured_steps=len(measured))


@pytest.mark.usefixtures("no_figures")
@pytest.mark.parametrize("c, decision, code", [(0.004, "K = 5 stays", 0), (0.02, "K = 10 repeat needed", 4)])
def test_t3b_realistic_k_check(P, root, tmp_path, capsys, c, decision, code):
    """Diagnostics on every 5th update u (train.py diag_now = u % K == 0) cost c each; the nodiag run has none. The
    mean-based overhead is c / 5 / base (1.6% and 8%); the median-based one (recorded only) is 0 in both cases."""
    base = 0.05
    with_diag = [base + (c if u % 5 == 0 else 0.0) for u in range(1, 221)]
    no_diag = [base] * 220
    for m in P.K_METHODS:
        for tag, times in (("r1", with_diag), ("r2", with_diag), ("nodiag", no_diag)):
            s = stats_as_train(times, 16)
            edit_json(ledger(P, root, m, 16, tag), lambda rec: rec["throughput"].update(s))
    got, res, _ = check(P, root, tmp_path, capsys)
    for m in P.K_METHODS:
        e = res["k_check"]["methods"][m]
        assert abs(e["overhead"] - c / 5 / base) <= 1e-9, e
        assert e["median_overhead"] == 0.0 and e["spread"] == 0.0
    assert res["k_check"]["decision"] == decision and got == code


# ----------------------------------------------------------------------------- T4: cost basis and SU

def test_t4_cost_and_su(P, root, tmp_path, capsys, no_figures):
    assert P.su_per_1e9_tokens(1e6) == pytest.approx(2e9 / 3.6e9, rel=1e-15)
    assert P.su_per_1e9_tokens(None) is None
    sacct = (root / "sacct.txt").read_text().replace("00:30:00", "01:00:00", 1).replace("|00:30:00|w004",
                                                                                         "|1-02:00:00|w004")
    (root / "sacct.txt").write_text(sacct)
    code, res, out = check(P, root, tmp_path, capsys)
    su = res["su"]
    assert su["J1"]["su"] == pytest.approx(2.0) and su["J2"]["su"] == pytest.approx(1.0)
    assert su["J4"]["su"] == pytest.approx(52.0) and su["total_su"] == pytest.approx(56.0)
    assert su["cap_su"] == 14.6
    assert su["J1"]["runs_actual_gpu_hours"] == pytest.approx(7 * 0.05)
    assert su["J1"]["outside_runs_hours"] == pytest.approx(1.0 - 7 * 0.05)
    primary = {(r["method"], r["batch"]): r["recorded"] for r in res["runs"]
               if r["tag"] in (None, P.primary_tag(r["method"]))}
    assert len(primary) == 20
    for (m, b), rec in primary.items():
        assert rec["su_per_1e9_tokens"] == pytest.approx(2e9 / (3600 * TPS[m][BATCHES.index(b)]), rel=1e-12)
        if m == "klsoap":
            assert rec["ratio_to_0925"] is None and "ratio_to_0925" in rec["notes"]
        else:
            assert rec["ratio_to_0925"] == 1.0
        assert rec["final_pt_mb"] == 401.6 and rec["final_subset_eval_seconds"] == 0.45
        assert rec["point_eval_count"] == POINTS[b] == rec["point_eval_count_expected"]
        assert rec["point_eval_median_s"] == (0.4 if POINTS[b] else None)
        assert rec["host"] and rec["node_jobs_at_start"] == 2 and rec["node_jobs_at_end"] == 3
        tp = throughput(m, b, P.primary_tag(m))
        want = tp["loop_time_s"] - 200 * b * 1024 / tp["tokens_per_s"] - tp["eval_time_total_s"] - 0.6
        assert rec["residual_s"] == pytest.approx(want, rel=1e-12)
    assert [r["recorded"]["cold_start"] for r in res["runs"] if r["method"] == "adamw"] == [True] + [False] * 6
    assert "point_eval_median_s" in primary[("soap", 16)]["notes"]


# ----------------------------------------------------------------------------- T5: evaluation table

def test_t5_evaluation_table(P, root, tmp_path, capsys, no_figures):
    code, res, _ = check(P, root, tmp_path, capsys)
    lines = res["evaluation"]["lines"]
    assert len(lines) == 24
    warm = [(r["compile"], r["precision"], r["size"]) for r in lines if r["warm_up"]]
    assert warm == [(c, p, s) for c in (False, True) for p in ("bf16", "fp32") for s in ("256", "all")]
    assert len(res["evaluation"]["clean"]) == 16
    for r in lines:
        n = DEV_SEQS if r["size"] == "all" else int(r["size"])
        assert r["eval_seqs"] == n and r["seconds_per_seq"] == pytest.approx(r["seconds"] / n, rel=1e-15)
    # The second 256 of each setting is the clean value (no warm-up seconds in the synthetic data).
    assert all(r["seconds_per_seq"] == pytest.approx(0.002) for r in res["evaluation"]["clean"])


def test_t5_wrong_order_is_incomplete(P, root, tmp_path, capsys, no_figures):
    path = root / "eval_checkpoint.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    code, res, out = check(P, root, tmp_path, capsys)
    assert code == 0 and res["evaluation"]["status"] == "incomplete"
    assert out.splitlines()[-2] == "P2: PASS (evaluation measurement incomplete)"


# ----------------------------------------------------------------------------- T6: missing and invalid inputs

@pytest.mark.usefixtures("no_figures")
def test_t6_missing_ledger(P, root, tmp_path, capsys):
    rel = f"ledger/{P.run_id('soap', 1024, JOBS['soap'])}.json"
    (root / rel).unlink()
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == [f"soap B1024 -: {i}" for i in (1, 2, 3)]
    run = next(r for r in res["runs"] if r["run_id"] == P.run_id("soap", 1024, JOBS["soap"]))
    assert all(c["note"] == f"{rel} missing" for c in run["criteria"])
    assert run["recorded"]["notes"]["ledger"] == f"{rel} missing" and run["recorded"]["tokens_per_s"] is None
    assert res["inputs"]["sha256"][rel] is None


@pytest.mark.usefixtures("no_figures")
def test_t6_missing_k_ledger(P, root, tmp_path, capsys):
    ledger(P, root, "klsoap", 16, "nodiag").unlink()
    code, res, out = check(P, root, tmp_path, capsys)
    assert code == 1 and res["k_check"]["decision"] is None
    assert res["k_check"]["methods"]["klsoap"]["overhead"] is None


@pytest.mark.usefixtures("no_figures")
def test_t6_missing_job_log(P, root, tmp_path, capsys):
    (root / "slurm" / f"{P.JOB_NAMES['muon']}-{JOBS['muon']}.out").unlink()
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == [f"muon B{b} -: 1" for b in BATCHES]
    assert all("missing" in r["criteria"][0]["note"] for r in res["runs"] if r["method"] == "muon")


@pytest.mark.usefixtures("no_figures")
@pytest.mark.parametrize("change", ["file", "skipped", "exit"])
def test_t6_evaluation_missing_or_failed(P, root, tmp_path, capsys, change):
    log = root / "slurm" / f"{P.JOB_NAMES['adamw']}-{JOBS['adamw']}.out"
    if change == "file":
        (root / "eval_checkpoint.jsonl").unlink()
    elif change == "skipped":
        log.write_text(log.read_text().replace("eval exit 0", "eval skipped: final.pt missing"))
    else:
        log.write_text(log.read_text().replace("eval exit 0", "eval exit 1"))
    code, res, out = check(P, root, tmp_path, capsys)
    assert code == 0 and res["overall"]["verdict"] == "PASS"
    assert res["evaluation"]["status"] == "incomplete" and res["evaluation"]["reasons"]
    assert out.splitlines()[-2] == "P2: PASS (evaluation measurement incomplete)"
    if change == "file":
        assert res["evaluation"]["lines"] is None and res["evaluation"]["note"] == "eval_checkpoint.jsonl missing"


@pytest.mark.usefixtures("no_figures")
def test_t6_other_protocol_revision(P, root, tmp_path, capsys):
    edit_json(ledger(P, root, "klsoap", 4096), set_field("protocol_revision", "f" * 40))
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 1 and failed(res) == ["klsoap B4096 -: 1"]
    assert res["protocol_revision_not_commit"] == [P.run_id("klsoap", 4096, JOBS["klsoap"])]


@pytest.mark.usefixtures("no_figures")
def test_t6_diverged(P, root, tmp_path, capsys):
    def diverge(rec):
        rec.update(status="diverged", failure_reason="non-finite loss at step 57", nonfinite_fields=[])
        rec["throughput"].update(steps_done=57, measured_steps=37)
    edit_json(ledger(P, root, "muon", 1024), diverge)
    code, res, _ = check(P, root, tmp_path, capsys)  # its log line says exit 0 (C8)
    assert code == 1 and failed(res) == ["muon B1024 -: 1"]


def test_t6_existing_out_and_figures(P, root, tmp_path):
    out = tmp_path / "verdict.json"
    out.write_text("{}")
    args = ["--in-dir", str(root), "--jobs", *map(str, JOBS.values()), "--commit", COMMIT, "--out", str(out),
            "--fig-dir", str(tmp_path / "figs")]
    with pytest.raises(SystemExit) as e:
        P.main(args)
    assert e.value.code == 3 and out.read_text() == "{}"
    out.unlink()
    (tmp_path / "figs").mkdir()
    (tmp_path / "figs" / "p2_fig3_peak_memory.png").write_text("old")
    with pytest.raises(SystemExit) as e:
        P.main(args)
    assert e.value.code == 3 and not out.exists()
    for bad in (["--commit", "0123abc"], ["--jobs", "1", "2", "3"]):
        with pytest.raises(SystemExit) as e:
            P.main(args[:2] + ["--jobs", *map(str, JOBS.values()), "--commit", COMMIT, "--out", str(out), *bad])
        assert e.value.code == 3


def test_t6_constants_match_train(P):
    assert P.expected_points() == POINTS
    assert P.job_runs("adamw") == [(1, 16, "r1"), (2, 16, "nodiag"), (3, 16, "r2"), (4, 64, None), (5, 256, None),
                                   (6, 1024, None), (7, 4096, None)]
    assert P.job_runs("muon") == [(1, 16, None), (2, 64, None), (3, 256, None), (4, 1024, None), (5, 4096, None)]
    assert P.run_id("klsoap", 16, 7, "nodiag") == "exp01-pilot-P2-r1_klsoap_B16_ot8_s101_j7_nodiag"


# ----------------------------------------------------------------------------- T7: figures

def test_t7_figures(P, root, tmp_path, capsys):
    code, res, out = check(P, root, tmp_path, capsys)
    figs = tmp_path / "figs"
    assert code == 0 and [f["figure"] for f in res["figures"]] == list(P.FIGURES)
    for name in P.FIGURES:
        assert (figs / f"{name}.png").stat().st_size > 10_000 and (figs / f"{name}.csv").read_text().count("\n") > 2
    assert all(f["text_problems"] == [] for f in res["figures"]), res["figures"]
    assert "layout problems" not in out


def test_t7_titles_and_labels(P, root, tmp_path, capsys, monkeypatch):
    kept = {}
    orig = P.make_figures

    def keep(res, meta):
        figs = orig(res, meta)
        kept.update(figs)
        return figs

    monkeypatch.setattr(P, "make_figures", keep)
    monkeypatch.setattr(P.PF.plt, "close", lambda fig: None)
    check(P, root, tmp_path, capsys)
    for name, (fig, header, rows) in kept.items():
        assert fig._suptitle is not None and fig._suptitle.get_text().startswith("P2: "), name
        source = [t.get_text() for t in fig.texts if t.get_text().startswith("exp01 P2, jobs")]
        assert len(source) == 1 and f"J1 {JOBS['adamw']}" in source[0] and COMMIT[:7] in source[0], name
        for ax in fig.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel(), name
        assert P.PF.text_problems(fig) == [], name
        P.PF.plt.close(fig)


def test_t7_figures_without_evaluation(P, root, tmp_path, capsys):
    (root / "eval_checkpoint.jsonl").unlink()
    code, res, _ = check(P, root, tmp_path, capsys)
    assert code == 0 and all(f["text_problems"] == [] for f in res["figures"]), res["figures"]
