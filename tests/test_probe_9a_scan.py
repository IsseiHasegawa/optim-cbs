"""Spec 9-1 sec. 18.1 and 18.2, the c-hat scan: probe_9a_runs.py scan, process 1 of probe_9a.py with the scan's kind of
arguments on the CPU with tiny runs, probe_9a_scan.sbatch and probe_9a_scan_submit.sh with stand-ins, and
probe_9a_analysis.py --costs-only --scan on copies written by a real process."""
import collections
import json
import shlex
import shutil

import pytest

import probe_9a_helpers as H
import probe_9a_trees as TR
import test_probe_9a_jobs as J
from test_probe_9a_jobs import data, eager, runs  # noqa: F401 (fixtures)

P, RUNS, AN, T = H.P, H.RUNS, H.AN, H.T
C7 = ["0.015625", "0.03125", "0.0625", "0.125", "0.25", "0.5", "1"]
SMALL_SCAN = ["--grid", "8", "16", "--n-sel", "3", "--n-held", "3", "--c", *C7, "--matrices", "--e-sel", "16",
              "--e-eval", "16", "--g", "0", "--h", "0", "--b-ref", "32", "--n-ref", "4", "--precisions", "fp32",
              "--wd-off-b", "--big-eval", "16", "0.0625", "32", "fp32", "--wandb-group", RUNS.SCAN_GROUP]


# ----------------------------------------------------------------------------- probe_9a_runs.py scan

def test_scan_runs_estimate_names_commands_and_files(capsys, monkeypatch):
    """Spec 9-1 sec. 18.1: 341,024 gradient and 1,163,264 fp32 evaluated sequences per checkpoint; est 1.67 GPU-h
    (5,999.0 s), cap 2.51, --time 02:46:00, four jobs 13.36 SU and caps 20.08 SU; the process-1 command of sec. 18.1;
    run names exp02-probe-9A-scan_<m>_B256_ot8_s101_u<u>_j<job>; the copy list; the cost job unchanged."""
    s = RUNS.scan_settings()
    n = RUNS.counts(s)
    assert n["grad"] == dict(probes=140_032, repeats=4_384, g=0, refs=196_608) and n["grad_total"] == 341_024
    assert n["evals"] == dict(fp32=1_032_192 + 131_072) and n["hvps"] == 0
    terms, seconds = RUNS.scan_job_seconds()
    assert terms["cold"] == 644 and terms["warm"] == 2 * 33 and round(seconds, 1) == 5999.0
    assert RUNS.estimate("scan") == (1.67, 2.51) and RUNS.time_text(2.51) == "02:46:00"
    lines, submits = RUNS.plan("", list(H.METHODS), "scan")
    assert "estimate of the planned jobs: 6.68 GPU-h = 13.36 SU" in lines and any(
        "planned caps 20.08 SU" in x for x in lines)
    assert submits == [f"submit exp02-probe-9A-scan-{m} 02:46:00" for m in H.METHODS]
    argv = RUNS.scan_argv("klsoap", "777", "1700000000", "/P")
    assert argv[2:] == ["--process", "1", "--out", "/P/exp02/probe9A_scan/777", "--ledger-dir", "/P/ledger/runs",
                        "--wandb-group", "exp02-probe-9A-scan", "--est-gpu-hours", "1.67", "--cap-gpu-hours", "2.51",
                        "--job-start", "1700000000", "--checkpoints",
                        *[c.path for c in RUNS.scan_checkpoints("klsoap", "/P")],
                        "--grid", "8", "16", "256", "4096", "--n-sel", "16", "--n-held", "16", "--c", *C7,
                        "--matrices", "--e-sel", "1024", "--e-eval", "1024", "--g", "0", "--h", "0", "--b-ref",
                        "16384", "--n-ref", "8", "--precisions", "fp32", "--wd-off-b", "--big-eval", "256", "0.0625",
                        "8192", "fp32"]
    a = P.parse_args(argv[2:])
    P.check_settings(a)
    assert P.settings_of(a) == s and a.timing is None and a.matrices == [] and a.wd_off_b == []
    ck = RUNS.scan_checkpoints("klsoap", "/P")[1]
    assert RUNS.probe_run_id("klsoap", ck, "777", RUNS.SCAN_GROUP) == \
        "exp02-probe-9A-scan_klsoap_B256_ot8_s101_u10220_j777"
    names = [x for x, _ in RUNS.job_files("777", "adamw", "scan")]
    assert names == ["sacct.txt", "slurm/exp02-probe-9A-scan-adamw-777.out", "process1.json", "process1.log"] + [
        f"{d}/exp02-probe-9A-scan_adamw_B256_ot8_s101_u{u}_j777.{e}" for u in (5110, 10220)
        for d, e in (("rows", "jsonl"), ("ledger", "json"))]
    monkeypatch.setenv("PROJECT", "/P")
    assert RUNS.main(["scan", "checkargv", "muon"]) == 0
    assert capsys.readouterr().out.split("\n")[:-1] == RUNS.scan_argv("muon", "<jobid>", "0", "/P") + [
        "--check-only", "--job-id", "<jobid>"]
    assert RUNS.main(["scan", "checkpoints", "muon"]) == 0 and capsys.readouterr().out.count("\n") == 2
    for bad in (["scan", "argv", "1", "soap", "7", "1"], ["scan", "checkargv", "1", "soap"], ["scan", "x"]):
        assert RUNS.main(bad) == 1
    assert RUNS.estimate() == (2.0, 3.0) and RUNS.probe_run_id("muon", RUNS.checkpoints("muon", "/P")[3], "777") == \
        "exp02-probe-9A_muon_B256_ot8_s101_u5110_j777"  # the cost job's values and names


# ----------------------------------------------------------------------------- process 1 with the scan's arguments

def scan_copy(runs, tmp_path, monkeypatch, capsys, method="muon"):
    """Process 1 of the scan's kind on two checkpoints of a tiny run into tmp_path/copy (rows/, process1.json and its
    log)."""
    run = runs[(method, "nd")]
    job = J.Job(tmp_path / "p1", monkeypatch)
    monkeypatch.setattr(T, "run_id_suffix", lambda tag: "_j7")
    capsys.readouterr()
    assert job.main("--process", "1", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), *SMALL_SCAN) == 0
    copy_dir = tmp_path / "copy"
    (copy_dir / "rows").mkdir(parents=True)
    for f in job.out.glob("*.jsonl"):
        shutil.copy(f, copy_dir / "rows")
    shutil.copy(job.out / "process1.json", copy_dir)
    (copy_dir / "process1.log").write_text(capsys.readouterr().out)
    return copy_dir, job


def test_scan_process1_names_and_rows(runs, data, tmp_path, monkeypatch, capsys):
    """The scan's run names begin with its W&B group (spec 9-1 sec. 18.2); no G, HVP or wd_off; A of the whole model in
    fp32 at every c; the held-out probes of the big-eval B also on E_big."""
    copy_dir, job = scan_copy(runs, tmp_path, monkeypatch, capsys)
    rows = job.rows()
    assert sorted(rows) == [f"exp02-probe-9A-scan_muon_B8_ot0.01122_s7_u{u}_j7" for u in (10, 16)]
    for rs in rows.values():
        assert collections.Counter(r["role"] for r in rs) == dict(v1=1, warmup=2, baseline=2, sel=6, held=6, repeat=3,
                                                                  ref_sel=4, ref_held=4, checkpoint=1)
        probes = [r for r in rs if r["role"] in ("sel", "held", "ref_sel", "ref_held")]
        assert all(set(r["A"]) == {"whole"} and set(r["A"]["whole"]) == {"fp32"} and list(r["A"]["whole"]["fp32"])
                   == C7 for r in probes)
        assert not any("uHu" in r or "inner" in r or "wd_off" in r for r in probes)
        assert [("A_big" in r) for r in probes] == [r["role"] == "held" and r["B"] == 16 for r in probes]
    rec = next(iter(job.ledgers().values()))
    assert rec["wandb_group"] == "exp02-probe-9A-scan" and rec["process"] == 1 and "mode_deterministic" not in rec


def test_the_analysis_scan_reads_a_real_copy(runs, data, tmp_path, monkeypatch, capsys):
    """--costs-only --scan on a copy of process 1 only: read without missing_processes; per checkpoint only its times,
    checks and V3; the pooled block over 2 checkpoints x (2 grid B + 2 reference sizes)."""
    copy_dir, _ = scan_copy(runs, tmp_path, monkeypatch, capsys, method="adamw")
    out = tmp_path / "scan.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--costs-only", "--scan"]) == 0
    res = json.loads(out.read_text())
    assert res["missing_processes"] == {} and res["not_read"] == {} and res["scan"] is True
    assert all(set(ck) == {"copy", "deterministic", "times", "checks"} for ck in res["checkpoints"].values())
    pooled = res["scan_pooled"]
    assert pooled["n_checkpoints_read"] == 2 and pooled["n_cells"] == dict(grid_B=4, reference=4)
    assert pooled["big_E"]["n_checkpoints"] == 2 and H.forbidden_in(res) == []


# ----------------------------------------------------------------------------- probe_9a_scan.sbatch, _submit.sh

@pytest.mark.parametrize("name", TR.SCRIPTS[:2])
def test_scan_scripts_bash_syntax_and_header(name):
    assert J.subprocess.run(["/bin/bash", "-n", str(H.EXP / name)]).returncode == 0
    text = (H.EXP / name).read_text()
    if name.endswith(".sbatch"):
        assert text.splitlines()[:5] == ["#!/bin/bash", "#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1",
                                         "#SBATCH --output=logs/%x-%j.out", "#SBATCH --no-requeue"]
    else:
        assert f"SACCT_START={RUNS.SACCT_START}" in text


def test_scan_sbatch_dry_run_and_job_log(tmp_path):
    t = TR.Tree(tmp_path / "dry", "scan")
    res = t.run([t.sbatch, "klsoap"], TORCH_X="1")
    assert res.returncode == 0, res.stderr
    out = [t.placeholder(x) for x in res.stdout.splitlines()]
    assert [x for x in out if x.startswith("checkpoint ")] == [f"checkpoint {c.path}" for c in
                                                                RUNS.scan_checkpoints("klsoap", "/P")]
    assert "checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, p3c7_runs.py " \
           "equal to 5aa8058, probe_core.py equal to f1f4884, the checkpoints present" in out
    cmds = J.dry_commands(out)
    assert list(cmds) == ["process 1"] and cmds["process 1"][0] == "-u CUBLAS_WORKSPACE_CONFIG"
    assert J.start_free(cmds["process 1"][1]) == J.start_free(RUNS.scan_argv("klsoap", J.JOB_ID, "0", "/P"))
    assert out[-1] == "DRY_RUN: nothing was run" and t.calls() == [] and not t.out.exists()
    for case, env, code in (("ok", {}, 0), ("p1", dict(FAKE_P1_EXIT="3"), 1), ("hit", dict(FAKE_HIT="1"), 1)):
        t = TR.Tree(tmp_path / case, "scan")
        res = t.run([t.sbatch, "muon"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-scan-muon",
                    CUBLAS_WORKSPACE_CONFIG=":16:8", **env)
        assert res.returncode == code, res.stdout + res.stderr
        out = res.stdout.splitlines()
        assert f"process 1 exit {env.get('FAKE_P1_EXIT', 0)}" in out
        assert out[-1] == (f"V8: {1 if case == 'hit' else 0} 'torch._dynamo hit config' line(s) in the logs of this "
                           "job's processes")
        assert [c.split()[:2] for c in t.calls()] == [["0", "unset"]] and "--process 1" in t.calls()[0]
        assert sorted(p.name for p in t.out.iterdir()) == ["process1.log"]


@pytest.mark.parametrize("args, env, code, message", [
    (["adamw"], dict(SLURM_JOB_NAME="exp02-probe-9A-adamw"), 1, "is not exp02-probe-9A-scan-adamw"),
    (["adamw"], dict(FAKE_DIRTY="1"), 1, "not clean"),
    (["adamw"], dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
    (["adamw"], dict(FAKE_P3C7_DIFF="1"), 2, "p3c7_runs.py differs from 5aa8058; refusing to run"),
    (["adamw"], dict(FAKE_CORE_DIFF="1"), 2, "probe_core.py differs from f1f4884; refusing to run"),
    (["adamw"], dict(missing="1"), 2, "is missing; refusing to run"),
    (["adamw"], dict(kl_opt="1"), 1, "kl_opt.py missing"),
    (["adamw"], dict(out="1"), 1, "exists; refusing to run"),
    ([], {}, 1, "usage"),
])
def test_scan_sbatch_refusals(tmp_path, args, env, code, message):
    t = TR.Tree(tmp_path, "scan")
    env = {"SLURM_JOB_NAME": "exp02-probe-9A-scan-adamw", **env}
    if env.pop("missing", None):
        J.Path(RUNS.scan_checkpoints("adamw", str(t.project))[0].path).unlink()
    if env.pop("kl_opt", None):
        (t.repo / "third_party" / "kl_opt.py").unlink()
    if env.pop("out", None):
        t.out.mkdir(parents=True)
    res = t.run([t.sbatch, *args], dry=False, **env)
    assert res.returncode == code and message in res.stderr, res.stdout + res.stderr
    assert t.calls() == []


def test_scan_submit_dry_run_and_refusals(tmp_path):
    t = TR.Tree(tmp_path, "scan")
    res = t.run([t.submit], FAKE_SACCT="9|exp02-probe-9A-det-adamw|COMPLETED|00:30:00")
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert sum(x.startswith("checkpoint ") for x in out) == 8
    assert "total: spent 1.00 SU (exp02- rows since 2026-10-22) + planned caps 20.08 SU = 21.08 SU (limit 360 SU)" \
        in out
    dry = [shlex.split(x[len("DRY_RUN: "):]) for x in out if x.startswith("DRY_RUN: ") and "nothing" not in x]
    assert dry == [["sbatch", "--job-name", f"exp02-probe-9A-scan-{m}", "--time", "02:46:00", t.sbatch, m]
                   for m in H.METHODS]
    calls = (t.project / "check_calls.txt").read_text().splitlines()
    assert [c.split(" ", 2)[2] for c in calls] == [" ".join(RUNS.job_check_argv("scan", "1", m, str(t.project))[1:])
                                                   for m in H.METHODS]
    for env, message in ((dict(FAKE_CORE_DIFF="1"), "probe_core.py differs from f1f4884"),
                         (dict(FAKE_P3C7_DIFF="1"), "p3c7_runs.py differs from 5aa8058"),
                         (dict(FAKE_QUEUE="  49700099 exp02-probe-9A-det-muon  RUNNING       0:10"), "in the queue"),
                         (dict(FAKE_CHECK_EXIT="2"), "--check-only failed for adamw process 1"),
                         (dict(FAKE_SACCT="9|exp02-big|COMPLETED|7-12:00:00"), "plan refused"),
                         (dict(FAKE_CODE_DIFF="1"), "differ from f54abb7")):
        res = t.run([t.submit], dry=False, **env)
        assert res.returncode == 1 and message in res.stderr, (env, res.stderr)
    assert t.sbatch_calls() == []
    res = t.run([t.submit, "soap"], dry=False)
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "exp02-probe-9A-scan-soap 7001"


def test_scan_the_analysis_reads_the_job_log_of_the_real_sbatch(runs, data, tmp_path, monkeypatch, capsys):
    """probe_9a_scan.sbatch with the stand-ins, its probe_9a.py printing the log of a real CPU process 1 again; the
    closing V8 line is not a hit: (a) every checkpoint read, exit 0; (b) a hit at the end of process 1: its last
    checkpoint is not read (V8), the pooled block holds the other one only."""
    (tmp_path / "real").mkdir()
    real, _ = scan_copy(runs, tmp_path / "real", monkeypatch, capsys)
    last = "exp02-probe-9A-scan_muon_B8_ot0.01122_s7_u16_j7"
    for case, hits in (("a", 0), ("b", 1)):
        t = TR.Tree(tmp_path / case, "scan")
        res = t.run([t.sbatch, "muon"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-scan-muon", FAKE_REPLAY=str(real),
                    **(dict(FAKE_HIT="1") if hits else {}))
        assert res.returncode == hits, res.stdout + res.stderr
        line = f"V8: {hits} 'torch._dynamo hit config' line(s) in the logs of this job's processes"
        assert res.stdout.splitlines()[-1] == line and AN.SBATCH_V8.fullmatch(line)
        dest = tmp_path / f"copy_{case}"
        for name, src in RUNS.job_files(J.JOB_ID, "muon", "scan"):
            if name.startswith("slurm/"):
                (dest / "slurm").mkdir(parents=True)
                (dest / name).write_text(res.stdout + res.stderr)
        shutil.copy(t.out / "process1.log", dest)
        shutil.copy(real / "process1.json", dest)
        shutil.copytree(real / "rows", dest / "rows")
        out = tmp_path / f"{case}.json"
        code = AN.main([str(dest), "--out", str(out), "--costs-only", "--scan"])
        result = json.loads(out.read_text())
        assert result["job_failures"] == {} and result["missing_processes"] == {}
        if hits:
            assert code == 3 and result["not_read"] == {
                last: ["V8: 1 'torch._dynamo hit config' line(s) in process1.log during this checkpoint"]}
            assert result["scan_pooled"]["n_checkpoints_read"] == 1
        else:
            assert code == 0 and result["not_read"] == {} and result["scan_pooled"]["n_checkpoints_read"] == 2
