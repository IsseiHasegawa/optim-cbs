"""Spec 9-1 sec. 4.4-4.7, 5, 6 and 13: the entry point probe_9a.py end to end on the CPU (both processes, the GPU T2
path with train.py's own final.pt, the ledger, the refusals before any work, the stops), probe_9a_runs.py (the
checkpoint list, the estimate, the row total, the GPU T2 command), and probe_9a.sbatch / probe_9a_submit.sh with
stand-ins for git, python, squeue, sacct and sbatch (DRY_RUN and real runs)."""
import collections
import copy
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import torch._dynamo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_9a_helpers as H  # noqa: E402

C, P, RUNS, T = H.C, H.P, H.RUNS, H.T
pytestmark = pytest.mark.skipif(not (H.REPO / "third_party" / "kl_opt.py").exists(),
                                reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    monkeypatch.setattr(torch._dynamo.config, "automatic_dynamic_shapes", False)
    for name in H.SLURM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    return H.shared(tmp_path_factory, "data", H.write_data)


@pytest.fixture(scope="session")
def runs(tmp_path_factory, data):
    return H.shared(tmp_path_factory, "runs", lambda out: H.make_runs(data, out))


# ----------------------------------------------------------------------------- probe_9a_runs.py

def test_runs_counts_and_estimate():
    """Spec 9-1 sec. 6: 279,072 gradient sequences per checkpoint, 786,432 evaluated sequences per precision (+ the
    8,192-sequence term and wd_off); sec. 13: process 2 0.25 h and one later compile per checkpoint of process 1; sec.
    16 J2: the two HVP trials of process 2, each as one process-1 HVP."""
    n = RUNS.counts()
    assert n["grad"] == dict(probes=69_888, repeats=4_384, g=8_192, refs=196_608) and n["grad_total"] == 279_072
    assert n["evals"] == dict(bf16=786_432 + 32_768, fp32=786_432 + 32_768 + 65_536) and n["hvps"] == 28
    terms, seconds = RUNS.checkpoint_seconds()
    assert round(terms["gradients"], 3) == 285.770 and round(terms["evaluations"], 3) == 1907.589
    assert round(seconds, 3) == 2673.359
    terms, seconds = RUNS.job_seconds()
    assert terms["cold"] == 644 and terms["warm"] == 3 * 33 and terms["timing"] == 180
    assert terms["process2"] == pytest.approx(900 + 2 * 360 / 28) and RUNS.P2_HVP == 16 and RUNS.P2_HVP_TRIALS == 2
    assert round(seconds / 3600, 4) == 1.9987
    assert RUNS.estimate() == (2.0, 3.0) and RUNS.time_text(3.0) == "03:15:00" and RUNS.time_text(2.761) == "03:01:00"
    e = RUNS.checkpoint_estimates()  # the ledger's per-checkpoint estimates sum to the job's
    assert abs(2 * e["full"] + e["timing"] + 2 * e["deterministic"] - seconds / 3600) < 1e-12


def test_runs_checkpoint_list_from_the_readme():
    paths = [c.path for c in RUNS.checkpoints("klsoap", "/P")]
    assert paths == [
        "/P/exp01/P3C7/ckpt/exp01-pilot-P3C7_klsoap_B64_ot0.04_s101_j49578771_R1/step_0000350.pt",
        "/P/exp01/P3C7/ckpt/exp01-pilot-P3C7_klsoap_B64_ot0.04_s101_j49578771_R1/step_0000375.pt",
        "/P/checkpoints/exp01-pilot-P3-r1_klsoap_B256_ot1_s101_j49499453_lr3e-3_c/step_0000128.pt",
        "/P/checkpoints/exp01-pilot-P5_klsoap_B256_ot8_s101_j49565006_lr3e-3/step_0005110.pt",
        "/P/checkpoints/exp01-pilot-P5_klsoap_B256_ot8_s101_j49565006_lr3e-3/step_0010220.pt"]
    p5 = {m: RUNS.checkpoints(m, "/P")[3].path.split("/")[3] for m in H.METHODS}
    assert p5 == dict(adamw="exp01-pilot-P5_adamw_B256_ot8_s101_j49564985_lr1e-3",
                      soap="exp01-pilot-P5_soap_B256_ot8_s101_j49564989_lr3e-3",
                      muon="exp01-pilot-P5_muon_B256_ot8_s101_j49564998_lr0.02",
                      klsoap="exp01-pilot-P5_klsoap_B256_ot8_s101_j49565006_lr3e-3")
    p3 = {m: RUNS.checkpoints(m, "/P")[2].path.split("/")[3] for m in H.METHODS}
    assert p3["adamw"] == "exp01-pilot-P3-r1_adamw_B256_ot1_s101_j49499450_lr1e-3_c"
    assert p3["muon"] == "exp01-pilot-P3-r1_muon_B256_ot1_s101_j49499452_lr0.02_c"
    assert [(c.kind, c.u, c.b, c.ot) for c in RUNS.checkpoints("adamw", "/P")] == [
        ("deterministic", 350, 64, 0.04), ("deterministic", 375, 64, 0.04), ("timing", 128, 256, 1.0),
        ("full", 5110, 256, 8.0), ("full", 10220, 256, 8.0)]  # spec 9-1 sec. 16 J3: the timing checkpoint first
    assert RUNS.probe_run_id("muon", RUNS.checkpoints("muon", "/P")[3], "777") == \
        "exp02-probe-9A_muon_B256_ot8_s101_u5110_j777"


SACCT = "\n".join(["11|exp02-probe-9A-adamw|COMPLETED|01:00:00", "12|exp01-P5-x|COMPLETED|10:00:00",
                   "13|exp02-probe-9A-soap|CANCELLED by 1|00:30:00"])


def test_runs_plan_row_total():
    lines, submits = RUNS.plan(SACCT, ["muon", "klsoap"])
    assert "spent 11 exp02-probe-9A-adamw COMPLETED 2.00 SU" in lines and not any("exp01-P5" in x for x in lines)
    assert "total: spent 3.00 SU (exp02- rows since 2026-10-22) + planned caps 12.00 SU = 15.00 SU (limit 360 SU)" \
        in lines
    assert submits == ["submit exp02-probe-9A-muon 03:15:00", "submit exp02-probe-9A-klsoap 03:15:00"]
    lines, _ = RUNS.plan("", list(H.METHODS))
    assert "estimate of the planned jobs: 8.00 GPU-h = 16.00 SU" in lines and any("planned caps 24.00 SU" in x
                                                                                for x in lines)
    RUNS.plan("21|exp02-big|COMPLETED|5-21:00:00", list(H.METHODS))  # 282 + 24 = 306 SU
    with pytest.raises(RUNS.RunsError, match="refused: 366.00 SU > 360 SU"):
        RUNS.plan("21|exp02-big|COMPLETED|7-12:00:00", ["adamw"])
    with pytest.raises(RUNS.RunsError):
        RUNS.plan("not|sacct", ["adamw"])


@pytest.mark.parametrize("u", [350, 375])
def test_runs_t2_command_changes_only_resume_may_differ(monkeypatch, u):
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    r1 = H.RUNS.R.train_argv(RUNS.r1_run("klsoap"), RUNS.JOB1, None, "/P")
    t2 = RUNS.t2_argv("klsoap", u, "777", "/P")
    a, b = vars(T.parse_args(r1[2:])), vars(T.parse_args(t2[2:]))
    assert T.resume_mismatches(a, b) == []  # train.py would accept the resume (train.py 1087-1089)
    changed = {k for k in a if a[k] != b[k]} - {"est_gpu_hours"}  # R1's estimate may already be 0.1
    assert changed == {"run_id", "run_tag", "ckpt_dir", "ledger_dir", "max_steps", "resume", "cap_gpu_hours",
                       "no_wandb", "data_in_memory"} and changed <= T.RESUME_MAY_DIFFER
    assert (b["experiment"], b["wandb_group"], b["deterministic"], b["max_steps"]) == (
        "exp01", "exp01-pilot-P3C7", True, u + 1)
    assert (b["est_gpu_hours"], b["cap_gpu_hours"], b["data_in_memory"], b["no_wandb"]) == (0.1, 0.5, False, True)
    assert b["resume"] == RUNS.r1_path("klsoap", u, "/P") and b["ckpt_dir"] == "/P/exp02/probe9A/777/t2"
    assert f"{b['ckpt_dir']}/{b['run_id']}/final.pt" == RUNS.t2_final("klsoap", u, "777", "/P")
    with pytest.raises(RUNS.RunsError):
        RUNS.t2_argv("klsoap", 400, "777", "/P")


def test_runs_probe_commands_parse():
    for process in ("1", "2"):
        argv = RUNS.probe_argv(process, "soap", "777", "1700000000", "/P")
        assert argv[:2] == ["/P/envs/soap/bin/python", "experiments/exp02_probe/probe_9a.py"]
        a = P.parse_args(argv[2:])
        P.check_settings(a)
        assert (a.out, a.ledger_dir, a.wandb_group, a.est_gpu_hours, a.cap_gpu_hours, a.job_start) == (
            "/P/exp02/probe9A/777", "/P/ledger/runs", "exp02-probe-9A", 2.0, 3.0, "1700000000")
        if process == "1":
            assert RUNS.counts(P.settings_of(a)) == RUNS.counts() and a.timing.endswith("step_0000128.pt")
            assert len(a.checkpoints) == 2 and a.hvp_chunk == RUNS.HVP_CHUNK and a.timing_b == 256
        else:
            assert [x.split("=")[0] for x in a.t2_final] == ["350", "375"] and a.timing is None
            assert a.t2_final[0].split("=")[1] == RUNS.t2_final("soap", 350, "777", "/P")
    with pytest.raises(RUNS.RunsError):
        RUNS.probe_argv("3", "soap", "777", "1", "/P")


def test_runs_files_and_cli(capsys, monkeypatch):
    rows = RUNS.files("777", "adamw")
    names = [a for a, _ in rows]
    assert names[:2] == ["sacct.txt", "slurm/exp02-probe-9A-adamw-777.out"]
    assert {"process1.json", "process2.json", "process1.log", "process2.log"} <= set(names)
    assert sum(n.startswith("rows/") for n in names) == sum(n.startswith("ledger/") for n in names) == 5
    assert [n for n in names if n.startswith("t2/")] == [
        "t2/exp01-pilot-P3C7_adamw_B64_ot0.04_s101_j777_t2u350.json", "t2/t2u350.log",
        "t2/exp01-pilot-P3C7_adamw_B64_ot0.04_s101_j777_t2u375.json", "t2/t2u375.log"]
    assert not any(n.endswith(".pt") for n in names)
    monkeypatch.setenv("PROJECT", "/P")
    assert RUNS.main(["checkpoints", "muon"]) == 0 and capsys.readouterr().out.count("\n") == 5
    assert RUNS.main(["t2final", "muon", "350", "777"]) == 0
    assert capsys.readouterr().out.strip() == RUNS.t2_final("muon", 350, "777", "/P")
    assert RUNS.main(["checkargv", "2", "muon"]) == 0
    check = capsys.readouterr().out.split("\n")[:-1]
    assert check == RUNS.probe_argv("2", "muon", "<jobid>", "0", "/P") + ["--check-only", "--job-id", "<jobid>"]
    for bad in (["checkpoints", "lion"], ["argv", "1", "soap", "x", "1"], ["plan", "soap", "soap"], ["nothing"],
                ["checkargv", "3", "soap"]):
        assert RUNS.main(bad) == 1


# ----------------------------------------------------------------------------- probe_9a.py end to end

SMALL = ["--grid", "8", "16", "--n-sel", "2", "--n-held", "2", "--c", "0.5", "1", "2", "--matrices", "qkv", "w1",
         "--e-sel", "16", "--e-eval", "16", "--g", "16", "--h", "4", "--hvp-chunk", "2", "--b-ref", "32", "--n-ref",
         "4", "--precisions", "bf16", "fp32", "--wd-off-b", "16", "--big-eval", "16", "1", "32", "fp32",
         "--timing-b", "8"]


class Job:
    """A probe_9a.py process in this test process: committed code and CUDA as on Bridges-2 (read_code_version and
    require_cuda replaced), the calls of torch._dynamo.reset and T.set_rng_state counted."""

    def __init__(self, tmp, monkeypatch):
        self.tmp, self.out, self.ledger = tmp, tmp / "out", tmp / "ledger"
        monkeypatch.setattr(T, "read_code_version", lambda role: COMMIT)
        monkeypatch.setattr(T, "require_cuda", lambda role: None)
        self.resets = self.rng = 0
        real_reset, real_rng = torch._dynamo.reset, T.set_rng_state

        def reset():
            self.resets += 1
            real_reset()

        def rng(s):
            self.rng += 1
            real_rng(s)
        monkeypatch.setattr(torch._dynamo, "reset", reset)
        monkeypatch.setattr(T, "set_rng_state", rng)

    def main(self, *args, wandb=False):
        return P.main(["--out", str(self.out), "--ledger-dir", str(self.ledger), "--est-gpu-hours", "2",
                       "--cap-gpu-hours", "3", *([] if wandb else ["--no-wandb"]), *map(str, args)])

    def rows(self):
        return {f.stem: [json.loads(x) for x in f.read_text().splitlines()] for f in sorted(self.out.glob("*.jsonl"))}

    def ledgers(self):
        return {f.stem: json.loads(f.read_text()) for f in sorted(self.ledger.glob("*.json"))}

    def summary(self, p):
        return json.loads((self.out / f"process{p}.json").read_text())


def parent_ledger(run_dir):
    return json.loads((run_dir.parent.parent / "ledger" / f"{run_dir.name}.json").read_text())


def test_process1_end_to_end(runs, data, tmp_path, monkeypatch):
    job = Job(tmp_path, monkeypatch)
    run, timing = runs[("klsoap", "nd")], runs[("adamw", "nd")]
    assert job.main("--process", "1", "--checkpoints", H.ckpt(run, 10), "--timing", H.ckpt(timing, 16), *SMALL) == 0
    rows = job.rows()
    assert len(rows) == 2 and job.resets == 2  # one reset before each checkpoint is built (spec 9-1 sec. 13 Q1)
    full = next(r for k, r in rows.items() if "_u10_" in k)
    roles = collections.Counter(r["role"] for r in full)
    assert roles == dict(v1=1, warmup=3, G=1, baseline=2, sel=4, held=4, repeat=3, ref_sel=4, ref_held=4,
                         checkpoint=1)
    probes = [r for r in full if r["role"] in ("sel", "held", "ref_sel", "ref_held")]
    assert all(r["checkpoint"] == str(H.ckpt(run, 10)) and r["method"] == "klsoap" and r["u"] == 10 for r in full)
    for r in probes:
        held = r["role"] in ("held", "ref_held")
        assert r["E"] == (["E_eval", ["E_eval", 8192, 16]] if held else ["E_sel", ["E_sel", 0, 16]])
        assert set(r["A"]) == {"whole", "qkv", "w1"} and set(r["A"]["whole"]) == {"bf16", "fp32"}
        assert set(r["A"]["whole"]["fp32"]) == {"0.5", "1", "2"} and len(r["A"]["whole"]["fp32"]["1"]["means"]) == 4
        assert r["refresh"] is True and r["refresh_expected"] is True and r["rng_restored"] is True
        assert r["eval_micro"] == H.MICRO and r["micro"] == H.MICRO
        assert r["v2"] == [] and r["non_finite"] == [] and "inner" in r
        assert ("uHu" in r) == (r["role"] == "held" or (r["role"] == "ref_held" and r["B"] == 32))
    held16 = [r for r in probes if r["role"] == "held" and r["B"] == 16]
    assert all("wd_off" in r and "A_big" in r for r in held16)
    assert not any("wd_off" in r or "A_big" in r for r in probes if r not in held16)
    assert [r["sample_ids"] for r in probes if r["role"] == "sel" and r["B"] == 16] == [
        [["probes", 242688, 16]], [["probes", 242704, 16]]]
    assert [r["sample_ids"][0][2] for r in probes if r["role"].startswith("ref")] == [32] * 4 + [16] * 4
    last = full[-1]
    assert last["role"] == "checkpoint" and last["status"] == "complete"
    assert all(v["bitwise"] for v in last["checks"]["v3"].values()) and set(last["checks"]["v3"]) == {"8", "16",
                                                                                                    "checkpoint"}
    assert all(x == 0.0 for d in last["checks"]["v4"].values() for x in d.values())
    loads = sum(len([r for r in rs if r["role"] in ("v1", "sel", "held", "ref_sel", "ref_held", "repeat", "timing")
                     or (r["role"] == "warmup" and "shape" in r)]) for rs in rows.values())
    assert job.rng == loads  # the RNG state before every probe (spec 9-1 sec. 13 Q2)
    ledgers = job.ledgers()
    assert set(ledgers) == set(rows)
    rec = ledgers[next(k for k in ledgers if "_u10_" in k)]
    assert [k for k in T.REQUIRED_AT_START if rec.get(k) is None] == []
    parent = parent_ledger(run)
    assert (rec["role"], rec["experiment"], rec["status"], rec["method"], rec["protocol_revision"]) == (
        "probe", "exp02", "complete", "klsoap", COMMIT)
    for k in ("data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash", "model_parameters", "seed",
              "seed_role", "horizon_ot", "global_sequences", "tokens_per_update"):
        assert rec[k] == parent[k], k
    assert rec["parent_checkpoint"] == str(H.ckpt(run, 10)) and rec["parent_update"] == 10
    plan = P.Plan(P.parse_args(["--process", "1", "--checkpoints", "x", "--out", "o", "--est-gpu-hours", "1",
                                "--cap-gpu-hours", "1", *SMALL]), "full", parent and torch.load(
        H.ckpt(run, 10), map_location="cpu", weights_only=False)["args"])
    assert rec["planned_tokens"] == plan.sequences * H.SEQ_LEN and rec["actual_gpu_hours"] == 0.0
    assert rec["run_id"].startswith("exp02-probe-9A_klsoap_B8_ot0.01122_s7_u10_local")
    assert job.summary(1)["status"] == "complete" and job.summary(1)["dynamo"]["automatic_dynamic_shapes"] is False


def t2_final(data, tmp, run, u, method):
    return H.train(data, tmp, method, f"t2u{u}", deterministic=True, resume=H.ckpt(run, u), max_steps=u + 1) / \
        "final.pt"


def test_process2_end_to_end_and_the_gpu_t2_stop(runs, data, tmp_path, monkeypatch):
    run = runs[("klsoap", "det")]
    finals = {u: t2_final(data, tmp_path, run, u, "klsoap") for u in (10, 16)}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    job = Job(tmp_path / "a", monkeypatch)
    args = ["--process", "2", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), "--t2-final",
            *[f"{u}={p}" for u, p in finals.items()]]
    assert job.main(*args) == 0
    for rid, rows in job.rows().items():
        first = "_u10_" in rid  # the HVP is tried twice, at the first checkpoint (spec 9-1 sec. 14 S1, 16 J2)
        # one gradient shape here (the tiny run's micro-batch 4 serves B = 8, 16 and 256), then bf16 and fp32
        want = dict(v1=1, warmup=3, t2=1, repeat=3, sel=2, baseline=2, checkpoint=1, **(dict(hvp_trial=2) if first
                                                                                         else {}))
        assert collections.Counter(r["role"] for r in rows) == want
        if first:
            trials = [r for r in rows if r["role"] == "hvp_trial"]
            assert [t["trial"] for t in trials] == [1, 2]
            for t in trials:  # 16 sequences in chunks of 4, as process 1
                assert t["ok"] is True and t["error"] is None and t["H"] == ["H", 40_960, 16] and t["chunk"] == 4
                assert t["kind"] == "hessian_hvp_fp32_math" and t["seconds"] > 0 and math.isfinite(t["value"])
            assert trials[0]["value"] == trials[1]["value"]  # deterministic mode, the same state and data
            assert [t["ok"] for t in rows[-1]["checks"]["hvp_trials"]] == [True, True]
        t2 = next(r for r in rows if r["role"] == "t2")
        assert t2["t2_equal"] is True and t2["sample_ids"][0][0] == "run" and t2["B"] == H.B_RUN
        checks = rows[-1]["checks"]
        assert checks["t2_equal"] and all(v["bitwise"] for v in checks["v3"].values())
        assert checks["v4"] == dict(bf16=0.0, fp32=0.0)
    assert job.summary(2)["status"] == "complete" and job.summary(2)["deterministic"] is True
    # one ulp in one weight of train.py's final.pt stops the process (and so process 1 never starts)
    bad = tmp_path / "bad.pt"
    ck = torch.load(finals[16], map_location="cpu", weights_only=False)
    w = ck["model"]["blocks.2.w1.weight"]
    w.view(-1)[0] = torch.nextafter(w.view(-1)[0], torch.tensor(1.0))
    torch.save(ck, bad)
    job = Job(tmp_path / "b", monkeypatch)
    assert job.main(*args[:-1], f"16={bad}") == 3
    assert job.summary(2)["status"] == "failed" and "GPU T2" in job.summary(2)["failure_reason"]
    statuses = sorted(r["status"] for r in job.ledgers().values())
    assert statuses == ["complete", "failed"]


class FakeWandb:
    """Records wandb.init, run.summary.update, run.save and run.finish."""

    def __init__(self):
        self.runs = []

    def init(self, **kw):
        fake = self

        class Run:
            def __init__(self):
                self.kw, self.summary_values, self.saved, self.exit = kw, {}, [], None
                self.summary = type("S", (), {"update": lambda s, d: self.summary_values.update(d)})()

            def save(self, path, base_path=None, policy=None):
                self.saved.append((path, policy))

            def finish(self, exit_code=None):
                self.exit = exit_code
        run = Run()
        fake.runs.append(run)
        return run


def test_wandb_one_run_per_checkpoint(runs, data, tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    job = Job(tmp_path, monkeypatch)
    run = runs[("adamw", "nd")]
    assert job.main("--process", "1", "--checkpoints", H.ckpt(run, 10), "--timing", H.ckpt(run, 16), *SMALL,
                    wandb=True) == 0
    ledgers = job.ledgers()
    assert [r.kw["name"] for r in fake.runs] == sorted(ledgers, key=lambda k: "_u16_" not in k)  # timing first
    for r in fake.runs:
        assert (r.kw["entity"], r.kw["project"], r.kw["group"], r.kw["job_type"]) == (
            "hasegawa01-allegheny-college", "soap-cbs", "exp02-probe-9A", "probe")
        assert r.kw["config"]["ledger"]["run_id"] == r.kw["name"] and r.exit == 0
        assert r.saved == [(str(job.out / f"{r.kw['name']}.jsonl"), "now")]
        assert r.summary_values["status"] == "complete" and r.summary_values["wall_s"] > 0
        assert r.summary_values["rows"]["warmup"] >= 1 and r.summary_values["time_sums_s"]["step_s"] > 0
        assert r.summary_values["checks"] is not None and "peak_vram_gb" in r.summary_values
    full = next(r for r in fake.runs if "_u10_" in r.kw["name"])
    assert full.summary_values["rows"]["held"] == 4 and set(full.summary_values["checks"]) >= {"v3", "v4", "fired"}


def real_copy(runs, data, tmp_path, monkeypatch, capsys):
    """Both processes of adamw on the CPU into tmp_path/copy: rows/, process1.json, process2.json and the process logs
    (their stdout)."""
    det = runs[("adamw", "det")]
    finals = {u: t2_final(data, tmp_path, det, u, "adamw") for u in (10, 16)}
    copy_dir = tmp_path / "copy"
    for p, args in (("2", ["--process", "2", "--checkpoints", H.ckpt(det, 10), H.ckpt(det, 16), "--t2-final",
                           *[f"{u}={f}" for u, f in finals.items()]]),
                    ("1", ["--process", "1", "--checkpoints", H.ckpt(runs[("adamw", "nd")], 10), "--timing",
                           H.ckpt(runs[("adamw", "nd")], 16), *SMALL])):
        if p == "2":
            monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        else:
            monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
        job = Job(tmp_path / f"p{p}", monkeypatch)
        # the tiny det and nd runs share method, B, OT and seed, so the names differ by the suffix only; in the job
        # the suffix is _j<job id> and the two processes use different runs
        monkeypatch.setattr(T, "run_id_suffix", lambda tag, p=p: f"_jp{p}")
        capsys.readouterr()
        assert job.main(*args) == 0
        (copy_dir / "rows").mkdir(parents=True, exist_ok=True)
        for f in job.out.glob("*.jsonl"):
            shutil.copy(f, copy_dir / "rows")
        shutil.copy(job.out / f"process{p}.json", copy_dir)
        (copy_dir / f"process{p}.log").write_text(capsys.readouterr().out)
    return copy_dir


def test_the_analysis_reads_a_real_copy(runs, data, tmp_path, monkeypatch, capsys):
    """Both processes on the CPU, laid out as probe_9a_runs.py files lists a copy, then probe_9a_analysis.py."""
    copy_dir = real_copy(runs, data, tmp_path, monkeypatch, capsys)
    out = tmp_path / "result.json"
    assert H.AN.main([str(copy_dir), "--out", str(out), "--n-boot", "50", "--figures", str(tmp_path / "fig")]) == 0
    res = json.loads(out.read_text())
    full = next(v["analysis"] for k, v in res["checkpoints"].items() if not v["deterministic"] and "_u10_" in k)
    assert set(full["curves"]) == {f"{t}/{p}" for t in ("whole", "qkv", "w1") for p in ("bf16", "fp32")}
    cur = full["curves"]["whole/fp32"]
    assert cur["grid"] == [8, 16] and cur["finite_reference"] == dict(B_ref=32) and len(cur["R"]) == 2
    assert set(full["quadratic"]) == {"8", "16", "32"} and full["big_E"]["n"] == 32
    assert set(full["native_minus_wd_off"]) == {"bf16", "fp32"} and len(full["bf16_minus_fp32"]["mean"]) == 3
    assert {"eval_s_per_sequence/bf16", "eval_s_per_sequence/fp32", "curvature_s"} <= set(full["times"])
    assert all(v["bitwise"] for v in full["v3"].values())
    dets = [v for v in res["checkpoints"].values() if v["deterministic"]]
    assert len(dets) == 2 and all(v["analysis"]["noise_floor"] == {"E_sel": dict(bf16=0.0, fp32=0.0)} for v in dets)
    assert len(res["figures"]) == 1 and Path(res["figures"][0]).is_file()


def read_names(res):
    return sorted(k for k, v in res["checkpoints"].items() if "analysis" in v)


def test_s_a_the_analysis_reports_what_a_real_process_left_out(runs, data, tmp_path, monkeypatch, capsys):
    """Spec 9-1 sec. 15 S-a on real copies: (a) process 1 refused at its start (no process1.json, no rows): the
    checkpoints of process 2 are read, process 1 is reported, exit 3; (b) the cap stopped process 1 in its first
    checkpoint (the timing one, sec. 16 J3): that one is not read, the full checkpoint of not_run is reported as never
    started, exit 3."""
    real = real_copy(runs, data, tmp_path, monkeypatch, capsys)
    p2 = sorted(f.stem for f in (real / "rows").glob("*_jp2.jsonl"))
    assert len(p2) == 2
    a = tmp_path / "a"
    shutil.copytree(real, a)
    (a / "process1.json").unlink()
    for f in (a / "rows").glob("*_jp1.jsonl"):
        f.unlink()
    (a / "process1.log").write_text("ERROR: --checkpoints: x.pt: not a file; nothing was run\n")
    out = tmp_path / "a.json"
    capsys.readouterr()
    assert H.AN.main([str(a), "--out", str(out), "--n-boot", "10"]) == 3
    res = json.loads(out.read_text())
    assert read_names(res) == p2 and res["not_read"] == {}
    assert res["missing_processes"] == {str(a): ["process1.json is missing: the process did not start or did not end"]}
    assert "process1.json is missing" in capsys.readouterr().err
    nd = runs[("adamw", "nd")]
    job = Job(tmp_path / "cap", monkeypatch)
    monkeypatch.setattr(T, "run_id_suffix", lambda tag: "_jp1")
    assert job.main("--process", "1", "--checkpoints", H.ckpt(nd, 10), "--timing", H.ckpt(nd, 16), *SMALL,
                    "--cap-gpu-hours", "0.001", "--job-start", str(int(time.time()) - 3600)) == 3
    summary = job.summary(1)
    assert summary["status"] == "stopped_cap" and summary["not_run"] == [str(H.ckpt(nd, 10))]
    b = tmp_path / "b"
    shutil.copytree(a, b)
    (stopped,) = job.out.glob("*.jsonl")
    assert "_u16_" in stopped.stem
    shutil.copy(stopped, b / "rows")
    shutil.copy(job.out / "process1.json", b)
    (b / "process1.log").write_text(capsys.readouterr().out)
    out = tmp_path / "b.json"
    assert H.AN.main([str(b), "--out", str(out), "--n-boot", "10"]) == 3
    res = json.loads(out.read_text())
    never = f"{H.ckpt(nd, 10)} (process 1, {b})"
    assert sorted(res["not_read"]) == sorted([stopped.stem, never]) and read_names(res) == p2
    assert summary["failure_reason"].startswith("the job's cap of 0.001 GPU-h reached")
    assert res["not_read"][stopped.stem] == [f"checkpoint stopped_cap: {summary['failure_reason']}"]
    assert res["not_read"][never] == [
        f"never started: in not_run of process1.json (the process ended stopped_cap: {summary['failure_reason']})"]
    assert res["checkpoints"][never]["deterministic"] is False and res["missing_processes"] == {}
    assert res["processes"][str(b)]["1"]["not_run"] == [str(H.ckpt(nd, 10))]


def raising_hvp(monkeypatch, message="double backward is not implemented for this kernel"):
    def hvp(*args, **kw):
        raise RuntimeError(message)
    monkeypatch.setattr(C, "hvp_quad", hvp)
    return message


def test_s1_process2_records_a_failed_hvp_trial_and_still_passes(runs, data, tmp_path, monkeypatch):
    run = runs[("adamw", "det")]
    finals = {u: t2_final(data, tmp_path, run, u, "adamw") for u in (10, 16)}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    message = raising_hvp(monkeypatch)
    job = Job(tmp_path / "a", monkeypatch)
    assert job.main("--process", "2", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), "--t2-final",
                    *[f"{u}={p}" for u, p in finals.items()]) == 0
    trials = [r for rows in job.rows().values() for r in rows if r["role"] == "hvp_trial"]
    assert [t["trial"] for t in trials] == [1, 2]
    for t in trials:
        assert t["ok"] is False and message in t["error"] and t["value"] is None and t["kind"] is None
        assert t["seconds"] >= 0
    assert job.summary(2)["status"] == "complete"


def test_s1_process1_falls_back_to_the_finite_difference(runs, data, tmp_path, monkeypatch):
    message = raising_hvp(monkeypatch)
    job = Job(tmp_path, monkeypatch)
    assert job.main("--process", "1", "--checkpoints", H.ckpt(runs[("adamw", "nd")], 10), *SMALL) == 0
    (rows,) = job.rows().values()
    cur = [r for r in rows if "uHu" in r]
    assert len(cur) == 4 + 2  # the held-out probes of B = 8 and 16 and the held-out references at B_ref
    for r in cur:
        u = r["uHu"]
        assert u["kind"] == "hessian_fd" and message in u["hvp_error"] and u["ok"] is True and u["fd_eps"] == 1.0
        assert math.isfinite(u["value"]) and r["non_finite"] == []
    assert job.summary(1)["status"] == "complete"


def test_s2_check_only_needs_no_gpu_and_writes_nothing(runs, data, tmp_path, monkeypatch, capsys):
    job = Job(tmp_path, monkeypatch)

    def no_cuda(role):
        raise RuntimeError("CUDA is not available")
    monkeypatch.setattr(T, "require_cuda", no_cuda)
    monkeypatch.setattr(torch._dynamo.config, "automatic_dynamic_shapes", True)  # the job script sets it, not this
    det, nd = runs[("klsoap", "det")], runs[("klsoap", "nd")]
    capsys.readouterr()
    assert job.main("--process", "2", "--checkpoints", H.ckpt(det, 10), H.ckpt(det, 16), "--t2-final",
                    f"10={tmp_path / 'later'}", f"16={tmp_path / 'later'}", "--check-only", "--job-id", "<jobid>") == 0
    out = capsys.readouterr().out.splitlines()
    assert [x.split(" run ")[0] for x in out if x.startswith("check ok")] == [
        f"check ok: deterministic {H.ckpt(det, u)} u {u}" for u in (10, 16)]
    assert all(x.split(" run ")[1].startswith("exp02-probe-9A_klsoap_B8_ot0.01122_s7_u") and "_j<jobid> pool end" in x
               for x in out if x.startswith("check ok"))
    assert out[-1] == "check-only, process 2: 2 checkpoint(s) passed; nothing was run"
    assert job.main("--process", "1", "--checkpoints", H.ckpt(nd, 10), "--timing", H.ckpt(nd, 16), *SMALL,
                    "--check-only") == 0
    assert not job.out.exists() and not job.ledger.exists()


def test_s2_check_only_lists_every_failure(runs, data, tmp_path, monkeypatch, capsys):
    job = Job(tmp_path, monkeypatch)
    nd = H.ckpt(runs[("adamw", "nd")], 10)
    short = H.write_data(tmp_path / "short", n_seq=C.P_END + 100, sparse=True)
    partial = H.write_data(tmp_path / "partial", sparse=True)
    (partial / "manifest.json").write_text(json.dumps(dict(complete=False)))
    bad = [modified(nd, tmp_path / "a.pt", lambda ck: ck["args"].pop("clip_norm")),
           modified(nd, tmp_path / "b.pt", lambda ck: ck["args"].update(data_dir=str(short))),
           modified(nd, tmp_path / "c.pt", lambda ck: ck["args"].update(data_dir=str(partial)))]
    capsys.readouterr()
    assert job.main("--process", "1", "--checkpoints", *bad, *SMALL, "--check-only") == 2
    err = capsys.readouterr().err
    for message in ("lack ['clip_norm']", "the pool has", "complete is not true"):
        assert message in err, err
    # two files of one run at the same update give the same planned name
    twin = shutil.copy(nd, tmp_path / "twin.pt")
    assert job.main("--process", "1", "--checkpoints", nd, twin, *SMALL, "--check-only") == 2
    assert "the planned run names collide" in capsys.readouterr().err


@pytest.mark.parametrize("check", ["v3", "v4"])
def test_s3a_v3_or_v4_in_deterministic_mode_stops_process2(runs, data, tmp_path, monkeypatch, check):
    run = runs[("adamw", "det")]
    finals = {u: t2_final(data, tmp_path, run, u, "adamw") for u in (10, 16)}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if check == "v3":
        real = C.same_delta
        monkeypatch.setattr(C, "same_delta", lambda a, b: (False, real(a, b)[1] + 1e-7))
    else:
        real = P.Process.baseline

        def baseline(self, state, views, index):
            row = real(self, state, views, index)
            if index == 2:
                row["L"]["E_sel"]["fp32"]["loss"] += 1e-6
            return row
        monkeypatch.setattr(P.Process, "baseline", baseline)
    job = Job(tmp_path / "a", monkeypatch)
    assert job.main("--process", "2", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), "--t2-final",
                    *[f"{u}={p}" for u, p in finals.items()]) == 3
    summary = job.summary(2)
    assert summary["status"] == "failed" and ("V3 not bitwise for ['t2', '16', '256']" if check == "v3" else
                                              "V4 not 0 in ['fp32']") in summary["failure_reason"]
    (rows,) = job.rows().values()  # the second checkpoint never started
    assert rows[-1]["role"] == "checkpoint" and rows[-1]["status"] == "failed"
    assert [t["ok"] for t in rows[-1]["checks"]["hvp_trials"]] == [True, True]  # recorded before the stop
    assert summary["not_run"] == [str(H.ckpt(run, 16))]


def test_process1_reads_train_bin_in_memory_and_process2_by_memmap(runs, data, tmp_path, monkeypatch):
    seen = []
    real = T.TokenStream

    def stream(path, seq_len, seed, in_memory=False):
        s = real(path, seq_len, seed, in_memory=in_memory)
        seen.append((in_memory, type(s.tokens).__name__))
        return s
    monkeypatch.setattr(T, "TokenStream", stream)
    run = runs[("adamw", "det")]
    finals = {u: t2_final(data, tmp_path, run, u, "adamw") for u in (10, 16)}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    job = Job(tmp_path / "p2", monkeypatch)
    assert job.main("--process", "2", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), "--t2-final",
                    *[f"{u}={p}" for u, p in finals.items()]) == 0
    assert seen == [(False, "memmap")]  # one stream for both checkpoints of the run
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    job = Job(tmp_path / "p1", monkeypatch)
    assert job.main("--process", "1", "--checkpoints", H.ckpt(runs[("adamw", "nd")], 10), *SMALL) == 0
    assert seen[1:] == [(True, "ndarray")]


def modified(src, dst, change):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    change(ck)
    torch.save(ck, dst)
    return dst


@pytest.mark.parametrize("case, message", [
    ("dynamic", "automatic_dynamic_shapes is not False"),
    ("p2_with_run_mode", "needs checkpoints made with --deterministic"),
    ("p1_with_det", "without --deterministic"),
    ("no_cublas", "CUBLAS_WORKSPACE_CONFIG"),
    ("grid", "not in the grid"),
    ("matrix", "--matrices must come from"),
    ("b_ref", "larger than the largest grid B"),
    ("e_size", "not a multiple of the run's micro-batch"),
    ("no_final", "no final.pt"),
    ("ledger_exists", "exists: run_id"),
    ("missing", "does not exist"),
    ("short_data", "the pool has"),
    ("consumption", "beyond the pool start"),
    ("no_manifest", "missing or complete is not true"),
    ("group", "--wandb-group must start with exp02-"),
    ("timing_in_p2", "--timing belongs to process 1"),
])
def test_refused_before_any_work(runs, data, tmp_path, monkeypatch, capsys, case, message):
    job = Job(tmp_path, monkeypatch)
    nd, det = H.ckpt(runs[("adamw", "nd")], 10), H.ckpt(runs[("adamw", "det")], 10)
    args = ["--process", "1", "--checkpoints", nd, *SMALL]
    if case == "dynamic":
        monkeypatch.setattr(torch._dynamo.config, "automatic_dynamic_shapes", True)
    elif case == "p2_with_run_mode":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        args = ["--process", "2", "--checkpoints", nd, "--t2-final", f"10={nd}"]
    elif case == "p1_with_det":
        args[3] = det
    elif case == "no_cublas":
        args = ["--process", "2", "--checkpoints", det, "--t2-final", f"10={det}"]
    elif case == "grid":
        args += ["--grid", "8", "32"]
    elif case == "matrix":
        args += ["--matrices", "qkv", "w3"]
    elif case == "b_ref":
        args += ["--b-ref", "16"]
    elif case == "e_size":
        args += ["--e-sel", "18"]
    elif case == "no_final":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        args = ["--process", "2", "--checkpoints", det, "--t2-final", f"10={tmp_path / 'none.pt'}"]
    elif case == "ledger_exists":
        assert job.main(*args) == 0
        job.out = tmp_path / "out2"
        monkeypatch.setattr(T, "run_id_suffix", lambda tag: "_jfixed")
        assert job.main(*args) == 0
        shutil.rmtree(job.out)
    elif case == "missing":
        args[3] = tmp_path / "none.pt"
    elif case in ("short_data", "no_manifest"):
        d = H.write_data(tmp_path / "short", n_seq=C.P_END + 100 if case == "short_data" else H.N_SEQ, sparse=True)
        if case == "no_manifest":
            (d / "manifest.json").unlink()
        args[3] = modified(nd, tmp_path / "x.pt", lambda ck: ck["args"].update(data_dir=str(d)))
    elif case == "consumption":
        args[3] = modified(nd, tmp_path / "x.pt", lambda ck: ck["args"].update(horizon_ot=1e4))
    elif case == "group":
        args += ["--wandb-group", "exp01-x"]
    elif case == "timing_in_p2":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        args = ["--process", "2", "--checkpoints", det, "--t2-final", f"10={det}", "--timing", det]
    capsys.readouterr()
    assert job.main(*args) == 2
    err = capsys.readouterr().err
    assert message in err and "nothing was run" in err, err
    assert not job.out.exists() or not list(job.out.glob("*.jsonl"))


def nan_after_step(monkeypatch, which):
    real = C.probe

    def probe(state, x, y, **kw):
        step = real(state, x, y, **kw)
        if (len(x), int(x[0, 0]), int(x[0, 1])) == which:
            step.delta[0] = torch.full_like(step.delta[0], float("nan"))
        return step
    monkeypatch.setattr(C, "probe", probe)


@pytest.mark.parametrize("case, status, message", [
    ("v2", "failed", "V2"),
    ("v1", "failed", "V1"),
    ("inf_state", "failed", "non-finite state"),
    ("cap", "stopped_cap", "the job's cap"),
])
def test_stops_with_exit_3(runs, data, tmp_path, monkeypatch, capsys, case, status, message):
    job = Job(tmp_path, monkeypatch)
    nd = H.ckpt(runs[("soap", "nd")], 10)
    args = ["--process", "1", "--checkpoints", nd, *SMALL]
    if case == "v2":
        real = C.State.load

        def without_copy(self):
            if self.ref is None:
                return real(self)
            self.model.load_state_dict(self.ckpt["model"])
            self.opt.load_state_dict(self.ckpt["optimizer"])
            for g, base in zip(self.opt.param_groups, self.base_lrs):
                g["lr"] = base * self.multiplier
        monkeypatch.setattr(C.State, "load", without_copy)
    elif case == "v1":
        real_v1 = C.State.v1
        monkeypatch.setattr(C.State, "v1", lambda self: (real_v1(self)[0] + ["optimizer.state.0.Q.0: values differ"],
                                                         []))
    elif case == "inf_state":
        def inf(ck):
            ck["optimizer"]["state"][0]["exp_avg_sq"].view(-1)[0] = float("inf")
        args[3] = modified(nd, tmp_path / "inf.pt", inf)
    elif case == "cap":
        args += ["--cap-gpu-hours", "0.001", "--job-start", str(int(time.time()) - 3600)]
    capsys.readouterr()
    assert job.main(*args) == 3
    err = capsys.readouterr().err
    assert f"STOPPED ({status})" in err and message in err, err
    (rec,) = job.ledgers().values()
    assert rec["status"] == status and message in rec["failure_reason"]
    assert job.summary(1)["status"] == status
    (rows,) = job.rows().values()
    assert rows[-1]["role"] == "checkpoint" and rows[-1]["status"] == status


def test_v5_a_non_finite_probe_is_recorded_and_its_b_flagged(runs, data, tmp_path, monkeypatch):
    job = Job(tmp_path, monkeypatch)
    nd = H.ckpt(runs[("muon", "nd")], 10)
    x = C.PoolView(H.PoolStream(data), C.probe_span(16, 3)).batch()[0]
    nan_after_step(monkeypatch, (16, int(x[0, 0]), int(x[0, 1])))
    assert job.main("--process", "1", "--checkpoints", nd, *SMALL) == 0
    (rows,) = job.rows().values()
    bad = [r for r in rows if r.get("non_finite")]
    assert [(r["role"], r["B"], r["i"]) for r in bad] == [("held", 16, 3)]
    assert "delta" in bad[0]["non_finite"] and any(x.startswith("A.whole") for x in bad[0]["non_finite"])
    assert bad[0]["A"]["whole"]["fp32"]["1"]["A"] is None  # strict JSON: the non-finite value is null
    assert rows[-1]["checks"]["non_finite"] == {"16": [3]}


# ----------------------------------------------------------------------------- spec 9-1 sec. 16 J1-J4

def test_j1_j4_real_baseline_times_and_the_costs_only_output(runs, data, tmp_path, monkeypatch, capsys):
    """J1: every baseline row of both processes holds times.eval_s[E][precision] and the sequences of each E; the
    analysis gives time / sequences per index and precision, and per process mode. J4: --costs-only on the real copy
    writes none of the forbidden fields (probe_9a_helpers.FORBIDDEN, UNDIVIDED); K1 (sec. 17): no leaf and no ratio of
    two leaves of its output lies within 1e-9 of D-infinity of a target and precision as the analysis computes it."""
    copy_dir = real_copy(runs, data, tmp_path, monkeypatch, capsys)
    seen = collections.Counter()
    for f in (copy_dir / "rows").glob("*.jsonl"):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        for r in (r for r in rows if r["role"] == "baseline"):
            seen[f.stem[-1]] += 1
            spans = {name: span for name, span in zip(r["L"], r["sample_ids"])}
            assert r["n_seq"] == {name: span[2] for name, span in spans.items()}
            assert {name: set(d) for name, d in r["times"]["eval_s"].items()} == {
                name: set(d) for name, d in r["L"].items()}
            assert all(x > 0 for d in r["times"]["eval_s"].values() for x in d.values())
    assert seen == {"2": 4, "1": 2}  # two per checkpoint with baselines: process 2 both, process 1 the full one
    out = tmp_path / "costs.json"
    capsys.readouterr()
    assert H.AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10", "--costs-only"]) == 0
    res = json.loads(out.read_text())
    assert res["costs_only"] is True and H.forbidden_in(res) == []
    assert H.forbidden_on_screen(capsys.readouterr()) == []
    per_mode, d_inf = {}, []
    for rid, ck in res["checkpoints"].items():
        rows = [json.loads(x) for x in (copy_dir / "rows" / f"{rid}.jsonl").read_text().splitlines()]
        curves = H.AN.analyse_checkpoint(rows, n_boot=10).get("curves", {})
        d_inf += [cur["D_ref"]["D"] for cur in curves.values()]
        for r in (r for r in rows if r["role"] == "baseline"):
            for prec in ("bf16", "fp32"):
                es = [e for e, d in r["times"]["eval_s"].items() if prec in d]
                want = sum(r["times"]["eval_s"][e][prec] for e in es) / sum(r["n_seq"][e] for e in es)
                got = ck["costs"]["times"]["baseline_eval_s_per_sequence"][str(r["index"])][prec]
                assert got == pytest.approx(want, rel=1e-12)
                mode = "deterministic" if ck["deterministic"] else "default"
                per_mode.setdefault(mode, {}).setdefault(str(r["index"]), {}).setdefault(prec, []).append(want)
    summary = res["baseline_eval_s_per_sequence"][str(copy_dir)]
    assert set(summary) == {"deterministic", "default"}
    for mode, d in per_mode.items():
        for index, by in d.items():
            for prec, xs in by.items():
                assert summary[mode][index][prec] == dict(median=pytest.approx(statistics.median(xs)),
                                                          n_checkpoints=len(xs))
    trials = next(ck["costs"]["hvp_trials"] for ck in res["checkpoints"].values() if "hvp_trials" in ck["costs"])
    assert [t["trial"] for t in trials] == [1, 2] and all(t["ok"] and "value" not in t for t in trials)
    full = [ck["costs"] for ck in res["checkpoints"].values() if "variance" in ck["costs"]]
    assert full and all({"native_minus_wd_off", "big_E", "bf16_minus_fp32"} <= set(c) for c in full)
    assert len(d_inf) == sum(len(c["targets"]) * len(c["precisions"]) for c in full) and len(d_inf) > 2
    assert H.giving(H.numbers(res), d_inf) == []


def test_j2_a_failed_first_hvp_trial_does_not_skip_the_second(runs, data, tmp_path, monkeypatch):
    run = runs[("adamw", "det")]
    finals = {u: t2_final(data, tmp_path, run, u, "adamw") for u in (10, 16)}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    real, calls = C.hvp_quad, []

    def hvp(*args, **kw):
        calls.append(args[4])  # the chunk
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (the first trial)")
        return real(*args, **kw)
    monkeypatch.setattr(C, "hvp_quad", hvp)
    job = Job(tmp_path / "a", monkeypatch)
    assert job.main("--process", "2", "--checkpoints", H.ckpt(run, 10), H.ckpt(run, 16), "--t2-final",
                    *[f"{u}={p}" for u, p in finals.items()]) == 0
    first, second = [r for rows in job.rows().values() for r in rows if r["role"] == "hvp_trial"]
    assert (first["trial"], first["ok"], first["value"]) == (1, False, None) and "the first trial" in first["error"]
    assert (second["trial"], second["ok"], second["error"]) == (2, True, None) and math.isfinite(second["value"])
    assert calls == [4, 4] and second["H"] == ["H", 40_960, 16]
    assert job.summary(2)["status"] == "complete"
    checks = job.summary(2)["checkpoints"][0]["checks"]["hvp_trials"]
    assert [(t["trial"], t["ok"]) for t in checks] == [(1, False), (2, True)]
    # the plan holds the 16 sequences once as a role (V7) and twice as planned sequences
    saved = torch.load(H.ckpt(run, 10), map_location="cpu", weights_only=False)["args"]
    a = P.parse_args(["--process", "2", "--checkpoints", "x", "--out", "o", "--est-gpu-hours", "1",
                      "--cap-gpu-hours", "1"])
    with_trials, without = (P.Plan(a, "deterministic", saved, trial) for trial in (True, False))
    assert [s for s in with_trials.spans if s not in without.spans] == [("H", ("H", 40_960, 16))]
    assert with_trials.sequences - without.sequences == 2 * 16
    recs = {"_u10_" in rid: rec for rid, rec in job.ledgers().items()}
    assert recs[True]["planned_sequences"] - recs[False]["planned_sequences"] == 2 * 16


def test_j3_process1_runs_the_timing_checkpoint_first(runs, data, tmp_path, monkeypatch, capsys):
    """Spec 9-1 sec. 16 J3: timing, then 5,110, then 10,220, in the list, the command, the copy list, the check-only
    output and the run."""
    cks = RUNS.checkpoints("soap", "/P")
    assert [(c.kind, c.u) for c in cks if c.kind != "deterministic"] == [("timing", 128), ("full", 5110),
                                                                         ("full", 10220)]
    argv = RUNS.probe_argv("1", "soap", "777", "0", "/P")
    assert argv.index("--timing") < argv.index("--checkpoints")
    assert argv[argv.index("--checkpoints") + 1:argv.index("--checkpoints") + 3] == [cks[3].path, cks[4].path]
    names = [n for n, _ in RUNS.files("777", "soap") if n.startswith("rows/")]
    assert [n.split("_u")[1].split("_")[0] for n in names] == ["350", "375", "128", "5110", "10220"]
    nd, other = runs[("adamw", "nd")], runs[("soap", "nd")]
    job = Job(tmp_path, monkeypatch)
    capsys.readouterr()
    assert job.main("--process", "1", "--checkpoints", H.ckpt(nd, 10), H.ckpt(nd, 16), "--timing",
                    H.ckpt(other, 16), *SMALL, "--check-only") == 0
    out = [x.split(" run ")[0] for x in capsys.readouterr().out.splitlines() if x.startswith("check ok")]
    assert out == [f"check ok: timing {H.ckpt(other, 16)} u 16", f"check ok: full {H.ckpt(nd, 10)} u 10",
                   f"check ok: full {H.ckpt(nd, 16)} u 16"]
    assert job.main("--process", "1", "--checkpoints", H.ckpt(nd, 10), "--timing", H.ckpt(other, 16), *SMALL) == 0
    assert [(c["kind"], c["path"]) for c in job.summary(1)["checkpoints"]] == [
        ("timing", str(H.ckpt(other, 16))), ("full", str(H.ckpt(nd, 10)))]


# ----------------------------------------------------------------------------- probe_9a.sbatch and probe_9a_submit.sh

FAKE_GIT = """#!/bin/sh
echo "$*" >> "$GITCALLS"
args=" $* "
case "$args" in
    *" rev-parse "*) echo COMMIT; exit 0 ;;
    *" status "*) [ -n "$FAKE_DIRTY" ] && echo "?? x"; exit 0 ;;
    *" log "*) echo "COMMIT Thu Oct 22 21:00:00 2026 -0400"; exit 0 ;;
    *" diff --quiet f54abb7 "*) exit ${FAKE_CODE_DIFF:-0} ;;
    *" diff --quiet 5aa8058 -- experiments/exp01_pilot/p3c7_runs.py "*) exit ${FAKE_P3C7_DIFF:-0} ;;
esac
exit 0
""".replace("COMMIT", COMMIT)
FAKE_PYTHON = """#!/bin/sh
# probe_9a_runs.py runs for real; every other call is logged with its TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES and
# CUBLAS_WORKSPACE_CONFIG ("unset" if not set).
case "$1" in
    *probe_9a_runs.py) exec REALPY "$@" ;;
esac
case " $* " in
    *" --check-only "*)
        echo "${TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES-unset} ${CUBLAS_WORKSPACE_CONFIG-unset} $*" >> "$PROJECT/check_calls.txt"
        echo "check-only: fake"
        exit ${FAKE_CHECK_EXIT:-0} ;;
esac
echo "${TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES-unset} ${CUBLAS_WORKSPACE_CONFIG-unset} $*" >> "$PROJECT/calls.txt"
for a in "$@"; do
    [ "$prev" = --run-tag ] && tag=$a
    [ "$prev" = --process ] && p=$a
    prev=$a
done
case "$1" in
    scripts/train.py) [ -n "$FAKE_T2_FAIL" ] && [ "$tag" = "$FAKE_T2_FAIL" ] && exit 7; echo "train $tag"; exit 0 ;;
    *probe_9a.py)
        echo "probe process $p"
        # the output of a real process again, for the analysis of a job log (FAKE_REPLAY: a directory of processN.log)
        [ -n "$FAKE_REPLAY" ] && cat "$FAKE_REPLAY/process$p.log"
        [ -n "$FAKE_HIT" ] && [ "$p" = "$FAKE_HIT" ] && \
            echo "W1022 21:00:00.000000 1 torch/_dynamo/convert_frame.py:2008] [1/8] torch._dynamo hit config.recompile_limit (8)"
        [ "$p" = 2 ] && exit ${FAKE_P2_EXIT:-0}
        exit ${FAKE_P1_EXIT:-0} ;;
esac
exit 0
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
echo "     JOBID                     NAME    STATE       TIME"
[ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE"
exit 0
"""
FAKE_SACCT = """#!/bin/sh
echo "$*" >> "$PROJECT/sacct_calls.txt"
[ -n "$FAKE_SACCT_FAIL" ] && { echo "sacct: error: slurmdbd unreachable" >&2; exit 1; }
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
[ -n "$FAKE_SBATCH_FAIL" ] && exit 1
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job 700$n"
"""
JOB_ID = "4243"
SBATCH, SUBMIT = "experiments/exp02_probe/probe_9a.sbatch", "experiments/exp02_probe/probe_9a_submit.sh"


class Tree:
    """A repository root with the job files, a $PROJECT with every checkpoint of the list, and a bin/ of stand-ins."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.repo, self.bin, self.project = tmp / "repo", tmp / "bin", tmp / "project"
        exp = self.repo / "experiments" / "exp02_probe"
        exp.mkdir(parents=True)
        for name in ("probe_9a.sbatch", "probe_9a_submit.sh", "probe_9a_runs.py"):
            shutil.copy(H.EXP / name, exp)
        (self.repo / "experiments" / "exp01_pilot").mkdir()
        shutil.copy(H.REPO / "experiments" / "exp01_pilot" / "p3c7_runs.py", self.repo / "experiments" / "exp01_pilot")
        for rel in ("scripts/train.py", "third_party/kl_opt.py"):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("")
        (self.repo / "logs").mkdir()
        self.bin.mkdir()
        for m in H.METHODS:
            for c in RUNS.checkpoints(m, str(self.project)):
                Path(c.path).parent.mkdir(parents=True, exist_ok=True)
                Path(c.path).write_bytes(b"x")
        py = self.project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        for path, body in ((self.bin / "git", FAKE_GIT), (self.bin / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H100'\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sacct", FAKE_SACCT),
                           (self.bin / "sbatch", FAKE_SBATCH), (py, FAKE_PYTHON)):
            path.write_text(body)
            path.chmod(0o755)
        self.out = self.project / "exp02" / "probe9A" / JOB_ID

    def run(self, args, dry=True, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TORCH", "TRITON", "SLURM", "CUBLAS"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(self.project),
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"),
                   GITCALLS=str(self.tmp / "git_calls.txt"))
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}
        env.pop("DRY_RUN", None)
        if dry:
            env["DRY_RUN"] = "1"
        return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=self.repo)

    def calls(self):
        path = self.project / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def placeholder(self, text):
        return text.replace(str(self.project), "/P")


@pytest.mark.parametrize("name", [SBATCH, SUBMIT])
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(H.REPO / name)]).returncode == 0


def test_scripts_sacct_start_and_headers():
    text = (H.REPO / SUBMIT).read_text()
    assert f"SACCT_START={RUNS.SACCT_START}" in text
    assert "DRY_RUN=1 SLURM_SUBMIT_DIR=$PWD bash experiments/exp02_probe/probe_9a.sbatch <method>" in (
        H.REPO / SBATCH).read_text()
    head = (H.REPO / SBATCH).read_text().splitlines()[:5]
    assert head == ["#!/bin/bash", "#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1",
                    "#SBATCH --output=logs/%x-%j.out", "#SBATCH --no-requeue"]


def env_command(text):
    """(environment arguments of env, argv) of "env <assignment> <cmd>" or "env -u <name> <cmd>"."""
    argv = shlex.split(text)
    assert argv[0] == "env"
    n = 3 if argv[1] == "-u" else 2
    return " ".join(argv[1:n]), argv[n:]


def dry_commands(out):
    """{label: (environment of env, argv)} of the DRY_RUN lines."""
    cmds = {}
    for line in out:
        if line.startswith("DRY_RUN: ") and not line.startswith("DRY_RUN: nothing"):
            label, _, rest = line[len("DRY_RUN: "):].partition(":")
            cmds[label] = env_command(rest)
    return cmds


def start_free(argv):
    return [("<start>" if prev == "--job-start" else a) for prev, a in zip([None] + argv, argv)]


def test_sbatch_dry_run(tmp_path):
    t = Tree(tmp_path)
    res = t.run([SBATCH, "klsoap"], TORCH_X="1", CUBLAS_Y="2")
    assert res.returncode == 0, res.stderr
    out = [t.placeholder(x) for x in res.stdout.splitlines()]
    assert out[0].startswith(f"job {JOB_ID} on ") and out[0].endswith(f", commit {COMMIT}, method klsoap")
    assert [x for x in out if x.startswith("checkpoint ")] == [
        f"checkpoint {c.path}" for c in RUNS.checkpoints("klsoap", "/P")]
    assert "checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, p3c7_runs.py " \
           "equal to 5aa8058, the checkpoints present" in out
    env_lines = out[out.index("environ begin") + 1:out.index("environ end")]
    assert env_lines == ["environ CUBLAS_Y=2", "environ TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0", "environ TORCH_X=1"]
    cmds = dry_commands(out)
    assert list(cmds) == ["t2 u350", "t2 u375", "process 2", "process 1"]
    det = "CUBLAS_WORKSPACE_CONFIG=:4096:8"
    assert [e for e, _ in cmds.values()] == [det, det, det, "-u CUBLAS_WORKSPACE_CONFIG"]
    for u in (350, 375):
        assert cmds[f"t2 u{u}"][1] == RUNS.t2_argv("klsoap", u, JOB_ID, "/P")
    for p in ("1", "2"):
        assert start_free(cmds[f"process {p}"][1]) == start_free(RUNS.probe_argv(p, "klsoap", JOB_ID, "0", "/P"))
    assert out[-1] == "DRY_RUN: nothing was run" and t.calls() == [] and not t.out.exists()


def test_sbatch_job_log_order_and_environments(tmp_path):
    t = Tree(tmp_path)
    # a CUBLAS_WORKSPACE_CONFIG in the job's own environment does not reach process 1 (env -u)
    res = t.run([SBATCH, "muon"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-muon", CUBLAS_WORKSPACE_CONFIG=":16:8")
    assert res.returncode == 0, res.stdout + res.stderr
    calls = t.calls()
    kinds = [("t2 " + c.split("--run-tag ")[1].split()[0]) if " scripts/train.py " in c else
             ("p" + c.split("--process ")[1].split()[0]) for c in calls]
    assert kinds == ["t2 t2u350", "t2 t2u375", "p2", "p1"]
    assert [c.split()[:2] for c in calls] == [["0", ":4096:8"]] * 3 + [["0", "unset"]]
    out = res.stdout.splitlines()
    for line in ("t2 u350 exit 0", "t2 u375 exit 0", "process 2 exit 0", "process 1 exit 0",
                 "V8: 0 'torch._dynamo hit config' line(s) in the logs of this job's processes"):
        assert line in out
    cmd_lines = [x for x in out if x.startswith("cmd ")]
    assert [x.split(":")[0] for x in cmd_lines] == ["cmd t2 u350", "cmd t2 u375", "cmd process 2", "cmd process 1"]
    assert [env_command(x.split(":", 1)[1])[0] for x in cmd_lines] == [
        "CUBLAS_WORKSPACE_CONFIG=:4096:8"] * 3 + ["-u CUBLAS_WORKSPACE_CONFIG"]
    assert sorted(p.name for p in t.out.iterdir()) == ["process1.log", "process2.log", "t2u350.log", "t2u375.log"]
    assert (t.out / "process2.log").read_text() == "probe process 2\n"


@pytest.mark.parametrize("env, code, present, absent", [
    (dict(FAKE_P2_EXIT="3"), 3, "process 1 not started: process 2 did not pass", "p1"),
    (dict(FAKE_T2_FAIL="t2u375"), 3, "process 2 skipped: a GPU T2 train.py run failed", "p2"),
    (dict(FAKE_P1_EXIT="1"), 1, "process 1 exit 1", None),
    (dict(FAKE_HIT="1"), 1, "V8: 1 'torch._dynamo hit config' line(s)", None),
    (dict(FAKE_HIT="2", FAKE_P2_EXIT="3"), 3, "V8: 1 'torch._dynamo hit config' line(s)", "p1"),
])
def test_sbatch_failures(tmp_path, env, code, present, absent):
    t = Tree(tmp_path)
    res = t.run([SBATCH, "adamw"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-adamw", **env)
    assert res.returncode == code, res.stdout + res.stderr
    assert present in res.stdout.splitlines() or any(x.startswith(present) for x in res.stdout.splitlines())
    if absent == "p1":
        assert not any("--process 1" in c for c in t.calls())
    if absent == "p2":
        assert not any("--process" in c for c in t.calls())


def lay_out(t, res, real, dest, method):
    """A copy as probe_9a_runs.py files lists it: the job log (stdout and stderr: Slurm writes both to --output) and
    the process and GPU T2 logs of the sbatch run in Tree t; the rows and process summaries of the CPU processes in
    real (named after the CPU runs, not after this job)."""
    for name, src in RUNS.files(JOB_ID, method):
        if name.startswith("slurm/") or name.endswith(".log"):
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
        if name.startswith("slurm/"):
            (dest / name).write_text(res.stdout + res.stderr)
        elif name.endswith(".log"):
            shutil.copy(t.out / Path(src).name, dest / name)
    shutil.copytree(real / "rows", dest / "rows")
    for p in ("1", "2"):
        shutil.copy(real / f"process{p}.json", dest)
    return dest


def test_m1_the_analysis_reads_the_job_log_of_the_real_sbatch(runs, data, tmp_path, monkeypatch, capsys):
    """Spec 9-1 sec. 15 M1: probe_9a.sbatch's closing line "V8: <n> ..." is not a hit. The real sbatch runs with the
    stand-ins, its probe_9a.py printing the logs of real CPU processes again; (a) no hit: every checkpoint is read,
    exit 0; (b) one hit at the end of process 1 (FAKE_HIT=1): only its last checkpoint (the full one, after the timing
    checkpoint, spec 9-1 sec. 16 J3) is not read (V8)."""
    (tmp_path / "real").mkdir()
    real = real_copy(runs, data, tmp_path / "real", monkeypatch, capsys)
    names = sorted(f.stem for f in (real / "rows").glob("*.jsonl"))
    last = next(n for n in names if n.endswith("_jp1") and "_u10_" in n)
    assert len(names) == 4
    for case, hits in (("a", 0), ("b", 1)):
        t = Tree(tmp_path / case)
        res = t.run([SBATCH, "adamw"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-adamw", FAKE_REPLAY=str(real),
                    **(dict(FAKE_HIT="1") if hits else {}))
        assert res.returncode == hits, res.stdout + res.stderr
        line = f"V8: {hits} 'torch._dynamo hit config' line(s) in the logs of this job's processes"
        assert res.stdout.splitlines()[-1] == line and H.AN.SBATCH_V8.fullmatch(line)
        replayed = "probe process 1\n" + (real / "process1.log").read_text()
        assert (t.out / "process1.log").read_text().startswith(replayed)
        copy_dir = lay_out(t, res, real, tmp_path / f"copy_{case}", "adamw")
        out = tmp_path / f"{case}.json"
        capsys.readouterr()
        code = H.AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10"])
        result = json.loads(out.read_text())
        assert result["job_failures"] == {} and result["missing_processes"] == {}
        if hits:
            assert code == 3 and read_names(result) == [n for n in names if n != last]
            assert result["not_read"] == {
                last: ["V8: 1 'torch._dynamo hit config' line(s) in process1.log during this checkpoint"]}
        else:
            assert code == 0 and read_names(result) == names and result["not_read"] == {}


@pytest.mark.parametrize("args, env, code, message", [
    (["adamw"], dict(SLURM_JOB_NAME="probe_9a.sbatch"), 1, "is not exp02-probe-9A-adamw"),
    (["adamw"], dict(FAKE_DIRTY="1"), 1, "not clean"),
    (["adamw"], dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
    (["adamw"], dict(FAKE_P3C7_DIFF="1"), 2, "p3c7_runs.py differs from 5aa8058; refusing to run"),
    (["adamw"], dict(missing="1"), 2, "is missing; refusing to run"),
    (["adamw"], dict(kl_opt="1"), 1, "kl_opt.py missing"),
    (["adamw"], dict(out="1"), 1, "exists; refusing to run"),
    (["lion"], {}, 1, "usage"),
    ([], {}, 1, "usage"),
])
def test_sbatch_refusals(tmp_path, args, env, code, message):
    t = Tree(tmp_path)
    env = {"SLURM_JOB_NAME": "exp02-probe-9A-adamw", **env}
    if env.pop("missing", None):
        Path(RUNS.checkpoints("adamw", str(t.project))[3].path).unlink()
    if env.pop("kl_opt", None):
        (t.repo / "third_party" / "kl_opt.py").unlink()
    if env.pop("out", None):
        t.out.mkdir(parents=True)
    res = t.run([SBATCH, *args], dry=False, **env)
    assert res.returncode == code and message in res.stderr, res.stderr
    assert t.calls() == [] and "checks passed" not in res.stdout


def submit(t, *methods, dry=True, **env):
    return t.run([SUBMIT, *methods], dry=dry, **env)


def test_submit_dry_run(tmp_path):
    t = Tree(tmp_path)
    res = submit(t)
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert out[0] == f"HEAD {COMMIT} Thu Oct 22 21:00:00 2026 -0400"
    assert sum(x.startswith("checkpoint ") for x in out) == 20
    assert "total: spent 0.00 SU (exp02- rows since 2026-10-22) + planned caps 24.00 SU = 24.00 SU (limit 360 SU)" in out
    assert "estimate of the planned jobs: 8.00 GPU-h = 16.00 SU" in out
    assert any(x.startswith("REMINDER: budget layer 1") for x in out) and not any(x.startswith("submit ") for x in out)
    dry = [shlex.split(x[len("DRY_RUN: "):]) for x in out if x.startswith("DRY_RUN: ") and "nothing" not in x]
    assert dry == [["sbatch", "--job-name", f"exp02-probe-9A-{m}", "--time", "03:15:00", SBATCH, m]
                   for m in H.METHODS]
    assert out[-1] == "DRY_RUN: nothing was submitted" and t.sbatch_calls() == []
    assert (t.project / "sacct_calls.txt").read_text().split()[:5] == ["-X", "-P", "-n", "-S", "2026-10-22"]
    # the login-node check of every method's process 2 and process 1, with the job's own arguments (sec. 14 S2)
    checks = [x for x in out if x.startswith("check ")]
    assert [x.split(":")[0] for x in checks] == [f"check {m} process {p}" for m in H.METHODS for p in ("2", "1")]
    calls = (t.project / "check_calls.txt").read_text().splitlines()
    assert [c.split(" ", 2)[2] for c in calls] == [" ".join(RUNS.check_argv(p, m, str(t.project))[1:])
                                                   for m in H.METHODS for p in ("2", "1")]
    assert all(c.split()[:2] == ["unset", "unset"] for c in calls)


def test_submit_subset_and_real_submission(tmp_path):
    t = Tree(tmp_path)
    res = submit(t, "klsoap", "soap", FAKE_SACCT="9|exp02-probe-9A-adamw|COMPLETED|01:00:00")
    assert res.returncode == 0, res.stderr
    assert "total: spent 2.00 SU (exp02- rows since 2026-10-22) + planned caps 12.00 SU = 14.00 SU (limit 360 SU)" \
        in res.stdout.splitlines()
    res = submit(t, "klsoap", "soap", dry=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[-2:] == ["exp02-probe-9A-klsoap 7001", "exp02-probe-9A-soap 7002"]
    assert t.sbatch_calls() == [f"--job-name exp02-probe-9A-{m} --time 03:15:00 {SBATCH} {m}" for m in ("klsoap",
                                                                                                         "soap")]


@pytest.mark.parametrize("methods, env, message", [
    ((), dict(FAKE_DIRTY="1"), "not clean"),
    ((), dict(FAKE_CODE_DIFF="1"), "differ from f54abb7"),
    ((), dict(FAKE_P3C7_DIFF="1"), "p3c7_runs.py differs from 5aa8058"),
    ((), dict(FAKE_CHECK_EXIT="2"), "probe_9a.py --check-only failed for adamw process 2"),
    ((), dict(FAKE_QUEUE="  49700099     exp02-probe-9A-muon  PENDING       0:00"), "in the queue"),
    ((), dict(FAKE_QUEUE="  49700099              exp02-other SUSPENDED       0:00"), "in the queue"),
    ((), dict(missing="1"), "is missing; nothing is submitted"),
    ((), dict(FAKE_SACCT_FAIL="1"), "sacct failed"),
    ((), dict(FAKE_SACCT="9|exp02-big|COMPLETED|7-12:00:00"), "plan refused"),
    (("lion",), {}, "usage"),
    (("soap", "soap"), {}, "usage"),
])
def test_submit_refusals(tmp_path, methods, env, message):
    t = Tree(tmp_path)
    if env.pop("missing", None):
        Path(RUNS.checkpoints("muon", str(t.project))[4].path).unlink()
    for dry in (True, False):
        res = submit(t, *methods, dry=dry, **env)
        assert res.returncode == 1 and message in res.stderr, (dry, res.stderr)
        assert t.sbatch_calls() == [] and "DRY_RUN: sbatch" not in res.stdout


def test_submit_queue_of_other_experiments_is_fine_and_sbatch_failure(tmp_path):
    t = Tree(tmp_path)
    assert submit(t, FAKE_QUEUE="  49700099            exp01-P6-x  PENDING       0:00").returncode == 0
    res = submit(t, "adamw", dry=False, FAKE_SBATCH_FAIL="1")
    assert res.returncode == 1 and "sbatch failed for exp02-probe-9A-adamw" in res.stderr
