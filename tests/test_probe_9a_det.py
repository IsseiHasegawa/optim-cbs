"""Spec 9-1 sec. 19 and 19.2, the deterministic-probe check: probe_9a_runs.py det, processes D and N of probe_9a.py on
the CPU with tiny runs, probe_9a_det.sbatch and probe_9a_det_submit.sh with stand-ins, and probe_9a_analysis.py --det
on copies written by real processes."""
import collections
import json
import shlex
import shutil

import pytest
import torch

import probe_9a_helpers as H
import probe_9a_trees as TR
import test_probe_9a_jobs as J
from test_probe_9a_jobs import data, eager, runs  # noqa: F401 (fixtures)

C, P, RUNS, AN, T = H.C, H.P, H.RUNS, H.AN, H.T
SMALL_DET = ["--grid", "8", "16", "--n-probes", "2", "--e-sel", "16", "--matrices", "qkv", "w1",
             "--wandb-group", RUNS.DET_GROUP]
PROBES = [f"{b}/{i}" for b in (8, 16) for i in (0, 1)]


@pytest.fixture(autouse=True)
def mode_back():
    """Process D switches the deterministic algorithms on in this test process; they are switched back after."""
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32,
              torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before[1:3]
    torch.backends.cudnn.benchmark = before[3]


# ----------------------------------------------------------------------------- probe_9a_runs.py det

def test_det_runs_estimate_names_commands_and_files(capsys, monkeypatch):
    """Spec 9-1 sec. 19: est 0.87 GPU-h (D 1,896.9 s + N 1,200.3 s; with D's memmap reads, 18,496 sequences x 0.020 s
    per checkpoint, and N's reading of train.bin, 14.0 GB at 134 MB/s, review S1), cap 1.31, --time 01:34:00; the P5
    checkpoints;
    run names exp02-probe-9A-det_<m>_B256_ot8_s101_u<u>_<D|N>_j<job>; commands of D and N; the copy list."""
    terms, seconds = RUNS.det_job_seconds()
    d, _ = RUNS.det_checkpoint_seconds("D")
    n, _ = RUNS.det_checkpoint_seconds("N")
    assert d["gradients"] == pytest.approx(34_944 * 1024 / 1e6 * 1.85) and n["gradients"] == pytest.approx(35.782656)
    assert d["delta_files"] == n["delta_files"] == 12 * 3.0 and d["loads_steps"] == 120
    assert d["memmap_reads"] == pytest.approx((4 * (16 + 256 + 4096) + 2 * 2 * 256) * 0.020) and "memmap_reads" not in n
    assert terms["D"] == pytest.approx(644 + 2 * (33 + sum(d.values())))
    assert terms["N"] == pytest.approx(644 + 2 * (33 + sum(n.values())) + 7_000_000_695 * 2 / 134e6)
    assert round(terms["D"], 1) == 1896.9 and round(terms["N"], 1) == 1200.3 and round(seconds / 3600, 4) == 0.8603
    assert RUNS.estimate("det") == (0.87, 1.31) and RUNS.time_text(1.31) == "01:34:00"
    assert RUNS.estimate("scan") == (1.67, 2.51)  # the scan's estimate unchanged
    e = RUNS.checkpoint_estimates()
    assert 2 * (e["D"] + e["N"]) == pytest.approx(seconds / 3600)
    cks = RUNS.scan_checkpoints("muon", "/P")
    assert [c.path for c in cks] == [c.path for c in RUNS.checkpoints("muon", "/P") if c.kind == "full"]
    assert RUNS.probe_run_id("muon", cks[0], "777", RUNS.DET_GROUP, "D") == \
        "exp02-probe-9A-det_muon_B256_ot8_s101_u5110_D_j777"
    cks = RUNS.scan_checkpoints("soap", "/P")
    for p in ("D", "N"):
        argv = RUNS.det_argv(p, "soap", "777", "1700000000", "/P")
        a = P.parse_args(argv[2:])
        P.check_settings(a)
        assert (a.process, a.grid, a.n_probes, a.e_sel, a.matrices, a.delta_dir, a.wandb_group) == (
            p, [16, 256, 4096], 4, 256, ["qkv", "w1"], "/P/exp02/probe9A_det/777/delta", "exp02-probe-9A-det")
        assert (a.out, a.est_gpu_hours, a.cap_gpu_hours, a.timing, a.t2_final) == (
            "/P/exp02/probe9A_det/777", 0.87, 1.31, None, [])
        assert a.checkpoints == [c.path for c in cks]
    with pytest.raises(RUNS.RunsError):
        RUNS.det_argv("1", "soap", "777", "1", "/P")
    names = [x for x, _ in RUNS.job_files("777", "adamw", "det")]
    assert names[:2] == ["sacct.txt", "slurm/exp02-probe-9A-det-adamw-777.out"]
    assert {"processD.json", "processN.json", "processD.log", "processN.log"} <= set(names)
    assert "rows/exp02-probe-9A-det_adamw_B256_ot8_s101_u10220_N_j777.jsonl" in names
    assert sum(x.startswith("rows/") for x in names) == sum(x.startswith("ledger/") for x in names) == 4
    assert sum(x.startswith("delta/") and x.endswith(".pt.sha256") for x in names) == 24
    assert not any(x.endswith(".pt") for x in names)
    lines, submits = RUNS.plan("11|exp02-probe-9A-adamw|COMPLETED|01:00:00", list(H.METHODS), "det")
    assert "total: spent 2.00 SU (exp02- rows since 2026-10-22) + planned caps 10.48 SU = 12.48 SU (limit 360 SU)" \
        in lines
    assert submits == [f"submit exp02-probe-9A-det-{m} 01:34:00" for m in H.METHODS]
    monkeypatch.setenv("PROJECT", "/P")
    assert RUNS.main(["det", "checkargv", "N", "muon"]) == 0
    assert capsys.readouterr().out.split("\n")[:-1] == RUNS.det_argv("N", "muon", "<jobid>", "0", "/P") + [
        "--check-only", "--job-id", "<jobid>"]
    for bad in (["det", "argv", "1", "soap", "7", "1"], ["det", "checkargv", "soap"], ["det", "nothing"],
                ["det", "plan", "soap", "soap"]):
        assert RUNS.main(bad) == 1
    assert RUNS.estimate() == (2.0, 3.0)  # the cost job unchanged


# ----------------------------------------------------------------------------- processes D and N on the CPU

def watch(monkeypatch):
    """The modes applied and the streams opened, in order."""
    seen = dict(mode=[], stream=[])
    real_mode, real_stream = C.apply_mode, T.TokenStream

    def mode(deterministic):
        seen["mode"].append(deterministic)
        real_mode(deterministic)

    def stream(path, seq_len, seed, in_memory=False):
        s = real_stream(path, seq_len, seed, in_memory=in_memory)
        seen["stream"].append((in_memory, type(s.tokens).__name__))
        return s
    monkeypatch.setattr(C, "apply_mode", mode)
    monkeypatch.setattr(T, "TokenStream", stream)
    return seen


def run_d(job, monkeypatch, cks, delta, *extra):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    code = job.main("--process", "D", "--checkpoints", *cks, "--delta-dir", delta, *SMALL_DET, *extra)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    return code


def test_process_d_end_to_end(runs, data, tmp_path, monkeypatch):
    """D on a checkpoint made without --deterministic: deterministic mode, memmap; per checkpoint V1, warm-up, each
    probe twice (V3), L_E(w) twice (V4); each first Delta saved with its SHA-256; the run name ends in _D."""
    run = runs[("klsoap", "nd")]
    seen = watch(monkeypatch)
    job = J.Job(tmp_path, monkeypatch)
    delta = tmp_path / "delta"
    assert run_d(job, monkeypatch, [H.ckpt(run, 10), H.ckpt(run, 16)], delta) == 0
    assert seen == dict(mode=[True], stream=[(False, "memmap")])
    rows = job.rows()
    assert [k.split("_D_")[0] for k in sorted(rows)] == [f"exp02-probe-9A-det_klsoap_B8_ot0.01122_s7_u{u}"
                                                          for u in (10, 16)]
    names = [n for n, _ in torch.load(H.ckpt(run, 10), map_location="cpu", weights_only=False)["model"].items()]
    for rid, rs in rows.items():
        u = 10 if "_u10_" in rid else 16
        assert collections.Counter(r["role"] for r in rs) == dict(v1=1, warmup=3, probe=4, repeat=4, baseline=2,
                                                                  checkpoint=1)
        v1 = rs[0]
        assert v1["deterministic"] is True and v1["checkpoint_deterministic"] is False
        for r in (r for r in rs if r["role"] == "probe"):
            path = delta / f"u{u}_B{r['B']}_i{r['i']}.pt"
            assert r["delta_file"] == str(path) and r["delta_sha256"] == P.sha256_file(path)
            assert (delta / f"{path.name}.sha256").read_text() == f"{r['delta_sha256']}  {path.name}\n"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert list(saved) == names and all(t.dtype == torch.float32 for t in saved.values())
            total = sum(float(t.double().square().sum()) for t in saved.values()) ** 0.5
            assert total == pytest.approx(r["delta_norm"]["total"], rel=1e-12) and r["computation"] == 1
        reps = [r for r in rs if r["role"] == "repeat"]
        assert [r["repeat_of"] for r in reps] == PROBES and all(r["computation"] == 2 for r in reps)
        assert all(r["bitwise"] and set(r["rel_diff_parts"]) == {"whole", "qkv", "w1"} for r in reps)
        assert [r["sample_ids"] for r in rs if r["role"] == "probe"] == [[list(C.probe_span(b, i))] for b in (8, 16)
                                                                          for i in (0, 1)]
        base = [r for r in rs if r["role"] == "baseline"]
        assert [b["sample_ids"] for b in base] == [[["E_sel", 0, 16]]] * 2
        checks = rs[-1]["checks"]
        assert set(checks["v3"]) == set(PROBES) and checks["v4"] == dict(bf16=0.0, fp32=0.0)
    assert len(list(delta.glob("*.pt"))) == 8 and not list(delta.glob("*.tmp"))
    rec = next(iter(job.ledgers().values()))
    assert (rec["process"], rec["kind"], rec["mode_deterministic"], rec["deterministic"]) == ("D", "D", True, False)
    assert job.summary("D")["status"] == "complete" and job.summary("D")["deterministic"] is True


def scaled_copy(path, factor):
    """D's file of one probe replaced by factor x its Delta, with a .sha256 that matches."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    torch.save({k: v * factor for k, v in saved.items()}, path)
    path.with_name(path.name + ".sha256").write_text(f"{P.sha256_file(path)}  {path.name}\n")


def test_process_n_compares_with_d_in_the_direction_of_the_spec(runs, data, tmp_path, monkeypatch):
    """N in the run's mode (train.bin in memory): each probe twice; ||Delta_N - Delta_D|| / ||Delta_N|| per
    computation for the whole model and qkv, w1 (spec 9-1 sec. 19; with Delta_D = 3 Delta_N this is 2, the other
    direction would give 2/3); a missing file and a wrong .sha256 give "no D: ..."."""
    run = runs[("soap", "nd")]
    delta = tmp_path / "delta"
    assert run_d(J.Job(tmp_path / "d", monkeypatch), monkeypatch, [H.ckpt(run, 10)], delta) == 0
    scaled_copy(delta / "u10_B8_i1.pt", 3.0)
    (delta / "u10_B16_i0.pt").unlink()
    (delta / "u10_B16_i1.pt.sha256").write_text("0" * 64 + "  u10_B16_i1.pt\n")
    seen = watch(monkeypatch)
    job = J.Job(tmp_path / "n", monkeypatch)
    assert job.main("--process", "N", "--checkpoints", H.ckpt(run, 10), "--delta-dir", delta, *SMALL_DET) == 0
    assert seen == dict(mode=[False], stream=[(True, "ndarray")])
    (rid, rs), = job.rows().items()
    assert rid.startswith("exp02-probe-9A-det_soap_B8_ot0.01122_s7_u10_N_")
    reps = {r["repeat_of"]: r for r in rs if r["role"] == "repeat"}
    assert rs[0]["deterministic"] is False and not any("delta_file" in r for r in rs)
    for key in ("8/0",):  # the CPU computes D and N alike
        assert reps[key]["vs_D"] == [dict(whole=0.0, qkv=0.0, w1=0.0)] * 2
    for x in reps["8/1"]["vs_D"]:
        assert x == dict(whole=pytest.approx(2.0, rel=1e-6), qkv=pytest.approx(2.0, rel=1e-6),
                         w1=pytest.approx(2.0, rel=1e-6))
    assert reps["16/0"]["vs_D"] == f"no D: u10_B16_i0.pt or its .sha256 is not in {delta}"
    assert reps["16/1"]["vs_D"].startswith("no D: the SHA-256 of u10_B16_i1.pt is ") and \
        reps["16/1"]["vs_D"].endswith(f"its .sha256 says {'0' * 64}")
    checks = rs[-1]["checks"]
    assert set(checks["vs_D"]) == {"8/0", "8/1"} and set(checks["no_D"]) == {"16/0", "16/1"}
    assert all(r["bitwise"] for r in reps.values()) and rs[-1]["status"] == "complete"
    assert job.summary("N")["status"] == "complete"


def test_relative_is_measured_against_its_first_argument():
    """relative(ref, other) = ||other - ref|| / ||ref||, per target too (the direction of spec 9-1 sec. 19)."""
    ref = [torch.tensor([3.0, 4.0]), torch.tensor([1.0, 0.0])]
    other = [torch.tensor([0.0, 0.0]), torch.tensor([3.0, 0.0])]
    bitwise, rel = P.relative(ref, other, [("m", 1)])
    assert bitwise is False and rel == dict(whole=pytest.approx(29 ** 0.5 / 26 ** 0.5), m=pytest.approx(2.0))


def test_process_d_records_v3_and_v4_failures_and_goes_on(runs, data, tmp_path, monkeypatch):
    """A V3 or V4 failure in D is an outcome (spec 9-1 sec. 19): recorded, the process goes on and exits 0."""
    run = runs[("adamw", "nd")]
    real_probe, real_eval = C.probe, C.evaluate
    calls = collections.Counter()

    def probe(state, x, y, **kw):
        step = real_probe(state, x, y, **kw)
        calls["probe"] += 1
        if len(x) == 16 and calls["probe"] % 2 == 0:  # every second computation at B = 16 moves one weight
            step.delta[0] = step.delta[0].clone()
            step.delta[0].view(-1)[0] += 1e-3
        return step

    def evaluate(model, view, n_seq, micro, device, prec):
        calls["eval"] += 1
        loss, means = real_eval(model, view, n_seq, micro, device, prec)
        return loss + 1e-7 * calls["eval"], means
    monkeypatch.setattr(C, "probe", probe)
    monkeypatch.setattr(C, "evaluate", evaluate)
    job = J.Job(tmp_path, monkeypatch)
    assert run_d(job, monkeypatch, [H.ckpt(run, 10), H.ckpt(run, 16)], tmp_path / "delta") == 0
    for rs in job.rows().values():
        checks = rs[-1]["checks"]
        assert rs[-1]["status"] == "complete"
        assert {k for k, v in checks["v3"].items() if not v["bitwise"]} == {"16/0", "16/1"}
        assert all(x > 0 for x in checks["v4"].values())
    assert job.summary("D")["status"] == "complete"
    # --det reads these checkpoints (an outcome, not a failed check) and R-D1 lists them; N is missing here
    copy_dir = tmp_path / "copy"
    shutil.copytree(job.out, copy_dir / "rows", ignore=shutil.ignore_patterns("*.json"))
    shutil.copy(job.out / "processD.json", copy_dir)
    out = tmp_path / "det.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--det"]) == 3
    res = json.loads(out.read_text())
    assert res["not_read"] == {} and list(res["missing_processes"].values()) == [
        ["processN.json is missing: the process did not start or did not end"]]
    assert res["R_D1"]["result"] == "does not repeat" and len(res["R_D1"]["failing"]) == 2
    assert all("V3 not bitwise at ['16/0', '16/1']; V4 not 0 in ['bf16', 'fp32']" in x for x in res["R_D1"]["failing"])


@pytest.mark.parametrize("case, message", [
    ("det_checkpoint", "process D needs checkpoints made without --deterministic"),
    ("no_cublas", "CUBLAS_WORKSPACE_CONFIG=:4096:8"),
    ("no_delta_dir", "--delta-dir belongs to processes D and N, which need it"),
    ("delta_dir_in_1", "--delta-dir belongs to processes D and N, which need it"),
    ("timing_in_n", "--timing belongs to process 1"),
    ("n_probes", "--n-probes must be 1 to 128"),
])
def test_d_and_n_refusals(runs, data, tmp_path, monkeypatch, capsys, case, message):
    job = J.Job(tmp_path, monkeypatch)
    nd = H.ckpt(runs[("adamw", "nd")], 10)
    args = ["--process", "D", "--checkpoints", nd, "--delta-dir", tmp_path / "delta", *SMALL_DET]
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if case == "det_checkpoint":
        args[3] = H.ckpt(runs[("adamw", "det")], 10)
    elif case == "no_cublas":
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    elif case == "no_delta_dir":
        args = args[:4] + args[6:]
    elif case == "delta_dir_in_1":
        args = ["--process", "1", "--checkpoints", nd, "--delta-dir", tmp_path / "delta", *J.SMALL]
    elif case == "timing_in_n":
        args[1] = "N"
        args += ["--timing", nd]
    elif case == "n_probes":
        args += ["--n-probes", "129"]
    assert job.main(*args) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "delta").exists()


def stop_d_at_u16(monkeypatch):
    real_v1 = C.State.v1
    monkeypatch.setattr(C.State, "v1", lambda self: (real_v1(self)[0] + (["optimizer.state.0: values differ"]
                                                                          if self.u == 16 else []), []))


def det_copy(runs, tmp_path, monkeypatch, capsys, method="klsoap", d_stops=False):
    """D, then N, of one method on the CPU into tmp_path/copy: rows/, processD.json, processN.json and the process logs
    (their stdout); d_stops: D stops at its second checkpoint (V1)."""
    run = runs[(method, "nd")]
    cks = [H.ckpt(run, 10), H.ckpt(run, 16)]
    copy_dir, delta = tmp_path / "copy", tmp_path / "delta"
    (copy_dir / "rows").mkdir(parents=True)
    for p in ("D", "N"):
        job = J.Job(tmp_path / p, monkeypatch)
        monkeypatch.setattr(T, "run_id_suffix", lambda tag: "_j7")
        capsys.readouterr()
        if p == "D":
            with monkeypatch.context() as m:
                if d_stops:
                    stop_d_at_u16(m)
                assert run_d(job, monkeypatch, cks, delta) == (3 if d_stops else 0)
        else:
            assert job.main("--process", "N", "--checkpoints", *cks, "--delta-dir", delta, *SMALL_DET) == 0
        for f in job.out.glob("*.jsonl"):
            shutil.copy(f, copy_dir / "rows")
        shutil.copy(job.out / f"process{p}.json", copy_dir)
        (copy_dir / f"process{p}.log").write_text(capsys.readouterr().out)
    return copy_dir


def test_the_analysis_det_reads_a_real_copy(runs, data, tmp_path, monkeypatch, capsys):
    """D and N on the CPU, then --det: R-D1 repeats; per B and target identical (the CPU computes both modes alike);
    the time ratios per part and the evaluation from the second L_E(w)."""
    copy_dir = det_copy(runs, tmp_path, monkeypatch, capsys)
    out = tmp_path / "det.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--det"]) == 0
    res = json.loads(out.read_text())
    assert set(res) == {"inputs", "det", "checkpoints", "not_read", "processes", "missing_processes",
                        "job_failures", "R_D1", "methods", "nonfinite_fields"}
    assert res["R_D1"] == dict(result="repeats", failing=[], not_determined=[]) and res["not_read"] == {}
    assert set(res["methods"]) == {"klsoap"} and set(res["methods"]["klsoap"]) == {"u10", "u16"}
    for u, block in res["methods"]["klsoap"].items():
        assert set(block) == {"D", "N", "R_D2", "summary_label", "no_D", "times"}
        assert block["D"]["v3"]["all_bitwise"] and block["D"]["v4"] == dict(bf16=0.0, fp32=0.0)
        assert set(block["R_D2"]) == {"8", "16"} and block["summary_label"] == "identical" and block["no_D"] == {}
        for cell in block["R_D2"].values():
            assert set(cell) == {"whole", "qkv", "w1"}
            assert all(c["label"] == "identical" and c["n_D_vs_N"] == 4 and c["n_N_spread"] == 2 for c in cell.values())
        rows = {p: [json.loads(x) for x in (copy_dir / "rows" / f"exp02-probe-9A-det_klsoap_B8_ot0.01122_s7_{u}_{p}_j7"
                                            ".jsonl").read_text().splitlines()] for p in ("D", "N")}
        second = {p: next(r for r in rows[p] if r["role"] == "baseline" and r["index"] == 2) for p in rows}
        ev = block["times"]["eval_s_per_sequence"]["fp32"]
        assert ev["D"] == second["D"]["times"]["eval_s"]["E_sel"]["fp32"] / 16 and ev["N"] == \
            second["N"]["times"]["eval_s"]["E_sel"]["fp32"] / 16 and ev["ratio"] == pytest.approx(ev["D"] / ev["N"])
        grad = block["times"]["8"]["gradient_s"]
        meds = {p: sorted(r["times"]["gradient_s"] for r in rows[p] if r["role"] in ("probe", "repeat")
                          and r["B"] == 8) for p in rows}
        assert grad["D"] == pytest.approx((meds["D"][1] + meds["D"][2]) / 2) and grad["ratio"] == pytest.approx(
            grad["D"] / grad["N"])


def test_the_analysis_det_when_d_stopped(runs, data, tmp_path, monkeypatch, capsys):
    """D stops at its second checkpoint (V1); N runs both: u16 is "no D: D not read (...)", R-D1 not determined there,
    u10 still read; exit 3 (a checkpoint not read)."""
    copy_dir = det_copy(runs, tmp_path, monkeypatch, capsys, method="adamw", d_stops=True)
    out = tmp_path / "det.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--det"]) == 3
    res = json.loads(out.read_text())
    u16 = res["methods"]["adamw"]["u16"]
    assert u16["D"].startswith("no D: D not read (V1: ") and u16["summary_label"] == "no D"
    assert set(u16["no_D"]) == set(PROBES) and all(v == u16["D"] for v in u16["no_D"].values())
    assert all(c == "no D" for cell in u16["R_D2"].values() for c in cell.values())
    assert res["R_D1"]["result"] == "not determined" and res["R_D1"]["not_determined"] == [f"adamw u16: {u16['D']}"]
    assert res["methods"]["adamw"]["u10"]["summary_label"] == "identical"
    assert list(res["not_read"]) == ["exp02-probe-9A-det_adamw_B8_ot0.01122_s7_u16_D_j7"]


# ----------------------------------------------------------------------------- probe_9a_det.sbatch, _submit.sh

@pytest.mark.parametrize("name", TR.SCRIPTS[2:])
def test_det_scripts_bash_syntax_and_header(name):
    assert J.subprocess.run(["/bin/bash", "-n", str(H.EXP / name)]).returncode == 0
    text = (H.EXP / name).read_text()
    if name.endswith(".sbatch"):
        assert text.splitlines()[:5] == ["#!/bin/bash", "#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1",
                                         "#SBATCH --output=logs/%x-%j.out", "#SBATCH --no-requeue"]
    else:
        assert f"SACCT_START={RUNS.SACCT_START}" in text


def test_det_sbatch_dry_run(tmp_path):
    t = TR.Tree(tmp_path, "det")
    res = t.run([t.sbatch, "soap"], TORCH_X="1")
    assert res.returncode == 0, res.stderr
    out = [t.placeholder(x) for x in res.stdout.splitlines()]
    assert [x for x in out if x.startswith("checkpoint ")] == [f"checkpoint {c.path}" for c in
                                                                RUNS.scan_checkpoints("soap", "/P")]
    assert "checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, p3c7_runs.py " \
           "equal to 5aa8058, probe_core.py equal to f1f4884, the checkpoints present" in out
    cmds = J.dry_commands(out)
    assert list(cmds) == ["process D", "process N"]
    assert [e for e, _ in cmds.values()] == ["CUBLAS_WORKSPACE_CONFIG=:4096:8", "-u CUBLAS_WORKSPACE_CONFIG"]
    for p in ("D", "N"):
        assert J.start_free(cmds[f"process {p}"][1]) == J.start_free(RUNS.det_argv(p, "soap", J.JOB_ID, "0", "/P"))
    assert out[-1] == "DRY_RUN: nothing was run" and t.calls() == [] and not t.out.exists()


@pytest.mark.parametrize("env, code, lines", [
    ({}, 0, ["process D exit 0", "process N exit 0"]),
    (dict(FAKE_PD_EXIT="3"), 1, ["process D exit 3", "process N exit 0"]),  # N after D stopped
    (dict(FAKE_PD_EXIT="1"), 1, ["process D exit 1", "process N exit 0"]),
    (dict(FAKE_PN_EXIT="1"), 1, ["process D exit 0", "process N exit 1"]),
    (dict(FAKE_HIT="N"), 1, ["process D exit 0", "process N exit 0"]),
])
def test_det_sbatch_runs_n_after_d_in_every_case(tmp_path, env, code, lines):
    t = TR.Tree(tmp_path, "det")
    res = t.run([t.sbatch, "muon"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-det-muon",
                CUBLAS_WORKSPACE_CONFIG=":16:8", **env)
    assert res.returncode == code, res.stdout + res.stderr
    out = res.stdout.splitlines()
    assert [x for x in out if x.startswith("process ")] == lines
    hits = 1 if "FAKE_HIT" in env else 0
    assert out[-1] == f"V8: {hits} 'torch._dynamo hit config' line(s) in the logs of this job's processes"
    calls = t.calls()
    assert [c.split("--process ")[1].split()[0] for c in calls] == ["D", "N"]
    assert [c.split()[:2] for c in calls] == [["0", ":4096:8"], ["0", "unset"]]
    assert sorted(p.name for p in t.out.iterdir()) == ["processD.log", "processN.log"]


@pytest.mark.parametrize("args, env, code, message", [
    (["adamw"], dict(SLURM_JOB_NAME="exp02-probe-9A-adamw"), 1, "is not exp02-probe-9A-det-adamw"),
    (["adamw"], dict(FAKE_DIRTY="1"), 1, "not clean"),
    (["adamw"], dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
    (["adamw"], dict(FAKE_P3C7_DIFF="1"), 2, "p3c7_runs.py differs from 5aa8058; refusing to run"),
    (["adamw"], dict(FAKE_CORE_DIFF="1"), 2, "probe_core.py differs from f1f4884; refusing to run"),
    (["adamw"], dict(missing="1"), 2, "is missing; refusing to run"),
    (["adamw"], dict(out="1"), 1, "exists; refusing to run"),
    (["lion"], {}, 1, "usage"),
])
def test_det_sbatch_refusals(tmp_path, args, env, code, message):
    t = TR.Tree(tmp_path, "det")
    env = {"SLURM_JOB_NAME": "exp02-probe-9A-det-adamw", **env}
    if env.pop("missing", None):
        J.Path(RUNS.scan_checkpoints("adamw", str(t.project))[1].path).unlink()
    if env.pop("out", None):
        t.out.mkdir(parents=True)
    res = t.run([t.sbatch, *args], dry=False, **env)
    assert res.returncode == code and message in res.stderr, res.stdout + res.stderr
    assert t.calls() == []


def test_det_submit_dry_run_and_refusals(tmp_path):
    t = TR.Tree(tmp_path, "det")
    res = t.run([t.submit])
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert sum(x.startswith("checkpoint ") for x in out) == 8
    assert "total: spent 0.00 SU (exp02- rows since 2026-10-22) + planned caps 10.48 SU = 10.48 SU (limit 360 SU)" \
        in out
    dry = [shlex.split(x[len("DRY_RUN: "):]) for x in out if x.startswith("DRY_RUN: ") and "nothing" not in x]
    assert dry == [["sbatch", "--job-name", f"exp02-probe-9A-det-{m}", "--time", "01:34:00", t.sbatch, m]
                   for m in H.METHODS]
    calls = (t.project / "check_calls.txt").read_text().splitlines()
    assert [c.split(" ", 2)[2] for c in calls] == [" ".join(RUNS.job_check_argv("det", p, m, str(t.project))[1:])
                                                   for m in H.METHODS for p in ("D", "N")]
    res = t.run([t.submit, "klsoap"], dry=False)
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "exp02-probe-9A-det-klsoap 7001"
    for env, message in ((dict(FAKE_CORE_DIFF="1"), "probe_core.py differs from f1f4884"),
                         (dict(FAKE_P3C7_DIFF="1"), "p3c7_runs.py differs from 5aa8058"),
                         (dict(FAKE_QUEUE="  49700099 exp02-probe-9A-scan-muon  PENDING       0:00"), "in the queue"),
                         (dict(FAKE_CHECK_EXIT="2"), "--check-only failed for adamw process D"),
                         (dict(FAKE_SACCT="9|exp02-big|COMPLETED|7-12:00:00"), "plan refused"),
                         (dict(FAKE_DIRTY="1"), "not clean")):
        res = t.run([t.submit], dry=False, **env)
        assert res.returncode == 1 and message in res.stderr, (env, res.stderr)
    assert len(t.sbatch_calls()) == 1


def test_det_the_analysis_reads_the_job_log_of_the_real_sbatch(runs, data, tmp_path, monkeypatch, capsys):
    """probe_9a_det.sbatch with the stand-ins, its probe_9a.py printing the logs of real CPU processes D and N again;
    (a) no hit: every checkpoint read, exit 0; (b) a hit at the end of N: N's last checkpoint not read (V8)."""
    (tmp_path / "real").mkdir()
    real = det_copy(runs, tmp_path / "real", monkeypatch, capsys)
    last = "exp02-probe-9A-det_klsoap_B8_ot0.01122_s7_u16_N_j7"
    for case, hits in (("a", 0), ("b", 1)):
        t = TR.Tree(tmp_path / case, "det")
        res = t.run([t.sbatch, "klsoap"], dry=False, SLURM_JOB_NAME="exp02-probe-9A-det-klsoap",
                    FAKE_REPLAY=str(real), **(dict(FAKE_HIT="N") if hits else {}))
        assert res.returncode == hits, res.stdout + res.stderr
        dest = tmp_path / f"copy_{case}"
        (dest / "slurm").mkdir(parents=True)
        (dest / "slurm" / f"exp02-probe-9A-det-klsoap-{J.JOB_ID}.out").write_text(res.stdout + res.stderr)
        for p in ("D", "N"):
            shutil.copy(t.out / f"process{p}.log", dest)
            shutil.copy(real / f"process{p}.json", dest)
        shutil.copytree(real / "rows", dest / "rows")
        out = tmp_path / f"{case}.json"
        code = AN.main([str(dest), "--out", str(out), "--det"])
        result = json.loads(out.read_text())
        assert result["job_failures"] == {} and result["missing_processes"] == {}
        if hits:
            assert code == 3 and result["not_read"] == {
                last: ["V8: 1 'torch._dynamo hit config' line(s) in processN.log during this checkpoint"]}
            assert result["methods"]["klsoap"]["u16"]["N"] == "not read"
        else:
            assert code == 0 and result["not_read"] == {}


def test_the_analysis_det_when_d_stopped_at_its_first_checkpoint_or_a_rows_file_is_missing(runs, data, tmp_path,
                                                                                            monkeypatch, capsys):
    """Review 2026-10-23 11:32 EDT, M1: (a) D stops at its first checkpoint, so processD.json lists the second in
    not_run;
    (b) one rows file of D, (c) one of N, is not in the copy. --det reports each with its reason ("no D: ..." or "N
    not read") and not_read, and exits 3; no error."""
    run = runs[("muon", "nd")]
    cks = [H.ckpt(run, 10), H.ckpt(run, 16)]
    copy_a, delta = tmp_path / "a", tmp_path / "delta_a"
    (copy_a / "rows").mkdir(parents=True)
    monkeypatch.setattr(T, "run_id_suffix", lambda tag: "_j7")
    for p in ("D", "N"):
        job = J.Job(tmp_path / f"a{p}", monkeypatch)
        if p == "D":
            with monkeypatch.context() as m:
                real_v1 = C.State.v1
                m.setattr(C.State, "v1", lambda self: (real_v1(self)[0] + ["optimizer.state.0: values differ"], []))
                assert run_d(job, monkeypatch, cks, delta) == 3
        else:
            assert job.main("--process", "N", "--checkpoints", *cks, "--delta-dir", delta, *SMALL_DET) == 0
        for f in job.out.glob("*.jsonl"):
            shutil.copy(f, copy_a / "rows")
        shutil.copy(job.out / f"process{p}.json", copy_a)
    assert json.loads((copy_a / "processD.json").read_text())["not_run"] == [str(cks[1])]
    out = tmp_path / "a.json"
    assert AN.main([str(copy_a), "--out", str(out), "--det"]) == 3
    res = json.loads(out.read_text())
    m = res["methods"]["muon"]
    assert m["u10"]["D"].startswith("no D: D not read (V1: ") and m["u10"]["summary_label"] == "no D"
    assert m["u16"]["D"] == ("no D: never started: in not_run of processD.json (the process ended failed: V1: "
                             "['optimizer.state.0: values differ'])")
    assert res["not_read"][f"{cks[1]} (process D, {copy_a})"] == [m["u16"]["D"][len("no D: "):]]
    assert res["checkpoints"][f"{cks[1]} (process D, {copy_a})"]["process"] == "D"
    assert res["R_D1"]["result"] == "not determined" and len(res["R_D1"]["not_determined"]) == 2
    copy_b = det_copy(runs, tmp_path / "b", monkeypatch, capsys, method="soap")
    for p, case in (("D", "b"), ("N", "c")):
        dest = tmp_path / f"copy_{case}"
        shutil.copytree(copy_b, dest)
        gone = f"exp02-probe-9A-det_soap_B8_ot0.01122_s7_u16_{p}_j7"
        (dest / "rows" / f"{gone}.jsonl").unlink()
        out = tmp_path / f"{case}.json"
        assert AN.main([str(dest), "--out", str(out), "--det"]) == 3
        res = json.loads(out.read_text())
        reason = (f"no rows file: process{p}.json lists it (status complete) but rows/{gone}.jsonl is not in the copy")
        assert res["not_read"] == {gone: [reason]} and res["checkpoints"][gone]["process"] == p
        u16 = res["methods"]["soap"]["u16"]
        if p == "D":
            assert u16["D"] == f"no D: {reason}" and set(u16["no_D"]) == set(PROBES)
            assert res["R_D1"]["not_determined"] == [f"soap u16: no D: {reason}"]
        else:
            assert u16["N"] == "not read" and u16["D"]["v3"]["all_bitwise"] is True
        assert res["methods"]["soap"]["u10"]["summary_label"] == "identical"
