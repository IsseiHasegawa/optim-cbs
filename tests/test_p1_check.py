"""Tests for spec 1-3 (specs/exp01/1-3_p1_check.md sec. 4): experiments/exp01_pilot/p1_check.py applies the P1
criteria of the README to a synthetic input directory.

CPU only, no network: the W&B adapter is replaced by a fake, and the job ids are synthetic, so no real P1 output is
read.
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments" / "exp01_pilot" / "p1_check.py"
J1, J2 = 11111111, 22222222
COMMIT = "0123456789abcdef" * 2 + "01234567"
LOG_STEPS = [1] + list(range(10, 101, 10))
POINTS = (21, 41, 62, 82)
MEDIANS = dict(r1=0.0200, r2=0.0202, nodiag=0.0198)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return load_module(SCRIPT, "p1_check")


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


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_inputs(P, root):
    """An input directory that meets every P1 criterion; returns the fake W&B data {name: [{step: train/loss}]}."""
    rows = [dict(optimizer=o, lr=1e-3, noise_floor=0.0, noise_floor_tensor="model.embed.weight", resume_diff=0.0,
                 resume_diff_tensor="model.embed.weight", grad_accum_diff=3e-7,
                 grad_accum_diff_tensor="grad.blocks.0.qkv.weight", step_counters=[30], first_loss=10.9,
                 final_loss=9.8, resume_ok=True, accum_ok=True, learning_ok=True, passed=True) for o in P.OPTIMIZERS]
    write_json(root / "j1" / "correctness_summary.json",
               dict(all_passed=True, results=rows, settings=dict(wandb_group=P.GROUP, child_cap_gpu_hours=0.05,
                                                                 k=15, passthrough=[])))
    for o in P.OPTIMIZERS:
        for name in ("cont_a", "cont_b", "part", "resumed", "accum"):
            rid = f"check_{o}_{name}_20261013-120000"
            write_json(root / "ledger" / f"{rid}.json", dict(run_id=rid, experiment="exp01", role="test",
                                                              status="complete", slurm_job_id=str(J1)))
    wandb, stat, log = {f"{P.GROUP}_correctness_j{J1}": [{}]}, [], [f"job {J2} on v001, commit {COMMIT}"]
    for n, (method, tag) in enumerate(P.J2_RUNS, 1):
        rid = P.run_id(method, tag, J2)
        rec = {k: f"value of {k}" for k in P.T.REQUIRED_AT_START}
        rec.update(run_id=rid, protocol_revision=COMMIT, role="pilot", method=method, experiment="exp01",
                   status="complete", slurm_job_id=str(J2), train_seqs_consumed=1600, data_manifest_hash="d" * 64,
                   optimizer_config_hash=f"optimizer config of {method}", lr_schedule_hash="l" * 64,
                   final_val_loss_full_fp32=7.0, nonfinite_fields=[],
                   throughput=dict(steps_done=100, tokens_seen=100 * 16 * 1024, first_train_loss=10.9,
                                   final_train_loss=7.5, step_time_median_s=MEDIANS[tag]))
        write_json(root / "ledger" / f"{rid}.json", rec)
        curve = [{"kind": "point", "step": s, "tokens": s * 16384, "val/loss": 8.0 - s / 100, "eval_seqs": 98,
                  "eval_precision": "bf16", "nonfinite_fields": []} for s in POINTS]
        curve += [{"kind": kind, "step": 100, "tokens": 100 * 16384, "val/loss": 7.0, "eval_seqs": 98,
                   "eval_precision": prec, "nonfinite_fields": []}
                  for kind, prec in (("final_subset", "bf16"), ("final_dev_full_fp32", "fp32"))]
        write_jsonl(root / "ckpt" / rid / "eval_curve.jsonl", curve)
        if tag != "nodiag":
            model = {"embed.weight": torch.ones(8, 4), "norm.weight": torch.full((4,), 0.5)}
            torch.save(dict(model=model, step=100), root / "ckpt" / rid / "final.pt")
        stat.append(f"/ocean/projects/x/ihasegaw/checkpoints/{rid}/final.pt 134217728")
        log += [f"run {rid}: P=33,460,992 params, 1 micro-batches per step, 16,384 tokens per step",
                f"run {n} {tag} {method} exit 0"]
        wandb[rid] = [{s: 10.0 - s / 50 for s in LOG_STEPS}]
    (root / "final_pt_stat.txt").write_text("\n".join(stat) + "\n")
    (root / "slurm").mkdir()
    (root / "slurm" / f"exp01-P1-J1-{J1}.out").write_text(f"job {J1} on v002\n")
    (root / "slurm" / f"exp01-P1-J2-{J2}.out").write_text("\n".join(log) + "\n")
    (root / "sacct.txt").write_text("JobID|JobName|State|ExitCode|Elapsed|NodeList\n"
                                    f"{J1}|exp01-P1-J1|COMPLETED|0:0|00:12:00|v002\n"
                                    f"{J2}|exp01-P1-J2|COMPLETED|0:0|00:36:00|v001\n")
    return wandb


@pytest.fixture
def inputs(P, tmp_path):
    root = tmp_path / "in"
    return root, make_inputs(P, root)


def ledger(P, root, method, tag):
    return root / "ledger" / f"{P.run_id(method, tag, J2)}.json"


def curve_path(P, root, method, tag):
    return root / "ckpt" / P.run_id(method, tag, J2) / "eval_curve.jsonl"


def check(P, root, wandb, tmp_path, monkeypatch, *extra):
    """(exit code, verdict JSON) of one in-process call; wandb None: W&B must not be read."""
    def read_wandb(entity, project, group):
        assert wandb is not None, "W&B read with --no-wandb"
        assert (entity, project, group) == ("hasegawa01-allegheny-college", "soap-cbs", "exp01-pilot-P1-r1")
        return wandb

    monkeypatch.setattr(P, "read_wandb", read_wandb)
    out = tmp_path / f"verdict_{len(list(tmp_path.glob('verdict_*.json')))}.json"
    code = P.main(["--in-dir", str(root), "--j1-job", str(J1), "--j2-job", str(J2), "--commit", COMMIT,
                   "--out", str(out), *extra])
    return code, json.loads(out.read_text())


def criteria(res):
    return {c["id"]: c for c in res["1-A"]["criteria"] + [c for r in res["1-B"]["runs"] for c in r["criteria"]]
            + [c for m in res["1-C"]["methods"] for c in m["criteria"]]}


# ----------------------------------------------------------------------------- T1: everything met -> PASS

def test_t1_all_criteria_met(P, inputs, tmp_path, monkeypatch, capsys):
    root, wandb = inputs
    code, res = check(P, root, wandb, tmp_path, monkeypatch)
    stdout = capsys.readouterr().out
    assert code == 0 and res["overall"] == dict(verdict="PASS", failed=[], not_checked=[])
    assert "P1: PASS" in stdout.splitlines()
    assert {c["verdict"] for c in criteria(res).values()} == {"PASS"}
    assert len(criteria(res)) == 4 * 4 + 3 + 10 * 6 + 4 * 2
    assert res["expected_eval_steps"] == list(POINTS) and res["commit"] == COMMIT
    assert res["j1_children"]["count"] == 20 and res["j1_children"]["status"] == {"complete": 20}
    assert res["su"]["J1"]["su"] == pytest.approx(0.4) and res["su"]["J2"]["su"] == pytest.approx(1.2)
    assert res["1-D"]["decision"] == "keep per-step diagnostics"
    sha = res["inputs"]["sha256"]
    assert sha["j1/correctness_summary.json"] and sha["sacct.txt"] and sha[f"slurm/exp01-P1-J2-{J2}.out"]
    assert all(sha[f"ckpt/{P.run_id(m, t, J2)}/final.pt"] for m in P.OPTIMIZERS for t in ("r1", "r2"))
    assert all(v for v in sha.values())  # every file looked for was found


# ----------------------------------------------------------------------------- T2: one failure at a time

def j1_not_all_passed(P, root, wandb):
    edit_json(root / "j1" / "correctness_summary.json", lambda s: s.update(all_passed=False))


def stopped_cap(P, root, wandb):
    edit_json(ledger(P, root, "soap", "r1"), lambda r: r.update(status="stopped_cap"))


def steps_99(P, root, wandb):
    edit_json(ledger(P, root, "adamw", "nodiag"), lambda r: r["throughput"].update(steps_done=99))


def final_not_below_first(P, root, wandb):
    edit_json(ledger(P, root, "muon", "r2"), lambda r: r["throughput"].update(final_train_loss=10.9))


def null_required_field(P, root, wandb):
    edit_json(ledger(P, root, "klsoap", "r1"), lambda r: r.update(gpu_model=None))


def dirty_commit(P, root, wandb):
    edit_json(ledger(P, root, "muon", "r1"), lambda r: r.update(protocol_revision=COMMIT + "-dirty"))


def no_point_62(P, root, wandb):
    path = curve_path(P, root, "klsoap", "nodiag")
    write_jsonl(path, [x for x in read_jsonl(path) if not (x["kind"] == "point" and x["step"] == 62)])


def no_full_fp32(P, root, wandb):
    path = curve_path(P, root, "adamw", "nodiag")
    write_jsonl(path, [x for x in read_jsonl(path) if x["kind"] != "final_dev_full_fp32"])


def final_pt_not_listed(P, root, wandb):
    path, rid = root / "final_pt_stat.txt", P.run_id("soap", "r2", J2)
    path.write_text("".join(f"{x}\n" for x in path.read_text().splitlines() if f"/{rid}/" not in x))


def wandb_run_missing(P, root, wandb):
    del wandb[P.run_id("adamw", "r1", J2)]


def log_exit_1(P, root, wandb):
    path = root / "slurm" / f"exp01-P1-J2-{J2}.out"
    path.write_text(path.read_text().replace("run 10 r2 klsoap exit 0", "run 10 r2 klsoap exit 1"))


T2_CASES = [
    (j1_not_all_passed, "1-A: all_passed"),
    (stopped_cap, "1-B run 4 soap r1: 1"),
    (steps_99, "1-B run 2 adamw nodiag: 1"),
    (final_not_below_first, "1-B run 7 muon r2: 2"),
    (null_required_field, "1-B run 8 klsoap r1: 3"),
    (dirty_commit, "1-B run 6 muon r1: 5"),
    (no_point_62, "1-B run 9 klsoap nodiag: 6"),
    (no_full_fp32, "1-B run 2 adamw nodiag: 6"),
    (final_pt_not_listed, "1-B run 5 soap r2: 6"),
    (wandb_run_missing, "1-B run 1 adamw r1: 4"),
    (log_exit_1, "1-B run 10 klsoap r2: 1"),
]


@pytest.mark.parametrize("mutate, failed", T2_CASES, ids=[m.__name__ for m, _ in T2_CASES])
def test_t2_one_failure_at_a_time(P, inputs, tmp_path, monkeypatch, capsys, mutate, failed):
    root, wandb = inputs
    mutate(P, root, wandb)
    code, res = check(P, root, wandb, tmp_path, monkeypatch)
    assert code == 1 and res["overall"] == dict(verdict="FAIL", failed=[failed], not_checked=[])
    assert [cid for cid, c in criteria(res).items() if c["verdict"] != "PASS"] == [failed]
    assert capsys.readouterr().out.splitlines()[-2] == f"P1: FAIL (failed: {failed})"


# ----------------------------------------------------------------------------- T3: 1-C

def test_t3_stop_condition_and_equality(P, inputs, tmp_path, monkeypatch):
    root, wandb = inputs
    edit_json(ledger(P, root, "soap", "r1"), lambda r: r.update(nonfinite_fields=["throughput.peak_vram_reserved_gb"]))
    edit_json(ledger(P, root, "muon", "r2"), lambda r: r["throughput"].update(tokens_seen=99 * 16 * 1024))
    code, res = check(P, root, wandb, tmp_path, monkeypatch)
    assert code == 1 and res["overall"]["failed"] == ["1-C soap: 1", "1-C muon: 2"]
    muon = {c["id"]: c for c in res["1-C"]["methods"][2]["criteria"]}
    assert muon["1-C muon: 2"]["value"]["differ"] == ["tokens_seen"]


def test_t3_recorded_values(P, inputs, tmp_path, monkeypatch):
    root, wandb = inputs
    edit_json(ledger(P, root, "adamw", "r1"), lambda r: (r["throughput"].update(final_train_loss=7.5),
                                                          r.update(final_val_loss_full_fp32=7.0)))
    edit_json(ledger(P, root, "adamw", "r2"), lambda r: (r["throughput"].update(final_train_loss=7.25),
                                                          r.update(final_val_loss_full_fp32=6.5)))
    r1, r2 = (P.run_id("adamw", t, J2) for t in ("r1", "r2"))
    wandb[r1], wandb[r2] = [{s: 9.0 for s in LOG_STEPS}], [{s: 9.125 if s == 50 else 9.0 for s in LOG_STEPS}]
    for tag, losses in (("r1", (8.0, 7.5, 7.0, 6.5)), ("r2", (8.0, 7.5, 7.0625, 6.5))):
        path = curve_path(P, root, "adamw", tag)
        lines = read_jsonl(path)
        for x in lines:
            if x["kind"] == "point":
                x["val/loss"] = losses[POINTS.index(x["step"])]
        write_jsonl(path, lines)
    # As spec 0-7 T8: float64, so that the shift of 1e-4 is not rounded away; the small tensor sets the maximum.
    big, small = torch.full((8,), 1000.0, dtype=torch.float64), torch.full((8,), 0.02, dtype=torch.float64)
    torch.save(dict(model={"big": big, "small": small}), root / "ckpt" / r1 / "final.pt")
    torch.save(dict(model={"big": big.clone(), "small": small + 1e-4}), root / "ckpt" / r2 / "final.pt")
    wandb[P.run_id("soap", "r2", J2)][0].pop(50)  # soap: the logged step sets differ

    code, res = check(P, root, wandb, tmp_path, monkeypatch)
    assert code == 0
    rec = res["1-C"]["methods"][0]["recorded"]
    assert rec["final_train_loss_abs_diff"]["value"] == 0.25
    assert rec["train_loss_max_abs_diff"]["value"] == 0.125 and rec["train_loss_max_abs_diff"]["steps"] == LOG_STEPS
    assert rec["val_loss_max_abs_diff"]["value"] == 0.0625 and rec["val_loss_max_abs_diff"]["steps"] == list(POINTS)
    assert rec["final_val_loss_full_fp32_abs_diff"]["value"] == 0.5
    w = rec["final_weights_max_rel_diff"]
    assert w["tensor"] == "model.small" and w["value"] == pytest.approx(1e-4 / 0.02, rel=1e-6)
    soap = res["1-C"]["methods"][1]["recorded"]["train_loss_max_abs_diff"]
    assert soap["value"] is None and soap["note"].startswith("logged steps differ")


# ----------------------------------------------------------------------------- T4: 1-D

def test_t4_overhead_arithmetic(P, inputs, tmp_path, monkeypatch):
    root, wandb = inputs
    for method, med in (("adamw", dict(r1=0.5, r2=0.75, nodiag=0.5)), ("klsoap", dict(r1=1.0, r2=1.0, nodiag=1.0))):
        for tag, v in med.items():
            edit_json(ledger(P, root, method, tag), lambda r, v=v: r["throughput"].update(step_time_median_s=v))
    code, res = check(P, root, wandb, tmp_path, monkeypatch)
    d = res["1-D"]
    assert code == 0  # 1-D is a decision, not a pass/fail
    assert d["methods"]["adamw"]["overhead"] == 0.25 and d["methods"]["adamw"]["r1_r2_rel_diff"] == 0.4
    assert d["methods"]["klsoap"]["overhead"] == 0.0
    assert d["larger_overhead"] == 0.25 and d["decision"] == "redesign"


def test_t4_decision_boundaries(P):
    assert P.decide(0.03) == "keep per-step diagnostics"
    assert P.decide(math.nextafter(0.03, 1)) == "compute every k steps"
    assert P.decide(0.10) == "compute every k steps"
    assert P.decide(math.nextafter(0.10, 1)) == "redesign"
    assert P.decide(-0.01) == "keep per-step diagnostics"


# ----------------------------------------------------------------------------- T5: --no-wandb -> INCOMPLETE

def test_t5_no_wandb_in_process(P, inputs, tmp_path, monkeypatch):
    root, _ = inputs
    code, res = check(P, root, None, tmp_path, monkeypatch, "--no-wandb")
    expected = [f"1-B run {n} {m} {t}: 4" for n, (m, t) in enumerate(P.J2_RUNS, 1)]
    assert code == 2 and res["overall"] == dict(verdict="INCOMPLETE", failed=[], not_checked=expected)
    assert all(m["recorded"]["train_loss_max_abs_diff"]["not_checked"] for m in res["1-C"]["methods"])
    assert all(r["verdict"] == "NOT CHECKED" for r in res["1-B"]["runs"]) and res["1-B"]["verdict"] == "NOT CHECKED"


def test_t5_no_wandb_exit_code(inputs, tmp_path):
    root, _ = inputs
    env = dict(os.environ, WANDB_MODE="disabled")  # in case the script touched W&B after all
    res = subprocess.run([sys.executable, str(SCRIPT), "--in-dir", str(root), "--j1-job", str(J1), "--j2-job", str(J2),
                          "--commit", COMMIT, "--out", str(tmp_path / "v.json"), "--no-wandb"],
                         capture_output=True, text=True, env=env, cwd=tmp_path)
    assert res.returncode == 2, res.stdout[-3000:] + res.stderr[-3000:]
    assert res.stdout.splitlines()[-2].startswith("P1: INCOMPLETE (not checked: 1-B run 1 adamw r1: 4, ")


# ----------------------------------------------------------------------------- T6: evaluation steps

def test_t6_expected_eval_steps(P, monkeypatch):
    assert P.expected_eval_steps() == POINTS
    assert sorted(u for u in P.T.token_points(669_220_864, 16 * 1024, 2000) if u <= 100) == list(POINTS)
    monkeypatch.setattr(P, "EVAL_STEPS_README", (21, 41, 62))  # a script constant that disagrees -> no verdict
    with pytest.raises(P.ScriptError):
        P.expected_eval_steps()
