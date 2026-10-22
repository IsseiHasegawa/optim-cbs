"""Tests for spec 3-9 (specs/exp01/3-9_p3c7_gpu_check.md sec. 6, T1, with sec. 9): experiments/exp01_pilot/p3c7_runs.py
gives the P3-C7 runs, their train.py commands, the expected file lists and the budget rules.

CPU only. The values of spec 3-9 sec. 2 are compared with train.py imported here; the LR strings with the P3 centres of
p4_check.py and the F18 formula; est, cap and --time with values computed here from the cost model of spec 3-9 sec. 2
and written out from the implementation plan; the run list with a table written from the README section; the budget
on both sacct forms. git is replaced by a stand-in where the P5 verdict is read.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
METHODS = ("adamw", "soap", "muon", "klsoap")
F14 = dict(adamw=1.075e6, soap=0.709e6, muon=0.891e6, klsoap=0.685e6)  # README 501-504, B = 64
# README "Jobs and runs", written out: per tag (--save-every, --diag-every, --max-steps, resume source).
README_TAGS = {"J0": (0, 5, 40, None), "R0": (0, 5, None, None), "R1": (25, 5, None, None), "R2": (0, 0, None, None),
               "R3": (25, 5, None, "R1 same job"), "R4": (25, 5, None, "R1 job 1"), "R5": (0, 5, None, None)}
README_JOBS = {0: [(1, "adamw", "J0"), (2, "soap", "J0"), (3, "muon", "J0"), (4, "klsoap", "J0")],
               1: [(4 * i + j + 1, m, t) for i, m in enumerate(METHODS) for j, t in enumerate(("R0", "R1", "R2", "R3"))],
               2: [(2 * i + j + 1, m, t) for i, m in enumerate(METHODS) for j, t in enumerate(("R4", "R5"))]}
# The implementation plan, sec. (3): est / cap per run (GPU-h) and --time per job (job 0 with the 10 min of sec. 9 Q9 (b)).
PLAN_EST_CAP = {
    0: ["0.16/0.24", "0.03/0.04", "0.03/0.04", "0.03/0.04"],
    1: ["0.20/0.30", "0.07/0.11", "0.07/0.10", "0.02/0.03", "0.10/0.14", "0.10/0.15", "0.10/0.14", "0.03/0.04",
        "0.08/0.12", "0.08/0.12", "0.08/0.12", "0.03/0.04", "0.10/0.14", "0.10/0.15", "0.10/0.14", "0.03/0.04"],
    2: ["0.16/0.24", "0.07/0.10", "0.03/0.04", "0.10/0.14", "0.03/0.04", "0.08/0.12", "0.03/0.04", "0.10/0.14"]}
PLAN_TIME = {0: "00:47:00", 1: "02:18:00", 2: "01:17:00"}
PLAN_SU = {0: "0.45", 1: "2.59", 2: "1.25"}  # 7x, jobs 1 and 2 with the 300 s comparison
RID = "exp01-pilot-P3C7_{m}_B64_ot0.04_s101_j{j}_{t}"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def R():
    return load_module(JOBS_DIR / "p3c7_runs.py", "p3c7_runs")


@pytest.fixture(scope="module")
def T():
    sys.path.insert(0, str(REPO / "scripts"))
    import train
    return train


def hand_seconds(m, tag, first_run):
    """Spec 3-9 sec. 2: startup (511.1 s cold, 28.1 s warm) + 7 x updates x 65,536 / tokens/s + 0.32 s per point
    evaluation + 1.20 s final_subset + 27.1 s final evaluation + 0.82 s per save."""
    steps, points, subset, saves = {"J0": (40, 1, 1, 1), "R0": (408, 20, 0, 1), "R1": (408, 20, 0, 17),
                                    "R2": (408, 20, 0, 1), "R3": (33, 2, 0, 2), "R4": (33, 2, 0, 2),
                                    "R5": (408, 20, 0, 1)}[tag]
    return (511.1 if first_run else 28.1) + 7 * steps * 65536 / F14[m] + points * 0.32 + subset * 1.20 + 27.1 + \
        saves * 0.82


def ceil2(x):
    return math.ceil(round(x * 100, 6)) / 100


def hand_job_su(job):
    return 2 * (sum(hand_seconds(m, t, n == 1) for n, m, t in README_JOBS[job]) + (300 if job else 0)) / 3600


# ----------------------------------------------------------------------------- sec. 2 against train.py

def test_t1_values_equal_train_py(R, T):
    model = T.GPT(50257, 384, 8, 6, 1024, 1024)
    P = sum(p.numel() for p in model.parameters())
    assert P == R.P == 33_460_992
    S, K = T.horizon_steps(P, 64, 1024, 0.04, 0.10)
    assert (S, K) == (R.S, R.K) == (408, 41)
    mult = {u: T.lr_multiplier(u, 20, S, K, 0.0) for u in range(1, S + 1)}
    assert mult[1] == 0.05 and all(mult[u] == 1.0 for u in range(20, 368)) and mult[408] == 0.0
    assert mult[368] == 0.975609756097561
    assert [u for u in range(21, S + 1) if mult[u] < 1.0] == list(range(R.DECAY[0], R.DECAY[1] + 1))
    assert S * 64 * 1024 == 26_738_688
    # SOAP and KL-SOAP skip update 1 and refresh when their state step u - 1 is a multiple of 10 (F10).
    assert T.SKIPPED_UPDATES == dict(soap=(1,), klsoap=(1,))
    assert tuple(u for u in range(368, 409) if (u - 1) % 10 == 0) == R.REFRESHES == (371, 381, 391, 401)
    points = T.token_points(S * 64 * 1024, 64 * 1024)
    assert len(points) == 200 and S - len(points) == 208
    saves = list(range(25, S, 25))  # train.py 1160-1161
    assert tuple(saves) == R.SAVES and len(saves) == 16
    assert tuple(u for u in saves if u not in points) == R.SAVES_OFF_POINTS == (50, 75, 150, 175, 250, 275, 350, 375)
    assert [u for u in saves if u >= 368] == [375, 400] and 400 in points and not {375, 400} & set(R.REFRESHES)
    assert tuple(T.token_point_steps(S * 64 * 1024, 64 * 1024, 20)) == R.EVAL_POINTS
    assert [u for u in R.EVAL_POINTS if u > 375] == [388, 408]
    # R3 and R4 (376-408): the moment points are the same with --save-every 25 and without it (sec. 9 Q2).
    with_saves = ({u for u in points if u > 375} | {u for u in saves if u > 375} | {408})
    assert with_saves == {u for u in points if u > 375} | {408}


def test_t1_lr_strings(R):
    P4 = load_module(JOBS_DIR / "p4_check.py", "p4_check_for_p3c7")
    for m in METHODS:
        lr = f"{float(P4.CENTRE[(m, 16)]) ** 0.5 * float(P4.CENTRE[(m, 256)]) ** 0.5:.6g}"  # F18, as upper_lr
        assert R.LR[m] == lr
    assert R.LR == dict(adamw="0.001", soap="0.00173205", muon="0.0109545", klsoap="0.00173205")


def test_t1_shared_constants_equal_p5_runs(R):
    R5 = load_module(JOBS_DIR / "p5_runs.py", "p5_runs_for_p3c7")
    assert (R.USE_P1_P3, R.RESERVE_SU, R.PILOT_LIMIT, R.SU_PER_GPU_HOUR, R.SACCT_START, R.TAU) == (
        R5.USE_P1_P3, R5.RESERVE_SU, R5.PILOT_LIMIT, R5.SU_PER_GPU_HOUR, R5.SACCT_START, R5.TAU)


# ----------------------------------------------------------------------------- run list, est, cap, --time

def test_t1_run_list(R):
    for job, rows in README_JOBS.items():
        assert [(r["n"], r["method"], r["tag"]) for r in R.runs_of(job)] == rows
    for tag, (save_every, diag, max_steps, resume) in README_TAGS.items():
        _, s, d, ms, src = R.TAGS[tag]
        assert (s, d, ms) == (save_every, diag, max_steps)
        assert (src is None) == (resume is None)
    assert R.TAGS["R3"][4] == ("R1", "this job") and R.TAGS["R4"][4] == ("R1", "job 1")
    assert [R.updates(t) for t in ("J0", "R0", "R3", "R4")] == [(1, 40), (1, 408), (376, 408), (376, 408)]
    assert R.saves("R1") == R.SAVES and R.saves("R3") == R.saves("R4") == (400,) and R.saves("J0") == ()
    with pytest.raises(R.RunsError):
        R.runs_of(3)


@pytest.mark.parametrize("job", [0, 1, 2])
def test_t1_est_cap_time(R, job):
    got = [f"{e}/{c}" for e, c in map(R.est_cap, R.runs_of(job))]
    assert got == PLAN_EST_CAP[job]
    for (n, m, t), r in zip(README_JOBS[job], R.runs_of(job)):
        x = hand_seconds(m, t, n == 1) / 3600
        assert R.run_seconds(r) / 3600 == pytest.approx(x, abs=1e-12)
        assert R.est_cap(r) == (f"{ceil2(x):.2f}", f"{ceil2(1.5 * x):.2f}")
    caps = sum(float(c.split("/")[1]) for c in PLAN_EST_CAP[job])
    minutes = math.ceil(round(caps * 60 + 10 + 15, 9))
    assert R.time_text(job) == f"{minutes // 60:02d}:{minutes % 60:02d}:00" == PLAN_TIME[job]
    assert f"{2 * R.job_seconds(job) / 3600:.2f}" == f"{hand_job_su(job):.2f}" == PLAN_SU[job]
    assert f"# time {PLAN_TIME[job]}" in R.rows_text(job)


def test_t1_storage(R):
    one = (401.6 + 745.7 + 345.0 + 745.9) / 1000  # README 510-513: one final.pt per method
    assert R.storage_gb(0) == pytest.approx(one)
    assert R.storage_gb(1) == pytest.approx((16 + 4 + 1) * one)  # R1's 16 saves, 4 final.pt, R3's save at 400
    assert R.storage_gb(2) == pytest.approx(3 * one)  # R4's save at 400 and final.pt, R5's final.pt
    assert round(sum(R.storage_gb(j) for j in (0, 1, 2))) == 56


# ----------------------------------------------------------------------------- commands and files

ADAMW_R3 = ["/P/envs/soap/bin/python", "scripts/train.py", "--optimizer", "adamw", "--lr", "0.001", "--global-batch",
            "64", "--micro-batch", "32", "--cap-gpu-hours", "0.03", "--est-gpu-hours", "0.02", "--run-tag", "R3",
            "--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development", "--wandb-group",
            "exp01-pilot-P3C7", "--data-dir", "/P/data/fineweb_edu_gpt2_7B", "--ckpt-dir", "/P/exp01/P3C7/ckpt",
            "--horizon-ot", "0.04", "--warmup-steps", "20", "--decay-frac", "0.10", "--final-lr-frac", "0",
            "--eval-divisions", "20", "--eval-seqs", "256", "--eval-precision", "bf16", "--no-eval-compile",
            "--precision", "bf16", "--compile", "--deterministic", "--clip-norm", "19.785115694999902", "--save-final",
            "--save-every", "25", "--diag-every", "5", "--resume",
            "/P/exp01/P3C7/ckpt/exp01-pilot-P3C7_adamw_B64_ot0.04_s101_j4242_R1/step_0000375.pt"]


def test_t1_train_argv(R):
    assert R.train_argv(R.run_of(1, 4), "4242", None, "/P") == ADAMW_R3
    r4 = R.train_argv(R.run_of(2, 7), "4243", "4242", "/P")
    assert r4[r4.index("--run-tag") + 1] == "R4" and r4[r4.index("--optimizer") + 1] == "klsoap"
    assert r4[-2:] == ["--resume", "/P/exp01/P3C7/ckpt/exp01-pilot-P3C7_klsoap_B64_ot0.04_s101_j4242_R1/step_0000375.pt"]
    j0 = R.train_argv(R.run_of(0, 2), "4241", None, "/P")
    assert j0[-2:] == ["--max-steps", "40"] and "--resume" not in j0 and j0[j0.index("--lr") + 1] == "0.00173205"
    assert R.compare_argv(2, "4243", "4242", "/P") == ["/P/envs/soap/bin/python",
                                                       "experiments/exp01_pilot/p3c7_compare.py", "2", "4243", "4242"]
    assert R.compare_argv(1, "4242", None, "/P")[2:] == ["1", "4242"]


def test_t1_commands_pass_train_py(R, T, monkeypatch):
    """The commands parse with train.py: run_id with the job id, the saved arguments of sec. 9 Q7, the schedule rules,
    and R3 and R4 against R1 pass train.py's resume check (only RESUME_MAY_DIFFER arguments differ)."""
    monkeypatch.setenv("PROJECT", "/P")
    parsed = {}
    for job, jid, j1 in ((0, "4241", None), (1, "4242", None), (2, "4243", "4242")):
        monkeypatch.setenv("SLURM_JOB_ID", jid)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        for r in R.runs_of(job):
            args = T.parse_args(R.train_argv(r, jid, j1, "/P")[2:])
            assert args.run_id == R.run_id(r, jid) == RID.format(m=r["method"], j=jid, t=r["tag"])
            want = R.saved_args(r, jid, j1, "/P")
            assert {k: getattr(args, k) for k in want} == want
            assert args.ledger_dir == "/P/ledger/runs" and args.compile is True and args.deterministic
            first, last = R.updates(r["tag"])
            args.max_steps = args.max_steps or R.S  # as train.py does before saving
            T.check_schedule(args, R.S, R.K)
            parsed[(job, r["method"], r["tag"])] = vars(args)
    for m in METHODS:
        r1 = parsed[(1, m, "R1")]
        for job, tag in ((1, "R3"), (2, "R4")):
            assert T.resume_mismatches(r1, parsed[(job, m, tag)]) == []
        assert T.resume_mismatches(parsed[(1, m, "R0")], parsed[(1, m, "R2")]) == [
            "diag_every (checkpoint 5, now 0)"]


def test_t1_files(R):
    f1 = R.files(1, "4242")
    rels = [rel for rel, _ in f1]
    assert rels[:3] == ["sacct.txt", "slurm/exp01-P3C7-j1-4242.out", "compare_4242.json"]
    assert len(rels) == 3 + 16 * 3 and len(set(rels)) == len(rels)
    rid = RID.format(m="soap", j="4242", t="R2")
    assert {f"ledger/{rid}.json", f"ckpt/{rid}/eval_curve.jsonl", f"ckpt/{rid}/grad_norms.npy"} <= set(rels)
    assert dict(f1)[f"ledger/{rid}.json"] == f"/ocean/projects/cis260285p/ihasegaw/ledger/runs/{rid}.json"
    assert dict(f1)["compare_4242.json"] == "/ocean/projects/cis260285p/ihasegaw/exp01/P3C7/compare_4242.json"
    f2 = [rel for rel, _ in R.files(2, "4243")]
    assert len(f2) == 3 + 8 * 3 and all("_j4243_R4" in x or "_j4243_R5" in x for x in f2[3:])
    f0 = [rel for rel, _ in R.files(0, "4241")]
    assert len(f0) == 2 + 4 * 3 and not any(x.startswith("compare") for x in f0)
    with pytest.raises(R.RunsError):
        R.files(1, "x")


def test_t1_cli(R, capsys, monkeypatch):
    monkeypatch.setenv("PROJECT", "/P")
    assert R.main(["argv", "1", "4", "4242"]) == 0
    assert capsys.readouterr().out.splitlines() == ADAMW_R3
    assert R.main(["runs", "2", "4243", "4242"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split("\t") == ["1", "R4", "adamw", ADAMW_R3[-1].replace("j4242_R1", "j4242_R1")]
    assert lines[1].split("\t") == ["2", "R5", "adamw", "-"]
    assert R.main(["runs", "2", "4243"]) == 1 and R.main(["argv", "1", "4", "4242", "4241"]) == 1
    assert R.main(["argv", "1", "17", "4242"]) == 1 and R.main(["rows", "3"]) == 1
    assert R.main(["runs", "2", "<jobid>", "<job1id>"]) == 0
    assert "j<job1id>_R1" in capsys.readouterr().out


# ----------------------------------------------------------------------------- P5 verdict (sec. 9 Q8)

def write_verdict(repo, **kw):
    path = repo / "experiments" / "exp01_pilot" / "results" / "p5_verdict.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(script="experiments/exp01_pilot/p5_check.py", stage=2, commit="c" * 40,
               values=dict(verdict="COMPLETE", line="P5: COMPLETE"))
    doc.update(kw.pop("top", {}))
    doc["values"].update(kw)
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("case, message", [
    ("ok", None), ("fail", None), ("missing", "is missing"), ("untracked", "not tracked"), ("changed", "differs from HEAD"),
    ("stage1", "stage 1"), ("decide", "verdict 'DECIDE'"), ("notjson", "not readable"), ("noline", "not readable")])
def test_t1_p5_verdict(R, tmp_path, monkeypatch, case, message):
    calls = []

    def fake_git(repo, *args):
        calls.append(args)
        if args[0] == "ls-files":
            return 1 if case == "untracked" else 0
        return 1 if case == "changed" else 0

    monkeypatch.setattr(R, "git", fake_git)
    if case != "missing":
        path = write_verdict(tmp_path, **({"verdict": "FAIL", "line": "P5: FAIL"} if case == "fail" else
                                          {"verdict": "DECIDE"} if case == "decide" else {}),
                             **({"top": {"stage": 1}} if case == "stage1" else {}))
        if case == "notjson":
            path.write_text("{")
        if case == "noline":
            doc = json.loads(path.read_text())
            del doc["values"]["line"]
            path.write_text(json.dumps(doc))
    if message is None:
        v = R.p5_verdict(tmp_path)
        assert v == dict(verdict="FAIL" if case == "fail" else "COMPLETE", line="P5: FAIL" if case == "fail" else
                         "P5: COMPLETE", commit="c" * 40)
        assert calls == [("ls-files", "--error-unmatch", "experiments/exp01_pilot/results/p5_verdict.json"),
                         ("diff", "--quiet", "HEAD", "--", "experiments/exp01_pilot/results/p5_verdict.json")]
    else:
        with pytest.raises(R.RunsError, match=message):
            R.p5_verdict(tmp_path)


# ----------------------------------------------------------------------------- sacct, job 1, budget

def sacct_n(*rows):
    return "\n".join(f"{50000000 + i}|{name}|{state}|{elapsed}" for i, (name, state, elapsed) in enumerate(rows))


def sacct_header(*rows):
    return "JobID|JobName|State|ExitCode|Elapsed|NodeList\n" + "\n".join(
        f"{50000000 + i}|{name}|{state}|0:0|{elapsed}|v001" for i, (name, state, elapsed) in enumerate(rows))


def clock(hours):
    s = round(hours * 3600)
    return f"{s // 86400}-{s % 86400 // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


@pytest.mark.parametrize("form", [sacct_n, sacct_header])
def test_t1_budget_counts_p4_p5_p3c7_rows_only(R, form):
    rows = [("exp01-P4-jeval", "COMPLETED", "01:00:00"), ("exp01-P5-adamw-B256", "COMPLETED", "02:00:00"),
            ("exp01-P3C7-j0", "COMPLETED", "00:30:00"), ("exp01-P3-r1-adamw-b16", "COMPLETED", "10:00:00"),
            ("exp01-P3-r2-soap", "CANCELLED by 1", "05:00:00"), ("interactive", "COMPLETED", "03:00:00")]
    res = R.budget(1, R.parse_sacct(form(*rows)), p5_ended=True)
    assert res["use"]["sacct_rows"] == 3 and res["use"]["sacct_gpu_hours"] == pytest.approx(3.5)
    assert res["use"]["total"] == pytest.approx(60.43 + 7.0)
    assert res["expected"] == pytest.approx({1: hand_job_su(1), 2: hand_job_su(2)})
    assert res["reserve"]["su"] == 0.0 and res["passes"] and not res["job2_out_of_plan"]


def test_t1_reserve(R):
    base = [("exp01-P4-jeval", "COMPLETED", "01:00:00")]
    assert R.budget(0, R.parse_sacct(sacct_n(*base)), p5_ended=False)["reserve"]["su"] == 3.9
    rerun = base + [("exp01-P5-re-soap-B256", "COMPLETED", "02:00:00")]
    assert R.budget(0, R.parse_sacct(sacct_n(*rerun)), p5_ended=False)["reserve"] == dict(su=0.0,
                                                                                         rerun_in_sacct=True,
                                                                                         p5_ended=False)
    assert R.budget(0, R.parse_sacct(sacct_n(*base)), p5_ended=True)["reserve"]["su"] == 0.0


def test_t1_budget_without_job2(R):
    """Sec. 9 Q6 (a): job 0 or 1 that fits only without job 2 is submitted, job 2 out of plan; job 1 that does not
    fit is refused (the user decides); job 2 that does not fit is refused."""
    e0, e1, e2 = hand_job_su(0), hand_job_su(1), hand_job_su(2)
    # job 0: use + e0 + e1 = 124.5 (fits), + e2 does not.
    use = 124.5 - e0 - e1
    rows = [("exp01-P5-adamw-B256", "COMPLETED", clock((use - 60.43) / 2))]
    res = R.budget(0, R.parse_sacct(sacct_n(*rows)), p5_ended=True)
    assert res["passes"] and res["job2_out_of_plan"]
    assert res["total_without_job2"] == pytest.approx(124.5, abs=1e-3)
    assert res["total_with_job2"] == pytest.approx(124.5 + e2, abs=1e-3)
    lines, passes = R.plan(0, R.parse_sacct(sacct_n(*rows)), True)
    assert passes and "job 2: out of plan (budget; spec 3-9 sec. 8 Q1 (a), sec. 9 Q6 (a))" in lines
    assert f"pilot rule with job 2: {124.5 + e2:.2f} <= 125.00 SU: FAIL" in lines
    assert "pilot rule without job 2: 124.50 <= 125.00 SU: PASS" in lines and "budget: PASS" in lines
    assert lines[-1] == "submit exp01-P3C7-j0 00:47:00 0"
    # job 1 does not fit even without job 2.
    rows = [("exp01-P5-adamw-B256", "COMPLETED", clock((125.5 - e1 - 60.43) / 2))]
    lines, passes = R.plan(1, R.parse_sacct(sacct_n(*rows)), True)
    assert not passes and "budget: REFUSED (job 1 does not fit: stop, the user decides; protocol sec. 13.3)" in lines
    # job 2 does not fit.
    rows = [("exp01-P5-adamw-B256", "COMPLETED", clock((125.2 - e2 - 60.43) / 2))]
    lines, passes = R.plan(2, R.parse_sacct(sacct_n(*rows)), True)
    assert not passes and "budget: REFUSED" in lines and not any("without job 2" in x for x in lines)


def test_t1_plan_lines(R):
    lines, passes = R.plan(2, R.parse_sacct(sacct_n(("exp01-P4-jeval", "COMPLETED", "01:00:00"))), False)
    assert passes
    assert lines[1] == "use: 60.43 (P1-P3) + 2 x 1.0000 GPU-h (1 sacct rows exp01-P4-, exp01-P5-, exp01-P3C7-) = 62.43 SU"
    assert lines[2] == "expected use of job 2 (7x): 1.25 SU (this job)" and "reserve: 3.90 SU" in lines
    assert any(x.startswith("caps of the job being submitted: 0.86 GPU-h = 1.72 SU (budget layer 1") for x in lines)
    assert any(x.startswith("storage: ~6.7 GB of checkpoints on Ocean for this job (~56 GB for the three jobs)")
               for x in lines)
    assert lines[-1] == "submit exp01-P3C7-j2 01:17:00 2"


@pytest.mark.parametrize("rows, given, want", [
    ([("exp01-P3C7-j1", "COMPLETED", "02:00:00")], None, "50000000"),
    ([("exp01-P3C7-j1", "FAILED", "02:00:00"), ("exp01-P3C7-j0", "COMPLETED", "00:30:00")], None, "50000000"),
    ([("exp01-P3C7-j1", "TIMEOUT", "02:18:00")], None, "50000000"),
    ([("exp01-P3C7-j0", "COMPLETED", "00:30:00")], None, None),
    ([("exp01-P3C7-j1", "CANCELLED by 1", "00:01:00"), ("exp01-P3C7-j1", "COMPLETED", "02:00:00")], "50000001",
     "50000001"),
    ([("exp01-P3C7-j1", "CANCELLED by 1", "00:01:00"), ("exp01-P3C7-j1", "COMPLETED", "02:00:00")], None,
     "give job 1's id"),
    ([("exp01-P3C7-j1", "RUNNING", "00:10:00")], None, "has not ended"),
    ([("exp01-P3C7-j1", "PENDING", "00:00:00")], "50000000", "has not ended"),
    ([("exp01-P3C7-j1", "COMPLETED", "02:00:00"), ("exp01-P3C7-j0", "COMPLETED", "00:30:00")], "50000001",
     "is not an exp01-P3C7-j1 row"),
    ([("exp01-P3C7-j1", "WEIRD", "02:00:00")], None, "neither an end state")])
def test_t1_job1_id(R, rows, given, want):
    sacct = R.parse_sacct(sacct_n(*rows))
    if want is None or want.isdigit():
        assert R.job1_id(sacct, given) == want
    else:
        with pytest.raises(R.RunsError, match=want):
            R.job1_id(sacct, given)


def test_t1_parse_sacct_errors(R):
    with pytest.raises(R.RunsError):
        R.parse_sacct("1|exp01-P4-x|COMPLETED")
    with pytest.raises(R.RunsError):
        R.parse_sacct("1|exp01-P4-x|COMPLETED|ab:cd")
    assert R.parse_sacct("") == []
