"""Tests for spec 5-1 (specs/exp01/5-1_p5_jobs_and_check.md sec. 6, T4-T6, with sec. 10): experiments/exp01_pilot/
p5_check.py applies README "P5: setup" to synthetic inputs that imitate the projected cases (README 1325-1329).

CPU only, no network, no W&B, no Slurm. The world is synthetic: 8x curves L(u) = 3 + 4.5 exp(-6 u / S) + a shift per
method + an offset per B at train.py's token points, step-1 rows from the same curves plus a known offset per setting,
ledgers, job logs (with the cmd lines of p5_train.sbatch), sacct.txt, the 12 1x B = 256 curves and a p4_stage1.json
with the committed values and their SHA-256. The repository root holds the committed p2_verdict.json (read only). The
"committed" check and the code check are replaced by stand-ins (the real ones run git), and so are the figures except
in their own test.
"""
import importlib.util
import json
import math
import re
import shlex
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
SCRIPT = JOBS_DIR / "p5_check.py"
COMMIT, ANALYSIS = "4" * 40, "a" * 40
METHODS = ("adamw", "soap", "muon", "klsoap")
SETTINGS = ("256 bf16", "256 fp32", "1024 bf16", "1024 fp32", "2048 bf16", "2048 fp32", "all bf16", "all fp32")
# Spec 5-1 sec. 1, written out: S, K, S - K, N, last allowed update.
TABLE = {256: (20_423, 2_042, 18_381, 1_022, 12_512), 512: (10_211, 1_021, 9_190, 511, 6_256),
         1024: (5_106, 511, 4_595, 256, 3_128), 2048: (2_553, 255, 2_298, 128, 1_564),
         4096: (1_276, 128, 1_148, 64, 781)}
TAU = 19.785115694999902
SHIFT = dict(adamw=0.0, soap=0.01, muon=0.02, klsoap=0.03)
OFFSET = {s: (0.0 if s in ("all bf16", "all fp32") else 0.0005 * (i + 1)) for i, s in enumerate(SETTINGS)}
FIRST_JOBS = {(m, b): str(51000001 + i) for i, (m, b) in enumerate((m, b) for m in METHODS for b in (256, 4096))}
U8_JOBS = {m: str(51000011 + i) for i, m in enumerate(METHODS)}
RE_JOB, RE_JOB2, S1_JOB = "51000021", "51000022", "51000031"
PY = "/ocean/projects/x/envs/soap/bin/python"
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
          "--wandb-group", "exp01-pilot-P5", "--data-dir", "/ocean/projects/x/data/fineweb_edu_gpt2_7B",
          "--horizon-ot", "8", "--eval-divisions", "200", "--warmup-steps", "20", "--decay-frac", "0.10",
          "--final-lr-frac", "0", "--save-final"]
P4_ROWS = [("49531803", "exp01-P4-jeval", "01:25:22"), ("49535830", "exp01-P4-reeval4096", "00:14:38")]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return load_module(SCRIPT, "p5_check")


@pytest.fixture(autouse=True)
def stand_ins(P, monkeypatch):
    real = dict(make_figures=P.make_figures, committed=P.committed, code_check=P.P3.code_check)
    monkeypatch.setattr(P, "committed", lambda repo, path: True)
    monkeypatch.setattr(P.P3, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(P, "make_figures", lambda *a: {})
    return real


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + "\n")


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


class World:
    """Synthetic P5 outputs (--in-dir), 1x curves (--p3-dir) and a repository root (--repo)."""

    def __init__(self, P, root, extra=None, U=1024):
        self.P, self.R, self.T, self.root = P, P.R, P.T, root
        self.repo, self.in_dir, self.p3_dir = root / "repo", root / "p5", root / "p3"
        self.results = self.repo / "experiments" / "exp01_pilot" / "results"
        self.results.mkdir(parents=True)
        shutil.copy(JOBS_DIR / "results" / "p2_verdict.json", self.results)
        self.decisions = self.repo / "experiments" / "exp01_pilot" / "p5_user_decisions.tsv"
        self.p4_verdict_path = self.results / "p4_verdict.json"
        self.extra = {256: 0.0, 4096: 1.5, 512: 0.0, 1024: 0.0, 2048: 0.0}
        self.extra.update(extra or {})
        self.bumps = {}
        self.sacct = ["JobID|JobName|State|ExitCode|Elapsed|NodeList"] + [
            f"{j}|{n}|COMPLETED|0:0|{e}|w001" for j, n, e in P4_ROWS]
        self.write_p3()
        self.src = self.R.Runs(self.results / "p2_verdict.json", self.results / "p4_stage1.json")
        self.p4_verdict("COMPLETE", U)
        self.write_sacct()

    def write_p3(self):
        sha = {}
        for i, m in enumerate(METHODS):
            for tag in ("lr1", "lr1_r2", "lr1_c"):
                rid = f"exp01-pilot-P3-r1_{m}_B256_ot1_s101_j{49492400 + i}_{tag}"
                pts = self.T.token_points(2553 * 256 * 1024, 256 * 1024)
                path = self.p3_dir / "ckpt" / rid / "eval_curve.jsonl"
                write_jsonl(path, [{"kind": "point", "step": u, "tokens": u * 256 * 1024, "k_first": ks[0],
                                    "val/loss": 3.1 + 4.4 * math.exp(-6 * u * 8 / 20423) + SHIFT[m]}
                                   for u, ks in sorted(pts.items())])
                sha[f"ckpt/{rid}/eval_curve.jsonl"] = self.P.PC.sha256_file(path)
                sha[f"ledger/{rid}.json"] = "0" * 64
        data = json.loads((JOBS_DIR / "results" / "p4_stage1.json").read_text())
        write_json(self.results / "p4_stage1.json", dict(values=data["values"], inputs=dict(p3_sha256=sha)))

    def p4_verdict(self, verdict, U):
        if verdict is None:
            self.p4_verdict_path.unlink(missing_ok=True)
        else:
            write_json(self.p4_verdict_path, dict(values=dict(verdict=verdict, upper_end=U)))

    def write_sacct(self):
        (self.in_dir).mkdir(parents=True, exist_ok=True)
        (self.in_dir / "sacct.txt").write_text("\n".join(self.sacct) + "\n")

    def normal(self, m, b, u):
        return 3.0 + 4.5 * math.exp(-6 * u / TABLE[b][0]) + SHIFT[m] + self.extra[b]

    def row(self, m, b):
        return dict(zip(self.R.COLUMNS, self.src.row(m, b)["row"]))

    def cmd_line(self, m, b, tag, row=None):
        row = row or self.row(m, b)
        argv = [PY, "scripts/train.py", "--optimizer", m, "--lr", row["lr"], "--global-batch", str(b), "--micro-batch",
                "32", "--cap-gpu-hours", row["cap_gpu_h"], "--est-gpu-hours", row["est_gpu_h"], "--run-tag", tag,
                *COMMON, "--clip-norm", row["clip_norm"], "--save-every", row["save_every"], "--eval-seqs", "11791",
                "--eval-precision", "bf16", "--eval-compile"]
        return f"cmd 1 {tag} {shlex.join(argv)}"

    def step1_rows(self, m, rid, base=None, bump=0.0):
        N = TABLE[256][3]
        base = base or (lambda u: self.normal(m, 256, u) + bump)
        out = []
        for k in (3, 5, 10):
            for s in SETTINGS:
                size, prec = s.split()
                out.append(dict(run_id=rid, step=k * N, size=size, eval_seqs=11791 if size == "all" else int(size),
                                precision=prec, compile=False, tf32=prec == "bf16", ckpt_index=k,
                                loss=base(k * N) + OFFSET[s] + self.bumps.get((m, k, s), 0.0)))
        return out

    def job(self, job, name, lines, elapsed="01:50:00", commit=COMMIT, state="COMPLETED"):
        """The job log (with a commit line unless commit is None) and its sacct row (replaced if the job has one)."""
        log = self.in_dir / "slurm" / f"{name}-{job}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        head = [f"job {job} on w001, commit {commit}"] if commit else []
        log.write_text("\n".join([*head, *lines]) + "\n")
        self.sacct = [x for x in self.sacct if not x.startswith(f"{job}|")] + [
            f"{job}|{name}|{state}|0:0|{elapsed}|w001"]
        self.write_sacct()

    def run(self, m, b, job, kind, status="complete", curve=None, step1="full", rerun=False, end=None, commit=COMMIT,
            norms_at=None, state="COMPLETED"):
        """One training job: ledger, curve, gradient norms, step-1 rows (B = 256) and job log. status: complete,
        diverged, stopped_cap, failed, running (the ledger train.py writes at its start, a partial curve, no run line;
        a job copied while it runs) or none (the job stopped before the run, no commit line). commit: of the ledger
        and the job log (None: no commit line); norms_at: {update index: norm}."""
        row = self.row(m, b)
        tag = row["tag"] + ("_rerun" if rerun else "")
        rid = self.R.run_id(m, b, job, tag)
        S = TABLE[b][0]
        loss = curve or (lambda u: self.normal(m, b, u))
        lines = []
        if status != "none":
            end = S if status == "complete" else (end or S // 3)
            pts = self.T.token_points(S * b * 1024, b * 1024)
            write_jsonl(self.in_dir / "ckpt" / rid / "eval_curve.jsonl",
                        [{"kind": "point", "step": u, "tokens": u * b * 1024, "k_first": ks[0], "k_last": ks[-1],
                          "val/loss": loss(u), "eval_seqs": 11791, "eval_precision": "bf16", "eval_seconds": 1.0}
                         for u, ks in sorted(pts.items()) if u <= end])
            norms = np.full(end, 1.5, dtype=np.float32)
            norms[:20] = 25.0
            norms[100::997] = 30.0
            for i, x in (norms_at or {}).items():
                norms[i] = x
            np.save(self.in_dir / "ckpt" / rid / "grad_norms.npy", norms)
            rec = {k: f"value of {k}" for k in self.T.REQUIRED_AT_START}
            rec.update(run_id=rid, protocol_revision=commit or COMMIT, method=m, global_sequences=b, slurm_job_id=job,
                       status=status, horizon_steps=S, grad_norms_first_step=1, nonfinite_fields=[], clip_norm=TAU,
                       clipping=True, clip_count=int((norms > TAU).sum()), clip_rate=0.0,
                       estimated_gpu_hours=float(row["est_gpu_h"]), hard_gpu_hour_cap=float(row["cap_gpu_h"]),
                       klsoap_clamp_fraction_mean=0.25 if m == "klsoap" else None,
                       failure_reason=None if status == "complete" else f"{status} at step {end}",
                       final_val_loss_full_fp32=loss(S) - 0.01 if status == "complete" else None,
                       throughput=dict(steps_done=end, first_train_loss=10.9, final_train_loss=loss(end),
                                       peak_vram_reserved_gb=30.0))
            if status == "running":  # train.py lines 1166-1209: no end fields yet
                for k in ("throughput", "clip_count", "clip_rate", "failure_reason", "final_val_loss_full_fp32"):
                    rec.pop(k)
            write_json(self.in_dir / "ledger" / f"{rid}.json", rec)
            lines.append(self.cmd_line(m, b, tag, row))
            if status != "running":
                lines.append(f"run 1 {tag} {m} exit {1 if status == 'failed' else 0}")
        if b == 256 and kind in ("first", "re") and status not in ("none", "running"):
            rows = self.step1_rows(m, rid)
            if step1 == "full":
                write_jsonl(self.in_dir / f"step1_{job}.jsonl", rows)
                lines += ["cmd step1 x", "step1 exit 0"]
            elif step1 == "partial":
                write_jsonl(self.in_dir / f"step1_{job}.jsonl", rows[:20])
                lines += ["cmd step1 x", "step1 exit 1"]
        self.job(job, self.R.job_name(kind, m, b), lines, commit=commit if status != "none" else None, state=state)
        return rid

    def first(self, status=None, curves=None, step1=None, commits=None, norms_at=None, commit=COMMIT):
        return {(m, b): self.run(m, b, FIRST_JOBS[(m, b)], "first", (status or {}).get((m, b), "complete"),
                                 (curves or {}).get((m, b)), (step1 or {}).get((m, b), "full"),
                                 commit=(commits or {}).get((m, b), commit), norms_at=(norms_at or {}).get((m, b)))
                for m in METHODS for b in (256, 4096)}

    def u8(self, U, status=None, curves=None):
        return {m: self.run(m, U, U8_JOBS[m], "u8x", (status or {}).get(m, "complete"), (curves or {}).get(m))
                for m in METHODS}

    def s1(self, m, rid, job=S1_JOB, rows=24, bump=0.0, commit=COMMIT, state="COMPLETED", log=True):
        """An s1 job: its rows (none if rows is 0), its log (none if log is False) and its sacct row."""
        if rows:
            write_jsonl(self.in_dir / f"step1_{job}.jsonl", self.step1_rows(m, rid, bump=bump)[:rows])
        if log:
            lines = ["cmd step1 x"] + (["step1 exit 0"] if state == "COMPLETED" else [])
            self.job(job, f"exp01-P5-s1-{m}", lines, "00:30:00", commit=commit, state=state)
        else:
            self.sacct.append(f"{job}|exp01-P5-s1-{m}|{state}|0:0|00:00:00|None assigned")
            self.write_sacct()

    def decide(self, **values):
        self.decisions.parent.mkdir(parents=True, exist_ok=True)
        self.decisions.write_text("key\tvalue\tdecided_at\tnote\n" + "".join(
            f"{k}\t{v}\t2026-10-23 10:00 EDT\ttest\n" for k, v in values.items()))

    def edit_log(self, job, name, edit):
        log = self.in_dir / "slurm" / f"{name}-{job}.out"
        log.write_text("\n".join(edit(log.read_text().splitlines())) + "\n")

    def edit_ledger(self, rid, **fields):
        path = self.in_dir / "ledger" / f"{rid}.json"
        rec = json.loads(path.read_text())
        for k, v in fields.items():
            if "." in k:
                a, b = k.split(".")
                rec[a][b] = v
            else:
                rec[k] = v
        write_json(path, rec)

    def primary(self):
        return max(self.normal(m, 256, 5 * 1022) for m in METHODS)


FIRST = list(FIRST_JOBS.values())


def never(w, m):
    """A B = 256 curve that stays 0.05 above the primary target (its step-1 rows keep the plain curve)."""
    return lambda u: max(w.normal(m, 256, u), w.primary() + 0.05)


def run_stage(P, w, tmp_path, capsys, stage, jobs, out=None, commit=ANALYSIS):
    """Runs a stage; returns (exit code, the values written (final name, else the decide name), last line)."""
    out_dir = out or (w.results if stage == 1 else tmp_path / f"out{stage}")
    code = P.main(["--stage", str(stage), "--jobs", *jobs, "--commit", commit, "--in-dir", str(w.in_dir),
                   "--p3-dir", str(w.p3_dir), "--repo", str(w.repo), "--out-dir", str(out_dir),
                   "--fig-dir", str(tmp_path / f"figs{stage}"), "--user-decisions", str(w.decisions),
                   "--p4-verdict", str(w.p4_verdict_path)])
    text = capsys.readouterr().out
    w.text = text  # the whole report
    name = {1: "p5_stage1.json", 2: "p5_verdict.json"}[stage]
    path = out_dir / name
    if not path.exists():
        path = out_dir / name.replace(".json", f"_decide_{commit[:7]}.json")
    values = json.loads(path.read_text())["values"] if path.exists() else None
    return code, values, text.strip().splitlines()[-1], path


def stage1(P, w, tmp_path, capsys, extra_jobs=(), commit=ANALYSIS, out=None):
    return run_stage(P, w, tmp_path, capsys, 1, FIRST + list(extra_jobs), out=out, commit=commit)


def rid_of(w, m, b, job=None, rerun=False):
    return w.R.run_id(m, b, job or FIRST_JOBS[(m, b)], w.row(m, b)["tag"] + ("_rerun" if rerun else ""))


# ----------------------------------------------------------------------------- T4: stage 1

def test_t4_due(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert code == 0 and path.name == "p5_stage1.json" and line == "P5 stage 1: U at 8x: due, U = 1024"
    assert v["step3"]["lowered"] is None and v["step3"]["depth"]["passes"] and v["step3"]["v1"]["passes"]
    assert v["step3"]["targets_used"]["0.25"] == pytest.approx(w.primary())
    assert v["step4"]["256"]["state"] == "pass" and v["step4"]["4096"]["state"] == "fail"
    assert [r["lr"] for r in v["u_at_8x"]["rows"]] == ["0.000547723", "0.003", "0.034641", "0.00173205"]
    assert v["u_at_8x"]["due"] and v["u_at_8x"]["budget"]["pilot"]["passes"]
    u_c = (1 + 0.4689655172413793) * 2298
    assert v["step3"]["u_c"] == pytest.approx(u_c) and v["step3"]["u_c_point"] == 3472


def test_t4_target_lowered(P, tmp_path, capsys):
    """Muon's curve lies 1.0 lower: it reaches the primary target before u_c; the target is lowered to l_min - 1e-4,
    l_min = Muon's loss at the last point before u_c (update 3,370); p = 0.15 is marked, p = 0.5 is not."""
    w = World(P, tmp_path)
    low = lambda u: w.normal("muon", 256, u) - 1.0
    w.first(curves={("muon", 256): low})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    s3 = v["step3"]
    assert s3["depth"]["early_reach"] == ["muon"] and s3["l_min"] == pytest.approx(low(3370))
    assert s3["lowered"] == pytest.approx(low(3370) - 1e-4) and s3["targets_used"]["0.25"] == s3["lowered"]
    assert s3["marked"] == {"0.15": True, "0.5": False} and s3["v3"]["passes"] and not s3["hold"]
    assert code == 0 and line == "P5 stage 1: U at 8x: due, U = 1024"


def test_t4_reference_run_that_never_reaches(P, tmp_path, capsys):
    """SOAP's curve stays above the primary target: it never reaches it. The depth condition holds (README 1085,
    sec. 8), the gate fails, and U at 8x is 'not run: predicted to fail'."""
    w = World(P, tmp_path)
    w.first(curves={("soap", 256): never(w, "soap")})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert v["step3"]["depth"]["passes"] and v["step3"]["lowered"] is None
    assert v["step4"]["256"]["methods"]["soap"]["state"] == "fail" and v["step4"]["256"]["state"] == "fail"
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: predicted to fail under the sec. 2.2 model"


@pytest.mark.parametrize("answer, label", [(None, None), ("yes", "not run: predicted to fail under the sec. 2.2 model"),
                                           ("no", "not run: user's decision")])
def test_t4_v3(P, tmp_path, capsys, answer, label):
    """Muon lowers the target to ~3.69; AdamW's curve stays at 3.75 after its checkpoint-10 step-1 value (3.25): V3
    fails. Without accept_v3: STOP (decide file); yes: the rule goes on (AdamW fails the gate); no: not determined."""
    w = World(P, tmp_path)
    flat = lambda u: max(w.normal("adamw", 256, u), 3.75)
    w.first(curves={("muon", 256): lambda u: w.normal("muon", 256, u) - 1.0, ("adamw", 256): flat})
    if answer:
        w.decide(accept_v3=answer)
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert not v["step3"]["v3"]["passes"] and v["step3"]["v3"]["lowest_to_end"]["adamw"] == pytest.approx(3.75)
    if answer is None:
        assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: STOP")
        assert "accept_v3" in line and v["step4"] is None
    else:
        assert code == 0 and line == f"P5 stage 1: U at 8x: {label}"
        if answer == "no":  # sec. 11 item 3: the target, the gate and every judgement using it
            assert v["target_status"] == "not determined (user's decision)"
            assert all(x == dict(B=int(b), state="not determined", label="not determined (user's decision)")
                       for b, x in v["step4"].items())
        else:
            assert v["target_status"] == "determined" and v["step4"]["256"]["state"] == "fail"


@pytest.mark.parametrize("answer", [None, "yes", "no"])
def test_t4_v1(P, tmp_path, capsys, answer):
    """Q1 (a): Muon's point at update 1,022 is below target(0.15): STOP until accept_v1."""
    w = World(P, tmp_path)
    dip = lambda u: w.normal("muon", 256, u) - (2.0 if u == 1022 else 0.0)
    w.first(curves={("muon", 256): dip})
    if answer:
        w.decide(accept_v1=answer)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert not v["step3"]["v1"]["passes"] and v["step3"]["v1"]["losses"]["muon"] == pytest.approx(dip(1022))
    expected = {None: (1, "P5 stage 1: STOP"), "yes": (0, "P5 stage 1: U at 8x: due, U = 1024"),
                "no": (0, "P5 stage 1: U at 8x: not run: user's decision")}[answer]
    assert code == expected[0] and line.startswith(expected[1])


@pytest.mark.parametrize("first_reach, passes", [(12459, True), (12561, False)])
def test_t4_time_margin(P, tmp_path, capsys, first_reach, passes):
    """Revision 1: the last point at or before 12,512 (update 12,459) at the target passes; the next point fails."""
    w = World(P, tmp_path)
    target = w.primary()
    late = lambda u: target + 1.0 if u < first_reach else target - 0.01
    w.first(curves={("klsoap", 256): late})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    r = v["step4"]["256"]["methods"]["klsoap"]
    assert r["state"] == ("pass" if passes else "fail") and code == 0
    assert line == ("P5 stage 1: U at 8x: due, U = 1024" if passes else
                    "P5 stage 1: U at 8x: not run: predicted to fail under the sec. 2.2 model")
    assert P.P4.reach([(12512, 1.0)], 2.0, end=12512)["reached"] and not P.P4.reach([(12513, 1.0)], 2.0,
                                                                                    end=12512)["reached"]


def test_t4_budget_stop(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.sacct.append("49543542|exp01-P4-upper-adamw|COMPLETED|0:0|08:00:00|w001")
    w.first()
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    b = v["u_at_8x"]["budget"]
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: budget" and not b["pilot"]["passes"]
    assert b["pilot"]["total"] == pytest.approx(b["use"]["total"] + b["submitting"]["su"] + 1.0 + 3.9)


@pytest.mark.parametrize("answer, expected", [(None, (1, "P5 stage 1: DECIDE")),
                                              ("submit", (0, "P5 stage 1: U at 8x: due, U = 1024")),
                                              ("not_submit", (0, "P5 stage 1: U at 8x: not run: user's decision"))])
def test_t4_lowered_at_or_below_target_05(P, tmp_path, capsys, answer, expected):
    w = World(P, tmp_path)
    # 1.5 lower after update 2,000 (V1 at update 1,022 still passes): l_min ~3.19 <= target(0.5) ~3.28.
    w.first(curves={("muon", 256): lambda u: w.normal("muon", 256, u) - (1.5 if u > 2000 else 0.0)})
    if answer:
        w.decide(u8x_hold=answer)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert v["step3"]["hold"] and v["step3"]["lowered"] <= v["step3"]["rule_targets"]["0.5"]
    assert (code, line[:len(expected[1])]) == expected


@pytest.mark.parametrize("gate_fails", [False, True])
def test_t4_u_256(P, tmp_path, capsys, gate_fails):
    w = World(P, tmp_path, U=256)
    w.first(curves={("soap", 256): never(w, "soap")} if gate_fails else None)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0
    if gate_fails:
        assert line == "P5 stage 1: U at 8x: unconfirmed (B = 256 fails)"
    else:
        assert v["u_at_8x"]["kind"] == "none" and line.startswith("P5 stage 1: 1x U = 256: no U-at-8x runs")


@pytest.mark.parametrize("p4, decided", [(None, None), ("FAIL", None), (None, "not_submit")])
def test_t4_u_not_determined(P, tmp_path, capsys, p4, decided):
    """No final P4 verdict (file not found, I3) or a FAIL: WAIT; u8x = not_submit: not run: user's decision."""
    w = World(P, tmp_path)
    w.p4_verdict(p4, 1024)
    w.first()
    if decided:
        w.decide(u8x=decided)
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    pv = v["u_at_8x"]["p4_verdict"]
    assert pv["path"] == str(w.p4_verdict_path) and pv["found"] == (p4 is not None) and v["u_at_8x"]["U"] is None
    if decided:
        assert code == 0 and line == "P5 stage 1: U at 8x: not run: user's decision"
    else:
        assert code == 1 and line.startswith("P5 stage 1: WAIT") and path.name.startswith("p5_stage1_decide_")
        assert pv.get("note") == ("file not found: U not determined" if p4 is None else
                                  "P4 verdict FAIL: U not determined")


def test_t4_diverged_reference_run(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first(status={("adamw", 256): "diverged"})
    rid = rid_of(w, "adamw", 256)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and line.startswith("P5 stage 1: STOP") and f"stop_{rid}" in line
    assert v["step1"] is None and v["targets"] is None and v["step3"] is None and v["step4"] is None
    w.decide(**{f"stop_{rid}": "acknowledged"})
    code, v, line, path = stage1(P, w, tmp_path, capsys, commit="b" * 40)
    assert code == 0 and path.name == "p5_stage1.json" and line == "P5 stage 1: U at 8x: not run: user's decision"
    assert v["cells"]["adamw B256"]["state"] == "stopped"


def test_t4_diverged_4096_run_fails(P, tmp_path, capsys):
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(status={("soap", 4096): "diverged"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    m = v["step4"]["4096"]["methods"]
    assert m["soap"]["state"] == "fail" and all(m[x]["state"] == "pass" for x in ("adamw", "muon", "klsoap"))
    assert code == 0 and line == "P5 stage 1: U at 8x: due, U = 1024"


@pytest.mark.parametrize("decided, expected", [
    (None, (1, "P5 stage 1: HOLD")), ("declined", (0, "P5 stage 1: U at 8x: not run: incomplete")),
    ("approved", (1, "P5 stage 1: HOLD")), ("approved+rerun", (0, "P5 stage 1: B = 4096 passes"))])
def test_t4_incomplete_run(P, tmp_path, capsys, decided, expected):
    """A cut B = 4096 run (stopped_cap) holds its cell until rerun_ is decided; declined: not determined -> not run:
    incomplete (it never counts as a failure); approved: the rerun replaces it."""
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(status={("muon", 4096): "stopped_cap"})
    rid = rid_of(w, "muon", 4096)
    extra = []
    if decided:
        w.decide(**{f"rerun_{rid}": decided.split("+")[0]})
    if decided == "approved+rerun":
        w.run("muon", 4096, RE_JOB, "re", rerun=True)
        extra = [RE_JOB]
    code, v, line, _ = stage1(P, w, tmp_path, capsys, extra)
    assert (code, line[:len(expected[1])]) == expected
    if decided is None:
        assert f"rerun_{rid}" in line
    if decided == "approved+rerun":
        assert v["cells"]["muon B4096"]["run"] == rid_of(w, "muon", 4096, RE_JOB, rerun=True)


def test_t4_declined_reference_rerun(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first(status={("klsoap", 256): "stopped_cap"})
    w.decide(**{f"rerun_{rid_of(w, 'klsoap', 256)}": "declined"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: incomplete" and v["targets"] is None


def test_t4_undecided_run_holds_the_whole_stage(P, tmp_path, capsys):
    """Muon B = 4096 incomplete and undecided, SOAP B = 4096 diverged (B = 4096 fails): HOLD, not due."""
    w = World(P, tmp_path)
    w.first(status={("muon", 4096): "stopped_cap", ("soap", 4096): "diverged"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and line.startswith("P5 stage 1: HOLD") and not v["u_at_8x"]["due"]


@pytest.mark.parametrize("cls, expected", [(None, "P5 stage 1: HOLD"), ("unstable", "P5 stage 1: U at 8x: due"),
                                           ("incomplete", "P5 stage 1: HOLD")])
def test_t4_failed_run_needs_class(P, tmp_path, capsys, cls, expected):
    w = World(P, tmp_path)
    w.first(status={("klsoap", 4096): "failed"})
    rid = rid_of(w, "klsoap", 4096)
    if cls:
        w.decide(**{f"class_{rid}": cls})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert line.startswith(expected)
    if cls is None:
        assert f"class_{rid}" in line
    if cls == "incomplete":
        assert f"rerun_{rid}" in line


@pytest.mark.parametrize("old, new, message", [
    ("--eval-compile", "--no-eval-compile", "--eval-compile 0 (run list 1)"),
    ("--clip-norm 19.785115694999902", "--clip-norm 19.785115695", "--clip-norm 19.785115695"),
    ("--save-every 1022", "--save-every 1021", "--save-every 1021"), ("--horizon-ot 8", "--horizon-ot 1",
                                                                      "--horizon-ot 1"),
    ("--micro-batch 32", "--micro-batch 64", "--micro-batch 64"), ("--lr 0.02", "--lr 0.020", "--lr 0.020"),
    ("--eval-seqs 11791", "--eval-seqs 256", "--eval-seqs 256"),
    ("--optimizer muon", "--optimizer muon --optimizer muon", "--optimizer None")])
def test_t4_cmd_line_differs_exit_3(P, tmp_path, capsys, old, new, message):
    w = World(P, tmp_path)
    w.first()
    w.edit_log(FIRST_JOBS[("muon", 256)], "exp01-P5-muon-B256",
               lambda lines: [x.replace(old, new) if x.startswith("cmd 1 ") else x for x in lines])
    with pytest.raises(P.ScriptError, match=re.escape(message)):
        stage1(P, w, tmp_path, capsys)


@pytest.mark.parametrize("case", ["none", "two"])
def test_t4_cmd_line_missing_exit_3(P, tmp_path, capsys, case):
    w = World(P, tmp_path)
    w.first()
    w.edit_log(FIRST_JOBS[("soap", 4096)], "exp01-P5-soap-B4096",
               lambda lines: [y for x in lines for y in ([x] * (0 if case == "none" else 2) if x.startswith("cmd 1 ")
                                                         else [x])])
    with pytest.raises(P.ScriptError, match=f"{0 if case == 'none' else 2} job-log lines 'cmd 1 lr3e-3"):
        stage1(P, w, tmp_path, capsys)


@pytest.mark.parametrize("fields, message", [(dict(clip_norm=19.785115695), "clip_norm"),
                                             (dict(clipping=False), "clipping"),
                                             (dict(estimated_gpu_hours=1.99), "estimated_gpu_hours"),
                                             (dict(clip_count=3), "clip_count")])
def test_t4_ledger_differs_exit_3(P, tmp_path, capsys, fields, message):
    w = World(P, tmp_path)
    rids = w.first()
    w.edit_ledger(rids[("adamw", 4096)], **fields)
    with pytest.raises(P.ScriptError, match=message):
        stage1(P, w, tmp_path, capsys)


def test_t4_step1_missing_then_s1(P, tmp_path, capsys):
    """Q3 (a): 20 of 24 step-1 rows hold the stage (s1_<run_id>); an approved s1 job's 24 rows are used, the 20 rows
    of the training job only counted; declined: not run: incomplete."""
    w = World(P, tmp_path)
    w.first(step1={("adamw", 256): "partial"})
    rid = rid_of(w, "adamw", 256)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and line.startswith("P5 stage 1: HOLD") and f"s1_{rid}" in line
    w.decide(**{f"s1_{rid}": "approved"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys, commit="b" * 40)
    assert code == 1 and "the s1 job's 24 rows are not in --in-dir" in line
    w.s1("adamw", rid)
    code, v, line, _ = stage1(P, w, tmp_path, capsys, [S1_JOB], commit="c" * 40)
    st = v["cells"]["adamw B256"]["step1"]
    assert code == 0 and line == "P5 stage 1: U at 8x: due, U = 1024"
    assert st["source"] == f"step1_{S1_JOB}.jsonl (s1 job)" and st["own_rows"] == 20
    w.decide(**{f"s1_{rid}": "declined"})
    code, v, line, _ = stage1(P, w, tmp_path / "d", capsys, out=tmp_path / "d_out")
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: incomplete"


@pytest.mark.parametrize("field, value", [("compile", True), ("tf32", False), ("run_id", "x"), ("loss", None)])
def test_t4_step1_anomaly_exit_3(P, tmp_path, capsys, field, value):
    w = World(P, tmp_path)
    w.first()
    path = w.in_dir / f"step1_{FIRST_JOBS[('soap', 256)]}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0][field] = value
    write_jsonl(path, rows)
    with pytest.raises(P.ScriptError, match=field):
        stage1(P, w, tmp_path, capsys)


def test_t4_p4_verdict_not_committed(P, tmp_path, capsys, monkeypatch):
    w = World(P, tmp_path)
    w.first()
    monkeypatch.setattr(P, "committed", lambda repo, path: Path(path) != w.p4_verdict_path)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and v is None and "is not committed" in line


@pytest.mark.parametrize("case, message", [
    ("re without approval", "is not in the decisions file"), ("two re jobs", "spec 5-1 does not define this case"),
    ("first job twice", "two first jobs"), ("first job missing", "lacks the first job")])
def test_t4_jobs_exit_3(P, tmp_path, capsys, case, message):
    w = World(P, tmp_path)
    w.first(status={("muon", 4096): "stopped_cap"})
    jobs = list(FIRST)
    if case in ("re without approval", "two re jobs"):
        if case == "two re jobs":
            w.decide(**{f"rerun_{rid_of(w, 'muon', 4096)}": "approved"})
            w.run("muon", 4096, RE_JOB2, "re", rerun=True)
            jobs.append(RE_JOB2)
        w.run("muon", 4096, RE_JOB, "re", rerun=True)
        jobs.append(RE_JOB)
    if case == "first job twice":
        w.run("adamw", 256, "51000099", "first")
        jobs.append("51000099")
    if case == "first job missing":
        jobs.remove(FIRST_JOBS[("klsoap", 4096)])
    with pytest.raises(P.ScriptError, match=message):
        run_stage(P, w, tmp_path, capsys, 1, jobs)


def test_t4_run_check_fails_stage_1(P, tmp_path, capsys):
    """Q2 (a): a valid run with 71 GiB reserved: FAIL, exit 1, under the final name, no 'due'; steps 1-4 computed."""
    w = World(P, tmp_path)
    rids = w.first()
    w.edit_ledger(rids[("soap", 4096)], **{"throughput.peak_vram_reserved_gb": 71.0})
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert code == 1 and path.name == "p5_stage1.json" and line.startswith("P5 stage 1: FAIL") and "70 GiB" in line
    assert not v["u_at_8x"]["due"] and v["step4"]["256"]["state"] == "pass" and v["step1"] is not None


@pytest.mark.parametrize("case", ["point steps", "eval_seqs", "p3 sha"])
def test_t4_inputs_exit_3(P, tmp_path, capsys, case):
    w = World(P, tmp_path)
    rids = w.first()
    if case == "p3 sha":
        path = next((w.p3_dir / "ckpt").glob("*/eval_curve.jsonl"))
        path.write_text(path.read_text() + "\n")
        match = "SHA-256"
    else:
        path = w.in_dir / "ckpt" / rids[("adamw", 4096)] / "eval_curve.jsonl"
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        if case == "point steps":
            lines = lines[:-1]
        else:
            lines[5]["eval_seqs"] = 256
        write_jsonl(path, lines)
        match = "point steps differ" if case == "point steps" else "11791 sequences"
    with pytest.raises(P.ScriptError, match=match):
        stage1(P, w, tmp_path, capsys)


def test_t4_existing_output_exit_3(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    assert stage1(P, w, tmp_path, capsys)[0] == 0
    with pytest.raises(SystemExit) as e:
        stage1(P, w, tmp_path, capsys)
    assert e.value.code == 3


def test_t4_step2_and_records(P, tmp_path, capsys):
    w = World(P, tmp_path)
    rids = w.first()
    code, v, _, _ = stage1(P, w, tmp_path, capsys)
    rec = v["step2"][rids[("adamw", 256)]]
    S = 20423
    fired_after = len(range(100, S, 997))
    assert rec["clip_count"] == rec["clip_count_ledger"] == 20 + fired_after
    assert rec["firing"]["during_warmup"]["fired"] == 20 and rec["firing"]["after_warmup"]["fired"] == fired_after
    assert rec["firing"]["after_warmup"]["shrink_min"] == pytest.approx(TAU / 30.0, rel=1e-6)
    assert rec["warmup_grad_norm_max"] == 25.0
    assert rec["u50"] == 10212 and rec["second_half_updates"] == S - 10212 and rec["last_before_decay"] == 18381
    assert rec["change_decay_to_end"] == pytest.approx(w.normal("adamw", 256, S) - w.normal("adamw", 256, 18381))
    assert v["step2"][rids[("klsoap", 4096)]]["klsoap_clamp_fraction_mean"] == 0.25
    lf = {r["run_id"]: r["diff"] for r in v["records"]["last_point_minus_final"]}
    assert len(lf) == 8 and all(d == pytest.approx(0.01) for d in lf.values())
    x = v["records"]["vs_1x"]["methods"]["soap"]["runs_1x"]
    assert len(x) == 3 and all(len(rows) == 21 and 1736 not in [r["update"] for r in rows] for rows in x.values())
    assert len(v["records"]["vs_1x"]["not_noise_pairs"]) == 4


# ----------------------------------------------------------------------------- T5: step 1

def delta_of(w):
    """README 1225-1227: min over the runs of (L(4,085) - L(6,127)) / 20 (points k = 40 and 60)."""
    return min((w.normal(m, 256, 4085) - w.normal(m, 256, 6127)) / 20 for m in METHODS)


def test_t5_all_bf16_kept(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    code, v, _, _ = stage1(P, w, tmp_path, capsys)
    s1 = v["step1"]
    assert s1["delta"]["value"] == pytest.approx(delta_of(w)) and s1["production"] == "all bf16"
    assert s1["report"] is None and s1["passing"] == list(SETTINGS) and all(r == pytest.approx(0) for r in
                                                                             s1["ranges"].values())
    for s in SETTINGS:  # targets in all 8 settings (README 982)
        for p, k in (("0.15", 3), ("0.25", 5), ("0.5", 10)):
            assert v["targets"][s][p] == pytest.approx(max(w.normal(m, 256, k * 1022) for m in METHODS) + OFFSET[s])


def test_t5_cheaper_setting_chosen_without_stop(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.bumps = {("adamw", 5, "all bf16"): 0.05}
    w.first()
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    s1 = v["step1"]
    assert not s1["passes"]["all bf16"] and s1["production"] == "256 bf16" and code == 0
    assert s1["report"] == "8x production setting 256 bf16; production cost from README 962-963; P6 decides"
    assert line == "P5 stage 1: U at 8x: due, U = 1024"  # P5 stays in all bf16 (README 1231)


def test_t5_only_all_fp32(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.bumps = {("adamw", 3, s): 0.05 for s in SETTINGS if s != "all fp32"}
    w.first()
    s1 = stage1(P, w, tmp_path, capsys)[1]["step1"]
    assert s1["passing"] == ["all fp32"] and s1["production"] == "all fp32"


def test_t5_bins(P, tmp_path, capsys):
    """Spread of d within the bins [0.2 k, 0.2 (k + 1)) of the all-fp32 loss: checkpoints 3, 5, 10 fall in bins 24, 20
    and 16; a bump of 0.004 on AdamW's checkpoint 5 in 1024 fp32 widens bin 20 only."""
    w = World(P, tmp_path)
    w.bumps = {("adamw", 5, "1024 fp32"): 0.004}
    w.first()
    bins = stage1(P, w, tmp_path, capsys)[1]["step1"]["bins"]["1024 fp32"]
    assert sorted(bins) == ["16", "20", "24"] and all(b["n"] == 4 for b in bins.values())
    assert bins["20"]["spread"] == pytest.approx(0.004) and bins["16"]["spread"] == pytest.approx(0)


# ----------------------------------------------------------------------------- T6: stage 2

def stage2(P, w, tmp_path, capsys, extra_jobs=()):
    return run_stage(P, w, tmp_path, capsys, 2, FIRST + list(extra_jobs))


def test_t6_u8_is_u(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    assert stage1(P, w, tmp_path, capsys)[0] == 0
    w.u8(1024)
    code, v, line, path = stage2(P, w, tmp_path, capsys, U8_JOBS.values())
    assert code == 0 and line == "P5: COMPLETE" and path.name == "p5_verdict.json"
    assert v["u8"]["value"] == 1024 and v["u8"]["lower_bound"] and v["u8x_test"]["state"] == "pass"
    seg = v["step5"]["methods"]["adamw"]
    assert v["step5"]["segment"] == "256 -> 1024" and seg["e_min"] is not None and seg["e_max"] > seg["e_min"]
    r1, r2 = seg["reach1"], seg["reach2"]
    ln = math.log(1024 / 256)
    assert seg["e_min"] == pytest.approx(math.log(r1["above"] / r2["step"]) / ln)
    assert set(v["recorded_only_tests"]["methods"]) == set(METHODS)


@pytest.mark.parametrize("case", ["fails", "diverged"])
def test_t6_unconfirmed(P, tmp_path, capsys, case):
    """U fails for KL-SOAP (a curve that never reaches, or a diverged run): U8 'unconfirmed' (its label): complete; e
    right-censored for the curve that never reaches."""
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    if case == "fails":
        w.u8(1024, curves={"klsoap": lambda u: w.normal("klsoap", 1024, u) + 2.0})
    else:
        w.u8(1024, status={"klsoap": "diverged"})
    code, v, line, _ = stage2(P, w, tmp_path, capsys, U8_JOBS.values())
    assert v["u8"]["value"] is None and v["u8"]["not_obtained"] == "unconfirmed" and code == 0
    seg = v["step5"]["methods"]["klsoap"]
    if case == "fails":
        assert seg["right_censored"] and seg["e_min"] is None and seg["e_max"] == pytest.approx(
            math.log(seg["reach1"]["step"] / 5106) / math.log(4))
    else:
        assert seg["e_max"] is None and "no valid run" in seg["notes"][0]


def test_t6_u8_256_and_4096(P, tmp_path, capsys):
    w = World(P, tmp_path / "a", U=256)
    w.first()
    stage1(P, w, tmp_path / "a", capsys)
    code, v, _, _ = run_stage(P, w, tmp_path / "a", capsys, 2, FIRST)
    assert code == 0 and v["u8"]["value"] == 256 and v["step5"]["segment"] == "256 -> 4096"
    w = World(P, tmp_path / "b", extra={4096: 0.0})
    w.first()
    assert stage1(P, w, tmp_path / "b", capsys)[2] == "P5 stage 1: B = 4096 passes: no U-at-8x runs"
    code, v, _, _ = run_stage(P, w, tmp_path / "b", capsys, 2, FIRST)
    assert code == 0 and v["u8"]["value"] == 4096 and not v["u8"]["lower_bound"]


def test_t6_4096_passes_and_the_gate_fails(P, tmp_path, capsys):
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(curves={("soap", 256): never(w, "soap")})
    stage1(P, w, tmp_path, capsys)
    code, v, line, _ = stage2(P, w, tmp_path, capsys)
    assert v["u8"]["value"] is None and v["u8"]["not_obtained"] == "B = 256 fails"
    assert v["u8"]["option_2_unavailable"] and code == 0
    assert "e not computed" in v["step5"]["methods"]["soap"]["notes"][0]


def test_t6_u_run_at_another_b_exit_3(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    w.u8(512)
    with pytest.raises(P.ScriptError, match="at a B other than U = 1024"):
        stage2(P, w, tmp_path, capsys, U8_JOBS.values())


def test_t6_stage1_again(P, tmp_path, capsys):
    """Stage 1 computed again: a grown sacct.txt (budget) is not compared; a changed last point (recorded in step 2
    and in the last-point record) is (exit 3)."""
    w = World(P, tmp_path)
    rids = w.first()
    stage1(P, w, tmp_path, capsys)
    w.u8(1024)
    w.sacct.append("49600009|exp01-P4-rerun-soap|COMPLETED|0:0|20:00:00|w001")
    w.write_sacct()
    assert stage2(P, w, tmp_path, capsys, U8_JOBS.values())[0] == 0
    path = w.in_dir / "ckpt" / rids[("muon", 4096)] / "eval_curve.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    lines[-1]["val/loss"] += 1e-6
    write_jsonl(path, lines)
    with pytest.raises(P.ScriptError, match="differ from stage 1 computed again"):
        run_stage(P, w, tmp_path / "again", capsys, 2, FIRST + list(U8_JOBS.values()), out=tmp_path / "o2")


def test_t6_step5_first_point_and_decay_reach(P, tmp_path, capsys):
    """Q4 (b): a U run at the target from its first point gets no e; a reach after S - K is flagged."""
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    target = w.primary()
    w.u8(1024, curves={"adamw": lambda u: target - 0.5, "soap": lambda u: target + 1 if u <= 4700 else target - 0.1})
    code, v, _, _ = stage2(P, w, tmp_path, capsys, U8_JOBS.values())
    a, s = v["step5"]["methods"]["adamw"], v["step5"]["methods"]["soap"]
    assert a["e_min"] is None and a["e_max"] is None and "reached at the first point evaluation" in a["notes"][0]
    assert s["reach2"]["in_decay"] and s["reach2"]["step"] > 4595
    assert v["u8x_test"]["methods"]["soap"]["state"] == "fail"  # 4,723 > last allowed 3,128


def test_t6_stage1_fail(P, tmp_path, capsys):
    w = World(P, tmp_path)
    rids = w.first()
    w.edit_ledger(rids[("soap", 4096)], **{"throughput.peak_vram_reserved_gb": 71.0})
    stage1(P, w, tmp_path, capsys)
    code, v, line, path = stage2(P, w, tmp_path, capsys)
    crit = {c["id"][0]: c for c in v["criteria"]}
    # Sec. 11 item 7: a criterion not PASS without a missing decision is FAIL under the final name.
    assert code == 1 and path.name == "p5_verdict.json" and line.startswith("P5: FAIL")
    assert crit["1"]["verdict"] != "PASS"
    assert v["u8"]["value"] is None and v["u8"]["not_obtained"] == "stage 1 FAIL"


def test_t6_u8x_due_without_jobs(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    code, v, line, path = stage2(P, w, tmp_path, capsys)
    assert code == 1 and line.startswith("P5: USER DECISION NEEDED") and "u8x_budget" in line
    w.decide(u8x_budget="refused")
    code, v, line, path = run_stage(P, w, tmp_path / "b", capsys, 2, FIRST, out=tmp_path / "o2")
    assert code == 0 and v["u8"]["not_obtained"] == "not run: budget"


def test_figures(P, tmp_path, capsys, stand_ins, monkeypatch):
    monkeypatch.setattr(P, "make_figures", stand_ins["make_figures"])
    w = World(P, tmp_path)
    w.first()
    code, v, _, _ = stage1(P, w, tmp_path, capsys)
    names = sorted(f["figure"] for f in v["figures"])
    assert code == 0 and names == ["p5_fig_a_curves", "p5_fig_b_eval_offsets"]
    for f in v["figures"]:
        assert Path(f["png"]).exists() and Path(f["png"]).with_suffix(".csv").exists() and f["rows"] > 0
    w.u8(1024)
    code, v, _, _ = stage2(P, w, tmp_path, capsys, U8_JOBS.values())
    assert [f["figure"] for f in v["figures"]] == ["p5_fig_a_curves_stage2"]


# ----------------------------------------------------------------------------- spec 5-1 sec. 11: review fixes

def test_fix1_exploratory_reruns_left_to_stage_2(P, tmp_path, capsys):
    """Item 1: AdamW B = 256 diverges (stop_ acknowledged, rerun_ approved, its re job without output yet) and SOAP
    B = 4096 diverges (rerun_ approved, its rerun done): stage 1 reads neither rerun (listed as ignored) and is final;
    once the B = 256 rerun's output arrives, stage 2 passes the comparison with stage 1 and records both reruns as
    exploratory."""
    w = World(P, tmp_path)
    w.first(status={("adamw", 256): "diverged", ("soap", 4096): "diverged"})
    a256, s4096 = rid_of(w, "adamw", 256), rid_of(w, "soap", 4096)
    w.decide(**{f"stop_{a256}": "acknowledged", f"rerun_{a256}": "approved", f"rerun_{s4096}": "approved"})
    w.run("adamw", 256, RE_JOB, "re", status="none", rerun=True, state="PENDING")
    w.run("soap", 4096, RE_JOB2, "re", rerun=True)
    code, v, line, path = stage1(P, w, tmp_path, capsys, [RE_JOB, RE_JOB2])
    assert code == 0 and path.name == "p5_stage1.json" and line == "P5 stage 1: U at 8x: not run: user's decision"
    assert sorted(v["ignored"]) == [RE_JOB, RE_JOB2] and not any("_rerun" in r["run_id"] for r in v["runs"])
    w.run("adamw", 256, RE_JOB, "re", rerun=True)  # the rerun's output arrives
    code, v, line, _ = stage2(P, w, tmp_path, capsys, [RE_JOB, RE_JOB2])
    roles = {r["run_id"]: r["role"] for r in v["runs"]}
    assert roles == {rid_of(w, "adamw", 256, RE_JOB, True): "exploratory",
                     rid_of(w, "soap", 4096, RE_JOB2, True): "exploratory"}
    assert set(v["step2"]) == set(roles) and code == 0
    assert v["u8"]["not_obtained"] == "not determined (user's decision)" and v["step5"] is None  # items 3, 4


@pytest.mark.parametrize("case", ["due", "hold", "fail"])
def test_fix2_rows_only_when_final_and_due(P, tmp_path, capsys, case):
    """Item 2: the U-at-8x rows are printed only when stage 1 is final and due; not with an undecided run (B = 4096
    already fails) nor with a failed check."""
    w = World(P, tmp_path)
    status = {("muon", 4096): "stopped_cap", ("soap", 4096): "diverged"} if case == "hold" else None
    rids = w.first(status=status)
    if case == "fail":
        w.edit_ledger(rids[("soap", 4096)], **{"throughput.peak_vram_reserved_gb": 71.0})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert v["u_at_8x"]["kind"] == "due" and v["u_at_8x"]["due"] == (case == "due")
    assert ("U-at-8x rows:" in w.text) == (case == "due") and (v["u_at_8x"]["rows"] is None) == (case != "due")
    if case == "due":
        rows = w.text.split("U-at-8x rows:\n")[1].splitlines()[:4]
        assert [r.split("\t")[:3] for r in rows] == [[f"  {m}", "1024", w.row(m, 1024)["lr"]] for m in METHODS]


def hold_curve(w):
    """Muon 1.5 lower after update 2,000: the lowered primary target (~3.19) is at or below target(0.5) (~3.28)."""
    return lambda u: w.normal("muon", 256, u) - (1.5 if u > 2000 else 0.0)


def test_fix3_hold_flags_every_judgement(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first(curves={("muon", 256): hold_curve(w)})
    w.decide(u8x_hold="submit")
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    flag = P.HOLD_FLAG
    assert code == 0 and line == f"P5 stage 1: U at 8x: due, U = 1024 [{flag}]"
    assert all(x["flag"] == flag for x in v["step4"].values()) and v["u_at_8x"]["flag"] == flag
    w.u8(1024)
    code, v, line, _ = stage2(P, w, tmp_path, capsys, U8_JOBS.values())
    assert code == 0 and line == f"P5: COMPLETE [{flag}]" and v["u8"]["value"] == 1024
    assert v["u8"]["flag"] == v["step5"]["flag"] == v["u8x_test"]["flag"] == flag


def test_fix3_4_accept_v3_no(P, tmp_path, capsys):
    """Items 3 and 4: accept_v3 = no: the target, the gate and the judgements using it 'not determined (user's
    decision)'; stage 2: U8 the same, step 5 not computed."""
    w = World(P, tmp_path)
    w.first(curves={("muon", 256): lambda u: w.normal("muon", 256, u) - 1.0,
                    ("adamw", 256): lambda u: max(w.normal("adamw", 256, u), 3.75)})
    w.decide(accept_v3="no")
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0 and v["target_status"] == "not determined (user's decision)"
    assert v["step4"]["256"]["label"] == "not determined (user's decision)" and v["recorded_only_tests"] is None
    code, v, line, _ = stage2(P, w, tmp_path, capsys)
    assert code == 0 and v["u8"]["not_obtained"] == "not determined (user's decision)" and v["step5"] is None


@pytest.mark.parametrize("case", ["no commit line", "code differs"])
def test_fix5_s1_job_commit(P, tmp_path, capsys, monkeypatch, case):
    """Item 5: the rows of an s1 job without a commit line, or at a commit whose scripts/ differ from f54abb7, are
    not used: the cell stays held and the job is a criterion-1 failure (decide name, both written)."""
    w = World(P, tmp_path)
    w.first(step1={("adamw", 256): "partial"})
    rid = rid_of(w, "adamw", 256)
    w.decide(**{f"s1_{rid}": "approved"})
    bad = "5" * 40
    w.s1("adamw", rid, commit=None if case == "no commit line" else bad)
    monkeypatch.setattr(P.P3, "code_check", lambda repo, commits: {c: c != bad for c in commits})
    code, v, line, path = stage1(P, w, tmp_path, capsys, [S1_JOB])
    want = ("no commit line in the job log" if case == "no commit line" else
            f"scripts/ or third_party/ at {bad} differ from f54abb7")
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: HOLD")
    assert f"the rows of s1 job {S1_JOB} are not used ({want}): {P.NO_RESOLUTION}" in line  # re-review item 3
    assert f"failed checks: s1 job {S1_JOB}: {want}" in line and "decisions needed" not in line  # item 4
    assert v["checks"]["failed"] == {f"s1 job {S1_JOB}": [want]} and v["step1"] is None


def test_fix5_training_jobs_without_a_commit_line(P, tmp_path, capsys):
    """Item 5: a first job that never started (no ledger, no commit line) is recorded only and its cell waits for
    rerun_; a job with a ledger (a cut run) and no commit line is a criterion-1 failure."""
    w = World(P, tmp_path / "a")
    w.first(status={("muon", 4096): "none"})
    code, v, line, _ = stage1(P, w, tmp_path / "a", capsys)
    job = FIRST_JOBS[("muon", 4096)]
    assert v["checks"]["code_check"]["jobs_never_started_without_commit"] == [job] and v["checks"]["failed"] == {}
    assert code == 1 and line.startswith("P5 stage 1: HOLD") and f"rerun_{rid_of(w, 'muon', 4096)}" in line
    w = World(P, tmp_path / "b")
    w.first(status={("muon", 4096): "stopped_cap"})
    w.edit_log(job, "exp01-P5-muon-B4096", lambda lines: [x for x in lines if not x.startswith("job ")])
    code, v, line, path = stage1(P, w, tmp_path / "b", capsys)
    assert path.name.startswith("p5_stage1_decide_") and f"decisions needed: rerun_{rid_of(w, 'muon', 4096)}" in line
    assert f"failed checks: job {job}: no commit line in the job log" in line and f"job {job}: job {job}" not in line


@pytest.mark.parametrize("name", ["eval_curve.jsonl", "grad_norms.npy"])
def test_fix6_valid_run_without_its_file_exit_3(P, tmp_path, capsys, name):
    w = World(P, tmp_path)
    rids = w.first()
    (w.in_dir / "ckpt" / rids[("muon", 4096)] / name).unlink()
    with pytest.raises(P.ScriptError, match=f"{name} missing for a valid run"):
        stage1(P, w, tmp_path, capsys)


def test_fix7_failed_check_and_a_missing_decision(P, tmp_path, capsys):
    """Item 7: a failed check and a missing decision: the decide name, both written; the check alone: FAIL under the
    final name (test_t4_run_check_fails_stage_1)."""
    w = World(P, tmp_path)
    rids = w.first(status={("muon", 4096): "stopped_cap"})
    w.edit_ledger(rids[("soap", 4096)], **{"throughput.peak_vram_reserved_gb": 71.0})
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: HOLD")
    assert f"decisions needed: rerun_{rid_of(w, 'muon', 4096)}" in line and "failed checks:" in line
    assert "70 GiB" in line and not v["u_at_8x"]["due"]


def test_fix8_approved_rerun_without_output(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first(status={("muon", 4096): "stopped_cap"})
    w.decide(**{f"rerun_{rid_of(w, 'muon', 4096)}": "approved"})
    w.run("muon", 4096, RE_JOB, "re", status="none", rerun=True, state="PENDING")
    code, v, line, path = stage1(P, w, tmp_path, capsys, [RE_JOB])
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: HOLD")
    assert f"rerun job {RE_JOB} is PENDING: its outputs are not final in --in-dir yet" in line
    assert "rerun_exp01-pilot-P5_muon_B4096_ot8_s101_j51000021" not in line  # no decision asked for the rerun
    assert "decisions needed" not in line  # re-review item 4: no empty list


@pytest.mark.parametrize("p4", [None, "COMPLETE"])
def test_fix9_report_names_the_p4_verdict(P, tmp_path, capsys, p4):
    w = World(P, tmp_path)
    w.p4_verdict(p4, 1024)
    w.first()
    stage1(P, w, tmp_path, capsys)
    tail = "file not found (U not determined)" if p4 is None else "verdict COMPLETE, upper_end 1024, U 1024"
    assert f"--p4-verdict {w.p4_verdict_path}: {tail}" in w.text


def test_fix10_three_u8x_jobs_exit_3(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    w.u8(1024)
    with pytest.raises(P.ScriptError, match=re.escape("3 of the 4 U-at-8x jobs (spec 5-1 does not define this case)")):
        stage2(P, w, tmp_path, capsys, list(U8_JOBS.values())[:3])


# ----------------------------------------------------------------------------- sec. 11 item 15

def test_s1_rows_not_mixed_with_the_partial_rows(P, tmp_path, capsys):
    """The s1 rows are 0.07 higher than the 20 rows of the training job: the targets come from the s1 rows only
    (AdamW's s1 checkpoint-5 value becomes the largest), the partial rows are counted, not used."""
    w = World(P, tmp_path)
    w.first(step1={("adamw", 256): "partial"})
    rid = rid_of(w, "adamw", 256)
    w.decide(**{f"s1_{rid}": "approved"})
    w.s1("adamw", rid, bump=0.07)
    code, v, _, _ = stage1(P, w, tmp_path, capsys, [S1_JOB])
    s1_value, partial_max = w.normal("adamw", 256, 5110) + 0.07, w.normal("klsoap", 256, 5110)
    assert code == 0 and s1_value > partial_max
    assert v["targets"]["all bf16"]["0.25"] == pytest.approx(s1_value) and v["cells"]["adamw B256"]["step1"][
        "own_rows"] == 20


def test_clip_count_at_float32_tau(P, tmp_path, capsys):
    """Sec. 10 I6: a norm equal to float32(tau) = 19.78511619567871 is not counted in float32 (train.py's
    clip_count, numpy 2) but is above tau in float64: the recount agrees with the ledger; firing (float64, as P4)
    counts it."""
    x = np.float32(TAU)
    assert float(x) == 19.78511619567871
    assert int((np.array([x], dtype=np.float32) > TAU).sum()) == 0 and int((np.array([float(x)]) > TAU).sum()) == 1
    w = World(P, tmp_path)
    rids = w.first(norms_at={("adamw", 256): {500: x}})
    code, v, _, _ = stage1(P, w, tmp_path, capsys)
    rec = v["step2"][rids[("adamw", 256)]]
    fired = len(range(100, 20423, 997))
    assert code == 0 and rec["clip_count"] == rec["clip_count_ledger"] == 20 + fired
    assert rec["firing"]["after_warmup"]["fired"] == fired + 1


@pytest.mark.parametrize("first_reach, lowered", [(3370, True), (3472, False)])
def test_depth_condition_boundary(P, tmp_path, capsys, first_reach, lowered):
    """README 1250: a first reach at update 3,370 (< u_c = 3,375.7) lowers the target; at 3,472 it does not."""
    w = World(P, tmp_path)
    t = w.primary()
    w.first(curves={("adamw", 256): lambda u: t + 1.0 if u < first_reach else min(t - 0.01,
                                                                                 w.normal("adamw", 256, u))})
    v = stage1(P, w, tmp_path, capsys)[1]
    s3 = v["step3"]
    assert s3["brackets"]["adamw"]["0.25"]["step"] == first_reach
    assert s3["depth"]["early_reach"] == (["adamw"] if lowered else []) and (s3["lowered"] is not None) == lowered
    if lowered:
        assert s3["lowered"] == pytest.approx(t - 0.01 - 1e-4)


@pytest.mark.parametrize("at, passes", [(18381, True), (18483, False)])
def test_v3_at_s_minus_k(P, tmp_path, capsys, at, passes):
    """README 1256-1257: V3 counts a point at update 18,381 = S - K (inclusive), not the next point (18,483)."""
    w = World(P, tmp_path)
    w.first(curves={("muon", 256): lambda u: w.normal("muon", 256, u) - 1.0,
                    ("adamw", 256): lambda u: 3.6 if u == at else max(w.normal("adamw", 256, u), 3.75)})
    v3 = stage1(P, w, tmp_path, capsys)[1]["step3"]["v3"]
    assert v3["end"] == 18381 and v3["passes"] == passes
    assert v3["lowest_to_end"]["adamw"] == pytest.approx(3.6 if passes else 3.75)


def test_u8x_order_wait_before_the_gate(P, tmp_path, capsys):
    """(i) U not determined and the gate fails: WAIT (U is waited for before the gate-dependent labels)."""
    w = World(P, tmp_path)
    w.p4_verdict(None, None)
    w.first(curves={("soap", 256): never(w, "soap")})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert v["step4"]["256"]["state"] == "fail" and code == 1 and line.startswith("P5 stage 1: WAIT")


def test_u8x_order_hold_with_the_gate_failing(P, tmp_path, capsys):
    """(ii) The step-3 hold and a failing gate: 'predicted to fail', not DECIDE (accept_v3 = yes: SOAP's curve never
    reaches the lowered target)."""
    w = World(P, tmp_path)
    w.first(curves={("muon", 256): hold_curve(w), ("soap", 256): never(w, "soap")})
    w.decide(accept_v3="yes")
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert v["step3"]["hold"] and code == 0
    assert line == f"P5 stage 1: U at 8x: not run: predicted to fail under the sec. 2.2 model [{P.HOLD_FLAG}]"


def test_u8x_order_hold_with_b4096_passing(P, tmp_path, capsys):
    """(iii) The step-3 hold and B = 4096 passing: no U-at-8x runs, not DECIDE."""
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(curves={("muon", 256): hold_curve(w)})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0 and line == f"P5 stage 1: B = 4096 passes: no U-at-8x runs [{P.HOLD_FLAG}]"


def test_u8x_order_4096_not_determined_and_the_gate_failing(P, tmp_path, capsys):
    """(iv) B = 4096 not determined (a declined rerun, no failing method) and the gate failing: both reasons."""
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(status={("muon", 4096): "stopped_cap"}, curves={("soap", 256): never(w, "soap")})
    w.decide(**{f"rerun_{rid_of(w, 'muon', 4096)}": "declined"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: incomplete (B = 256 fails)"
    assert v["u_at_8x"]["extra"] == ["B = 256 fails"] and v["step4"]["4096"]["state"] == "not determined"


def test_u8x_order_declined_rerun_and_stop(P, tmp_path, capsys):
    """(v) A declined reference rerun and an acknowledged diverged reference run: 'not run: incomplete' first."""
    w = World(P, tmp_path)
    w.first(status={("adamw", 256): "diverged", ("soap", 256): "stopped_cap"})
    w.decide(**{f"stop_{rid_of(w, 'adamw', 256)}": "acknowledged", f"rerun_{rid_of(w, 'soap', 256)}": "declined"})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 0 and line == "P5 stage 1: U at 8x: not run: incomplete"
    assert v["target_status"] == "not determined (not run: incomplete)"


def real_commits():
    """f54abb7 in full and an older commit whose scripts/ differ from it (git of this repository), else skip."""
    git = ["git", "-C", str(REPO), "--no-optional-locks"]
    base = subprocess.run(git + ["rev-parse", "f54abb7"], capture_output=True, text=True).stdout.strip()
    older = subprocess.run(git + ["rev-list", "--max-count=40", "f54abb7~1", "--", "scripts"], capture_output=True,
                           text=True).stdout.split()
    old = next((x for x in older if subprocess.run(git + ["diff", "--quiet", "f54abb7", x, "--", "scripts",
                                                          "third_party"]).returncode == 1), None)
    if not re.fullmatch(r"[0-9a-f]{40}", base) or old is None:
        pytest.skip("git history with f54abb7 not available")
    return base, old


@pytest.mark.parametrize("case", ["all at f54abb7", "one run at an older commit"])
def test_commit_check_with_git(P, tmp_path, capsys, monkeypatch, stand_ins, case):
    """The real code check (git diff --quiet f54abb7 <commit> -- scripts third_party, here in this repository)."""
    base, old = real_commits()
    monkeypatch.setattr(P.P3, "code_check", lambda repo, commits: stand_ins["code_check"](REPO, commits))
    w = World(P, tmp_path)
    w.first(commit=base, commits={("soap", 4096): old} if case != "all at f54abb7" else None)
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    if case == "all at f54abb7":
        assert code == 0 and v["checks"]["code_check"]["commits"] == {base: True}
    else:
        assert code == 1 and path.name == "p5_stage1.json" and line.startswith("P5 stage 1: FAIL")
        assert f"scripts/ or third_party/ at {old} differ from f54abb7" in line


def test_protocol_revision_differs_from_the_log(P, tmp_path, capsys):
    w = World(P, tmp_path)
    rids = w.first()
    w.edit_ledger(rids[("klsoap", 256)], protocol_revision="6" * 40)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and line.startswith("P5 stage 1: FAIL") and "protocol_revision differs" in line


def test_recorded_only_tests_are_recorded_and_unused(P, tmp_path, capsys, monkeypatch):
    """README 1157-1160: KL-SOAP flattens 0.1 below the target: the loss-margin test passes with 0.094 and fails with
    0.252, the per-method time margin passes; the decisions are the same when the recorded-only tests are replaced."""
    w = World(P, tmp_path)
    t = w.primary()
    w.first(curves={("klsoap", 256): lambda u: max(w.normal("klsoap", 256, u), t - 0.1)})
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    r = v["recorded_only_tests"]["256"]["methods"]["klsoap"]
    sigma = json.loads((JOBS_DIR / "results" / "p4_stage1.json").read_text())["values"]["sigma_m"]["klsoap"]
    assert r["loss_margins"][repr(P.PAIR_256)]["passes"] and not r["loss_margins"][repr(P.M_MAX)]["passes"]
    assert r["time_margin"] == dict(sigma_m=sigma, end=math.floor(Fraction(18381) / (1 + Fraction(sigma))),
                                    passes=True)
    assert v["step4"]["256"]["methods"]["klsoap"]["state"] == "pass" and line == "P5 stage 1: U at 8x: due, U = 1024"
    monkeypatch.setattr(P, "recorded_only", lambda *a: dict(methods={}, note="replaced"))
    code2, v2, line2, _ = stage1(P, w, tmp_path / "b", capsys, out=tmp_path / "o")
    assert (code2, line2, v2["step4"], v2["u_at_8x"]["kind"]) == (code, line, v["step4"], v["u_at_8x"]["kind"])


# ----------------------------------------------------------------------------- spec 5-1 sec. 11: re-review of 11bbb9b

def test_rr1_stage2_waits_for_an_approved_u8x_rerun(P, tmp_path, capsys):
    """Re-review item 1: stage 1 due (U = 1024); the KL-SOAP U-at-8x run is cut (stopped_cap), rerun_ approved, its
    re job still PENDING: stage 2 waits (DECIDE, decide name) and writes why."""
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    rids = w.u8(1024, status={"klsoap": "stopped_cap"})
    w.decide(**{f"rerun_{rids['klsoap']}": "approved"})
    w.run("klsoap", 1024, RE_JOB, "re", status="none", rerun=True, state="PENDING")
    code, v, line, path = stage2(P, w, tmp_path, capsys, [*U8_JOBS.values(), RE_JOB])
    assert code == 1 and path.name.startswith("p5_verdict_decide_") and line.startswith("P5: USER DECISION NEEDED")
    assert f"klsoap B1024: rerun of {rids['klsoap']}: rerun_{rids['klsoap']} = approved; rerun job {RE_JOB} is " \
           "PENDING: its outputs are not final in --in-dir yet" in line
    assert v["waiting"] and v["missing"] == [] and v["u8"]["not_obtained"] == "pending"
    w.run("klsoap", 1024, RE_JOB, "re", rerun=True)  # the rerun's output arrives: U8 = 1024
    code, v, line, path = run_stage(P, w, tmp_path / "b", capsys, 2, FIRST + [*U8_JOBS.values(), RE_JOB],
                                    out=tmp_path / "o2")
    assert code == 0 and line == "P5: COMPLETE" and v["u8"]["value"] == 1024


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "CONFIGURING"])
def test_rr2_rerun_job_not_ended(P, tmp_path, capsys, state):
    """Re-review item 2: a rerun job that has not ended (sacct State) is waited for (HOLD, decide name, no key)."""
    w = World(P, tmp_path)
    w.first(status={("muon", 4096): "stopped_cap"})
    w.decide(**{f"rerun_{rid_of(w, 'muon', 4096)}": "approved"})
    w.run("muon", 4096, RE_JOB, "re", status="none", rerun=True, state=state)
    code, v, line, path = stage1(P, w, tmp_path, capsys, [RE_JOB])
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and v["missing"] == []
    assert f"rerun job {RE_JOB} is {state}: its outputs are not final in --in-dir yet" in line


@pytest.mark.parametrize("decided, expected", [(None, (1, "P5 stage 1: HOLD")),
                                              ("declined", (0, "P5 stage 1: U at 8x: not run: incomplete")),
                                              ("approved", None)])
def test_rr2_rerun_job_ended_without_a_ledger(P, tmp_path, capsys, decided, expected):
    """Re-review item 2: a rerun job that ended (CANCELLED) without a ledger is an incomplete rerun (p4_check.classify
    'no ledger'): its cell waits for rerun_<the rerun's run_id>; declined: not run: incomplete; approved would be a
    second rerun: exit 3 (sec. 10 Q3)."""
    w = World(P, tmp_path, extra={4096: 0.0})
    w.first(status={("muon", 4096): "stopped_cap"})
    first, second = rid_of(w, "muon", 4096), rid_of(w, "muon", 4096, RE_JOB, rerun=True)
    w.run("muon", 4096, RE_JOB, "re", status="none", rerun=True, state="CANCELLED by 12345")
    w.decide(**{f"rerun_{first}": "approved", **({f"rerun_{second}": decided} if decided else {})})
    if decided == "approved":
        with pytest.raises(P.ScriptError, match=re.escape(f"second rerun of {first} (spec 5-1 does not define")):
            stage1(P, w, tmp_path, capsys, [RE_JOB])
        return
    code, v, line, _ = stage1(P, w, tmp_path, capsys, [RE_JOB])
    assert (code, line[:len(expected[1])]) == expected
    if decided is None:
        assert f"decisions needed: rerun_{second}" in line and f"no ledger, job {RE_JOB} CANCELLED by 12345" in line


@pytest.mark.parametrize("state, has_ledger, waits", [("RUNNING", False, True), ("CANCELLED", False, False),
                                                      ("COMPLETED", True, False)])
def test_rr2_exploratory_rerun_in_stage_2(P, tmp_path, capsys, state, has_ledger, waits):
    """Re-review item 2: an exploratory rerun whose job has not ended makes stage 2 wait (DECIDE); one that ended
    without a ledger is recorded only (no hold)."""
    w = World(P, tmp_path)
    w.first(status={("soap", 4096): "diverged"})
    w.decide(**{f"rerun_{rid_of(w, 'soap', 4096)}": "approved"})
    assert stage1(P, w, tmp_path, capsys)[0] == 0
    w.u8(1024)
    w.run("soap", 4096, RE_JOB, "re", status="complete" if has_ledger else "none", rerun=True, state=state)
    code, v, line, path = stage2(P, w, tmp_path, capsys, [*U8_JOBS.values(), RE_JOB])
    rr = rid_of(w, "soap", 4096, RE_JOB, rerun=True)
    assert {r["run_id"]: r["role"] for r in v["runs"]}[rr] == "exploratory"
    if waits:
        assert code == 1 and path.name.startswith("p5_verdict_decide_") and line.startswith("P5: USER DECISION NEEDED")
        assert f"exploratory rerun job {RE_JOB} is RUNNING" in line
    else:
        assert code == 0 and line == "P5: COMPLETE" and (rr in v["step2"]) == has_ledger


# ----------------------------------------------------------------------------- spec 5-1 sec. 11: re-review of 91051fd

def test_rr3_running_first_job_with_its_start_ledger(P, tmp_path, capsys):
    """Item 1 (b): a first job copied while it runs (RUNNING, the ledger with status running) is waited for (hold,
    no key, decide name), not classed incomplete with a rerun_ question."""
    w = World(P, tmp_path)
    w.first()
    rid = w.run("muon", 4096, FIRST_JOBS[("muon", 4096)], "first", status="running", state="RUNNING")
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: HOLD")
    assert f"job {FIRST_JOBS[('muon', 4096)]} is RUNNING: its outputs are not final in --in-dir yet" in line
    assert v["missing"] == [] and f"rerun_{rid}" not in line and "decisions needed" not in line


def test_rr3_running_rerun_of_an_incomplete_run(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first(status={("muon", 4096): "stopped_cap"})
    w.decide(**{f"rerun_{rid_of(w, 'muon', 4096)}": "approved"})
    rr = w.run("muon", 4096, RE_JOB, "re", status="running", rerun=True, state="RUNNING")
    code, v, line, path = stage1(P, w, tmp_path, capsys, [RE_JOB])
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and v["missing"] == []
    assert f"rerun job {RE_JOB} is RUNNING: its outputs are not final in --in-dir yet" in line
    assert f"rerun_{rr}" not in line


def test_rr3_running_u8x_rerun(P, tmp_path, capsys):
    w = World(P, tmp_path)
    w.first()
    stage1(P, w, tmp_path, capsys)
    rids = w.u8(1024, status={"klsoap": "stopped_cap"})
    w.decide(**{f"rerun_{rids['klsoap']}": "approved"})
    w.run("klsoap", 1024, RE_JOB, "re", status="running", rerun=True, state="RUNNING")
    code, v, line, path = stage2(P, w, tmp_path, capsys, [*U8_JOBS.values(), RE_JOB])
    assert code == 1 and path.name.startswith("p5_verdict_decide_") and line.startswith("P5: USER DECISION NEEDED")
    assert f"rerun job {RE_JOB} is RUNNING" in line and v["missing"] == []


def test_rr3_running_exploratory_rerun(P, tmp_path, capsys):
    """Item 1 (a): an exploratory rerun copied while it runs (its ledger says running) makes stage 2 wait; before, stage
    2 wrote COMPLETE under the final name."""
    w = World(P, tmp_path)
    w.first(status={("soap", 4096): "diverged"})
    w.decide(**{f"rerun_{rid_of(w, 'soap', 4096)}": "approved"})
    stage1(P, w, tmp_path, capsys)
    w.u8(1024)
    w.run("soap", 4096, RE_JOB, "re", status="running", rerun=True, state="RUNNING")
    code, v, line, path = stage2(P, w, tmp_path, capsys, [*U8_JOBS.values(), RE_JOB])
    assert code == 1 and path.name.startswith("p5_verdict_decide_")
    assert f"exploratory rerun job {RE_JOB} is RUNNING: its outputs are not final in --in-dir yet" in line


@pytest.mark.parametrize("state", ["WEIRD", "", "STAGE_OUT"])
def test_rr3_unknown_or_empty_state_exit_3(P, tmp_path, capsys, state):
    """Item 2: only the end states and the states of a job that has not ended are read; anything else is exit 3."""
    w = World(P, tmp_path)
    w.first()
    job = FIRST_JOBS[("soap", 256)]
    w.sacct = [x if not x.startswith(f"{job}|") else f"{job}|exp01-P5-soap-B256|{state}|0:0|01:50:00|w001"
               for x in w.sacct]
    w.write_sacct()
    with pytest.raises(P.ScriptError, match=re.escape(f"sacct State {state!r} is neither an end state")):
        stage1(P, w, tmp_path, capsys)


@pytest.mark.parametrize("state", ["BOOT_FAIL", "DEADLINE", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED",
                                   "TIMEOUT", "FAILED", "CANCELLED by 4242"])
def test_rr3_end_states(P, tmp_path, capsys, state):
    """Item 2: a cut first run (stopped_cap) of a job in any end state is incomplete and waits for rerun_."""
    w = World(P, tmp_path)
    w.first()
    rid = w.run("muon", 4096, FIRST_JOBS[("muon", 4096)], "first", status="stopped_cap", state=state)
    code, v, line, _ = stage1(P, w, tmp_path, capsys)
    assert code == 1 and v["missing"] == [f"rerun_{rid}"]


def test_rr3_exit_0_line_without_a_ledger_exit_3(P, tmp_path, capsys):
    """Item 3: the log says the training ended with exit 0 but the ledger is not in the copy: exit 3. A run that never
    started, or ended with another code, stays incomplete (the tests above)."""
    w = World(P, tmp_path)
    rids = w.first(status={("klsoap", 4096): "failed"})
    (w.in_dir / "ledger" / f"{rids[('klsoap', 4096)]}.json").unlink()  # 'run 1 ... exit 1' and no ledger: incomplete
    code, v, line, _ = stage1(P, w, tmp_path / "a", capsys, out=tmp_path / "a_out")
    assert code == 1 and v["missing"] == [f"rerun_{rids[('klsoap', 4096)]}"]
    (w.in_dir / "ledger" / f"{rids[('adamw', 4096)]}.json").unlink()
    with pytest.raises(P.ScriptError, match=re.escape("exit 0' but ledger/")):
        stage1(P, w, tmp_path, capsys)


# ----------------------------------------------------------------------------- spec 5-1 sec. 11: re-review of f728960

@pytest.mark.parametrize("state, rows, log", [("PENDING", 0, False), ("RUNNING", 20, True), ("RUNNING", 24, True)])
def test_rr4_s1_job_not_ended(P, tmp_path, capsys, state, rows, log):
    """An approved s1 job that has not ended is waited for before its commit check: a hold without a key, its rows
    not used (even all 24), no failed check (before: 'no commit line' and the ask-the-user text for a pending job
    without a log, and the 24 rows of a running job used)."""
    w = World(P, tmp_path)
    w.first(step1={("adamw", 256): "partial"})
    rid = rid_of(w, "adamw", 256)
    w.decide(**{f"s1_{rid}": "approved"})
    w.s1("adamw", rid, rows=rows, state=state, log=log)
    code, v, line, path = stage1(P, w, tmp_path, capsys, [S1_JOB])
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and line.startswith("P5 stage 1: HOLD")
    assert f"s1 job {S1_JOB} is {state}: its rows are not final in --in-dir yet" in line
    assert v["checks"]["failed"] == {} and v["missing"] == [] and v["step1"] is None
    assert P.NO_RESOLUTION not in line and "no commit line" not in line


def test_rr4_first_job_running_its_step_1(P, tmp_path, capsys):
    """A B = 256 first job in its step-1 evaluation (training done, ledger complete, 20 rows so far, RUNNING) is held
    without a key; no s1_ decision is asked."""
    w = World(P, tmp_path)
    w.first()
    job = FIRST_JOBS[("adamw", 256)]
    w.run("adamw", 256, job, "first", step1="partial", state="RUNNING")
    code, v, line, path = stage1(P, w, tmp_path, capsys)
    assert code == 1 and path.name.startswith("p5_stage1_decide_") and v["missing"] == []
    assert f"job {job} is RUNNING: its outputs are not final in --in-dir yet" in line and "s1_" not in line
