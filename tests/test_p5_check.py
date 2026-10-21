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
    real = dict(make_figures=P.make_figures, committed=P.committed)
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

    def step1_rows(self, m, rid, base=None):
        N = TABLE[256][3]
        base = base or (lambda u: self.normal(m, 256, u))
        out = []
        for k in (3, 5, 10):
            for s in SETTINGS:
                size, prec = s.split()
                out.append(dict(run_id=rid, step=k * N, size=size, eval_seqs=11791 if size == "all" else int(size),
                                precision=prec, compile=False, tf32=prec == "bf16", ckpt_index=k,
                                loss=base(k * N) + OFFSET[s] + self.bumps.get((m, k, s), 0.0)))
        return out

    def job(self, job, name, lines, elapsed="01:50:00"):
        log = self.in_dir / "slurm" / f"{name}-{job}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join([f"job {job} on w001, commit {COMMIT}", *lines]) + "\n")
        self.sacct.append(f"{job}|{name}|COMPLETED|0:0|{elapsed}|w001")
        self.write_sacct()

    def run(self, m, b, job, kind, status="complete", curve=None, step1="full", rerun=False, end=None):
        """One training job: ledger, curve, gradient norms, step-1 rows (B = 256) and job log. status: complete,
        diverged, stopped_cap, failed or none (the job stopped before the run)."""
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
            np.save(self.in_dir / "ckpt" / rid / "grad_norms.npy", norms)
            rec = {k: f"value of {k}" for k in self.T.REQUIRED_AT_START}
            rec.update(run_id=rid, protocol_revision=COMMIT, method=m, global_sequences=b, slurm_job_id=job,
                       status=status, horizon_steps=S, grad_norms_first_step=1, nonfinite_fields=[], clip_norm=TAU,
                       clipping=True, clip_count=int((norms > TAU).sum()), clip_rate=0.0,
                       estimated_gpu_hours=float(row["est_gpu_h"]), hard_gpu_hour_cap=float(row["cap_gpu_h"]),
                       klsoap_clamp_fraction_mean=0.25 if m == "klsoap" else None,
                       failure_reason=None if status == "complete" else f"{status} at step {end}",
                       final_val_loss_full_fp32=loss(S) - 0.01 if status == "complete" else None,
                       throughput=dict(steps_done=end, first_train_loss=10.9, final_train_loss=loss(end),
                                       peak_vram_reserved_gb=30.0))
            write_json(self.in_dir / "ledger" / f"{rid}.json", rec)
            lines += [self.cmd_line(m, b, tag, row), f"run 1 {tag} {m} exit {1 if status == 'failed' else 0}"]
        if b == 256 and kind in ("first", "re") and status != "none":
            rows = self.step1_rows(m, rid)
            if step1 == "full":
                write_jsonl(self.in_dir / f"step1_{job}.jsonl", rows)
                lines += ["cmd step1 x", "step1 exit 0"]
            elif step1 == "partial":
                write_jsonl(self.in_dir / f"step1_{job}.jsonl", rows[:20])
                lines += ["cmd step1 x", "step1 exit 1"]
        self.job(job, self.R.job_name(kind, m, b), lines)
        return rid

    def first(self, status=None, curves=None, step1=None):
        return {(m, b): self.run(m, b, FIRST_JOBS[(m, b)], "first", (status or {}).get((m, b), "complete"),
                                 (curves or {}).get((m, b)), (step1 or {}).get((m, b), "full"))
                for m in METHODS for b in (256, 4096)}

    def u8(self, U, status=None, curves=None):
        return {m: self.run(m, U, U8_JOBS[m], "u8x", (status or {}).get(m, "complete"), (curves or {}).get(m))
                for m in METHODS}

    def s1(self, m, rid, job=S1_JOB, rows=24):
        write_jsonl(self.in_dir / f"step1_{job}.jsonl", self.step1_rows(m, rid)[:rows])
        self.job(job, f"exp01-P5-s1-{m}", ["cmd step1 x", "step1 exit 0"], "00:30:00")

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
        assert (v["step4"] is None) == (answer == "no")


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
    assert code == 1 and path.name.startswith("p5_verdict_decide_") and crit["1"]["verdict"] != "PASS"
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
