"""Spec 14-3 sec. 9 (exp03 TODO12 stage 2): the reference values, the stage 2 verdicts (track3_cmp_s2_check.py), the
training ledger (track3_cmp_ledger.py train-*), the record check (track3_cmp_run_check.py), the training job and the
stage 2 submit script (DRY_RUN and stand-ins for Slurm), and the W&B upload of a training run; also that the files
spec 14-3 sec. 1 and 2 keep are unchanged. CPU only, no GPU, no network.

The lr schedule the record check is compared with is the copies' own set_hparams, taken from the files and run here."""
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_run_check as RC  # noqa: E402
import track3_cmp_s2_check as S2  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import upload_track3_cmp_wandb as UW  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
CW, CH = REPO / "scripts" / "track3_cmp_w.py", REPO / "scripts" / "track3_cmp_h.py"
C40 = "c" * 40
VERSIONS = dict(torch="2.14.0+cu130", cuda="13.0", triton="3.5.0", python="3.12.14")


def between(path, start, end):
    text = Path(path).read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])


# ----------------------------------------------------------------------------- 0. the files spec 14-3 keeps

SEC1 = {  # spec 14-3 sec. 1, written out again here
    "scripts/track3_cmp_w.py": "fce8b6d80d8908ca49d852a2719b89f97d0953960511d425ede0e4345113a414",
    "scripts/track3_cmp_h.py": "965cd44233802e45d8f9a6a9124dc3ed6bc1edf44417056d1669b580522794aa",
    "scripts/track3_cmp_common.py": "c9e88a13f83d820e7ae11c21dce356f0d23d8233bf6ab8ed8ea22cdd102d4ea3",
    "scripts/track3_cmp_hparams.py": "4d8c38950c3142851ebe1645783d1a571229fe97cb238c0c16cd67d457eea67a",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
}


TABLE = "scripts/track3_cmp_hparams.py"


@pytest.mark.parametrize("rel", sorted(SEC1))
def test_sec1_files_keep_their_sha256(rel):
    # spec 14-4 sec. 9, 2.1: the table now has stage 3's rows (TRAIN_CODE_SHA256_S3); the other six are stage 2's
    want = CL.TRAIN_CODE_SHA256_S3[rel] if rel == TABLE else SEC1[rel]
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == want


def test_train_code_sha256_is_sec1():
    assert CL.TRAIN_CODE_SHA256 == SEC1
    # spec 14-4 sec. 9, 2.2: this tree passes stage 3's table, and stage 2's differs only by the table
    assert all(ok for *_, ok in CL.train_code_check(3))
    assert [rel for rel, *_, ok in CL.train_code_check(2) if not ok] == [TABLE]


def stage2_table():
    """scripts/track3_cmp_hparams.py as stage 2 ran it, the file of 807b2e2 (spec 14-4 sec. 9, 2.4 and 2.6); its SHA-256
    is SEC1's."""
    data = subprocess.run(["git", "-C", str(REPO), "show", f"807b2e2:{TABLE}"], capture_output=True,
                          check=True).stdout
    assert hashlib.sha256(data).hexdigest() == SEC1[TABLE]
    return data


def stage2_code(root):
    """root with the files train_start_record reads (the seven of TRAIN_CODE_SHA256, the copies, CL.CODE): copies of
    today's, except the table, which is stage 2's (spec 14-4 sec. 9, 2.6)."""
    for rel in dict.fromkeys((*CL.TRAIN_CODE_SHA256, *CL.COPIES.values(), *CL.CODE)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, root / rel)
    (root / TABLE).write_bytes(stage2_table())
    return root


KEPT = tuple(p for p in SEC1 if p != TABLE) + (  # spec 14-4 sec. 9, 2.3: the table and test_cmp_s1.py are changed
    "experiments/exp03_track3_baseline/todo12_s1_check.sbatch", "experiments/exp03_track3_baseline/todo12_s1_submit.sh",
    "scripts/track3_cmp_s1_check.py", "scripts/track3_sweep_check.py",
    "scripts/track3_ledger.py", "scripts/track3_log.py", "scripts/track3_sweep_ledger.py", "CLAUDE.md",
    "third_party/modded_nanogpt/SHA256SUMS", "third_party/modded_nanogpt/SOURCE.md")


@pytest.mark.parametrize("rel", KEPT)
def test_sec2_files_are_not_changed_in_the_tree(rel):
    out = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", rel], capture_output=True, text=True,
                         check=True).stdout
    assert out == ""


# ----------------------------------------------------------------------------- 1. the reference values

def source_md_logs():
    """[(path, SHA-256 of the whole log)] of SOURCE.md's #36 and #37 log lines, in its order."""
    text = (REPO / "third_party" / "modded_nanogpt" / "SOURCE.md").read_text()
    return re.findall(r"^  - `(records/track_3_optimization/results/[^`]+\.txt)` \(SHA-256 of the whole log: "
                      r"`([0-9a-f]{64})`\)$", text, re.M)


def test_reference_means_are_the_means_of_the_10_values():
    assert S2.REFERENCE["muonw"]["mean"] == Fraction(3278659, 1000000)
    assert S2.REFERENCE["muonh"]["mean"] == Fraction(655727, 200000)
    for m, ref in S2.REFERENCE.items():
        vals = [Fraction(v) for _, _, v in ref["logs"]]
        assert len(vals) == 10 and sum(vals) / 10 == ref["mean"], m
    S2.check_reference()
    # spec 14-3 sec. 8's table, written out again here
    assert [v for *_, v in S2.REFERENCE["muonw"]["logs"]] == [
        "3.27722", "3.27941", "3.27699", "3.28091", "3.27822", "3.28034", "3.27873", "3.27932", "3.27720", "3.27825"]
    assert [v for *_, v in S2.REFERENCE["muonh"]["logs"]] == [
        "3.27796", "3.27833", "3.27826", "3.27747", "3.28087", "3.27716", "3.28056", "3.27945", "3.27802", "3.27827"]


def test_reference_logs_and_sha256_are_those_of_source_md():
    found = source_md_logs()
    for m, ref in S2.REFERENCE.items():
        mine = [(f"{ref['folder']}/{f}", sha) for f, sha, _ in ref["logs"]]
        assert mine == [x for x in found if x[0].startswith(ref["folder"] + "/")], m


LOCAL_MODDED = Path.home() / "Documents" / "modded-nanogpt-4ea6b93"


@pytest.mark.skipif(not LOCAL_MODDED.is_dir(), reason="no local clone of Modded-NanoGPT 4ea6b93")
def test_reference_values_read_again_from_the_20_logs():
    for ref in S2.REFERENCE.values():
        for f, sha, v in ref["logs"]:
            data = (LOCAL_MODDED / ref["folder"] / f).read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha
            lines = [x for x in data.decode().splitlines() if x.startswith("step:3250/3250 val_loss:")]
            assert len(lines) == 1 and lines[0].split()[1] == f"val_loss:{v}"


def test_the_bounds_of_todo12_md():
    """todo12.md stage 2 "参照値": a mean passes above 3.2760259 and below 3.2812921 (MuonW), 3.2760019 and 3.2812681
    (MuonH); the half width 0.0026331...; MuonH's mean 3.27600 fails."""
    w, h = S2.REFERENCE["muonw"]["mean"], S2.REFERENCE["muonh"]["mean"]
    for ref, lo, hi in ((w, "3.2760259", "3.2812921"), (h, "3.2760019", "3.2812681")):
        step = Fraction(1, 10**7)
        assert S2.passes(Fraction(lo) + step - ref) and not S2.passes(Fraction(lo) - step - ref)
        assert S2.passes(Fraction(hi) - step - ref) and not S2.passes(Fraction(hi) + step - ref)
    assert not S2.passes(Fraction("3.27600") - h)


# ----------------------------------------------------------------------------- 2. the stage 2 verdicts

EST = datetime.timezone(datetime.timedelta(hours=-5))
T0 = datetime.datetime(2026, 11, 5, tzinfo=EST).timestamp()  # the synthetic runs start at T0 + 60 s x their job id


def at(seconds):
    """The time T0 + seconds as invalidate writes invalidated_at (now_text: with its offset)."""
    return datetime.datetime.fromtimestamp(T0 + seconds, EST).isoformat(timespec="seconds")


def times(job, over):
    """start_epoch and start_time (T0 + 60 s x the job id), end_time an hour later, and for a ledger marked invalid an
    invalidated_at 30,000 s after its start, unless over has them."""
    out = dict(start_epoch=T0 + 60 * int(job), start_time=at(60 * int(job)), end_time=at(60 * int(job) + 3600))
    if over.get("invalid"):
        out["invalidated_at"] = at(60 * int(job) + 30_000)
    return out


def s2_ledger(d, method, seed, job, text="3.27866", slurm="job output\n", **over):
    """A stage 2 ledger in d, with its run directory under d/runs and its job's Slurm output under d/repo/logs (no step
    K line unless slurm says so; None: no Slurm output)."""
    rid = CL.train_run_id(2, "repro", method, 524288, 3250, seed, str(job))
    work = d / "runs" / f"exp03-todo12-s2-repro_j{job}" / "run"
    work.mkdir(parents=True, exist_ok=True)
    if slurm is not None:
        (d / "repo" / "logs").mkdir(parents=True, exist_ok=True)
        (d / "repo" / "logs" / f"exp03-todo12-s2-repro-{job}.out").write_text(slurm)
    rec = dict(
        experiment="exp03", todo="todo12", stage=2, test="repro", role="step6_muoncmp_s2_repro", run_id=rid,
        job_id=str(job), job_name="exp03-todo12-s2-repro", work_dir=str(work), sweep_out=str(work / "sweep"),
        cmp_method=method, pair=CL.PAIR_OF[method], setting="rec", cluster="bridges2",
        batch_tokens=524288, train_steps=3250, seed=seed, mu=None, lr_mult=1.0, record_matrix=True, save_steps=[],
        code_sha256=dict(CL.TRAIN_CODE_SHA256, **{"scripts/track3_log.py": "x" * 64}), code_in_log_matches=True,
        run_check_ok=True, run_check_note=None, tree_changed=False, head_after=None, status="complete", diverged=False,
        final_step=3250, final_val_loss_text=text, final_val_loss=float(text), matrix_rows=3250, wandb_status="ok",
        wandb_url=f"https://wandb.ai/hasegawa01-allegheny-college/soap-cbs/runs/{rid}",
        elapsed_s=4100.0, step_seconds=1.106, gpu_memory_used_max_mib=40000, commit=C40, retry_of=None,
        val_curve=[[0, "10.82583"], [3250, text]], **times(job, over))
    rec.update(over)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{rid}.json"
    path.write_text(json.dumps(rec))
    return path


def s2check(d):
    """track3_cmp_s2_check.check with the Slurm outputs of s2_ledger."""
    return S2.check(d, repo=d / "repo")


def six(d, w=("3.27866",) * 3, h=("3.27864",) * 3):
    for k, (m, vals) in enumerate((("muonw", w), ("muonh", h))):
        for s, v in enumerate(vals):
            s2_ledger(d, m, s, 100 + 10 * k + s, v)


def test_verdicts_pass_and_the_pairs(tmp_path):
    six(tmp_path)
    out = s2check(tmp_path)
    for m in S2.METHODS:
        assert out["verdicts"][m]["verdict"] == "pass" and out["machinery"][m]["verdict"] == "pass"
    assert Fraction(out["verdicts"]["muonw"]["mean"]) == Fraction("3.27866")
    assert Fraction(out["verdicts"]["muonw"]["diff"]) == Fraction(1, 1000000)
    assert out["pairs"] == dict(w=dict(method="muonw", j1="pass", j3="pass", to_stage3=True),
                                h=dict(method="muonh", j1="pass", j3="pass", to_stage3=True))
    assert len(out["judged_runs"]) == 6 and out["excluded_runs"] == []
    assert all(len(r["ledger_sha256"]) == 64 for r in out["judged_runs"])
    assert out["judged_commits"] == dict(commits=[C40], all_same=True)  # R13, recorded only
    rec = out["recorded_only"]["muonw"]
    assert rec["std_n_minus_1"] == 0.0 and all(r["within_record_range"] for r in rec["runs"])
    assert rec["runs"][0]["val_curve"] == [[0, "10.82583"], [3250, "3.27866"]]


@pytest.mark.parametrize("vals, side", [(("3.2815", "3.2815", "3.2815"), "high"), (("3.2759", "3.2760", "3.2758"),
                                                                                    "low")])
def test_verdicts_fail_on_either_side(tmp_path, vals, side):
    six(tmp_path, w=vals)
    out = s2check(tmp_path)
    v = out["verdicts"]["muonw"]
    assert v["verdict"] == "fail" and v["statistic"] >= 0.004 and (v["diff_float"] > 0) == (side == "high")
    assert out["pairs"]["w"]["to_stage3"] is False and out["pairs"]["h"]["to_stage3"] is True
    assert out["machinery"]["muonw"]["verdict"] == "pass"  # J3 does not depend on the value


def test_the_comparison_at_exactly_0_004_fails():
    """The statistic is exactly 0.004 when diff^2 = (1/250)^2 x 13/30: below_threshold gets that square."""
    at = Fraction(1, 250) ** 2 * Fraction(13, 30)
    assert S2.below_threshold(at) is False
    assert S2.below_threshold(at - Fraction(1, 10**30)) is True
    assert S2.below_threshold(at + Fraction(1, 10**30)) is False
    # the float shown agrees
    assert abs(S2.statistic(Fraction(2633, 1000000)) - 2633e-6 / (13 / 30) ** 0.5) < 1e-15


def test_verdicts_incomplete(tmp_path):
    s2_ledger(tmp_path, "muonw", 0, 100)
    s2_ledger(tmp_path, "muonw", 1, 101)
    out = s2check(tmp_path)
    assert out["verdicts"]["muonw"]["verdict"] == "incomplete" and out["verdicts"]["muonw"]["seeds_judged"] == [0, 1]
    assert out["machinery"]["muonw"]["verdict"] == "incomplete"
    assert out["verdicts"]["muonh"]["verdict"] == "incomplete" and out["machinery"]["muonh"]["runs"] == []
    assert out["pairs"]["w"]["to_stage3"] is False


@pytest.mark.parametrize("bad", [
    dict(diverged=True, status="failed", final_step=1500, final_val_loss_text=None, run_check_ok=False),
    dict(run_check_ok=False, run_check_note="1 lr value differs"),
])
def test_verdicts_stopped_even_when_a_retry_completed(tmp_path, bad):
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 1, 99, **bad)  # an earlier run of seed 1; seed 1 has a complete run (job 101)
    out = s2check(tmp_path)
    v = out["verdicts"]["muonw"]
    assert v["verdict"] == "stopped" and [x["run_id"] for x in v["stopped_by"]] == [
        CL.train_run_id(2, "repro", "muonw", 524288, 3250, 1, "99")]
    assert out["verdicts"]["muonh"]["verdict"] == "pass" and out["pairs"]["w"]["to_stage3"] is False
    assert len(out["judged_runs"]) == 6
    # R15 (D5): the 3 judged runs are all there and hold every item, yet J3 follows J1
    assert out["machinery"]["muonw"]["verdict"] == "incomplete" and out["machinery"]["muonw"]["failed"] == []
    assert out["machinery"]["muonh"]["verdict"] == "pass"


def test_a_time_limited_run_does_not_stop(tmp_path):
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 1, 99, status="failed", stopped_cap=True, final_step=3000, final_val_loss_text=None,
              run_check_ok=False)
    out = s2check(tmp_path)
    assert out["verdicts"]["muonw"]["verdict"] == "pass"
    assert [x["reasons"][0] for x in out["excluded_runs"]] == ["status 'failed', not complete"]


NOT_JUDGED = [
    (dict(invalid=True, invalid_reason="test"), "marked invalid"),
    (dict(status="failed"), "status"), (dict(cluster="anvil"), "cluster"), (dict(mu=0.9), "mu"),
    (dict(lr_mult=2.0), "lr_mult"), (dict(save_steps=[1625]), "save_steps"), (dict(record_matrix=False), "record"),
    (dict(code_sha256={**CL.TRAIN_CODE_SHA256, "scripts/track3_cmp_h.py": "0" * 64}), "code_sha256"),
    (dict(tree_changed=True, head_after="d" * 40), "tree_changed"), (dict(code_in_log_matches=False), "code_in_log"),
    (dict(setting="dang"), "setting"), (dict(batch_tokens=262144), "batch_tokens"), (dict(train_steps=3000), "train"),
]


@pytest.mark.parametrize("over, why", NOT_JUDGED)
def test_runs_not_judged(tmp_path, over, why):
    """A run that is not judged is left out with its reason. Here it never reached step K, so the method is judged on
    the other 3; test_a_run_that_reached_step_k_but_is_not_judged has the same runs at step K."""
    six(tmp_path)
    path = s2_ledger(tmp_path, "muonh", 2, 999, "3.40000", **dict(over, final_step=1500, final_val_loss_text=None,
                                                                   final_val_loss=None))
    out = s2check(tmp_path)
    rid = json.loads(path.read_text())["run_id"]
    assert rid not in [r["run_id"] for r in out["judged_runs"]]
    assert any(why in reason for x in out["excluded_runs"] if x["run_id"] == rid for reason in x["reasons"])
    assert out["verdicts"]["muonh"]["verdict"] == "pass"
    assert out["step_k_not_judged"] == [] and out["invalid_step_k_or_diverged"] == []


@pytest.mark.parametrize("over, why", NOT_JUDGED)
def test_a_run_that_reached_step_k_but_is_not_judged(tmp_path, over, why):
    """Spec 14-3 revision 2, R4 (valid), and revision 3, R14 (invalid, marked after the judged runs started): a run of
    the method that reached step K and is not judged makes the method incomplete, whatever its value; the run and why
    are written, and J3 is incomplete too (R15)."""
    six(tmp_path)
    path = s2_ledger(tmp_path, "muonh", 2, 999, "3.40000", **over)  # a later run of muonh seed 2 at step K
    out = s2check(tmp_path)
    rid = json.loads(path.read_text())["run_id"]
    v = out["verdicts"]["muonh"]
    assert v["verdict"] == "incomplete" and v["seeds_judged"] == [0, 1, 2] and "mean" not in v
    assert any(why in reason for x in out["excluded_runs"] if x["run_id"] == rid for reason in x["reasons"])
    key, rule = ("invalid_step_k_or_diverged", "R14") if "invalid" in over else ("step_k_not_judged", "R4")
    assert [x["run_id"] for x in out[key]] == [rid] and any(rule in w for w in v["incomplete_because"])
    assert out["verdicts"]["muonw"]["verdict"] == "pass" and out["pairs"]["h"]["to_stage3"] is False
    assert out["machinery"]["muonh"]["verdict"] == "incomplete" and len(out["machinery"]["muonh"]["runs"]) == 3


@pytest.mark.parametrize("source", ["ledger_step", "ledger_text", "log", "metrics", "metrics_cut", "slurm"])
def test_step_k_is_seen_in_any_record_of_the_run(tmp_path, source):
    """R4 and R8: a run reached step K if any of its records says so, not only its ledger."""
    six(tmp_path)
    base = dict(status="running", final_step=None, final_val_loss_text=None, final_val_loss=None, diverged=None,
                run_check_ok=None)
    over = dict(base)
    if source.startswith("ledger"):  # a ledger train-finish ended as failed, with the record check passed
        over.update(status="failed", run_check_ok=True)
        over.update(final_step=3250) if source == "ledger_step" else over.update(final_val_loss_text="3.27000")
    path = s2_ledger(tmp_path, "muonw", 1, 200, slurm="step:3250/3250 val_loss:3.27000 train_time:1.000s "
                     "step_avg:1.00ms\n" if source == "slurm" else "job output\n", **over)
    rec = json.loads(path.read_text())
    if source == "log":
        k_line(rec)
    if source.startswith("metrics"):
        val_log(rec, {0: "10.80000", 125: "4.50000"})
        row = json.dumps(dict(kind="eval", step=3250, tokens=3250 * 524288, val_loss=3.27, train_time_s=1.0))
        with open(Path(rec["sweep_out"]) / "metrics.jsonl", "a") as f:
            f.write(row + "\n" if source == "metrics" else row[:30])  # a line cut off by a stopped job
    out = s2check(tmp_path)
    assert out["verdicts"]["muonw"]["verdict"] == "incomplete"
    assert [x["run_id"] for x in out["step_k_not_judged"]] == [rec["run_id"]]
    # nowhere: the method is judged on its other runs
    path.unlink()
    s2_ledger(tmp_path, "muonw", 1, 201, **base)
    assert s2check(tmp_path)["verdicts"]["muonw"]["verdict"] == "pass"


def test_what_the_check_needs_and_cannot_read_stops_it(tmp_path):
    """R4, R9 and R14 read the runs' files; a run directory or a Slurm output that is not there stops the check."""
    six(tmp_path)
    over = dict(status="failed", final_step=1500, final_val_loss_text=None, final_val_loss=None)
    s2_ledger(tmp_path, "muonw", 1, 200, slurm=None, **over)
    with pytest.raises(S2.S2Error, match="whether it reached step 3250 cannot be told.*Slurm output"):
        s2check(tmp_path)
    s2_ledger(tmp_path, "muonw", 1, 200, **over)
    shutil.rmtree(tmp_path / "runs" / "exp03-todo12-s2-repro_j200")
    with pytest.raises(S2.S2Error, match="whether it reached step 3250 cannot be told.*is not there"):
        s2check(tmp_path)
    # step K is seen in the ledger, but whether the log of this run that is not complete has NaN cannot be told (R9)
    s2_ledger(tmp_path, "muonw", 1, 200, **dict(over, final_step=3250))
    shutil.rmtree(tmp_path / "runs" / "exp03-todo12-s2-repro_j200")
    with pytest.raises(S2.S2Error, match="Track 3 log has NaN or Inf cannot be told"):
        s2check(tmp_path)


def test_duplicates_the_smallest_job_id_is_judged(tmp_path, monkeypatch):
    """Spec 14-3 revision 2, R3: of two judged runs of one method and seed, the smaller job id is judged, whatever the
    values; the other is left out as a duplicate (no error)."""
    six(tmp_path)  # muonh seed 0 is job 110
    later = s2_ledger(tmp_path, "muonh", 0, 200, "3.27000")
    out = s2check(tmp_path)
    rid = json.loads(later.read_text())["run_id"]
    assert [x["reasons"] for x in out["excluded_runs"] if x["run_id"] == rid] == [[
        f"duplicate: {CL.train_run_id(2, 'repro', 'muonh', 524288, 3250, 0, '110')} of the same method and seed has the "
        "smaller job id and is judged (spec 14-3 revision 2 R3)"]]
    assert Fraction(out["verdicts"]["muonh"]["mean"]) == Fraction("3.27864") and len(out["judged_runs"]) == 6
    assert out["step_k_not_judged"] == []  # a duplicate is not a run that reached step K and was left unjudged
    # an earlier duplicate is judged instead of job 110, and its value is the one used
    s2_ledger(tmp_path, "muonh", 0, 50, "3.28000")
    out = s2check(tmp_path)
    judged = {(r["method"], r["seed"]): r["job_id"] for r in out["judged_runs"]}
    assert judged[("muonh", 0)] == "50"
    assert Fraction(out["verdicts"]["muonh"]["mean"]) == (Fraction("3.28000") + 2 * Fraction("3.27864")) / 3
    monkeypatch.setattr(S2, "stage2_queue", lambda: [])
    out_path = tmp_path / "out" / "s2.json"
    assert S2.main(["--ledger-dir", str(tmp_path), "--out", str(out_path)]) == 0  # no longer an error


@pytest.mark.parametrize("over, item", [(dict(wandb_status="failed"), "wandb_status"),
                                        (dict(matrix_rows=3249), "matrix_rows")])
def test_machinery_fails(tmp_path, over, item):
    six(tmp_path)
    (tmp_path / f"{CL.train_run_id(2, 'repro', 'muonh', 524288, 3250, 1, '111')}.json").unlink()
    s2_ledger(tmp_path, "muonh", 1, 111, "3.27864", **over)
    out = s2check(tmp_path)
    j = out["machinery"]["muonh"]
    assert j["verdict"] == "fail" and item in j["failed"][0]["items"][0]
    assert out["verdicts"]["muonh"]["verdict"] == "pass"  # J1 passes, J3 does not
    assert out["pairs"]["h"] == dict(method="muonh", j1="pass", j3="fail", to_stage3=False)


def test_machinery_function_on_each_condition():
    """j3 itself, on runs given to it: a run whose run_check_ok is false or whose status is not complete fails it.
    (Through check(), such a run is not judged, so it never reaches j3; spec 14-3 sec. 8.)"""
    good = dict(run_id="r", cmp_method="muonw", status="complete", run_check_ok=True, matrix_rows=3250, wandb_status="ok",
                wandb_url="https://wandb.ai/x")
    runs = [dict(good, run_id=f"r{s}", seed=s) for s in S2.SEEDS]
    assert S2.j3("muonw", runs)["verdict"] == "pass"
    for change, item in ((dict(run_check_ok=False), "run_check_ok"), (dict(status="failed"), "status"),
                         (dict(wandb_status="failed"), "wandb_status"), (dict(matrix_rows=0), "matrix_rows"),
                         (dict(wandb_url=None), "wandb_url"), (dict(wandb_url=""), "wandb_url")):
        out = S2.j3("muonw", runs[:2] + [dict(runs[2], **change)])
        assert out["verdict"] == "fail" and out["failed"][0]["run_id"] == "r2" and item in out["failed"][0]["items"][0]
        # R6 (D3): with fewer than 3 runs it is incomplete first, and what does not hold is still listed
        out = S2.j3("muonw", runs[:1] + [dict(runs[2], **change)])
        assert out["verdict"] == "incomplete" and out["failed"][0]["run_id"] == "r2"
    assert S2.j3("muonw", runs[:2])["verdict"] == "incomplete"
    # R15 (D5): with 3 runs, J3 is incomplete when J1 stopped or is incomplete, listing what does not hold; with J1 pass
    # or fail it is as before
    bad = runs[:2] + [dict(runs[2], wandb_status="failed")]
    for v in ("stopped", "incomplete"):
        assert S2.j3("muonw", runs, v)["verdict"] == "incomplete"
        out = S2.j3("muonw", bad, v)
        assert out["verdict"] == "incomplete" and out["failed"][0]["run_id"] == "r2"
    for v in ("pass", "fail"):
        assert S2.j3("muonw", runs, v)["verdict"] == "pass" and S2.j3("muonw", bad, v)["verdict"] == "fail"


def test_output_is_written_once(tmp_path, monkeypatch):
    monkeypatch.setattr(S2, "stage2_queue", lambda: [])
    six(tmp_path / "led")
    out = tmp_path / "o" / "todo12_s2_check.json"
    assert S2.main(["--ledger-dir", str(tmp_path / "led"), "--out", str(out)]) == 0
    first = out.read_bytes()
    data = json.loads(first)
    assert data["pairs"]["w"]["to_stage3"] is True and data["script"]["path"] == "scripts/track3_cmp_s2_check.py"
    assert data["reference"]["muonw"]["mean"] == "3278659/1000000" and len(data["reference"]["muonh"]["logs"]) == 10
    assert S2.main(["--ledger-dir", str(tmp_path / "led"), "--out", str(out)]) == 1 and out.read_bytes() == first


# ----------------------------------------------------------------------------- 3. the training ledger

def tid(method="muonw", seed=0, stage=2, test="repro", **kw):
    args = dict(stage=stage, test=test, method=method, setting="rec", seed=seed, batch_tokens=524288,
                train_steps=3250, record_matrix=1)
    args.update(kw)
    return CL.train_id(**args)


def slurm(job, cluster="bridges2"):
    """The variables of the job a ledger is written in (spec 14-3 revision 2, R10)."""
    return dict(SLURM_JOB_ID=str(job), SLURM_CLUSTER_NAME=cluster)


def finish(path, *args, **kw):
    """train_finish inside the run's own job."""
    return CL.train_finish(path, *args, environ=kw.pop("environ", None) or slurm(json.loads(Path(path).read_text())[
        "job_id"]), **kw)


def started(tmp, method="muonw", seed=0, job="77", retry=None, t=None):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "manifest.json").write_text("{}\n")
    (tmp / "pip.txt").write_text("torch==2.14.0\n")
    t = t or tid(method, seed)
    name = CL.train_job_name(t.stage, t.test)
    work = tmp / f"{name}_j{job}" / "run"
    led = tmp / "ledger"
    rec = CL.train_start_record(t, job, name, C40, C40, "NVIDIA H100", 150, tmp / "manifest.json", VERSIONS,
                                tmp / "pip.txt", work, "node1", tmp / "project", led, retry_of_job=retry,
                                tree_clean=True, environ=slurm(job))
    return CL.start(led, rec), rec, work


EVALS = S.eval_steps(524288, 3250, 65_536_000)


def fake_train_run(work, rec, last=3250, nan_at=None, rows=None, finished=True, code=None, gpu=True, check="pass",
                   value="3.27812", extra_k_line=False, config=None, cmp_config=None):
    """The files a training run and the job leave: the Track 3 log, sweep/, gpu_memory.csv and run_check.json."""
    K = rec["train_steps"]
    (work / "logs").mkdir(parents=True)
    lines = []
    for s in [x for x in EVALS if x <= last]:
        v = "nan" if s == nan_at else (value if s == K else f"{10.8 - s / 1000:.5f}")
        lines.append(f"step:{s}/{K} val_loss:{v} train_time:{s * 1.1:.3f}s step_avg:1100.00ms")
    if extra_k_line:
        lines.append(lines[-1])
    code = (REPO / rec["code_file"]).read_bytes() if code is None else code
    (work / "logs" / "a.txt").write_bytes(code + b"\n" + ("=" * 100 + "\ntuned_hparams: {}\n" + "\n".join(lines)
                                                         + "\n").encode())
    sweep = work / "sweep"
    sweep.mkdir()
    cfg = dict(batch_tokens=rec["batch_tokens"], train_steps=K, eval_tokens=65_536_000, record_tokens=13_107_200,
               record=True, out=str(sweep), save_steps=list(rec["save_steps"]), save_dir=rec.get("save_dir"))
    ccfg = dict(pair=rec["pair"], method=rec["cmp_method"], setting=rec["setting"], seed=rec["seed"], mu=rec["mu"],
                lr_mult=rec["lr_mult"], record_matrix=rec["record_matrix"], restore=False, variables={})
    (sweep / "summary.json").write_text(json.dumps(dict(finished=finished, config=dict(cfg, **(config or {})))))
    (sweep / "hparams.json").write_text(json.dumps(dict(cmp=dict(init_sha256="ab" * 32, config=dict(
        ccfg, **(cmp_config or {}))))))
    n = (min(last, K) if rows is None else rows) if rec["record_matrix"] else 0
    if rec["record_matrix"]:
        (sweep / "matrix_geometry.json").write_text(json.dumps(dict(rows=n, values_per_row=145)))
        (sweep / "matrix_geometry.f64").write_bytes(b"\0" * (n * 145 * 8))
    if gpu:
        (work / "gpu_memory.csv").write_text("2026/11/04 10:00:00.000, 41000, 81559, 99\n"
                                             "2026/11/04 10:00:30.000, 42000, 81559, 99\n")
    (work.parent / "run_check.json").write_text(json.dumps(dict(verdict=check, reasons=[] if check == "pass" else
                                                                ["1 lr value differs"])))
    return work.parent / "run_check.json"


def test_train_start_fields(tmp_path, monkeypatch):
    # spec 14-4 sec. 9, 2.6: train_start_record reads the files under CL.REPO; there they are stage 2's
    monkeypatch.setattr(CL, "REPO", stage2_code(tmp_path / "stage2_tree"))
    path, rec, work = started(tmp_path)
    assert rec["run_id"] == "exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s0_j77"
    assert (rec["experiment"], rec["todo"], rec["stage"], rec["test"], rec["pair"]) == ("exp03", "todo12", 2, "repro",
                                                                                         "w")
    assert rec["role"] == "step6_muoncmp_s2_repro" and rec["method"] == "muonw_rec36"
    assert rec["wandb_group"] == "exp03-step6-muoncmp-s2" and rec["job_name"] == "exp03-todo12-s2-repro"
    assert rec["cluster"] == "bridges2" and rec["hard_gpu_hour_cap"] == rec["cap_h"] == 2.5 and rec["cap_min"] == 150
    assert set(rec["code_sha256"]) == {*SEC1, *CL.CODE} and all(rec["code_sha256"][p] == SEC1[p] for p in SEC1)
    assert rec["mu"] is None and rec["retry_of"] is None and rec["save_steps"] == [] and rec["lr_mult"] == 1.0
    assert rec["submit_commit"] == rec["commit"] == C40 and rec["deterministic"] is False
    assert rec["gpu_memory_log"] == str(work / "gpu_memory.csv") and rec["sweep_out"] == str(work / "sweep")
    assert rec["env"] == CL.train_env(tid(), work, "77", tmp_path / "project") and rec["status"] == "running"
    assert CL.train_role(3, "lr") == "step6_muoncmp_s3_lr" and CL.method_name("muonh", "rec") == "muonh_rec37"
    for k in CL.REQUIRED_TRAIN:
        assert k in rec and rec[k] not in (None, "", [], {}), k
    for k in ("sub_run", "probe_steps", "probe_stop_step", "probe_out"):
        assert k not in CL.REQUIRED_TRAIN
    with pytest.raises(CL.LedgerError, match="exists"):
        CL.start(path.parent, rec)


def test_train_start_refusals(tmp_path):
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "p.txt").write_text("x")
    work = tmp_path / "exp03-todo12-s2-repro_j5" / "run"
    args = dict(tid=tid(), job_id="5", job_name="exp03-todo12-s2-repro", commit=C40, submit_commit=C40,
                gpu_model="gpu", cap_min=150, manifest=tmp_path / "m.json", versions=VERSIONS,
                pip_freeze=tmp_path / "p.txt", work_dir=work, host="h", project=tmp_path, ledger_dir=tmp_path / "l",
                tree_clean=True, environ=slurm("5"))
    assert CL.train_start_record(**args)["status"] == "running"
    for change, msg in ((dict(tree_clean=False), "not clean"), (dict(job_name="exp03-todo12-s2-x"), "job name"),
                        (dict(commit="d" * 40), "not the commit"), (dict(submit_commit="abc"), "40-digit"),
                        (dict(cap_min=0), "CAP_MIN"), (dict(work_dir=tmp_path / "run"), "run directory"),
                        (dict(gpu_model=""), "required ledger fields are empty"),
                        (dict(host=""), "required ledger fields are empty"),
                        (dict(retry_of_job="4"), "valid ledgers of this run with job 4"),
                        (dict(environ=slurm("5", "anvil")), "SLURM_CLUSTER_NAME is 'anvil', not 'bridges2'"),
                        (dict(environ={}), "SLURM_CLUSTER_NAME is None")):
        with pytest.raises(CL.LedgerError, match=msg):
            CL.train_start_record(**dict(args, **change))
    rec = CL.train_start_record(**args)
    rec["seed"] = None
    with pytest.raises(CL.LedgerError, match=r"\['seed'\]"):
        CL.check_cmp_required(rec, CL.REQUIRED_TRAIN)


def test_train_id_rules():
    t = tid()
    assert t == CL.TrainId(2, "repro", "muonw", "rec", 524288, 3250, 0, None, 1.0, True, ())
    t3 = tid(stage=3, test="lr", mu="0.9", lr_mult="2", save_steps="1625,3250", record_matrix=0)
    assert (t3.mu, t3.lr_mult, t3.save_steps, t3.record_matrix) == (0.9, 2.0, (1625, 3250), False)
    env = CL.train_env(t3, "/w/run", "8", "/p")
    assert env["CMP_MU"] == "0.9" and env["CMP_LR_MULT"] == "2.0" and env["SWEEP_SAVE_STEPS"] == "1625,3250"
    assert env["SWEEP_SAVE_DIR"] == "/p/checkpoints/exp03-step6-muoncmp-s3_lr_muonw_B524288_K3250_s0_j8"
    assert "CMP_LR_MULT" not in CL.train_env(tid(stage=3, test="x", lr_mult="1"), "/w/run", "8", "/p")
    for kw, msg in ((dict(test="abcdefgh"), "1-7"), (dict(test="Repro"), "1-7"), (dict(stage=4), "stage"),
                    (dict(method="muon3"), "unknown method"), (dict(setting="x"), "unknown setting"),
                    (dict(seed="01"), "seed"), (dict(seed=-1), "seed"), (dict(batch_tokens=100000), "multiple"),
                    (dict(train_steps=24), "at least 25"), (dict(record_matrix=2), "0 or 1"),
                    (dict(mu="0.9"), "CMP_MU must not be given"), (dict(lr_mult="1"), "CMP_LR_MULT must not"),
                    (dict(save_steps="100"), "T12_SAVE_STEPS must not"), (dict(record_matrix=0), "record"),
                    (dict(stage=3, mu="1.5"), r"\[0, 1\)"), (dict(stage=3, mu="x"), "number"),
                    (dict(stage=3, lr_mult="0"), "positive"), (dict(stage=3, save_steps="200,100"), "ascending"),
                    (dict(stage=3, save_steps="3251"), "ascending"), (dict(stage=3, save_steps="1,1"), "ascending")):
        with pytest.raises(CL.LedgerError, match=msg):
            tid(**kw)


def test_train_run_id_lengths():
    assert len(CL.tid_run_id(tid("muonw", 2), "12345678")) == 61  # todo12.md T12: at most 61 characters in stage 2
    assert max(len(CL.tid_run_id(tid(m, 2), "12345678")) for m in ("muonw", "muonh")) == 61
    longest = CL.tid_run_id(tid("muon1", 9, stage=3, test="t" * 7, batch_tokens=131072, train_steps=52000), "12345678")
    assert len(longest) == 64
    with pytest.raises(CL.LedgerError, match="at most 64"):
        CL.tid_run_id(tid("muon1", 99, stage=3, test="t" * 7, batch_tokens=131072, train_steps=52000), "12345678")


def test_train_finish_complete(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec)
    assert finish(path, 0, check, False) == (rec["run_id"], "complete")
    done = json.loads(path.read_text())
    assert done["final_val_loss_text"] == "3.27812" and done["final_val_loss"] == 3.27812
    assert done["final_step"] == 3250 and done["n_val_points"] == len(EVALS) == 27
    assert done["val_curve"][0] == [0, "10.80000"] and done["val_curve"][-1] == [3250, "3.27812"]
    assert done["step_seconds"] == pytest.approx(1.1) and done["final_train_time_s"] == 3575.0
    assert done["gpu_memory_used_max_mib"] == 42000 and done["gpu_memory_samples"] == 2
    assert done["matrix_rows"] == 3250 and done["init_sha256"] == "ab" * 32 and done["code_in_log_matches"] is True
    assert done["run_check_ok"] is True and done["run_check_path"] == str(check) and done["tree_changed"] is False
    assert done["missing_outputs"] == [] and done["diverged"] is False and done["stopped_cap"] is False
    assert done["config_mismatches"] == [] and done["tree_changed_note"] is None
    with pytest.raises(CL.LedgerError, match="not running"):
        finish(path, 0, check, False)


@pytest.mark.parametrize("kw, field, diverged", [
    (dict(last=3125), "final_val_loss_text", False),
    (dict(nan_at=1250), "val_loss", True),
    (dict(rows=3249), "matrix_rows", False),
    (dict(code=b"other code"), "code_in_log_matches", False),
    (dict(finished=False), "summary_finished", False),
    (dict(extra_k_line=True), "final_val_loss_text", False),
])
def test_train_finish_failed(tmp_path, kw, field, diverged):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec, **kw)
    assert finish(path, 0, check, False)[1] == "failed"
    done = json.loads(path.read_text())
    assert field in {m["field"] for m in done["missing_outputs"]} and done["diverged"] is diverged
    assert done["status_note"]


def test_train_finish_exit_code_time_limit_and_tree(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec, last=2000)
    assert finish(path, 143, check, True, "d" * 40, tree_note="HEAD moved")[1] == "failed"
    done = json.loads(path.read_text())
    assert done["tree_changed_note"] == "HEAD moved"
    assert done["stopped_cap"] is True and done["torchrun_exit_code"] == 143 and done["final_val_loss_text"] is None
    assert done["status_note"].startswith("stopped by the time limit")
    assert done["tree_changed"] is True and done["head_after"] == "d" * 40


def test_train_finish_gpu_memory_and_run_check_do_not_change_the_status(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec, gpu=False, check="fail")
    assert finish(path, 0, check, False)[1] == "complete"
    done = json.loads(path.read_text())
    assert done["gpu_memory_used_max_mib"] is None and "cannot be read" in done["gpu_memory_note"]
    assert done["run_check_ok"] is False and done["run_check_note"] == "1 lr value differs"
    path, rec, work = started(tmp_path / "b")
    fake_train_run(work, rec)
    assert finish(path, 0, tmp_path / "nothing.json", False)[1] == "complete"
    assert json.loads(path.read_text())["run_check_ok"] is False


def test_val_lines_keep_the_printed_text(tmp_path):
    log = tmp_path / "a.txt"
    log.write_bytes(b"code\nval_loss in the code\n" + b"=" * 100 + b"\ntuned_hparams: {\"val_loss\": 1}\n"
                    b"step:0/25 val_loss:10.80000 train_time:0.000s step_avg:nanms\n"
                    b"step:25/25 val_loss:3.27810 train_time:27.500s step_avg:1100.00ms\n")
    assert CL.val_lines(log) == [(0, 25, "10.80000", "0.000"), (25, 25, "3.27810", "27.500")]


def test_step_seconds_of_pair_w_leave_out_the_saves(tmp_path):
    t = tid("muonw", 0, stage=3, test="sv", save_steps="1625,3250")
    path, rec, work = started(tmp_path, t=t)
    check = fake_train_run(work, rec)
    with open(work / "sweep" / "metrics.jsonl", "w") as f:
        for s, sec in ((1625, 100.0), (3250, 50.0)):
            f.write(json.dumps(dict(kind="save", step=s, path=f"/x/step{s:06d}.pt", bytes=1, sha256="0", seconds=sec))
                    + "\n")
    finish(path, 0, check, False)
    done = json.loads(path.read_text())
    # from step 125 to 3250: 3125 steps x 1.1 s, less the save at 1625 (the one at 3250 comes after the last eval)
    assert done["step_seconds"] == pytest.approx((3575.0 - 137.5 - 100.0) / 3125)
    assert [s["step"] for s in done["saves"]] == [1625, 3250]


def write_train_ledger(d, method, seed, job, make_work=True, repo=None, slurm="job output\n", **over):
    """A minimal training ledger for train-precheck and the submit script; its run directory is made (with no Track 3
    log) unless make_work is False, and its job's Slurm output under <repo>/logs (repo: d.parent/repo; no step K line
    unless slurm says so; None: no Slurm output)."""
    rid = CL.train_run_id(2, "repro", method, 524288, 3250, seed, str(job))
    work = d.parent / "runs" / f"exp03-todo12-s2-repro_j{job}" / "run"
    if make_work:
        work.mkdir(parents=True, exist_ok=True)
    if slurm is not None:
        logs = Path(repo or d.parent / "repo") / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"exp03-todo12-s2-repro-{job}.out").write_text(slurm)
    rec = dict(experiment="exp03", todo="todo12", stage=2, test="repro", role="step6_muoncmp_s2_repro", run_id=rid,
               job_id=str(job), cmp_method=method, setting="rec", batch_tokens=524288, train_steps=3250, seed=seed,
               mu=None, lr_mult=1.0, record_matrix=True, save_steps=[], status="failed", stopped_cap=True,
               diverged=False, tree_changed=False, retry_of=None, retry_of_job=None, work_dir=str(work),
               sweep_out=str(work / "sweep"), job_name="exp03-todo12-s2-repro", **times(job, over))
    rec.update(over)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rid}.json").write_text(json.dumps(rec))
    return rec


def k_line(rec, line="step:3250/3250 val_loss:3.27800 train_time:1.000s step_avg:1.00ms"):
    logs = Path(rec["work_dir"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "a.txt").write_text("code\n" + "=" * 100 + "\n" + line + "\n")


def val_log(rec, values, metrics=True):
    """A Track 3 log with the val lines {step: value text} (no step K line unless given), and the eval rows of the same
    steps in <SWEEP_OUT>/metrics.jsonl unless metrics is False."""
    logs = Path(rec["work_dir"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    body = "".join(f"step:{s}/3250 val_loss:{v} train_time:{s}.000s step_avg:1.00ms\n" for s, v in values.items())
    (logs / "a.txt").write_text("code\n" + "=" * 100 + "\n" + body)
    if metrics:
        sweep = Path(rec["sweep_out"])
        sweep.mkdir(parents=True, exist_ok=True)
        (sweep / "metrics.jsonl").write_text("".join(json.dumps(dict(kind="eval", step=s, tokens=s * 524288,
                                                                     val_loss=float(v), train_time_s=float(s))) + "\n"
                                                     for s, v in values.items()))


def precheck(led, t, job=None, in_queue=None):
    """train_precheck with the Slurm outputs of write_train_ledger; a queue that must not be asked by default."""
    return CL.train_precheck(led, t, job, in_queue or (lambda j: pytest.fail(f"the queue is asked for job {j}")),
                             repo=Path(led).parent / "repo")


def test_train_precheck(tmp_path):
    led = tmp_path / "ledger"
    assert precheck(led, tid()) == ["no valid ledger of this run"]
    write_train_ledger(led, "muonw", 0, 40)
    with pytest.raises(CL.LedgerError, match="valid ledger of the same run exists"):
        precheck(led, tid())
    assert precheck(led, tid("muonw", 1)) == ["no valid ledger of this run"]  # another seed
    assert precheck(led, tid(stage=3, test="repro")) == ["no valid ledger of this run"]  # another stage
    asked = []
    line = precheck(led, tid(), "40", lambda job: asked.append(job) or False)[0]
    assert asked == ["40"]  # R1 (4): the queue is asked for every retry, whatever the status
    assert line.startswith("retry of exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s0_j40: status failed, step 3250 "
                           "seen nowhere (the ledger, its 0 Track 3 log(s), metrics.jsonl, the Slurm output), not "
                           "diverged, job 40 not in the queue; reason")
    assert "stopped by the time limit" in line and line.endswith("retry 1 of at most 2")
    with pytest.raises(CL.LedgerError, match="not the latest"):
        precheck(led, tid(), "39")
    with pytest.raises(CL.LedgerError, match="no valid ledger of this run"):
        precheck(led, tid("muonh", 0), "40")


# spec 14-3 revision 1, R1: retried only if (1) not complete, (2) no step K val line in the log, (3) not diverged (the
# ledger's mark, and no NaN or Inf in the log's val lines), (4) the job not in the queue, whatever the reason
ALIVE = {0: "10.80000", 125: "4.50000", 1250: "3.60000"}


RUNNING = dict(status="running", stopped_cap=None, diverged=None)
MOVED = dict(stopped_cap=False, tree_changed=True, head_after="d" * 40)
SHOWN = "reason (shown only, it does not decide): "


@pytest.mark.parametrize("over, log, queued, retried, text", [
    # retried: the reason is shown, it does not decide
    (dict(), None, False, True, SHOWN + "stopped by the time limit; no Track 3 log"),
    (dict(), ALIVE, False, True, "status failed, step 3250 seen nowhere (the ledger, its 1 Track 3 log(s)"),
    (dict(stopped_cap=False, status_note="torchrun exit 1"), ALIVE, False, True,
     SHOWN + "status_note: torchrun exit 1"),  # failed without the time-limit mark (D1)
    (MOVED, ALIVE, False, True, SHOWN + "the tree's commit changed"),
    (RUNNING, ALIVE, False, True, SHOWN + "the ledger still says running"),
    (RUNNING, None, False, True, "no Track 3 log (the job stopped before training)"),
    # not retried: (1) complete
    (dict(status="complete", stopped_cap=False), "K", False, False, "is complete"),
    (dict(status="complete", stopped_cap=False), None, False, False, "is complete"),
    (dict(MOVED, status="complete"), "K", False, False, "is complete"),
    # (2) the step K line is in the log, whatever the status and the reason
    (dict(), "K", False, False, "has the step 3250 val line"),
    (MOVED, "K", False, False, "has the step 3250 val line"),
    (dict(stopped_cap=False, status_note="summary.json cannot be read"), "K", False, False,
     "has the step 3250 val line"),
    (RUNNING, "K", False, False, "has the step 3250 val line"),
    # (3) diverged: the ledger's mark, or NaN or Inf in the log's val lines with no mark (train-finish did not run)
    (dict(diverged=True), ALIVE, False, False, "diverged (the ledger's mark)"),
    (dict(), {**ALIVE, 1375: "nan"}, False, False, "val_loss nan at step 1375"),
    (RUNNING, {**ALIVE, 1375: "inf"}, False, False, "val_loss inf at step 1375"),
    (MOVED, {0: "-inf"}, False, False, "val_loss -inf at step 0"),
    # (4) the job is in the queue
    (RUNNING, ALIVE, True, False, "is still in the queue"),
    (dict(), ALIVE, True, False, "is still in the queue"),
])
def test_train_precheck_retry_cases(tmp_path, over, log, queued, retried, text):
    led = tmp_path / "ledger"
    rec = write_train_ledger(led, "muonh", 2, 50, **over)
    if log == "K":
        k_line(rec)
    elif log is not None:
        val_log(rec, log)
    t = tid("muonh", 2)
    if retried:
        line = precheck(led, t, "50", lambda job: queued)[0]
        assert text in line and line.endswith("retry 1 of at most 2")
    else:
        with pytest.raises(CL.LedgerError, match=re.escape(text)):
            precheck(led, t, "50", lambda job: queued)


def test_train_precheck_retry_reads_the_log_not_only_the_ledger(tmp_path):
    led = tmp_path / "ledger"
    t = tid("muonw", 2)
    # the step K line anywhere in the file counts, before the ==== line too (the widest reading)
    rec = write_train_ledger(led, "muonw", 2, 50, status="running", stopped_cap=None, diverged=None)
    logs = Path(rec["work_dir"]) / "logs"
    logs.mkdir()
    (logs / "a.txt").write_text("step:3250/3250 val_loss:3.27800 train_time:1.000s step_avg:1.00ms\n")
    with pytest.raises(CL.LedgerError, match="has the step 3250 val line"):
        precheck(led, t, "50", lambda j: False)
    # one of two logs is enough
    (logs / "a.txt").write_text("code\n" + "=" * 100 + "\n")
    (logs / "b.txt").write_text("code\n" + "=" * 100 + "\nstep:3250/3250 val_loss:nan train_time:1.000s "
                                "step_avg:1.00ms\n")
    with pytest.raises(CL.LedgerError, match="has the step 3250 val line"):
        precheck(led, t, "50", lambda j: False)
    (logs / "b.txt").unlink()
    assert "its 1 Track 3 log(s)" in precheck(led, t, "50", lambda j: False)[0]
    # a value that is not a number is not a divergence (as in train-finish); a line of another K is not step K
    (logs / "a.txt").write_text("code\n" + "=" * 100 + "\nstep:125/3250 val_loss:4.5x train_time:1.000s "
                                "step_avg:1.00ms\nstep:3250/3251 val_loss:3.27800 train_time:1.000s step_avg:1.00ms\n")
    Path(rec["sweep_out"]).mkdir(parents=True)
    (Path(rec["sweep_out"]) / "metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=125)) + "\n")
    assert "not diverged" in precheck(led, t, "50", lambda j: False)[0]
    # a run directory that is gone: whether the log has the step K line cannot be told, so it is not retried
    rec = write_train_ledger(led, "muonh", 1, 51, make_work=False)
    with pytest.raises(CL.LedgerError, match="is not there"):
        precheck(led, tid("muonh", 1), "51", lambda j: False)
    # the queue is not asked for a run refused before (4)
    k_line(write_train_ledger(led, "muonh", 0, 52))
    with pytest.raises(CL.LedgerError, match="has the step"):
        precheck(led, tid("muonh", 0), "52", lambda j: pytest.fail("the queue is asked"))


def test_train_precheck_two_retries_and_invalid_ledgers(tmp_path):
    led = tmp_path / "ledger"
    t = tid("muonw", 1)
    write_train_ledger(led, "muonw", 1, 60)
    write_train_ledger(led, "muonw", 1, 61, retry_of_job="60")
    assert "retry 2 of at most 2" in precheck(led, t, "61", lambda j: False)[0]
    write_train_ledger(led, "muonw", 1, 62, retry_of_job="61")
    with pytest.raises(CL.LedgerError, match=r"this identity has 3 runs, valid and invalid, in all .*at most 3, the "
                       r"first and 2 retries"):
        precheck(led, t, "62", lambda j: False)
    # R19: an invalid ledger is counted too, so marking it invalid does not open another retry (revision 4)
    write_train_ledger(led, "muonw", 1, 62, retry_of_job="61", invalid=True, invalid_reason="test")
    with pytest.raises(CL.LedgerError, match="this identity has 3 runs"):
        precheck(led, t, "61", lambda j: False)
    # an invalid ledger is not a valid ledger of the run: it does not refuse a new run of the identity by itself
    write_train_ledger(led, "muonh", 0, 70, invalid=True, invalid_reason="test")
    assert precheck(led, tid("muonh", 0)) == ["no valid ledger of this run"]


def test_job_in_queue(monkeypatch):
    calls = []

    def fake(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(**fake.result)
    monkeypatch.setattr(CL.subprocess, "run", fake)
    fake.result = dict(stdout="  50  GPU-shared exp03-to u R 1:00 1 node\n", stderr="", returncode=0)
    assert CL.job_in_queue("50") is True and calls[-1] == ["squeue", "-h", "-j", "50"]
    fake.result = dict(stdout="", stderr="", returncode=0)
    assert CL.job_in_queue("50") is False
    fake.result = dict(stdout="", stderr="slurm_load_jobs error: Invalid job id specified\n", returncode=1)
    assert CL.job_in_queue("50") is False
    fake.result = dict(stdout="", stderr="slurm_load_jobs error: Unable to contact slurm controller\n", returncode=1)
    with pytest.raises(CL.LedgerError, match="is unknown"):
        CL.job_in_queue("50")


def test_train_list(tmp_path):
    led = tmp_path / "ledger"
    write_train_ledger(led, "muonw", 0, 41, status="complete")
    write_train_ledger(led, "muonh", 2, 40, invalid=True)
    assert CL.train_list(led, 2, "repro") == [
        f"invalid 40 muonh 2 failed {CL.train_run_id(2, 'repro', 'muonh', 524288, 3250, 2, '40')}",
        f"valid 41 muonw 0 complete {CL.train_run_id(2, 'repro', 'muonw', 524288, 3250, 0, '41')}"]
    assert CL.train_list(led, 3, "repro") == []


# ----------------------------------------------------------------------------- 4. the record check

LR_KEYS = {"w": ("lr", "initial_lr", "weight_decay", "betas", "eps", "mu"),
           "h": ("lr", "initial_lr", "weight_decay", "betas", "eps", "mu", "cooldown_frac", "hyperball")}


def copy_schedule(copy, hp, K):
    """[[[lr per group] per optimizer] per step 0..K-1] and the groups at the start, by the copy's own lines (the
    initial_lr and cooldown_frac lines and set_hparams), on groups made as the copy makes its optimizers."""
    o1 = SimpleNamespace(param_groups=[dict(lr=lr, betas=(hp.adam_beta1, hp.adam_beta2), eps=hp.adam_eps,
                                            weight_decay=hp.adam_wd)
                                       for lr in (hp.adam_lr_embed, hp.adam_lr_head, hp.adam_lr_scalar)])
    if copy == CW:
        o2 = SimpleNamespace(param_groups=[dict(lr=hp.muon_lr, weight_decay=hp.muon_wd, mu=hp.muon_mu)])
    else:
        o2 = SimpleNamespace(param_groups=[dict(lr=hp.muon_lr, mu=hp.muon_mu, hyperball=hp.hyperball)])
    ns = dict(hp=hp, train_steps=K, optimizers=[o1, o2], optimizer1=o1, optimizer2=o2)
    exec(between(copy, "    for opt in optimizers:\n        for group in opt.param_groups:\n            group[\"initial_lr\"]",
                 "    # learning rate schedule"), ns)
    start = [dict(g) for o in (o1, o2) for g in o.param_groups]
    exec(between(copy, "    def set_hparams(", "    eval_steps = sweep.eval_steps("), ns)
    rows = []
    for step in range(K):
        ns["set_hparams"](step)
        rows.append([[g["lr"] for g in o.param_groups] for o in (o1, o2)])
    return rows, start


def make_sweep(d, pair, method="muonw", K=300, B=524288, sched_hp=None, rows=None, evals=None, lr_rows=None,
               group_change=None, steps_col=None):
    d.mkdir(parents=True)
    cfg = SimpleNamespace(method=method, setting="rec", mu=None, lr_mult=1.0, restore=False)
    hp, src = H.resolve(pair, cfg, B)
    copy = CW if pair == "w" else CH
    sched, start = copy_schedule(copy, sched_hp or hp, K)
    names = ["adamw_g0", "adamw_g1", "adamw_g2", "muon_g0" if pair == "w" else "muonh_g0"]
    groups = {n: {k: g.get(k) for k in LR_KEYS[pair]} for n, g in zip(names, start)}
    if group_change:
        groups[group_change[0]][group_change[1]] = group_change[2]
    config = dict(pair=pair, method=method, setting="rec", seed=0, mu=None, lr_mult=1.0, record_matrix=True,
                  restore=False, variables={})
    (d / "hparams.json").write_text(json.dumps(dict(batch_tokens=B, row=hp._asdict(), groups=groups, cmp=dict(
        config=config, resolved=hp._asdict(), resolve_source=src, init_sha256="ab" * 32))))
    steps = S.eval_steps(B, K, 65_536_000) if evals is None else evals
    lines = [dict(kind="lr", step=s, lr=lr) for s, lr in enumerate(sched)] if lr_rows is None else lr_rows(sched)
    lines += [dict(kind="eval", step=s, tokens=s * B, val_loss=10.0 - s / 100, train_time_s=s * 1.1) for s in steps]
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (d / "summary.json").write_text(json.dumps(dict(finished=True, config=dict(
        batch_tokens=B, train_steps=K, eval_tokens=65_536_000, save_steps=[]), shard_plan=dict(consumed_tokens=K * B))))
    n = K if rows is None else rows
    col = list(range(n)) if steps_col is None else steps_col
    data = b"".join(struct.pack("<145d", float(col[i]), *([1.0] * 144)) for i in range(n))
    (d / "matrix_geometry.f64").write_bytes(data)
    (d / "matrix_geometry.json").write_text(json.dumps(dict(rows=n, values_per_row=145)))
    return d


@pytest.mark.parametrize("pair, method", [("w", "muonw"), ("w", "muon1"), ("h", "muonh"), ("h", "muon2")])
def test_run_check_passes_the_copies_schedule(tmp_path, pair, method):
    out = RC.check(make_sweep(tmp_path / "s", pair, method))
    assert out["verdict"] == "pass", out["reasons"]
    assert out["n_lr_lines"] == 300 and out["lr_mismatches"] == 0 and out["eval_steps"] == [0, 125, 250, 300]
    assert out["matrix_rows"] == 300 and out["settings_mismatches"] == []


def test_run_check_the_schedule_is_the_copies():
    """Pair h at K = 300: the matrices decay from step 1 on (matrix cooldown 1.0), the auxiliary groups later (0.85);
    the record check's formula gives the copy's value for every group and step."""
    hp, _ = H.resolve("h", SimpleNamespace(method="muonh", setting="rec", mu=None, lr_mult=1.0, restore=False), 524288)
    sched, _ = copy_schedule(CH, hp, 300)
    assert sched[1][1][0] < hp.muon_lr and sched[40][0][0] == hp.adam_lr_embed and sched[299][0][0] < hp.adam_lr_embed
    aux = (hp.adam_lr_embed, hp.adam_lr_head, hp.adam_lr_scalar)
    for s in range(300):
        assert sched[s] == [[RC.set_hparams_lr(lr, s, 300, hp.aux_cooldown_frac) for lr in aux],
                            [RC.set_hparams_lr(hp.muon_lr, s, 300, hp.matrix_cooldown_frac)]]


@pytest.mark.parametrize("pair, change", [
    ("h", lambda hp: hp._replace(matrix_cooldown_frac=hp.aux_cooldown_frac)),  # the matrices' cooldown taken wrongly
    ("h", lambda hp: hp._replace(aux_cooldown_frac=hp.matrix_cooldown_frac)),
    ("w", lambda hp: hp._replace(cooldown_frac=0.85)),
    ("w", lambda hp: hp._replace(adam_lr_head=0.0045)),  # a wrong initial lr
    ("h", lambda hp: hp._replace(muon_lr=0.025)),
])
def test_run_check_fails_on_a_wrong_schedule(tmp_path, pair, change):
    hp, _ = H.resolve(pair, SimpleNamespace(method="muonw" if pair == "w" else "muonh", setting="rec", mu=None,
                                            lr_mult=1.0, restore=False), 524288)
    out = RC.check(make_sweep(tmp_path / "s", pair, "muonw" if pair == "w" else "muonh", sched_hp=change(hp)))
    assert out["verdict"] == "fail" and out["lr_mismatches"] > 0


@pytest.mark.parametrize("edit, msg", [
    (lambda rows: rows[:5] + rows[6:], "not exactly one per step"),  # a missing line
    (lambda rows: rows[:6] + rows[5:], "not exactly one per step"),  # a repeated line
    (lambda rows: rows[:-1], "not exactly one per step"),
])
def test_run_check_fails_on_missing_or_repeated_lr_lines(tmp_path, edit, msg):
    out = RC.check(make_sweep(tmp_path / "s", "w", lr_rows=lambda s: edit(
        [dict(kind="lr", step=i, lr=lr) for i, lr in enumerate(s)])))
    assert out["verdict"] == "fail" and any(msg in r for r in out["reasons"])


@pytest.mark.parametrize("kw, msg", [
    (dict(evals=[125, 250, 300]), "missing [0]"), (dict(evals=[0, 125, 300]), "missing [250]"),
    (dict(evals=[0, 125, 250]), "the last eval is not at step K"),
    (dict(rows=299), "has 299 rows"), (dict(steps_col=[0, 2, 1] + list(range(3, 300))), "step column"),
    (dict(steps_col=list(range(1, 301))), "step column"),
    (dict(group_change=("muon_g0", "weight_decay", 0.0)), "muon_g0 weight_decay"),
    (dict(group_change=("adamw_g1", "betas", [0.8, 0.99])), "adamw_g1 betas"),
    (dict(group_change=("adamw_g2", "initial_lr", 0.02)), "adamw_g2 initial_lr"),
])
def test_run_check_other_items(tmp_path, kw, msg):
    out = RC.check(make_sweep(tmp_path / "s", "w", **kw))
    assert out["verdict"] == "fail" and any(msg in r for r in out["reasons"]), out["reasons"]


def test_run_check_pair_h_settings_and_exit_code(tmp_path):
    d = make_sweep(tmp_path / "s", "h", "muon2", group_change=("muonh_g0", "hyperball", True))
    out = RC.check(d)
    assert out["verdict"] == "fail" and any("muonh_g0 hyperball" in r for r in out["reasons"])
    assert RC.main([str(d)]) == 1
    assert RC.main([str(make_sweep(tmp_path / "t", "h", "muonh"))]) == 0


# ----------------------------------------------------------------------------- 5. the job and the submit script

FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.5.0"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/upload_track3_cmp_wandb.py) echo "upload stand-in: nothing sent"; exit 1 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
# With FAKE_LATER (a marker path), the second and later "squeue -u" give FAKE_QUEUE_LATER and copy FAKE_LEDGER_LATER
# into FAKE_LEDGER_DIR: a submission that came in while the submit script waited for its answer
job=""; fmt=""
while [ $# -gt 0 ]; do
    case "$1" in -j) job=$2; shift ;; -o) fmt=$2; shift ;; -u) shift ;; esac
    shift
done
if [ "$fmt" = "%l" ]; then echo "${FAKE_LIMIT:-2:30:00}"; exit 0; fi
if [ -n "$job" ]; then
    [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" | awk -v j="$job" '$1 == j'
    exit 0
fi
q=$FAKE_QUEUE
if [ -n "$FAKE_LATER" ]; then
    if [ -e "$FAKE_LATER" ]; then
        q=$FAKE_QUEUE_LATER
        [ -z "$FAKE_LEDGER_LATER" ] || cp "$FAKE_LEDGER_LATER" "$FAKE_LEDGER_DIR/"
    else
        : > "$FAKE_LATER"
    fi
fi
[ -n "$q" ] && printf '%s\\n' "$q"
exit 0
"""
FAKE_NVIDIA_SMI = """#!/bin/sh
case "$*" in
    *"-l "*) exec sleep 60 ;;
    *noheader*) echo "NVIDIA H100 80GB HBM3, 81559 MiB, 570.00" ;;
    *) echo "name, memory.total [MiB], driver_version"; echo "NVIDIA H100 80GB HBM3, 81559 MiB, 570.00" ;;
esac
"""
# torchrun of a whole job's test: makes the tree dirty while "training" if FAKE_DIRTY names a file
FAKE_TORCHRUN = """#!/bin/sh
[ -z "$FAKE_DIRTY" ] || echo x > "$FAKE_DIRTY"
[ -z "$FAKE_TRAINED" ] || : > "$FAKE_TRAINED"
exit 0
"""
# scontrol show config of a cluster named bridges2, unless FAKE_SCONTROL gives other lines or FAKE_SCONTROL_EXIT an exit
FAKE_SCONTROL = """#!/bin/sh
[ -z "$FAKE_SCONTROL_EXIT" ] || exit "$FAKE_SCONTROL_EXIT"
printf '%s\\n' "${FAKE_SCONTROL:-Configuration data as of 2026-11-05T00:00:00
AccountingStorageType   = accounting_storage/slurmdbd
ClusterName             = bridges2
SchedulerType           = sched/backfill}"
"""
FAKE_SBATCH = """#!/bin/sh
printf '%s\\n' "$@" >> "$CALLS"
echo "--" >> "$CALLS"
echo "Submitted batch job 9001"
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted"
echo "ocean 999999999999 1 ${FAKE_DF_KB:-200000000} 1% /ocean"
"""
SCRIPTS = ["todo12_train.sbatch", "todo12_s2_submit.sh"]
COPIED = ["track3_cmp_ledger.py", "track3_sweep_ledger.py", "track3_ledger.py", "track3_log.py",
          "track3_cmp_run_check.py", "track3_cmp_s2_check.py", "track3_sweep_check.py", "track3_cmp_hparams.py",
          "track3_cmp_common.py", "track3_cbs_probe.py", "track3_cbs_estimators.py", "track3_sweep_common.py",
          "track3_probe.py", "track3_probe_compare.py", "track3_cmp_w.py", "track3_cmp_h.py",
          "upload_track3_cmp_wandb.py"]
SHARD_TOKENS = [100_000_000] * 102 + [55_324_043]  # the real FineWeb 10B train shards (as tests/test_cmp_s1.py B0)


class Tree:
    """$HOME/soap-cbs-muoncmp as a git repository with the TODO12 files, a $PROJECT with header-only train shards and
    stand-ins for Slurm. The table is stage 2's (807b2e2) for the tests that run stage 2, and today's with stage3=True
    for those that run stage 3's inputs (spec 14-4 sec. 9, 2.4)."""

    def __init__(self, tmp, stage3=False):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-muoncmp", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        if not stage3:
            (self.repo / TABLE).write_bytes(stage2_table())
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        data = self.project / "data" / "track3" / "fineweb10B"
        data.mkdir(parents=True)
        for k, n in enumerate(SHARD_TOKENS, start=1):
            (data / f"fineweb_train_{k:06d}.bin").write_bytes(struct.pack("<3i", 20240520, 1, n) + b"\0" * (1024 - 12))
        (self.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sbatch", FAKE_SBATCH),
                           (self.bin / "sacct", FAKE_SACCT), (self.bin / "df", FAKE_DF),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI), (self.bin / "scontrol", FAKE_SCONTROL)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.commit("x")

    def commit(self, msg):
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", msg], check=True)

    @property
    def head(self):
        return subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()

    def run(self, script, *args, dry=True, stdin="", **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith((
            "SLURM", "DRY_RUN", "CAP_", "RETRY_OF", "FAKE_", "CMP_", "SWEEP_", "PROBE_", "CUBLAS_", "T12_",
            "SUBMIT_COMMIT", "TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_", "NVIDIA_TF32_OVERRIDE", "WANDB_",
            "PYTHONPATH"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID="4321", SLURM_CLUSTER_NAME="bridges2",
                   PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=env, cwd=self.repo, timeout=300)

    def job(self, dry=True, **kw):
        """todo12_train.sbatch as the submit script runs muonw seed 0 (kw changes or, with None, removes a variable)."""
        env = dict(T12_STAGE="2", T12_TEST="repro", CMP_METHOD="muonw", CMP_SETTING="rec", CMP_SEED="0",
                   CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250", CAP_MIN="150", SUBMIT_COMMIT=self.head,
                   RETRY_OF="")
        env.update(kw)
        return self.run("todo12_train.sbatch", dry=dry, **env)

    def ledger_rec(self, method, seed, job, **over):
        """write_train_ledger into this tree's $PROJECT, the Slurm output under this tree's logs/."""
        return write_train_ledger(self.ledger, method, seed, job, repo=self.repo, **over)

    def calls(self):
        """[[argv of one sbatch]] of the stand-in's record."""
        path = self.tmp / "calls.txt"
        if not path.exists():
            return []
        out, cur = [], []
        for line in path.read_text().splitlines():
            if line == "--":
                out.append(cur)
                cur = []
            else:
                cur.append(line)
        return out


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.fixture
def tree3(tmp_path):
    return Tree(tmp_path, stage3=True)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "todo12_train.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", "#SBATCH --signal=B:USR1@300"]:
        assert line in text, line
    assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name", "#SBATCH --comment")) for x in text)


def run_line(out):
    """(dir, {K: V}, argv) of 'DRY_RUN: run: cd <dir> && env K=V ... argv...'."""
    line = next(x for x in out.splitlines() if x.startswith("DRY_RUN: run: "))
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)
    k = next(i for i, w in enumerate(words) if "=" not in w)
    return shlex.split(head.split(": cd ", 1)[1])[0], dict(w.split("=", 1) for w in words[:k]), words[k:]


@pytest.mark.parametrize("method, copy", [("muonw", "w"), ("muon1", "w"), ("muonh", "h"), ("muon2", "h")])
def test_sbatch_dry_run(tree, method, copy):
    res = tree.job(CMP_METHOD=method, CMP_RESTORE="1", SWEEP_TRAIN_STEPS="1", PROBE_SEED="9",
                   CUBLAS_WORKSPACE_CONFIG=":16:8", CMP_FOO="x")
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display (pytest -s)
    work = tree.project / "runs" / "exp03" / "exp03-todo12-s2-repro_j4321"
    d, env, argv = run_line(res.stdout)
    assert d == str(work / "run")
    assert argv == [str(tree.project / "envs/soap/bin/torchrun"), "--standalone", "--nproc_per_node=1",
                    str(tree.repo / f"scripts/track3_cmp_{copy}.py")]
    assert env == dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="1", CMP_METHOD=method,
                       CMP_SETTING="rec", CMP_SEED="0", CMP_RECORD_MATRIX="1",
                       TORCHINDUCTOR_CACHE_DIR=str(work / "run" / "inductor_cache"),
                       TRITON_CACHE_DIR=str(work / "run" / "triton_cache"))
    lines = res.stdout.splitlines()
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in lines
    assert "time limit 2:30:00 = CAP_MIN 150 min" in lines
    assert "no valid ledger of this run" in lines
    assert sum(x.endswith(": OK") for x in lines if x.startswith("scripts/")) == 7  # train-code-check
    assert any(x.startswith("settings (track3_cmp_hparams.resolve): ") for x in lines)
    # 190 batches of 524,288 tokens per 100,000,000-token shard: 3,250 steps use 18 shards
    assert "shards: 18 of 103 used by the training, the reserved ones from index 95 (83 blocks)" in lines
    rid = f"exp03-step6-muoncmp-s2_repro_{method}_B524288_K3250_s0_j4321"
    assert f", commit {tree.head}, run {rid}, CAP_MIN 150" in res.stdout
    assert any(x.startswith("DRY_RUN: ledger:") and "train-start" in x and "--submit-commit " + tree.head in x
               for x in lines)
    assert f"DRY_RUN: record check: {tree.project}/envs/soap/bin/python scripts/track3_cmp_run_check.py " \
           f"{work}/run/sweep > {work}/run_check.json" in lines
    assert not work.exists() and not tree.ledger.exists()
    # the shard check's temporary directory went away without following its link into the data
    assert len(list((tree.project / "data" / "track3" / "fineweb10B").glob("fineweb_train_*.bin"))) == 103


def test_sbatch_dry_run_of_a_stage_3_run_with_saves(tree3):
    tree = tree3
    res = tree.job(T12_STAGE="3", T12_TEST="lr", CMP_SETTING="dang", CMP_SEED="1", CMP_MU="0.9", CMP_LR_MULT="0.5",
                   T12_B="1048576", T12_K="1625", T12_SAVE_STEPS="813,1625", CMP_RECORD_MATRIX="0",
                   SLURM_JOB_NAME="exp03-todo12-s3-lr", FAKE_LIMIT="1:30:00", CAP_MIN="90")
    assert res.returncode == 0, res.stderr
    _, env, _ = run_line(res.stdout)
    rid = "exp03-step6-muoncmp-s3_lr_muonw_B1048576_K1625_s1_j4321"
    assert (env["CMP_MU"], env["CMP_LR_MULT"], env["CMP_RECORD_MATRIX"]) == ("0.9", "0.5", "0")
    assert env["SWEEP_SAVE_STEPS"] == "813,1625" and env["SWEEP_SAVE_DIR"] == str(tree.project / "checkpoints" / rid)
    assert "bytes for 2 saves" in res.stdout
    res = tree.job(T12_STAGE="3", T12_TEST="lr", T12_SAVE_STEPS="813,1625", T12_K="1625",
                   SLURM_JOB_NAME="exp03-todo12-s3-lr", FAKE_DF_KB="1000")
    assert res.returncode == 1 and "the 2 saves need more than" in res.stderr


@pytest.mark.parametrize("kw, err", [
    (dict(T12_TEST="abcdefgh"), "T12_TEST must be 1-7"), (dict(T12_STAGE="4"), "T12_STAGE must be 2 or 3"),
    (dict(T12_STAGE=None), "T12_STAGE must be 2 or 3"), (dict(CMP_METHOD="muon3"), "CMP_METHOD must be"),
    (dict(CMP_SETTING="x"), "CMP_SETTING must be"), (dict(CMP_SEED="01"), "CMP_SEED must be"),
    (dict(CMP_SEED=None), "CMP_SEED must be"), (dict(CMP_RECORD_MATRIX="2"), "CMP_RECORD_MATRIX must be"),
    (dict(T12_B="100000"), "T12_B must be"), (dict(T12_K="24"), "T12_K must be"), (dict(CAP_MIN="2.5"), "CAP_MIN must"),
    (dict(SUBMIT_COMMIT="abc"), "SUBMIT_COMMIT must be"), (dict(RETRY_OF="x"), "RETRY_OF must be"),
    (dict(CMP_MU="0.9"), "stage 2 takes no CMP_MU"), (dict(CMP_MU=""), "stage 2 takes no CMP_MU"),
    (dict(CMP_LR_MULT="1"), "stage 2 takes no CMP_LR_MULT"), (dict(T12_SAVE_STEPS="100"), "stage 2 takes no T12_SAVE"),
    (dict(CMP_RECORD_MATRIX="0"), "stage 2 runs with CMP_RECORD_MATRIX=1"),
    (dict(T12_STAGE="3", CMP_MU="1.5", SLURM_JOB_NAME="exp03-todo12-s3-repro"), "CMP_MU must be in [0, 1)"),
    (dict(T12_STAGE="3", T12_SAVE_STEPS="3251", SLURM_JOB_NAME="exp03-todo12-s3-repro"), "ascending steps in 1..3250"),
    (dict(SLURM_JOB_NAME="other"), "the job name is 'other'"),
    (dict(FAKE_LIMIT="6:00:00"), "the job's time limit is '6:00:00', CAP_MIN is 150"),
    (dict(SUBMIT_COMMIT="d" * 40), "is not SUBMIT_COMMIT"),
    # not in the table, today's either (spec 14-4 sec. 9, 2.5)
    (dict(T12_STAGE="3", CMP_METHOD="muon2", CMP_SETTING="rec", T12_B="131072", T12_K="13000",
          SLURM_JOB_NAME="exp03-todo12-s3-repro"), "(rec, 131072) is not in the table"),
    # 95 shards x 190 batches = 18,050 steps at 1x stay below the reserved shards; 18,051 do not
    (dict(T12_K="18051"), "reserved ones start at index 95"),
])
def test_sbatch_refusals(tmp_path, kw, err):
    tree = Tree(tmp_path, stage3=kw.get("T12_STAGE") == "3")  # spec 14-4 sec. 9, 2.5: stage 3's inputs, today's table
    res = tree.job(**kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr
    assert not (tree.project / "runs").exists() and not tree.ledger.exists()


def test_sbatch_refuses_other_code_a_dirty_tree_and_an_existing_ledger(tree):
    tree.ledger_rec("muonw", 0, 40)
    res = tree.job()
    assert res.returncode == 1 and "valid ledger of the same run exists" in res.stderr
    res = tree.job(RETRY_OF="40")
    assert res.returncode == 0 and "retry of exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s0_j40" in res.stdout
    res = tree.run("todo12_train.sbatch", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muoncmp" in res.stderr
    path = tree.repo / "scripts" / "track3_cmp_common.py"
    path.write_text(path.read_text() + "\n")
    res = tree.job()
    assert res.returncode == 1 and "working tree is not clean" in res.stderr
    tree.commit("a changed common part")
    res = tree.job()
    assert res.returncode == 1 and "scripts/track3_cmp_common.py: DIFFERS" in res.stdout
    assert "not the code stage 1 tested" in res.stderr


def s2_env_lines(out):
    """[(method, seed, {K: V})] of the submit script's 'to submit: sbatch ...' lines, with the comment."""
    got = []
    for line in out.splitlines():
        if line.startswith("to submit: sbatch "):
            words = shlex.split(line[len("to submit: "):])
            opts = dict(w[2:].split("=", 1) for w in words[1:-1])
            env = dict(x.split("=", 1) for x in opts["export"].split(",")[1:])
            got.append((opts, env, words[-1]))
    return got


def test_submit_dry_run_all(tree):
    sacct = "\n".join(["7|exp03-todo12-s1-check|01:00:00|gres/gpu:h100-80=1", "8|exp03-todo12-s2-repro|00:30:00|"
                       "gres/gpu:h100-80=1", "9|exp03-todo8-B1|05:00:00|gres/gpu:h100-80=1"])
    res = tree.run("todo12_s2_submit.sh", "all", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display (pytest -s)
    head = tree.head
    got = s2_env_lines(res.stdout)
    assert [(e["CMP_METHOD"], e["CMP_SEED"]) for _, e, _ in got] == [
        ("muonw", "0"), ("muonw", "1"), ("muonw", "2"), ("muonh", "0"), ("muonh", "1"), ("muonh", "2")]
    for opts, env, script in got:
        assert opts["job-name"] == "exp03-todo12-s2-repro" and opts["time"] == "02:30:00"
        assert opts["comment"] == f"{head} {env['CMP_METHOD']} s{env['CMP_SEED']}"
        assert opts["export"].startswith("ALL,") and script == "experiments/exp03_track3_baseline/todo12_train.sbatch"
        assert env == dict(T12_STAGE="2", T12_TEST="repro", CMP_METHOD=env["CMP_METHOD"], CMP_SETTING="rec",
                           CMP_SEED=env["CMP_SEED"], CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250",
                           CAP_MIN="150", SUBMIT_COMMIT=head, RETRY_OF="")
    lines = res.stdout.splitlines()
    assert sum(x.startswith("DRY_RUN: sbatch --job-name=exp03-todo12-s2-repro ") for x in lines) == 6
    assert "  spent: 3.00 SU" in lines  # the TODO12 jobs only: 1.5 h of H100 x 2 SU
    assert "stage 2 jobs to submit now: 6, caps 30 SU (6 x 2.5 h x 2 SU)" in lines
    assert ("stage 2 jobs so far (sacct, JobName exp03-todo12-s2-repro): 1, caps 5 SU; with this submission 35 SU of "
            "stage 2's cap of 45 SU (todo12.md stage 2)") in lines
    assert "WARNING" not in res.stdout and "DRY_RUN: nothing was submitted" in lines
    assert any(x.startswith(f"muonh seed 2: run exp03-step6-muoncmp-s2_repro_muonh_B524288_K3250_s2_j<jobid>; the run's "
                            "environment: SWEEP_BATCH_TOKENS=524288 SWEEP_TRAIN_STEPS=3250 SWEEP_RECORD=1 "
                            "CMP_METHOD=muonh") for x in lines)
    assert not (tree.tmp / "calls.txt").exists()


def test_submit_asks_for_yes_and_keeps_the_comment_one_word(tree):
    res = tree.run("todo12_s2_submit.sh", "all", dry=False, stdin="no\n")
    assert res.returncode == 1 and "nothing was submitted" in res.stdout and tree.calls() == []
    res = tree.run("todo12_s2_submit.sh", "all", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = tree.calls()
    assert len(calls) == 6 and [x for x in res.stdout.splitlines() if x.endswith(" 9001")] == [
        "muonw s0 9001", "muonw s1 9001", "muonw s2 9001", "muonh s0 9001", "muonh s1 9001", "muonh s2 9001"]
    head = tree.head
    assert calls[4] == ["--job-name=exp03-todo12-s2-repro", "--time=02:30:00", f"--comment={head} muonh s1",
                        f"--export=ALL,T12_STAGE=2,T12_TEST=repro,CMP_METHOD=muonh,CMP_SETTING=rec,CMP_SEED=1,"
                        f"CMP_RECORD_MATRIX=1,T12_B=524288,T12_K=3250,CAP_MIN=150,SUBMIT_COMMIT={head},RETRY_OF=",
                        "experiments/exp03_track3_baseline/todo12_train.sbatch"]


@pytest.mark.parametrize("kw, err", [
    (dict(CMP_SEED="0"), "this shell has CMP_SEED"), (dict(T12_K="3250"), "this shell has T12_K"),
    (dict(SWEEP_OUT="/x"), "this shell has SWEEP_OUT"), (dict(PROBE_STEPS="1"), "this shell has PROBE_STEPS"),
    (dict(CUBLAS_WORKSPACE_CONFIG=":4096:8"), "this shell has CUBLAS_WORKSPACE_CONFIG"),
    (dict(FAKE_QUEUE="5 exp03-todo12-s2-repro REPO 0123456789012345678901234567890123456789 muonw s0"),
     "submitted from commit 0123456789012345678901234567890123456789, not HEAD"),
    (dict(FAKE_QUEUE="5 exp03-todo12-s1-check REPO (null)"), "not a TODO12 stage 2 training job"),
    (dict(HOME="ELSEWHERE"), "not $HOME/soap-cbs-muoncmp"),
])
def test_submit_refusals(tree, kw, err):
    kw = {k: v.replace("REPO", str(tree.repo)).replace("ELSEWHERE", str(tree.home / "x")) for k, v in kw.items()}
    for dry in (True, False):
        res = tree.run("todo12_s2_submit.sh", "all", dry=dry, stdin="yes\n", **kw)
        assert res.returncode == 1 and err in res.stderr, (dry, res.stderr)
    assert tree.calls() == []


def test_submit_all_refuses_a_valid_ledger_or_a_queued_stage_2_job(tree):
    res = tree.run("todo12_s2_submit.sh", "all", FAKE_QUEUE="5 exp03-todo12-s2-repro /elsewhere abc muonw s0")
    assert res.returncode == 1 and "a exp03-todo12-s2-repro job is in the queue" in res.stderr
    tree.ledger_rec("muonh", 1, 40, invalid=True)
    assert tree.run("todo12_s2_submit.sh", "all").returncode == 0  # an invalid ledger does not count
    tree.ledger_rec("muonh", 1, 41)
    res = tree.run("todo12_s2_submit.sh", "all")
    assert res.returncode == 1 and "valid stage 2 ledgers exist" in res.stderr
    for args in (("x",), (), ("retry",), ("retry", "x"), ("all", "1")):
        res = tree.run("todo12_s2_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args


def test_submit_missing(tree):
    head = tree.head
    tree.ledger_rec("muonw", 0, 40, status="complete")
    tree.ledger_rec("muonh", 2, 41, invalid=True)  # invalid: muonh seed 2 is missing
    queue = f"6 exp03-todo12-s2-repro {tree.repo} {head} muonh s1"
    res = tree.run("todo12_s2_submit.sh", "missing", FAKE_QUEUE=queue)
    assert res.returncode == 0, res.stderr
    got = [(e["CMP_METHOD"], e["CMP_SEED"]) for _, e, _ in s2_env_lines(res.stdout)]
    assert got == [("muonw", "1"), ("muonw", "2"), ("muonh", "0"), ("muonh", "2")]
    assert "muonw seed 0: a valid ledger exists; not submitted" in res.stdout
    assert "muonh seed 1: a job is in the queue; not submitted" in res.stdout
    for m in ("muonw", "muonh"):
        for s in (0, 1, 2):
            if (m, str(s)) in got:
                tree.ledger_rec(m, s, 50 + s + (3 if m == "muonh" else 0))
    res = tree.run("todo12_s2_submit.sh", "missing", FAKE_QUEUE=queue)
    assert res.returncode == 0 and "nothing to submit" in res.stdout


def test_submit_retry(tree):
    rec = tree.ledger_rec("muonh", 1, 40)  # failed, stopped by the time limit
    res = tree.run("todo12_s2_submit.sh", "retry", "40")
    assert res.returncode == 0, res.stderr
    (opts, env, _), = s2_env_lines(res.stdout)
    assert (env["CMP_METHOD"], env["CMP_SEED"], env["RETRY_OF"]) == ("muonh", "1", "40")
    assert ("reason (shown only, it does not decide): stopped by the time limit; no Track 3 log (the job stopped "
            "before training); retry 1 of at most 2") in res.stdout
    assert "never because of its values (T11)" in res.stdout
    res = tree.run("todo12_s2_submit.sh", "retry", "40",
                   FAKE_QUEUE=f"6 exp03-todo12-s2-repro {tree.repo} {tree.head} muonh s1")
    assert res.returncode == 1 and "of muonh seed 1 is in the queue" in res.stderr
    res = tree.run("todo12_s2_submit.sh", "retry", "41")
    assert res.returncode == 1 and "job 41 has no valid stage 2 ledger" in res.stderr
    k_line(rec)  # the run reached step K: not retried
    res = tree.run("todo12_s2_submit.sh", "retry", "40")
    assert res.returncode == 1 and "cannot be retried" in res.stderr and "step 3250 val line" in res.stderr
    tree.ledger_rec("muonw", 0, 42, status="running", stopped_cap=None)  # job 42 left the queue
    res = tree.run("todo12_s2_submit.sh", "retry", "42", FAKE_QUEUE="")
    assert res.returncode == 0 and "the ledger still says running" in res.stdout
    # job 42 is still queued but its comment is not read (a stage 1 name): train-precheck's squeue -j finds it
    res = tree.run("todo12_s2_submit.sh", "retry", "42", FAKE_QUEUE="42 exp03-todo12-s1-check /elsewhere (null)")
    assert res.returncode == 1 and "is still in the queue; wait for it" in res.stderr
    # a failed run without the time-limit mark is retried too (R1: the reason does not decide)
    tree.ledger_rec("muonw", 2, 43, stopped_cap=False, status_note="torchrun exit 1")
    res = tree.run("todo12_s2_submit.sh", "retry", "43")
    assert res.returncode == 0 and "status_note: torchrun exit 1; retry 1 of at most 2" in res.stdout
    assert tree.calls() == []


# ----------------------------------------------------------------------------- 6. W&B

class FakeRun:
    def __init__(self, mode="online", url="https://wandb.ai/x", offline=False, disabled=False, **kw):
        self.kw, self.logged, self.summary, self.artifacts, self.url = kw, [], {}, [], url
        self.settings, self.offline, self.disabled = SimpleNamespace(mode=mode), offline, disabled

    def log(self, values, step=None):
        self.logged.append((step, values))

    def log_artifact(self, a):
        self.artifacts.append(a)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, f):
        self.files.append(f)


def test_wandb_upload_of_a_training_run(tmp_path, monkeypatch):
    path, rec, work = started(tmp_path, "muonh", 2, "88")
    check = fake_train_run(work, rec)
    (work / "sweep" / "metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=0, tokens=0, val_loss=10.9,
                                                                  train_time_s=0.0)) + "\n")
    finish(path, 0, check, False)
    runs = []

    def init(**kw):
        runs.append(FakeRun(**kw))
        return runs[-1]
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Artifact=FakeArtifact))
    assert UW.upload(path) == 0
    kw = runs[0].kw
    assert (kw["group"], kw["name"], kw["id"], kw["job_type"]) == (
        "exp03-step6-muoncmp-s2", rec["run_id"], rec["run_id"], "step6_muoncmp_s2_repro")
    assert [Path(f).name for f in runs[0].artifacts[0].files] == [
        "hparams.json", "matrix_geometry.json", "pip.txt", "gpu_memory.csv", "run_check.json"]
    s = runs[0].summary
    assert (s["cmp_method"], s["seed"], s["final_val_loss_text"], s["run_check_ok"]) == ("muonh", 2, "3.27812", True)
    assert dict(runs[0].logged)[0]["val_loss"] == 10.9
    assert json.loads(path.read_text())["wandb_status"] == "ok" and UW.upload(path) == 2


# ----------------------------------------------------------------------------- 7. spec 14-3 revision 2 (R3-R13)

K_SLURM = "[rank0]: step:3250/3250 val_loss:3.27800 train_time:3575.000s step_avg:1100.00ms\n"


def test_r7_env_snapshot_keeps_no_secret_value(tmp_path):
    env = dict(slurm("77"), WANDB_API_KEY="secret-1", WANDB_DIR="/w", CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="0",
               OMP_NUM_THREADS="4", LD_LIBRARY_PATH="/lib", TORCH_HOME="/t", PYTORCH_CUDA_ALLOC_CONF="x",
               NVIDIA_VISIBLE_DEVICES="all", TORCH_auth_token="secret-2", SLURM_JOB_PASSWORD="secret-3",
               HF_TOKEN="secret-4", HOME="/h", PATH="/bin")
    snap = CL.env_snapshot(env)
    assert snap["values"] == dict(slurm("77"), WANDB_DIR="/w", CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="0",
                                  OMP_NUM_THREADS="4", LD_LIBRARY_PATH="/lib", TORCH_HOME="/t",
                                  PYTORCH_CUDA_ALLOC_CONF="x", NVIDIA_VISIBLE_DEVICES="all")
    assert snap["names_without_values"] == ["SLURM_JOB_PASSWORD", "TORCH_auth_token", "WANDB_API_KEY"]
    path, rec, work = started(tmp_path)
    assert set(rec["env_snapshot"]) == {"values", "names_without_values"}
    t = tid("muonh", 1)
    work = tmp_path / "exp03-todo12-s2-repro_j78" / "run"
    rec = CL.train_start_record(t, "78", "exp03-todo12-s2-repro", C40, C40, "gpu", 150, tmp_path / "manifest.json",
                                VERSIONS, tmp_path / "pip.txt", work, "node1", tmp_path / "project", tmp_path / "led",
                                tree_clean=True, environ=dict(env, SLURM_JOB_ID="78"))
    assert rec["env_snapshot"]["names_without_values"] == snap["names_without_values"]
    assert "secret" not in json.dumps(rec) and rec["env_snapshot"]["values"]["SLURM_JOB_ID"] == "78"


def test_r10_train_start_records_the_job_and_its_cluster(tmp_path):
    path, rec, work = started(tmp_path)
    assert rec["cluster"] == rec["slurm_cluster_name"] == "bridges2" and rec["slurm_job_id"] == "77"
    assert rec["finish_slurm_job_id"] is None and rec["finish_slurm_cluster_name"] is None
    assert CL.EXPECTED_CLUSTER == "bridges2" == S2.CL.CLUSTER  # the value s2_check's "cluster" compares with


def test_r10_train_finish_only_inside_the_runs_own_job(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec)
    before = path.read_bytes()
    for env in (slurm("78"), {}):
        with pytest.raises(CL.LedgerError, match="not the ledger's job_id 77"):
            CL.train_finish(path, 0, check, False, environ=env)
        assert path.read_bytes() == before
    assert CL.main(["train-finish", "--run-id", rec["run_id"], "--ledger-dir", str(path.parent), "--torchrun-exit",
                    "0", "--run-check", str(check)]) == 1  # this process is no Slurm job
    assert path.read_bytes() == before
    CL.train_finish(path, 0, check, False, environ=slurm("77", "bridges2"))
    done = json.loads(path.read_text())
    assert (done["status"], done["finish_slurm_job_id"], done["finish_slurm_cluster_name"]) == ("complete", "77",
                                                                                               "bridges2")


@pytest.mark.parametrize("where, key, value", [
    ("config", "batch_tokens", 262144), ("config", "train_steps", 3000), ("config", "eval_tokens", 32_768_000),
    ("config", "record_tokens", 6_553_600), ("config", "record", False), ("config", "record", 1),
    ("config", "save_steps", [1625]), ("cmp_config", "method", "muon1"), ("cmp_config", "setting", "dang"),
    ("cmp_config", "seed", 1), ("cmp_config", "seed", 0.0), ("cmp_config", "mu", 0.9), ("cmp_config", "lr_mult", 2.0),
    ("cmp_config", "record_matrix", False),
])
def test_r12_train_finish_compares_the_settings_the_run_ran_with(tmp_path, where, key, value):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec, **{where: {key: value}})
    assert finish(path, 0, check, False)[1] == "complete"  # the status does not depend on the record check
    done = json.loads(path.read_text())
    assert done["run_check_ok"] is False and len(done["config_mismatches"]) == 1 and key in done["config_mismatches"][0]
    assert done["run_check_note"] == done["config_mismatches"][0]


def test_r12_settings_that_cannot_be_compared_fail_the_record_check(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec, check="fail")
    (work / "sweep" / "hparams.json").write_text(json.dumps(dict(cmp=dict(init_sha256="ab" * 32))))
    finish(path, 0, check, False)
    done = json.loads(path.read_text())
    assert done["run_check_ok"] is False and done["config_mismatches"] == ["hparams.json has no cmp.config to compare"]
    assert done["run_check_note"] == "1 lr value differs; hparams.json has no cmp.config to compare"


def test_r12_a_run_with_other_settings_stops_its_method(tmp_path):
    path, rec, work = started(tmp_path / "job", "muonw", 1, "300")
    finish(path, 0, fake_train_run(work, rec, cmp_config=dict(seed=2)), False)
    led = tmp_path / "s2"
    six(led)
    shutil.copy(path, led / path.name)
    v = s2check(led)["verdicts"]["muonw"]
    assert v["verdict"] == "stopped" and v["stopped_by"][0]["run_id"] == rec["run_id"]
    assert "record check did not pass" in v["stopped_by"][0]["why"] and "seed 2" in v["stopped_by"][0]["why"]


@pytest.mark.parametrize("source, msg", [
    ("ledger_step", "the ledger's final_step is 3250"), ("ledger_text", "the ledger has a final_val_loss_text"),
    ("metrics", "has the step 3250 eval row"), ("metrics_cut", "has the step 3250 eval row"),
    ("slurm", "has the step 3250 val line"),
])
def test_r8_retry_refuses_a_run_that_reached_step_k_in_any_record(tmp_path, source, msg):
    led = tmp_path / "ledger"
    over = dict(final_step=3250) if source == "ledger_step" else dict(final_val_loss_text="3.27800") \
        if source == "ledger_text" else {}
    rec = write_train_ledger(led, "muonw", 0, 40, slurm=K_SLURM if source == "slurm" else "job output\n", **over)
    if source.startswith("metrics"):
        val_log(rec, ALIVE)
        row = json.dumps(dict(kind="eval", step=3250, tokens=3250 * 524288, val_loss=3.278, train_time_s=3575.0))
        with open(Path(rec["sweep_out"]) / "metrics.jsonl", "a") as f:
            f.write(row + "\n" if source == "metrics" else row[:34])  # a line cut off by a stopped job
    with pytest.raises(CL.LedgerError, match=re.escape(msg)):
        precheck(led, tid(), "40", lambda j: False)


def test_r8_retry_refuses_when_a_record_that_should_be_there_cannot_be_read(tmp_path):
    led = tmp_path / "ledger"
    write_train_ledger(led, "muonw", 0, 40, slurm=None)  # every ledger is written inside its job
    with pytest.raises(CL.LedgerError, match=r"the Slurm output cannot be read .*cannot be told, so it is not retried"):
        precheck(led, tid(), "40", lambda j: False)
    rec = write_train_ledger(led, "muonw", 1, 41)
    val_log(rec, ALIVE, metrics=False)  # training evaluated, so the Recorder had opened metrics.jsonl
    with pytest.raises(CL.LedgerError, match="metrics.jsonl is not there although the Track 3 log has val lines"):
        precheck(led, tid("muonw", 1), "41", lambda j: False)
    rec = write_train_ledger(led, "muonw", 2, 42)
    val_log(rec, ALIVE)
    metrics = Path(rec["sweep_out"]) / "metrics.jsonl"
    metrics.chmod(0)
    try:
        with pytest.raises(CL.LedgerError, match="metrics.jsonl cannot be read"):
            precheck(led, tid("muonw", 2), "42", lambda j: False)
    finally:
        metrics.chmod(0o644)
    assert "seen nowhere" in precheck(led, tid("muonw", 2), "42", lambda j: False)[0]
    # no log and no metrics.jsonl: the job stopped before training, nothing is expected but the Slurm output
    write_train_ledger(led, "muonh", 0, 43)
    assert "its 0 Track 3 log(s)" in precheck(led, tid("muonh", 0), "43", lambda j: False)[0]


def test_r9_a_run_whose_ledger_never_ended_stops_its_method_if_its_log_has_nan(tmp_path):
    six(tmp_path)
    over = dict(status="running", diverged=None, final_step=None, final_val_loss_text=None, final_val_loss=None,
                run_check_ok=None)
    rec = json.loads(s2_ledger(tmp_path, "muonh", 1, 200, **over).read_text())
    val_log(rec, {0: "10.80000", 125: "nan"})
    v = s2check(tmp_path)["verdicts"]["muonh"]
    assert v["verdict"] == "stopped" and v["stopped_by"][0]["run_id"] == rec["run_id"]
    assert "val_loss nan at step 125" in v["stopped_by"][0]["why"] and "R9" in v["stopped_by"][0]["why"]
    val_log(rec, {0: "10.80000", 125: "4.50000"})  # the same run without NaN: not reached step K, not stopped
    assert s2check(tmp_path)["verdicts"]["muonh"]["verdict"] == "pass"


def test_r6_machinery_is_incomplete_when_j1_stops(tmp_path):
    """D3: a run of the method diverged (J1 stopped), and one of the 2 judged runs was not uploaded: J3 is incomplete
    (not fail), and the run and its item are still listed."""
    s2_ledger(tmp_path, "muonw", 0, 100)
    s2_ledger(tmp_path, "muonw", 1, 101, wandb_status="failed")
    s2_ledger(tmp_path, "muonw", 2, 102, status="failed", diverged=True, final_step=1500, final_val_loss_text=None,
              final_val_loss=None, run_check_ok=None)
    out = s2check(tmp_path)
    assert out["verdicts"]["muonw"]["verdict"] == "stopped"
    j = out["machinery"]["muonw"]
    assert j["verdict"] == "incomplete" and j["failed"] == [dict(
        run_id=CL.train_run_id(2, "repro", "muonw", 524288, 3250, 1, "101"), items=["wandb_status 'failed', not ok"])]
    assert out["pairs"]["w"] == dict(method="muonw", j1="stopped", j3="incomplete", to_stage3=False)


def test_r11_machinery_needs_the_w_and_b_url(tmp_path):
    six(tmp_path)
    s2_ledger(tmp_path, "muonh", 1, 111, "3.27864", wandb_url=None)  # job 111's ledger again, with no URL
    out = s2check(tmp_path)
    j = out["machinery"]["muonh"]
    assert j["verdict"] == "fail" and "wandb_url None" in j["failed"][0]["items"][0]
    assert out["pairs"]["h"]["to_stage3"] is False and out["verdicts"]["muonh"]["verdict"] == "pass"


@pytest.mark.parametrize("run_kw, why", [
    (dict(mode="offline", offline=True, url=None), "W&B mode 'offline', not online"),
    (dict(mode="dryrun", offline=True, url=None), "W&B mode 'dryrun', not online"),
    (dict(mode="disabled", disabled=True, url=None), "W&B mode 'disabled', not online"),
    (dict(mode="online", url=None), "no run URL (None)"),
    (dict(mode="online", url=""), "no run URL ('')"),
    (dict(mode=None), "W&B mode None, not online"),
    (dict(mode="online", offline=True), "offline=True"),
])
def test_r11_wandb_upload_counts_only_an_online_run_with_a_url(tmp_path, monkeypatch, run_kw, why):
    path, rec, work = started(tmp_path, "muonh", 2, "88")
    finish(path, 0, fake_train_run(work, rec), False)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kw: FakeRun(**run_kw, **kw),
                                                             Artifact=FakeArtifact))
    assert UW.upload(path) == 1
    done = json.loads(path.read_text())
    assert done["wandb_status"] == "failed" and why in done["wandb_error"] and done["wandb_mode"] == run_kw["mode"]
    # uploaded again online, it counts
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kw: FakeRun(**kw), Artifact=FakeArtifact))
    assert UW.upload(path) == 0
    done = json.loads(path.read_text())
    assert (done["wandb_status"], done["wandb_url"], done["wandb_mode"]) == ("ok", "https://wandb.ai/x", "online")


def test_r13_the_check_does_not_run_while_a_stage_2_job_is_in_the_queue(tmp_path, monkeypatch):
    six(tmp_path / "led")
    out = tmp_path / "o" / "s2.json"
    real = S2.stage2_queue
    monkeypatch.setattr(S2, "stage2_queue", lambda: ["50 exp03-todo12-s2-repro"])
    assert S2.main(["--ledger-dir", str(tmp_path / "led"), "--out", str(out)]) == 2 and not out.exists()
    calls = []

    def fake(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(**fake.result)
    monkeypatch.setattr(S2.subprocess, "run", fake)
    monkeypatch.setenv("USER", "u")
    fake.result = dict(stdout="50 exp03-todo12-s2-repro\n51 exp03-todo12-s1-check\n52 exp03-todo12-s2-reprox\n",
                       stderr="", returncode=0)
    assert real() == ["50 exp03-todo12-s2-repro"] and calls[-1] == ["squeue", "-u", "u", "-h", "-o", "%i %j"]
    fake.result = dict(stdout="", stderr="", returncode=0)
    assert real() == []
    fake.result = dict(stdout="", stderr="slurm_load_jobs error", returncode=1)
    with pytest.raises(S2.S2Error, match="is unknown"):
        real()


def test_r13_judged_commits_are_recorded(tmp_path):
    six(tmp_path)
    s2_ledger(tmp_path, "muonh", 2, 112, "3.27864", commit="e" * 40)
    out = s2check(tmp_path)
    assert out["judged_commits"] == dict(commits=[C40, "e" * 40], all_same=False)
    assert out["verdicts"]["muonh"]["verdict"] == "pass"  # recorded only


def test_r14_a_method_with_one_run_marked_invalid_at_step_k_is_not_judged(tmp_path):
    six(tmp_path)  # muonw: jobs 100, 101, 102, started at 6,000-6,120 s
    # muonw seed 2 (job 102) reached step K, was marked invalid at 10,000 s, and was run again (job 200, 12,000 s)
    s2_ledger(tmp_path, "muonw", 2, 102, invalid=True, invalid_reason="the tree changed after training",
              invalidated_at=at(10_000))
    s2_ledger(tmp_path, "muonw", 2, 200)
    out = s2check(tmp_path)
    v = out["verdicts"]["muonw"]
    assert v["verdict"] == "incomplete" and "mean" not in v and any("R14" in w for w in v["incomplete_because"])
    assert [x["job_id"] for x in out["invalid_step_k_or_diverged"]] == ["102"]
    assert out["machinery"]["muonw"]["verdict"] == "incomplete"  # R15: 3 judged runs, J1 incomplete
    # all three marked invalid (at 11,000 s) and run anew after it: judged
    for s in (0, 1):
        s2_ledger(tmp_path, "muonw", s, 100 + s, invalid=True, invalid_reason="all three run anew (R4)",
                  invalidated_at=at(11_000))
        s2_ledger(tmp_path, "muonw", s, 201 + s)
    out = s2check(tmp_path)
    assert out["verdicts"]["muonw"]["verdict"] == "pass" and len(out["invalid_step_k_or_diverged"]) == 3
    assert out["machinery"]["muonw"]["verdict"] == "pass"
    # a run of the new generation that started before the latest mark (11,000 s) is not after it
    s2_ledger(tmp_path, "muonw", 1, 201, start_epoch=T0 + 10_500)
    assert s2check(tmp_path)["verdicts"]["muonw"]["verdict"] == "incomplete"
    # an invalid run that neither reached step K nor diverged does not hold the method back
    s2_ledger(tmp_path, "muonh", 0, 300, invalid=True, invalid_reason="x", status="failed", final_step=None,
              final_val_loss_text=None, final_val_loss=None)
    assert s2check(tmp_path)["verdicts"]["muonh"]["verdict"] == "pass"
    # revision 4, R16: the same run diverged before step K; marking it invalid does not let seed 0 be replaced
    s2_ledger(tmp_path, "muonh", 0, 300, invalid=True, invalid_reason="x", status="failed", final_step=1500,
              final_val_loss_text=None, final_val_loss=None, diverged=True)
    v = s2check(tmp_path)["verdicts"]["muonh"]
    assert v["verdict"] == "incomplete" and any("R16" in w for w in v["incomplete_because"])


def test_r14_d4_one_run_marked_invalid_with_the_smallest_job_id_is_not_judged(tmp_path):
    """D4: 100, 101 and 102 ended; 100 is marked invalid and 200 run. 101, 102 and 200 all have job ids above 100,
    but 101 and 102 started before the mark: not judged."""
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="the tree changed after training",
              invalidated_at=at(10_000))
    s2_ledger(tmp_path, "muonw", 0, 200)
    out = s2check(tmp_path)
    v = out["verdicts"]["muonw"]
    assert v["verdict"] == "incomplete" and v["seeds_judged"] == [0, 1, 2] and "mean" not in v
    why = [w for w in v["incomplete_because"] if "R14" in w]
    assert len(why) == 1 and "_s1_j101" in why[0] and "_s2_j102" in why[0] and "_s0_j200" not in why[0]
    assert at(10_000) in why[0]
    assert out["machinery"]["muonw"]["verdict"] == "incomplete" and out["pairs"]["w"]["to_stage3"] is False
    assert out["verdicts"]["muonh"]["verdict"] == "pass"


@pytest.mark.parametrize("value", [None, "", "yesterday", "2026-11-05T00:00:00", 1793000000])
def test_r14_an_invalidated_at_that_cannot_be_read_stops_the_check(tmp_path, monkeypatch, value):
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="x", invalidated_at=value)
    s2_ledger(tmp_path, "muonw", 0, 200)
    with pytest.raises(S2.S2Error, match="invalidated_at of .* cannot be read as a time with its offset; no verdict"):
        s2check(tmp_path)
    monkeypatch.setattr(S2, "stage2_queue", lambda: [])
    out = tmp_path / "o" / "s2.json"
    assert S2.main(["--ledger-dir", str(tmp_path), "--out", str(out)]) == 2 and not out.exists()


def test_r14_train_blocked(tmp_path):
    led = tmp_path / "ledger"
    for s in (0, 1):  # started at 2,400 and 2,460 s
        write_train_ledger(led, "muonw", s, 40 + s, status="complete", final_step=3250, final_val_loss_text="3.278")
    write_train_ledger(led, "muonw", 2, 42, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at=at(10_000))
    write_train_ledger(led, "muonh", 0, 50, invalid=True, invalid_reason="x")  # did not reach step K
    write_train_ledger(led, "muonh", 1, 49)
    got = CL.train_blocked(led, 2, "repro", repo=tmp_path / "repo")
    assert list(got) == ["muonw"] and "R14" in got["muonw"] and "_s2_j42: the ledger's final_step is 3250" in got[
        "muonw"] and "_s0_j40, " in got["muonw"] and at(10_000) in got["muonw"]
    # D4: the run marked invalid has the smallest job id; the others, with larger ids, started before the mark
    write_train_ledger(led, "muonw", 2, 42, status="complete", final_step=3250, final_val_loss_text="3.278")
    write_train_ledger(led, "muonw", 0, 40, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at=at(10_000))
    got = CL.train_blocked(led, 2, "repro", repo=tmp_path / "repo")
    assert list(got) == ["muonw"] and "_s1_j41, " in got["muonw"] and "_s2_j42" in got["muonw"]
    # an invalidated_at that cannot be read blocks the method
    write_train_ledger(led, "muonw", 0, 40, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at="2026-11-05 noon")
    assert "invalidated_at cannot be read" in CL.train_blocked(led, 2, "repro", repo=tmp_path / "repo")["muonw"]
    # all three marked invalid and the new generation started after the mark: not blocked
    for s, job in ((0, 40), (1, 41), (2, 42)):
        write_train_ledger(led, "muonw", s, job, status="complete", final_step=3250, final_val_loss_text="3.278",
                           invalid=True, invalid_reason="all three run anew", invalidated_at=at(10_000))
        write_train_ledger(led, "muonw", s, 60 + s, start_epoch=T0 + 20_000)
    assert CL.train_blocked(led, 2, "repro", repo=tmp_path / "repo") == {}
    # an invalid run whose records cannot be read counts as one that reached step K
    write_train_ledger(led, "muonh", 0, 50, invalid=True, invalid_reason="x", slurm=None)
    (tmp_path / "repo" / "logs" / "exp03-todo12-s2-repro-50.out").unlink()
    got = CL.train_blocked(led, 2, "repro", repo=tmp_path / "repo")
    assert list(got) == ["muonh"] and "cannot be told" in got["muonh"]
    assert CL.train_blocked(led, 3, "repro", repo=tmp_path / "repo") == {}


def test_r4_r14_submit_missing_does_not_fill_these_seeds(tree):
    for s in (0, 1, 2):
        tree.ledger_rec("muonw", s, 40 + s, status="complete", final_step=3250, final_val_loss_text="3.27800")
    # R4: muonh seed 0 reached step K but is not judged (the tree changed): its valid ledger keeps missing away
    tree.ledger_rec("muonh", 0, 50, status="complete", tree_changed=True, final_step=3250, final_val_loss_text="3.278")
    # R14 (D4): muonw seed 0 (job 40, the smallest id) marked invalid after it reached step K; seeds 1 and 2 of the same
    # generation started before the mark
    tree.ledger_rec("muonw", 0, 40, status="complete", final_step=3250, final_val_loss_text="3.27800", invalid=True,
                    invalid_reason="x", invalidated_at=at(10_000))
    res = tree.run("todo12_s2_submit.sh", "missing")
    assert res.returncode == 0, res.stderr
    assert [(e["CMP_METHOD"], e["CMP_SEED"]) for _, e, _ in s2_env_lines(res.stdout)] == [("muonh", "1"),
                                                                                          ("muonh", "2")]
    assert "muonw: no seed submitted: invalid run(s) that reached step K" in res.stdout and "R14" in res.stdout
    assert "muonh seed 0: a valid ledger exists; not submitted" in res.stdout
    # all three of muonw marked invalid: missing submits muonw's three seeds anew
    for s in (1, 2):
        tree.ledger_rec("muonw", s, 40 + s, status="complete", final_step=3250, final_val_loss_text="3.27800",
                        invalid=True, invalid_reason="all three run anew (R4)", invalidated_at=at(10_000))
    res = tree.run("todo12_s2_submit.sh", "missing")
    assert [(e["CMP_METHOD"], e["CMP_SEED"]) for _, e, _ in s2_env_lines(res.stdout)] == [
        ("muonw", "0"), ("muonw", "1"), ("muonw", "2"), ("muonh", "1"), ("muonh", "2")]


def stage1_ledger(d, job):
    """A minimal stage 1 ledger (the check job's sub-run det-muonw) for invalidate."""
    rid = CL.s1_run_id("det-muonw", str(job))
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rid}.json").write_text(json.dumps(dict(experiment="exp03", todo="todo12", stage=1, run_id=rid,
                                                   role="step6_muoncmp_s1_check", job_id=str(job), status="complete")))
    return d / f"{rid}.json"


def test_r14_invalidate_marks_a_training_ledger_only_with_its_stage_out_of_the_queue(tmp_path, monkeypatch):
    tags = []
    monkeypatch.setattr(CL.SL, "add_wandb_tag", lambda ids: tags.append(list(ids)) or [])
    led = tmp_path / "ledger"
    rec = write_train_ledger(led, "muonw", 0, 40, status="complete")
    path = led / f"{rec['run_id']}.json"
    before = path.read_bytes()
    for queue in (["exp03-todo12-s2-repro"], ["exp03-todo12-s1-check", "exp03-todo12-s2-repro"]):
        with pytest.raises(CL.LedgerError, match="a exp03-todo12-s2-repro job is in the queue.*nothing is written"):
            CL.invalidate(led, "40", "the tree changed", queue_names=lambda q=queue: q)
        assert path.read_bytes() == before

    def unknown():
        raise CL.LedgerError("squeue -u u failed (exit 1: down); whether a job is in the queue is unknown")
    with pytest.raises(CL.LedgerError, match="is unknown; a training ledger is marked only when its stage's jobs are"):
        CL.invalidate(led, "40", "the tree changed", queue_names=unknown)
    assert path.read_bytes() == before and tags == []
    # this process has no squeue: the command line refuses too
    assert CL.main(["invalidate", "--job", "40", "--reason", "x", "--ledger-dir", str(led)]) == 1
    assert path.read_bytes() == before
    # jobs of another stage or test do not hold it
    CL.invalidate(led, "40", "the tree changed", queue_names=lambda: ["exp03-todo12-s3-lr", "exp03-todo12-s1-check",
                                                                       "exp03-todo12-s2-repro2"])
    done = json.loads(path.read_text())
    assert done["invalid"] is True and CL.epoch_of(done["invalidated_at"]) is not None and tags == [[rec["run_id"]]]


def test_r14_invalidate_of_stage_1_is_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(CL.SL, "add_wandb_tag", lambda ids: [])
    path = stage1_ledger(tmp_path / "ledger", 30)
    CL.invalidate(tmp_path / "ledger", "30", "x", queue_names=lambda: pytest.fail("the queue is asked for stage 1"))
    assert json.loads(path.read_text())["invalid"] is True


def test_r14_queue_job_names(monkeypatch):
    calls = []

    def fake(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(**fake.result)
    monkeypatch.setattr(CL.subprocess, "run", fake)
    monkeypatch.setenv("USER", "u")
    fake.result = dict(stdout="exp03-todo12-s2-repro\n\nexp03-todo9-s3-x\n", stderr="", returncode=0)
    assert CL.queue_job_names() == ["exp03-todo12-s2-repro", "exp03-todo9-s3-x"]
    assert calls[-1] == ["squeue", "-u", "u", "-h", "-o", "%j"]
    fake.result = dict(stdout="", stderr="slurm_load_jobs error", returncode=1)
    with pytest.raises(CL.LedgerError, match="is unknown"):
        CL.queue_job_names()


def test_r14_epoch_of():
    assert CL.epoch_of(at(0)) == T0 and CL.epoch_of("2026-11-05T05:00:00+00:00") == T0
    for bad in (None, "", "2026-11-05T00:00:00", "x", 5):
        assert CL.epoch_of(bad) is None


def test_r3_submit_reads_the_queue_and_the_ledgers_again_after_yes(tree):
    tree.ledger.mkdir(parents=True)
    later = write_train_ledger(tree.tmp / "later", "muonw", 1, 60, repo=tree.repo)  # a submission while it waited
    res = tree.run("todo12_s2_submit.sh", "all", dry=False, stdin="yes\n", FAKE_LATER=str(tree.tmp / "seen"),
                   FAKE_QUEUE_LATER="7 exp03-todo12-s2-repro /elsewhere abc muonh s2",
                   FAKE_LEDGER_LATER=str(tree.tmp / "later" / f"{later['run_id']}.json"),
                   FAKE_LEDGER_DIR=str(tree.ledger))
    assert res.returncode == 1
    assert "muonw seed 1: a valid ledger of it exists now; not submitted" in res.stderr
    assert "muonh seed 2: a exp03-todo12-s2-repro job of it is in the queue now; not submitted" in res.stderr
    assert [x for x in res.stdout.splitlines() if x.endswith(" 9001")] == [
        "muonw s0 9001", "muonw s2 9001", "muonh s0 9001", "muonh s1 9001"]
    assert len(tree.calls()) == 4


def test_r3_submit_retry_checks_the_retry_again_after_yes(tree):
    tree.ledger_rec("muonh", 1, 40)  # failed, stopped by the time limit
    other = write_train_ledger(tree.tmp / "later", "muonh", 1, 45, repo=tree.repo)  # a retry submitted meanwhile
    res = tree.run("todo12_s2_submit.sh", "retry", "40", dry=False, stdin="yes\n", FAKE_LATER=str(tree.tmp / "seen"),
                   FAKE_LEDGER_LATER=str(tree.tmp / "later" / f"{other['run_id']}.json"),
                   FAKE_LEDGER_DIR=str(tree.ledger))
    assert res.returncode == 1 and "the retry of job 40 no longer passes train-precheck; not submitted" in res.stderr
    assert tree.calls() == []


R7_JOB = ["TORCHDYNAMO_VERBOSE", "TORCH_COMPILE_DEBUG", "TORCHINDUCTOR_CACHE_DIR", "NVIDIA_TF32_OVERRIDE", "WANDB_MODE",
          "PYTHONPATH"]


@pytest.mark.parametrize("name", R7_JOB + ["RETRY_OF", "SUBMIT_COMMIT", "CAP_MIN"])
def test_r7_submit_refuses_these_variables_in_the_shell(tree, name):
    for dry in (True, False):
        res = tree.run("todo12_s2_submit.sh", "all", dry=dry, stdin="yes\n", **{name: "1"})
        assert res.returncode == 1 and f"this shell has {name}" in res.stderr, (dry, res.stderr)
    assert tree.calls() == []


def test_r7_submit_takes_the_names_that_are_not_refused(tree):
    res = tree.run("todo12_s2_submit.sh", "all", TORCH_HOME="/t", WANDB_DIR="/w", PYTHONHASHSEED="0",
                   CAP_MINUTES="1", NVIDIA_VISIBLE_DEVICES="all")
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("name", R7_JOB)
def test_r7_sbatch_refuses_these_variables_in_its_environment(tree, name):
    res = tree.job(**{name: "1"})
    assert res.returncode == 1 and f"the job's environment has {name}" in res.stderr, res.stderr
    assert not (tree.project / "runs").exists() and not tree.ledger.exists()


def test_r13_a_whole_job_marks_a_tree_that_changed_during_training(tree):
    """todo12_train.sbatch without DRY_RUN, with stand-ins for torchrun, nvidia-smi and the upload: the ledger is
    started and ended inside the job (R10), and an untracked file made while it trained is tree_changed (R13)."""
    res = tree.job(dry=False, FAKE_DIRTY=str(tree.repo / "stray.txt"))
    assert res.returncode == 1, res.stderr  # the stand-in trains nothing: the run is failed
    assert "git status --porcelain after the run: ?? stray.txt" in res.stderr
    rid = "exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s0_j4321"
    done = json.loads((tree.ledger / f"{rid}.json").read_text())
    assert done["tree_changed"] is True and done["head_after"] == tree.head
    assert done["tree_changed_note"] == "git status --porcelain after the run: ?? stray.txt"
    assert (done["slurm_job_id"], done["finish_slurm_job_id"], done["cluster"]) == ("4321", "4321", "bridges2")
    assert done["env_snapshot"]["values"]["SLURM_CLUSTER_NAME"] == "bridges2" and done["status"] == "failed"
    # a job with nothing changed while it trained (seed 1: seed 0 has a valid ledger now)
    (tree.repo / "stray.txt").unlink()
    res = tree.job(dry=False, SLURM_JOB_ID="4322", CMP_SEED="1")
    done = json.loads((tree.ledger / "exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s1_j4322.json").read_text())
    assert done["tree_changed"] is False and done["tree_changed_note"] is None, res.stderr


# ----------------------------------------------------------------------------- 8. spec 14-3 revision 4 (R16-R21)

DIVERGED = dict(status="failed", final_step=1500, final_val_loss_text=None, final_val_loss=None, diverged=True,
                run_check_ok=None)


@pytest.mark.parametrize("how", ["ledger", "log"])
def test_r16_a_run_that_diverged_before_step_k_marked_invalid_does_not_let_its_seed_be_replaced(tmp_path, how):
    """F1: muonw seed 0 (job 100) diverged before step K, so muonw would be stopped; it is marked invalid and seed 0 run
    again (job 200). The method is incomplete, not judged; with all three run anew it is judged."""
    six(tmp_path)
    over = dict(DIVERGED, diverged=True if how == "ledger" else None, status="failed" if how == "ledger" else "running")
    rec = json.loads(s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="diverged",
                               invalidated_at=at(10_000), **over).read_text())
    if how == "log":  # the ledger's end was never written: the NaN is in the log only
        val_log(rec, {0: "10.80000", 125: "4.50000", 1500: "nan"})
    s2_ledger(tmp_path, "muonw", 0, 200)
    out = s2check(tmp_path)
    v = out["verdicts"]["muonw"]
    assert v["verdict"] == "incomplete" and "mean" not in v and v["seeds_judged"] == [0, 1, 2]
    assert any("R16" in w and "_s1_j101" in w for w in v["incomplete_because"])
    (x,) = out["invalid_step_k_or_diverged"]
    assert x["run_id"] == rec["run_id"] and "diverged" in " ".join(x["where"])
    assert out["machinery"]["muonw"]["verdict"] == "incomplete"
    # all three marked invalid and run anew after the mark: judged
    for s in (1, 2):
        s2_ledger(tmp_path, "muonw", s, 100 + s, invalid=True, invalid_reason="all three run anew (R4)",
                  invalidated_at=at(11_000))
        s2_ledger(tmp_path, "muonw", s, 200 + s)
    assert s2check(tmp_path)["verdicts"]["muonw"]["verdict"] == "pass"


def test_r16_whether_an_invalid_run_diverged_cannot_be_told(tmp_path):
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="x", status="failed", final_step=1500,
              final_val_loss_text=None, final_val_loss=None, diverged=None)
    shutil.rmtree(tmp_path / "runs" / "exp03-todo12-s2-repro_j100")  # its Track 3 log cannot be read
    with pytest.raises(S2.S2Error, match="whether it reached step 3250 or diverged cannot be told"):
        s2check(tmp_path)


def test_r16_train_blocked_and_missing_count_a_run_that_diverged(tree):
    for s in (0, 1, 2):
        tree.ledger_rec("muonw", s, 40 + s, status="complete", final_step=3250, final_val_loss_text="3.27800")
    tree.ledger_rec("muonw", 0, 40, invalid=True, invalid_reason="diverged", invalidated_at=at(10_000), **DIVERGED)
    got = CL.train_blocked(tree.ledger, 2, "repro", repo=tree.repo)
    assert list(got) == ["muonw"] and "diverged (the ledger's mark)" in got["muonw"] and "R16" in got["muonw"]
    res = tree.run("todo12_s2_submit.sh", "missing")
    assert res.returncode == 0, res.stderr
    assert [(e["CMP_METHOD"], e["CMP_SEED"]) for _, e, _ in s2_env_lines(res.stdout)] == [
        ("muonh", "0"), ("muonh", "1"), ("muonh", "2")]
    assert "muonw: no seed submitted: invalid run(s) that reached step K or diverged" in res.stdout
    # divergence that cannot be told (no run directory, no Slurm output) blocks as well
    tree.ledger_rec("muonh", 2, 52, status="complete")
    tree.ledger_rec("muonh", 0, 50, invalid=True, invalid_reason="x", make_work=False, slurm=None)
    got = CL.train_blocked(tree.ledger, 2, "repro", repo=tree.repo)
    assert "cannot be told" in got["muonh"]


def write_fake_git(tree):
    """git on the job's PATH: with FAKE_GIT_WARN, every status prints a warning on stderr (exit 0); with
    FAKE_GIT_FAIL, a status after the torchrun stand-in left FAKE_TRAINED exits 128."""
    real = shutil.which("git")
    (tree.bin / "git").write_text(f"""#!/bin/sh
case " $* " in
    *" status "*)
        [ -z "$FAKE_GIT_WARN" ] || echo "warning: could not open directory 'x/': Permission denied" >&2
        if [ -n "$FAKE_GIT_FAIL" ] && [ -e "$FAKE_TRAINED" ]; then
            {real} "$@" > /dev/null
            exit 128
        fi ;;
esac
exec {real} "$@"
""")
    (tree.bin / "git").chmod(0o755)


@pytest.mark.parametrize("kw, changed, note", [
    (dict(FAKE_GIT_WARN="1"), False, None),
    (dict(FAKE_GIT_WARN="1", FAKE_GIT_FAIL="1"), True, "git status --porcelain failed after the run (exit 128)"),
])
def test_r17_only_the_stdout_of_git_status_counts_after_training(tree, kw, changed, note):
    write_fake_git(tree)
    res = tree.job(dry=False, FAKE_TRAINED=str(tree.tmp / "trained"), **kw)
    assert "warning: could not open directory" in res.stderr  # left in the job's output
    done = json.loads((tree.ledger / "exp03-step6-muoncmp-s2_repro_muonw_B524288_K3250_s0_j4321.json").read_text())
    assert done["tree_changed"] is changed and done["tree_changed_note"] == note, res.stderr
    assert done["head_after"] == (tree.head if changed else None)


@pytest.mark.parametrize("kw, err", [
    (dict(FAKE_SCONTROL="ClusterName             = anvil"), "ClusterName is anvil, not bridges2"),
    (dict(FAKE_SCONTROL="SchedulerType = sched/backfill"), "scontrol show config gave no ClusterName"),
    (dict(FAKE_SCONTROL_EXIT="1"), "scontrol show config gave no ClusterName"),
    (dict(PATH=None), "scontrol show config gave no ClusterName"),
])
def test_r18_submit_stops_on_another_cluster_or_none(tree, kw, err):
    if "PATH" in kw:  # no scontrol at all: the stand-ins without it
        (tree.bin / "scontrol").unlink()
        kw = {}
    for dry in (True, False):
        res = tree.run("todo12_s2_submit.sh", "all", dry=dry, stdin="yes\n", **kw)
        assert res.returncode == 1 and err in res.stderr, (dry, res.stderr)
    assert tree.calls() == []
    assert CL.main(["train-cluster"]) == 0


def test_r18_submit_shows_the_cluster(tree):
    res = tree.run("todo12_s2_submit.sh", "all")
    assert res.returncode == 0 and "cluster bridges2 (scontrol show config) = EXPECTED_CLUSTER" in res.stdout


def test_r19_invalid_runs_are_counted_and_a_new_generation_counts_anew(tmp_path):
    led = tmp_path / "ledger"
    t = tid("muonw", 0)
    # job 40 failed before training and was marked invalid; 41 ran instead and 42 retried it
    write_train_ledger(led, "muonw", 0, 40, invalid=True, invalid_reason="x")
    write_train_ledger(led, "muonw", 0, 41)
    assert "retry 2 of at most 2" in precheck(led, t, "41", lambda j: False)[0]
    write_train_ledger(led, "muonw", 0, 42, retry_of_job="41")
    with pytest.raises(CL.LedgerError, match=r"this identity has 3 runs, valid and invalid, in all"):
        precheck(led, t, "42", lambda j: False)
    # nor a run submitted anew (missing) once 42 is marked invalid too
    write_train_ledger(led, "muonw", 0, 42, retry_of_job="41", invalid=True, invalid_reason="x")
    write_train_ledger(led, "muonw", 0, 41, invalid=True, invalid_reason="x")
    with pytest.raises(CL.LedgerError, match="this identity has 3 runs"):
        precheck(led, t)
    # a new generation: muonw seed 1 reached step K and was marked invalid at 10,000 s; the runs of seed 0 started
    # before it are not counted, a run started after it is
    write_train_ledger(led, "muonw", 1, 45, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="the tree changed", invalidated_at=at(10_000))
    assert precheck(led, t) == ["no valid ledger of this run"]
    write_train_ledger(led, "muonw", 0, 200)  # started at 12,000 s
    assert "retry 1 of at most 2" in precheck(led, t, "200", lambda j: False)[0]
    # the mark's time cannot be read: the runs of the generation cannot be counted
    write_train_ledger(led, "muonw", 1, 45, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at="noon")
    with pytest.raises(CL.LedgerError, match="cannot be counted .*R19"):
        precheck(led, t, "200", lambda j: False)
    # another method's marks do not start a new generation of this one
    write_train_ledger(led, "muonw", 1, 45, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at=at(10_000))
    write_train_ledger(led, "muonh", 0, 46, status="complete", final_step=3250, final_val_loss_text="3.278",
                       invalid=True, invalid_reason="x", invalidated_at=at(13_000))
    assert "retry 1 of at most 2" in precheck(led, t, "200", lambda j: False)[0]


def test_r20_retry_refuses_a_method_train_blocked_names(tree):
    tree.ledger_rec("muonw", 0, 40)  # failed by the time limit: retriable by itself
    tree.ledger_rec("muonw", 1, 41, invalid=True, invalid_reason="diverged", invalidated_at=at(10_000), **DIVERGED)
    res = tree.run("todo12_s2_submit.sh", "retry", "40")
    assert res.returncode == 1 and "muonw: no seed is retried: invalid run(s) that reached step K or diverged" in \
        res.stderr and "R20" in res.stderr
    assert tree.calls() == []


def test_r20_the_check_after_yes_does_not_submit_a_method_train_blocked_names(tree):
    tree.ledger.mkdir(parents=True)
    tree.ledger_rec("muonw", 0, 40, status="complete", final_step=3250, final_val_loss_text="3.27800")
    # while the script waits for its answer, muonw seed 1's run (job 41) diverges and is marked invalid
    later = write_train_ledger(tree.tmp / "later", "muonw", 1, 41, repo=tree.repo, invalid=True,
                               invalid_reason="diverged", invalidated_at=at(10_000), **DIVERGED)
    res = tree.run("todo12_s2_submit.sh", "missing", dry=False, stdin="yes\n", FAKE_LATER=str(tree.tmp / "seen"),
                   FAKE_LEDGER_LATER=str(tree.tmp / "later" / f"{later['run_id']}.json"),
                   FAKE_LEDGER_DIR=str(tree.ledger))
    assert res.returncode == 1
    for s in (1, 2):
        assert f"muonw seed {s}: train-blocked names muonw now" in res.stderr
    assert [x for x in res.stdout.splitlines() if x.endswith(" 9001")] == [
        "muonh s0 9001", "muonh s1 9001", "muonh s2 9001"]


@pytest.mark.parametrize("over, msg", [
    (dict(invalidated_at=at(6000 + 3000)), "not after its end_time"),  # marked before the run ended
    (dict(invalidated_at=at(6000 + 3600)), "not after its end_time"),  # at the very second it ended
    (dict(end_time=None, invalidated_at=at(5000)), "not after its start_time"),
    (dict(end_time=None, start_time=None), "neither an end_time nor a start_time that can be read"),
    (dict(end_time="later", start_time="earlier"), "neither an end_time nor a start_time that can be read"),
])
def test_r21_a_mark_not_after_the_runs_end_stops_the_check(tmp_path, monkeypatch, over, msg):
    six(tmp_path)
    s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="x", **dict(dict(invalidated_at=at(10_000)),
                                                                                    **over))
    s2_ledger(tmp_path, "muonw", 0, 200)
    with pytest.raises(S2.S2Error, match=re.escape(msg)):
        s2check(tmp_path)
    monkeypatch.setattr(S2, "stage2_queue", lambda: [])
    out = tmp_path / "o" / "s2.json"
    assert S2.main(["--ledger-dir", str(tmp_path), "--out", str(out)]) == 2 and not out.exists()
    # a mark after the run's end passes to the verdicts
    s2_ledger(tmp_path, "muonw", 0, 100, invalid=True, invalid_reason="x", invalidated_at=at(6000 + 3601))
    assert s2check(tmp_path)["verdicts"]["muonw"]["verdict"] == "incomplete"


def test_r12_a_summary_without_config_fails_the_record_check(tmp_path):
    path, rec, work = started(tmp_path)
    check = fake_train_run(work, rec)
    summary = json.loads((work / "sweep" / "summary.json").read_text())
    del summary["config"]
    (work / "sweep" / "summary.json").write_text(json.dumps(summary))
    assert finish(path, 0, check, False)[1] == "complete"  # the status does not depend on the record check
    done = json.loads(path.read_text())
    assert done["run_check_ok"] is False and done["config_mismatches"] == ["summary.json has no config to compare"]
    assert done["run_check_note"] == "summary.json has no config to compare"
