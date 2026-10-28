"""Spec 10-1 sec. 10 as changed by revision 1 R6 (exp03 TODO1, record #36 only): the code extraction, the Track 3 log
reader, the criterion and the condition to go on, the choice of runs, the ledger, the data manifest, the W&B upload
(wandb mocked) and the job scripts with stand-ins for nvidia-smi, squeue, sacct, sbatch, python and torchrun. CPU
only, no network. The checks against the real public logs run only when TRACK3_REPO names a clone of
KellerJordan/modded-nanogpt at 4ea6b93 (skipped otherwise)."""
import json
import math
import os
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(EXP))
import extract_track3_code as X  # noqa: E402
import todo1_check as C  # noqa: E402
import track3_data_manifest as M  # noqa: E402
import track3_ledger as L  # noqa: E402
import track3_log as LOG  # noqa: E402
import upload_track3_wandb as W  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
TRACK3_REPO = os.environ.get("TRACK3_REPO")
needs_clone = pytest.mark.skipif(not TRACK3_REPO, reason="TRACK3_REPO is not set (a clone of modded-nanogpt at 4ea6b93)")
SEP = b"=" * 100 + b"\n"
T = 3250  # train_steps and the compared step of #36
SHA_36 = "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec"  # revision 1 R1
VALUES_36 = [3.27722, 3.27941, 3.27699, 3.28091, 3.27822, 3.28034, 3.27873, 3.27932, 3.27720, 3.27825]  # R1


def fmt(val):
    """5 decimals as the code prints them, unless the value has more (the gate tests use 6)."""
    return f"{val:.5f}" if not math.isfinite(val) or round(val, 5) == val else repr(val)


def val_line(step, total, val, t=1.0, avg="10.00"):
    return f"step:{step}/{total} val_loss:{fmt(val)} train_time:{t:.3f}s step_avg:{avg}ms\n".encode()


def log_bytes(code, trials, header=b"Running PyTorch 2.14.0+cu130 compiled for CUDA 13.0 on fake with world_size 1\n"):
    """A log as the Track 3 code writes it: print0(code) adds one newline to the file's bytes."""
    out = code + b"\n" + SEP + header + SEP
    for points in trials:
        out += b"".join(val_line(*p) for p in points)
    return out


def trial_points(value, end=None, nan_at=None, early=(4.58616, 4.09849)):
    """Val points of one run whose step-3250 value is value and whose steps 125 and 250 are early; end cuts the run
    after that step."""
    vals = {0: 10.82584, 125: early[0], 250: early[1], T: value}
    return [(s, T, float("nan") if s == nan_at else vals[s], float(s) / 10) for s in (0, 125, 250, T)
            if end is None or s <= end]


def code_bytes():
    return (L.CODE_DIR / L.RECORDS["muon36"]["code"]).read_bytes()


def rid(rep, job):
    return L.run_ids("muon36", job, rep)[0]


# nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30
GPU_CSV = ("2026/10/24 21:00:00.000, 1024, 81559, 0\n2026/10/24 21:00:30.000, 40123, 81559, 97\n"
           "2026/10/24 21:01:00.000, 39000, 81559, 95\n")


def make_job(root, rep, job, value, commit=COMMIT, code=None, end=None, nan_at=None, exit_code=0, retry_of=None,
             ledger_dir=None, gpu_csv=GPU_CSV, early=(4.58616, 4.09849)):
    """The ledger and the Track 3 log of one finished muon36 job, through track3_ledger start and finish."""
    root = Path(root)
    ledger_dir = Path(ledger_dir or root / "ledger")
    work = root / "runs" / f"exp03-todo1-muon36-r{rep}_j{job}"
    (work / "logs").mkdir(parents=True)
    manifest, pip = root / "manifest.json", work / "pip_freeze.txt"
    if not manifest.exists():
        manifest.write_text("{}\n")
    pip.write_text("torch==2.14.0\n")
    recs = L.start_records("muon36", job, commit, "NVIDIA H100 80GB HBM3", 2, manifest, {"torch": "2.14.0"}, pip, work,
                           "host", rep, retry_of=retry_of, gpu_memory="81559 MiB")
    L.start(ledger_dir, recs)
    log = log_bytes(code_bytes() if code is None else code, [trial_points(value, end=end, nan_at=nan_at, early=early)])
    (work / "logs" / "abc.txt").write_bytes(log)
    if gpu_csv is not None:
        (work / "gpu_memory.csv").write_text(gpu_csv)
    return L.finish(ledger_dir, "muon36", job, work, exit_code, False, rep)


# ----------------------------------------------------------------------------- 1. extraction

def test_extraction_takes_the_bytes_before_the_separator():
    code = b'"""doc"""\nimport os\r\n\nprint("x")  \n\n'
    log = code + SEP + b"Running PyTorch\n" + SEP + val_line(0, 10, 10.8)
    digest = X.sha256(code)
    assert X.code_part(log, 5, digest, "t") == code
    with pytest.raises(X.ExtractError, match="5 lines before"):
        X.code_part(log, 4, digest, "t")
    with pytest.raises(X.ExtractError, match="SHA-256"):
        X.code_part(log, 5, "0" * 64, "t")
    with pytest.raises(X.ExtractError, match="no line starting with ===="):
        X.code_part(code, 5, digest, "t")


def test_extraction_never_replaces_files(tmp_path):
    files = {"a.py": (b"x\n", dict(path="p", lines="1-1", log_sha256="0" * 64))}
    X.write(files, tmp_path / "new", "2026-10-24T00:00:00-04:00")
    assert (tmp_path / "new" / "a.py").read_bytes() == b"x\n"
    digest = X.sha256(b"x\n")
    assert (tmp_path / "new" / "SHA256SUMS").read_text() == f"{digest}  third_party/modded_nanogpt/a.py\n"
    old = tmp_path / "old"
    old.mkdir()
    (old / "a.py").write_bytes(b"keep\n")
    with pytest.raises(X.ExtractError, match="already has files"):
        X.write(files, old, "now")
    assert (old / "a.py").read_bytes() == b"keep\n" and not (old / "SHA256SUMS").exists()


CODE_SYN = b'"""train_gpt_simple.py"""\nprint("x")\n'


def fake_36_repo(tmp, monkeypatch, logs=10, bad_log=None, mentor_differs=False):
    """A repository shaped like modded-nanogpt for --add-36: the code at the mentor's commit, then the code and its
    logs at HEAD; the module's commits, line counts and SHA-256 are pointed at it."""
    repo = tmp / "mng"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    path = repo / X.CODE_36[1]
    path.parent.mkdir(parents=True)
    path.write_bytes(CODE_SYN + (b"# older\n" if mentor_differs else b""))
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "mentor"], check=True)
    mentor = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    path.write_bytes(CODE_SYN)
    d = repo / X.LOGS_36_DIR
    d.mkdir(parents=True)
    for k in range(logs):
        code = CODE_SYN + (b"# changed\n" if k == bad_log else b"")
        (d / f"{k:02d}.txt").write_bytes(log_bytes(code, [trial_points(3.279)]))
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "head"], check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(X, "COMMIT", head)
    monkeypatch.setattr(X, "COMMIT_MENTOR", mentor)
    monkeypatch.setattr(X, "CODE_36", (X.CODE_36[0], X.CODE_36[1], 2, X.sha256(CODE_SYN)))
    monkeypatch.setattr(X, "LOG_CODE_36", (3, X.sha256(CODE_SYN + b"\n")))
    return repo


def test_collect_36_takes_the_file_and_checks_the_logs(tmp_path, monkeypatch):
    repo = fake_36_repo(tmp_path, monkeypatch)
    data, src = X.collect_36(repo)
    assert data == CODE_SYN and len(src["logs"]) == 10 and src["path"] == X.CODE_36[1]


@pytest.mark.parametrize("case, message", [
    ("sha", "SHA-256"), ("lines", "2 lines, 3 expected"), ("log", r"\(03.txt\)"), ("nine", "9 entries"),
    ("mentor", "differs between"), ("head", "HEAD is"),
])
def test_collect_36_stops(tmp_path, monkeypatch, case, message):
    repo = fake_36_repo(tmp_path, monkeypatch, logs=9 if case == "nine" else 10, bad_log=3 if case == "log" else None,
                        mentor_differs=case == "mentor")
    if case == "sha":
        monkeypatch.setattr(X, "CODE_36", X.CODE_36[:3] + ("0" * 64,))
    elif case == "lines":
        monkeypatch.setattr(X, "CODE_36", X.CODE_36[:2] + (3, X.CODE_36[3]))
    elif case == "head":
        monkeypatch.setattr(X, "COMMIT", "f" * 40)
    with pytest.raises(X.ExtractError, match=message):
        X.collect_36(repo)


def test_add_36_appends_and_never_replaces(tmp_path):
    out = tmp_path / "tp"
    out.mkdir()
    for name in [n for n, *_ in X.CODES] + [n for n, _ in X.WHOLE]:
        (out / name).write_bytes(b"old\n")
    (out / "SHA256SUMS").write_text("aa  third_party/modded_nanogpt/x\n")
    (out / "SOURCE.md").write_text("# old\n")
    src = dict(path=X.CODE_36[1], logs=[("results/l.txt", "1" * 64)])
    X.add_36(b"code\n", src, out, "2026-10-24T20:00:00-04:00")
    name = X.CODE_36[0]
    assert (out / name).read_bytes() == b"code\n"
    assert (out / "SHA256SUMS").read_text() == (f"aa  third_party/modded_nanogpt/x\n"
                                                f"{X.sha256(b'code' + bytes([10]))}  third_party/modded_nanogpt/{name}\n")
    source = (out / "SOURCE.md").read_text()
    assert source.startswith("# old\n\n## track3_36_muon.py\n") and "results/l.txt" in source and X.COMMIT_MENTOR in source
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(X.ExtractError, match="already added"):
        X.add_36(b"other\n", src, out, "now")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    (out / name).unlink()
    (out / "LICENSE").unlink()
    with pytest.raises(X.ExtractError, match="missing"):
        X.add_36(b"code\n", src, out, "now")


def test_third_party_files_have_the_spec_sha256():
    """Spec 10-1 sec. 1.1 and 2, revision 1 R1 and R2, and spec 11-1 sec. 3: the committed copies, and SHA256SUMS
    lists exactly them, the four lines of 3cbe787 first, then the line of #36 and the line of #37 last."""
    out = REPO / "third_party" / "modded_nanogpt"
    for name, _, _, digest in X.CODES + [X.CODE_36, X.CODE_37]:
        assert X.sha256((out / name).read_bytes()) == digest
    assert X.CODE_36[3] == SHA_36
    names = [n for n, *_ in X.CODES] + [n for n, _ in X.WHOLE] + [X.CODE_36[0], X.CODE_37[0]]
    lines = (out / "SHA256SUMS").read_text().splitlines()
    assert [line.split("  ")[1] for line in lines] == [f"third_party/modded_nanogpt/{n}" for n in names]
    for line in lines:
        digest, rel = line.split("  ")
        assert X.sha256((REPO / rel).read_bytes()) == digest
    assert L.RECORDS["muon36"]["code"] == X.CODE_36[0]


# ----------------------------------------------------------------------------- 2. the real logs

@needs_clone
def test_real_36_code_logs_and_original_mean():
    repo = Path(TRACK3_REPO).expanduser()
    data, src = X.collect_36(repo)  # raises unless HEAD, 372 lines, the SHA-256, 5abb306 and the 10 logs agree
    assert X.sha256(data) == SHA_36 and data.count(b"\n") == 372
    assert data == code_bytes()
    assert len(src["logs"]) == 10
    values = []
    for path, digest in src["logs"]:
        raw = C.git_bytes(repo, path)
        log = LOG.parse(raw)
        assert X.sha256(raw) == digest and log.code == data + b"\n" and len(log.trials) == 1
        assert log.trials[0].finite() and log.trials[0].last().step == T
        values.append(log.trials[0].val(T))
    assert sorted(values) == sorted(VALUES_36)
    assert sum(C.exact(v) for v in values) / 10 == Fraction(3278659, 1000000)
    assert round(statistics.stdev(values), 5) == 0.00134
    trials, shas = C.original_runs(repo)  # the constant is checked against the logs
    assert len(trials) == 10 and len(shas) == 10


@needs_clone
def test_real_logs_still_give_the_files_of_3cbe787():
    """The #12 and #19 files stay as the record of 3cbe787 (revision 1); the extraction still reproduces them."""
    repo = Path(TRACK3_REPO).expanduser()
    files = X.collect(repo)
    for name, (data, _) in files.items():
        assert data == (REPO / "third_party" / "modded_nanogpt" / name).read_bytes()


# ----------------------------------------------------------------------------- 3. the criterion

def test_readme_examples_and_the_tolerances():
    assert round(C.pairwise(0.0, 15, 16, 10), 5) == 0.00167  # #13 against #11
    assert round(C.pairwise(-0.0002, 50, 20, 20), 5) == 0.00648  # #12 against #6
    assert round(C.tolerance(10), 7) == 0.0026331  # n = 3 against the 10 #36 runs
    assert round(C.tolerance(10, 1), 7) == 0.0041952  # the condition to go on (r1 alone)
    assert C.ORIGINAL["mean"] == Fraction(3278659, 1000000) and C.ORIGINAL["n"] == 10


def test_verdict_at_the_edges_of_the_range():
    m = float(C.ORIGINAL["mean"])
    v = C.verdict([m] * 3)
    lo, hi = v["pass_range"]
    assert v["verdict"] == C.PASS and (round(lo, 5), round(hi, 5)) == (3.27603, 3.28129)
    assert C.verdict([round(hi - 0.00001, 5)] * 3)["verdict"] == C.PASS
    assert C.verdict([round(hi + 0.00001, 5)] * 3)["verdict"] == C.FAIL
    assert C.verdict([round(lo - 0.00001, 5)] * 3)["verdict"] == C.FAIL  # both directions (todo1.md)
    v = C.verdict([3.27900, 3.27950, 3.28000])
    assert v["std"] == pytest.approx(0.0005) and set(v["reference"]) == {"coefficient_2", "track3_significance"}
    assert v["reference"]["track3_significance"]["lhs"] == pytest.approx((3.28 - 3.2795) * math.sqrt(3))
    # 2 x 0.0013 x sqrt(1/3 + 1/10) = 0.00171153 (revision 1 R5: 0.0017115)
    assert round(v["reference"]["coefficient_2"]["bound"], 8) == 0.00171153


# ----------------------------------------------------------------------------- 4. the condition to go on

def test_gate_value_at_0_0041_and_0_0043():
    for diff, holds in ((0.0041, True), (-0.0041, True), (0.0043, False), (-0.0043, False)):
        value = round(3.278659 + diff, 6)
        g = C.gate_value(value)
        assert g["holds"] is holds and g["diff"] == pytest.approx(diff, abs=1e-12)


@pytest.mark.parametrize("value, holds", [(3.282759, True), (3.274559, True), (3.282959, False), (3.274359, False)])
def test_gate_through_the_ledger_and_the_log(tmp_path, value, holds):
    make_job(tmp_path, 1, "101", value)
    make_job(tmp_path, 2, "102", 3.5)  # another rep does not enter the condition
    ok, lines = C.gate(tmp_path / "ledger")
    assert ok is holds, lines
    assert f"val loss {value:.5f}" in lines[0] and "train_time 325.000 s" in lines[1] and "81559 MiB in all" in lines[1]
    assert "largest memory.used 40123 MiB over 3 nvidia-smi samples" in lines[1]
    assert lines[-1] == "met: reps 2 and 3 may be submitted" if holds else lines[-1].startswith("not met: r1 differs")


@pytest.mark.parametrize("case", ["incomplete", "diverged", "nonfinite", "code", "two"])
def test_gate_stops(tmp_path, case):
    if case == "incomplete":
        statuses = make_job(tmp_path, 1, "101", 3.279, end=125)
        assert list(statuses.values()) == ["failed"]
    elif case == "diverged":
        assert list(make_job(tmp_path, 1, "101", 3.279, nan_at=125).values()) == ["diverged"]
    elif case == "nonfinite":  # a ledger that says complete over a log with a nan is still stopped
        make_job(tmp_path, 1, "101", 3.279, nan_at=125)
        path = tmp_path / "ledger" / f"{rid(1, '101')}.json"
        rec = L.read_ledger(path)
        rec["status"] = "complete"
        L.write_ledger(path, rec)
    elif case == "code":
        make_job(tmp_path, 1, "101", 3.279, code=b"# another code\n")
    else:
        make_job(tmp_path, 1, "101", 3.279)
        make_job(tmp_path, 1, "102", 3.279)
    ok, lines = C.gate(tmp_path / "ledger")
    assert not ok
    expected = dict(incomplete="not met: no complete muon36 rep 1 run", diverged="not met: no complete muon36 rep 1 run",
                    nonfinite="has a non-finite val loss", code="code_in_log_matches is not true",
                    two="STOP: muon36 rep 1: 2 complete runs")[case]
    assert expected in lines[0], lines


def test_gate_stops_when_the_log_is_gone_or_changed(tmp_path):
    make_job(tmp_path, 1, "101", 3.279)
    log = tmp_path / "runs" / "exp03-todo1-muon36-r1_j101" / "logs" / "abc.txt"
    log.write_bytes(log.read_bytes() + b"\n")
    ok, lines = C.gate(tmp_path / "ledger")
    assert not ok and "differs from its SHA-256" in lines[0]


# ----------------------------------------------------------------------------- 5. the runs used

def test_two_complete_runs_of_one_rep_stop(tmp_path):
    make_job(tmp_path, 2, "201", 3.279)
    make_job(tmp_path, 2, "202", 3.279)
    with pytest.raises(C.CheckError, match="rep 2: 2 complete runs"):
        C.select(L.load_all(tmp_path / "ledger"))


def test_mixed_commits_stop(tmp_path):
    make_job(tmp_path, 1, "101", 3.279)
    make_job(tmp_path, 2, "201", 3.279, commit="f" * 40)
    with pytest.raises(C.CheckError, match="different commits"):
        C.select(L.load_all(tmp_path / "ledger"))


def test_a_cut_off_run_is_listed_not_used(tmp_path):
    make_job(tmp_path, 1, "101", 3.279)
    make_job(tmp_path, 2, "102", 3.2700, end=125)
    make_job(tmp_path, 2, "105", 3.2791, retry_of=rid(2, "102"))
    used, listed, notes = C.select(L.load_all(tmp_path / "ledger"))
    assert {k: r["job_id"] for k, r in used.items()} == {1: "101", 2: "105"}
    assert [r["run_id"] for r in listed] == [rid(2, "102")] and notes == {"r3": "no complete muon36 rep 3 run"}


def used_and_load(ledger_dir):
    used, _, _ = C.select(L.load_all(ledger_dir))
    return used, lambda r: LOG.read(r["track3_log_path"])


def test_observations_same_and_different_early_values(tmp_path):
    make_job(tmp_path / "a", 1, "101", 3.279)
    obs = C.observations(*used_and_load(tmp_path / "a" / "ledger"))
    assert obs["steps"]["125"] == dict(values=[dict(rep=1, run_id=rid(1, "101"), val_loss=4.58616)],
                                       same_to_5_decimals=None)  # one run: nothing to compare
    for rep in (2, 3):
        make_job(tmp_path / "a", rep, f"10{rep}", 3.279)
    obs = C.observations(*used_and_load(tmp_path / "a" / "ledger"))
    assert [v["val_loss"] for v in obs["steps"]["125"]["values"]] == [4.58616] * 3
    assert obs["steps"]["125"]["same_to_5_decimals"] is True and obs["steps"]["250"]["same_to_5_decimals"] is True
    make_job(tmp_path / "b", 1, "101", 3.279)
    make_job(tmp_path / "b", 2, "102", 3.279, early=(4.56003, 4.09849))
    obs = C.observations(*used_and_load(tmp_path / "b" / "ledger"))
    assert obs["steps"]["125"]["same_to_5_decimals"] is False and obs["steps"]["250"]["same_to_5_decimals"] is True
    assert [v["rep"] for v in obs["steps"]["250"]["values"]] == [1, 2] and "not used by any judgement" in obs["note"]


def test_outputs_default_and_out_dir(tmp_path):
    assert C.outputs() is C.OUTPUTS
    paths = C.outputs(tmp_path / "r1_check")
    assert sorted(p.name for p in paths.values()) == ["todo1_curves.csv", "todo1_curves.png", "todo1_runs.csv",
                                                      "todo1_verdict.json"]
    assert {p.parent for p in paths.values()} == {tmp_path / "r1_check"}


# ----------------------------------------------------------------------------- 6. the log reader

def test_log_reader_splits_trials_and_reads_non_finite_values():
    data = log_bytes(b"code\n", [[(0, T, 10.8), (125, T, 4.6)], [(0, T, 10.8), (125, T, float("nan"))],
                                 [(0, T, 10.8), (125, T, float("inf")), (250, T, float("-inf"))]])
    data += b"step:1/3250 train_time:5.8s step_avg:5792.30ms\n"  # console lines are ignored
    log = LOG.parse(data)
    assert log.code == b"code\n\n" and len(log.trials) == 3
    assert [len(t.points) for t in log.trials] == [2, 2, 3]
    assert log.trials[0].finite() and not log.trials[1].finite() and not log.trials[2].finite()
    assert math.isnan(log.trials[1].val(125)) and log.trials[2].val(250) == -math.inf


def test_step_avg_nan_at_step_0_is_not_divergence():
    log = LOG.parse(log_bytes(b"c\n", []) + b"step:0/3250 val_loss:10.82584 train_time:0.000s step_avg:nanms\n")
    assert log.trials[0].finite() and math.isnan(log.trials[0].points[0].step_avg)


def test_a_nan_val_loss_makes_the_run_diverged(tmp_path):
    statuses = make_job(tmp_path, 3, "301", 3.278, nan_at=125)
    assert statuses == {rid(3, "301"): "diverged"}
    text = (tmp_path / "ledger" / f"{rid(3, '301')}.json").read_text()
    rec = json.loads(text)
    assert "NaN" not in text and rec["status_note"] == "val_loss nan at step 125"


def test_a_malformed_val_line_is_not_skipped(tmp_path):
    with pytest.raises(LOG.LogError):
        LOG.parse(log_bytes(b"c\n", []) + b"step:125/3250 val_loss:x\n")  # before any step:0 line
    cut = log_bytes(b"c\n", [trial_points(3.278, end=125)]) + b"step:3250/3250 val_loss:3.2\n"
    log = LOG.parse(cut)  # the last line was cut off by the end of the job
    assert log.trials[0].malformed == [(cut.count(b"\n"), "step:3250/3250 val_loss:3.2")]
    assert L.trial_status(log.trials[0], T, False)[0] == "failed"


def test_a_log_with_two_runs_fails(tmp_path):
    """One job is one run (no num_trials argument); a log with a second step:0 is not taken as complete."""
    make_job(tmp_path, 1, "101", 3.279)
    work = tmp_path / "runs" / "exp03-todo1-muon36-r1_j102"
    shutil.copytree(tmp_path / "runs" / "exp03-todo1-muon36-r1_j101", work)
    (work / "logs" / "abc.txt").write_bytes(log_bytes(code_bytes(), [trial_points(3.279), trial_points(3.279)]))
    recs = L.start_records("muon36", "102", COMMIT, "H100", 2, tmp_path / "manifest.json", {"a": 1},
                           work / "pip_freeze.txt", work, "h", 1)
    L.start(tmp_path / "ledger", recs)
    statuses = L.finish(tmp_path / "ledger", "muon36", "102", work, 0, False, 1)
    rec = L.read_ledger(tmp_path / "ledger" / f"{rid(1, '102')}.json")
    assert statuses == {rid(1, "102"): "failed"} and rec["status_note"] == "2 trials in the log, 1 run"


# ----------------------------------------------------------------------------- 7. the ledger

def test_gpu_memory_reads_the_largest_memory_used(tmp_path):
    (tmp_path / "gpu_memory.csv").write_text(GPU_CSV + "\n")
    assert L.gpu_memory(tmp_path) == (40123, 3, None)
    for text, note in (("", "has no samples"), (GPU_CSV + "2026/10/24 21:01:30.000, 400", "line 4"),
                       ("2026/10/24 21:00:00.000, [N/A], 81559, 0\n", "line 1")):
        (tmp_path / "gpu_memory.csv").write_text(text)
        found = L.gpu_memory(tmp_path)
        assert found[:2] == (None, None) and note in found[2]
    (tmp_path / "gpu_memory.csv").unlink()
    assert L.gpu_memory(tmp_path)[:2] == (None, None) and "cannot be read" in L.gpu_memory(tmp_path)[2]


def test_finish_without_the_gpu_memory_file_keeps_the_status(tmp_path):
    assert make_job(tmp_path, 1, "101", 3.279, gpu_csv=None) == {rid(1, "101"): "complete"}
    rec = L.read_ledger(tmp_path / "ledger" / f"{rid(1, '101')}.json")
    assert rec["gpu_memory_used_max_mib"] is None and rec["gpu_memory_samples"] is None
    assert "gpu_memory.csv cannot be read" in rec["gpu_memory_note"]
    ok, lines = C.gate(tmp_path / "ledger")
    assert ok and "largest memory.used unknown" in lines[1]
    make_job(tmp_path, 2, "102", 3.279, gpu_csv="garbage\n")
    rec = L.read_ledger(tmp_path / "ledger" / f"{rid(2, '102')}.json")
    assert rec["status"] == "complete" and rec["gpu_memory_used_max_mib"] is None and "line 1" in rec["gpu_memory_note"]


def test_start_refuses_an_empty_required_field(tmp_path):
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "p.txt").write_text("")
    for kw in (dict(gpu_model=""), dict(commit=None)):
        args = dict(record="muon36", job_id="9", commit=COMMIT, gpu_model="H100", cap_h=2, manifest=tmp_path / "m.json",
                    versions={"a": 1}, pip_freeze=tmp_path / "p.txt", work_dir=tmp_path, host="h", rep=1)
        args.update(kw)
        with pytest.raises(L.LedgerError, match="required ledger fields are empty"):
            L.start_records(**args)


def test_only_muon36_reps_1_to_3():
    assert set(L.RECORDS) == {"muon36"}
    for record, rep in (("muon36", 0), ("muon36", 4), ("muon36", None), ("muonw12", 1), ("klsoaph19", 7)):
        with pytest.raises(L.LedgerError):
            L.run_ids(record, "1", rep)
    assert rid(3, "49800000") == "exp03-baseline-todo1_muon36_r3_j49800000"


def test_ledger_fields_null_for_nan_existing_files_and_retry_of(tmp_path):
    rec = dict(run_id="x", value=float("nan"), nested=dict(b=float("inf")))
    L.write_ledger(tmp_path / "x.json", rec, create=True)
    out = json.loads((tmp_path / "x.json").read_text())
    assert out["value"] is None and out["nested"]["b"] is None and out["nonfinite_fields"] == ["value", "nested.b"]
    with pytest.raises(FileExistsError):
        L.write_ledger(tmp_path / "x.json", rec, create=True)
    make_job(tmp_path, 1, "101", 3.279, end=125)
    with pytest.raises(L.LedgerError, match="ledger files exist"):
        make_job(tmp_path / "again", 1, "101", 3.279, ledger_dir=tmp_path / "ledger")
    make_job(tmp_path, 1, "105", 3.279, retry_of=rid(1, "101"))
    rec = L.read_ledger(tmp_path / "ledger" / f"{rid(1, '105')}.json")
    assert (rec["retry_of"], rec["rep"], rec["trial"], rec["num_trials"], rec["seed"]) == (
        rid(1, "101"), 1, 1, 1, "torch_default")
    assert all(rec[f] not in (None, "") for f in L.REQUIRED_AT_START)
    with pytest.raises(L.LedgerError, match="not a muon36 run of rep 2"):
        L.retry_targets("muon36", 2, rid(1, "101"))  # another rep
    with pytest.raises(L.LedgerError, match="not a TODO1 run_id"):
        L.retry_targets("muon36", 1, f"{L.GROUP}_muonw12_t1_j7")
    assert L.latest(tmp_path / "ledger", "muon36", 1)[:3] == ("105", rid(1, "105"), True)
    assert L.latest(tmp_path / "ledger", "muon36", 2) is None
    assert L.latest(tmp_path / "ledger", "muon36")[0] == "105"


def test_ledger_required_values_of_the_spec(tmp_path):
    make_job(tmp_path, 2, "101", 3.279)
    m = L.read_ledger(tmp_path / "ledger" / f"{rid(2, '101')}.json")
    code = L.sha256_file(L.CODE_DIR / "track3_36_muon.py")
    assert (m["role"], m["method"], m["horizon_ot"], m["global_sequences"], m["tokens_per_update"]) == (
        "baseline_repro", "muon_track3_36", "track3_fixed", 512, 524288)
    assert (m["model_parameters"], m["planned_tokens"], m["estimated_gpu_hours"], m["gpu_count"]) == (
        162354816, 1703936000, 1.1, 1)
    assert (m["seed_role"], m["seed"], m["rep"], m["trial"], m["num_trials"], m["hard_gpu_hour_cap"]) == (
        "repro", "torch_default", 2, 1, 1, 2)
    assert (m["train_steps"], m["compare_step"], m["code_file"]) == (3250, 3250, "third_party/modded_nanogpt/track3_36_muon.py")
    assert m["optimizer_config_hash"] == m["lr_schedule_hash"] == code == SHA_36 and m["experiment"] == "exp03"
    assert m["status"] == "complete" and m["code_in_log_matches"] is True and m["compare_val_loss"] == 3.279
    assert m["wandb_status"] == "not_attempted" and m["run_id"] == "exp03-baseline-todo1_muon36_r2_j101"


# ----------------------------------------------------------------------------- 8. the manifest

def write_bin(path, tokens, magic=M.MAGIC, version=M.VERSION, extra=0):
    head = struct.pack("<3i", magic, version, tokens) + bytes(M.HEADER_BYTES - 12)
    path.write_bytes(head + bytes(2 * tokens + extra))


def data_dir(root, **bad):
    d = root / "fineweb10B"
    d.mkdir(parents=True)
    for name in M.EXPECTED:
        write_bin(d / name, 50, **(bad if name == "fineweb_train_000003.bin" else {}))
    return d


@pytest.fixture
def small_val(monkeypatch):
    monkeypatch.setattr(M, "MIN_VAL_TOKENS", 40)


def test_manifest_is_deterministic_and_ignores_the_cache(tmp_path, small_val):
    a, b = data_dir(tmp_path / "a"), data_dir(tmp_path / "b")
    (b / ".cache" / "huggingface").mkdir(parents=True)
    write_bin(b / ".cache" / "huggingface" / "fineweb_train_000099.bin", 3, magic=1)
    assert M.write(a, "rev1", now="t1")[0] == 0 and M.write(b, "rev1", now="t2")[0] == 0
    assert (tmp_path / "a" / "manifest.json").read_bytes() == (tmp_path / "b" / "manifest.json").read_bytes()
    text = (tmp_path / "a" / "manifest.json").read_text()
    assert text.endswith("}\n") and not text.endswith("\n\n") and '"hf_revision": "rev1"' in text
    assert json.loads((tmp_path / "a" / "manifest_meta.json").read_text())["created_at"] == "t1"
    assert M.write(a, "rev1")[0] == 0  # the same content again: nothing is replaced
    code, message = M.write(a, "rev2")
    assert code == 1 and "other content" in message and '"rev1"' in (tmp_path / "a" / "manifest.json").read_text()


@pytest.mark.parametrize("bad, message", [(dict(magic=1), "magic 1"), (dict(version=2), "version 2"),
                                          (dict(extra=2), "bytes, 1024 + 2 x 50 tokens expected")])
def test_manifest_finds_bad_headers(tmp_path, small_val, bad, message):
    d = data_dir(tmp_path, **bad)
    code, text = M.write(d, "rev")
    assert code == 1 and message in text and not (tmp_path / "manifest.json").exists()


def test_manifest_needs_exactly_the_21_files_and_the_val_tokens(tmp_path, small_val):
    d = data_dir(tmp_path)
    write_bin(d / "fineweb_train_000021.bin", 50)
    assert "unexpected ['fineweb_train_000021.bin']" in M.write(d, "rev")[1]
    (d / "fineweb_train_000021.bin").unlink()
    (d / "fineweb_train_000020.bin").unlink()
    assert "missing ['fineweb_train_000020.bin']" in M.write(d, "rev")[1]
    write_bin(d / "fineweb_train_000020.bin", 50)
    write_bin(d / "fineweb_val_000000.bin", 39)
    assert "39 tokens, at least 40 needed" in M.write(d, "rev")[1]


# ----------------------------------------------------------------------------- 9. W&B

class FakeRun:
    def __init__(self, step=0):
        self.step, self.logged, self.summary, self.artifacts, self.url = step, [], {}, [], "https://wandb/run"

    def log(self, data, step):
        self.logged.append((step, data))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, path):
        self.files.append(path)


class FakeWandb:
    Artifact = FakeArtifact

    def __init__(self, step=0, fail=False):
        self.calls, self.step, self.fail = [], step, fail

    def init(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("no network")
        self.run = FakeRun(self.step)
        return self.run


def one_run(tmp_path):
    make_job(tmp_path, 1, "201", 3.278)
    return tmp_path / "ledger" / f"{rid(1, '201')}.json"


def test_wandb_ok_is_not_uploaded_again(tmp_path, monkeypatch):
    path = one_run(tmp_path)
    rec = L.read_ledger(path)
    rec.update(wandb_status="ok", wandb_url="u")
    L.write_ledger(path, rec)
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    before = path.read_bytes()
    assert W.upload(path) == 2 and fake.calls == [] and path.read_bytes() == before


def test_wandb_failed_is_resumed_under_the_same_id(tmp_path, monkeypatch):
    path = one_run(tmp_path)
    rec = L.read_ledger(path)
    rec.update(wandb_status="failed")
    L.write_ledger(path, rec)
    fake = FakeWandb(step=126)  # an earlier attempt had uploaded steps 0 and 125
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert W.upload(path) == 0
    kw = fake.calls[0]
    assert (kw["id"], kw["name"], kw["resume"], kw["group"], kw["job_type"]) == (
        rec["run_id"], rec["run_id"], "allow", "exp03-baseline-todo1", "baseline_repro")
    assert (kw["entity"], kw["project"]) == ("hasegawa01-allegheny-college", "soap-cbs")
    assert kw["config"]["rep"] == 1 and kw["config"]["record"] == "muon36"
    assert [s for s, _ in fake.run.logged] == [250, T]
    assert fake.run.summary["compare_val_loss"] == 3.278 and fake.run.summary["status"] == "complete"
    assert len(fake.run.artifacts[0].files) == 2
    out = L.read_ledger(path)
    assert out["wandb_status"] == "ok" and out["wandb_url"] == "https://wandb/run"


def test_wandb_failure_is_recorded(tmp_path, monkeypatch):
    path = one_run(tmp_path)
    monkeypatch.setitem(sys.modules, "wandb", FakeWandb(fail=True))
    assert W.upload(path) == 1
    out = L.read_ledger(path)
    assert out["wandb_status"] == "failed" and "no network" in out["wandb_error"] and out["status"] == "complete"


# ----------------------------------------------------------------------------- 10. the job scripts

SCRIPTS = ["todo1_fetch_data.sbatch", "todo1_train.sbatch", "todo1_submit.sh"]
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    *upload_track3_wandb.py) echo "upload $2" >> "$PROJECT/upload_calls.txt"; exit ${FAKE_UPLOAD_EXIT:-0} ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_TORCHRUN = """#!/bin/sh
# argv: --standalone --nproc_per_node=1 <code> [num_trials]; writes the log the code would write
echo "$* cwd=$(pwd)" >> "$PROJECT/torchrun_calls.txt"
code=$3
n=${4:-1}
mkdir -p logs
log=logs/0f0f.txt
cat "$code" > "$log"
echo >> "$log"
echo "====================" >> "$log"
echo "Running PyTorch fake" >> "$log"
echo "====================" >> "$log"
# the job starts nvidia-smi just after torchrun; wait (at most 5 s) for its first samples, as a real run would
i=0
while [ ! -s gpu_memory.csv ] && [ "$i" -lt 100 ]; do sleep 0.05; i=$((i + 1)); done
touch "$PROJECT/torchrun_started"
sleep "${FAKE_SLEEP:-0}" || exit 143
k=0
for v in ${FAKE_VALUES:-3.27900}; do
    k=$((k + 1))
    [ "$k" -le "$n" ] || break
    echo "step:0/3250 val_loss:10.82584 train_time:0.000s step_avg:nanms" >> "$log"
    echo "step:3250/3250 val_loss:$v train_time:1000.000s step_avg:300.00ms" >> "$log"
done
exit ${FAKE_EXIT:-0}
"""
FAKE_NVIDIA_SMI = """#!/bin/sh
case " $* " in
    *" -l "*) echo "$*" >> "$PROJECT/nvidia_smi_loops.txt"; printf '%b' "GPU_CSV"; exec sleep 600 ;;
    *) echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15' ;;
esac
""".replace("GPU_CSV", GPU_CSV.replace("\n", "\\n"))
FAKE_SQUEUE = """#!/bin/sh
case " $* " in
    *" -j "*) echo "${FAKE_LIMIT:-2:00:00}" ;;
    *) [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" ;;
esac
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job 900$n"
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
JOB = "4321"


class Tree:
    """A git repository with the TODO1 files, a $PROJECT and a bin/ of stand-ins."""

    def __init__(self, tmp):
        self.tmp, self.repo, self.bin, self.project = tmp, tmp / "repo", tmp / "bin", tmp / "project"
        for rel in ["scripts/extract_track3_code.py", "scripts/track3_log.py", "scripts/track3_data_manifest.py",
                    "scripts/track3_ledger.py", "scripts/upload_track3_wandb.py"] + \
                   [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS + ["todo1_check.py"]]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        self.commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3" / "fineweb10B").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest.json").write_text('{"files": []}\n')
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sbatch", FAKE_SBATCH),
                           (self.bin / "sacct", FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=120)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_headers():
    train = (EXP / "todo1_train.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in train
    assert not any(line.startswith("#SBATCH --time") for line in train)  # given by todo1_submit.sh
    data = (EXP / "todo1_fetch_data.sbatch").read_text().splitlines()
    for line in ["#SBATCH --gpus=v100-32:1", "#SBATCH --time=00:45:00", "#SBATCH --no-requeue"]:
        assert line in data


def dry_torchrun(out):
    line = next(x for x in out.splitlines() if x.startswith("DRY_RUN: torchrun:"))
    return line.split("&&", 1)[1].split()


def test_train_dry_run_command(tree):
    res = tree.run("todo1_train.sbatch", "muon36", "2", CAP_H="2")
    assert res.returncode == 0, res.stderr
    argv = dry_torchrun(res.stdout)
    # revision 1 R3: torchrun --standalone --nproc_per_node=1 <absolute path of the code>, nothing after it
    assert argv[0].endswith("/envs/soap/bin/torchrun") and argv[1:3] == ["--standalone", "--nproc_per_node=1"]
    assert len(argv) == 4 and argv[3] == f"{tree.repo}/third_party/modded_nanogpt/track3_36_muon.py"
    assert "KL_SOAP_SEED" not in res.stdout and "env" not in argv
    assert f"cd {tree.project}/runs/exp03/exp03-todo1-muon36-r2_j{JOB} &&" in res.stdout
    ledger = next(x for x in res.stdout.splitlines() if x.startswith("DRY_RUN: ledger:"))
    assert " --record muon36 --rep 2 " in ledger and " --cap-h 2 " in ledger and "DRY_RUN: nothing was run" in res.stdout
    gpu = next(x for x in res.stdout.splitlines() if x.startswith("DRY_RUN: gpu memory:"))
    assert gpu == ("DRY_RUN: gpu memory: nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu "
                   f"--format=csv,noheader,nounits -l 30 > {tree.project}/runs/exp03/exp03-todo1-muon36-r2_j{JOB}/"
                   "gpu_memory.csv (until torchrun ends)")
    assert not tree.ledger.exists() and not (tree.project / "runs").exists() and tree.lines("torchrun_calls.txt") == []
    assert tree.lines("nvidia_smi_loops.txt") == []


@pytest.mark.parametrize("args, extra, message", [
    (("muon36", "4"), dict(CAP_H="2"), "muon36 rep must be 1, 2 or 3, not '4'"),
    (("muon36", "0"), dict(CAP_H="2"), "muon36 rep must be 1, 2 or 3, not '0'"),
    (("muon36",), dict(CAP_H="2"), "usage: todo1_train.sbatch muon36 <1|2|3>"),
    (("muonw12",), dict(CAP_H="5"), "usage: todo1_train.sbatch muon36 <1|2|3>"),
    (("klsoaph19", "7"), dict(CAP_H="4"), "usage: todo1_train.sbatch muon36 <1|2|3>"),
    (("muon36", "1"), dict(CAP_H="2", FAKE_LIMIT="5:00:00"), "time limit is '5:00:00', CAP_H is 2"),
    (("muon36", "1"), dict(), "CAP_H must be"),
])
def test_train_refusals(tree, args, extra, message):
    res = tree.run("todo1_train.sbatch", *args, **extra)
    assert res.returncode == 1 and message in res.stderr
    assert "DRY_RUN: torchrun" not in res.stdout


def test_train_refuses_a_changed_third_party_file(tree):
    path = tree.repo / "third_party" / "modded_nanogpt" / "track3_36_muon.py"
    path.write_bytes(path.read_bytes() + b"\n")
    git = ["git", "-C", str(tree.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["commit", "-q", "-am", "changed"], check=True)
    res = tree.run("todo1_train.sbatch", "muon36", "1", CAP_H="2")
    assert res.returncode == 1 and "differs from SHA256SUMS" in res.stderr


def test_train_real_run_writes_a_complete_ledger(tree):
    res = tree.run("todo1_train.sbatch", "muon36", "1", dry=False, CAP_H="2", SLURM_JOB_NAME="exp03-todo1-muon36-r1")
    assert res.returncode == 0, res.stdout + res.stderr
    calls = tree.lines("torchrun_calls.txt")
    work = tree.project / "runs" / "exp03" / f"exp03-todo1-muon36-r1_j{JOB}"
    assert calls == [f"--standalone --nproc_per_node=1 {tree.repo}/third_party/modded_nanogpt/track3_36_muon.py "
                     f"cwd={work}"]
    assert os.readlink(work / "data" / "fineweb10B") == str(tree.project / "data" / "track3" / "fineweb10B")
    assert sorted(p.name for p in tree.ledger.iterdir()) == [f"{rid(1, JOB)}.json"]
    rec = L.read_ledger(tree.ledger / f"{rid(1, JOB)}.json")
    assert (rec["status"], rec["code_in_log_matches"], rec["rep"], rec["trial"], rec["hard_gpu_hour_cap"]) == (
        "complete", True, 1, 1, 2)
    assert rec["protocol_revision"] == tree.commit and rec["gpu_model"] == "NVIDIA H100 80GB HBM3"
    assert rec["compare_val_loss"] == 3.279 and rec["final_train_time_s"] == 1000.0 and rec["retry_of"] is None
    assert rec["gpu_memory_total"] == "81559 MiB" and rec["trials_in_log"] == 1
    assert (rec["gpu_memory_used_max_mib"], rec["gpu_memory_samples"], rec["gpu_memory_note"]) == (40123, 3, None)
    assert (work / "gpu_memory.csv").read_text() == GPU_CSV
    assert tree.lines("nvidia_smi_loops.txt") == ["--query-gpu=timestamp,memory.used,memory.total,utilization.gpu "
                                                  "--format=csv,noheader,nounits -l 30"]
    assert tree.lines("upload_calls.txt") == [f"upload {tree.ledger}/{rid(1, JOB)}.json"]


def test_train_upload_failure_does_not_fail_the_job(tree):
    res = tree.run("todo1_train.sbatch", "muon36", "3", dry=False, CAP_H="2", FAKE_UPLOAD_EXIT="1",
                   RETRY_OF=f"{L.GROUP}_muon36_r3_j77")
    assert res.returncode == 0 and "WARNING: W&B upload" in res.stderr
    rec = L.read_ledger(tree.ledger / f"{rid(3, JOB)}.json")
    assert rec["status"] == "complete" and rec["retry_of"] == f"{L.GROUP}_muon36_r3_j77"


def test_train_refuses_a_retry_of_another_rep(tree):
    res = tree.run("todo1_train.sbatch", "muon36", "3", dry=False, CAP_H="2", RETRY_OF=f"{L.GROUP}_muon36_r1_j77")
    assert res.returncode != 0 and "not a muon36 run of rep 3" in res.stderr
    assert not tree.ledger.exists() and tree.lines("torchrun_calls.txt") == []


@pytest.mark.parametrize("values, status", [(" ", "failed"), ("3.27900", "complete")])
def test_train_torchrun_failure_fails_the_job(tree, values, status):
    res = tree.run("todo1_train.sbatch", "muon36", "1", dry=False, CAP_H="2", FAKE_VALUES=values, FAKE_EXIT="1")
    assert res.returncode == 1
    rec = L.read_ledger(tree.ledger / f"{rid(1, JOB)}.json")
    assert rec["status"] == status and rec["torchrun_exit_code"] == 1


def test_usr1_stops_torchrun_and_the_ledger_says_stopped_cap(tree):
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo1_train.sbatch", "muon36", "1"],
                            cwd=tree.repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=tree.env(False, dict(CAP_H="2", FAKE_SLEEP="600")))
    started = tree.project / "torchrun_started"
    deadline = time.time() + 60
    while not started.exists() and time.time() < deadline and proc.poll() is None:
        time.sleep(0.05)
    assert started.exists(), proc.communicate()
    time.sleep(0.3)  # let the job reach its wait
    proc.send_signal(signal.SIGUSR1)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 1, out + err
    assert "USR1: the time limit is 300 s away" in out
    rec = L.read_ledger(tree.ledger / f"{rid(1, JOB)}.json")
    assert rec["status"] == "stopped_cap" and rec["stopped_cap"] is True and rec["torchrun_exit_code"] == 143
    assert rec["gpu_memory_used_max_mib"] == 40123  # the sampler ran, and was stopped, in the time-limit case too


SACCT_ROWS = "\n".join(["100|exp03-todo1-data|00:30:00|billing=1,cpu=5,gres/gpu:v100-32=1,gres/gpu=1,mem=10G,node=1",
                        "101|exp03-todo1-muon36-r1|02:00:00|billing=2,cpu=5,gres/gpu:h100-80=1,gres/gpu=1,node=1",
                        "102|exp03-todo1-muonw12|00:00:00|",  # cancelled while pending: nothing allocated
                        "103|exp02-probe-9A-soap|10:00:00|gres/gpu:h100-80=1"])
TRAIN = "experiments/exp03_track3_baseline/todo1_train.sbatch"


def submit_lines(res):
    return [x[len("DRY_RUN: "):] for x in res.stdout.splitlines()
            if x.startswith("DRY_RUN: sbatch")]


def sbatch_line(rep, retry=""):
    return (f"sbatch --job-name=exp03-todo1-muon36-r{rep} --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF={retry} "
            f"{TRAIN} muon36 {rep}")


def test_submit_dry_run_data_and_first(tree):
    res = tree.run("todo1_submit.sh", "data", FAKE_SACCT=SACCT_ROWS)
    assert res.returncode == 0, res.stderr
    assert submit_lines(res) == ["sbatch --job-name=exp03-todo1-data "
                                 "experiments/exp03_track3_baseline/todo1_fetch_data.sbatch"]
    assert "  spent: 4.50 SU" in res.stdout and "exp02-probe" not in res.stdout and "(clean)" in res.stdout
    assert "  102 exp03-todo1-muonw12 00:00:00 0.00 SU" in res.stdout
    assert "caps of the jobs to submit now: 0.75 SU" in res.stdout and tree.sbatch_calls() == []
    res = tree.run("todo1_submit.sh", "first")
    assert res.returncode == 0, res.stderr
    assert submit_lines(res) == [sbatch_line(1)]
    assert "caps of the jobs to submit now: 4.00 SU" in res.stdout and "do not pull" in res.stdout
    assert "12.75 SU (todo1.md limit 43 SU)" in res.stdout


def test_submit_first_refuses_a_queued_job_and_existing_ledgers(tree):
    res = tree.run("todo1_submit.sh", "first", FAKE_QUEUE="555 exp03-todo1-muon36-r1 PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "a muon36 job is in the queue" in res.stderr and submit_lines(res) == []
    make_job(tree.project, 1, "101", 3.279, end=125, ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "first")
    assert res.returncode == 1 and "use: todo1_submit.sh retry muon36 <rep>" in res.stderr and submit_lines(res) == []


def test_submit_rest_only_after_the_gate(tree):
    res = tree.run("todo1_submit.sh", "rest")
    assert res.returncode == 1 and submit_lines(res) == [] and "does not hold" in res.stderr
    assert "not met: no complete muon36 rep 1 run" in res.stdout
    make_job(tree.project, 1, "101", 3.282959, ledger_dir=tree.ledger)  # 0.0043 above the original mean
    res = tree.run("todo1_submit.sh", "rest")
    assert res.returncode == 1 and submit_lines(res) == [] and "not met: r1 differs significantly" in res.stdout
    t = tree.tmp / "second"
    t.mkdir()
    second = Tree(t)
    make_job(second.project, 1, "101", 3.282759, ledger_dir=second.ledger)  # 0.0041 above
    res = second.run("todo1_submit.sh", "rest")
    assert res.returncode == 0, res.stdout + res.stderr
    assert submit_lines(res) == [sbatch_line(2), sbatch_line(3)]
    assert "met: reps 2 and 3 may be submitted" in res.stdout and "caps of the jobs to submit now: 8.00 SU" in res.stdout
    res = second.run("todo1_submit.sh", "rest", FAKE_QUEUE="556 exp03-todo1-muon36-r1 RUNNING 0:10 2:00:00")
    assert res.returncode == 1 and "a muon36 job is in the queue" in res.stderr
    make_job(second.project, 3, "103", 3.279, end=125, ledger_dir=second.ledger)
    res = second.run("todo1_submit.sh", "rest")
    assert res.returncode == 1 and "muon36 rep 3 ledgers exist" in res.stderr and submit_lines(res) == []
    assert "use: todo1_submit.sh retry muon36 3" in res.stderr


def test_submit_retry(tree):
    res = tree.run("todo1_submit.sh", "retry", "muon36", "1")
    assert res.returncode == 1 and "no earlier run to retry" in res.stderr
    make_job(tree.project, 1, "101", 3.279, end=125, ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "retry", "muon36", "1")
    assert res.returncode == 0, res.stderr
    assert submit_lines(res) == [sbatch_line(1, rid(1, "101"))]
    assert "never because of its val loss" in res.stdout and "caps of the jobs to submit now: 4.00 SU" in res.stdout
    res = tree.run("todo1_submit.sh", "retry", "muon36", "1",
                   FAKE_QUEUE="555 exp03-todo1-muon36-r1 PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    make_job(tree.project, 2, "102", 3.279, ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "retry", "muon36", "2")
    assert res.returncode == 1 and "is complete; there is nothing to retry" in res.stderr
    for args in (("retry", "muon36", "4"), ("retry", "muon36"), ("retry", "muonw12"), ("retry", "klsoaph19", "8"),
                 ("muonw",), ("klsoap",)):
        res = tree.run("todo1_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr and submit_lines(res) == []


def test_submit_asks_before_a_real_submission(tree):
    res = tree.run("todo1_submit.sh", "data", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.sbatch_calls() == []
    res = tree.run("todo1_submit.sh", "first", dry=False, stdin="yes\n")
    assert res.returncode == 0 and "exp03-todo1-muon36-r1 9001" in res.stdout
    assert tree.sbatch_calls() == [sbatch_line(1)[len("sbatch "):]]


def test_submit_refuses_a_dirty_tree(tree):
    (tree.repo / "new.txt").write_text("x")
    res = tree.run("todo1_submit.sh", "first")
    assert res.returncode == 1 and "not clean" in res.stderr


def test_fetch_dry_run(tree):
    res = tree.run("todo1_fetch_data.sbatch")
    assert res.returncode == 0, res.stderr
    assert "DRY_RUN: nothing was copied or downloaded" in res.stdout
    assert f"/data/track3/cached_fineweb10B.py 20" in res.stdout
    assert not (tree.project / "data" / "track3" / "cached_fineweb10B.py").exists()
    (tree.project / "data" / "track3" / "cached_fineweb10B.py").write_text("changed\n")
    res = tree.run("todo1_fetch_data.sbatch")
    assert res.returncode == 1 and "it is not replaced" in res.stderr


# ----------------------------------------------------------------------------- the full check (Mac)

@needs_clone
def test_full_check_writes_the_outputs(tmp_path, monkeypatch, capsys):
    for rep, job, value in ((1, "101", 3.27900), (2, "102", 3.27910), (3, "103", 3.27920)):
        make_job(tmp_path, rep, job, value)
    make_job(tmp_path, 2, "100", 3.27, end=125)  # a cut-off run: listed, not used
    out = {k: tmp_path / "out" / p.name for k, p in C.OUTPUTS.items()}
    monkeypatch.setattr(C, "OUTPUTS", out)
    assert C.main(["--runs", str(tmp_path), "--repo", TRACK3_REPO]) == 0
    table = capsys.readouterr().out
    assert "| 3.27900 | +0.000341 | 0.00033 | 続行 |" in table
    assert "| #36 | 3.278659（10） | 3.279100 | 0.00010 | +0.000441 | 0.00067 | 有意な差なし（合格） |" in table
    verdict = json.loads(out["verdict"].read_text())
    assert verdict["result"]["verdict"] == C.PASS and verdict["gate"]["holds"] is True
    assert verdict["used"] == {f"r{k}": rid(k, j) for k, j in ((1, "101"), (2, "102"), (3, "103"))}
    assert verdict["listed_only"] == [rid(2, "100")] and len([k for k in verdict["inputs"] if "4ea6b93" in k]) == 10
    assert out["png"].stat().st_size > 0 and out["runs"].read_text().count("\n") == 5
    assert C.main(["--runs", str(tmp_path), "--repo", TRACK3_REPO]) == 1  # existing outputs are not replaced


@needs_clone
def test_full_check_after_r1_with_out(tmp_path, monkeypatch, capsys):
    """The check after r1 (todo1.md step 5): --out keeps results/ and figures/ free; no verdict, the condition to go
    on, the curves of r1 against the public band, and the early-step observation."""
    make_job(tmp_path / "runs", 1, "101", 3.27900)
    default = {k: tmp_path / "default" / p.name for k, p in C.OUTPUTS.items()}
    monkeypatch.setattr(C, "OUTPUTS", default)
    out = tmp_path / "todo1_r1_check"
    args = ["--runs", str(tmp_path / "runs"), "--repo", TRACK3_REPO, "--out", str(out)]
    assert C.main(args) == 0
    table = capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ["todo1_curves.csv", "todo1_curves.png", "todo1_runs.csv",
                                                     "todo1_verdict.json"]
    assert not (tmp_path / "default").exists()
    verdict = json.loads((out / "todo1_verdict.json").read_text())
    assert verdict["result"] == dict(values=[3.279], verdict=C.MISSING) and verdict["gate"]["holds"] is True
    assert verdict["observations"]["steps"]["125"]["same_to_5_decimals"] is None
    curves = (out / "todo1_curves.csv").read_text().splitlines()
    assert sum(line.startswith(rid(1, "101")) for line in curves) == 4
    assert sum(line.startswith("original_mean,") for line in curves) > 30  # every val step of the public logs
    assert (out / "todo1_curves.png").stat().st_size > 0 and (out / "todo1_runs.csv").read_text().count("\n") == 2
    assert "| 3.27900 | +0.000341 | 0.00033 | 続行 |" in table and "判定なし（runが3つそろっていない）" in table
    assert "観察（判定には使わない）：\n- step 125 のval loss：r1 4.58616（runが2つ未満か値がないので比べられない）" in table
    before = (out / "todo1_verdict.json").read_bytes()
    assert C.main(args) == 1  # existing files are not replaced
    assert "output files exist and are not replaced" in capsys.readouterr().err
    assert (out / "todo1_verdict.json").read_bytes() == before


@needs_clone
def test_full_check_observation_lines(tmp_path, capsys, monkeypatch):
    make_job(tmp_path, 1, "101", 3.27900)
    make_job(tmp_path, 2, "102", 3.27910)
    make_job(tmp_path, 3, "103", 3.27920, early=(4.58617, 4.09849))
    monkeypatch.setattr(C, "OUTPUTS", {k: tmp_path / "out" / p.name for k, p in C.OUTPUTS.items()})
    assert C.main(["--runs", str(tmp_path), "--repo", TRACK3_REPO]) == 0
    table = capsys.readouterr().out
    assert "- step 125 のval loss：r1 4.58616、r2 4.58616、r3 4.58617（小数5桁で違う）" in table
    assert "- step 250 のval loss：r1 4.09849、r2 4.09849、r3 4.09849（小数5桁まで同じ）" in table


@needs_clone
@pytest.mark.parametrize("value, expected", [(3.28300, C.STOPPED), (3.27900, C.MISSING)])
def test_full_check_with_r1_only(tmp_path, value, expected):
    make_job(tmp_path, 1, "101", value)
    rows, payload, curves = C.check(tmp_path, Path(TRACK3_REPO).expanduser())
    assert payload["result"]["verdict"] == expected and payload["gate"]["holds"] is (expected == C.MISSING)
    assert "| 判定なし" in C.markdown(payload)
