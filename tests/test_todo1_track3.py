"""Spec 10-1 sec. 10 (exp03 TODO1): the code extraction, the Track 3 log reader, the criterion and the gate, the choice
of runs, the ledger, the data manifest, the W&B upload (wandb mocked) and the job scripts with stand-ins for
nvidia-smi, squeue, sacct, sbatch, python and torchrun. CPU only, no network. The checks against the real public logs
run only when TRACK3_REPO names a clone of KellerJordan/modded-nanogpt at 4ea6b93 (skipped otherwise)."""
import json
import math
import os
import shutil
import signal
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


def val_line(step, total, val, t=1.0, avg="10.00"):
    return f"step:{step}/{total} val_loss:{val:.5f} train_time:{t:.3f}s step_avg:{avg}ms\n".encode()


def log_bytes(code, trials, header=b"Running PyTorch 2.14.0+cu130 compiled for CUDA 13.0 on fake with world_size 1\n"):
    """A log as the Track 3 code writes it: print0(code) adds one newline to the file's bytes."""
    out = code + b"\n" + SEP + header + SEP
    for points in trials:
        out += b"".join(val_line(*p) for p in points)
    return out


def trial_points(record, value, end=None, nan_at=None):
    """Val points of one trial whose compared-step value is value; end cuts the trial after that step."""
    o = C.ORIGINAL[record]
    T, cs = o["train_steps"], o["compare_step"]
    steps = [0, 125, cs] + ([T] if T != cs else [])
    vals = {0: 10.82584, 125: 4.66, cs: value, T: value - 0.0005 if T != cs else value}
    pts = [(s, T, float("nan") if s == nan_at else vals[s], float(s) / 10) for s in steps if end is None or s <= end]
    return pts


def code_bytes(record):
    return (L.CODE_DIR / L.RECORDS[record]["code"]).read_bytes()


def make_job(root, record, job, values, seed=None, commit=COMMIT, code=None, end=None, nan_at=None, exit_code=0,
             retry_of=None, ledger_dir=None):
    """Ledgers and a Track 3 log of one finished job, through track3_ledger start and finish."""
    root = Path(root)
    ledger_dir = Path(ledger_dir or root / "ledger")
    work = root / "runs" / f"exp03-todo1-{record}_j{job}"
    (work / "logs").mkdir(parents=True)
    manifest, pip = root / "manifest.json", work / "pip_freeze.txt"
    if not manifest.exists():
        manifest.write_text("{}\n")
    pip.write_text("torch==2.14.0\n")
    recs = L.start_records(record, job, commit, "NVIDIA H100 80GB HBM3", 5, manifest, {"torch": "2.14.0"}, pip, work,
                           "host", seed=seed, retry_of=retry_of)
    L.start(ledger_dir, recs)
    trials = [trial_points(record, v, end=end if k == len(values) - 1 else None, nan_at=nan_at)
              for k, v in enumerate(values)]
    (work / "logs" / "abc.txt").write_bytes(log_bytes(code_bytes(record) if code is None else code, trials))
    return L.finish(ledger_dir, record, job, work, exit_code, False, seed=seed)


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


def test_third_party_files_have_the_spec_sha256():
    """Spec 10-1 sec. 1.1 and 2: the committed copies, and SHA256SUMS lists exactly them."""
    out = REPO / "third_party" / "modded_nanogpt"
    for name, _, _, digest in X.CODES:
        assert X.sha256((out / name).read_bytes()) == digest
    sums = dict(line.split("  ")[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    names = [n for n, *_ in X.CODES] + [n for n, _ in X.WHOLE]
    assert sorted(sums) == sorted(f"third_party/modded_nanogpt/{n}" for n in names)
    for rel, digest in sums.items():
        assert X.sha256((REPO / rel).read_bytes()) == digest


# ----------------------------------------------------------------------------- 2. the real logs

@needs_clone
def test_real_logs_extraction_and_original_means():
    repo = Path(TRACK3_REPO).expanduser()
    files = X.collect(repo)  # raises unless HEAD, the line counts and both SHA-256 match (and seeds 2-6 agree)
    for name, _, _, digest in X.CODES:
        assert X.sha256(files[name][0]) == digest
        assert files[name][0] == (REPO / "third_party" / "modded_nanogpt" / name).read_bytes()
    log12 = LOG.parse(C.git_bytes(repo, X.LOG_12))
    assert len(log12.trials) == 20
    v12 = [t.val(3325) for t in log12.trials]
    assert sum(C.exact(v) for v in v12) / 20 == Fraction("3.279047")
    assert [t.val(125) for t in log12.trials[:3]] == [4.66393, 4.69112, 4.68014]
    # the public log's code is the extracted file; a run of the extracted file logs it with one newline more
    # (print0(code)), which is what code_in_log_matches compares
    assert log12.code == files["track3_12_muonw.py"][0]
    v19 = []
    for path in X.LOGS_19:
        trials = LOG.parse(C.git_bytes(repo, path)).trials
        assert len(trials) == 1
        v19.append(trials[0].val(3125))
    assert round(float(sum(C.exact(v) for v in v19) / 6), 7) == 3.2780033
    originals = C.original_runs(repo)  # the constants are checked against the logs
    assert len(originals["muonw12"][0]) == 20 and len(originals["klsoaph19"][0]) == 6


# ----------------------------------------------------------------------------- 3. the criterion

def test_readme_examples_and_the_tolerances():
    assert round(C.pairwise(0.0, 15, 16, 10), 5) == 0.00167  # #13 against #11
    assert round(C.pairwise(-0.0002, 50, 20, 20), 5) == 0.00648  # #12 against #6
    assert round(C.tolerance(20), 7) == 0.0024766
    assert round(C.tolerance(6), 7) == 0.0028284


@pytest.mark.parametrize("record", ["muonw12", "klsoaph19"])
def test_verdict_at_the_edges_of_the_range(record):
    o = C.ORIGINAL[record]
    lo, hi = C.verdict([float(o["mean"])] * 3, record)["pass_range"]
    assert C.verdict([float(o["mean"])] * 3, record)["verdict"] == C.PASS
    inside = round(hi - 0.00001, 5)
    outside = round(hi + 0.00001, 5)
    assert C.verdict([inside] * 3, record)["verdict"] == C.PASS
    assert C.verdict([outside] * 3, record)["verdict"] == C.FAIL
    assert C.verdict([round(lo - 0.00001, 5)] * 3, record)["verdict"] == C.FAIL  # both directions (todo1.md)
    v = C.verdict([3.27900, 3.27950, 3.28000], record)
    assert v["std"] == pytest.approx(0.0005) and set(v["reference"]) == {"coefficient_2", "track3_significance"}
    assert v["reference"]["track3_significance"]["lhs"] == pytest.approx((3.28 - 3.2795) * math.sqrt(3))


# ----------------------------------------------------------------------------- 4. the condition to go on

def test_gate_passes_inside_the_range(tmp_path):
    make_job(tmp_path, "muonw12", "101", [3.27900, 3.27910, 3.27920])
    ok, lines = C.gate(tmp_path / "ledger")
    assert ok, lines
    assert lines[-1] == "met: KL-SOAP-H may be submitted"


@pytest.mark.parametrize("case", ["outside", "incomplete", "code", "diverged"])
def test_gate_stops(tmp_path, case):
    kw = dict(outside=dict(values=[3.2830, 3.2830, 3.2830]), incomplete=dict(end=3300),
              code=dict(code=b"# another code\n"), diverged=dict(nan_at=125))[case]
    values = kw.pop("values", [3.27900, 3.27910, 3.27920])
    statuses = make_job(tmp_path, "muonw12", "101", values, **kw)
    ok, lines = C.gate(tmp_path / "ledger")
    assert not ok
    if case == "outside":
        assert "not met: MuonW fails the criterion" in lines[-1]
    elif case == "incomplete":
        assert list(statuses.values()) == ["complete", "complete", "failed"] and "not met" in lines[0]
    elif case == "code":
        assert "code_in_log_matches is not true" in lines[0]
    else:
        assert set(statuses.values()) == {"diverged"} and "not met" in lines[0]


# ----------------------------------------------------------------------------- 5. the runs used

def test_two_complete_muonw12_jobs_stop(tmp_path):
    make_job(tmp_path, "muonw12", "101", [3.279] * 3)
    make_job(tmp_path, "muonw12", "102", [3.279] * 3)
    with pytest.raises(C.CheckError, match="2 muonw12 jobs"):
        C.select(L.load_all(tmp_path / "ledger"))
    assert C.gate(tmp_path / "ledger")[1][0].startswith("STOP: 2 muonw12 jobs")


def test_two_complete_runs_of_one_seed_stop(tmp_path):
    make_job(tmp_path, "klsoaph19", "201", [3.278], seed=7)
    make_job(tmp_path, "klsoaph19", "202", [3.278], seed=7)
    with pytest.raises(C.CheckError, match="seed 7: 2 complete runs"):
        C.select(L.load_all(tmp_path / "ledger"))


def test_mixed_commits_stop(tmp_path):
    make_job(tmp_path, "muonw12", "101", [3.279] * 3)
    make_job(tmp_path, "klsoaph19", "201", [3.278], seed=7, commit="f" * 40)
    with pytest.raises(C.CheckError, match="different commits"):
        C.select(L.load_all(tmp_path / "ledger"))


def test_trials_of_a_cut_off_job_are_listed_not_used(tmp_path):
    make_job(tmp_path, "muonw12", "101", [3.2700] * 3, end=3000)  # t1, t2 complete, t3 cut off
    make_job(tmp_path, "muonw12", "105", [3.27900, 3.27910, 3.27920], retry_of=L.run_ids("muonw12", "101")[0])
    used, listed, _ = C.select(L.load_all(tmp_path / "ledger"))
    assert [r["job_id"] for r in used["muonw12"]] == ["105"] * 3
    assert sorted(r["run_id"] for r in listed) == sorted(L.run_ids("muonw12", "101"))
    ok, lines = C.gate(tmp_path / "ledger")
    assert ok and "job 105" in lines[0]


# ----------------------------------------------------------------------------- 6. the log reader

def test_log_reader_splits_trials_and_reads_non_finite_values():
    data = log_bytes(b"code\n", [[(0, 3350, 10.8), (125, 3350, 4.6)], [(0, 3350, 10.8), (125, 3350, float("nan"))],
                                 [(0, 3350, 10.8), (125, 3350, float("inf")), (250, 3350, float("-inf"))]])
    data += b"step:1/3350 train_time:5.8s step_avg:5792.30ms\nUsing seed=7\n"  # console lines are ignored
    log = LOG.parse(data)
    assert log.code == b"code\n\n" and len(log.trials) == 3
    assert [len(t.points) for t in log.trials] == [2, 2, 3]
    assert log.trials[0].finite() and not log.trials[1].finite() and not log.trials[2].finite()
    assert math.isnan(log.trials[1].val(125)) and log.trials[2].val(250) == -math.inf


def test_step_avg_nan_at_step_0_is_not_divergence():
    log = LOG.parse(log_bytes(b"c\n", []) + b"step:0/3125 val_loss:10.82584 train_time:0.000s step_avg:nanms\n")
    assert log.trials[0].finite() and math.isnan(log.trials[0].points[0].step_avg)


def test_a_nan_val_loss_makes_the_run_diverged(tmp_path):
    statuses = make_job(tmp_path, "klsoaph19", "201", [3.278], seed=8, nan_at=125)
    rid = L.run_ids("klsoaph19", "201", 8)[0]
    assert statuses == {rid: "diverged"}
    text = (tmp_path / "ledger" / f"{rid}.json").read_text()
    rec = json.loads(text)
    assert "NaN" not in text and rec["status_note"] == "val_loss nan at step 125"


def test_a_malformed_val_line_is_not_skipped(tmp_path):
    with pytest.raises(LOG.LogError):
        LOG.parse(log_bytes(b"c\n", []) + b"step:125/3125 val_loss:x\n")  # before any step:0 line
    cut = log_bytes(b"c\n", [trial_points("klsoaph19", 3.278, end=125)]) + b"step:3125/3125 val_loss:3.2\n"
    log = LOG.parse(cut)  # the last line was cut off by the end of the job
    assert log.trials[0].malformed == [(cut.count(b"\n"), "step:3125/3125 val_loss:3.2")]
    assert L.trial_status(log.trials[0], 3125, False)[0] == "failed"


# ----------------------------------------------------------------------------- 7. the ledger

def test_start_refuses_an_empty_required_field(tmp_path):
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "p.txt").write_text("")
    for kw in (dict(gpu_model=""), dict(commit=None)):
        args = dict(record="muonw12", job_id="9", commit=COMMIT, gpu_model="H100", cap_h=5, manifest=tmp_path / "m.json",
                    versions={"a": 1}, pip_freeze=tmp_path / "p.txt", work_dir=tmp_path, host="h")
        args.update(kw)
        with pytest.raises(L.LedgerError, match="required ledger fields are empty"):
            L.start_records(**args)


def test_ledger_fields_null_for_nan_existing_files_and_retry_of(tmp_path):
    rec = dict(run_id="x", value=float("nan"), nested=dict(b=float("inf")))
    L.write_ledger(tmp_path / "x.json", rec, create=True)
    out = json.loads((tmp_path / "x.json").read_text())
    assert out["value"] is None and out["nested"]["b"] is None and out["nonfinite_fields"] == ["value", "nested.b"]
    with pytest.raises(FileExistsError):
        L.write_ledger(tmp_path / "x.json", rec, create=True)
    make_job(tmp_path, "muonw12", "101", [3.279] * 3)
    first = L.run_ids("muonw12", "101")
    with pytest.raises(L.LedgerError, match="ledger files exist"):
        make_job(tmp_path / "again", "muonw12", "101", [3.279] * 3, ledger_dir=tmp_path / "ledger")
    make_job(tmp_path, "muonw12", "105", [3.279] * 3, retry_of=first[0])
    for k, rid in enumerate(L.run_ids("muonw12", "105")):
        rec = L.read_ledger(tmp_path / "ledger" / f"{rid}.json")
        assert rec["retry_of"] == first[k] and rec["trial"] == k + 1 and rec["seed"] == "torch_default"
        assert all(rec[f] not in (None, "") for f in L.REQUIRED_AT_START)
    make_job(tmp_path, "klsoaph19", "201", [3.278], seed=9)
    make_job(tmp_path, "klsoaph19", "202", [3.278], seed=9, retry_of=L.run_ids("klsoaph19", "201", 9)[0])
    rec = L.read_ledger(tmp_path / "ledger" / f"{L.run_ids('klsoaph19', '202', 9)[0]}.json")
    assert rec["retry_of"] == L.run_ids("klsoaph19", "201", 9)[0] and rec["seed"] == 9
    with pytest.raises(L.LedgerError):
        L.retry_targets("klsoaph19", 8, L.run_ids("klsoaph19", "201", 9)[0])  # another seed
    with pytest.raises(L.LedgerError):
        L.retry_targets("muonw12", None, first[1])  # trial 1 must be named


def test_ledger_required_values_of_the_spec(tmp_path):
    make_job(tmp_path, "muonw12", "101", [3.279] * 3)
    make_job(tmp_path, "klsoaph19", "201", [3.278], seed=7)
    m = L.read_ledger(tmp_path / "ledger" / f"{L.run_ids('muonw12', '101')[0]}.json")
    k = L.read_ledger(tmp_path / "ledger" / f"{L.run_ids('klsoaph19', '201', 7)[0]}.json")
    code = L.sha256_file(L.CODE_DIR / "track3_12_muonw.py")
    assert (m["role"], m["method"], m["horizon_ot"], m["global_sequences"], m["tokens_per_update"]) == (
        "baseline_repro", "muonw_track3_12", "track3_fixed", 512, 524288)
    assert (m["model_parameters"], m["planned_tokens"], m["estimated_gpu_hours"], m["gpu_count"]) == (
        162354816, 1756364800, 3.3, 1)
    assert m["optimizer_config_hash"] == m["lr_schedule_hash"] == code and m["experiment"] == "exp03"
    assert (k["method"], k["planned_tokens"], k["estimated_gpu_hours"], k["seed"]) == (
        "klsoap_h_track3_19", 1638400000, 2.5, 7)
    assert m["status"] == "complete" and m["code_in_log_matches"] is True and m["compare_val_loss"] == 3.279
    assert m["wandb_status"] == "not_attempted" and m["run_id"] == "exp03-baseline-todo1_muonw12_t1_j101"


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
    make_job(tmp_path, "klsoaph19", "201", [3.278], seed=7)
    return tmp_path / "ledger" / f"{L.run_ids('klsoaph19', '201', 7)[0]}.json"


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
    assert [s for s, _ in fake.run.logged] == [3125]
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
echo "$* KL_SOAP_SEED=${KL_SOAP_SEED-unset} cwd=$(pwd)" >> "$PROJECT/torchrun_calls.txt"
code=$3
case "$code" in *track3_12*) T=3350; S=3325; n=${4:-1} ;; *) T=3125; S=3125; n=1 ;; esac
mkdir -p logs
log=logs/0f0f.txt
cat "$code" > "$log"
echo >> "$log"
echo "====================" >> "$log"
echo "Running PyTorch fake" >> "$log"
echo "====================" >> "$log"
touch "$PROJECT/torchrun_started"
sleep "${FAKE_SLEEP:-0}" || exit 143
k=0
for v in ${FAKE_VALUES:-3.27900 3.27910 3.27920}; do
    k=$((k + 1))
    [ "$k" -le "$n" ] || break
    echo "step:0/$T val_loss:10.82584 train_time:0.000s step_avg:nanms" >> "$log"
    echo "step:$S/$T val_loss:$v train_time:100.000s step_avg:30.00ms" >> "$log"
    [ "$S" = "$T" ] || echo "step:$T/$T val_loss:$v train_time:101.000s step_avg:30.00ms" >> "$log"
done
exit ${FAKE_EXIT:-0}
"""
FAKE_SQUEUE = """#!/bin/sh
case " $* " in
    *" -j "*) echo "${FAKE_LIMIT:-5:00:00}" ;;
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
                           (self.bin / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15'\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sbatch", FAKE_SBATCH),
                           (self.bin / "sacct", FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "KL_SOAP", "FAKE_"))}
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


def test_train_dry_run_commands(tree):
    res = tree.run("todo1_train.sbatch", "muonw12", CAP_H="5")
    assert res.returncode == 0, res.stderr
    argv = dry_torchrun(res.stdout)
    assert argv[-1] == "3" and argv[-2].endswith("third_party/modded_nanogpt/track3_12_muonw.py")
    assert argv[1:3] == ["--standalone", "--nproc_per_node=1"] and "KL_SOAP_SEED" not in res.stdout
    assert f"exp03-todo1-muonw12_j{JOB}" in res.stdout and "DRY_RUN: nothing was run" in res.stdout
    res = tree.run("todo1_train.sbatch", "klsoaph19", "8", CAP_H="4", FAKE_LIMIT="4:00:00")
    assert res.returncode == 0, res.stderr
    argv = dry_torchrun(res.stdout)
    assert argv[:2] == ["env", "KL_SOAP_SEED=8"] and argv[-1].endswith("track3_19_klsoap_h.py")
    assert not tree.ledger.exists() and not (tree.project / "runs").exists() and tree.lines("torchrun_calls.txt") == []


@pytest.mark.parametrize("args, extra, message", [
    (("klsoaph19", "2"), dict(CAP_H="4"), "seed must be 7, 8 or 9"),
    (("muonw12", "7"), dict(CAP_H="5"), "usage"),
    (("muonw12",), dict(CAP_H="5", FAKE_LIMIT="4:00:00"), "time limit is '4:00:00', CAP_H is 5"),
    (("muonw12",), dict(), "CAP_H must be"),
])
def test_train_refusals(tree, args, extra, message):
    res = tree.run("todo1_train.sbatch", *args, **extra)
    assert res.returncode == 1 and message in res.stderr


def test_train_refuses_a_changed_third_party_file(tree):
    path = tree.repo / "third_party" / "modded_nanogpt" / "track3_12_muonw.py"
    path.write_bytes(path.read_bytes() + b"\n")
    git = ["git", "-C", str(tree.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["commit", "-q", "-am", "changed"], check=True)
    res = tree.run("todo1_train.sbatch", "muonw12", CAP_H="5")
    assert res.returncode == 1 and "differs from SHA256SUMS" in res.stderr


def test_train_real_run_writes_complete_ledgers(tree):
    res = tree.run("todo1_train.sbatch", "muonw12", dry=False, CAP_H="5", SLURM_JOB_NAME="exp03-todo1-muonw12")
    assert res.returncode == 0, res.stdout + res.stderr
    calls = tree.lines("torchrun_calls.txt")
    assert len(calls) == 1 and calls[0].split()[3] == "3" and "KL_SOAP_SEED=unset" in calls[0]
    assert f"cwd={tree.project}/runs/exp03/exp03-todo1-muonw12_j{JOB}" in calls[0]
    work = tree.project / "runs" / "exp03" / f"exp03-todo1-muonw12_j{JOB}"
    assert os.readlink(work / "data" / "fineweb10B") == str(tree.project / "data" / "track3" / "fineweb10B")
    for k, rid in enumerate(L.run_ids("muonw12", JOB)):
        rec = L.read_ledger(tree.ledger / f"{rid}.json")
        assert (rec["status"], rec["code_in_log_matches"], rec["trial"], rec["hard_gpu_hour_cap"]) == (
            "complete", True, k + 1, 5)
        assert rec["protocol_revision"] == tree.commit and rec["gpu_model"] == "NVIDIA H100 80GB HBM3"
        assert rec["compare_val_loss"] == [3.279, 3.2791, 3.2792][k] and rec["retry_of"] is None
    assert len(tree.lines("upload_calls.txt")) == 3


def test_train_upload_failure_does_not_fail_the_job(tree):
    res = tree.run("todo1_train.sbatch", "klsoaph19", "9", dry=False, CAP_H="4", FAKE_LIMIT="4:00:00",
                   FAKE_UPLOAD_EXIT="1", RETRY_OF=f"{L.GROUP}_klsoaph19_s9_j77")
    assert res.returncode == 0 and "WARNING: W&B upload" in res.stderr
    rec = L.read_ledger(tree.ledger / f"{L.run_ids('klsoaph19', JOB, 9)[0]}.json")
    assert rec["status"] == "complete" and rec["retry_of"] == f"{L.GROUP}_klsoaph19_s9_j77"
    assert "KL_SOAP_SEED=9 " in tree.lines("torchrun_calls.txt")[0]


def test_train_torchrun_failure_is_failed(tree):
    res = tree.run("todo1_train.sbatch", "muonw12", dry=False, CAP_H="5", FAKE_VALUES="3.279", FAKE_EXIT="1")
    assert res.returncode == 1
    statuses = [L.read_ledger(tree.ledger / f"{r}.json")["status"] for r in L.run_ids("muonw12", JOB)]
    assert statuses == ["complete", "failed", "failed"]


def test_usr1_stops_torchrun_and_the_ledger_says_stopped_cap(tree):
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo1_train.sbatch", "klsoaph19", "7"],
                            cwd=tree.repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=tree.env(False, dict(CAP_H="4", FAKE_LIMIT="4:00:00", FAKE_SLEEP="600")))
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
    rec = L.read_ledger(tree.ledger / f"{L.run_ids('klsoaph19', JOB, 7)[0]}.json")
    assert rec["status"] == "stopped_cap" and rec["stopped_cap"] is True and rec["torchrun_exit_code"] == 143


SACCT_ROWS = "\n".join(["100|exp03-todo1-data|00:30:00|billing=1,cpu=5,gres/gpu:v100-32=1,gres/gpu=1,mem=10G,node=1",
                        "101|exp03-todo1-muonw12|02:00:00|billing=2,cpu=5,gres/gpu:h100-80=1,gres/gpu=1,node=1",
                        "102|exp02-probe-9A-soap|10:00:00|gres/gpu:h100-80=1"])


def submit_lines(res):
    return [x[len("DRY_RUN: "):] for x in res.stdout.splitlines()
            if x.startswith("DRY_RUN: sbatch")]


def test_submit_dry_run_data_and_muonw(tree):
    res = tree.run("todo1_submit.sh", "data", FAKE_SACCT=SACCT_ROWS)
    assert res.returncode == 0, res.stderr
    assert submit_lines(res) == ["sbatch --job-name=exp03-todo1-data "
                                 "experiments/exp03_track3_baseline/todo1_fetch_data.sbatch"]
    assert "  spent: 4.50 SU" in res.stdout and "exp02-probe" not in res.stdout and "(clean)" in res.stdout
    assert "caps of the jobs to submit now: 0.75 SU" in res.stdout and tree.sbatch_calls() == []
    res = tree.run("todo1_submit.sh", "muonw")
    assert submit_lines(res) == ["sbatch --job-name=exp03-todo1-muonw12 --time=05:00:00 "
                                 "--export=ALL,CAP_H=5,RETRY_OF= experiments/exp03_track3_baseline/todo1_train.sbatch "
                                 "muonw12"]
    assert "caps of the jobs to submit now: 10.00 SU" in res.stdout and "do not pull" in res.stdout


def test_submit_klsoap_only_after_the_gate(tree):
    res = tree.run("todo1_submit.sh", "klsoap")
    assert res.returncode == 1 and submit_lines(res) == [] and "does not hold" in res.stderr
    make_job(tree.project, "muonw12", "101", [3.2830, 3.2830, 3.2830], ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "klsoap")
    assert res.returncode == 1 and submit_lines(res) == [] and "MuonW fails the criterion" in res.stdout
    t = tree.tmp / "second"
    t.mkdir()
    second = Tree(t)
    make_job(second.project, "muonw12", "101", [3.27900, 3.27910, 3.27920], ledger_dir=second.ledger)
    res = second.run("todo1_submit.sh", "klsoap")
    assert res.returncode == 0, res.stdout + res.stderr
    assert submit_lines(res) == [f"sbatch --job-name=exp03-todo1-klsoaph19-s{s} --time=04:00:00 "
                                 f"--export=ALL,CAP_H=4,RETRY_OF= experiments/exp03_track3_baseline/"
                                 f"todo1_train.sbatch klsoaph19 {s}" for s in (7, 8, 9)]
    assert "caps of the jobs to submit now: 24.00 SU" in res.stdout


def test_submit_retry(tree):
    res = tree.run("todo1_submit.sh", "retry", "muonw12")
    assert res.returncode == 1 and "no earlier run to retry" in res.stderr
    make_job(tree.project, "muonw12", "101", [3.279] * 3, end=3000, ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "retry", "muonw12")
    assert res.returncode == 0, res.stderr
    assert submit_lines(res) == [f"sbatch --job-name=exp03-todo1-muonw12 --time=05:00:00 --export=ALL,CAP_H=5,"
                                 f"RETRY_OF={L.run_ids('muonw12', '101')[0]} "
                                 f"experiments/exp03_track3_baseline/todo1_train.sbatch muonw12"]
    assert "never because of its val loss" in res.stdout
    res = tree.run("todo1_submit.sh", "retry", "muonw12", FAKE_QUEUE="555 exp03-todo1-muonw12 PENDING 0:00 5:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    res = tree.run("todo1_submit.sh", "muonw")
    assert res.returncode == 1 and "use: todo1_submit.sh retry muonw12" in res.stderr
    make_job(tree.project, "klsoaph19", "201", [3.278], seed=8, ledger_dir=tree.ledger)
    res = tree.run("todo1_submit.sh", "retry", "klsoaph19", "8")
    assert res.returncode == 1 and "is complete; there is nothing to retry" in res.stderr


def test_submit_asks_before_a_real_submission(tree):
    res = tree.run("todo1_submit.sh", "data", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.sbatch_calls() == []
    res = tree.run("todo1_submit.sh", "data", dry=False, stdin="yes\n")
    assert res.returncode == 0 and "exp03-todo1-data 9001" in res.stdout
    assert tree.sbatch_calls() == ["--job-name=exp03-todo1-data experiments/exp03_track3_baseline/todo1_fetch_data.sbatch"]


def test_submit_refuses_a_dirty_tree(tree):
    (tree.repo / "new.txt").write_text("x")
    res = tree.run("todo1_submit.sh", "muonw")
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
    make_job(tmp_path, "muonw12", "101", [3.27900, 3.27910, 3.27920])
    for s, job in ((7, "201"), (8, "202"), (9, "203")):
        make_job(tmp_path, "klsoaph19", job, [3.27800], seed=s)
    out = {k: tmp_path / "out" / p.name for k, p in C.OUTPUTS.items()}
    monkeypatch.setattr(C, "OUTPUTS", out)
    assert C.main(["--runs", str(tmp_path), "--repo", TRACK3_REPO]) == 0
    table = capsys.readouterr().out
    assert "| MuonW | 3.279047（20） | 3.279100 |" in table and "有意な差なし（合格）" in table
    verdict = json.loads(out["verdict"].read_text())
    assert verdict["results"]["klsoaph19"]["verdict"] == C.PASS and len(verdict["used"]["klsoaph19"]) == 3
    assert out["png"].stat().st_size > 0 and out["runs"].read_text().count("\n") == 7
    assert C.main(["--runs", str(tmp_path), "--repo", TRACK3_REPO]) == 1  # existing outputs are not replaced


@needs_clone
def test_full_check_without_klsoap_after_a_failed_gate_says_stopped(tmp_path, monkeypatch):
    make_job(tmp_path, "muonw12", "101", [3.2830, 3.2830, 3.2830])
    rows, payload, curves = C.check(tmp_path, Path(TRACK3_REPO).expanduser())
    assert payload["results"]["muonw12"]["verdict"] == C.FAIL
    assert payload["results"]["klsoaph19"]["verdict"] == C.STOPPED
