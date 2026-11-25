"""Spec 11-4d-2b (exp03 stream M stage 3, the descriptions after t*) for scripts/track3_muonh_s3_describe.py, on made-up
data only: the command copy-open and copy-open --dry (secs. 1, 2, 4, 15 and H2). The copy of 2a is made by 2a's own
snapshot over the made-up $PROJECT of tests/test_muonh_s3_judge.py, whose ledgers get the run folders of the Anvil job
(work_dir, sweep_out). sacct is a made-up program on PATH. No real data of Anvil or Bridges-2 is read. CPU only."""
import hashlib
import json
import os
import runpy
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "track3_muonh_s3_describe.py"
sys.path.insert(0, str(REPO / "scripts"))
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_describe as D  # noqa: E402
import track3_muonh_s3_judge as J  # noqa: E402
import track3_muonh_s3_ledger as L  # noqa: E402
import test_muonh_s3_judge as TJ  # noqa: E402  (the made-up $PROJECT and 2a's snapshot over it)

T1 = L.T_FIRST
AT_T_STAR = datetime(2026, 12, 1, 4, 59, 59, tzinfo=timezone.utc)  # t* itself is not after t*
AFTER = datetime(2026, 12, 1, 6, 30, 0, tzinfo=timezone.utc)
NAMES = ("s3_steps.jsonl", "cbs_events.jsonl", "gpu_clock.csv")  # sec. 4, written again
SACCT_ARGS = ["-X", "-P", "-u", "testuser", "-S", "2026-11-20", "-E", "now", "-o",
              "JobID,JobName%60,State,Start,End,Elapsed,AllocTRES%80,NodeList%40"]  # sec. 4, written again
SACCT_OUT = b"JobID|JobName|State\n22365875|exp03-todo9-s3-b01|COMPLETED\n\xff not text\n"
# Values of the ledgers that --dry must not print (sec. 4) and the runs of each role of the stage-3 copy
MARK_ELAPSED, MARK_T0, MARK_LOSS = 24681357, "0.97531", 3.2987654
COPY = (("adapt_up", "0929"), ("adapt_up", "0975"), ("adapt_s1", "0950"), ("simple", "0950"), ("rep_up", "0929"),
        ("nocal_up", "0950"), ("nocal_s1", "0950"))
# Sec. 15: markers beside the three names, none of which may be opened
OTHER = ("summary.json", "s3_summary.json", "hparams.json", "console.txt")
CLOSED = tuple(S3.CLOSED_FILES_S3) + tuple(ML.CLOSED_FILES) + ("closed.tgz", "s3_plan_v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content(rid, name):
    """Bytes of no text encoding, different in each file."""
    return f"{rid} {name}\r\n".encode() + bytes(range(256)) + b"\n"


# ----------------------------------------------------------------------------- what is opened, listed and run
_WATCH, _SEEN = [], []


def _audit(event, args):
    if not _WATCH:
        return
    if event == "subprocess.Popen":
        _SEEN.append((event, str(args[1])))
        return
    if event not in ("open", "os.listdir", "os.scandir") or not args:
        return
    p = args[0]
    if p is None or isinstance(p, int):
        return
    try:
        s = os.fsdecode(p)
    except TypeError:
        return
    if any(s == w or s.startswith(w + os.sep) for w in _WATCH):
        _SEEN.append((event, s))


sys.addaudithook(_audit)


class watching:
    """Records every open and listing under the given folders, and every program started."""

    def __init__(self, *dirs):
        self.dirs = sorted({str(d) for d in dirs} | {os.path.realpath(d) for d in dirs})

    def __enter__(self):
        _WATCH[:] = self.dirs
        _SEEN.clear()
        return _SEEN

    def __exit__(self, *exc):
        _WATCH.clear()
        return False


def opened_names(seen):
    return sorted({Path(s).name for e, s in seen if e == "open"})


# ----------------------------------------------------------------------------- the made-up $PROJECT and copy
class World(TJ.World):
    """TJ's $PROJECT; each ledger gets the run folders of todo9_s3_anvil.sbatch: <runs>/<job name>_j<job>/<label>/
    (work_dir) with sweep/ (sweep_out), and marker values."""

    def write(self, rec):
        run_dir = self.runs / f"exp03-todo9-s3-b01_j{rec['job_id']}" / rec["run_label"]
        new = dict(work_dir=str(run_dir), sweep_out=str(run_dir / "sweep"))
        new.update(rec)
        new.update(elapsed_s=MARK_ELAPSED, open_fields=dict(rec.get("open_fields") or {},
                                                            **{"hparams.json": dict(t0=MARK_T0)}))
        return super().write(new)

    def rec(self, rid):
        return json.loads((self.ledger / f"{rid}.json").read_text())

    def put(self, rid, names=NAMES, others=()):
        """The run's files at the ledger's places (sweep_out for the first two names, work_dir for gpu_clock.csv) and
        markers in both folders."""
        r = self.rec(rid)
        for name in names:
            d = Path(r["work_dir"] if name == "gpu_clock.csv" else r["sweep_out"])
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(content(rid, name))
        for name in others:
            for d in (Path(r["work_dir"]), Path(r["sweep_out"])):
                d.mkdir(parents=True, exist_ok=True)
                (d / name).write_bytes(b"marker " + name.encode())

    def populate(self, others=()):
        """A complete run of each role of the copy, one still running, two fixed runs and a check job's ledger; all
        with their three files."""
        self.copy_ids = [self.copy_run(role, level, T1, MARK_LOSS + 0.001 * i, 3000 + i)
                         for i, (role, level) in enumerate(COPY)]
        self.copy_ids.append(self.copy_run("adapt_s1", "0929", T1, None, 0, status="running", end=None))
        self.fixed_ids = [self.fixed_run("0929", 131072, 13000, 3.29), self.fixed_run("0950", 524288, 3250, 3.27)]
        (self.ledger / f"{L.GROUP}_check_fused_j123.json").write_text(json.dumps(dict(run_id="check")))
        for rid in self.copy_ids + self.fixed_ids:
            self.put(rid, others=others)
        self.copy_ids.sort()
        return self


@pytest.fixture
def world(tmp_path):
    return World(tmp_path).populate()


@pytest.fixture
def sacct(tmp_path, monkeypatch):
    return Sacct(tmp_path, monkeypatch)


class Sacct:
    """A made-up sacct on PATH: writes its arguments to argv.txt, prints out.bin and err.bin, exits with code."""

    def __init__(self, tmp, monkeypatch):
        self.bin = tmp / "fakebin"
        self.bin.mkdir()
        self.argv = self.bin / "argv.txt"
        monkeypatch.setenv("PATH", f"{self.bin}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("USER", "testuser")
        self.set()

    def set(self, out=SACCT_OUT, err=b"", code=0, sleep=None):
        (self.bin / "out.bin").write_bytes(out)
        (self.bin / "err.bin").write_bytes(err)
        f = self.bin / "sacct"
        f.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.argv}"\ncat "{self.bin}/out.bin"\n'
                     f'cat "{self.bin}/err.bin" >&2\n' + (f"exec sleep {sleep}\n" if sleep else "") + f"exit {code}\n")
        f.chmod(0o755)

    def args(self):
        return self.argv.read_text().splitlines()


def snap_of(world):
    return world.snapshot()  # 2a's snapshot at TJ.AFTER (after t*)


def run(snap, **kw):
    kw = dict(dict(now=AFTER, head="a" * 40, porcelain="", host="anvil-test"), **kw)
    return D.copy_open(snap, **kw)


def tree(root):
    """Every path under root with its bytes (None for a folder)."""
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in sorted(Path(root).rglob("*"))}


def left(snap):
    return sorted(p.name for p in Path(snap).iterdir() if p.name.startswith(".input2b") or p.name == "input2b")


class Clock(datetime):
    when = AFTER

    @classmethod
    def now(cls, tz=None):
        return cls.when.astimezone(tz)


# ============================================================================= (1) before t*

def test_before_t_star_copy_open_refuses_reads_and_writes_nothing_and_dry_runs(world, sacct, monkeypatch, capsys):
    snap = snap_of(world)
    before = tree(world.tmp)
    for now in (AT_T_STAR, AT_T_STAR - timedelta(days=3)):
        with watching(snap, world.runs) as seen:
            with pytest.raises(J.JudgeError, match="not after t"):
                run(snap, now=now)
        assert seen == []
    assert tree(world.tmp) == before and left(snap) == [] and not sacct.argv.exists()
    # the command line reads the system's clock; --dry runs before t*
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AT_T_STAR)
    assert D.main(["copy-open", str(snap)]) == 1
    assert "not after t" in capsys.readouterr().err
    assert D.main(["copy-open", "--dry", "--ledger-dir", str(world.ledger)]) == 0
    assert "runs of the stage-3 copy" in capsys.readouterr().out
    assert tree(world.tmp) == before and not sacct.argv.exists()


# ============================================================================= (2) after t*

def test_after_t_star_the_three_names_of_each_copy_run_are_copied_byte_for_byte(world, sacct):
    snap = snap_of(world)
    out, man, man_sha = run(snap)
    assert out == snap / "input2b" and left(snap) == ["input2b"]
    roles = {L.parse_run_id(r)["role"] for r in world.copy_ids}
    assert roles == set(L.COPY_ROLES)  # every role, a running run included
    assert sorted(p.name for p in (out / "runs").iterdir()) == world.copy_ids
    for rid in world.fixed_ids:
        assert not (out / "runs" / rid).exists()
    want = {f"runs/{rid}/{name}" for rid in world.copy_ids for name in NAMES} | {"sacct.txt", "manifest2b.json"}
    assert {k for k, v in tree(out).items() if v is not None} == want
    for rid in world.copy_ids:
        for name in NAMES:
            assert (out / "runs" / rid / name).read_bytes() == content(rid, name)
    # manifest2b.json (sec. 4)
    m = json.loads((out / "manifest2b.json").read_text())
    assert m == man and sha(out / "manifest2b.json") == man_sha
    assert set(m) == {"schema", "copy_open_time_utc", "t_star", "tools_head", "tools_clean", "hostname",
                      "snapshot_manifest_sha256", "snapshot_time_utc", "roles", "names", "n_runs", "files", "missing",
                      "sacct"}
    assert m["schema"] == "track3_muonh_s3_describe input2b v1"
    assert m["copy_open_time_utc"] == "2026-12-01 06:30:00 UTC" and m["t_star"] == "2026-11-30T23:59:59-05:00"
    assert (m["tools_head"], m["tools_clean"], m["hostname"]) == ("a" * 40, True, "anvil-test")
    snap_man = json.loads((snap / "manifest.json").read_text())
    assert m["snapshot_manifest_sha256"] == sha(snap / "manifest.json")
    assert m["snapshot_time_utc"] == snap_man["snapshot_time_utc"] == "2026-12-01 06:00:00 UTC"
    assert m["roles"] == list(L.COPY_ROLES) and m["names"] == list(NAMES) and m["n_runs"] == len(world.copy_ids) == 8
    assert [(f["run_id"], f["name"]) for f in m["files"]] == [(r, n) for r in world.copy_ids for n in NAMES]
    for f in m["files"]:
        r = world.rec(f["run_id"])
        src = Path(r["work_dir"] if f["name"] == "gpu_clock.csv" else r["sweep_out"]) / f["name"]
        assert f == dict(run_id=f["run_id"], name=f["name"], orig=str(src), copy=f"input2b/runs/{f['run_id']}/"
                         f"{f['name']}", sha256=sha(src), source_changed=False)
        assert sha(snap / f["copy"]) == f["sha256"]
    assert m["missing"] == []
    # sacct with the arguments of sec. 4, its output as it is
    assert sacct.args() == SACCT_ARGS
    assert (out / "sacct.txt").read_bytes() == SACCT_OUT
    assert m["sacct"] == dict(argv=["sacct"] + SACCT_ARGS, exit_code=0, error=None, stderr="", copy="input2b/sacct.txt",
                              sha256=hashlib.sha256(SACCT_OUT).hexdigest())
    # the copy of 2a is not changed
    assert json.loads((snap / "manifest.json").read_text()) == snap_man


def test_the_tools_tree_and_user_are_recorded_as_they_are(world, sacct, monkeypatch):
    monkeypatch.delenv("USER")
    _, m, _ = run(snap_of(world), porcelain=" M scripts/x.py\n")
    assert m["tools_clean"] is False
    assert sacct.args()[2:4] == ["-u", ""]  # "$USER" of an unset USER, as the shell expands it


# ============================================================================= (3) the closed files and other names

def test_closed_files_and_other_names_are_never_opened_and_the_runs_folders_never_listed(tmp_path, sacct):
    world = World(tmp_path).populate(others=CLOSED + OTHER)
    snap = snap_of(world)
    with watching(world.runs) as seen:
        out, m, _ = run(snap)
    # no listing under the runs; the one program is sacct
    assert [x for x in seen if x[0] != "open"] == [("subprocess.Popen", str(["sacct"] + SACCT_ARGS))]
    assert opened_names(seen) == sorted(NAMES)
    copy_dirs = {str(Path(world.rec(r)[k])) for r in world.copy_ids for k in ("work_dir", "sweep_out")}
    assert {str(Path(s).parent) for e, s in seen if e == "open"} <= copy_dirs  # no fixed run's folder
    assert not [p for p in out.rglob("*") if p.name in CLOSED + OTHER]
    for name in CLOSED:
        with watching(world.runs) as seen:
            with pytest.raises(J.JudgeError, match="closed file"):
                D.copy_named(world.rec(world.copy_ids[0])["sweep_out"], name, tmp_path / "x")
        assert seen == [] and not (tmp_path / "x" / name).exists()
    for name in OTHER + ("s3_nocal_plan.json", "../s3_steps.jsonl"):
        with watching(world.runs) as seen:
            with pytest.raises(J.JudgeError, match="not one of the names"):
                D.copy_named(world.rec(world.copy_ids[0])["sweep_out"], name, tmp_path / "x")
        assert seen == []
    assert D.is_closed_name("s3_plan_v12.json") and not D.is_closed_name("s3_plan_v0.json")


def test_a_link_named_like_one_of_the_three_to_a_closed_file_is_refused(world, sacct):
    snap = snap_of(world)
    sweep = Path(world.rec(world.copy_ids[2])["sweep_out"])
    (sweep / "s3_alg1.jsonl").write_bytes(b"closed")
    (sweep / "s3_steps.jsonl").unlink()
    (sweep / "s3_steps.jsonl").symlink_to("s3_alg1.jsonl")
    with watching(world.runs) as seen:
        with pytest.raises(J.JudgeError, match="'s3_alg1.jsonl' is the name of a closed file"):
            run(snap)
    assert "s3_alg1.jsonl" not in opened_names(seen) and left(snap) == []


# ============================================================================= (4) missing files

def test_missing_files_are_listed_and_the_command_ends_with_0(world, sacct, monkeypatch, capsys):
    a, b, c = world.copy_ids[:3]
    (Path(world.rec(a)["work_dir"]) / "gpu_clock.csv").unlink()
    for name in ("s3_steps.jsonl", "cbs_events.jsonl"):
        (Path(world.rec(b)["sweep_out"]) / name).unlink()
    rec = dict(world.rec(c), work_dir=None)  # a ledger without the folder
    (world.ledger / f"{c}.json").write_text(json.dumps(rec))
    snap = snap_of(world)
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "b" * 40 + "\n")
    assert D.main(["copy-open", str(snap)]) == 0
    text = capsys.readouterr().out
    m = json.loads((snap / "input2b" / "manifest2b.json").read_text())
    want = [dict(run_id=a, name="gpu_clock.csv", orig=str(Path(world.rec(a)["work_dir"]) / "gpu_clock.csv")),
            dict(run_id=b, name="s3_steps.jsonl", orig=str(Path(world.rec(b)["sweep_out"]) / "s3_steps.jsonl")),
            dict(run_id=b, name="cbs_events.jsonl", orig=str(Path(world.rec(b)["sweep_out"]) / "cbs_events.jsonl")),
            dict(run_id=c, name="gpu_clock.csv", orig=None)]
    assert m["missing"] == want and len(m["files"]) == 3 * 8 - 4 and m["tools_head"] == "b" * 40
    assert "files copied: 20 of 24" in text and "files missing (listed in manifest2b.json, not a stop): 4" in text
    for x in want:
        assert f"  {x['run_id']} {x['name']} {x['orig']}" in text
    assert not (snap / "input2b" / "runs" / a / "gpu_clock.csv").exists()
    assert (snap / "input2b" / "runs" / a / "s3_steps.jsonl").is_file()


def test_the_console_shows_counts_and_no_ledger_value_or_file_content(world, sacct, capsys, monkeypatch):
    snap = snap_of(world)
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "c" * 40 + "\n")
    assert D.main(["copy-open", str(snap)]) == 0
    text = capsys.readouterr().out
    man = snap / "input2b" / "manifest2b.json"
    assert text.splitlines() == [
        "runs of the stage-3 copy (roles adapt_up, adapt_s1, simple, rep_up, nocal_up, nocal_s1): 8",
        "files copied: 24 of 24",
        "files missing (listed in manifest2b.json, not a stop): 0",
        f"sacct: exit code 0, input2b/sacct.txt sha256 {hashlib.sha256(SACCT_OUT).hexdigest()}",
        f"manifest2b.json: {man} sha256 {sha(man)}"]
    for mark in (str(MARK_ELAPSED), MARK_T0, "3.2987", str(T1), "JobID"):
        assert mark not in text


# ============================================================================= (5) sacct fails

@pytest.mark.parametrize("case", ["exit", "missing", "timeout"])
def test_a_failed_sacct_is_written_down_and_is_no_stop(world, sacct, monkeypatch, case):
    snap = snap_of(world)
    if case == "exit":
        sacct.set(out=b"partial\n", err=b"sacct: error: Problem talking to the database\n", code=3)
    elif case == "missing":
        empty = world.tmp / "nobin"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
    else:
        sacct.set(out=b"", sleep=5)
        monkeypatch.setattr(D, "SACCT_TIMEOUT_S", 0.5)
    out, m, man_sha = run(snap)
    s = m["sacct"]
    assert (s["argv"], s["copy"]) == (["sacct"] + SACCT_ARGS, "input2b/sacct.txt")
    assert s["sha256"] == sha(out / "sacct.txt") and len(m["files"]) == 24
    if case == "exit":
        assert (s["exit_code"], s["error"]) == (3, None)
        assert s["stderr"] == "sacct: error: Problem talking to the database\n"
        assert (out / "sacct.txt").read_bytes() == b"partial\n"
    elif case == "missing":
        assert s["exit_code"] is None and s["error"].startswith("FileNotFoundError") and s["stderr"] == ""
        assert (out / "sacct.txt").read_bytes() == b""
    else:
        assert s["exit_code"] is None and s["error"] == "TimeoutExpired: no exit within 0.5 s"
    lines = D.copy_lines(out, m, man_sha)
    assert [x for x in lines if x.startswith("sacct FAILED (")] == [
        f"sacct FAILED ({'exit code 3' if case == 'exit' else s['error']}); its output and error are in "
        "input2b/sacct.txt and manifest2b.json (not a stop)"]


def test_run_sacct_keeps_what_a_timeout_gave(monkeypatch):
    def late(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 1, output=b"some", stderr=b"err")
    monkeypatch.setattr(D.subprocess, "run", late)
    assert D.run_sacct(["sacct"]) == (b"some", dict(exit_code=None, error="TimeoutExpired: no exit within 600 s",
                                                     stderr="err"))


# ============================================================================= (6) input2b exists

@pytest.mark.parametrize("empty", [True, False])
def test_an_existing_input2b_is_refused_and_not_changed(world, sacct, empty):
    snap = snap_of(world)
    (snap / "input2b").mkdir()
    if not empty:
        (snap / "input2b" / "manifest2b.json").write_text("an earlier one\n")
    before = tree(snap)
    with watching(world.runs) as seen:
        with pytest.raises(J.JudgeError, match="input2b exists; it is not overwritten"):
            run(snap)
    assert seen == [] and tree(snap) == before and not sacct.argv.exists()


def test_input2b_made_while_copying_is_not_overwritten(world, sacct, monkeypatch):
    snap = snap_of(world)
    real = D.copy_named

    def copy(*a):
        if not (snap / "input2b").exists():
            (snap / "input2b").mkdir()  # another copy-open finished first
        return real(*a)
    monkeypatch.setattr(D, "copy_named", copy)
    with pytest.raises(J.JudgeError, match="not overwritten"):
        run(snap)
    assert left(snap) == ["input2b"] and list((snap / "input2b").iterdir()) == []


# ============================================================================= (7) a failure midway

def test_a_failure_midway_leaves_neither_input2b_nor_the_temporary_folder(world, sacct, monkeypatch, capsys):
    snap = snap_of(world)
    real, calls = D.copy_named, []

    def copy(src, name, dst):
        calls.append(left(snap))
        if len(calls) == 2:
            raise OSError("disk full")
        return real(src, name, dst)
    monkeypatch.setattr(D, "copy_named", copy)
    with pytest.raises(OSError, match="disk full"):
        run(snap)
    assert len(calls[0]) == 1 and calls[0][0].startswith(".input2b.partial-")  # written beside input2b, not into it
    assert left(snap) == [] and not sacct.argv.exists()
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "d" * 40 + "\n")
    calls.clear()
    assert D.main(["copy-open", str(snap)]) == 1
    assert "ERROR: OSError: disk full" in capsys.readouterr().err and left(snap) == []


def test_a_copy_that_is_not_the_bytes_read_stops_with_nothing_left(world, sacct, monkeypatch):
    snap = snap_of(world)
    real = J.sha256_file
    monkeypatch.setattr(J, "sha256_file", lambda p: "0" * 64 if ".input2b.partial-" in str(p) else real(p))
    with pytest.raises(J.JudgeError, match="is not the bytes read"):
        run(snap)
    assert left(snap) == []


def test_a_source_that_grows_while_copied_is_marked_and_the_copy_is_the_bytes_read(world, sacct, monkeypatch,
                                                                                     capsys):
    snap = snap_of(world)
    rid = world.copy_ids[-1]
    clock = Path(world.rec(rid)["work_dir"]) / "gpu_clock.csv"
    real = J.sha256_file

    def grow(p):
        if Path(p) == clock and ".input2b" not in str(p):
            with open(clock, "ab") as f:
                f.write(b"one more second\n")
        return real(p)
    monkeypatch.setattr(J, "sha256_file", grow)
    out, m, man_sha = run(snap)
    changed = [(f["run_id"], f["name"]) for f in m["files"] if f["source_changed"]]
    assert changed == [(rid, "gpu_clock.csv")]
    assert (out / "runs" / rid / "gpu_clock.csv").read_bytes() == content(rid, "gpu_clock.csv")
    lines = D.copy_lines(out, m, man_sha)
    i = lines.index("files that changed while they were copied (the copy holds the bytes read; a run still "
                    "running?): 1")
    assert lines[i + 1] == f"  {rid} gpu_clock.csv"


# ============================================================================= (8) --dry

def test_dry_counts_opens_no_run_file_writes_nothing_runs_no_sacct_and_shows_no_run(world, sacct, capsys):
    a, b = world.copy_ids[:2]
    (Path(world.rec(a)["work_dir"]) / "gpu_clock.csv").unlink()
    (Path(world.rec(b)["sweep_out"]) / "cbs_events.jsonl").unlink()
    (world.ledger / f"{b}.json").write_text(json.dumps(dict(world.rec(b), sweep_out=None)))
    before = tree(world.tmp)
    with watching(world.runs, world.tmp / "fakebin") as seen:
        assert D.main(["copy-open", "--dry", "--ledger-dir", str(world.ledger)]) == 0
    assert seen == [] and tree(world.tmp) == before and not sacct.argv.exists()
    text = capsys.readouterr().out
    assert text.splitlines() == [
        f"copy-open --dry: the ledgers in {world.ledger} (no run file opened, nothing written, sacct not run)",
        "runs of the stage-3 copy (roles adapt_up, adapt_s1, simple, rep_up, nocal_up, nocal_s1): 8",
        "s3_steps.jsonl: there 7, missing 1",
        "cbs_events.jsonl: there 7, missing 1",
        "gpu_clock.csv: there 7, missing 1"]
    for rid in world.copy_ids + world.fixed_ids:
        p = L.parse_run_id(rid)
        for mark in (rid, p["label"], p["job"]):
            assert mark not in text
    for mark in (str(T1), str(MARK_ELAPSED), MARK_T0, "3.29", "_mu09", "_T1"):
        assert mark not in text


def test_dry_errors_name_no_run(world, tmp_path, capsys):
    assert D.main(["copy-open", "--dry", "--ledger-dir", str(tmp_path / "no_such")]) == 1
    assert "is not a folder" in capsys.readouterr().err
    sweep = Path(world.rec(world.copy_ids[0])["sweep_out"])
    sweep.chmod(0)
    try:
        assert D.main(["copy-open", "--dry", "--ledger-dir", str(world.ledger)]) == 1
        err = capsys.readouterr().err
        assert err == "ERROR: JudgeError: a run's file cannot be looked at (PermissionError)\n"
    finally:
        sweep.chmod(0o755)
    (world.ledger / f"{world.copy_ids[0]}.json").write_text("{not json")
    assert D.main(["copy-open", "--dry", "--ledger-dir", str(world.ledger)]) == 1
    err = capsys.readouterr().err
    assert err == f"ERROR: JudgeError: a ledger under {world.ledger} cannot be read (JSONDecodeError)\n"


def test_an_unreadable_folder_stops_copy_open_with_nothing_left(world, sacct):
    snap = snap_of(world)
    sweep = Path(world.rec(world.copy_ids[3])["sweep_out"])
    sweep.chmod(0)
    try:
        with pytest.raises(J.JudgeError, match="cannot be looked at"):
            run(snap)
    finally:
        sweep.chmod(0o755)
    assert left(snap) == [] and not sacct.argv.exists()


# ============================================================================= (9) not a copy of 2a

def test_a_folder_that_is_not_2as_copy_or_was_taken_before_t_star_is_refused(world, sacct):
    snap = snap_of(world)
    man = snap / "manifest.json"
    good = man.read_text()
    cases = [(lambda: man.unlink(), "manifest.json .* cannot be read"),
             (lambda: man.write_text("[]"), "not a copy of 2a's snapshot"),
             (lambda: man.write_text(json.dumps(dict(json.loads(good), schema="track3_muonh_s3_judge snapshot v2"))),
              "not a copy of 2a's snapshot"),
             (lambda: man.write_text(json.dumps(dict(json.loads(good), snapshot_time_utc="2026-12-01 04:59:59 UTC"))),
              "not after t"),
             (lambda: man.write_text(json.dumps(dict(json.loads(good), snapshot_time_utc="2026-12-01T06:00:00Z"))),
              "is not '%Y-%m-%d %H:%M:%S UTC'"),
             (lambda: (snap / "input" / "ledger").rename(snap / "input" / "ledger_away"), "is not a folder")]
    for change, msg in cases:
        change()
        with watching(world.runs) as seen:
            with pytest.raises(J.JudgeError, match=msg):
                run(snap)
        assert seen == [] and left(snap) == [] and not sacct.argv.exists()
        man.write_text(good)
        if (snap / "input" / "ledger_away").exists():
            (snap / "input" / "ledger_away").rename(snap / "input" / "ledger")
    run(snap)  # the same folder, put back, is taken


def test_run_ids_that_would_not_name_one_folder_each_are_refused(world, sacct):
    snap = snap_of(world)
    led = snap / "input" / "ledger"
    a, b = world.copy_ids[:2]
    good = (led / f"{b}.json").read_text()
    for rid in (a, "../../elsewhere", None):
        (led / f"{b}.json").write_text(json.dumps(dict(json.loads(good), run_id=rid)))
        with pytest.raises(J.JudgeError, match="do not name one stage-3 copy run each"):
            run(snap)
        assert left(snap) == []
    (led / f"{b}.json").write_text("{")
    with pytest.raises(J.JudgeError, match="cannot be read"):
        run(snap)


# ============================================================================= (10) the command line

def test_the_command_line_has_no_time_argument_and_takes_one_of_two_forms(capsys, tmp_path):
    for argv in (["--help"], ["copy-open", "--help"]):
        with pytest.raises(SystemExit) as e:
            D.main(argv)
        assert e.value.code == 0
        text = capsys.readouterr().out
        assert "--now" not in text and "time" not in text
    for argv in (["copy-open", "x", "--now", "2026-12-02T00:00:00+00:00"],
                 ["copy-open", "--dry", "--ledger-dir", "x", "--now", "2026-12-02"],
                 ["copy-open"], ["copy-open", "--dry"], ["copy-open", "x", "--ledger-dir", "y"],
                 ["copy-open", "x", "--dry", "--ledger-dir", "y"], ["copy-open", "--ledger-dir", "y"], [],
                 ["describe", "x"], ["figures", "x"]):
        with pytest.raises(SystemExit) as e:
            D.main(argv)
        assert e.value.code == 2
    capsys.readouterr()


def test_the_script_runs_as_a_program(world, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "copy-open", "--dry", "--ledger-dir", str(world.ledger)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert e.value.code == 0 and "runs of the stage-3 copy" in capsys.readouterr().out


# ============================================================================= (11) no matplotlib

def test_importing_the_tool_does_not_import_matplotlib():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import track3_muonh_s3_describe; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib'))")
    p = subprocess.run([sys.executable, "-c", code, str(REPO / "scripts")], capture_output=True, text=True, check=True)
    assert p.stdout == "[]\n"


def test_the_names_and_the_guard_follow_the_spec():
    assert D.COPY_NAMES == NAMES
    assert D.PLACE_OF == {"s3_steps.jsonl": "sweep_out", "cbs_events.jsonl": "sweep_out", "gpu_clock.csv": "work_dir"}
    assert not set(NAMES) & set(CLOSED)
    for name in CLOSED:
        assert D.is_closed_name(name)
    assert D.INPUT2B_SCHEMA == "track3_muonh_s3_describe input2b v1"
    assert stat.S_ISREG(os.stat(SCRIPT).st_mode)
