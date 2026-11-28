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


# ##############################################################################################################
# describe and figures (Q1 of sec. 2): secs. 5-8.1, 13, 14 and 15's Q1 part, and the request's readings 1-10.
# Expected values come from the spec's sentences by hand (formulas written again here), never from describe.
# ##############################################################################################################
import math as _math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from fractions import Fraction  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import csv as _csv  # noqa: E402

import numpy as np  # noqa: E402

import track3_muonh_s2_bstar as BS  # noqa: E402
import track3_muonh_s3_plan as P  # noqa: E402

U = 65536
I_PROBE = 131_072_000  # sec. 3, written again
B1 = 524288
T_TABLE = {131072: 0.297, 262144: 0.561, 524288: 1.096, 1048576: 2.159, 2097152: 4.274}  # sec. 3, written again
C_TABLE = {131072: 57.916, 524288: 58.060, 2097152: 57.702}
BIG_C = {131072: 10.0, 524288: 20.0, 2097152: 40.0}  # sec. 15: a table whose errors are large
F = {"0929": _math.sqrt(1.519), "0975": _math.sqrt(2.190)}
# Values people do not see (sec. 0): t0 of hparams.json and the target of calib_open.json; neither may reach out2b/
MARK_T0_Q, MARK_TARGET, MARK_RATIO = "0.8642097531", 97531086420, "1.0864209753"
TOL = 1e-12


def close(a, b, tol=TOL):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def probes_by_rule(reads, T):
    """Sec. 3 written again: probe k before the first step whose read is in [k I, T)."""
    out, k = [], 1
    for i, r in enumerate(reads):
        if k * I_PROBE <= r < T:
            out.append(i)
            k += 1
    return out


def make_dn(T, steps):
    """A made-up dn (sec. 8.0's form): steps - 1 steps of two multiples of 65,536 around T / steps, then the last
    step with the rest."""
    lo = max(131072, U * int((T / steps) // U))
    hi = lo + U
    base = (steps - 1) * lo
    x = max(0, -(-(T - base - hi) // U))
    rest = T - base - x * U
    assert 0 < rest <= hi and x <= steps - 1, (T, steps)
    seq = []
    for B, n in ((lo, steps - 1 - x), (hi, x), (rest, 1)):
        if n and seq and seq[-1][0] == B:
            seq[-1][1] += n
        elif n:
            seq.append([B, n])
    dn, first = [], 0
    for B, n in seq:
        dn.append(dict(B=B, first_step=first, last_step=first + n - 1, n_steps=n, n_kept=max(0, n - 12),
                       median_s=0.5, t_table_s=None, rel_diff=None, flag=False))
        first += n
    return dn


def dn_rows(dn):
    """Sec. 8.0 written again: n_steps steps of B each, read from 0 adding B."""
    rows, read = [], 0
    for d in dn:
        for _ in range(d["n_steps"]):
            rows.append((len(rows), read, d["B"]))
            read += d["B"]
    return rows


def t_hand(B):
    """Sec. 3 written again (the real table)."""
    if B in T_TABLE:
        return T_TABLE[B]
    if B < 131072:
        return _math.exp(_math.log(0.297) + (_math.log(B) - _math.log(131072)) * (_math.log(0.561) - _math.log(0.297))
                         / (_math.log(262144) - _math.log(131072)))
    lo = max(b for b in T_TABLE if b < B)
    hi = min(b for b in T_TABLE if b > B)
    return T_TABLE[lo] + (B - lo) / (hi - lo) * (T_TABLE[hi] - T_TABLE[lo])


def c_hand(B, table=C_TABLE):
    if B in table:
        return table[B]
    lo = max(b for b in table if b < B)
    hi = min(b for b in table if b > B)
    return table[lo] + (B - lo) / (hi - lo) * (table[hi] - table[lo])


def t_run_hand(dn, T, probe=True, c_table=C_TABLE):
    rows = dn_rows(dn)
    train = _math.fsum(t_hand(B) for _, _, B in rows)
    idx = probes_by_rule([r for _, r, _ in rows], T) if probe else []
    cost = _math.fsum(c_hand(rows[i - 1][2], c_table) for i in idx)
    return train + cost, train, cost, [rows[i][0] for i in idx]


class DWorld(World):
    """World's $PROJECT with what describe reads: s3_summary.json's open fields of the copy's runs (a made-up dn, the
    rule's n_probes), the runs' three files that copy-open copies, and markers in t0 and calib_open.json."""

    def __init__(self, tmp):
        self.dn_of, self.file_rows = {}, {}
        super().__init__(tmp)

    def add_input(self, kind, plan=None, version=None, added=TJ.ADDED, **extra):
        if kind == "calib":
            extra = dict(extra, target_tokens=MARK_TARGET, t0=MARK_T0_Q, reached_over_target=MARK_RATIO)
        return super().add_input(kind, plan, version, added, **extra)

    def write(self, rec):
        run_dir = self.runs / f"exp03-todo9-s3-b01_j{rec['job_id']}" / rec["run_label"]
        new = dict(work_dir=str(run_dir), sweep_out=str(run_dir / "sweep"))
        new.update(rec)
        of = dict(rec.get("open_fields") or {}, **{"hparams.json": dict(t0=MARK_T0_Q, start_batch=131072)})
        steps = (of.get("summary.json") or {}).get("train_steps")
        if rec.get("stage3_copy") and steps:
            dn = self.dn_of.get(rec["run_label"]) or make_dn(rec["tokens"], steps)
            reads = [r for _, r, _ in dn_rows(dn)]
            n = len(probes_by_rule(reads, rec["tokens"])) if rec["role_name"] in L.PROBE_ROLES else 0
            of["s3_summary.json"] = dict(dn=dn, dn_flag="no", n_probes=n, n_usable=n, n_batch_changes=len(dn) - 1,
                                         probe_seconds_median=57.0, probe_seconds_first=60.0)
        new.update(elapsed_s=MARK_ELAPSED, open_fields=of)
        return TJ.World.write(self, new)

    def files(self, rid):
        """The run's s3_steps.jsonl and cbs_events.jsonl from its dn, and a gpu_clock.csv."""
        r = self.rec(rid)
        sweep, work = Path(r["sweep_out"]), Path(r["work_dir"])
        sweep.mkdir(parents=True, exist_ok=True)
        dn = (r["open_fields"].get("s3_summary.json") or {}).get("dn")
        rows = self.file_rows.get(rid) or (dn_rows(dn) if dn else [])
        (sweep / "s3_steps.jsonl").write_text("".join(json.dumps(dict(
            step=s, read=rd, B_sched=B, B_actual=B, eta=1.0, clock_s=0.5 * (s + 1), wall=1.8e9 + s)) + "\n"
            for s, rd, B in rows))
        probe = r["role_name"] in L.PROBE_ROLES
        idx = probes_by_rule([rd for _, rd, _ in rows], r["tokens"]) if probe else []
        ev = [dict(kind="start")] + [dict(kind="probe_step", step=rows[i][0], seconds=58.5) for i in idx] + [
            dict(kind="eval", step=0)]
        (sweep / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
        (work / "gpu_clock.csv").write_text("2026/11/28 08:00:00.000, 1980, 50, 600.0\n")


BSTAR_VERSIONS = dict(python="3.12.14", numpy="2.5.3", machine="made-up")  # 11-3d's versions (made up)


def make_bstar(folder, s2_sha, status=None, tokens=None, draws=None, n=10_000, seed=7):
    """A made-up b* JSON and npz of 11-3d's form (write_npz), with rho_obs's intervals of its own draws."""
    folder.mkdir(parents=True, exist_ok=True)
    status = dict({lv: "ok" for lv in L.LEVEL_ORDER}, **(status or {}))
    tokens = dict({"0950": 524288.0, "0929": 600000.0, "0975": 450000.0}, **(tokens or {}))
    rng = np.random.default_rng(seed)
    draws = draws or {lv: tokens[lv] * np.exp(rng.normal(0.0, 0.08, size=n)) for lv in L.LEVEL_ORDER}
    levels = []
    for lv in L.LEVEL_ORDER:
        point = dict(status=status[lv], text="made up")
        if status[lv] in ("ok", "ok_undecided_after_knee"):
            point.update(bstar_tokens_smaller_coordinate=tokens[lv], bstar_over_1x=tokens[lv] / B1)
        batches = [dict(b="x", batch_tokens=b, kstar_kind="value", kstar_used=float(k), state="identified")
                   for b, k in sorted(TJ.KSTAR[lv].items())]
        batches.insert(0, dict(b="1/8", batch_tokens=65536, kstar_kind="value", kstar_used=26000.0))
        batches.append(dict(b="8", batch_tokens=4194304, kstar_kind="lower", kstar_used=1300.0))
        levels.append(dict(level=lv, state="final", points_digest=f"digest-{lv}", point=point, batches=batches,
                           draws=dict(seed=1, n=n, noise_sha256=f"noise-{lv}")))
    rho = []
    for lv in L.MAIN_LEVELS:
        with np.errstate(invalid="ignore"):
            iv = BS.interval(BS.ratio(draws[lv], draws["0950"]))
        rho.append(dict(level=lv, state="final", point=0.0, point_bstar=[status[lv], status["0950"]],
                        interval=dict(iv, lo=BS.jnum(iv["lo"]), hi=BS.jnum(iv["hi"]))))
    js = folder / "todo9_s2_bstar.json"
    js.write_text(json.dumps(dict(versions=BSTAR_VERSIONS, levels=levels, rho_obs=rho), indent=1))
    arrays = dict(schema=np.asarray(BS.SCHEMA), plan_sha256=np.asarray(s2_sha), numpy_version=np.asarray("2.5.3"),
                  levels=np.asarray(sorted(L.LEVEL_ORDER), dtype=str))
    for lv in L.LEVEL_ORDER:
        arrays.update({f"mu{lv}_points_digest": np.asarray(f"digest-{lv}"),
                       f"mu{lv}_noise_sha256": np.asarray(f"noise-{lv}"), f"mu{lv}_bstar": np.asarray(draws[lv])})
    npz = folder / "bstar_made_up.npz"
    if npz.exists():
        npz.unlink()
    BS.write_npz(npz, arrays)
    return js, npz, draws


def judge_out(snap, res):
    """2a's out/ by its own write_outputs and the --judge-sha record (shasum -a 256's form)."""
    res["environment"] = dict(numpy=np.__version__, python="3.x", platform="test", machine="test", head="f" * 40)
    J.write_outputs(snap / "out", res)
    rec = snap.parent / f"{snap.name}_judge_sha.txt"
    rec.write_text("".join(f"{sha(snap / x)}  {x}\n" for x in D.JUDGE_FILES))
    return rec


def build_case(tmp, mp, prepare=None, copy_open=True, bstar=None):
    """A copy of 2a over DWorld's $PROJECT (full: every configuration, the repeats), its out/ and --judge-sha, input2b/
    by copy-open and made-up b* files. prepare(world) may change the world before the copy."""
    mp.setattr(J, "N_DRAWS", 400)
    world = DWorld(tmp)
    if prepare is not None:
        prepare(world)
    else:
        world.full()
    for p in sorted(world.ledger.glob(f"{L.GROUP}_*.json")):
        rec = json.loads(p.read_text())
        if rec.get("stage3_copy"):
            world.files(rec["run_id"])
    snap = world.snapshot()
    root, s2_sha = world.repo()
    res = J.run(snap, root, s2_sha)
    judge_sha = judge_out(snap, res)
    if copy_open:
        Sacct(tmp, mp)
        D.copy_open(snap, now=AFTER, head="a" * 40, porcelain="", host="anvil-test")
    js, npz, draws = make_bstar(tmp / "bstar", s2_sha, **(bstar or {}))
    return SimpleNamespace(world=world, snap=snap, root=root, s2_sha=s2_sha, judge_sha=judge_sha, json=js, npz=npz,
                           draws=draws, res=res)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        return build_case(tmp_path_factory.mktemp("base"), mp)


@pytest.fixture
def few(monkeypatch):
    monkeypatch.setattr(J, "N_DRAWS", 400)


@pytest.fixture
def case(base, tmp_path, few):
    """The base case with its own copy of the snapshot folder, --judge-sha and b* files."""
    snap = tmp_path / base.snap.name
    shutil.copytree(base.snap, snap, symlinks=True)
    judge = tmp_path / base.judge_sha.name
    shutil.copyfile(base.judge_sha, judge)
    (tmp_path / "bstar").mkdir()
    js, npz = tmp_path / "bstar" / base.json.name, tmp_path / "bstar" / base.npz.name
    shutil.copyfile(base.json, js)
    shutil.copyfile(base.npz, npz)
    return SimpleNamespace(**dict(vars(base), snap=snap, judge_sha=judge, json=js, npz=npz, tmp=tmp_path))


def describe(c, **kw):
    args = dict(now=AFTER, porcelain="", head="e" * 40, repo_root=c.root, s2_plan_sha256=c.s2_sha, bstar_json=c.json)
    for key, path in (("bstar_json_sha256", c.json), ("bstar_npz_sha256", c.npz)):
        if key not in kw:
            args[key] = sha(path) if path.exists() else "0" * 64
    args.update(kw)
    return D.describe(c.snap, c.judge_sha, c.npz, **args)


def record(c):
    return json.loads((c.snap / "out2b" / "describe.json").read_text())


def left2b(snap):
    return sorted(p.name for p in Path(snap).iterdir() if p.name.startswith(".out2b") or p.name == "out2b"
                  or p.name.startswith("fig2b") or p.name.startswith(".fig2b"))


def edit_manifest2b(snap, change):
    path = snap / "input2b" / "manifest2b.json"
    m = json.loads(path.read_text())
    change(m)
    path.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")


def copy_ids(c, role=None):
    return sorted(r["run_id"] for r in c.res["runs"] if r["counted"] and r["role"] in L.COPY_ROLES
                  and (role is None or r["role"] == role))


def runs_by_hand(c, d):
    """Sec. 8.1 written again: T_run of every counted copy run from its ledger's dn (the probes for the roles with
    one), the rule's number of probes equal to the ledger's, no mark. Returns the run ids."""
    runs = copy_ids(c)
    assert sorted(d["time"]["runs"]) == runs
    for rid in runs:
        rec = json.loads((c.snap / "input" / "ledger" / f"{rid}.json").read_text())
        dn = rec["open_fields"]["s3_summary.json"]["dn"]
        want, train, cost, steps = t_run_hand(dn, rec["tokens"], probe=rec["role_name"] in L.PROBE_ROLES)
        t = d["time"]["runs"][rid]
        assert close(t["T_run_s"], want) and close(t["train_s"], train) and close(t["probe_s"], cost)
        assert t["n_probes_rule"] == len(steps) == t["n_probes_ledger"] and t["marks"] == [] and t["outcome"] == "出た"
    return runs


def interval_by_hand(v):
    """Sec. 9 of 2a written again: undetermined = the nan draws; no interval if 40 x undetermined > n, else numpy's
    linear 2.5% and 97.5% of the others."""
    und = int(np.isnan(v).sum())
    if und * 40 > len(v):
        return None, None, und
    w = v[~np.isnan(v)]
    return float(np.percentile(w, 2.5, method="linear")), float(np.percentile(w, 97.5, method="linear")), und


def assert_ln_interval(iv, v):
    lo, hi, und = interval_by_hand(v)
    assert iv["n_undetermined"] == und
    if lo is None:
        assert iv["ln_lo"] is None and iv["lo_s"] is None
        return
    assert close(iv["ln_lo"], lo) and close(iv["ln_hi"], hi)
    assert close(iv["lo_s"], _math.exp(lo)) and close(iv["hi_s"], _math.exp(hi))


def fixed_by_hand(res, d):
    """Reading 1 and sec. 8.1 written again, for every level: ln T_fix's draws are 2a's fixed_lnk_<level> column of the
    batch's place among the level's batches (2a's order, not the curve points' only) plus ln t(B); the fastest point
    is the curve point of the least T_fix (the smaller batch on a tie), its draws each draw's minimum (nan if any)."""
    for level in J.LEVELS:
        ctx = J.level_context(level, res["fixed"], res["runs"])
        lnk = res["_draws"][f"fixed_lnk_{level}"]
        assert lnk.shape[1] == len(ctx["batches"])
        cols = []
        for j, b in enumerate(ctx["batches"]):
            f = d["time"]["fixed"][f"fixed_mu{level}_B{b}"]
            if ctx["cls"][b] != "curve":
                assert f["outcome"] == "計算できない（K*が点の値で出ない）" and f["interval"] is None
                continue
            lt = _math.log(t_hand(b))
            point = res["fixed"][f"fixed_mu{level}_B{b}"]["ln_kstar"] + lt
            assert close(f["ln_T_fix"], point) and f["outcome"] == "出た"
            assert_ln_interval(f["interval"], lnk[:, j] + lt)
            cols.append((point, b, lnk[:, j] + lt))
        fast = d["time"]["fastest"][level]
        point, b, _ = min(cols, key=lambda x: (x[0], x[1]))
        assert fast["batch_point"] == b and close(fast["ln_T"], point)
        assert_ln_interval(fast["interval"], np.min(np.stack([x[2] for x in cols], axis=1), axis=1))


# ============================================================================= tables (reading 9) and constants

def test_the_time_and_c_tables_are_todo9s_and_the_constants_the_specs():
    text = (REPO / "experiments" / "exp03_track3_baseline" / "todo" / "todo9.md").read_text().splitlines()
    rows = [x for x in text[275:282] if re.match(r"\| [0-9/]+×（", x)]
    t, c = {}, {}
    for x in rows:
        cells = [y.strip() for y in x.strip("|").split("|")]
        b = int(re.search(r"（([0-9,]+)）", cells[0]).group(1).replace(",", ""))
        t[b] = float(cells[2])
        m = re.fullmatch(r"([0-9.]+)（[0-9]+）", cells[5])
        if m:
            c[b] = float(m.group(1))
    assert len(rows) == 5
    assert D.T_TABLE == S3.T_STEP == t == T_TABLE
    assert D.C_TABLE == c == C_TABLE
    assert D.BSTAR_JSON_FILE == "experiments/exp03_track3_baseline/results/todo9_s2_bstar.json"
    assert D.BSTAR_JSON_SHA256 == "a74720cca631fd4844b3ec9d1c9db37a7f0e3ca2b64e32a44774561ff2d03ee2"
    assert D.BSTAR_NPZ_SHA256 == "7efcfafcb22695242f4fb7b6f70eeee40bd07fd0a64a9dc3754ad8044dc83b98"
    assert D.F_BAND == F and P.S2_PLAN_SHA256.startswith("b0d2f913")
    assert D.JUDGE_FILES == ("out/judge.json", "out/table.md", "out/draws.npz", "out/summary.json")


# ============================================================================= 8.0: the steps of a run

def test_8_0_the_steps_from_dn_and_each_check():
    dn = [dict(B=2 * U, first_step=0, last_step=2, n_steps=3), dict(B=4 * U, first_step=3, last_step=4, n_steps=2)]
    rows, bad = D.rows_from_dn(dn, 5, 14 * U)
    assert bad == [] and D.triples(rows) == [(0, 0, 2 * U), (1, 2 * U, 2 * U), (2, 4 * U, 2 * U), (3, 6 * U, 4 * U),
                                              (4, 10 * U, 4 * U)]
    cases = [(dict(dn[0], first_step=1, last_step=3), "dn_first_step_not_0"),
             (dict(dn[0], last_step=1), "dn_not_contiguous")]
    for first, name in cases:
        assert name in D.rows_from_dn([first, dn[1]], 5, 14 * U)[1]
    assert D.rows_from_dn([dn[0], dict(dn[1], n_steps=3)], 6, 18 * U)[1] == ["dn_n_steps_not_span"]
    assert D.rows_from_dn(dn, 6, 14 * U) == (None, ["dn_steps_not_train_steps"])
    assert D.rows_from_dn(dn, 5, 15 * U) == (None, ["dn_tokens_not_T"])
    assert D.rows_from_dn(dn, None, 14 * U) == (None, ["dn_steps_not_train_steps"])
    for bad_dn in ([], {}, [dict(dn[0], B=True)], [dict(dn[0], n_steps=0)], [dict(dn[0], B=-U)], ["x"],
                   [dict(dn[0], B=2.0 * U)]):
        assert D.rows_from_dn(bad_dn, 5, 14 * U) == (None, ["dn_form"])
    lines = [dict(step=s, read=r, B_actual=b, B_sched=b) for s, r, b in D.triples(rows)]
    assert D.triples(D.rows_from_steps_file(lines, 5, 14 * U)[0]) == D.triples(rows)
    assert D.rows_from_steps_file(lines[1:], 4, 12 * U)[1] == ["steps_file_not_consecutive",
                                                               "steps_file_read_not_cumulative"]
    assert D.rows_from_steps_file([lines[0], dict(lines[1], read=3 * U)] + lines[2:], 5, 14 * U)[1] == [
        "steps_file_read_not_cumulative"]
    assert D.rows_from_steps_file(lines, 4, 14 * U)[1] == ["steps_file_steps_not_train_steps"]
    assert D.rows_from_steps_file(lines, 5, 13 * U)[1] == ["steps_file_tokens_not_T"]
    for bad_lines in (None, [], [dict(lines[0], read=None)], [dict(lines[0], B_actual=0)]):
        assert D.rows_from_steps_file(bad_lines, 5, 14 * U) == (None, ["steps_file_form"])


def test_w_at_the_window_ends_read_exactly_0_15_t_and_0_9_t():
    """T1 = 26,000 x 65,536: 0.15 T1 = 3,900 x 65,536 is outside (20 read > 3 T), 0.9 T1 = 23,400 x 65,536 inside
    (10 (T - read) >= T)."""
    T = T1
    assert T == 26000 * U
    seq = [(2, 1950), (4, 1), (2, 9748), (6, 1), (32, 81), (2, 1)]
    dn, first = [], 0
    for b, n in seq:
        dn.append(dict(B=b * U, first_step=first, last_step=first + n - 1, n_steps=n))
        first += n
    rows, bad = D.rows_from_dn(dn, first, T)
    assert bad == [] and rows[1950]["read"] == 3900 * U and rows[1950 + 1 + 9748]["read"] == 23400 * U
    W, why = D.window_of(dict(rows=rows, problems=[], T=T))
    assert why == [] and W == Fraction((9748 * 2 + 6) * U, 9748 + 1)
    assert D.window_of(dict(rows=[dict(step=0, read=0, B_actual=T)], problems=[], T=T)) == (None,
                                                                                          ["no_step_in_window"])
    assert D.window_of(dict(rows=None, problems=["dn_form"], T=T)) == (None, ["dn_form"])


# ============================================================================= sec. 3, 8.1: times

def test_t_and_c_by_hand_inside_between_and_below_the_table():
    assert D.t_of(B1) == (1.096, False)
    t, ex = D.t_of(6 * U)  # between 1/2x and 1x, linear in B: 0.561 + (2/4) (1.096 - 0.561)
    assert close(t, 0.8285) and not ex
    t, ex = D.t_of(24 * U)  # between 2x and 4x: 2.159 + (8/16) (4.274 - 2.159)
    assert close(t, 3.2165) and not ex
    t, ex = D.t_of(U)  # below 1/4x: the line through 1/4x and 1/2x in (ln B, ln t): 0.297^2 / 0.561
    assert close(t, 0.297 ** 2 / 0.561) and ex and abs(t - 0.157) < 0.001
    t, ex = D.t_of(3 * U // 2)  # 98,304 tokens
    assert close(t, 0.297 * (0.75 ** _math.log2(0.561 / 0.297))) and ex
    for B in (33 * U, 0, -U, 2.0 * U, None):
        with pytest.raises(ValueError):
            D.t_of(B)
    assert D.c_of(131072) == 57.916 and close(D.c_of(6 * U), 57.916 + (6 - 2) / 6 * (58.060 - 57.916))
    assert close(D.c_of(16 * U), 58.060 + 8 / 24 * (57.702 - 58.060))
    for B in (U, 33 * U):
        with pytest.raises(ValueError):
            D.c_of(B)


def test_the_probes_at_read_exactly_k_i_and_their_b_is_the_step_befores(monkeypatch):
    """Probe k before the first step with read >= k I (read before the update) and < T; B_probe the B of the step
    before (H12 (b)); c of a table with large differences (sec. 15)."""
    monkeypatch.setattr(D, "C_TABLE", BIG_C)
    # 250 steps of 8 x 65,536: step 250 reads exactly I; it takes 16 x 65,536; then steps of 2 x 65,536 across 2 I
    seq = [(8, 250), (16, 1), (2, 993), (32, 40)]
    dn, first = [], 0
    for b, n in seq:
        dn.append(dict(B=b * U, first_step=first, last_step=first + n - 1, n_steps=n))
        first += n
    T = sum(b * n for b, n in seq) * U
    rows, _ = D.rows_from_dn(dn, first, T)
    assert rows[250]["read"] == I_PROBE
    got = D.probe_points(rows, T)
    want_steps = probes_by_rule([r["read"] for r in rows], T)
    assert [s for s, _ in got] == want_steps and want_steps[0] == 250
    assert got[0] == (250, 8 * U)  # the step before: 8 x 65,536, not 16 x 65,536
    x = dict(rows=rows, problems=[], marks=[], files={}, T=T, n_probes_ledger=len(want_steps))
    t = D.run_time("adapt_up", x)
    want, train, cost, steps = t_run_hand(dn, T, c_table=BIG_C)
    assert close(t["T_run_s"], want) and close(t["train_s"], train) and close(t["probe_s"], cost)
    assert close(t["probe_share"], cost / want) and t["n_probes_rule"] == len(steps) and t["marks"] == []
    assert close(cost, sum(c_hand(rows[i - 1]["B_actual"], BIG_C) for i in want_steps))
    assert close(c_hand(8 * U, BIG_C), 20.0) and close(c_hand(2 * U, BIG_C), 10.0)
    # simple has no probe
    t = D.run_time("simple", dict(x, n_probes_ledger=0))
    assert close(t["T_run_s"], train) and t["probe_s"] == 0 and t["n_probes_rule"] == 0


def test_t_run_with_the_last_step_below_a_quarter_marked_and_its_seconds(monkeypatch):
    monkeypatch.setattr(D, "C_TABLE", BIG_C)
    T = 2000 * U + 3 * I_PROBE // 1 + U  # ends with one step of 65,536 tokens
    n32 = (T - U) // (32 * U)
    rest = T - n32 * 32 * U
    assert rest == U + (T - U) % (32 * U)
    dn = [dict(B=32 * U, first_step=0, last_step=n32 - 1, n_steps=n32)]
    if rest > U:
        dn.append(dict(B=rest - U, first_step=n32, last_step=n32, n_steps=1))
    dn.append(dict(B=U, first_step=dn[-1]["last_step"] + 1, last_step=dn[-1]["last_step"] + 1, n_steps=1))
    steps = dn[-1]["last_step"] + 1
    rows, bad = D.rows_from_dn(dn, steps, T)
    assert bad == []
    x = dict(rows=rows, problems=[], marks=["input2b_steps_differ"], files={}, T=T, n_probes_ledger=99)
    t = D.run_time("adapt_s1", x)
    want, train, cost, _ = t_run_hand(dn, T, c_table=BIG_C)
    assert close(t["T_run_s"], want) and close(t["extrapolated_step_s"], 0.297 ** 2 / 0.561)
    assert t["marks"] == ["input2b_steps_differ", "extrapolated_last_step", "n_probes_differ"]
    # a step below 1/4x that is not the last, and B above 4x: a record that cannot be timed
    bad_rows = [dict(step=0, read=0, B_actual=U), dict(step=1, read=U, B_actual=2 * U)]
    t = D.run_time("adapt_up", dict(x, rows=bad_rows, T=3 * U))
    assert t["outcome"] == D.NOT_REC and "B_outside_table" in t["marks"] and t["T_run_s"] is None
    t = D.run_time("adapt_up", dict(x, rows=[dict(step=0, read=0, B_actual=64 * U)], T=64 * U))
    assert t["outcome"] == D.NOT_REC
    t = D.run_time("adapt_up", dict(x, rows=None, problems=["dn_tokens_not_T"]))
    assert t["outcome"] == D.NOT_REC and t["reason"] == "ledgerのdnが合わない：dn_tokens_not_T"


def test_the_probe_steps_are_checked_against_cbs_events(tmp_path):
    dn = [dict(B=16 * U, first_step=0, last_step=299, n_steps=300)]
    T = 300 * 16 * U
    rows, _ = D.rows_from_dn(dn, 300, T)
    steps = probes_by_rule([r["read"] for r in rows], T)
    ev = tmp_path / "cbs_events.jsonl"
    x = dict(rows=rows, problems=[], marks=[], files={"cbs_events.jsonl": ev}, T=T, n_probes_ledger=len(steps))
    ev.write_text("".join(json.dumps(dict(kind="probe_step", step=s, seconds=1.0)) + "\n" for s in steps)
                  + json.dumps(dict(kind="eval", step=3)) + "\n")
    assert D.run_time("rep_up", x)["marks"] == []
    ev.write_text("".join(json.dumps(dict(kind="probe_step", step=s + 1)) + "\n" for s in steps))
    assert D.run_time("rep_up", x)["marks"] == ["probe_steps_differ"]
    ev.write_text("{not json\n")
    assert D.run_time("rep_up", x)["marks"] == ["cbs_events_unreadable"]


def test_t_fix_and_the_fastest_point_in_ln_with_an_undetermined_draw():
    """41 draws, one with a nan in the 1/2x column: 1 x 40 is not above 41, so there is an interval."""
    rng = np.random.default_rng(1)
    k1 = 12400 * np.exp(rng.normal(0, 0.03, 41))
    k2 = 6250 * np.exp(rng.normal(0, 0.03, 41))
    k2[1] = np.nan
    lnk = np.stack([np.log(k1), np.log(k2), np.full(41, np.nan)], axis=1)
    ctx = dict(batches=[131072, 262144, 524288], cls={131072: "curve", 262144: "curve", 524288: "missing"})
    res = dict(fixed={"fixed_mu0929_B131072": dict(ln_kstar=_math.log(12400)),
                      "fixed_mu0929_B262144": dict(ln_kstar=_math.log(6250)),
                      "fixed_mu0929_B524288": dict(ln_kstar=None)})
    fixed, fast = D.fixed_times(res, "0929", ctx, lnk)
    a, b = fixed["fixed_mu0929_B131072"], fixed["fixed_mu0929_B262144"]
    assert close(a["T_fix_s"], 12400 * 0.297) and close(b["T_fix_s"], 6250 * 0.561)
    assert close(a["ln_T_fix"], _math.log(12400 * 0.297)) and a["K_star"] == pytest.approx(12400, rel=1e-14)
    ln_a = np.log(k1 * 0.297)
    assert close(a["interval"]["ln_lo"], float(np.percentile(ln_a, 2.5)))
    assert close(a["interval"]["lo_s"], _math.exp(float(np.percentile(ln_a, 2.5))))
    assert close(a["interval"]["hi_s"], _math.exp(float(np.percentile(ln_a, 97.5))))
    assert b["interval"]["n_undetermined"] == 1
    m = fixed["fixed_mu0929_B524288"]  # reading 12: the outcome and the class
    assert m["outcome"] == "計算できない（K*が点の値で出ない）" and m["class"] == "missing" and m["reason"] == "欠けた点"
    assert m["T_fix_s"] is None and m["interval"] is None
    # 12,400 x 0.297 = 3,682.8 s and 6,250 x 0.561 = 3,506.25 s: the fastest point is 1/2x
    assert fast["batch_point"] == 262144 and close(fast["T_s"], 6250 * 0.561)
    mins = np.minimum(k1 * 0.297, k2 * 0.561)
    assert fast["interval"]["n_undetermined"] == 1
    v = np.log(mins[~np.isnan(mins)])
    assert close(fast["interval"]["ln_lo"], float(np.percentile(v, 2.5)))
    assert close(fast["interval"]["hi_s"], _math.exp(float(np.percentile(v, 97.5))))
    _, none = D.fixed_times(dict(fixed={"fixed_mu0929_B131072": dict(ln_kstar=None)}), "0929",
                            dict(batches=[131072], cls={131072: "data"}), lnk[:, :1])
    assert none["outcome"] == "計算できない（曲線の点がない）"


def test_t_fix_takes_the_column_of_the_batchs_place_when_the_quarter_is_not_a_curve_point():
    """Reading 1: the column of fixed_lnk_<level> is the batch's place among the level's batches (2a's ctx["batches"]),
    not among the curve points; 2a leaves the columns of the others nan (fixed_draws)."""
    rng = np.random.default_rng(3)
    k2 = 6250 * np.exp(rng.normal(0, 0.03, 41))
    k4 = 3300 * np.exp(rng.normal(0, 0.03, 41))
    lnk = np.stack([np.full(41, np.nan), np.log(k2), np.log(k4)], axis=1)
    ctx = dict(batches=[131072, 262144, 524288], cls={131072: "data", 262144: "curve", 524288: "curve"})
    res = dict(fixed={"fixed_mu0929_B131072": dict(ln_kstar=None),
                      "fixed_mu0929_B262144": dict(ln_kstar=_math.log(6250)),
                      "fixed_mu0929_B524288": dict(ln_kstar=_math.log(3300))})
    fixed, fast = D.fixed_times(res, "0929", ctx, lnk)
    q = fixed["fixed_mu0929_B131072"]
    assert q["outcome"] == "計算できない（K*が点の値で出ない）" and q["reason"] == "データの理由" and q["interval"] is None
    for j, b, k in ((1, 262144, 6250), (2, 524288, 3300)):
        f = fixed[f"fixed_mu0929_B{b}"]
        assert_ln_interval(f["interval"], lnk[:, j] + _math.log(T_TABLE[b]))
        assert f["interval"]["n_undetermined"] == 0 and close(f["T_fix_s"], k * T_TABLE[b])
    # 6,250 x 0.561 = 3,506.25 s and 3,300 x 1.096 = 3,616.8 s: the fastest point is 1/2x
    assert fast["batch_point"] == 262144 and close(fast["T_s"], 6250 * 0.561)
    assert_ln_interval(fast["interval"], np.minimum(lnk[:, 1] + _math.log(0.561), lnk[:, 2] + _math.log(1.096)))


def test_the_time_to_reach_interpolates_ln_t_run_in_t_order_without_epsilon():
    """xs are 2a's (T ascending); the runs' pts are in job order, not T order (G3), so ys_time must be put in T
    order; the draws give J.steps_at at each ln T* draw, nothing added."""
    pts = [dict(run_id="r2", T=3_000_000_000), dict(run_id="r1", T=T1), dict(run_id="r3", T=4_000_000_000)]
    times = {"r1": dict(T_run_s=5000.0, probe_s=600.0), "r2": dict(T_run_s=8000.0, probe_s=700.0),
             "r3": dict(T_run_s=9000.0, probe_s=800.0)}
    xs = [_math.log(T1), _math.log(3e9), _math.log(4e9)]
    row = dict(case="a", unit="adapt_up_mu0929", role="adapt_up", pts=pts, xs=xs, ln_T_star=_math.log(2.5e9),
               extrapolated=False)
    lnT = np.log(np.concatenate([[2.0e9, 2.5e9, 3.5e9, np.nan, 2.2e9],
                                 2.5e9 * np.exp(np.random.default_rng(4).normal(0, 0.1, 36))]))
    t = D.config_time(row, "main", lnT, times)
    f = (_math.log(2.5e9) - xs[0]) / (xs[1] - xs[0])
    want = _math.log(5000.0) + f * (_math.log(8000.0) - _math.log(5000.0))
    assert close(t["ln_T_time"], want) and close(t["T_time_s"], _math.exp(want))
    by_hand = []
    for x in lnT:
        if x != x:
            continue
        j = 0 if x <= xs[1] else 1
        ys = [_math.log(5000.0), _math.log(8000.0), _math.log(9000.0)]
        by_hand.append(ys[j] + (x - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]))
    assert t["interval"]["n_undetermined"] == 1
    assert close(t["interval"]["ln_lo"], float(np.percentile(by_hand, 2.5)))
    assert close(t["interval"]["ln_hi"], float(np.percentile(by_hand, 97.5)))
    assert close(t["interval"]["hi_s"], _math.exp(float(np.percentile(by_hand, 97.5))))
    cost = _math.log(600.0) + f * (_math.log(700.0) - _math.log(600.0))
    assert close(t["cost_s"], _math.exp(cost)) and close(t["cost_share"], _math.exp(cost) / _math.exp(want))
    assert t["draws"] == "main" and t["marks"] == [] and t["outcome"] == "出た"
    # simple: the cost is 0, no ln taken
    t = D.config_time(dict(row, role="simple"), "0013", lnT, times)
    assert t["cost_s"] == 0.0 and t["cost_share"] == 0.0 and t["marks"] == ["0.0013だけ（σ̂なし）"]
    # reading 14: a run of a role with a probe whose sum of c is 0 (no probe), used in the interpolation or not:
    # no cost (no ln 0), marked; the time to reach is still there
    for r in ("r1", "r3"):
        t = D.config_time(row, "main", lnT, dict(times, **{r: dict(times[r], probe_s=0.0)}))
        assert t["cost_s"] is None and t["cost_share"] is None and t["marks"] == ["run_without_probe"]
        assert t["cost_reason"].startswith("計算できない") and close(t["T_time_s"], _math.exp(want))
    # reading 17: a run without T_run: no value, but case, draws and extrapolated
    t = D.config_time(dict(row, extrapolated=True), "0013", lnT, dict(times, r3=dict(T_run_s=None, probe_s=None)))
    assert t["outcome"] == "計算できない（T_runが出ないrunがある）" and "r3" in t["reason"]
    assert (t["case"], t["draws"], t["extrapolated"]) == ("a", "0013", True)
    assert all(t[k] is None for k in ("ln_T_time", "T_time_s", "interval", "cost_s", "cost_share"))
    t = D.config_time(dict(row, case="b", why=None), None, None, times)
    assert t["outcome"] == "計算できない（2aで場合(b)）"


def test_naganuma_n_in_ln_with_the_quarter_column_and_without_a_quarter_point():
    ctx = dict(batches=[524288, 131072], cls={524288: "curve", 131072: "curve"})
    rng = np.random.default_rng(6)
    k4 = 12400 * np.exp(rng.normal(0, 0.03, 41))
    k4[2] = np.nan
    lnk = np.stack([np.log(3300 * np.exp(rng.normal(0, 0.03, 41))), np.log(k4)], axis=1)
    res = dict(fixed={"fixed_mu0929_B131072": dict(ln_kstar=_math.log(12400))}, _draws={"fixed_lnk_0929": lnk})
    row = dict(case="a", level="0929", ln_steps_star=_math.log(4000))
    s = 4000 * np.exp(rng.normal(0, 0.02, 41))
    lnS = np.log(s)
    n = D.naganuma(row, "main", lnS, ctx, res)
    assert close(n["N"], 4000 / 12400) and close(n["one_minus_N"], 1 - 4000 / 12400)
    ok = ~np.isnan(k4)
    v = np.log(s[ok]) - np.log(k4[ok])
    assert n["interval"]["n_undetermined"] == 1
    assert close(n["interval"]["lo"], _math.exp(float(np.percentile(v, 2.5))))
    assert close(n["interval"]["hi"], _math.exp(float(np.percentile(v, 97.5))))
    ctx2 = dict(ctx, cls={524288: "curve", 131072: "data"})
    assert D.naganuma(row, "main", lnS, ctx2, res)["outcome"] == "計算できない（1/4×のK*が点の値で出ない）"
    assert D.naganuma(dict(row, case="c", why="判定に要るrunが欠けた（境目の2の(c)）"), None, None, ctx, res)[
        "outcome"] == "計算できない（2aで場合(c)、判定に要るrunが欠けた（境目の2の(c)））"


# ============================================================================= sec. 6: q

def const_rows(B, T=T1):
    return [dict(step=i, read=i * B, B_actual=B) for i in range(T // B)]


def q_inputs(Bs=None, status=None, tokens=None, draws=None, missing=(), diverged=(), last=None, json_ok=True,
             npz_ok=True, bad_rows=()):
    """Made-up inputs of q_part: counted first-budget runs of constant B (W = B), b* points and draws."""
    Bs = {**{(r, lv): 8 * U for r in ("adapt_up", "adapt_s1") for lv in L.LEVEL_ORDER}, **(Bs or {})}
    runs, info = [], {}
    for (role, lv), B in Bs.items():
        label = f"{role}_mu{lv}_T{T1}"
        rid = f"{L.GROUP}_{label}_j1"
        if (role, lv) in missing:
            if (role, lv) in diverged:
                runs.append(dict(label=label, run_id=rid, counted=False, why=J.DIVERGED))
            continue
        runs.append(dict(label=label, run_id=rid, counted=True, why=None))
        rows = None if (role, lv) in bad_rows else const_rows(B)
        info[rid] = dict(rows=rows, problems=["dn_tokens_not_T"] if rows is None else [], T=T1)
    status = dict({lv: "ok" for lv in L.LEVEL_ORDER}, **(status or {}))
    tokens = dict({lv: float(B1) for lv in L.LEVEL_ORDER}, **(tokens or {}))
    bstar = dict(json_ok=json_ok, npz_ok=npz_ok, json_reason=None if json_ok else "json bad",
                 npz_reason=None if npz_ok else "npz bad",
                 rho={lv: dict(point_bstar=[status[lv], status["0950"]]) for lv in L.MAIN_LEVELS},
                 levels={lv: dict(tokens=tokens[lv] if status[lv] in D.OK_STATUS else None) for lv in L.LEVEL_ORDER},
                 draws=draws)
    return dict(runs=runs, last_lines=last or {}), info, bstar


def const_draws(rho, n=10_000):
    """b* draws with b*(0950) = 2^19 and b*(l) = rho 2^19 (exact: a power of 2)."""
    out = {"0950": np.full(n, float(B1))}
    for lv in L.MAIN_LEVELS:
        out[lv] = np.asarray(rho[lv] if isinstance(rho[lv], np.ndarray) else np.full(n, rho[lv])) * float(B1)
    return out


def rho_for(target, w_ratio):
    """A float rho with w_ratio / rho exactly target (searched by ulps)."""
    r = w_ratio / target
    for _ in range(8):
        if w_ratio / r == target:
            return r
        r = np.nextafter(r, 0.0 if w_ratio / r < target else _math.inf)
    raise AssertionError(target)


def test_q_band_ends_exactly_count_inside():
    """H8: 1/f <= lower end and upper end <= f is support; the ends are inside."""
    lo_rho = rho_for(1 / F["0929"], 1.0)  # R = 1 / f exactly
    hi_rho = rho_for(F["0975"], 2.0)  # W ratio 2 (16 vs 8 x 65,536), R = f exactly
    draws = const_draws({"0929": lo_rho, "0975": hi_rho})
    res, info, bstar = q_inputs(Bs={("adapt_up", "0975"): 16 * U, ("adapt_s1", "0975"): 16 * U},
                                tokens={"0929": lo_rho * B1, "0975": hi_rho * B1}, draws=draws)
    q, conc = D.q_part(res, info, bstar)
    a, b = q["0929_muonh_up"], q["0975_muonh_up"]
    assert a["interval"]["lo"] == a["interval"]["hi"] == 1 / F["0929"] and a["word"] == "支持"
    assert b["W_ratio"] == 2.0 and b["interval"]["lo"] == b["interval"]["hi"] == F["0975"] and b["word"] == "支持"
    assert q["0929_s1_d0"]["word"] == "帯の中" and q["0975_s1_d0"]["word"] == "帯の中"
    assert conc["text"] == "副（推定量の価値）は支持された" and conc["counts"]["支持"] == 2
    assert a["R_point"] == 1 / F["0929"] and a["outcome"] == "出た" and a["w_spread_interval"] is None
    assert a["W"] == 8 * U and a["W_base"] == 8 * U and a["W_float"] == 8.0 * U


def test_q_words_negate_undecided_and_s1s_words():
    n = 10_000
    rng = np.random.default_rng(3)
    wide = np.exp(rng.normal(0.0, 0.5, size=n))  # R across a band end
    draws = const_draws({"0929": 0.5, "0975": wide})  # 0929: R = 2 > f: negate
    res, info, bstar = q_inputs(draws=draws, tokens={"0929": 0.5 * B1})
    q, conc = D.q_part(res, info, bstar)
    assert q["0929_muonh_up"]["word"] == "否定" and q["0929_s1_d0"]["word"] == "帯の外"
    assert q["0975_muonh_up"]["word"] == "決まらない" and q["0975_s1_d0"]["word"] == "帯の端をまたぐ"
    assert conc["text"] is None and conc["counts"]["否定"] == 1 and conc["counts"]["決まらない"] == 1
    draws = const_draws({"0929": 4.0, "0975": 1.0})  # R = 1/4 < 1/f: negate on the other side
    q, _ = D.q_part(*q_inputs(draws=draws, tokens={"0929": 4.0 * B1}))
    assert q["0929_muonh_up"]["word"] == "否定" and q["0929_s1_d0"]["word"] == "帯の外"
    assert q["0975_muonh_up"]["word"] == "支持"


def test_q_with_exactly_250_undetermined_and_251_and_rho_0_and_infinity():
    n = 10_000
    for und, has in ((250, True), (251, False)):
        r = np.ones(n)
        r[:und] = np.nan  # 0/0 gives nan: b*(l) = b*(0950) = 0
        b0 = np.full(n, float(B1))
        b0[:und] = 0.0
        bl = r * float(B1)
        bl[:und] = 0.0
        q, _ = D.q_part(*q_inputs(draws={"0950": b0, "0929": bl, "0975": np.full(n, float(B1))}))
        iv = q["0929_muonh_up"]["interval"]
        assert iv["n_undetermined"] == und and (iv["lo"] is not None) == has
        assert q["0929_muonh_up"]["word"] == ("支持" if has else "決まらない（未定が2.5%を超えた）")
        assert q["0929_s1_d0"]["word"] == ("帯の中" if has else "区間なし")
    # rho = 0 gives R = +inf, rho = +inf gives R = 0 (BS.ratio); quantile_ext's 0 and +inf ends
    bl = np.full(n, float(B1))
    bl[:300] = np.inf  # rho +inf: R 0
    bl[-300:] = 0.0  # rho 0: R +inf
    q, _ = D.q_part(*q_inputs(draws={"0950": np.full(n, float(B1)), "0929": bl, "0975": np.full(n, float(B1))}))
    iv = q["0929_muonh_up"]["interval"]
    assert iv["lo"] == 0.0 and iv["hi"] == _math.inf and iv["n_undetermined"] == 0
    assert q["0929_muonh_up"]["word"] == "決まらない"
    # 250 zeros: quantile_ext gives 0 (its lower neighbour is 0), numpy's percentile would give 0.975 (not J.interval)
    bl = np.full(n, float(B1))
    bl[:250] = np.inf
    q, _ = D.q_part(*q_inputs(draws={"0950": np.full(n, float(B1)), "0929": bl, "0975": np.full(n, float(B1))}))
    assert q["0929_muonh_up"]["interval"]["lo"] == 0.0 and q["0929_muonh_up"]["word"] == "決まらない"


def test_q_interval_guard_at_39_undetermined_and_an_upper_neighbour_of_infinity():
    """9,961 values: the 97.5% position is 9,711 exactly, its upper neighbour +inf; 11-3d's quantile_ext gives nan
    (0 x inf); the end is the order statistic there and marked."""
    n = 10_000
    rng = np.random.default_rng(11)
    v = np.sort(rng.uniform(0.9, 1.1, size=9712))
    vals = np.concatenate([v, np.full(249, np.inf), np.full(39, np.nan)])
    rng.shuffle(vals)
    with np.errstate(invalid="ignore"):
        iv = BS.interval(vals)
    assert iv["status"] == "ok" and _math.isnan(iv["hi"]) and not _math.isnan(iv["lo"])  # the trap, as 11-3d has it
    got, marks = D.q_interval(vals)
    assert got["hi"] == float(v[9711]) and marks == ["quantile_ext_guard_hi"] and got["n_undetermined"] == 39
    assert got["lo"] == iv["lo"]
    # through q: R = 1 / rho with rho = 1 / vals
    with np.errstate(divide="ignore"):
        bl = float(B1) / vals
    q, _ = D.q_part(*q_inputs(draws={"0950": np.full(n, float(B1)), "0929": bl, "0975": np.full(n, float(B1))}))
    assert q["0929_muonh_up"]["interval"]["hi"] == float(v[9711])
    assert "quantile_ext_guard_hi" in q["0929_muonh_up"]["marks"]
    # the reference row (R = 1 / rho) has the same guard
    assert q["0929_reference"]["interval"]["hi"] == float(v[9711])
    assert q["0929_reference"]["marks"] == ["quantile_ext_guard_hi"]
    lo_vals = np.concatenate([np.zeros(0), np.full(250, 0.5), np.full(9711, np.inf), np.full(39, np.nan)])
    got, marks = D.q_interval(lo_vals)
    assert got["lo"] == 0.5 and marks == ["quantile_ext_guard_lo"] and got["hi"] == _math.inf


def test_rho_draws_pair_the_same_numbers_and_the_reference_row():
    n = 10_000
    rng = np.random.default_rng(5)
    b0 = float(B1) * np.exp(rng.normal(0, 0.1, n))
    bl = 600000.0 * np.exp(rng.normal(0, 0.1, n))
    res, info, bstar = q_inputs(Bs={("adapt_up", "0929"): 10 * U}, draws={"0950": b0, "0929": bl, "0975": b0.copy()},
                                tokens={"0929": 600000.0})
    q, _ = D.q_part(res, info, bstar)
    R = (10 / 8) / (bl / b0)
    assert q["0929_muonh_up"]["interval"]["lo"] == float(np.percentile(R, 2.5))
    assert q["0929_muonh_up"]["interval"]["hi"] == float(np.percentile(R, 97.5))
    assert close(q["0929_muonh_up"]["R_point"], 1.25 / (600000.0 / B1))
    ref = q["0929_reference"]
    assert close(ref["R_point"], B1 / 600000.0) and ref["word"] is None and ref["outcome"] == "出た"
    assert ref["interval"]["lo"] == float(np.percentile(1 / (bl / b0), 2.5))
    # the ratio of the ends is that of rho's (statement 2)
    assert close(q["0929_muonh_up"]["interval"]["hi"] / q["0929_muonh_up"]["interval"]["lo"],
                 ref["interval"]["hi"] / ref["interval"]["lo"], 1e-9)


def test_q_with_b_star_at_a_bound_or_undetermined():
    draws = const_draws({"0929": 1.0, "0975": 1.0})
    res, info, bstar = q_inputs(draws=draws, status={"0975": "above_range", "0929": "ok_undecided_after_knee"})
    q, _ = D.q_part(res, info, bstar)
    assert q["0975_muonh_up"]["word"] == "決まらない（b*が界か未定）" and q["0975_s1_d0"]["word"] == "b*が界か未定"
    assert q["0975_muonh_up"]["R_point"] is None and q["0975_muonh_up"]["interval"]["lo"] == 1.0
    assert q["0929_muonh_up"]["word"] == "支持"  # ok_undecided_after_knee is a point value
    assert q["0975_reference"]["R_point"] is None
    assert q["0975_reference"]["marks"] == ["bstar_point_bound_or_undetermined"]
    for st in ("below_range", "undetermined", "between_coordinates"):
        q, _ = D.q_part(*q_inputs(draws=draws, status={"0950": st}))
        assert q["0929_muonh_up"]["word"] == "決まらない（b*が界か未定）" and q["0929_s1_d0"]["word"] == "b*が界か未定"


def test_boundary_6_no_run_divergence_the_reasons_and_both_missing():
    draws = const_draws({"0929": 1.0, "0975": 1.0})
    last = {"adapt_up_mu0975": dict(line=3, kind="deferred", time_utc="2026-11-29 12:00:00 UTC", detail=["su"],
                                    reason=J.SU)}
    res, info, bstar = q_inputs(draws=draws, missing=[("adapt_up", "0929"), ("adapt_up", "0975"),
                                                      ("adapt_s1", "0950")], diverged=[("adapt_s1", "0950")],
                                last=last)
    q, conc = D.q_part(res, info, bstar)
    a = q["0929_muonh_up"]
    assert a["outcome"] == "行えなかった" and a["reason"] == "期限" and a["word"] is None
    # reading 20: no W, ratio, R or interval
    assert all(a[k] is None for k in ("W_float", "W_base_float", "W_ratio", "R_point", "interval"))
    assert [(r["unit"], r["reason"], r["kind"]) for r in a["reasons"]] == [("adapt_up_mu0929", "期限", None)]
    b = q["0975_muonh_up"]
    assert b["reason"] == "SUの上限" and b["reasons"][0]["line"] == 3
    s = q["0929_s1_d0"]  # the base level's run diverged
    assert s["outcome"] == "行えなかった" and s["reason"] == "発散"
    assert [(r["unit"], r["reason"]) for r in s["reasons"]] == [("adapt_s1_mu0950", "発散")]
    # both missing: one reason by J.combined (発散 before 期限), each unit's listed
    res, info, bstar = q_inputs(draws=draws, missing=[("adapt_up", "0929"), ("adapt_up", "0950")],
                                diverged=[("adapt_up", "0950")])
    q, conc = D.q_part(res, info, bstar)
    a = q["0929_muonh_up"]
    assert a["reason"] == "発散" and [(r["unit"], r["reason"]) for r in a["reasons"]] == [
        ("adapt_up_mu0929", "期限"), ("adapt_up_mu0950", "発散")]
    assert q["0975_muonh_up"]["outcome"] == "行えなかった" and q["0975_muonh_up"]["reason"] == "発散"
    assert conc["counts"]["行えなかった"] == 2 and conc["text"] is None


def test_q_order_boundary_6_then_the_record_then_b_stars_inputs():
    """Sec. 6's order: 行えなかった before 計算できない (record) before 計算できない (b*)."""
    res, info, bstar = q_inputs(draws=None, json_ok=False, npz_ok=False, missing=[("adapt_up", "0929")],
                                bad_rows=[("adapt_up", "0975"), ("adapt_s1", "0950")])
    q, conc = D.q_part(res, info, bstar)
    assert q["0929_muonh_up"]["outcome"] == "行えなかった"
    assert q["0975_muonh_up"]["outcome"] == "計算できない（記録の不整合）"
    assert q["0975_muonh_up"]["marks"] == [f"{L.GROUP}_adapt_up_mu0975_T{T1}_j1: dn_tokens_not_T"]
    assert q["0929_s1_d0"]["outcome"] == q["0975_s1_d0"]["outcome"] == "計算できない（記録の不整合）"
    assert q["0929_reference"]["outcome"] == "計算できない（b*の入力の照らしに外れた）"
    assert conc["counts"]["行えなかった"] == 1 and conc["counts"]["計算できない（記録の不整合）"] == 1
    res, info, bstar = q_inputs(draws=None, json_ok=False)
    q, conc = D.q_part(res, info, bstar)
    assert q["0929_muonh_up"]["outcome"] == "計算できない（b*の入力の照らしに外れた）"
    assert q["0929_muonh_up"]["reason"] == "json bad" and q["0929_muonh_up"]["R_point"] is None
    assert q["0929_muonh_up"]["W_ratio"] == 1.0 and conc["counts"]["計算できない（b*の入力の照らしに外れた）"] == 2
    # the npz alone: the point values are there, the interval and word are not
    res, info, bstar = q_inputs(draws=None, npz_ok=False, tokens={"0929": 600000.0})
    q, _ = D.q_part(res, info, bstar)
    a = q["0929_muonh_up"]
    assert a["outcome"] == "計算できない（b*の入力の照らしに外れた）" and a["reason"] == "npz bad"
    assert close(a["R_point"], B1 / 600000.0) and a["interval"] is None and a["word"] is None
    assert close(q["0929_reference"]["R_point"], B1 / 600000.0) and q["0929_reference"]["interval"] is None
    # a run without a step in the window (reading 2)
    res, info, bstar = q_inputs(draws=const_draws({"0929": 1.0, "0975": 1.0}))
    info[f"{L.GROUP}_adapt_up_mu0950_T{T1}_j1"]["rows"] = [dict(step=0, read=0, B_actual=T1)]
    q, _ = D.q_part(res, info, bstar)
    assert q["0929_muonh_up"]["outcome"] == "計算できない（記録の不整合）"
    assert q["0929_muonh_up"]["marks"] == [f"{L.GROUP}_adapt_up_mu0950_T{T1}_j1: no_step_in_window"]


# ============================================================================= the whole describe on the base case

def test_describe_on_the_made_up_copy_writes_q1s_files_and_values(case, capsys):
    out, files, lines = describe(case)
    assert out == case.snap / "out2b" and left2b(case.snap) == ["out2b"]
    names = ["describe.json", "table_t4.md", "table_t4.csv", "q.csv", "time_runs.csv", "dn_intervals.csv", "f5.csv",
             "f4_0950.csv", "f4_0929.csv", "f4_0975.csv"]  # Q2: dn_intervals.csv and f5.csv
    assert [n for n, _ in files] == names and sorted(p.name for p in out.iterdir()) == sorted(names)
    for n, data in files:
        assert (out / n).read_bytes() == data
    d = record(case)
    assert d["schema"] == "track3_muonh_s3_describe describe v1" and d["scope"] == "Q1+Q2"  # Q2's reading 36
    assert [(x["section"], x["reason"][:2]) for x in d["not_implemented"]] == [
        ("12", "Q3"), ("6", "Q3"), ("8.4", "Q3"), ("8.3", "Q3")]
    assert d["judge"]["kind"] == "out/" and d["judge"]["files"] == {x: sha(case.snap / x) for x in D.JUDGE_FILES}
    assert d["snapshot"]["manifest_sha256"] == sha(case.snap / "manifest.json")
    assert d["input2b"]["used"] is True and d["input2b"]["manifest2b_sha256"] == sha(
        case.snap / "input2b" / "manifest2b.json")
    assert d["bstar"]["json_ok"] and d["bstar"]["npz_ok"] and d["bstar"]["npz_sha256"] == sha(case.npz)
    assert d["environment"]["numpy"] == np.__version__ and d["environment"]["head"] == "e" * 40
    # sec. 14: q holds the rows' keys only; the sub-conclusion and what cannot be said are their own top-level keys
    assert list(d) == ["schema", "scope", "not_implemented", "describe_time_utc", "t_star", "environment", "snapshot",
                       "judge", "s2_plan_sha256", "bstar", "input2b", "constants", "q", "q_conclusion",
                       "q_statements", "naganuma", "time", "configs_2a", "steps", "t4_notes"] + Q2_KEYS
    assert set(d["q"]) == {"0929_muonh_up", "0929_s1_d0", "0929_reference", "0975_muonh_up", "0975_s1_d0",
                           "0975_reference"}
    assert d["q_statements"] == list(D.Q_STATEMENTS) and set(d["q_conclusion"]) == {"text", "counts"}
    assert d["bstar"]["json_versions"] == BSTAR_VERSIONS and d["bstar"]["npz_numpy_version"] == "2.5.3"
    for key in ("0929_muonh_up", "0975_s1_d0"):
        assert set(d["q"][key]) >= {"outcome", "word", "reason", "W_float", "W_base_float", "W_ratio", "R_point",
                                    "interval", "marks", "w_spread_interval"}
    # q by hand: the first-budget runs have the same steps at each level, so W ratio 1 and R = 1 / rho
    R = 1 / (case.draws["0929"] / case.draws["0950"])
    q = d["q"]["0929_muonh_up"]
    assert q["W_ratio"] == 1.0 and q["interval"]["lo"] == float(np.percentile(R, 2.5))
    assert q["interval"]["hi"] == float(np.percentile(R, 97.5)) and close(q["R_point"], 524288 / 600000)
    assert len(d["q_statements"]) == 4
    # T_run of every counted copy run by hand from its ledger's dn (sec. 8.1)
    runs = runs_by_hand(case, d)
    # T_fix and the fastest point of every level by hand from 2a's fixed_lnk_<level> (reading 1)
    fixed_by_hand(case.res, d)
    # the time to reach of one configuration by hand (two runs)
    c2a = case.res["configs"]["adapt_up_mu0929"]
    by_t = sorted(c2a["pts"], key=lambda r: r["T"])
    ys = [_math.log(d["time"]["runs"][r["run_id"]]["T_run_s"]) for r in by_t]
    xs = [_math.log(r["T"]) for r in by_t]
    x = c2a["ln_T_star"]
    want = ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    ct = d["time"]["configs"]["adapt_up_mu0929"]
    assert close(ct["ln_T_time"], want) and ct["draws"] == "main" and ct["outcome"] == "出た"
    lnT = case.res["_draws"]["lnT_adapt_up_mu0929"]
    hand = ys[0] + (lnT - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    assert close(ct["interval"]["ln_lo"], float(np.percentile(hand, 2.5)))
    # Naganuma's N by hand
    k4 = case.res["fixed"]["fixed_mu0929_B131072"]["ln_kstar"]
    assert close(d["naganuma"]["adapt_up_mu0929"]["N"], _math.exp(c2a["ln_steps_star"] - k4))
    # the fixed points
    f = d["time"]["fixed"]["fixed_mu0929_B524288"]
    assert close(f["T_fix_s"], _math.exp(case.res["fixed"]["fixed_mu0929_B524288"]["ln_kstar"]) * 1.096)
    # the console: q and the statements, Naganuma, T4, the inputs not used, not_implemented in one line, out2b
    assert lines[0].startswith("describe（spec 11-4d-2b、Q1+Q2）")
    for s in D.Q_STATEMENTS:
        assert s in lines
    assert sum(x.startswith("作っていない項目：") for x in lines) == 1
    assert f"out2b：{out}" in lines
    for n, data in files:
        assert f"  {n} sha256 {sha(out / n)}" in lines
    assert "  input2b/：全体を使った" in lines and "  b*のnpz：照らしに合った" in lines
    md = (out / "table_t4.md").read_text()
    assert "## 副のq（6節）" in md and all(s in md for s in D.Q_STATEMENTS) and all(x in md for x in D.T4_NOTES)
    assert "Q2（未実装）" not in md and "8枚の計算した時間（秒、幅）" in md and "q.csv" not in md
    qcsv = (out / "q.csv").read_text().splitlines()
    assert qcsv[0] == ",".join(D.Q_COLUMNS) and len(qcsv) == 7 and not any("言えない" in x for x in qcsv)
    trc = (out / "time_runs.csv").read_text().splitlines()
    assert trc[0] == ",".join(D.RUN_COLUMNS) and len(trc) == 1 + len(runs)


def test_f4s_data_by_level(case):
    describe(case)
    rows = list(_csv.DictReader(open(case.snap / "out2b" / "f4_0929.csv")))
    kinds = [r["kind"] for r in rows]
    for k in ("anvil_point", "anvil_fieller", "anvil_curve", "bridges2_point", "bridges2_curve", "P", "note"):
        assert k in kinds
    pts = [r for r in rows if r["kind"] == "anvil_point"]
    assert [int(r["batch"]) for r in pts] == sorted(TJ.KSTAR["0929"])
    for r in pts:
        k = _math.exp(case.res["fixed"][r["label"]]["ln_kstar"])
        assert close(float(r["y_steps"]), k) and close(float(r["x_tokens"]), int(r["batch"]) * k)
    fl = [r for r in rows if r["kind"] == "anvil_fieller"]
    for r in fl:  # slope 1 in (ln tokens, ln steps)
        assert close(_math.log(float(r["x_hi"])) - _math.log(float(r["x_lo"])),
                     _math.log(float(r["y_hi"])) - _math.log(float(r["y_lo"])), 1e-9)
    p = [r for r in rows if r["kind"] == "P"]
    assert [r["label"] for r in p] == ["adapt_up_mu0929", "adapt_s1_mu0929", "simple_mu0929"]
    lnT = case.res["_draws"]["lnT_adapt_up_mu0929"]
    assert close(float(p[0]["x_lo"]), _math.exp(float(np.percentile(lnT, 2.5)))) and p[0]["marker"] == "main"
    b2 = [r for r in rows if r["kind"] == "bridges2_point"]
    assert [int(r["batch"]) for r in b2] == [65536] + sorted(TJ.KSTAR["0929"])  # 8x is a lower bound: left out
    notes = [r["note"] for r in rows if r["kind"] == "note"]
    assert notes == ["十字は周辺の区間で、2つは一緒に動く", "DはAnvilの曲線と比べた（R2の6）"]
    base_notes = [r["note"] for r in _csv.DictReader(open(case.snap / "out2b" / "f4_0950.csv"))
                  if r["kind"] == "note"]
    assert base_notes[-1] == "基準の水準のAnvilの点は1/4×〜2×の4点（4点の節）"
    curve = [r for r in rows if r["kind"] == "anvil_curve"]
    i0, i1 = J.grid_index(131072), J.grid_index(2097152)
    assert len(curve) == (i1 - i0) // D.F4_STEP + 1  # the points are on the grid of every 1,000th number


# ============================================================================= 2a's canonical copy (secs. 4, 5)

def rewrite_judge_sha(c):
    c.judge_sha.write_text("".join(f"{sha(c.snap / x)}  {x}\n" for x in D.JUDGE_FILES))


def test_an_out_that_is_not_runs_stops_with_nothing_written(case):
    summ = json.loads((case.snap / "out" / "summary.json").read_text())
    good = (case.snap / "out" / "summary.json").read_bytes()
    summ["sigma_hat"] = summ["sigma_hat"] * (1 + 1e-15) + 1e-18
    (case.snap / "out" / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    rewrite_judge_sha(case)
    with pytest.raises(J.JudgeError, match="does not give out/summary.json"):
        describe(case)
    assert left2b(case.snap) == []
    (case.snap / "out" / "summary.json").write_bytes(good)
    with np.load(case.snap / "out" / "draws.npz") as z:
        arrays = {k: z[k] for k in z.files}
    good = (case.snap / "out" / "draws.npz").read_bytes()
    name = "fixed_lnk_0929"
    arrays[name] = arrays[name].copy()
    i = int(np.flatnonzero(~np.isnan(arrays[name]))[7])
    arrays[name].flat[i] = np.nextafter(arrays[name].flat[i], np.inf)
    np.savez(case.snap / "out" / "draws.npz", **arrays)
    rewrite_judge_sha(case)
    with pytest.raises(J.JudgeError, match="does not give out/draws.npz"):
        describe(case)
    arrays[name] = np.full(arrays[name].shape, "x")  # numpy's equal_nan cannot compare text: not the same
    np.savez(case.snap / "out" / "draws.npz", **arrays)
    rewrite_judge_sha(case)
    with pytest.raises(J.JudgeError, match="does not give out/draws.npz"):
        describe(case)
    arrays.pop(name)
    np.savez(case.snap / "out" / "draws.npz", **arrays)
    rewrite_judge_sha(case)
    with pytest.raises(J.JudgeError, match="does not give out/draws.npz"):
        describe(case)
    (case.snap / "out" / "draws.npz").write_bytes(b"not a zip")
    rewrite_judge_sha(case)
    with pytest.raises(J.JudgeError, match="out/draws.npz cannot be read"):
        describe(case)
    (case.snap / "out" / "draws.npz").write_bytes(good)
    rewrite_judge_sha(case)
    # one line of --judge-sha that is not the file's
    text = case.judge_sha.read_text().splitlines()
    text[2] = "0" * 64 + text[2][64:]
    case.judge_sha.write_text("\n".join(text) + "\n")
    with pytest.raises(J.JudgeError, match="out/draws.npz is missing or its SHA-256 is not the one recorded"):
        describe(case)
    assert left2b(case.snap) == []
    rewrite_judge_sha(case)
    describe(case)


@pytest.mark.parametrize("text, match", [
    ("".join(f"{'1' * 64}  {x.replace('out/', 'out_ref/')}\n" for x in D.JUDGE_FILES), "is not the four files"),
    (f"{'1' * 64}  out_ref/summary.json\n", "is not the four files"),  # Q2's reading 21: out_ref/'s three only
    ("".join(f"{'1' * 64}  {x}\n" for x in D.JUDGE_FILES[:3]), "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.JUDGE_FILES[:3]) + f"{'1' * 64}  out_ref/summary.json\n",
     "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.JUDGE_FILES) + f"{'1' * 64}  out/extra.json\n", "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.JUDGE_FILES[:3] + D.JUDGE_FILES[:1]), "names a path twice"),
    (f"{'1' * 64}  /abs/out/judge.json\n", "is not a path relative to the copy"),
    (f"{'1' * 64}  out/../out/judge.json\n", "is not a path relative to the copy"),
    (f"{'1' * 64} out/judge.json\n", "line 1 is not"),
    (f"{'1' * 64}  out/judge.json\r\n", "line 1 is not"),
    (f"{'1' * 64} *out/judge.json\n", "line 1 is not"),
    (f"{'A' * 64}  out/judge.json\n", "line 1 is not"),
    (f"{'1' * 64}  out/judge.json\n\n", "line 2 is not"),
    ("", "is not the four files"),
])
def test_judge_sha_forms(case, text, match):
    case.judge_sha.write_text(text)
    with pytest.raises(J.JudgeError, match=re.escape(match)):
        describe(case)
    assert left2b(case.snap) == []


def test_judge_sha_in_another_order_and_an_unreadable_record(case):
    case.judge_sha.write_text("".join(f"{sha(case.snap / x)}  {x}\n" for x in reversed(D.JUDGE_FILES)))
    describe(case)
    case.judge_sha.unlink()
    shutil.rmtree(case.snap / "out2b")
    with pytest.raises(J.JudgeError, match="--judge-sha .* cannot be read"):
        describe(case)


# ============================================================================= input2b/ (reading 3)

def test_without_input2b_q1_is_written_and_says_so(case):
    shutil.rmtree(case.snap / "input2b")
    _, _, lines = describe(case)
    d = record(case)
    assert d["input2b"] == dict(used=False, reason="input2b/がない", manifest2b_sha256=None, missing=[], runs={})
    assert d["q"]["0929_muonh_up"]["outcome"] == "出た" and all(
        t["outcome"] == "出た" for t in d["time"]["runs"].values())
    assert "  input2b/：全体を使わなかった（input2b/がない）" in lines


@pytest.mark.parametrize("scene", ["ds_store", "hidden_in_runs", "sha", "listed_missing", "manifest_sha", "early",
                                   "schema", "unreadable", "bad_time", "form", "sacct_missing", "outside"])
def test_input2b_as_a_whole_is_not_used_and_q1_goes_on(case, scene):
    snap, i2 = case.snap, case.snap / "input2b"
    rid = copy_ids(case)[0]
    if scene == "ds_store":
        (i2 / ".DS_Store").write_bytes(b"\0")
    elif scene == "hidden_in_runs":
        (i2 / "runs" / rid / ".x").write_bytes(b"x")
    elif scene == "sha":
        with open(i2 / "runs" / rid / "gpu_clock.csv", "a") as f:
            f.write("one more\n")
    elif scene == "listed_missing":
        (i2 / "runs" / rid / "gpu_clock.csv").unlink()
    elif scene == "manifest_sha":
        edit_manifest2b(snap, lambda m: m.update(snapshot_manifest_sha256="0" * 64))
    elif scene == "early":
        edit_manifest2b(snap, lambda m: m.update(copy_open_time_utc="2026-12-01 04:59:59 UTC"))
    elif scene == "schema":
        edit_manifest2b(snap, lambda m: m.update(schema="track3_muonh_s3_describe input2b v2"))
    elif scene == "unreadable":
        (i2 / "manifest2b.json").write_text("{")
    elif scene == "bad_time":
        edit_manifest2b(snap, lambda m: m.update(copy_open_time_utc="2026-12-01T06:30:00Z"))
    elif scene == "form":
        edit_manifest2b(snap, lambda m: m["files"][0].update(copy="input2b/runs/x/s3_steps.jsonl"))
    elif scene == "sacct_missing":
        (i2 / "sacct.txt").unlink()
    else:
        edit_manifest2b(snap, lambda m: m["sacct"].update(copy="input/s3_inputs.json",
                                                          sha256=sha(snap / "input" / "s3_inputs.json")))
    describe(case)
    d = record(case)
    want = {"ds_store": "manifest2b.jsonに載っていないファイルがある：['input2b/.DS_Store']",
            "hidden_in_runs": f"manifest2b.jsonに載っていないファイルがある：['input2b/runs/{rid}/.x']",
            "sha": f"載っているファイルinput2b/runs/{rid}/gpu_clock.csvがない、またはSHA-256が違う",
            "listed_missing": f"載っているファイルinput2b/runs/{rid}/gpu_clock.csvがない、またはSHA-256が違う",
            "manifest_sha": "snapshot_manifest_sha256が写しのmanifest.jsonのSHA-256と違う",
            "early": "copy-openの時刻がt*以前", "schema": "manifest2b.jsonのschemaがtrack3_muonh_s3_describe input2b v1でない",
            "unreadable": "manifest2b.jsonが読めない", "bad_time": "manifest2b.jsonのcopy_open_time_utcが読めない",
            "form": "manifest2b.jsonの形が違う",
            "sacct_missing": "載っているファイルinput2b/sacct.txtがない、またはSHA-256が違う",
            "outside": "載っているファイルinput/s3_inputs.jsonがない、またはSHA-256が違う"}[scene]
    assert d["input2b"]["used"] is False and d["input2b"]["reason"] == want
    assert all(not s["input2b_files"] for s in d["steps"].values())
    assert d["q"]["0929_muonh_up"]["outcome"] == "出た"
    assert all(t["outcome"] == "出た" for t in d["time"]["runs"].values())


def test_sacct_txt_and_manifest2b_json_count_as_listed_and_missing_files_are_absent(case):
    rid = copy_ids(case, "adapt_s1")[0]
    for name in ("s3_steps.jsonl", "cbs_events.jsonl"):
        (case.snap / "input2b" / "runs" / rid / name).unlink()

    def change(m):
        m["files"] = [f for f in m["files"] if not (f["run_id"] == rid and f["name"] != "gpu_clock.csv")]
        m["missing"] += [dict(run_id=rid, name="s3_steps.jsonl", orig=None), dict(run_id=rid, name="cbs_events.jsonl",
                                                                                  orig=None)]
    edit_manifest2b(case.snap, change)
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is True and [rid, "s3_steps.jsonl"] in d["input2b"]["missing"]
    assert d["steps"][rid]["input2b_files"] == ["gpu_clock.csv"] and d["steps"][rid]["source"] == "dn"
    other = copy_ids(case, "adapt_up")[0]
    assert d["steps"][other]["input2b_files"] == sorted(NAMES)
    assert d["time"]["runs"][rid]["outcome"] == "出た"


def test_a_run_with_a_source_that_changed_uses_none_of_its_input2b_files(case):
    rid = copy_ids(case, "adapt_up")[0]
    edit_manifest2b(case.snap, lambda m: [f.update(source_changed=True) for f in m["files"]
                                          if f["run_id"] == rid and f["name"] == "gpu_clock.csv"])
    # its cbs_events.jsonl would mark the run if it were used
    p = case.snap / "input2b" / "runs" / rid / "cbs_events.jsonl"
    p.write_text(json.dumps(dict(kind="probe_step", step=1)) + "\n")
    edit_manifest2b(case.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                          if f["run_id"] == rid and f["name"] == "cbs_events.jsonl"])
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is True and d["steps"][rid]["marks"] == ["input2b_source_changed"]
    assert d["steps"][rid]["input2b_files"] == [] and d["time"]["runs"][rid]["marks"] == ["input2b_source_changed"]
    assert d["input2b"]["runs"][rid]["marks"] == ["input2b_source_changed"]


def put_steps(c, rid, change):
    p = c.snap / "input2b" / "runs" / rid / "s3_steps.jsonl"
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    change(lines)
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    edit_manifest2b(c.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                       if f["run_id"] == rid and f["name"] == "s3_steps.jsonl"])


def test_s3_steps_that_differ_in_one_run_and_in_two(case):
    a, b = copy_ids(case, "adapt_up")[:2]
    put_steps(case, a, lambda xs: xs[5].update(read=xs[5]["read"] + 1))
    # a's cbs_events would mark it if its files were used
    p = case.snap / "input2b" / "runs" / a / "cbs_events.jsonl"
    p.write_text("{bad\n")
    edit_manifest2b(case.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                          if f["run_id"] == a and f["name"] == "cbs_events.jsonl"])
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is True and d["steps"][a]["marks"] == ["input2b_steps_differ"]
    assert d["steps"][a]["input2b_files"] == [] and d["time"]["runs"][a]["marks"] == ["input2b_steps_differ"]
    assert d["steps"][b]["input2b_files"] == sorted(NAMES)
    shutil.rmtree(case.snap / "out2b")
    put_steps(case, b, lambda xs: xs.pop())
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is False and d["input2b"]["reason"].startswith(
        "s3_steps.jsonlが2つ以上のrunでdnの列と違う（2本）")
    assert all(s["input2b_files"] == [] and s["marks"] == [] for s in d["steps"].values())
    assert d["q"]["0929_muonh_up"]["outcome"] == "出た"


def test_input2b_not_used_as_a_whole_writes_no_missing_files(case):
    """The fix's F5: when describe does not use input2b/ as a whole (two runs' s3_steps.jsonl differ from their dn),
    describe.json's input2b.missing is empty; manifest2b.json's list stays in the copy."""
    rid = copy_ids(case, "adapt_s1")[0]
    (case.snap / "input2b" / "runs" / rid / "cbs_events.jsonl").unlink()

    def change(m):
        m["files"] = [f for f in m["files"] if not (f["run_id"] == rid and f["name"] == "cbs_events.jsonl")]
        m["missing"].append(dict(run_id=rid, name="cbs_events.jsonl", orig=None))
    edit_manifest2b(case.snap, change)
    describe(case)
    assert record(case)["input2b"]["missing"] == [[rid, "cbs_events.jsonl"]]
    shutil.rmtree(case.snap / "out2b")
    a, b = copy_ids(case, "adapt_up")[:2]
    put_steps(case, a, lambda xs: xs[5].update(read=xs[5]["read"] + 1))
    put_steps(case, b, lambda xs: xs.pop())
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is False and d["input2b"]["missing"] == [] and d["input2b"]["runs"] == {}
    assert d["input2b"]["reason"] == "s3_steps.jsonlが2つ以上のrunでdnの列と違う（2本）：写しの取り違えとみる"
    assert d["input2b"]["manifest2b_sha256"] == sha(case.snap / "input2b" / "manifest2b.json")
    m = json.loads((case.snap / "input2b" / "manifest2b.json").read_text())
    assert dict(run_id=rid, name="cbs_events.jsonl", orig=None) in m["missing"]


def test_a_run_without_dn_takes_its_steps_from_input2b_or_is_a_record_that_cannot_be_used(tmp_path, few):
    def prepare(w):
        w.full()
        label = f"adapt_up_mu0929_T{T1}"
        rid = next(r for r in (json.loads(p.read_text()) for p in w.ledger.glob("*.json")) if r.get("run_label") ==
                   label)["run_id"]
        rec = w.rec(rid)
        w.dn_kept = rec["open_fields"]["s3_summary.json"]["dn"]
        rec["open_fields"]["s3_summary.json"].pop("dn")
        TJ.World.write(w, rec)
        w.file_rows[rid] = dn_rows(w.dn_kept)
        w.no_dn = rid
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare)
    c.tmp = tmp_path
    describe(c)
    d = record(c)
    rid = c.world.no_dn
    assert d["steps"][rid]["source"] == "s3_steps.jsonl" and d["steps"][rid]["marks"] == ["steps_from_input2b"]
    want, *_ = t_run_hand(c.world.dn_kept, T1)
    assert close(d["time"]["runs"][rid]["T_run_s"], want) and d["q"]["0929_muonh_up"]["outcome"] == "出た"
    # reading 15: the same run's s3_steps.jsonl whose reads do not add up is a record that cannot be used
    shutil.rmtree(c.snap / "out2b")
    put_steps(c, rid, lambda xs: xs[7].update(read=xs[7]["read"] + U))
    describe(c)
    d = record(c)
    assert d["steps"][rid]["problems"] == ["steps_file_read_not_cumulative"]
    assert d["time"]["runs"][rid]["outcome"] == "計算できない（記録の不整合）"
    assert d["time"]["runs"][rid]["reason"] == (
        "dnのないrunのinput2b/のs3_steps.jsonlが合わない：steps_file_read_not_cumulative")
    assert d["q"]["0929_muonh_up"]["outcome"] == "計算できない（記録の不整合）"
    shutil.rmtree(c.snap / "out2b")
    shutil.rmtree(c.snap / "input2b")
    describe(c)
    d = record(c)
    assert d["steps"][rid]["problems"] == ["no_dn"] and d["time"]["runs"][rid]["outcome"] == "計算できない（記録の不整合）"
    assert d["time"]["runs"][rid]["reason"] == "ledgerにdnがなく、input2b/のs3_steps.jsonlも使えない：no_dn"
    assert d["q"]["0929_muonh_up"]["outcome"] == "計算できない（記録の不整合）"
    assert d["q"]["0929_muonh_up"]["marks"] == [f"{rid}: no_dn"]
    ct = d["time"]["configs"]["adapt_up_mu0929"]
    assert ct["outcome"] == "計算できない（T_runが出ないrunがある）" and ct["T_time_s"] is None
    assert ct["extrapolated"] is False and ct["draws"] == "main" and ct["case"] == "a"


def test_a_dn_that_does_not_add_up_is_a_record_that_cannot_be_used(tmp_path, few):
    def prepare(w):
        label = f"adapt_s1_mu0950_T{T1}"
        w.dn_of[label] = [dict(B=8 * U, first_step=0, last_step=4061, n_steps=4062)]  # 4,062 x 8 x 65,536 != T1
        w.full()
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare, copy_open=False)
    describe(c)
    d = record(c)
    rid = next(r["run_id"] for r in c.res["runs"] if r["label"] == f"adapt_s1_mu0950_T{T1}")
    assert d["steps"][rid]["problems"] == ["dn_tokens_not_T"]
    for lv in ("0929", "0975"):
        q = d["q"][f"{lv}_s1_d0"]
        assert q["outcome"] == "計算できない（記録の不整合）" and q["marks"] == [f"{rid}: dn_tokens_not_T"]
    assert d["q"]["0929_muonh_up"]["outcome"] == "出た"
    assert d["time"]["runs"][rid]["reason"] == "ledgerのdnが合わない：dn_tokens_not_T"


# ============================================================================= b*'s inputs (secs. 4, 6, H16)

@pytest.mark.parametrize("scene", ["missing", "sha", "form", "no_tokens", "point_bstar"])
def test_b_stars_json_that_fails_makes_the_four_fields_cannot_and_the_rest_goes_on(case, scene):
    kw = {}
    if scene == "missing":
        case.json.unlink()
        kw = dict(bstar_json_sha256="0" * 64)
    elif scene == "sha":
        kw = dict(bstar_json_sha256="0" * 64)
    else:
        data = json.loads(case.json.read_text())
        if scene == "form":
            data["levels"][0]["draws"].pop("noise_sha256")
        elif scene == "no_tokens":
            data["levels"][1]["point"].pop("bstar_tokens_smaller_coordinate")
        else:
            data["rho_obs"][0]["point_bstar"] = ["ok", "above"]
        case.json.write_text(json.dumps(data))
    _, _, lines = describe(case, **kw)
    d = record(case)
    assert d["bstar"]["json_ok"] is False and d["bstar"]["npz_ok"] is False
    for key in ("0929_muonh_up", "0975_s1_d0", "0929_reference"):
        assert d["q"][key]["outcome"] == "計算できない（b*の入力の照らしに外れた）"
        assert d["q"][key]["reason"] == d["bstar"]["json_reason"] and d["q"][key]["R_point"] is None
    rows = list(_csv.DictReader(open(case.snap / "out2b" / "f4_0929.csv")))
    assert not [r for r in rows if r["kind"].startswith("bridges2_") and r["kind"] != "bridges2_none"]
    assert [r["note"] for r in rows if r["kind"] == "bridges2_none"] == [
        f"Bridges-2の曲線は描かない（b*のJSONの照らしに外れた：{d['bstar']['json_reason']}）"]
    assert d["time"]["configs"]["adapt_up_mu0929"]["outcome"] == "出た" and d["naganuma"]["adapt_up_mu0929"]["N"]
    assert f"  b*のJSON：使わなかった（{d['bstar']['json_reason']}）" in lines


@pytest.mark.parametrize("scene", ["missing", "sha", "zip", "schema", "plan", "digest", "noise", "rho", "length",
                                   "kind"])
def test_the_npz_alone_that_fails_makes_qs_interval_and_word_cannot(case, scene):
    kw = {}
    if scene == "missing":
        case.npz.unlink()
    elif scene == "sha":
        kw = dict(bstar_npz_sha256="0" * 64)
    elif scene == "zip":
        case.npz.write_bytes(b"not a zip")
    else:
        with np.load(case.npz) as z:
            arrays = {k: z[k] for k in z.files}
        if scene == "schema":
            arrays["schema"] = np.asarray("track3_muonh_s2_bstar draws v2")
        elif scene == "plan":
            arrays["plan_sha256"] = np.asarray("0" * 64)
        elif scene == "digest":
            arrays["mu0975_points_digest"] = np.asarray("other")
        elif scene == "noise":
            arrays["mu0950_noise_sha256"] = np.asarray("other")
        elif scene == "rho":
            arrays["mu0929_bstar"] = arrays["mu0929_bstar"].copy()
            arrays["mu0929_bstar"][::7] *= 1.01
        elif scene == "length":
            arrays["mu0975_bstar"] = arrays["mu0975_bstar"][:-1]
        else:
            arrays["mu0975_bstar"] = arrays["mu0975_bstar"].astype(np.int64)
        case.npz.unlink()
        BS.write_npz(case.npz, arrays)
    describe(case, **kw)
    d = record(case)
    assert d["bstar"]["json_ok"] is True and d["bstar"]["npz_ok"] is False
    for key in ("0929_muonh_up", "0975_muonh_up", "0929_s1_d0", "0929_reference"):
        q = d["q"][key]
        assert q["outcome"] == "計算できない（b*の入力の照らしに外れた）" and q["interval"] is None and q["word"] is None
        assert q["R_point"] is not None and q["reason"] == d["bstar"]["npz_reason"]
    rows = list(_csv.DictReader(open(case.snap / "out2b" / "f4_0929.csv")))
    assert [r for r in rows if r["kind"] == "bridges2_curve"]


def test_b_stars_npz_with_an_interval_end_of_null_matches_the_guards_nan(tmp_path, few):
    """11-3d writes nan (the 0 x inf of quantile_ext) as null; the made-again end is nan, so they agree."""
    n = 10_000
    rng = np.random.default_rng(2)
    v = np.sort(rng.uniform(0.9, 1.1, size=9712))
    rho = np.concatenate([v, np.full(249, np.inf), np.full(39, np.nan)])
    b0 = np.full(n, float(B1))
    b0[-39:] = 0.0
    bl = rho * float(B1)
    bl[-39:] = 0.0
    draws = {"0950": b0, "0929": bl, "0975": np.full(n, float(B1))}
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, bstar=dict(draws=draws), copy_open=False)
    assert json.loads(c.json.read_text())["rho_obs"][0]["interval"]["hi"] is None
    describe(c)
    d = record(c)
    assert d["bstar"]["npz_ok"] is True
    assert d["q"]["0929_reference"]["interval"]["lo"] == 1 / float(v[9711])
    assert d["q"]["0929_reference"]["marks"] == [] and d["q"]["0929_reference"]["outcome"] == "出た"


@pytest.mark.parametrize("scene", ["ok", "json_sha", "json_form", "no_versions", "versions_not_text", "not_an_object",
                                   "npz_sha", "npz_zip", "npz_rho", "no_numpy_version"])
def test_b_stars_versions_are_written_also_when_a_check_fails(tmp_path, scene):
    """The fix's F7: the JSON's versions and the npz's numpy_version (text only, no b* value) go to describe.json's
    bstar, read before the checks so that a failed check can be told apart; null without them (or if the JSON fails,
    the npz is not read)."""
    js, npz, _ = make_bstar(tmp_path, "0" * 64, n=50)
    data = json.loads(js.read_text())
    json_sha, npz_sha = sha(js), sha(npz)
    want_v, want_n, json_ok, npz_ok = BSTAR_VERSIONS, "2.5.3", True, True
    if scene == "json_sha":
        json_sha, want_n, json_ok, npz_ok = "0" * 64, None, False, False
    elif scene in ("json_form", "no_versions", "versions_not_text", "not_an_object"):
        if scene == "json_form":
            data["levels"][0].pop("points_digest")
            want_n, json_ok, npz_ok = None, False, False
        elif scene == "no_versions":
            data.pop("versions")
            want_v = None
        elif scene == "versions_not_text":
            data["versions"]["numpy"] = 2.5
            want_v = None
        else:
            data = [data]
            want_v, want_n, json_ok, npz_ok = None, None, False, False
        js.write_text(json.dumps(data))
        json_sha = sha(js)
    elif scene == "npz_sha":
        npz_sha, npz_ok = "0" * 64, False
    elif scene == "npz_zip":
        npz.write_bytes(b"not a zip")
        npz_sha, want_n, npz_ok = sha(npz), None, False
    else:
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        if scene == "npz_rho":
            arrays["mu0929_bstar"] = arrays["mu0929_bstar"] * 1.5
            npz_ok = False
        else:
            arrays.pop("numpy_version")
            want_n = None
        npz.unlink()
        BS.write_npz(npz, arrays)
        npz_sha = sha(npz)
    b = D.read_bstar(js, json_sha, npz, npz_sha, "0" * 64)
    assert (b["json_ok"], b["npz_ok"]) == (json_ok, npz_ok)
    assert b["json_versions"] == want_v and b["npz_numpy_version"] == want_n


# ============================================================================= 2a's draws in other worlds (sec. 5)

def test_without_sigma_hat_the_0013_draws_are_used_and_marked(tmp_path, few):
    def prepare(w):
        w.full(skip=("repeats",))
        w.repeats(deltas=((0.001, 3), (-0.0015, -2), (0.002, 4)))
        rid = next(p.stem for p in w.ledger.glob("*rep_up_mu0975*"))
        (w.ledger / f"{rid}.json").unlink()
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare, copy_open=False)
    assert c.res["sigma"]["sigma_hat"] is None
    describe(c)
    d = record(c)
    for unit in ("adapt_up_mu0929", "simple_mu0950"):
        ct, ng = d["time"]["configs"][unit], d["naganuma"][unit]
        assert ct["draws"] == ng["draws"] == "0013" and ct["marks"] == ng["marks"] == ["0.0013だけ（σ̂なし）"]
        assert d["configs_2a"][unit]["outcome"] == "行えなかった"
        lnT = c.res["_draws"][f"lnT_0013_{unit}"]
        c2a = c.res["configs"][unit]
        by_t = sorted(c2a["pts"], key=lambda r: r["T"])
        ys = [_math.log(d["time"]["runs"][r["run_id"]]["T_run_s"]) for r in by_t]
        hand = ys[0] + (lnT - c2a["xs"][0]) * (ys[1] - ys[0]) / (c2a["xs"][1] - c2a["xs"][0])
        assert close(ct["interval"]["ln_hi"], float(np.percentile(hand, 97.5)))
    rows = list(_csv.DictReader(open(c.snap / "out2b" / "f4_0929.csv")))
    assert {r["marker"] for r in rows if r["kind"] == "P"} == {"0013"}


def test_a_case_a_configuration_without_2as_draws_gets_the_same_functions_draws(tmp_path, few):
    """A level with one curve point: 2a makes no draws (G9 or 曲線の点が2つ未満); 2b makes J.adapt_draws's columns."""
    def prepare(w):
        w.full(skip=tuple(f"fixed_mu0975_B{b}" for b in (262144, 524288, 1048576, 2097152)))
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare, copy_open=False)
    row = c.res["configs"]["adapt_up_mu0975"]
    assert row["case"] == "a" and "lnT_adapt_up_mu0975" not in c.res["_draws"]
    assert "lnT_0013_adapt_up_mu0975" not in c.res["_draws"]
    kind, lnT, lnS = D.config_draws(c.res, row)
    sig = c.res["sigma"]
    _, _, wantT, wantS = J.adapt_draws(row, sig["sigma_a"], sig["sigma_hat_steps"])
    assert kind == "main_made_by_2b" and np.array_equal(lnT, wantT) and np.array_equal(lnS, wantS)
    describe(c)
    d = record(c)
    assert d["time"]["configs"]["adapt_up_mu0975"]["draws"] == "main_made_by_2b"
    assert d["naganuma"]["adapt_up_mu0975"]["outcome"] == "出た"  # 1/4x is the level's one curve point
    assert d["time"]["fastest"]["0975"]["batch_point"] == 131072
    rows = list(_csv.DictReader(open(c.snap / "out2b" / "f4_0975.csv")))
    assert [r["kind"] for r in rows if r["kind"].startswith("anvil_curve")] == ["anvil_curve_none"]
    # without sigma-hat: J.adapt_draws_0013's
    c.res["sigma"] = dict(sig, sigma_hat=None)
    kind, lnT, lnS = D.config_draws(c.res, row)
    _, wantT, wantS = J.adapt_draws_0013(row)
    assert kind == "0013_made_by_2b" and np.array_equal(lnT, wantT) and np.array_equal(lnS, wantS)
    assert D.config_draws(c.res, dict(row, case="b")) == (None, None, None)


# ============================================================================= closed files, t0 and what is opened

def test_t0_and_calib_open_never_reach_out2b_fig2b_or_the_console(case, capsys):
    led = json.loads(next((case.snap / "input" / "ledger").glob(f"*adapt_up_mu0929_T{T1}*")).read_text())
    assert led["open_fields"]["hparams.json"]["t0"] == MARK_T0_Q
    calib = [p for p in (case.snap / "input" / "inputs_files").iterdir() if "calib" in p.name]
    assert calib and str(MARK_TARGET) in calib[0].read_text()
    _, files, lines = describe(case)
    out = D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    texts = [data.decode() for _, data in files] + ["\n".join(lines)]
    texts += [p.read_bytes().decode("latin-1") for p in out.iterdir()]
    for mark in (MARK_T0_Q, str(MARK_TARGET), MARK_RATIO, "8642097531", "97531086420"):
        for t in texts:
            assert mark not in t


def test_describe_opens_no_run_file_outside_input2b_and_not_the_real_b_star_files(case):
    real_json = REPO / D.BSTAR_JSON_FILE
    real_npz = REPO / "logs" / "11-3d"
    shas = dict(bstar_json_sha256=sha(case.json), bstar_npz_sha256=sha(case.npz))
    with watching(case.world.runs, real_json, real_npz, REPO / "notebook") as seen:
        describe(case, **shas)
    assert seen == []
    shutil.rmtree(case.snap / "out2b")
    with watching(case.snap / "input2b") as seen:
        describe(case, **shas)
    names = {Path(s).name for e, s in seen if e == "open"}
    assert names <= {"manifest2b.json", "s3_steps.jsonl", "cbs_events.jsonl", "sacct.txt", "gpu_clock.csv"}


# ============================================================================= the guards and the writing

def test_describe_before_t_star_with_another_numpy_or_a_dirty_tree_reads_nothing(case):
    shas = dict(bstar_json_sha256=sha(case.json), bstar_npz_sha256=sha(case.npz))
    for kw, match in ((dict(now=AT_T_STAR), "not after t"), (dict(numpy_version="2.5.2"), "numpy is 2.5.2"),
                      (dict(porcelain=" M scripts/x.py\n"), "not clean")):
        kw.update(shas)
        with watching(case.snap, case.npz, case.json) as seen:
            with pytest.raises(J.JudgeError, match=match):
                describe(case, **kw)
        assert seen == [] and left2b(case.snap) == []


def test_describe_refuses_a_folder_that_is_not_2as_copy_or_an_early_copy(case):
    man = case.snap / "manifest.json"
    good = man.read_text()
    for text, match in (("[]", "not a copy of 2a's snapshot"),
                        (json.dumps(dict(json.loads(good), snapshot_time_utc="2026-12-01 04:59:59 UTC")),
                         "not after t")):
        man.write_text(text)
        with pytest.raises(J.JudgeError, match=match):
            describe(case)
        assert left2b(case.snap) == []
    man.write_text(good)


@pytest.mark.parametrize("empty", [True, False])
def test_an_existing_out2b_is_refused_and_not_changed(case, empty):
    (case.snap / "out2b").mkdir()
    if not empty:
        (case.snap / "out2b" / "describe.json").write_text("an earlier one\n")
    before = tree(case.snap / "out2b")
    with pytest.raises(J.JudgeError, match="out2b exists; it is not overwritten"):
        describe(case)
    assert tree(case.snap / "out2b") == before and left2b(case.snap) == ["out2b"]


def test_out2b_made_while_writing_is_not_overwritten_and_a_failure_leaves_nothing(case, monkeypatch):
    real, seen = D.write_bytes, []

    def write(path, data):
        seen.append(Path(path).parent.name)
        if len(seen) == 1:
            (case.snap / "out2b").mkdir()
        return real(path, data)
    monkeypatch.setattr(D, "write_bytes", write)
    with pytest.raises(J.JudgeError, match="not overwritten"):
        describe(case)
    assert seen[0].startswith(".out2b.partial-") and left2b(case.snap) == ["out2b"]
    assert list((case.snap / "out2b").iterdir()) == []
    (case.snap / "out2b").rmdir()
    seen.clear()

    def fail(path, data):
        seen.append(Path(path).parent.name)
        if len(seen) == 3:
            raise OSError("disk full")
        return real(path, data)
    monkeypatch.setattr(D, "write_bytes", fail)
    with pytest.raises(OSError, match="disk full"):
        describe(case)
    assert left2b(case.snap) == []


def test_the_command_line_of_describe_and_figures(case, monkeypatch, capsys):
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "9" * 40 + "\n")
    monkeypatch.setattr(D, "BSTAR_JSON_SHA256", sha(case.json))
    monkeypatch.setattr(D, "BSTAR_NPZ_SHA256", sha(case.npz))
    root = case.tmp / "repo"  # base's fake repository is the module's: b*'s JSON goes into this test's copy
    shutil.copytree(case.root, root)
    monkeypatch.setattr(J, "REPO", root)
    monkeypatch.setattr(P, "S2_PLAN_SHA256", case.s2_sha)
    shutil.copyfile(case.json, root / D.BSTAR_JSON_FILE)
    assert not (case.root / D.BSTAR_JSON_FILE).exists()
    argv = ["describe", str(case.snap), "--judge-sha", str(case.judge_sha), "--bstar-npz", str(case.npz)]
    assert D.main(argv) == 0
    text = capsys.readouterr().out.splitlines()
    assert text[0] == f"describe（spec 11-4d-2b、Q1+Q2）：{case.snap}" and record(case)["environment"]["head"] == "9" * 40
    assert D.main(argv) == 1 and "out2b exists" in capsys.readouterr().err
    assert D.main(["figures", str(case.snap)]) == 0
    assert capsys.readouterr().out.startswith(f"figures: {case.snap}/fig2b_20261201T063000Z")
    monkeypatch.setattr(Clock, "when", AT_T_STAR)
    assert D.main(["figures", str(case.snap)]) == 1 and "not after t" in capsys.readouterr().err
    for bad in (["describe", str(case.snap)], ["describe", str(case.snap), "--judge-sha", "x"],
                ["describe", str(case.tmp / "no_such"), "--judge-sha", "x", "--bstar-npz", "y"],
                ["figures", str(case.tmp / "no_such")], ["figures"], ["describe", "x", "--judge-sha", "a",
                                                                      "--bstar-npz", "b", "--now", "2026-12-02"]):
        with pytest.raises(SystemExit) as e:
            D.main(bad)
        assert e.value.code == 2
    for argv in (["describe", "--help"], ["figures", "--help"]):
        with pytest.raises(SystemExit):
            D.main(argv)
        text = capsys.readouterr().out
        assert "--now" not in text and "numpy" not in text and "bstar-json" not in text


# ============================================================================= figures

def test_figures_reads_out2b_only_and_writes_a_new_folder_each_time(case):
    with pytest.raises(J.JudgeError, match="out2b is not there"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    describe(case)
    for kw, match in ((dict(now=AT_T_STAR), "not after t"), (dict(porcelain="?? x\n"), "not clean")):
        with pytest.raises(J.JudgeError, match=match):
            D.figures(case.snap, **dict(dict(now=AFTER, porcelain="", head="e" * 40), **kw))
    import matplotlib
    family, figs = list(matplotlib.rcParams["font.family"]), set(sys.modules.get("matplotlib.pyplot").get_fignums()
                                                                 if "matplotlib.pyplot" in sys.modules else [])
    with watching(case.snap, case.json, case.npz) as seen:
        out = D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    assert out.name == "fig2b_20261201T063000Z"
    # matplotlib's global state is as it was (other tests draw in the same process)
    assert list(matplotlib.rcParams["font.family"]) == family
    if "matplotlib.pyplot" in sys.modules:
        assert set(sys.modules["matplotlib.pyplot"].get_fignums()) == figs
    opened = {s for e, s in seen if e == "open"}
    assert all("/out2b/" in s or "fig2b_" in s for s in opened)
    assert {Path(s).name for s in opened if "/out2b/" in s} == {"describe.json", "f4_0950.csv", "f4_0929.csv",
                                                                "f4_0975.csv", "f5.csv"}  # Q2: F5
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(["figures.json", "f5.pdf", "f5.png"]
                           + [f"f4_{lv}.{x}" for lv in L.LEVEL_ORDER for x in ("pdf", "png")])
    assert (out / "f4_0929.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "f4_0929.pdf").read_bytes()[:5] == b"%PDF-"
    meta = json.loads((out / "figures.json").read_text())
    assert meta["head"] == "e" * 40 and meta["figures_time_utc"] == "2026-12-01 06:30:00 UTC"
    assert meta["read"] == {f"out2b/{n}": sha(case.snap / "out2b" / n) for n in
                            ("describe.json", "f4_0950.csv", "f4_0929.csv", "f4_0975.csv", "f5.csv")}
    assert meta["matplotlib"] == matplotlib.__version__
    with pytest.raises(J.JudgeError, match="never overwritten"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    later = D.figures(case.snap, now=AFTER + timedelta(seconds=1), porcelain="", head="e" * 40)
    assert later != out and later.name == "fig2b_20261201T063001Z"
    assert sorted(p.name for p in case.snap.iterdir() if "fig2b" in p.name) == [out.name, later.name]


def test_figures_refuses_an_out2b_that_is_not_describes(case, monkeypatch):
    (case.snap / "out2b").mkdir()
    (case.snap / "out2b" / "describe.json").write_text("{}")
    with pytest.raises(J.JudgeError, match="schema is not"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    (case.snap / "out2b" / "describe.json").write_text(json.dumps(dict(schema=D.DESCRIBE_SCHEMA)))
    with pytest.raises(J.JudgeError, match="has no f4_"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    shutil.rmtree(case.snap / "out2b")
    describe(case)
    real = D.draw_f4

    def fail(*a):
        raise OSError("disk full")
    monkeypatch.setattr(D, "draw_f4", fail)
    with pytest.raises(OSError, match="disk full"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    assert left2b(case.snap) == ["out2b"]

    def other(*a):  # another figures finished first
        (case.snap / "fig2b_20261201T063000Z").mkdir(exist_ok=True)
        return real(*a)
    monkeypatch.setattr(D, "draw_f4", other)
    with pytest.raises(J.JudgeError, match="never overwritten"):
        D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    assert left2b(case.snap) == ["fig2b_20261201T063000Z", "out2b"]
    assert list((case.snap / "fig2b_20261201T063000Z").iterdir()) == []


def test_figures_draws_the_notes_and_the_bridges_2_curve_missing(case):
    case.json.unlink()
    describe(case, bstar_json_sha256="0" * 64)
    out = D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    assert (out / "f4_0950.png").stat().st_size > 1000


# ============================================================================= b*'s JSON form, F4's notes, boundary 6

@pytest.mark.parametrize("change, match", [
    (lambda d: d["levels"].append(dict(d["levels"][0])), "levels has level 0950 twice"),
    (lambda d: d["rho_obs"][1].update(point_bstar=["ok", "ok_but_new"]), "the point_bstar"),
    (lambda d: d["rho_obs"][1].update(point_bstar="ok"), "the point_bstar"),
    (lambda d: d["levels"][1]["point"].update(bstar_tokens_smaller_coordinate="600000"), "is not a number"),
    (lambda d: d["levels"][1]["point"].update(bstar_tokens_smaller_coordinate=True), "is not a number"),
    (lambda d: d["levels"][1]["point"].pop("bstar_tokens_smaller_coordinate"), "no bstar_tokens"),
    (lambda d: d["levels"][0].update(point="x"), "no bstar_tokens"),
    (lambda d: d["levels"][2]["batches"][0].update(batch_tokens="65536"), "the batches"),
    (lambda d: d["levels"][2]["batches"][0].update(kstar_used="1"), "the batches"),
    (lambda d: d["levels"][2]["batches"][0].update(kstar_kind=None), "the batches"),
    (lambda d: d["levels"][0].update(points_digest=5), "the digest"),
    (lambda d: d["levels"].pop(2), "0975"),
    (lambda d: d["rho_obs"].append(dict(d["rho_obs"][0])), "rho_obs has level 0929 twice"),
    (lambda d: d["rho_obs"][1].update(interval="x"), "the interval"),
    (lambda d: d["rho_obs"][1].pop("interval"), "interval"),
    (lambda d: d["levels"][2].pop("batches"), "batches"),
    (lambda d: d["rho_obs"].pop(0), "0929"),
])
def test_b_stars_json_form(tmp_path, change, match):
    js, _, _ = make_bstar(tmp_path, "0" * 64, n=50)
    data = json.loads(js.read_text())
    levels, rho = D.bstar_form(json.loads(js.read_text()))
    assert levels["0929"]["tokens"] == 600000.0 and levels["0950"]["batches"][0] == (65536, "value", 26000.0)
    assert rho["0975"]["point_bstar"] == ["ok", "ok"]
    change(data)
    with pytest.raises((ValueError, KeyError, TypeError), match=match):
        D.bstar_form(data)


def test_f4_notes_of_bridges_2_without_a_curve(case):
    data = json.loads(case.json.read_text())
    lv = {x["level"]: x for x in data["levels"]}
    lv["0929"]["batches"].append(dict(b="3/4", batch_tokens=393216, kstar_kind="value", kstar_used=5000.0))
    lv["0975"]["batches"] = [b for b in lv["0975"]["batches"] if b["batch_tokens"] in (131072, 4194304)]
    case.json.write_text(json.dumps(data))
    describe(case)
    rows = {lv: list(_csv.DictReader(open(case.snap / "out2b" / f"f4_{lv}.csv"))) for lv in ("0929", "0975")}
    assert [r["note"] for r in rows["0929"] if r["kind"] == "bridges2_none"] == [
        "Bridges-2の曲線は描かない（batch 393216 is not a power of 2）"]
    assert not [r for r in rows["0929"] if r["kind"] in ("bridges2_point", "bridges2_curve")]
    assert [r["batch"] for r in rows["0975"] if r["kind"] == "bridges2_point"] == ["131072"]
    assert [r["note"] for r in rows["0975"] if r["kind"] == "bridges2_curve_none"] == [
        "Bridges-2の曲線の点が2つ未満で、線を描かない"]
    out = D.figures(case.snap, now=AFTER, porcelain="", head="e" * 40)
    assert (out / "f4_0975.png").is_file()


def test_describe_on_a_world_with_boundary_6_cases_b_and_c_and_ends_of_infinity(tmp_path, few, capsys):
    def prepare(w):
        w.full(skip=("adapt_s1_mu0929", "adapt_s1_mu0950"))
        w.copy_run("adapt_s1", "0929", 2 * T1, 3.27, 8000)  # no first budget: 期限
        w.copy_run("adapt_s1", "0950", T1, None, 100, status="failed", diverged=True)  # 発散 by t*
        w.copy_run("adapt_s1", "0950", 2 * T1, 3.27, 8000)
    n = 10_000
    rng = np.random.default_rng(9)
    draws = {lv: t * np.exp(rng.normal(0.0, 0.05, n)) for lv, t in (("0950", 524288.0), ("0929", 600000.0),
                                                                    ("0975", 450000.0))}
    draws["0929"][:300] = np.nan  # undetermined: no interval
    draws["0975"][:300] = 0.0  # rho 0: R +inf at the top
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare, copy_open=False, bstar=dict(draws=draws))
    assert c.res["configs"]["adapt_s1_mu0929"]["case"] != "a" and c.res["configs"]["adapt_s1_mu0950"]["case"] != "a"
    _, _, lines = describe(c)
    d = record(c)
    s = d["q"]["0929_s1_d0"]
    assert s["outcome"] == "行えなかった" and s["reason"] == "発散"
    assert [(r["unit"], r["reason"]) for r in s["reasons"]] == [("adapt_s1_mu0929", "期限"), ("adapt_s1_mu0950", "発散")]
    assert d["q"]["0975_s1_d0"]["reason"] == "発散" and d["q"]["0975_s1_d0"]["outcome"] == "行えなかった"
    assert d["q"]["0929_muonh_up"]["word"] == "決まらない（未定が2.5%を超えた）"
    assert d["q"]["0975_muonh_up"]["interval"]["hi"] == "inf"  # describe.json's form of +inf (11-3d's jnum)
    assert any(x.startswith("q 0929_muonh_up：出た「決まらない（未定が2.5%を超えた）」") and "区間なし（未定 300）" in x
               for x in lines)
    assert any(x.startswith("q 0975_muonh_up：出た") and "+∞" in x for x in lines)
    for unit in ("adapt_s1_mu0929", "adapt_s1_mu0950"):
        assert d["time"]["configs"][unit]["outcome"].startswith(f"計算できない（2aで場合({d['configs_2a'][unit]['case']})")
        assert d["naganuma"][unit]["N"] is None
    rows = list(_csv.DictReader(open(c.snap / "out2b" / "f4_0929.csv")))
    assert [(r["label"], r["note"]) for r in rows if r["kind"] == "P_not_drawn"] == [
        ("adapt_s1_mu0929", f"2aで場合({d['configs_2a']['adapt_s1_mu0929']['case']})なので描かない")]
    md = (c.snap / "out2b" / "table_t4.md").read_text()
    assert "| adapt_s1_mu0929 | " in md and " | - | - | 計算できない（2aで場合(" in md


# ============================================================================= readings 11-20 (the correction 1)

def test_reading_19_reads_only_the_fields_q1_reads(tmp_path):
    """A field Q1 does not read (a level's state, its point's status) or a value of the right type (a negative b*)
    is no failure of the form; Q1 takes the status from rho_obs's point_bstar."""
    js, _, _ = make_bstar(tmp_path, "0" * 64, n=50, status={"0975": "above_range"})
    data = json.loads(js.read_text())
    for x in data["levels"]:
        x.pop("state")
        x["point"].pop("status")
    data["levels"][1]["point"]["bstar_tokens_smaller_coordinate"] = -1.0
    levels, rho = D.bstar_form(data)
    assert levels["0929"]["tokens"] == -1.0 and levels["0975"]["tokens"] is None
    assert rho["0975"]["point_bstar"] == ["above_range", "ok"]


def test_readings_11_and_12_simple_runs_and_every_fixed_unit(case):
    describe(case)
    d = record(case)
    simple = [rid for rid, t in d["time"]["runs"].items() if t["role"] == "simple"]
    assert simple
    for rid in simple:
        t = d["time"]["runs"][rid]
        assert (t["n_probes_rule"], t["probe_s"], t["probe_share"], t["n_probes_ledger"]) == (0, 0.0, 0.0, 0)
        assert t["marks"] == [] and t["probe_steps"] == []
    for lv in L.LEVEL_ORDER:
        c = d["time"]["configs"][f"simple_mu{lv}"]
        assert c["cost_s"] == 0.0 and c["cost_share"] == 0.0
    assert set(d["time"]["fixed"]) == set(case.res["fixed"])
    for unit, f in d["time"]["fixed"].items():
        assert f["class"] == case.res["fixed"][unit]["class"]


@pytest.mark.parametrize("role", L.COPY_ROLES)
def test_n_probes_of_the_ledger_is_checked_for_every_role_null_is_its_own_mark(role):
    """The fix's F3 (reading 11's mark): the ledger's n_probes against the rule's number for every role, simple too (its
    ledger's is 0; a simple run with a probe is a wrong setting whose T_run leaves the probe out). A ledger without it
    (null) is n_probes_ledger_missing; a value that is not the rule's number is n_probes_differ."""
    dn = [dict(B=16 * U, first_step=0, last_step=299, n_steps=300)]
    T = 300 * 16 * U
    rows, _ = D.rows_from_dn(dn, 300, T)
    n = len(probes_by_rule([r["read"] for r in rows], T)) if role in L.PROBE_ROLES else 0
    assert (n > 0) == (role in L.PROBE_ROLES)
    x = dict(rows=rows, problems=[], marks=[], files={}, T=T)
    for ledger, marks in ((n, []), (None, ["n_probes_ledger_missing"]), (n + 1, ["n_probes_differ"]),
                          (n + 3, ["n_probes_differ"]), (float(n), ["n_probes_differ"]), (True, ["n_probes_differ"])):
        t = D.run_time(role, dict(x, n_probes_ledger=ledger))
        assert t["marks"] == marks and t["n_probes_rule"] == n and t["outcome"] == "出た", ledger
        assert t["n_probes_ledger"] is ledger or t["n_probes_ledger"] == ledger
        want, *_ = t_run_hand(dn, T, probe=role in L.PROBE_ROLES)
        assert close(t["T_run_s"], want)  # the mark changes no number
    if role in L.PROBE_ROLES:
        t = D.run_time(role, dict(x, n_probes_ledger=n - 1))
        assert t["marks"] == ["n_probes_differ"]


def test_the_reason_of_a_run_without_steps_says_which_record_does_not_add_up():
    """The fix's F4: the reason by the kind of the problem (the ledger's dn, input2b/'s s3_steps.jsonl of a run
    without dn (reading 15), no dn and no usable s3_steps.jsonl); the marks stay the checks' names."""
    x = dict(rows=None, marks=["steps_from_input2b"], files={}, T=T1, n_probes_ledger=0)
    for problems, want in (
            (["dn_form"], "ledgerのdnが合わない：dn_form"),
            (["dn_first_step_not_0", "dn_tokens_not_T"], "ledgerのdnが合わない：dn_first_step_not_0、dn_tokens_not_T"),
            (["steps_file_read_not_cumulative", "steps_file_tokens_not_T"],
             "dnのないrunのinput2b/のs3_steps.jsonlが合わない：steps_file_read_not_cumulative、steps_file_tokens_not_T"),
            (["steps_file_form"], "dnのないrunのinput2b/のs3_steps.jsonlが合わない：steps_file_form"),
            (["no_dn"], "ledgerにdnがなく、input2b/のs3_steps.jsonlも使えない：no_dn"),
            (["not_a_check"], "stepの列が作れない：not_a_check")):
        t = D.run_time("adapt_up", dict(x, problems=problems))
        assert t["outcome"] == D.NOT_REC and t["reason"] == want and t["T_run_s"] is None
        assert t["marks"] == ["steps_from_input2b"] + problems


def test_reading_13_the_fastest_point_of_equal_values_is_the_smaller_batch(monkeypatch):
    monkeypatch.setattr(D, "T_TABLE", {b: 1.0 for b in T_TABLE})
    ctx = dict(batches=[524288, 262144], cls={524288: "curve", 262144: "curve"})
    lnk = np.log(np.full((41, 2), 3000.0))
    res = dict(fixed={"fixed_mu0950_B524288": dict(ln_kstar=_math.log(3000.0)),
                      "fixed_mu0950_B262144": dict(ln_kstar=_math.log(3000.0))})
    _, fast = D.fixed_times(res, "0950", ctx, lnk)
    assert fast["batch_point"] == 262144 and fast["T_s"] == pytest.approx(3000.0, rel=1e-14)


def test_reading_16_a_source_that_changed_is_not_counted_and_an_unreadable_file_is(case):
    a, b, c = copy_ids(case, "adapt_up")[:3]
    put_steps(case, a, lambda xs: xs[5].update(read=xs[5]["read"] + 1))
    put_steps(case, b, lambda xs: xs.pop())
    edit_manifest2b(case.snap, lambda m: [f.update(source_changed=True) for f in m["files"]
                                          if f["run_id"] == b and f["name"] == "gpu_clock.csv"])
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is True  # b is not compared: one run differs
    assert d["steps"][a]["marks"] == ["input2b_steps_differ"]
    assert d["steps"][b]["marks"] == ["input2b_source_changed"]
    shutil.rmtree(case.snap / "out2b")
    p = case.snap / "input2b" / "runs" / c / "s3_steps.jsonl"
    p.write_text("not json\n")
    edit_manifest2b(case.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                          if f["run_id"] == c and f["name"] == "s3_steps.jsonl"])
    describe(case)
    d = record(case)
    assert d["input2b"]["used"] is False and d["input2b"]["reason"].startswith(
        "s3_steps.jsonlが2つ以上のrunでdnの列と違う（2本）")


# ============================================================================= the worlds of the made-up cases (fix 1)
# logs/11-4/make_describe_cases_q1.py builds its cases (a)-(d) of the fix's step 5 on these worlds too.

def prepare_nocal_and_extrapolated(w):
    """(a) the base level's nocal_up and nocal_s1 (first budget only, spec 11-4c); (b) adapt_up_mu0929 of three runs
    whose line crosses the target below the smallest T (2a's extrapolated, G6)."""
    w.full(skip=("adapt_up_mu0929", "repeats"))
    for T, loss in ((76 * 13_107_200, 3.2801), (T1, 3.24), (183 * 13_107_200, 3.23)):
        w.copy_run("adapt_up", "0929", T, loss, round(T / (0.8 * B1)))
    w.repeats()
    for role, loss in (("nocal_up", 3.27), ("nocal_s1", 3.275)):
        w.copy_run(role, "0950", T1, loss, round(T1 / (0.8 * B1)))


def prepare_not_curve(w):
    """(c) fixed units that are not curve points: 0929's 1/4x has no run (missing), 0975's 1/2x (otherwise its fastest
    point) has one of its two runs diverged (data)."""
    w.full(skip=("fixed_mu0929_B131072", "fixed_mu0975_B262144"))
    k1, k2 = TJ.ks_of("0975", 262144)
    w.fixed_run("0975", 262144, k1, 3.28 + TJ.BETA * _math.log(k1 / w.kstar["0975"][262144]))
    w.fixed_run("0975", 262144, k2, 3.0, status="failed", diverged=True)


def prepare_one_curve_point(w, sigma_hat=True):
    """(d) 0975 with its 1/4x the only fixed unit: 2a makes no draws for its configurations of case (a) (fewer than two
    curve points); without sigma-hat (no rep_up_mu0975) not the 0.0013-only ones either."""
    w.full(skip=tuple(f"fixed_mu0975_B{b}" for b in (262144, 524288, 1048576, 2097152)))
    if not sigma_hat:
        (w.ledger / f"{next(p.stem for p in w.ledger.glob('*rep_up_mu0975*'))}.json").unlink()


def ln_time_by_hand(xs, ys, x):
    """J.steps_at written again (2a's G6): between the two runs around x, else the nearest two; arrays too."""
    x = np.asarray(x, dtype=float)
    j = np.where(x <= xs[1], 0, 1) if len(xs) == 3 else np.zeros(x.shape, dtype=int)
    xs, ys = np.asarray(xs), np.asarray(ys)
    return ys[j] + (x - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])


def test_nocal_runs_are_timed_with_their_probes_and_a_configuration_extrapolated(tmp_path, few):
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare_nocal_and_extrapolated)
    describe(c)
    d = record(c)
    runs = runs_by_hand(c, d)  # the nocal runs too, with their probes
    nocal = [rid for rid in runs if d["time"]["runs"][rid]["role"] in ("nocal_up", "nocal_s1")]
    assert len(nocal) == 2 and all(d["time"]["runs"][r]["n_probes_rule"] == 12 for r in nocal)
    assert all(d["steps"][r]["input2b_files"] == sorted(NAMES) for r in nocal)
    c2a = c.res["configs"]["adapt_up_mu0929"]
    assert c2a["extrapolated"] is True and c2a["case"] == "a" and len(c2a["pts"]) == 3
    by_t = sorted(c2a["pts"], key=lambda r: r["T"])
    xs = [_math.log(r["T"]) for r in by_t]
    ys = [_math.log(d["time"]["runs"][r["run_id"]]["T_run_s"]) for r in by_t]
    assert c2a["ln_T_star"] < xs[0]  # below the smallest T: the line through the two smallest
    ct = d["time"]["configs"]["adapt_up_mu0929"]
    want = ys[0] + (c2a["ln_T_star"] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    assert ct["extrapolated"] is True and close(ct["ln_T_time"], want) and ct["draws"] == "main"
    assert_ln_interval(ct["interval"], ln_time_by_hand(xs, ys, c.res["_draws"]["lnT_adapt_up_mu0929"]))
    cs = [_math.log(d["time"]["runs"][r["run_id"]]["probe_s"]) for r in by_t]
    assert close(ct["cost_s"], _math.exp(cs[0] + (c2a["ln_T_star"] - xs[0]) * (cs[1] - cs[0]) / (xs[1] - xs[0])))
    md = [x for x in (c.snap / "out2b" / "table_t4.md").read_text().splitlines() if x.startswith("| adapt_up_mu")]
    assert [("（外挿）" in x) for x in md] == [False, True, False]
    rows = {r["unit"]: r for r in _csv.DictReader(open(c.snap / "out2b" / "table_t4.csv")) if r["kind"] == "config"}
    assert rows["adapt_up_mu0929"]["extrapolated"] == "True" and rows["adapt_up_mu0950"]["extrapolated"] == "False"
    fixed_by_hand(c.res, d)


def test_fixed_units_that_are_not_curve_points_at_the_quarter_and_at_the_fastest_batch(tmp_path, few):
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=prepare_not_curve, copy_open=False)
    describe(c)
    d = record(c)
    assert d["time"]["fixed"]["fixed_mu0929_B131072"]["class"] == "missing"
    assert d["time"]["fixed"]["fixed_mu0975_B262144"]["class"] == "data"
    fixed_by_hand(c.res, d)  # the columns of 2a's order: 0929's first is nan, its curve points come after it
    assert d["time"]["fastest"]["0975"]["batch_point"] == 131072  # 1/2x, the base world's fastest, is not a point
    for role in P.CONFIG_ROLES:
        assert d["naganuma"][f"{role}_mu0929"]["outcome"] == "計算できない（1/4×のK*が点の値で出ない）"
        row, n = c.res["configs"][f"{role}_mu0975"], d["naganuma"][f"{role}_mu0975"]
        assert close(n["ln_N"], row["ln_steps_star"] - c.res["fixed"]["fixed_mu0975_B131072"]["ln_kstar"])
    md = (c.snap / "out2b" / "table_t4.md").read_text().splitlines()
    assert "| 0929 | 131072 | - | - | 計算できない（K*が点の値で出ない） | 計算できない（K*が点の値で出ない） |" in md  # Q2: 8 cards
    assert "| 0975 | 262144 | - | - | 計算できない（K*が点の値で出ない） | 計算できない（K*が点の値で出ない） |" in md  # Q2: 8 cards
    notes = {lv: [r["note"] for r in _csv.DictReader(open(c.snap / "out2b" / f"f4_{lv}.csv"))
                  if r["kind"] == "anvil_not_a_point"] for lv in ("0929", "0975")}
    assert len(notes["0929"]) == 1 and notes["0929"][0].startswith("K*が点の値で出ない：欠けた点（")
    assert notes["0975"] == ["K*が点の値で出ない：データの理由"]


def test_without_sigma_hat_a_level_with_one_curve_point_gets_the_0013_draws_made_by_2b(tmp_path, few):
    with pytest.MonkeyPatch.context() as mp:
        c = build_case(tmp_path, mp, prepare=lambda w: prepare_one_curve_point(w, sigma_hat=False), copy_open=False)
    assert c.res["sigma"]["sigma_hat"] is None
    describe(c)
    d = record(c)
    ctx = J.level_context("0975", c.res["fixed"], c.res["runs"])
    lnk = c.res["_draws"]["fixed_lnk_0975"][:, ctx["batches"].index(131072)]
    for role in P.CONFIG_ROLES:
        unit = f"{role}_mu0975"
        row = c.res["configs"][unit]
        assert row["case"] == "a" and not [k for k in c.res["_draws"] if k.endswith(f"_{unit}")]
        ct, ng = d["time"]["configs"][unit], d["naganuma"][unit]
        assert ct["draws"] == ng["draws"] == "0013_made_by_2b" and ct["marks"] == ng["marks"] == ["0.0013だけ（σ̂なし）"]
        _, lnT, lnS = J.adapt_draws_0013(row)
        by_t = sorted(row["pts"], key=lambda r: r["T"])
        ys = [_math.log(d["time"]["runs"][r["run_id"]]["T_run_s"]) for r in by_t]
        assert_ln_interval(ct["interval"], ln_time_by_hand(row["xs"], ys, lnT))
        lo, hi, und = interval_by_hand(lnS - lnk)
        assert ng["interval"]["n_undetermined"] == und and close(ng["interval"]["ln_lo"], lo)
        assert close(ng["interval"]["hi"], _math.exp(hi))
    assert d["time"]["configs"]["adapt_up_mu0929"]["draws"] == "0013"
    rows = list(_csv.DictReader(open(c.snap / "out2b" / "f4_0975.csv")))
    assert [(r["marker"], r["note"]) for r in rows if r["kind"] == "P"] == [("0013", "0013_made_by_2b")] * 3


# ##############################################################################################################
# Q2 (the request logs/11-4/11-4d-2b_describe_q2_request.md, its corrections 1 and 2): secs. 5 (out_ref/), 8.2-8.4,
# 9-11, 13 (F5) and --precheck, readings 21-45. Expected values from the spec's and readings' sentences by hand.
# ##############################################################################################################
Q2_KEYS = ["canonical", "time8", "records", "dn", "time_excess", "nocal", "d_describe", "replicates", "f5",
           "t4_notes_q2"]
PUBLIC_LO, PUBLIC_HI = 0.1487, 0.1508  # sec. 3: #37's 8-card public log, 148.7-150.8 ms/step
NOT_SHOWN = "出さない（2aの正本が参照実装の出力で、judgeのrun()と合わない）"


def t8_hand(B, t=None):
    """Reading 26 written again: (t(B)/8 + (0.1487 - 1.096/8), t(B)/8 + (0.1508 - 1.096/8) from 1x, else 0.1508)."""
    t = t_hand(B) if t is None else t
    dlo, dhi = PUBLIC_LO - 1.096 / 8, PUBLIC_HI - 1.096 / 8
    return t / 8 + dlo, (t / 8 + dhi if B >= B1 else 1.096 / 8 + dhi)


def time8_hand(dn, T, probe=True, c_table=C_TABLE):
    """The 8-card time of a run by hand: (lo, hi, train_lo, train_hi, probe_lo, probe_hi)."""
    rows = dn_rows(dn)
    ends = [t8_hand(B) for _, _, B in rows]
    idx = probes_by_rule([r for _, r, _ in rows], T) if probe else []
    cs = [c_hand(rows[i - 1][2], c_table) for i in idx]
    tl, th = _math.fsum(e[0] for e in ends), _math.fsum(e[1] for e in ends)
    pl, ph = _math.fsum(c / 8 for c in cs), _math.fsum(cs)
    return tl + pl, th + ph, tl, th, pl, ph


def local_time(epoch, offset_h):
    """gpu_clock.csv's first column: nvidia-smi's local time of a node at UTC + offset_h hours, with milliseconds."""
    t = datetime.fromtimestamp(epoch, tz=timezone(timedelta(hours=offset_h)))
    return t.strftime("%Y/%m/%d %H:%M:%S.") + "123"


class Q2World(DWorld):
    """DWorld whose runs' files have a real run's form: s3_steps.jsonl's clock_s (t(B) of each step plus the probe's
    seconds) and wall (the ledger's start + 60 s + clock), cbs_events.jsonl's probe_step lines with seconds
    (c(B_probe) + 1.5 for the first, + 0.5 after), gpu_clock.csv every second in the run's local time (its start_time's
    offset) with the SM clock 1980 then 1785 and the power 600 then 680 from the run's middle, one line whose time
    cannot be read and one whose power is [N/A]; the ledger's start_epoch is its start_time's (the ledger writes both
    at run-start), so the first line of gpu_clock.csv is 57 s after it."""

    def write(self, rec):
        if isinstance(rec.get("start_time"), str):
            rec = dict(rec, start_epoch=datetime.fromisoformat(rec["start_time"]).timestamp())
        return DWorld.write(self, rec)

    def files(self, rid):
        r = self.rec(rid)
        sweep, work = Path(r["sweep_out"]), Path(r["work_dir"])
        sweep.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        dn = (r["open_fields"].get("s3_summary.json") or {}).get("dn")
        rows = self.file_rows.get(rid) or (dn_rows(dn) if dn else [])
        start = datetime.fromisoformat(r["start_time"])
        wall0 = start.timestamp() + 60
        probe = r["role_name"] in L.PROBE_ROLES
        idx = set(probes_by_rule([rd for _, rd, _ in rows], r["tokens"])) if probe else set()
        clock, lines, ev = 0.0, [], [dict(kind="start")]
        for i, (s, rd, B) in enumerate(rows):
            if i in idx:
                sec = c_hand(rows[i - 1][2]) + (1.5 if len(ev) == 1 else 0.5)
                ev.append(dict(kind="probe_step", step=s, m=2 * len(ev), seconds=sec))
                clock += sec
            clock += t_hand(B)
            lines.append(dict(step=s, read=rd, B_sched=B, B_actual=B, eta=1.0, clock_s=clock, wall=wall0 + clock))
        (sweep / "s3_steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        (sweep / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev + [dict(kind="eval")]))
        off = start.utcoffset().total_seconds() / 3600
        mid = wall0 + clock / 2
        text = ["timestamp, clocks.sm [MHz], temperature.gpu, power.draw [W]"]
        for t in range(int(wall0) - 3, int(wall0 + clock) + 4):
            text.append(f"{local_time(t, off)}, {1980 if t < mid else 1785}, 50, {600.0 if t < mid else 680.0}")
        text.insert(5, f"{local_time(wall0, off)}, 1980, 50, [N/A]")
        (work / "gpu_clock.csv").write_text("\n".join(text) + "\n")


def build_q2(tmp, mp, prepare=None, copy_open=True, bstar=None, world=Q2World):
    """build_case over a Q2World."""
    mp.setattr(J, "N_DRAWS", 400)
    w = world(tmp)
    if prepare is not None:
        prepare(w)
    else:
        w.full()
    for p in sorted(w.ledger.glob(f"{L.GROUP}_*.json")):
        rec = json.loads(p.read_text())
        if rec.get("stage3_copy"):
            w.files(rec["run_id"])
    snap = w.snapshot()
    root, s2_sha = w.repo()
    res = J.run(snap, root, s2_sha)
    judge_sha = judge_out(snap, res)
    if copy_open:
        Sacct(tmp, mp)
        D.copy_open(snap, now=AFTER, head="a" * 40, porcelain="", host="anvil-test")
    js, npz, draws = make_bstar(tmp / "bstar", s2_sha, **(bstar or {}))
    return SimpleNamespace(world=w, snap=snap, root=root, s2_sha=s2_sha, judge_sha=judge_sha, json=js, npz=npz,
                           draws=draws, res=res, tmp=tmp)


@pytest.fixture(scope="module")
def base2(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        return build_q2(tmp_path_factory.mktemp("base2"), mp)


@pytest.fixture
def case2(base2, tmp_path, few):
    snap = tmp_path / base2.snap.name
    shutil.copytree(base2.snap, snap, symlinks=True)
    judge = tmp_path / base2.judge_sha.name
    shutil.copyfile(base2.judge_sha, judge)
    (tmp_path / "bstar").mkdir()
    js, npz = tmp_path / "bstar" / base2.json.name, tmp_path / "bstar" / base2.npz.name
    shutil.copyfile(base2.json, js)
    shutil.copyfile(base2.npz, npz)
    return SimpleNamespace(**dict(vars(base2), snap=snap, judge_sha=judge, json=js, npz=npz, tmp=tmp_path))


def ledger_of(c, rid):
    return json.loads((c.snap / "input" / "ledger" / f"{rid}.json").read_text())


# ============================================================================= sec. 3 and 8.2: the 8-card time

def test_q2_the_8_card_constants_are_sec_3s():
    """Reading 25: delta in [0.0117, 0.0138] s and t8(1x) in [0.1487, 0.1508] s (sec. 3), from the public log's range
    and t(1x) = 1.096 s of the time table."""
    k = D.eight_consts()
    assert close(k["delta_lo_s"], 0.0117) and close(k["delta_hi_s"], 0.0138)
    assert close(k["t8_1x_lo_s"], 0.1487) and close(k["t8_1x_hi_s"], 0.1508) and k["t_1x_s"] == 1.096
    assert D.PUBLIC_8_S == (0.1487, 0.1508)


def test_q2_the_8_card_time_of_a_run_by_hand_with_a_large_c_table(monkeypatch):
    """Reading 26: lower t(B)/8 + delta_lo at every step, upper t(B)/8 + delta_hi from 1x and t8(1x)'s upper below 1x
    (the last step below 1/4x too); probes [c/8, c] at 8.1's probes (c of 10, 20, 40 s: sec. 15's large table)."""
    monkeypatch.setattr(D, "C_TABLE", BIG_C)
    seq = [(2, 1001), (6, 300), (8, 400), (12, 500), (32, 200)]  # 1/4x, between 1/4x and 1x, 1x, between 1x and 2x, 4x
    dn, first = [], 0
    for b, n in seq:
        dn.append(dict(B=b * U, first_step=first, last_step=first + n - 1, n_steps=n))
        first += n
    dn.append(dict(B=U, first_step=first, last_step=first, n_steps=1))  # the last step below 1/4x
    T = sum(d["B"] * d["n_steps"] for d in dn)
    rows, bad = D.rows_from_dn(dn, first + 1, T)
    assert bad == []
    x = dict(rows=rows, problems=[], marks=[], files={}, T=T, n_probes_ledger=None)
    k = D.eight_consts()
    for role, probe in (("adapt_up", True), ("simple", False)):
        t81 = D.run_time(role, x)
        got = D.run_time8(role, x, t81, k)
        lo, hi, tl, th, pl, ph = time8_hand(dn, T, probe=probe, c_table=BIG_C)
        assert got["outcome"] == "出た" and got["reason"] is None
        for key, want in (("lo_s", lo), ("hi_s", hi), ("train_lo_s", tl), ("train_hi_s", th), ("probe_lo_s", pl),
                          ("probe_hi_s", ph)):
            assert close(got[key], want), key
        assert (pl > 0) == probe and close(ph, 8 * pl)
    # the parts by hand once more, step by step: 1/2x-ish B below 1x has upper 0.1508; 1x and above t/8 + 0.0138
    assert close(D.t8_of(6 * U, k)[1], 0.1508) and close(D.t8_of(8 * U, k)[1], 1.096 / 8 + 0.0138)
    assert close(D.t8_of(U, k)[0], (0.297 ** 2 / 0.561) / 8 + 0.0117) and close(D.t8_of(U, k)[1], 0.1508)
    assert close(D.t8_of(12 * U, k)[1], (1.096 + 4 / 8 * (2.159 - 1.096)) / 8 + 0.0138)
    # a run without 8.1's time has 8.1's outcome and reason
    t81 = D.run_time("adapt_up", dict(x, rows=None, problems=["dn_form"]))
    got = D.run_time8("adapt_up", dict(x, rows=None), t81, k)
    assert got["outcome"] == "計算できない（記録の不整合）" and got["reason"] == t81["reason"] and got["lo_s"] is None


def test_q2_the_8_card_time_of_the_fixed_points_the_fastest_and_a_configuration():
    k = D.eight_consts()
    ctx = dict(batches=[131072, 262144, 524288, 1048576], cls={131072: "curve", 262144: "missing", 524288: "curve",
                                                               1048576: "curve"})
    ks = {131072: 4000.0, 524288: 3300.0, 1048576: 1840.0}  # made up so that the least lower and upper differ
    res = dict(fixed={f"fixed_mu0929_B{b}": dict(ln_kstar=_math.log(ks[b]) if b in ks else None)
                      for b in ctx["batches"]})
    fixed, fast = D.fixed_time8(res, "0929", ctx, k)
    want = {b: (ks[b] * t8_hand(b)[0], ks[b] * t8_hand(b)[1]) for b in ks}
    for b, (lo, hi) in want.items():
        f = fixed[f"fixed_mu0929_B{b}"]
        assert close(f["lo_s"], lo) and close(f["hi_s"], hi) and f["outcome"] == "出た"
    assert fixed["fixed_mu0929_B262144"]["outcome"] == "計算できない（K*が点の値で出ない）"
    # the least lower (4,000 x (0.297/8 + 0.0117) = 195.3 at 1/4x) and the least upper (3,300 x 0.1508 = 497.6 at 1x;
    # 1/4x's upper is t8(1x)'s, 4,000 x 0.1508 = 603.2)
    blo = min(want, key=lambda b: want[b][0])
    bhi = min(want, key=lambda b: want[b][1])
    assert (fast["batch_lo"], fast["batch_hi"]) == (blo, bhi) and close(fast["lo_s"], want[blo][0])
    assert close(fast["hi_s"], want[bhi][1]) and (blo, bhi) == (131072, 524288)
    _, none = D.fixed_time8(dict(fixed={"fixed_mu0929_B131072": dict(ln_kstar=None)}), "0929",
                            dict(batches=[131072], cls={131072: "data"}), k)
    assert none["outcome"] == "計算できない（曲線の点がない）" and none["lo_s"] is None
    # a configuration: each end's and part's ln at ln T* on 8.1's xs (T order), the runs' pts in job order
    pts = [dict(run_id="r2", T=3_000_000_000), dict(run_id="r1", T=T1)]
    xs = [_math.log(T1), _math.log(3e9)]
    t8 = {"r1": dict(lo_s=100.0, hi_s=900.0, train_lo_s=80.0, train_hi_s=500.0, probe_lo_s=20.0, probe_hi_s=400.0),
          "r2": dict(lo_s=160.0, hi_s=1300.0, train_lo_s=130.0, train_hi_s=800.0, probe_lo_s=30.0, probe_hi_s=500.0)}
    row = dict(case="a", role="adapt_up", pts=pts, xs=xs, ln_T_star=_math.log(2.2e9))
    ct = dict(outcome="出た", reason=None)
    got = D.config_time8(row, ct, t8)
    f = (_math.log(2.2e9) - xs[0]) / (xs[1] - xs[0])
    for key in D.PARTS8:
        want = _math.exp(_math.log(t8["r1"][key]) + f * (_math.log(t8["r2"][key]) - _math.log(t8["r1"][key])))
        assert close(got[key], want), key
    assert not close(got["train_lo_s"] + got["probe_lo_s"], got["lo_s"])  # the parts' sum is not the whole's
    got = D.config_time8(dict(row, role="simple"), ct, dict(t8, r1=dict(t8["r1"], probe_lo_s=0.0, probe_hi_s=0.0),
                                                            r2=dict(t8["r2"], probe_lo_s=0.0, probe_hi_s=0.0)))
    assert got["probe_lo_s"] == got["probe_hi_s"] == 0.0 and got["marks"] == []
    # reading 40: a role with a probe and a run of none: the probe part null and marked, the whole and training given
    got = D.config_time8(row, ct, dict(t8, r1=dict(t8["r1"], probe_lo_s=0.0, probe_hi_s=0.0)))
    assert got["probe_lo_s"] is None and got["probe_hi_s"] is None and got["marks"] == ["run_without_probe"]
    assert got["lo_s"] is not None and got["train_hi_s"] is not None
    got = D.config_time8(row, dict(outcome="計算できない（T_runが出ないrunがある）", reason="T_runが出ないrun：['r1']"), t8)
    assert got["outcome"] == "計算できない（T_runが出ないrunがある）" and got["reason"] == "T_runが出ないrun：['r1']"
    assert all(got[key] is None for key in D.PARTS8)


# ============================================================================= 8.3 and 8.4

def files_of(steps=None, events=None, clock=None, kinds=None):
    """run_files' form: {name: (data, kind)}."""
    kinds = kinds or {}
    return {"s3_steps.jsonl": (steps, kinds.get("s3_steps.jsonl")), "cbs_events.jsonl": (events, kinds.get(
        "cbs_events.jsonl")), "gpu_clock.csv": (clock, kinds.get("gpu_clock.csv"))}


def test_q2_records_of_a_run_by_hand():
    """Reading 28: the clock is the last line's clock_s; evaluation and start = the ledger's elapsed_s - the clock (not
    the other way); the estimate's seconds the sum of the probe_step lines'; the ledger's fields copied; W."""
    rows = [dict(step=s, read=s * 8 * U, B_actual=8 * U) for s in range(100)]
    x = dict(rows=rows, problems=[], marks=[], files={}, T=800 * U, dn=[])
    s3s = dict(probe_seconds_median=57.25, eval_seconds_total=31.5, n_evals=4, start_seconds=12.0,
               first_step_seconds=40.0, n_probes=2, n_usable=1, n_batch_changes=0, probe_seconds_first=61.0)
    rec = dict(elapsed_s=1000.0, open_fields={"s3_summary.json": s3s})
    steps = [dict(step=s, clock_s=1.0 + s * 2.0) for s in range(100)]
    events = [dict(kind="start"), dict(kind="probe_step", step=10, seconds=58.75), dict(kind="eval", seconds=99.0),
              dict(kind="probe_step", step=20, seconds=57.5)]
    r = D.run_record(x, rec, files_of(steps, events, "x"))
    assert r["clock_s"] == 199.0 and r["eval_and_start_s"] == 1000.0 - 199.0 and r["steps_file"] == "出た"
    assert r["probe_seconds_sum"] == 58.75 + 57.5 and r["n_probe_step_lines"] == 2 and r["events_file"] == "出た"
    for key in D.LEDGER_8_3:
        assert r[key] == s3s[key]
    assert r["W_float"] == 8.0 * U and r["W_outcome"] == "出た" and r["elapsed_s"] == 1000.0
    # a file that cannot be used: its fields ファイルなし（…）, the others given
    for kind, text in D.FILE_KINDS.items():
        r = D.run_record(x, rec, files_of(None, events, None, kinds={"s3_steps.jsonl": kind}))
        assert r["steps_file"] == f"ファイルなし（{text}）" and r["clock_s"] is None and r["eval_and_start_s"] is None
        assert r["probe_seconds_sum"] == 116.25 and r["n_evals"] == 4
        r = D.run_record(x, rec, files_of(steps, None, None, kinds={"cbs_events.jsonl": kind}))
        assert r["events_file"] == f"ファイルなし（{text}）" and r["probe_seconds_sum"] is None and r["clock_s"] == 199.0
    # a last line without a clock and a probe line without seconds: unreadable; no elapsed_s: no sum
    r = D.run_record(x, dict(rec, elapsed_s=None), files_of(steps[:-1] + [dict(step=99)], events[:2] + [
        dict(kind="probe_step", step=30)]))
    assert r["steps_file"] == "ファイルなし（読めない）" and r["events_file"] == "ファイルなし（読めない）"
    r = D.run_record(x, dict(rec, elapsed_s=None), files_of(steps, events))
    assert r["clock_s"] == 199.0 and r["eval_and_start_s"] is None
    r = D.run_record(dict(x, rows=None, problems=["dn_form"]), {}, files_of(steps, events))
    assert r["W_float"] is None and r["W_outcome"] == "計算できない（記録の不整合）" and r["n_probes"] is None


def test_q2_the_file_state_of_each_reason():
    x = dict(marks=[], files={"s3_steps.jsonl": Path("a")})
    inp = dict(used=True, kind="used", missing=[("r", "cbs_events.jsonl")])
    assert D.file_state("r", x, "s3_steps.jsonl", inp) == (Path("a"), None)
    assert D.file_state("r", x, "cbs_events.jsonl", inp) == (None, "missing")
    assert D.file_state("r", x, "gpu_clock.csv", inp) == (None, "not_listed")
    assert D.file_state("r", dict(x, marks=["input2b_source_changed"]), "s3_steps.jsonl", inp)[1] == "source_changed"
    assert D.file_state("r", dict(x, marks=["input2b_steps_differ"]), "s3_steps.jsonl", inp)[1] == "steps_differ"
    assert D.file_state("r", x, "s3_steps.jsonl", dict(inp, used=False, kind="absent"))[1] == "input2b_absent"
    for kind in ("unlisted_file", "steps_differ_2plus", "early"):
        assert D.file_state("r", x, "s3_steps.jsonl", dict(inp, used=False, kind=kind))[1] == "input2b_not_used"


def test_q2_the_interpolated_column_of_a_b_outside_the_table():
    """Reading 29: t(B) of sec. 3 (linear between the neighbours; below 1/4x the extrapolation, marked), rel =
    median / t - 1, flagged when |rel| > 5% with at least 50 kept (the copy's n_kept and median_s); None in the table."""
    assert D.interp_cmp(dict(B=8 * U, median_s=2.0, n_kept=500)) is None
    # 6 x 65,536: t = 0.8285; a median of 0.87 is +5.009% (flagged); the nearer batch's t (1/2x 0.561 or 1x 1.096)
    # would give another flag
    it = D.interp_cmp(dict(B=6 * U, median_s=0.87, n_kept=50))
    assert close(it["t_s"], 0.8285) and close(it["rel_diff"], 0.87 / 0.8285 - 1) and it["flag"] is True
    assert it["extrapolated"] is False and it["outcome"] == "出た"
    assert D.interp_cmp(dict(B=6 * U, median_s=0.87, n_kept=49))["flag"] is False  # fewer than 50 kept
    assert D.interp_cmp(dict(B=6 * U, median_s=0.8285 * 1.0499, n_kept=900))["flag"] is False  # 4.99%: not over
    # 5 x 65,536 (nearer 1/2x): t = 0.561 + 1/4 (1.096 - 0.561) = 0.69475; a median of 0.70 is +0.76% (no flag),
    # against 1/2x's 0.561 it would be +24.8%
    it = D.interp_cmp(dict(B=5 * U, median_s=0.70, n_kept=900))
    assert close(it["t_s"], 0.69475) and it["flag"] is False
    it = D.interp_cmp(dict(B=U, median_s=0.2, n_kept=900))
    assert it["extrapolated"] is True and close(it["t_s"], 0.297 ** 2 / 0.561) and it["flag"] is True
    assert D.interp_cmp(dict(B=3 * U, median_s=None, n_kept=0))["rel_diff"] is None
    assert D.interp_cmp(dict(B=40 * U, median_s=1.0, n_kept=900))["outcome"] == "計算できない（Bが時間の表の外）"


def other_offset():
    """A whole-hour offset that is not this machine's local one on 2026-11-28 (+09:00 unless that is local)."""
    local = datetime(2026, 11, 28, 12, tzinfo=timezone.utc).astimezone().utcoffset()
    return 9 if local != timedelta(hours=9) else 3


def test_q2_the_clock_of_the_flagged_intervals_by_hand():
    """Readings 30 and 44: gpu_clock.csv's time read with the ledger's start_time's offset (never the machine's), the
    2nd and 4th of 4 or 6 columns, lines whose time cannot be read and lines whose 2nd or 4th column is not a number
    skipped and counted apart; the samples between the walls of the interval's first and last steps (both ends in);
    only flagged intervals (the copy's flag or the interpolated column's)."""
    h = other_offset()
    start = datetime(2026, 11, 28, 8, 0, 0, tzinfo=timezone(timedelta(hours=h)))
    wall0 = start.timestamp()
    dn = [dict(B=8 * U, first_step=0, last_step=9, n_steps=10, n_kept=60, median_s=1.2, t_table_s=1.096,
               rel_diff=1.2 / 1.096 - 1, flag=True),  # the copy's flag
          dict(B=6 * U, first_step=10, last_step=19, n_steps=10, n_kept=60, median_s=0.9, t_table_s=None,
               rel_diff=None, flag=False),  # the interpolated column's flag (0.9 / 0.8285 - 1 = 8.6%)
          dict(B=8 * U, first_step=20, last_step=29, n_steps=10, n_kept=60, median_s=1.1, t_table_s=1.096,
               rel_diff=0.0036, flag=False)]  # no flag: Q3
    rows = dn_rows(dn)
    steps = [dict(step=s, wall=wall0 + 10 * s, clock_s=float(s)) for s, _, _ in rows]
    lines = []
    for i, t in enumerate(range(int(wall0) - 2, int(wall0) + 300)):
        sm, pw = 1000 + i, 500.0 + 2 * i
        lines.append(f"{local_time(t, h)}, {sm}, 40, {pw}" + (", 700.0, 0x0000000000000004" if i % 2 else ""))
    lines += ["timestamp, clocks.sm, temperature.gpu, power.draw", "2026/11/28 08:00:61.000, 1, 1, 1",
              f"{local_time(wall0 + 5, h)}, [N/A], 40, 1.0", f"{local_time(wall0 + 6, h)}, 1500, 40",
              f"{local_time(wall0 + 7, h)}, 1500, 40, inf", ""]
    rec = dict(start_time=start.isoformat(), open_fields={"s3_summary.json": dict(dn=dn, dn_flag="yes")})
    x = dict(rows=[dict(step=s, read=r, B_actual=b) for s, r, b in rows], dn=dn, problems=[])
    got = D.run_dn(x, rec, files_of(steps, None, "\n".join(lines)))
    assert got["outcome"] == "出た" and got["dn_flag"] == "yes" and got["offset"] == f"+{h:02d}:00"
    assert (got["n_skipped_time"], got["n_skipped_not_number"]) == (2, 3) and got["n_clock_samples"] == 302
    a, b, c = got["intervals"]
    assert a["marked"] is True and a["interp"] is None and b["marked"] is True and b["interp"]["flag"] is True
    assert c["marked"] is False and c["clock"] is None
    # interval a: walls wall0 .. wall0 + 90: the samples of t = wall0 .. wall0 + 90 (i = 2 .. 92)
    i_lo, i_hi = 2, 92
    assert a["clock"]["n_samples"] == i_hi - i_lo + 1 and a["clock"]["outcome"] == "出た"
    assert a["clock"]["sm_clock_median"] == statistics_median([1000 + i for i in range(i_lo, i_hi + 1)])
    assert a["clock"]["power_median"] == statistics_median([500.0 + 2 * i for i in range(i_lo, i_hi + 1)])
    assert b["clock"]["n_samples"] == 91 and b["clock"]["sm_clock_median"] == 1000 + 2 + 145
    # without an offset in start_time, with no sample between the walls, and without the files
    got = D.run_dn(x, dict(rec, start_time="2026-11-28T08:00:00"), files_of(steps, None, "\n".join(lines)))
    assert got["intervals"][0]["clock"]["outcome"] == "計算できない（ledgerのstart_timeにUTCのoffsetがない）"
    far = [dict(y, wall=y["wall"] + 1e6) for y in steps]
    got = D.run_dn(x, rec, files_of(far, None, "\n".join(lines)))
    assert got["intervals"][0]["clock"]["outcome"] == "計算できない（標本が0）"
    got = D.run_dn(x, rec, files_of(None, None, "\n".join(lines), kinds={"s3_steps.jsonl": "missing"}))
    assert got["intervals"][0]["clock"]["outcome"] == "ファイルなし（copy-openのmissing[]に載っている）"
    got = D.run_dn(x, rec, files_of(steps, None, None, kinds={"gpu_clock.csv": "source_changed"}))
    assert got["intervals"][1]["clock"]["outcome"].startswith("ファイルなし（copy-openの間に元のファイルが変わった")
    assert got["clock_file"].startswith("ファイルなし") and got["intervals"][0]["interp"] is None
    # a run whose dn does not add up: the copy's intervals as they are, nothing computed
    got = D.run_dn(dict(x, rows=None, problems=["dn_tokens_not_T"]), rec, files_of(steps, None, None))
    assert got["outcome"] == "計算できない（記録の不整合）" and len(got["intervals"]) == 3
    assert all(iv["interp"] is None and iv["clock"] is None for iv in got["intervals"])
    got = D.run_dn(dict(x, rows=None, dn=None), dict(rec, open_fields={}), files_of())
    assert got["outcome"] == "計算できない（ledgerにdnがない）" and got["intervals"] == []


def test_q2_the_two_premises_of_gpu_clock_by_hand():
    """Fix 1, G2 (reading 46): for a run whose gpu_clock.csv is usable, the most lines read_clock uses at one read
    second (two lines of one second whose milliseconds differ count 2; the lines skipped by readings 30 and 44 do not
    count) and the earliest used line's time (read with start_time's offset) - start_epoch, marked at 2 or more and
    beyond 60 s either way (exactly 60 is not beyond); null and no mark without the file, the offset or a used line,
    the second also without start_epoch."""
    h = other_offset()
    start = datetime(2026, 11, 28, 8, 0, 0, tzinfo=timezone(timedelta(hours=h)))
    t0 = int(start.timestamp()) + 5
    s0 = start.timestamp() + 0.25  # start_epoch with a fraction (time.time())
    rec = dict(start_time=start.isoformat(), start_epoch=s0)

    def lines(hours=h, extra=()):
        out = ["timestamp, clocks.sm [MHz], temperature.gpu, power.draw [W]"]  # its time cannot be read: skipped
        out += [f"{local_time(t, hours)}, 1980, 50, 600.0" for t in range(t0, t0 + 30)]
        out.insert(4, f"{local_time(t0 + 2, hours)}, 1980, 50, [N/A]")  # skipped: one used line in that second
        return "\n".join(out + list(extra)) + "\n"

    def check(text, r=rec, kind=None):
        got = D.clock_check(r, files_of(None, None, text, kinds={"gpu_clock.csv": kind}))
        return got["clock_rows_per_second_max"], got["clock_first_sample_offset_s"], got["clock_marks"]
    def same(hours=h):  # a second line in the second t0 + 10, 500 ms after the first (the strings differ)
        return f"{local_time(t0 + 10, hours)[:-3]}623, 1785, 50, 680.0"
    assert check(lines()) == (1, t0 - s0, []) and close(t0 - s0, 4.75)
    assert check(lines(extra=[same()])) == (2, t0 - s0, ["clock_rows_same_second"])
    # the time zone taken one hour wrong either way: the node's clock read with start_time's offset
    assert check(lines(hours=h + 1)) == (1, t0 + 3600 - s0, ["clock_first_sample_far"])
    assert check(lines(hours=h - 1)) == (1, t0 - 3600 - s0, ["clock_first_sample_far"])
    assert check(lines(hours=h - 1, extra=[same(h - 1)]))[2] == ["clock_rows_same_second", "clock_first_sample_far"]
    # 60 s off is not beyond 60 (either way); 60.5 s is
    for start_epoch, marks in ((t0 - 60.0, []), (t0 - 60.5, ["clock_first_sample_far"]), (t0 + 60.0, []),
                               (t0 + 60.5, ["clock_first_sample_far"])):
        assert check(lines(), dict(rec, start_epoch=start_epoch)) == (1, t0 - start_epoch, marks)
    # without the file (each kind), without start_time's offset, without a used line; without start_epoch
    for kind in D.FILE_KINDS:
        assert check(None, kind=kind) == (None, None, [])
    assert check(lines(), dict(rec, start_time="2026-11-28T08:00:00")) == (None, None, [])
    assert check("timestamp, clocks.sm\n\n" + f"{local_time(t0, h)}, [N/A], 50, 1.0\n") == (None, None, [])
    assert check(lines(extra=[same()]), dict(rec, start_epoch=None)) == (2, None, ["clock_rows_same_second"])
    assert check(lines(), dict(start_time=rec["start_time"])) == (1, None, [])
    # run_record carries them (records.runs), the 8.3 fields unchanged
    x = dict(rows=[dict(step=0, read=0, B_actual=8 * U)], problems=[], marks=[], files={}, T=8 * U, dn=[])
    r = D.run_record(x, dict(rec, elapsed_s=10.0), files_of([dict(step=0, clock_s=1.0)], [], lines(extra=[same()])))
    assert (r["clock_rows_per_second_max"], r["clock_marks"]) == (2, ["clock_rows_same_second"]) and r["clock_s"] == 1.0


def shift_clock(text, hours=0, twice=False):
    """gpu_clock.csv's lines with the first column moved by hours, or each line once more 500 ms later in its second;
    lines whose time cannot be read are kept as they are."""
    out = []
    for line in text.splitlines():
        f = line.split(",", 1)
        try:
            t = datetime.strptime(f[0].split(".")[0], "%Y/%m/%d %H:%M:%S")
        except ValueError:
            out.append(line)
            continue
        moved = (t + timedelta(hours=hours)).strftime("%Y/%m/%d %H:%M:%S") + ".123," + f[1]
        out += [moved] + ([moved.replace(".123,", ".623,", 1)] if twice else [])
    return "\n".join(out) + "\n"


def put_clock(c, rid, change):
    """Changes a run's gpu_clock.csv of input2b/ and its SHA-256 in manifest2b.json."""
    p = c.snap / "input2b" / "runs" / rid / "gpu_clock.csv"
    p.write_text(change(p.read_text()))
    edit_manifest2b(c.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                       if f["run_id"] == rid and f["name"] == "gpu_clock.csv"])


def test_q2_the_premises_of_gpu_clock_on_a_whole_copy(case2):
    """Fix 1, G2: describe.json's records, time_runs.csv, table_t4.md's lines of the flagged intervals and --precheck's
    marks, on a copy where one run's gpu_clock.csv has two lines in each second, another's times are an hour late and
    the others are as made (one line a second, the first 57 s after start_epoch: Q2World); not in Q1's marks."""
    a, b = copy_ids(case2, "adapt_up")[:2]
    put_clock(case2, a, lambda t: shift_clock(t, twice=True))
    put_clock(case2, b, lambda t: shift_clock(t, hours=1))
    _, _, pre = describe(case2, precheck=True)
    describe(case2)
    d = record(case2)
    want = {rid: (1, 57.0, []) for rid in d["records"]["runs"]}
    want.update({a: (2, 57.0, ["clock_rows_same_second"]), b: (1, 3657.0, ["clock_first_sample_far"])})
    for rid, r in d["records"]["runs"].items():
        assert (r["clock_rows_per_second_max"], r["clock_first_sample_offset_s"], r["clock_marks"]) == want[rid], rid
        assert d["time"]["runs"][rid]["marks"] == [] and not any("clock" in m for m in d["steps"][rid]["marks"])
    rows = {r["run_id"]: r for r in _csv.DictReader(open(case2.snap / "out2b" / "time_runs.csv"))}
    assert (rows[a]["clock_rows_per_second_max"], rows[a]["clock_first_sample_offset_s"], rows[a]["clock_marks"]) == (
        "2", "57.0", "clock_rows_same_second")
    assert (rows[b]["clock_first_sample_offset_s"], rows[b]["clock_marks"]) == ("3657.0", "clock_first_sample_far")
    md = (case2.snap / "out2b" / "table_t4.md").read_text().splitlines()
    head = md.index("### 印のついた区間（写しの印か内挿の欄の印）のSMクロックと電力の中央値")
    flagged = [x for x in md[head + 2:] if x.startswith("- ")][:sum(
        iv["marked"] for x in d["dn"]["runs"].values() for iv in x["intervals"])]
    for x in flagged:
        rid = x[2:].split(" ")[0]
        tail = {a: "（印 clock_rows_same_second）", b: "（印 clock_first_sample_far）"}.get(rid)
        assert (x.endswith(tail) if tail else "（印 clock" not in x), x
    assert {x[2:].split(" ")[0] for x in flagged} >= {a, b}
    marks = next(x for x in pre if x.startswith("印（runと構成")).split("：", 1)[1].split("、")
    assert "clock_first_sample_far 1" in marks and "clock_rows_same_second 1" in marks


def statistics_median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def test_q2_the_first_probes_excess_by_hand(monkeypatch):
    """Reading 31 and 39: the seconds of cbs_events.jsonl's first probe_step line - c(B_probe1) (8.1's first probe's
    B, c of a large table), not the ledger's probe_seconds_first (listed beside it); null without a probe."""
    monkeypatch.setattr(D, "C_TABLE", BIG_C)
    seq = [(8, 250), (16, 1), (2, 993), (32, 40)]
    dn, first = [], 0
    for b, n in seq:
        dn.append(dict(B=b * U, first_step=first, last_step=first + n - 1, n_steps=n))
        first += n
    T = sum(b * n for b, n in seq) * U
    rows, _ = D.rows_from_dn(dn, first, T)
    x = dict(rows=rows, problems=[], marks=[], files={}, T=T, n_probes_ledger=None)
    rec = dict(open_fields={"s3_summary.json": dict(probe_seconds_first=99.0)})
    ev = [dict(kind="start"), dict(kind="eval", seconds=1.0), dict(kind="probe_step", step=250, seconds=23.5),
          dict(kind="probe_step", step=1300, seconds=11.0)]
    t81 = D.run_time("adapt_up", x)
    e = D.run_excess("adapt_up", x, t81, rec, files_of(None, ev, None))
    # the first probe at step 250, B_probe1 = 8 x 65,536 (the step before): c = 10 + 6/6 (20 - 10) = 20.0
    assert e["B_probe1"] == 8 * U and close(e["c_s"], 20.0) and close(e["excess_s"], 3.5)
    assert e["probe_seconds_first"] == 99.0 and e["first_probe_seconds"] == 23.5 and e["outcome"] == "出た"
    for kind in ("missing", "unreadable", "input2b_absent"):
        e = D.run_excess("adapt_up", x, t81, rec, files_of(None, None, None, kinds={"cbs_events.jsonl": kind}))
        assert e["outcome"] == f"ファイルなし（{D.FILE_KINDS[kind]}）" and e["excess_s"] is None
        assert e["probe_seconds_first"] == 99.0
    e = D.run_excess("adapt_up", x, t81, rec, files_of(None, ev[:2], None))
    assert e["outcome"] == "計算できない（cbs_events.jsonlにprobe_stepの行がない）"
    e = D.run_excess("adapt_up", x, t81, rec, files_of(None, [dict(kind="probe_step", step=250)], None))
    assert e["outcome"] == "計算できない（最初のprobe_stepの行のsecondsが数でない）"
    e = D.run_excess("simple", x, D.run_time("simple", x), rec, files_of(None, ev, None))
    assert e["outcome"] == "計算できない（probeがない）" and e["excess_s"] is None and e["probe_seconds_first"] == 99.0
    short = dict(x, rows=rows[:10], T=10 * 8 * U)
    e = D.run_excess("adapt_up", short, D.run_time("adapt_up", short), rec, files_of(None, ev, None))
    assert e["outcome"] == "計算できない（probeがない）" and e["reason"] == "probeが1回もない"
    bad = D.run_time("adapt_up", dict(x, rows=None, problems=["no_dn"]))
    e = D.run_excess("adapt_up", dict(x, rows=None), bad, rec, files_of(None, ev, None))
    assert e["outcome"] == "計算できない（記録の不整合）" and e["excess_s"] is None


def test_q2_the_excess_of_a_configuration_by_hand():
    pts = [dict(run_id="r2", T=3_000_000_000), dict(run_id="r1", T=T1)]
    xs = [_math.log(T1), _math.log(3e9)]
    row = dict(case="a", role="adapt_up", pts=pts, xs=xs, ln_T_star=_math.log(2.2e9))
    times = {"r1": dict(T_run_s=5000.0), "r2": dict(T_run_s=8000.0)}
    ex = {"r1": dict(excess_s=3.0, outcome="出た"), "r2": dict(excess_s=-1.0, outcome="出た")}
    got = D.config_excess(row, dict(outcome="出た", reason=None), times, ex)
    f = (_math.log(2.2e9) - xs[0]) / (xs[1] - xs[0])
    want = _math.log(5003.0) + f * (_math.log(7999.0) - _math.log(5003.0))
    assert close(got["ln_T_time"], want) and close(got["T_time_s"], _math.exp(want)) and got["runs"] == ["r1", "r2"]
    got = D.config_excess(row, dict(outcome="出た", reason=None), times,
                          dict(ex, r2=dict(excess_s=None, outcome="ファイルなし（読めない）")))
    assert got["outcome"] == "計算できない（超過が出ないrunがある）" and "r2：ファイルなし（読めない）" in got["reason"]
    got = D.config_excess(row, dict(outcome="計算できない（2aで場合(b)）", reason="場合b"), times, ex)
    assert got["outcome"] == "計算できない（2aで場合(b)）" and got["T_time_s"] is None


# ============================================================================= sec. 10: the descriptions of D

LN_B0, H_GRID = _math.log(131072), _math.log(2) / 100_000  # 2a's grid, written again


def lnb_hand(i):
    return LN_B0 + i * H_GRID


def nodes_of(points):
    """(grid number, batch, ln K) of {batch: K}, batches powers of 2 from 1/4x."""
    return [(int(round(_math.log2(b / 131072))) * 100_000, b, _math.log(k)) for b, k in sorted(points.items())]


def d_scan(lnk_of, i0, i1, lnT, lnS):
    """3.1's D by hand on every grid number from i0 to i1: max of min(ln T* - t, ln S* - k) (outside) else -max of
    min(t - ln T*, k - ln S*) (inside); None if neither is above 0."""
    best_in = best_out = -_math.inf
    for i in range(i0, i1 + 1, 1):
        k = lnk_of(i)
        t = lnb_hand(i) + k
        best_out = max(best_out, min(lnT - t, lnS - k))
        best_in = max(best_in, min(t - lnT, k - lnS))
    return best_out if best_out > 0 else (-best_in if best_in > 0 else None)


def test_q2_the_candidates_of_the_grid_give_the_whole_grids_d():
    """Sec. 15 (reading 33): Curve.d over the candidates (the points and the grid numbers around b-bar) is the whole
    grid's (full=True), on made-up curves of A + C/b, of the line (sec. 10 (a)) and with losing points (sec. 10 (d))."""
    rng = np.random.default_rng(21)
    n_cases = 0
    for _ in range(12):
        bs = [131072 * 2 ** j for j in range(5)]
        ks = sorted(rng.uniform(1000, 14000, size=5), reverse=True)
        ks[2] *= rng.uniform(0.9, 1.6)  # sometimes a losing point
        pts = dict(zip(bs, ks))
        nodes = nodes_of(pts)
        curves = [J.Curve(J.undominated(nodes), [], set()), D.LineCurve(J.undominated(nodes), [], set()),
                  J.Curve(nodes, [], set())]
        for c in curves:
            if len(c.nodes) < 2:
                continue
            for _ in range(3):
                b = float(np.exp(rng.uniform(np.log(131072), np.log(2097152))))
                k = float(_math.exp(c.ln_k(int((_math.log(b) - LN_B0) / H_GRID))) * np.exp(rng.normal(0, 0.15)))
                lnT, lnS = _math.log(b * k) + rng.normal(0, 0.05), _math.log(k)
                assert c.d(lnT, lnS) == c.d(lnT, lnS, full=True)
                n_cases += 1
    assert n_cases > 80


def test_q2_the_line_d_by_hand_and_not_a_plus_c_over_b():
    """Sec. 10 (a): the points joined by the line in (ln tokens, ln steps) (2a's branch where A <= 0): D by hand on the
    whole grid; the A + C/b curve gives another D."""
    pts = {131072: 12400.0, 524288: 3300.0, 2097152: 1180.0}
    nodes = nodes_of(pts)
    line = D.LineCurve(nodes, [], set())
    ac = J.Curve(nodes, [], set())
    for b in (131072, 524288):
        assert line.ln_k(J.grid_index(b)) == _math.log(pts[b])
    k1, k2 = _math.log(12400.0), _math.log(3300.0)

    def k_line(i):
        if i <= 200_000:
            return k1 + i / 200_000 * (k2 - k1)
        return k2 + (i - 200_000) / 200_000 * (_math.log(1180.0) - k2)
    for lnT, lnS in ((_math.log(0.6 * B1 * 3700), _math.log(3700)), (_math.log(0.3 * B1 * 9000), _math.log(9000))):
        want = d_scan(k_line, 0, 400_000, lnT, lnS)
        got, _, _, kind, _ = J.judge_draw(line, lnT, lnS)
        assert kind is None and close(got, want, 1e-12)
        a, _, _, _, _ = J.judge_draw(ac, lnT, lnS)
        assert abs(a - got) > 1e-4  # A + C/b bows inward: a different D


def test_q2_delta_s_and_delta_t_by_hand():
    """Sec. 10 (b): Δ_S = ln steps* - ln K_C(ln T*), Δ_T = ln T* - ln T_C(ln steps*) on 2a's curve (A + C/b solved on
    the segment, the line where A <= 0); undefined outside the points' tokens or steps; undetermined without a curve,
    with P nan, or on a segment around a point without K*."""
    pts = {131072: 12400.0, 524288: 3300.0, 1048576: 1840.0}
    c = J.Curve(nodes_of(pts), [], set())
    x1, x2, kk1, kk2 = 0.25, 1.0, 12400.0, 3300.0
    A, C = (x2 * kk2 - x1 * kk1) / (x2 - x1), x1 * x2 * (kk1 - kk2) / (x2 - x1)
    T = 1.68e9  # tokens between 1/4x's 1,625,292,800 and 1x's 1,730,150,400
    x = (T / B1 - C) / A
    S = 5000.0
    ds, dt = D.delta_s_t(c, _math.log(T), _math.log(S))
    assert close(ds, _math.log(S) - _math.log(A + C / x), 1e-12)
    xs = C / (S - A)
    assert close(dt, _math.log(T) - _math.log(B1 * (A * xs + C)), 1e-12)
    # on a point exactly: its K and its tokens
    ds, dt = D.delta_s_t(c, _math.log(524288 * 3300.0), _math.log(3300.0))
    assert close(ds, 0.0, 1e-12) and close(dt, 0.0, 1e-12)
    # outside: T below the smallest tokens, S above the largest steps
    ds, dt = D.delta_s_t(c, _math.log(1e9), _math.log(20000.0))
    assert (ds, dt) == (D.UNDEF, D.UNDEF)
    assert D.delta_s_t("kstar", 1.0, 1.0) == (D.UNDET, D.UNDET)
    assert D.delta_s_t(c, _math.nan, 1.0) == (D.UNDET, D.UNDET)
    # a point without K* (gap) between 1/4x and 1x: the segment's solution is undetermined, the other segment's not
    g = J.Curve(nodes_of(pts), [262144], set())
    assert D.delta_s_t(g, _math.log(T), _math.log(S)) == (D.UNDET, D.UNDET)
    ds, dt = D.delta_s_t(g, _math.log(1.8e9), _math.log(2500.0))  # between 1x and 2x
    assert ds not in (D.UNDEF, D.UNDET) and dt not in (D.UNDEF, D.UNDET)
    # after 3.2's 4 every segment is A + C/b with A > 0 (A <= 0: the larger batch beats the smaller and is removed)
    rng = np.random.default_rng(8)
    for _ in range(200):
        und = J.undominated(nodes_of(dict(zip([131072 * 2 ** j for j in range(5)], rng.uniform(800, 15000, 5)))))
        assert all(J.segment(a, b)[0] > 0 for a, b in zip(und, und[1:]))
    # the summary: undefined draws out of the 2.5% rule; the rest's share; marked under 97.5%
    vals = [0.01 * i for i in range(380)] + [D.UNDEF] * 15 + [D.UNDET] * 5
    sm = D.delta_summary(0.5, vals, "x")
    assert (sm["n_undefined"], sm["n_undetermined"], sm["n_rest"]) == (15, 5, 380) and close(sm["share_rest"], 0.95)
    arr = np.array([0.01 * i for i in range(380)] + [np.nan] * 5)
    lo, hi, und = interval_by_hand(arr)
    assert close(sm["lo"], lo) and close(sm["hi"], hi) and sm["marks"] == ["conditional_quantiles"]
    sm = D.delta_summary(D.UNDEF, [0.1] * 390 + [D.UNDEF] * 10, "ln T*が節のtokenの範囲の外")
    assert sm["point"] is None and sm["point_outcome"] == "定義できない（ln T*が節のtokenの範囲の外）" and sm["marks"] == []
    sm = D.delta_summary(D.UNDET, [D.UNDEF] * 4, "x")
    assert sm["lo"] is None and sm["point_outcome"] == "未定" and sm["share_rest"] == 0


def test_q2_dominance_by_hand():
    """Sec. 10 (c): P wins both (T* < tokens and steps* < K*), loses both, or neither, by point; the statement 'no loss
    in both and one or more wins in both' at the point values and its share of the draws (nan: undetermined)."""
    batches = [131072, 262144, 524288]
    ctx = dict(batches=batches, cls={131072: "curve", 262144: "curve", 524288: "curve"},
               idx={b: J.grid_index(b) for b in batches}, point=[_math.log(12000.0), _math.log(6200.0),
                                                                    _math.log(3300.0)])
    T, S = 262144 * 6000.0, 6000.0  # beats 1/2x in both; against 1/4x: fewer tokens, more... neither; 1x: neither
    row = dict(ln_T_star=_math.log(T), ln_steps_star=_math.log(S))
    lnk = np.log(np.array([[12000.0, 6200.0, 3300.0], [12000.0, 5900.0, 3300.0], [12000.0, np.nan, 3300.0],
                           [5000.0, 6200.0, 3300.0]]))
    lnT, lnS = np.full(4, _math.log(T)), np.full(4, _math.log(S))
    got = D.dominance(ctx, row, lnk, lnT, lnS)
    assert got["points"] == {"131072": "どちらでもない", "262144": "両方で勝つ", "524288": "どちらでもない"}
    assert got["holds_point"] is True
    # draw 0 holds; draw 1: 1/2x 5,900 < 6,000 and fewer tokens: no win, no loss: not; draw 2 undetermined; draw 3:
    # 1/4x 5,000 x 131,072 < T and 5,000 < 6,000: P loses both: not
    assert (got["n_holds"], got["n_not"], got["n_undetermined"]) == (1, 2, 1) and got["share_holds"] == 0.25


def lnk_all_points_hand(batches, lnks, i):
    """Sec. 10 (d) written again on the grid numbers i (numpy): ln K through every point, the points' own values on
    them; between two neighbours ln(A + C/x) (x = b / 1x, A = (x2 K2 - x1 K1) / (x2 - x1), C = x1 x2 (K1 - K2) /
    (x2 - x1)) where A > 0, else ln K linear in the grid number (2a's sec. 8: the line where A <= 0)."""
    gi = [int(round(_math.log2(b / 131072))) * 100_000 for b in batches]
    out = np.full(len(i), np.nan)
    for j in range(len(batches) - 1):
        x1, x2, k1, k2 = batches[j] / B1, batches[j + 1] / B1, _math.exp(lnks[j]), _math.exp(lnks[j + 1])
        A, C = (x2 * k2 - x1 * k1) / (x2 - x1), x1 * x2 * (k1 - k2) / (x2 - x1)
        m = (i > gi[j]) & (i < gi[j + 1])
        if A > 0:
            out[m] = np.log(A + C / np.exp(LN_B0 + i[m] * H_GRID - _math.log(B1)))
        else:
            out[m] = lnks[j] + (i[m] - gi[j]) / (gi[j + 1] - gi[j]) * (lnks[j + 1] - lnks[j])
    for g, k in zip(gi, lnks):
        out[i == g] = k
    return out


def d_grid_hand(lnk, i, lnT, lnS):
    """3.1's D by hand over every grid number i (as d_scan, numpy): (D, its grid number), nan if neither side is
    above 0."""
    t = LN_B0 + i * H_GRID + lnk
    v_out, v_in = np.minimum(lnT - t, lnS - lnk), np.minimum(t - lnT, lnk - lnS)
    if v_out.max() > 0:
        return float(v_out.max()), int(i[np.argmax(v_out)])
    return (-float(v_in.max()), int(i[np.argmax(v_in)])) if v_in.max() > 0 else (_math.nan, None)


def test_q2_the_d_without_removing_the_losing_points():
    """Sec. 10 (d): every curve point through 2a's Curve, its A <= 0 segment the line; D of the point values and of
    each draw by hand on the whole grid (as test_q2_the_line_d_by_hand_and_not_a_plus_c_over_b) and the interval of the
    draws (2a's sec. 9) by hand; with a losing point it is not 2a's curve (which drops it)."""
    batches = [131072, 262144, 524288, 1048576]
    ks = [12400.0, 7000.0, 3300.0, 1840.0]  # 1/2x: 262,144 x 7,000 > 524,288 x 3,300 and more steps: loses to 1x
    ctx = dict(batches=batches, cls={b: "curve" for b in batches}, idx={b: J.grid_index(b) for b in batches},
               gaps=[], missing=set(), point=[_math.log(k) for k in ks])
    allp = D.all_points_curve_of(ctx, ctx["point"])
    assert [n[1] for n in allp.nodes] == batches
    assert [n[1] for n in J.curve_of(ctx, ctx["point"]).nodes] == [131072, 524288, 1048576]
    lnT, lnS = _math.log(0.5 * B1 * 6000.0), _math.log(6000.0)
    a = J.judge_draw(allp, lnT, lnS)[0]
    b = J.judge_draw(J.curve_of(ctx, ctx["point"]), lnT, lnS)[0]
    assert a != b
    # the segment 1/2x-1x has A = (1 x 3,300 - 0.5 x 7,000) / 0.5 = -400 <= 0 (the line); the others A > 0
    assert (1.0 * 3300 - 0.5 * 7000) / 0.5 == -400 and (0.5 * 7000 - 0.25 * 12400) > 0 and 2 * 1840 - 3300 > 0
    grid = np.arange(0, 300_001)
    lk = lnk_all_points_hand(batches, ctx["point"], grid)
    k_line_07 = _math.log(7000.0) + _math.log2(1.4) * (_math.log(3300.0) - _math.log(7000.0))  # 0.7x on the line
    assert close(float(lk[J.grid_index(262144) + round(_math.log2(1.4) * 100_000)]), k_line_07, 1e-6)
    lnT7, lnS7 = k_line_07 + 0.04 + _math.log(0.7 * B1), k_line_07 + 0.04  # b-bar 0.7x, on the line's segment
    for t, s in ((lnT, lnS), (lnT7, lnS7)):
        want, _ = d_grid_hand(lk, grid, t, s)
        got, _, _, kind, _ = J.judge_draw(allp, t, s)
        assert kind is None and close(got, want, 1e-12)
    # the draws: ln K* of each point with noise (the 1/2x-1x segment keeps A <= 0 in most), P around b-bar 0.7x
    rng = np.random.default_rng(31)
    n = 60
    lnk = np.log(np.array(ks)) + rng.normal(0.0, 0.02, size=(n, 4))
    lnT_d, lnS_d = lnT7 + rng.normal(0.0, 0.03, n), lnS7 + rng.normal(0.0, 0.03, n)
    lnT_d[7] = np.nan  # an undetermined P
    hand = np.array([np.nan if np.isnan(lnT_d[k]) else d_grid_hand(lnk_all_points_hand(batches, lnk[k], grid), grid,
                                                                   lnT_d[k], lnS_d[k])[0] for k in range(n)])
    n_line = sum(_math.exp(lnk[k, 2]) - 0.5 * _math.exp(lnk[k, 1]) <= 0 for k in range(n))
    assert n_line > n // 2
    got = D.d_record(allp, [D.all_points_curve_of(ctx, lnk[k]) for k in range(n)],
                     dict(ln_T_star=lnT7, ln_steps_star=lnS7), lnT_d, lnS_d)
    lo, hi, und = interval_by_hand(hand)
    assert close(got["D_point"], d_grid_hand(lk, grid, lnT7, lnS7)[0], 1e-12) and got["point_kind"] is None
    assert close(got["lo"], lo, 1e-12) and close(got["hi"], hi, 1e-12) and got["n_undetermined"] == und >= 1
    assert D.all_points_curve_of(ctx, [_math.log(12400.0), _math.nan, 0.0, 0.0]) == "kstar"
    assert D.all_points_curve_of(dict(ctx, cls={131072: "curve", 262144: "data", 524288: "data", 1048576: "data"}),
                                 ctx["point"]) == "F2"


def test_q2_the_interval_of_the_points_only_by_hand():
    """Sec. 10 (e), H5: two neighbouring Bridges-2 points around b-bar (decided once, not per draw); outside, the end on
    b-bar's side and the Anvil fixed batch just beyond it, else the point just inside; cannot without Anvil's point."""
    assert D.interval_pair(300000.0, [131072, 262144, 524288, 1048576], [131072, 262144, 524288])[0] == (
        (262144, 524288), "inside")
    assert D.interval_pair(262144.0, [131072, 262144, 524288], [])[0] == ((262144, 524288), "inside")
    assert D.interval_pair(524288.0, [131072, 262144, 524288], [])[0] == ((262144, 524288), "inside")
    # above the largest point 1x: Anvil's 2x is just beyond; with no Anvil batch beyond, 1/2x (just inside)
    assert D.interval_pair(700000.0, [262144, 524288], [131072, 262144, 524288, 1048576, 2097152])[0] == (
        (524288, 1048576), "outside_next")
    assert D.interval_pair(700000.0, [262144, 524288], [131072, 262144, 524288])[0] == ((262144, 524288),
                                                                                        "outside_inner")
    assert D.interval_pair(100000.0, [262144, 524288], [131072, 262144])[0] == ((131072, 262144), "outside_next")
    assert D.interval_pair(100000.0, [262144], [])[1].startswith("計算できない")
    assert D.interval_pair(100000.0, [], [131072])[1] == "計算できない（Bridges-2の曲線の点がない）"
    assert D.interval_pair(262144.0, [262144], [])[1] == "計算できない（Bridges-2の曲線の点が1つ）"


# ============================================================================= Q2 on a whole made-up copy

def file_clock_hand(dn, T, role):
    """Q2World's s3_steps.jsonl clock by hand: t(B) of each step plus each probe's seconds (c + 1.5, then c + 0.5)."""
    rows = dn_rows(dn)
    idx = probes_by_rule([r for _, r, _ in rows], T) if role in L.PROBE_ROLES else []
    secs = [c_hand(rows[i - 1][2]) + (1.5 if j == 0 else 0.5) for j, i in enumerate(idx)]
    clocks, clock, probe_at = [], 0.0, dict(zip(idx, secs))
    for i, (_, _, B) in enumerate(rows):
        clock += probe_at.get(i, 0.0) + t_hand(B)
        clocks.append(clock)
    return clocks, secs


def b_diff_hand(dn_a, dn_b, T):
    """Reading 34 by hand: the B of each run as a function of x (the tokens before each step's update), |ln B_a - ln
    B_b| integrated between every two neighbouring breakpoints of both, over T."""
    def steps(dn):
        out, x = [], 0
        for v in dn:
            out.append((x, x + v["B"] * v["n_steps"], v["B"]))
            x += v["B"] * v["n_steps"]
        return out
    sa, sb = steps(dn_a), steps(dn_b)
    cuts = sorted({0, T} | {e for _, e, _ in sa + sb if e < T})
    total = 0.0
    for lo, hi in zip(cuts, cuts[1:]):
        Ba = next(B for s, e, B in sa if s <= lo < e)
        Bb = next(B for s, e, B in sb if s <= lo < e)
        total += (hi - lo) * abs(_math.log(Ba) - _math.log(Bb))
    return total / T


def test_q2_describe_on_the_made_up_copy_by_hand(case2, capsys):
    out, files, lines = describe(case2)
    d = record(case2)
    assert list(d)[-len(Q2_KEYS):] == Q2_KEYS and d["scope"] == "Q1+Q2"
    assert d["canonical"]["kind"] == "out/" and d["canonical"]["path"] == "main" and d["canonical"]["compare"] is None
    runs = runs_by_hand(case2, d)
    k = d["time8"]["constants"]
    assert close(k["delta_lo_s"], 0.0117) and close(k["t8_1x_hi_s"], 0.1508)
    assert sorted(d["time_excess"]["runs"]) == sorted(d["records"]["runs"]) == sorted(d["dn"]["runs"]) == runs
    assert sorted(d["time8"]["runs"]) == runs
    for rid in runs:
        rec = ledger_of(case2, rid)
        dn, T, role = rec["open_fields"]["s3_summary.json"]["dn"], rec["tokens"], rec["role_name"]
        lo, hi, tl, th, pl, ph = time8_hand(dn, T, probe=role in L.PROBE_ROLES)
        t8 = d["time8"]["runs"][rid]
        assert close(t8["lo_s"], lo) and close(t8["hi_s"], hi) and close(t8["probe_hi_s"], ph), rid
        # 8.3: the clock of the file, the elapsed - the clock, the probes' seconds
        clocks, secs = file_clock_hand(dn, T, role)
        r = d["records"]["runs"][rid]
        assert close(r["clock_s"], clocks[-1]) and close(r["eval_and_start_s"], MARK_ELAPSED - clocks[-1])
        assert close(r["probe_seconds_sum"], _math.fsum(secs)) and r["n_probe_step_lines"] == len(secs)
        assert r["n_probes"] == len(secs) and r["probe_seconds_median"] == 57.0
        # 8.4: the first probe's excess is 1.5 s (Q2World) with the ledger's probe_seconds_first beside it
        e = d["time_excess"]["runs"][rid]
        if role in L.PROBE_ROLES:
            assert close(e["excess_s"], 1.5) and e["probe_seconds_first"] == 60.0 and e["outcome"] == "出た"
        else:
            assert e["outcome"] == "計算できない（probeがない）" and e["excess_s"] is None
        # 8.4: the copy's dn as it is, the interpolated column flagged (its median 0.5 s is far from t(B)) and the
        # clock between the walls of the flagged intervals
        x = d["dn"]["runs"][rid]
        assert [{kk: iv[kk] for kk in ("B", "first_step", "last_step", "n_kept", "median_s", "flag")}
                for iv in x["intervals"]] == [{kk: v[kk] for kk in ("B", "first_step", "last_step", "n_kept",
                                                                     "median_s", "flag")} for v in dn]
        assert (x["n_skipped_time"], x["n_skipped_not_number"]) == (1, 1) and x["offset"] == "-05:00"
        wall0 = datetime.fromisoformat(rec["start_time"]).timestamp() + 60
        mid = wall0 + clocks[-1] / 2
        for iv, v in zip(x["intervals"], dn):
            it = D.interp_cmp(v)
            if v["B"] in T_TABLE:
                assert iv["interp"] is None and not iv["marked"]
                continue
            t = t_hand(v["B"])
            assert close(iv["interp"]["t_s"], t) and close(iv["interp"]["rel_diff"], 0.5 / t - 1)
            want_flag = v["n_kept"] >= 50 and abs(0.5 / t - 1) > 0.05
            assert iv["interp"]["flag"] is want_flag and it["flag"] is want_flag and iv["marked"] is want_flag
            if not want_flag:
                continue
            lo_w, hi_w = wall0 + clocks[v["first_step"]], wall0 + clocks[v["last_step"]]
            ts = [s for s in range(int(wall0) - 3, int(wall0 + clocks[-1]) + 4) if lo_w <= s <= hi_w]
            assert iv["clock"]["n_samples"] == len(ts) and iv["clock"]["outcome"] == "出た"
            assert iv["clock"]["sm_clock_median"] == statistics_median([1980 if s < mid else 1785 for s in ts])
            assert iv["clock"]["power_median"] == statistics_median([600.0 if s < mid else 680.0 for s in ts])
    # the configurations: 8-card ends at ln T*, the excess's time
    c2a = case2.res["configs"]["adapt_up_mu0929"]
    by_t = sorted(c2a["pts"], key=lambda r: r["T"])
    xs = [_math.log(r["T"]) for r in by_t]
    for key in D.PARTS8:
        ys = [_math.log(d["time8"]["runs"][r["run_id"]][key]) for r in by_t]
        want = ys[0] + (c2a["ln_T_star"] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        assert close(d["time8"]["configs"]["adapt_up_mu0929"][key], _math.exp(want)), key
    ys = [_math.log(d["time"]["runs"][r["run_id"]]["T_run_s"] + 1.5) for r in by_t]
    want = ys[0] + (c2a["ln_T_star"] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    assert close(d["time_excess"]["configs"]["adapt_up_mu0929"]["ln_T_time"], want)
    assert sorted(d["time_excess"]["configs"]) == sorted(f"{r}_mu{lv}" for r in ("adapt_up", "adapt_s1")
                                                         for lv in L.LEVEL_ORDER)
    assert d["time8"]["configs"]["simple_mu0950"]["probe_lo_s"] == 0.0
    # the fixed runs' two fields, the probes and updates by unit in T order
    fixed = [r["run_id"] for r in case2.res["runs"] if r["counted"] and r["fixed"]]
    assert sorted(d["records"]["fixed"]) == sorted(fixed)
    by_unit = d["records"]["by_unit"]["adapt_up_mu0929"]
    assert [x["T"] for x in by_unit] == sorted(x["T"] for x in by_unit) and len(by_unit) == 2
    # 11: the three pairs, sigma-hat_time by hand (the denominator 2 x 3)
    rp = d["replicates"]
    assert rp["n_pairs"] == 3
    dl = []
    for p in rp["pairs"]:
        tr, ta = d["time"]["runs"][p["rep_run_id"]]["T_run_s"], d["time"]["runs"][p["adapt_run_id"]]["T_run_s"]
        assert close(p["dln_T_run"], _math.log(tr) - _math.log(ta))
        dl.append(_math.log(tr) - _math.log(ta))
    assert close(rp["sigma_hat_time"]["value"], _math.sqrt(sum(v * v for v in dl) / 6))
    dw = []
    for p in rp["pairs"]:  # W by hand: the window's tokens / steps of each run's dn
        ws = []
        for rid in (p["rep_run_id"], p["adapt_run_id"]):
            rows = dn_rows(ledger_of(case2, rid)["open_fields"]["s3_summary.json"]["dn"])
            win = [B for _, rd, B in rows if 20 * rd > 3 * T1 and 10 * (T1 - rd) >= T1]
            ws.append(Fraction(sum(win), len(win)))
        assert p["W_rep"] == float(ws[0]) and p["W_1"] == float(ws[1])
        dw.append(_math.log(ws[0]) - _math.log(ws[1]))
        dns = [ledger_of(case2, rid)["open_fields"]["s3_summary.json"]["dn"] for rid in (p["rep_run_id"],
                                                                                         p["adapt_run_id"])]
        assert close(p["B_diff_integral"], b_diff_hand(*dns, T1))
    assert close(rp["sigma_hat_lnW"]["value"], _math.sqrt(sum(v * v for v in dw) / 6)) and any(v != 0 for v in dw)
    assert close(rp["time_over_steps"]["value"], rp["sigma_hat_time"]["value"] / case2.res["sigma"]["sigma_hat_steps"])
    assert rp["residual_sigma"] == {u: c["residual_sigma"] for u, c in case2.res["configs"].items()}
    # 10: every configuration of case (a) with two or more curve points
    assert all(e["outcome"] == "出た" and e["draws"] == "main" for e in d["d_describe"].values())
    # 13: F5's rows are the first-budget runs' constant-B segments
    f5 = list(_csv.DictReader(open(case2.snap / "out2b" / "f5.csv")))
    first = sorted(r["run_id"] for r in case2.res["runs"] if r["counted"] and r["T"] == T1
                   and r["role"] in P.CONFIG_ROLES)
    assert sorted({r["run_id"] for r in f5}) == first and sorted(d["f5"]["runs"]) == first
    for rid in first:
        dn = ledger_of(case2, rid)["open_fields"]["s3_summary.json"]["dn"]
        mine = [r for r in f5 if r["run_id"] == rid]
        reads = [0]
        for v in dn:
            reads.append(reads[-1] + v["B"] * v["n_steps"])
        assert [(int(r["B"]), int(r["first_step"]), int(r["last_step"]), int(r["read_start"]), int(r["read_end"]))
                for r in mine] == [(v["B"], v["first_step"], v["last_step"], reads[i], reads[i + 1])
                                   for i, v in enumerate(dn)]
    assert d["f5"]["after_t_star"] is None and d["f5"]["missing"] == []
    # the console: Q2's counts and the inputs not used; the files
    assert any(x.startswith("Q2（8.2〜8.4・9〜11・13節）") for x in lines)
    assert "Q2で使わなかった入力（runのファイル、名:種類 本数）：なし" in lines
    dnc = list(_csv.DictReader(open(case2.snap / "out2b" / "dn_intervals.csv")))
    assert len(dnc) == sum(len(x["intervals"]) for x in d["dn"]["runs"].values())
    trc = list(_csv.DictReader(open(case2.snap / "out2b" / "time_runs.csv")))
    assert [r["run_id"] for r in trc] == list(d["time"]["runs"])
    assert all(close(float(r["eight_lo_s"]), d["time8"]["runs"][r["run_id"]]["lo_s"]) for r in trc)
    md = (case2.snap / "out2b" / "table_t4.md").read_text()
    for head in ("## 付録の時間の内訳（8.3・8.4節）", "## 較正しないθ（9節、語なし）", "## Dの記述（10節、語なし）",
                 "## 繰り返しの組（11節、記述）", "## 図F5（13節）", "## Q2の注"):
        assert head in md
    assert all(x in md for x in D.T4_NOTES_Q2) and d["t4_notes_q2"] == list(D.T4_NOTES_Q2)


@pytest.mark.parametrize("scene", ["no_input2b", "missing", "source_changed", "steps_differ", "unreadable", "whole"])
def test_q2_a_run_file_that_cannot_be_used_leaves_only_its_fields(case2, scene):
    """Readings 28-31: input2b/ missing or not used as a whole, a file in missing[], source_changed, a run whose
    s3_steps.jsonl differs from its dn, a file that cannot be read: only the fields from that file are ファイルなし
    (null), the others are given; Q1's values are there."""
    rids = copy_ids(case2, "adapt_up")
    a, b = rids[0], rids[1]
    i2 = case2.snap / "input2b"
    if scene == "no_input2b":
        shutil.rmtree(i2)
    elif scene == "missing":
        (i2 / "runs" / a / "cbs_events.jsonl").unlink()
        edit_manifest2b(case2.snap, lambda m: (m.update(files=[f for f in m["files"] if not (
            f["run_id"] == a and f["name"] == "cbs_events.jsonl")]), m["missing"].append(dict(
                run_id=a, name="cbs_events.jsonl", orig="x"))))
    elif scene == "source_changed":
        edit_manifest2b(case2.snap, lambda m: [f.update(source_changed=True) for f in m["files"]
                                               if f["run_id"] == a and f["name"] == "gpu_clock.csv"])
    elif scene in ("steps_differ", "whole"):
        for rid in (a, b) if scene == "whole" else (a,):
            p = i2 / "runs" / rid / "s3_steps.jsonl"
            xs = [json.loads(y) for y in p.read_text().splitlines()]
            xs[3]["read"] += 1
            p.write_text("".join(json.dumps(y) + "\n" for y in xs))
            edit_manifest2b(case2.snap, lambda m, rid=rid, p=p: [f.update(sha256=sha(p)) for f in m["files"]
                                                                if f["run_id"] == rid and f["name"] == "s3_steps.jsonl"])
    else:
        p = i2 / "runs" / a / "cbs_events.jsonl"
        p.write_text("{not json\n")
        edit_manifest2b(case2.snap, lambda m: [f.update(sha256=sha(p)) for f in m["files"]
                                               if f["run_id"] == a and f["name"] == "cbs_events.jsonl"])
    describe(case2)
    d = record(case2)
    r, e, x = d["records"]["runs"][a], d["time_excess"]["runs"][a], d["dn"]["runs"][a]
    kind = {"no_input2b": "input2b/がない", "missing": "copy-openのmissing[]に載っている",
            "source_changed": "copy-openの間に元のファイルが変わった（source_changed）",
            "steps_differ": "このrunのs3_steps.jsonlがdnの列と違う", "unreadable": "読めない",
            "whole": "input2b/全体を使わない"}[scene]
    none = f"ファイルなし（{kind}）"
    clock3 = (r["clock_rows_per_second_max"], r["clock_first_sample_offset_s"], r["clock_marks"])  # fix 1, G2
    if scene in ("missing", "unreadable"):  # cbs_events.jsonl only
        assert r["events_file"] == none and r["probe_seconds_sum"] is None and r["steps_file"] == "出た"
        assert e["outcome"] == none and e["excess_s"] is None and e["probe_seconds_first"] == 60.0
        assert x["clock_file"] == "出た" and clock3 == (1, 57.0, [])
    else:  # all three files of the run
        assert r["steps_file"] == r["events_file"] == none and r["clock_s"] is None
        assert e["outcome"] == none and e["probe_seconds_first"] == 60.0
        assert x["clock_file"] == none and clock3 == (None, None, [])
        assert all(iv["clock"]["outcome"] == none for iv in x["intervals"] if iv["marked"])
    # the others: the ledger's fields, W, 8.2, the dn table and its interpolated column
    assert r["n_probes"] is not None and r["W_float"] is not None and d["time8"]["runs"][a]["outcome"] == "出た"
    assert any(iv["marked"] for iv in x["intervals"]) and d["q"]["0929_muonh_up"]["outcome"] == "出た"
    other = d["records"]["runs"][copy_ids(case2, "simple")[0]]
    assert (other["steps_file"] == "出た") == (scene not in ("no_input2b", "whole"))
    if scene in ("missing", "steps_differ", "unreadable", "source_changed"):
        assert d["records"]["runs"][b]["steps_file"] == "出た"


def nocal_world(w):
    prepare_nocal_and_extrapolated(w)


def test_q2_theta_not_calibrated_by_hand(tmp_path, few):
    """Sec. 9 (reading 32): W of the counted nocal runs (the window value) over b*(0950)'s point value and its draws'
    interval (BS.interval and the guard), and the calibrated run's of the same estimator (W(0950, e))."""
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=nocal_world)
    describe(c)
    d = record(c)
    nc = d["nocal"]
    assert nc["bstar_0950_tokens"] == 524288.0 and nc["note"].startswith("1本ずつなので")
    assert nc["sigma_hat_lnW_reference"]["outcome"] == d["replicates"]["sigma_hat_lnW"]["outcome"]
    for role, cal in (("nocal_up", "adapt_up"), ("nocal_s1", "adapt_s1")):
        e = nc["roles"][role]
        assert e["estimator"] == L.ESTIMATOR_OF[role]
        for key, rl in (("run", role), ("calibrated", cal)):
            x = e[key]
            rid = next(r["run_id"] for r in c.res["runs"] if r["counted"] and r["label"] == f"{rl}_mu0950_T{T1}")
            dn = ledger_of(c, rid)["open_fields"]["s3_summary.json"]["dn"]
            rows = dn_rows(dn)
            win = [B for _, rd, B in rows if 20 * rd > 3 * T1 and 10 * (T1 - rd) >= T1]  # sec. 3's window
            W = Fraction(sum(win), len(win))
            assert x["run_id"] == rid and x["W_float"] == float(W) and x["outcome"] == "出た"
            w = x["w_over_bstar_0950"]
            assert w["point"] == float(W) / 524288.0 and w["point_outcome"] == "出た"
            v = float(W) / c.draws["0950"]
            assert w["interval"]["lo"] == float(np.percentile(v, 2.5)) and w["interval_outcome"] == "出た"
            assert w["interval"]["hi"] == float(np.percentile(v, 97.5))


def test_q2_theta_not_calibrated_without_runs_and_with_b_star_bound_or_failing(tmp_path, few):
    """Sec. 9: b*(0950) at a bound: the point cannot, the interval given; the JSON failing: both cannot; the npz alone:
    the interval cannot. A nocal run 2a did not count gives 2a's why; one without a ledger the unledgered why (41)."""
    def prepare(w):
        prepare_nocal_and_extrapolated(w)
        rid = next(p.stem for p in w.ledger.glob("*nocal_s1*"))
        rec = w.rec(rid)
        TJ.World.write(w, dict(rec, status="failed", diverged=True, final_val_loss=None))
        (w.ledger / f"{next(p.stem for p in w.ledger.glob('*nocal_up*'))}.json").unlink()
        w.submit(77, [f"nocal_up_mu0950_T{T1}"])
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=prepare, copy_open=False, bstar=dict(status={"0950": "below_range"}))
    describe(c)
    d = record(c)
    up, s1 = d["nocal"]["roles"]["nocal_up"]["run"], d["nocal"]["roles"]["nocal_s1"]["run"]
    assert up["outcome"] == "計算できない（2aが数えたrunがない）" and up["reason"].startswith("job 77：t*に待っていた")
    assert s1["outcome"] == "計算できない（2aが数えたrunがない）" and s1["reason"].endswith("：発散")
    cal = d["nocal"]["roles"]["nocal_up"]["calibrated"]["w_over_bstar_0950"]
    assert cal["point"] is None and cal["point_outcome"] == "計算できない（b*が界か未定）"
    assert cal["interval"]["lo"] is not None and d["nocal"]["bstar_0950_tokens"] is None
    shutil.rmtree(c.snap / "out2b")
    describe(c, bstar_json_sha256="0" * 64)
    cal = record(c)["nocal"]["roles"]["nocal_up"]["calibrated"]["w_over_bstar_0950"]
    assert cal["point_outcome"] == cal["interval_outcome"] == "計算できない（b*の入力の照らしに外れた）"
    shutil.rmtree(c.snap / "out2b")
    describe(c, bstar_npz_sha256="0" * 64)
    cal = record(c)["nocal"]["roles"]["nocal_s1"]["calibrated"]["w_over_bstar_0950"]
    assert cal["interval"] is None and cal["interval_outcome"] == "計算できない（b*の入力の照らしに外れた）"
    assert cal["point_outcome"] == "計算できない（b*が界か未定）"


def test_q2_the_repeats_by_hand():
    """Sec. 11 (reading 34): the integral over x (consumed tokens) of |ln B_rep - ln B_1| / T (B constant on each
    step), not over steps; the B changes; sigma-hat over 2 x 3; two pairs only: cannot, with the pairs' as a record."""
    T = 64 * U
    a = [dict(step=s, read=s * 4 * U, B_actual=4 * U) for s in range(8)] + [
        dict(step=8 + s, read=32 * U + s * 8 * U, B_actual=8 * U) for s in range(4)]
    b = [dict(step=s, read=s * 2 * U, B_actual=2 * U) for s in range(16)] + [
        dict(step=16 + s, read=32 * U + s * 16 * U, B_actual=16 * U) for s in range(2)]
    # 0..32U: |ln 4 - ln 2| = ln 2 over 32U; 32U..64U: |ln 8 - ln 16| = ln 2 over 32U: the mean ln 2
    assert close(D.b_diff_integral(a, b, T), _math.log(2))
    c = [dict(step=s, read=s * 2 * U, B_actual=2 * U) for s in range(8)] + [
        dict(step=8 + s, read=16 * U + s * 16 * U, B_actual=16 * U) for s in range(3)]
    # against a: 0..16U ln 2, 16..32U |ln 4 - ln 16| = 2 ln 2, 32..64U |ln 8 - ln 16| = ln 2: (16 + 32 + 32) ln2 / 64
    assert close(D.b_diff_integral(a, c, T), 80 / 64 * _math.log(2))
    assert D.b_changes(a) == [[32 * U, 8 * U]] and D.b_changes(c) == [[16 * U, 16 * U]]
    assert D.b_segments(a) == [(0, 32 * U, 4 * U, 0, 7), (32 * U, 64 * U, 8 * U, 8, 11)]
    st = D.sigma_of([0.01, -0.02, 0.03], 3, "x")
    assert close(st["value"], _math.sqrt((0.0001 + 0.0004 + 0.0009) / 6)) and st["outcome"] == "出た"
    st = D.sigma_of([0.01, -0.02], 3, "3組がそろわない")
    assert st["value"] is None and st["outcome"] == "計算できない（3組がそろわない）"
    assert close(st["partial"]["value"], _math.sqrt(0.0005 / 4)) and st["partial"]["n"] == 2
    assert D.sigma_of([0.01, None, 0.0], 3, "T_runが出ないrunがある")["outcome"] == "計算できない（T_runが出ないrunがある）"


def test_q2_the_repeats_with_two_pairs_and_sigma_hat_steps_0(tmp_path, few):
    def prepare(w):
        w.full()
        (w.ledger / f"{next(p.stem for p in w.ledger.glob('*rep_up_mu0975*'))}.json").unlink()
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=prepare, copy_open=False)
    describe(c)
    rp = record(c)["replicates"]
    assert rp["n_pairs"] == 2 and rp["sigma_hat_time"]["outcome"] == "計算できない（3組がそろわない）"
    assert rp["sigma_hat_lnW"]["outcome"] == "計算できない（3組がそろわない）"
    assert rp["sigma_hat_time"]["partial"]["n"] == 2 and rp["time_over_steps"]["outcome"].startswith("計算できない")
    for p in rp["pairs"]:
        assert close(p["steps_ratio"], p["steps_rep"] / p["steps_1"]) and close(p["W_ratio"], p["W_rep"] / p["W_1"])
        assert close(p["dlnW"], _math.log(p["W_rep"]) - _math.log(p["W_1"]))
    # three pairs (one twice) and sigma-hat_steps 0: sigma-hat_time / sigma-hat_steps is not defined
    pairs = c.res["sigma"]["pairs"] + c.res["sigma"]["pairs"][:1]
    times = {r["run_id"]: dict(T_run_s=1000.0 + i) for i, r in enumerate(c.res["runs"])}
    got = D.replicates_part(dict(c.res, sigma=dict(c.res["sigma"], pairs=pairs, sigma_hat_steps=0.0)), {}, times)
    assert got["sigma_hat_time"]["outcome"] == "出た" and got["time_over_steps"]["outcome"] == "定義できない（σ̂_stepsが0か、ない）"


def test_q2_the_interval_of_the_points_only_is_decided_once_from_the_point_values():
    """Sec. 10 (e): the pair from the point values' b-bar (2^18.5 tokens: between 1/2x and 1x) is used for every draw,
    also for the draws whose own b-bar is between 1x and 2x; D of each draw is 2a's on the curve of that pair."""
    batches = [131072, 262144, 524288, 1048576, 2097152]
    ks = [12400.0, 6250.0, 3300.0, 1840.0, 1180.0]
    ctx = dict(level="0929", batches=batches, cls={b: "curve" for b in batches},
               idx={b: J.grid_index(b) for b in batches}, point=[_math.log(k) for k in ks], gaps=[], missing=set(),
               n_curve=5)
    bstar = dict(json_ok=True, levels={"0929": dict(batches=[(b, "value", k) for b, k in zip(batches, ks)]
                                                    + [(4194304, "lower", 900.0)])})
    bbar = 2 ** 18.5
    S = 4200.0
    row = dict(ln_T_star=_math.log(bbar * S), ln_steps_star=_math.log(S))
    lnT = np.log(np.array([bbar * S, bbar * 4300, 700000.0 * 2600, 800000.0 * 2500, 750000.0 * 2700, bbar * 4100]))
    lnS = np.log(np.array([S, 4300, 2600, 2500, 2700, 4100]))
    lnk = np.tile(np.log(ks), (6, 1))
    lnk[5, 2] = np.nan
    got = D.interval_points(row, ctx, "0929", bstar, lnk, lnT, lnS)
    assert got["outcome"] == "出た" and got["pair"] == [262144, 524288] and got["how"] == "inside"
    assert close(got["bbar_tokens"], bbar) and got["bridges2_points"] == batches
    # the point value's D by hand: the A + C/b curve of the two points on the grid between them
    kk = {262144: 6250.0, 524288: 3300.0}
    want = d_scan(lambda i: _math.log(TJ.curve_k(kk, min(1.0, max(0.5, 2.0 ** (i / 100_000 - 2))))), 100_000, 200_000,
                  row["ln_T_star"], row["ln_steps_star"])
    assert close(got["D_point"], want, 1e-9)
    curve = J.Curve([(100_000, 262144, _math.log(6250.0)), (200_000, 524288, _math.log(3300.0))], [], set())
    Ds = [J.judge_draw(curve, float(lnT[k]), float(lnS[k])) for k in range(5)]
    kinds = {"kstar": 1}
    for x in Ds:
        if x[3] is not None:
            kinds[x[3]] = kinds.get(x[3], 0) + 1
    assert got["kinds"] == kinds and kinds.get("edge", 0) >= 1  # draws whose own b-bar is beyond 1x: not re-paired
    lo, hi, und = interval_by_hand(np.array([x[0] for x in Ds] + [np.nan]))
    assert got["n_undetermined"] == und and (got["lo"] is None) == (lo is None)
    # cannot: b* JSON failing, Anvil without the point (the base level's 4x), one of the two losing
    assert D.interval_points(row, ctx, "0929", dict(json_ok=False, json_reason="x"), lnk, lnT, lnS)[
        "outcome"] == "計算できない（b*の入力の照らしに外れた）"
    ctx4 = dict(ctx, batches=batches[:4], cls={b: "curve" for b in batches[:4]})
    far = dict(row, ln_T_star=_math.log(3e6 * 1300), ln_steps_star=_math.log(1300.0))  # b-bar 3e6: above 4x
    bs4 = dict(json_ok=True, levels={"0929": dict(batches=[(b, "value", k) for b, k in zip(batches, ks)])})
    e = D.interval_points(far, ctx4, "0929", bs4, lnk[:, :4], lnT, lnS)
    assert e["pair"] == [1048576, 2097152] and e["how"] == "outside_inner" and e["outcome"].startswith(
        "計算できない（2097152はAnvilの曲線の点でない")
    bad = dict(ctx, point=[_math.log(12400.0), _math.log(8000.0), _math.log(3300.0), _math.log(1840.0),
                           _math.log(1180.0)])  # 1/2x of 2,097,152,000 tokens loses to 1x
    assert D.interval_points(row, bad, "0929", bstar, lnk, lnT, lnS)["outcome"] == (
        "計算できない（2点の一方が負ける。R2の1の作り方なら、もう1点を足す場面）")
    odd = dict(json_ok=True, levels={"0929": dict(batches=[(393216, "value", 4000.0)])})
    assert D.interval_points(row, ctx, "0929", odd, lnk, lnT, lnS)["outcome"].startswith("計算できない（Bridges-2の曲線：")


def test_q2_the_descriptions_of_d_on_a_whole_copy(case2):
    """Sec. 10 on the made-up copy: (a) and (d) on 2a's draws by hand (2a's judge_draw on the line curve and on every
    curve point), (b) of the point values, (e) of the pair of the point values' b-bar, no word."""
    describe(case2)
    d = record(case2)
    for unit in ("adapt_up_mu0929", "simple_mu0950"):
        e, row = d["d_describe"][unit], case2.res["configs"][unit]
        level = row["level"]
        ctx = J.level_context(level, case2.res["fixed"], case2.res["runs"])
        lnk = case2.res["_draws"][f"fixed_lnk_{level}"]
        lnT, lnS = case2.res["_draws"][f"lnT_{unit}"], case2.res["_draws"][f"lnS_{unit}"]
        assert e["outcome"] == "出た" and "word" not in e
        for item, make in (("a", D.line_curve_of), ("d", D.all_points_curve_of)):
            vals = np.array([J.judge_draw(make(ctx, lnk[k]), float(lnT[k]), float(lnS[k]))[0]
                             for k in range(len(lnT))])
            lo, hi, und = interval_by_hand(vals)
            assert e[item]["n_undetermined"] == und and close(e[item]["lo"], lo) and close(e[item]["hi"], hi), item
        bbar = _math.exp(row["ln_T_star"] - row["ln_steps_star"])
        assert close(e["e"]["bbar_tokens"], bbar)
        p = e["e"]["pair"]
        if e["e"]["how"] == "inside":
            assert p[0] <= bbar < p[1] or (bbar == p[1])
        ps, pt = D.delta_s_t(J.curve_of(ctx, ctx["point"]), row["ln_T_star"], row["ln_steps_star"])
        assert e["b"]["delta_S"]["point"] == (None if isinstance(ps, str) else ps)
        assert e["b"]["delta_S"]["n_draws"] == len(lnT)


def test_q2_made_by_2b_draws_get_no_description_of_d(tmp_path, few):
    """Reading 33 (correction 1): sec. 10 is for case (a) with two or more curve points (2a's draws main or 0013); the
    configurations whose draws 2b made (fewer than two curve points) cannot."""
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=prepare_one_curve_point, copy_open=False)
    describe(c)
    d = record(c)
    for role in P.CONFIG_ROLES:
        e = d["d_describe"][f"{role}_mu0975"]
        assert e["draws"] == "main_made_by_2b" and e["outcome"] == "計算できない（曲線の点が2つ未満）"
        assert all(e[x] is None for x in ("a", "b", "c", "d", "e"))
        assert d["d_describe"][f"{role}_mu0929"]["outcome"] == "出た"
    case_b = [u for u, c2 in d["configs_2a"].items() if c2["case"] != "a"]
    for u in case_b:
        assert d["d_describe"][u]["outcome"].startswith("計算できない（2aで場合(")


# ============================================================================= 2a's canonical copy out_ref/ (21-24, 45)

def write_ref(c, change=None):
    """out_ref/ as the reference implementation writes it (summary.json, ref_detail.json, ref_meta.json); its summary
    is run()'s (sec. 15: made by 2a's run()), changed by change; --judge-sha of the three files."""
    ref = c.snap / "out_ref"
    ref.mkdir()
    summ = json.loads(json.dumps(c.res["summary"], allow_nan=False))
    if change is not None:
        change(summ)
    (ref / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    (ref / "ref_detail.json").write_text("{}\n")
    (ref / "ref_meta.json").write_text(json.dumps(dict(python="3.x")) + "\n")
    c.judge_sha.write_text("".join(f"{sha(c.snap / x)}  {x}\n" for x in D.REF_FILES))


def q1_part(d):
    return {k: d[k] for k in ("q", "q_conclusion", "q_statements", "naganuma", "time", "configs_2a", "steps",
                              "input2b", "constants", "t4_notes")}


@pytest.mark.parametrize("text, match", [
    ("".join(f"{'1' * 64}  {x}\n" for x in D.REF_FILES[:2]), "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.REF_FILES) + f"{'1' * 64}  out/judge.json\n", "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.REF_FILES[:2] + ("out_ref/summary.json",)), "names a path twice"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.REF_FILES[:2] + ("out_ref/other.json",)), "is not the four files"),
    ("".join(f"{'1' * 64}  {x}\n" for x in D.REF_FILES), "out_ref/summary.json is missing or its SHA-256"),
])
def test_q2_judge_sha_of_out_ref_is_its_three_files(case2, text, match):
    """Reading 21: exactly the three lines of out_ref/summary.json, ref_detail.json and ref_meta.json give out_ref/;
    every other form, or a SHA-256 not the file's, stops with nothing written."""
    write_ref(case2)
    case2.judge_sha.write_text(text)
    with pytest.raises(J.JudgeError, match=re.escape(match)):
        describe(case2)
    assert left2b(case2.snap) == []


def test_q2_out_ref_that_agrees_gives_what_out_gives(case2):
    """Readings 22 and 23: run()'s summary agrees with out_ref/summary.json by A.3's compare: Q1 and Q2 are those of
    the canonical out/ (out/ not read: removed here); canonical records the file and its SHA-256."""
    describe(case2)
    want = record(case2)
    shutil.rmtree(case2.snap / "out2b")
    write_ref(case2)
    shutil.rmtree(case2.snap / "out")
    _, _, lines = describe(case2)
    d = record(case2)
    assert q1_part(d) == q1_part(want)
    for key in Q2_KEYS[1:]:
        assert d[key] == want[key], key
    c = d["canonical"]
    assert c["kind"] == "out_ref/" and c["path"] == "main" and c["files"] == {x: sha(case2.snap / x) for x in D.REF_FILES}
    assert c["compare"] == dict(file=D.COMPARE_FILE, sha256=sha(REPO / D.COMPARE_FILE), agree=True, n_differences=0,
                                fields=[], run_error=None)  # fix 1, G1: no field error
    assert d["judge"] == dict(kind="out_ref/", files=c["files"])
    assert any("付録A.3の照らし（checks/11-4d-2a_ref/compare_summaries.py）：合う" in x for x in lines)


def disagree_world(w):
    """The other way's runs: a run that ended after t* (complete), a calibration run (ledger's calibration_run), a run
    marked invalid, a first-budget run of each configuration."""
    w.full()
    w.copy_run("adapt_up", "0975", 2 * T1, 3.25, 9000, end="2026-12-01T03:00:00-05:00")
    # a failed recheck of s1_d0 (version 2) makes 2a take every adapt_s1 run (plan version 1) for a calibration run;
    # the ledger's calibration_run is on one of them only (the mark of the other way comes from the ledger, 45 (d))
    w.recheck("s1_d0", False, version=2)
    rid = next(p.stem for p in w.ledger.glob(f"*adapt_s1_mu0929_T{T1}*"))
    TJ.World.write(w, dict(w.rec(rid), calibration_run=dict(path="/x/recheck_open.json", sha256="0" * 64)))
    w.copy_run("simple", "0950", T1, 3.4, 4100, invalid=True)
    w.fixed_run("0929", 131072, 13000, 3.29, invalid=True)


def test_q2_out_ref_that_does_not_agree_gives_only_what_does_not_depend_on_2a(tmp_path, few, capsys):
    """Readings 24 and 45: the differences' number and fields only (no value); the runs of the ledgers complete by t*
    (not 2a's count), the invalid and calibration runs marked; the runs ended after t* only their number and end time;
    Q1's fields of the same keys with 出さない and null values; no f4_<level>.csv."""
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=disagree_world)
    describe(c)
    want = record(c)
    shutil.rmtree(c.snap / "out2b")
    write_ref(c, lambda s: (s.update(sigma_hat=s["sigma_hat"] + 0.5),
                            s["configs"]["adapt_up_mu0929"].update(word="x9y8z7")))
    _, files, lines = describe(c)
    d = record(c)
    cmp = d["canonical"]["compare"]
    assert d["canonical"]["path"] == "alternative" and cmp["agree"] is False and cmp["n_differences"] == 2
    assert cmp["fields"] == ["sigma_hat", "adapt_up_mu0929.word"]
    texts = [data.decode() for _, data in files] + ["\n".join(lines)]
    for t in texts:  # the difference's values are nowhere
        assert "x9y8z7" not in t and repr(c.res["summary"]["sigma_hat"] + 0.5) not in t
    # the key lists as Q1's (reading 45 (c)), each 出さない with null values
    for key in ("q", "naganuma", "configs_2a"):
        assert list(d[key]) == list(want[key]) and all(v["outcome"] == NOT_SHOWN for v in d[key].values())
    for key in ("fixed", "fastest", "configs"):
        assert list(d["time"][key]) == list(want["time"][key])
        assert all(v["outcome"] == NOT_SHOWN for v in d["time"][key].values())
        assert list(d["time8"][key]) == list(want["time8"][key])
    assert all(v["class"] is None for v in d["time"]["fixed"].values())  # 45 (b)
    assert all(v["case"] is None and v["T_time_s"] is None for v in d["time"]["configs"].values())
    assert all(set(d["q"][k]) == set(want["q"][k]) for k in d["q"])
    assert all(v["N"] is None for v in d["naganuma"].values()) and d["q"]["0929_muonh_up"]["R_point"] is None
    assert list(d["time_excess"]["configs"]) == list(want["time_excess"]["configs"])
    assert d["q_conclusion"] == dict(text=None, counts=None)
    assert not [n for n, _ in files if n.startswith("f4_")]
    # the runs: complete by t* in the ledgers, the invalid and calibration ones in and marked, the late one out
    recs = {r["run_id"]: r for r in L.load_runs(c.snap / "input" / "ledger")}
    late = [rid for rid, r in recs.items() if r["end_time"] == "2026-12-01T03:00:00-05:00"]
    chosen = sorted(rid for rid, r in recs.items() if r["role_name"] in L.COPY_ROLES and r["status"] == "complete"
                    and rid not in late)
    assert sorted(d["time"]["runs"]) == chosen and len(late) == 1
    for key in ("time8", "time_excess", "records", "dn"):
        assert sorted(d[key]["runs"]) == chosen and late[0] not in d[key]["runs"], key
    assert late[0] not in d["steps"] and late[0] not in {r["run_id"] for r in
                                                         _csv.DictReader(open(c.snap / "out2b" / "f5.csv"))}
    a = d["canonical"]["alternative"]
    assert a["after_t_star"] == {"adapt_up_mu0975": dict(n=1, end_times=["2026-12-01T03:00:00-05:00"])}
    assert a["n_after_t_star"] == 1 and d["f5"]["after_t_star"] == a["after_t_star"]
    cal = [rid for rid, r in recs.items() if r.get("calibration_run")]
    inv = [rid for rid, r in recs.items() if r.get("invalid")]
    assert len(cal) == 1 and len(inv) == 2 and a["n_invalid"] == 2 and a["n_calibration"] == 1
    assert d["records"]["runs"][cal[0]]["calibration"] is True and d["f5"]["runs"][cal[0]]["line"] == "dotted"
    simple_inv = next(r for r in inv if "simple" in r)
    assert d["records"]["runs"][simple_inv]["invalid"] is True and d["f5"]["runs"][simple_inv]["line"] == "dashed"
    fixed_inv = next(r for r in inv if "fixed" in r)
    assert d["records"]["fixed"][fixed_inv]["invalid"] is True
    notes = d["f5"]["notes"]
    assert notes[0] == "2aの数え方に依らない（ledgerでcompleteの1本目の予算のrun）。"
    # fix 1, G4: F5's counts are of its first-budget runs (the fixed invalid run is in n_invalid, not in F5)
    assert "図F5に描く1本目の予算のrunのうち、無効の印のあるrun 1本（破線）、較正のrun 1本（点線）。" in notes
    assert "較正のrunの印はledgerのcalibration_runによる（2aの、計画の版による決めとは出どころが別）。" in notes
    assert any("adapt_up_mu0975 1本（2026-12-01T03:00:00-05:00）" in x for x in notes)
    # the per-run values are those of the same runs on the main way (they do not depend on 2a)
    for rid in want["time"]["runs"]:
        assert d["time"]["runs"][rid] == want["time"]["runs"][rid] and d["time8"]["runs"][rid] == want["time8"]["runs"][rid]
        assert d["dn"]["runs"][rid] == want["dn"]["runs"][rid]
    assert d["records"]["runs"][cal[0]]["W_float"] is not None
    for x in ("nocal", "d_describe", "replicates"):
        assert NOT_SHOWN in json.dumps(d[x], ensure_ascii=False)
    out = D.figures(c.snap, now=AFTER, porcelain="", head="e" * 40)
    meta = json.loads((out / "figures.json").read_text())
    assert meta["drawn"] == ["f5.pdf", "f5.png"] and meta["not_drawn"][0]["item"] == "図F4"


def test_q2_out_ref_when_run_stops_takes_the_other_way(tmp_path, few, monkeypatch):
    """Reading 24 (correction 1) and 45 (c): with out_ref/, run() stopping on any exception (not only JudgeError) is
    the other way, its class's name only; the keys are those of a run() that ran (14 fixed units, 3 levels, 9
    configurations, 6 units of the excess); with out/ the same stop stops describe."""
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp)
    describe(c)
    want = record(c)
    shutil.rmtree(c.snap / "out2b")
    real = J.run

    def broken(*a):
        raise ZeroDivisionError("a made-up error of judge with a value 0.123456")
    monkeypatch.setattr(J, "run", broken)
    with pytest.raises(ZeroDivisionError):
        describe(c)
    assert left2b(c.snap) == []
    write_ref(c)
    _, _, pre = describe(c, precheck=True)  # fix 1, G4: run()'s stop, not "違い None"
    assert "A.3の照らし：合わない（run()の止まり ZeroDivisionError）" in pre and "違い None" not in "\n".join(pre)
    _, files, lines = describe(c)
    d = record(c)
    assert d["canonical"]["compare"]["run_error"] == "ZeroDivisionError" and d["canonical"]["path"] == "alternative"
    assert "error" not in d["canonical"]["compare"]  # fix 1, G1
    assert "0.123456" not in "\n".join(lines) + "".join(x.decode() for _, x in files)
    assert len(d["time"]["fixed"]) == 14 and list(d["time"]["fixed"]) == list(want["time"]["fixed"])
    assert list(d["time8"]["fixed"]) == list(want["time8"]["fixed"]) and len(d["time"]["fastest"]) == 3
    assert list(d["naganuma"]) == list(want["naganuma"]) and len(d["time8"]["configs"]) == 9
    assert list(d["time_excess"]["configs"]) == list(want["time_excess"]["configs"])
    assert list(d["q"]) == list(want["q"]) and sorted(d["time"]["runs"]) == sorted(want["time"]["runs"])
    for rid, t in want["time8"]["runs"].items():
        assert d["time8"]["runs"][rid] == t
    monkeypatch.setattr(J, "run", real)
    shutil.rmtree(c.snap / "out2b")
    monkeypatch.setattr(J, "read_base_batches", lambda repo: (_ for _ in ()).throw(J.JudgeError("x")))
    monkeypatch.setattr(J, "run", broken)
    describe(c)
    assert len(record(c)["time"]["fixed"]) == 10  # without the four batches' JSON: the main levels' only


G1_STOP = "A.3の比べが例外で止まった（{}）。out_ref/summary.jsonとcompareの形を確かめる。何も書いていない"
G1_VALUE = "1234.5678"  # in the made-up compare's exception only (no made-up value is this number)


def main_env(c, monkeypatch):
    """describe's command line on the made-up copy (as test_q2_precheck_stops_as_describe_and_counts_the_other_way):
    the clock after t*, a clean tree, a copy of the fake repository with b*'s JSON, the made-up b* files' SHA-256."""
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "9" * 40 + "\n")
    monkeypatch.setattr(D, "BSTAR_JSON_SHA256", sha(c.json))
    monkeypatch.setattr(D, "BSTAR_NPZ_SHA256", sha(c.npz))
    root = c.tmp / "repo"
    shutil.copytree(c.root, root)
    monkeypatch.setattr(J, "REPO", root)
    monkeypatch.setattr(P, "S2_PLAN_SHA256", c.s2_sha)
    shutil.copyfile(c.json, root / D.BSTAR_JSON_FILE)
    return ["describe", str(c.snap), "--judge-sha", str(c.judge_sha), "--bstar-npz", str(c.npz)]


def listing(root):
    """The copy folder's paths and each file's SHA-256 (None for a folder)."""
    return {p: (None if b is None else hashlib.sha256(b).hexdigest()) for p, b in tree(root).items()}


@pytest.mark.parametrize("scene", ["form", "raises"])
def test_q2_out_ref_compare_that_raises_stops_describe_and_precheck(case2, monkeypatch, capsys, scene):
    """Fix 1, G1: an exception while comparing (the JSON of run()'s summary, reading out_ref/summary.json, compare)
    is no disagreement: describe and --precheck stop with exit code 1 and nothing written, the message the fixed words
    and the class's name only (raise ... from None). Scenes: an out_ref/summary.json of another form, and a compare
    whose exception's text holds a value (1234.5678, no made-up value), which is in neither stdout nor stderr."""
    if scene == "form":
        write_ref(case2, lambda s: s.pop("configs"))
        name = "KeyError"
    else:
        write_ref(case2)  # the summary agrees: only compare's exception stops
        fake = case2.tmp / "tools"
        (fake / D.COMPARE_FILE).parent.mkdir(parents=True)
        (fake / D.COMPARE_FILE).write_text(
            f"def compare(j, r):\n    raise ValueError('a made-up difference: judge {G1_VALUE}, ref 1')\n")
        monkeypatch.setattr(D, "TOOL_REPO", fake)
        name = "ValueError"
    before = listing(case2.snap)
    for precheck in (False, True):
        with pytest.raises(J.JudgeError) as e:
            describe(case2, precheck=precheck)
        assert str(e.value) == G1_STOP.format(name) and e.value.__cause__ is None and e.value.__suppress_context__
    assert listing(case2.snap) == before and left2b(case2.snap) == []
    argv = main_env(case2, monkeypatch)
    for extra in ([], ["--precheck"]):
        capsys.readouterr()
        assert D.main(argv + extra) == 1
        got = capsys.readouterr()
        assert got.out == "" and got.err == f"ERROR: JudgeError: {G1_STOP.format(name)}\n"
        assert G1_VALUE not in got.out + got.err
        assert listing(case2.snap) == before


# ============================================================================= --precheck (reading 37, 42)

def test_q2_precheck_writes_nothing_and_prints_words_and_counts_only(case2):
    """Reading 37: describe's checks and computation in memory, nothing written in the copy (no out2b/, no temporary
    folder); lines of fixed words and counts: no value, run_id, path or marker."""
    before = tree(case2.snap)
    out, files, lines = describe(case2, precheck=True)
    assert out is None and tree(case2.snap) == before and left2b(case2.snap) == []
    describe(case2)
    d = record(case2)
    text = "\n".join(lines)
    assert lines[0] == "describe --precheck（spec 11-4d-2b）：何も書いていない" and "正本：out/" in lines
    assert "input2b/：使う" in lines and f"使うrun：{len(d['time']['runs'])}" in lines
    assert f"stepの列の出どころ：dn {len(d['time']['runs'])}、s3_steps.jsonl 0、なし 0" in lines
    assert "b*：json_ok True、npz_ok True、外れの種類 json ok、npz ok" in lines and "2bが作った引きの構成：0" in lines
    for rid in d["time"]["runs"]:
        assert rid not in text and rid.split("_j")[-1] not in text.split("：")[-1]
    for mark in (str(case2.snap), "exp03-step5", MARK_T0_Q, str(MARK_TARGET), MARK_RATIO, str(MARK_ELAPSED)):
        assert mark not in text
    bare = text.replace("8.3・8.4", "").replace("A.3", "").replace("11-4d-2b", "")  # the sections' names
    nums = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", bare)]
    assert all(x == int(x) for x in nums)  # counts only: no fraction anywhere
    values = {repr(v) for t in d["time"]["runs"].values() for v in (t["T_run_s"],)}
    assert not any(v in text for v in values)


def test_q2_precheck_stops_as_describe_and_counts_the_other_way(case2, monkeypatch, capsys):
    (case2.snap / "out2b").mkdir()
    with pytest.raises(J.JudgeError, match="out2b exists"):
        describe(case2, precheck=True)
    (case2.snap / "out2b").rmdir()
    with pytest.raises(J.JudgeError, match="not after t"):
        describe(case2, precheck=True, now=AT_T_STAR)
    write_ref(case2, lambda s: s.update(sigma_hat=1.0))
    shutil.rmtree(case2.snap / "input2b" / "runs" / copy_ids(case2)[0])
    before = tree(case2.snap)
    _, _, lines = describe(case2, precheck=True)
    assert tree(case2.snap) == before
    assert "正本：out_ref/" in lines and "A.3の照らし：合わない（違い 1）" in lines and "道：alternative" in lines
    assert any(x.startswith("input2b/：使わない（種類 listed_file）") for x in lines)
    assert ("代わりの道：t*の後に終わったrun 0（ledgerでcompleteの写しのrunと固定batchのrun）、無効の印のrun 0（t*までに"
            "終わった写しのrunと固定batchのrun）、較正のrun 0（t*までに終わった写しのrun）、end_timeが読めないrun 0（ledgerで"
            "completeの写しのrunと固定batchのrun）") in lines  # fix 1, G4: each count's range
    none = next(x for x in lines if x.startswith("ファイルなし（8.3・8.4"))
    n = len(copy_ids(case2))
    assert f"s3_steps.jsonl:input2b_not_used {n}" in none and f"gpu_clock.csv:input2b_not_used {n}" in none
    # the command line: --precheck prints the lines, writes nothing, exits 0
    monkeypatch.setattr(D, "datetime", Clock)
    monkeypatch.setattr(Clock, "when", AFTER)
    monkeypatch.setattr(J, "git", lambda *x: "" if x[0] == "status" else "9" * 40 + "\n")
    monkeypatch.setattr(D, "BSTAR_JSON_SHA256", sha(case2.json))
    monkeypatch.setattr(D, "BSTAR_NPZ_SHA256", sha(case2.npz))
    root = case2.tmp / "repo"
    shutil.copytree(case2.root, root)
    monkeypatch.setattr(J, "REPO", root)
    monkeypatch.setattr(P, "S2_PLAN_SHA256", case2.s2_sha)
    shutil.copyfile(case2.json, root / D.BSTAR_JSON_FILE)
    capsys.readouterr()
    assert D.main(["describe", str(case2.snap), "--judge-sha", str(case2.judge_sha), "--bstar-npz", str(case2.npz),
                   "--precheck"]) == 0
    assert capsys.readouterr().out.splitlines() == lines and tree(case2.snap) == before
    with pytest.raises(SystemExit):
        D.main(["describe", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--precheck" in help_text and "never before the push of 2 (iv)" in help_text


# ============================================================================= F5, markers and the console

def test_q2_figures_draws_f5(case2):
    describe(case2)
    out = D.figures(case2.snap, now=AFTER, porcelain="", head="e" * 40)
    assert (out / "f5.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and (out / "f5.pdf").read_bytes()[:5] == b"%PDF-"
    meta = json.loads((out / "figures.json").read_text())
    assert meta["drawn"][-2:] == ["f5.pdf", "f5.png"] and meta["not_drawn"] == []
    assert meta["read"]["out2b/f5.csv"] == sha(case2.snap / "out2b" / "f5.csv")
    (case2.snap / "out2b" / "f5.csv").unlink()
    later = D.figures(case2.snap, now=AFTER + timedelta(seconds=1), porcelain="", head="e" * 40)
    meta = json.loads((later / "figures.json").read_text())
    assert "f5.png" not in meta["drawn"] and meta["not_drawn"] == [dict(item="図F5", section="13",
                                                                        reason="out2b/にf5.csvがない")]


def test_q2_f5s_y_axis_names_1x_in_tokens(case2):
    """Fix 1, G4: F5's y is the batch in tokens on a log axis (sec. 13) with its ticks in units of 1x: the axis names
    1x's tokens, the number taken from F5_TICKS (not written in the text)."""
    from matplotlib.figure import Figure
    assert D.F5_YLABEL == "batch (tokens, log; 1× = 524,288)"
    assert D.F5_TICKS[D.F5_TICK_TEXT.index("1×")] == B1 and D.F5_TICK_TEXT[3] == "1×"
    describe(case2)
    seen = []

    class Seen(Figure):
        def savefig(self, path, **kw):
            seen.append(sorted({ax.get_ylabel() for ax in self.axes} - {""}))
            super().savefig(path, **kw)
    rows = list(_csv.DictReader(open(case2.snap / "out2b" / "f5.csv")))
    import matplotlib
    font = D.cjk_font(matplotlib)  # as figures draws it (the notes are Japanese)
    with matplotlib.rc_context({"font.family": [font, "DejaVu Sans"]} if font else {}):
        D.draw_f5(Seen, rows, record(case2)["f5"], case2.tmp / "f5.pdf", case2.tmp / "f5.png")
    assert seen == [["batch (tokens, log; 1× = 524,288)"]] * 2


def d_entry(holds=True, b_point=None):
    """One configuration's sec. 10 record of d_part's form: (a) without D's point value (F1), (d) with one, (b) Δ_S
    without its point value (undefined) and marked, Δ_T with one, (e) without D's point value (edge)."""
    none_d = dict(D_point=None, Q=None, side=None, point_kind="F1", lo=None, hi=None, n_undetermined=400, kinds={})
    some_d = dict(D_point=0.0123, Q=1, side="out", point_kind=None, lo=0.01, hi=0.02, n_undetermined=3, kinds={})
    ds = dict(point=b_point, point_outcome="出た" if b_point is not None else "定義できない（ln T*が節のtokenの範囲の外）",
              n_draws=400, n_undefined=320, n_undetermined=5, n_rest=75, share_rest=0.1875, lo=-0.05, hi=0.04,
              marks=["conditional_quantiles"])
    dt = dict(point=-0.031, point_outcome="出た", n_draws=400, n_undefined=0, n_undetermined=2, n_rest=398,
              share_rest=0.995, lo=-0.04, hi=-0.02, marks=[])
    e = dict(outcome="出た", reason=None, bbar_tokens=1.0, bridges2_points=[], pair=[262144, 524288], how="inside",
             **dict(none_d, point_kind="edge", lo=0.0, hi=0.5, n_undetermined=7))
    return dict(outcome="出た", reason=None, draws="main", marks=[], a=none_d, b=dict(delta_S=ds, delta_T=dt),
                c=dict(points={}, holds_point=holds, n_holds=200, n_not=199, n_undetermined=1, share_holds=0.5),
                d=some_d, e=e)


def test_q2_the_line_of_sec_10_in_table_t4_md_in_words():
    """Fix 1, G4: table_t4.md's line of sec. 10 (describe.json and the CSV unchanged): Δ's outcome when it has no
    point value, the draws' numbers (all, undefined, undetermined) and marks beside each interval; (a), (d), (e) the
    kind when D has no point value; (c) in words, with what holds."""
    def line(**kw):
        d = dict(q2=dict(nocal=dict(roles={}, note="n"), d_describe={"adapt_up_mu0929": d_entry(**kw)},
                         replicates=dict(pairs=[]), f5=dict(notes=[])))
        return next(x for x in D.q2_md(d) if x.startswith("- adapt_up_mu0929"))
    assert line() == (
        "- adapt_up_mu0929（引き main）：(a) 直線のD 点の値なし（F1） 区間なし（未定 400）；(d) 負ける点を除かないD 0.0123 "
        "[0.01, 0.02]（未定 3）；(b) Δ_S 定義できない（ln T*が節のtokenの範囲の外）〔[-0.05, 0.04]、引き 400、定義できない 320、"
        "未定 5、残り 0.1875、印 conditional_quantiles〕、Δ_T -0.031〔[-0.04, -0.02]、引き 400、定義できない 0、未定 2、"
        "残り 0.995、印 -〕；(c) 支配（どの点にも両方で負けず、1点以上に両方で勝つ）：点の値で成り立つ（引きの割合 0.5、"
        "未定 1）；(e) [262144, 524288]（inside）のD 点の値なし（edge） [0, 0.5]（未定 7）")
    assert "：点の値で成り立たない（" in line(holds=False) and "：点の値で未定（" in line(holds=None)
    assert "(b) Δ_S 0.012〔[-0.05, 0.04]、引き 400" in line(b_point=0.012)
    assert "True" not in line() + line(holds=False) and "None" not in line(holds=None)


def test_q2_the_appendix_writes_null_counts_as_a_dash(case2):
    """Fix 1, G4: the appendix's table writes a null count or word (n_evals, n_probes, n_usable, n_batch_changes,
    dn_flag) as '-' as its other columns, never None; the line of sec. 10 of a whole copy in words."""
    describe(case2)
    md = (case2.snap / "out2b" / "table_t4.md").read_text()
    table = md.split("## 付録の時間の内訳（8.3・8.4節）")[1].split("\n### ")[0]
    rows = [x for x in table.splitlines() if x.startswith(f"| {L.GROUP}")]
    assert rows and all("None" not in x for x in rows)
    assert all(x.split("|")[8].strip() == "-・-" for x in rows)  # n_evals and eval_seconds_total are in no made-up ledger
    rec = record(case2)
    rid = next(iter(rec["time"]["runs"]))
    for k in ("n_evals", "n_probes", "n_usable", "n_batch_changes"):
        rec["records"]["runs"][rid][k] = None
    rec["dn"]["runs"][rid]["dn_flag"] = None
    d = dict(times=rec["time"]["runs"], q2={k: rec[k] for k in ("records", "time8", "time_excess", "dn")})
    cells = [x.strip() for x in next(x for x in D.appendix_md(d) if x.startswith(f"| {rid} |")).split("|")]
    assert (cells[8], cells[10], cells[11]) == ("-・-", "-・-・-", "-") and "None" not in "".join(cells)
    lines = [x for x in md.splitlines() if x.startswith("- ") and "（引き main）：(a)" in x]
    assert len(lines) == 9 and all("(c) 支配（どの点にも両方で負けず、1点以上に両方で勝つ）：点の値で" in x
                                   and "、引き 400、定義できない " in x for x in lines)


# ============================================================================= fix 2 (reading 48): no Python words in table_t4.md

PY_WORD = re.compile(r"(?<![A-Za-z0-9_])(None|True|False)(?![A-Za-z0-9_])")  # a lone token, not inside a name


def python_words(md):
    """The lines of table_t4.md with a lone None, True or False."""
    return [x for x in md.splitlines() if PY_WORD.search(x)]


def test_q2_the_flagged_intervals_and_the_counts_by_unit_in_words(case2):
    """Fix 2, H1 and H2 (reading 48): the copy's flag in words (あり, なし, 記録なし for null); the interpolated column:
    none for a B of the time table, its outcome when not computed, else its flag in words with the relative difference;
    the probes, usable points and batch changes by unit '-' when the ledger has none."""
    assert [D.flag_text(v) for v in (True, False, None, "yes")] == ["あり", "なし", "記録なし", "yes"]
    assert D.interp_text(None) == "内挿の欄なし（時間の表にあるB）"
    assert D.interp_text(dict(t_s=None, extrapolated=None, rel_diff=None, flag=None,
                              outcome="計算できない（Bが時間の表の外）")) == "内挿の欄 計算できない（Bが時間の表の外）"
    for flag, word in ((True, "あり"), (False, "なし")):
        assert D.interp_text(dict(t_s=0.8285, extrapolated=False, rel_diff=0.0863, flag=flag, outcome="出た")) == (
            f"内挿の欄の印 {word}（相対差 0.0863）")
    describe(case2)
    rec = record(case2)
    rid = next(iter(rec["dn"]["runs"]))
    ivs = rec["dn"]["runs"][rid]["intervals"]
    base = dict(B=524288, first_step=0, last_step=9, n_steps=10, n_kept=60, median_s=1.2, t_table_s=1.096,
                rel_diff=0.095, marked=True, clock=dict(outcome="計算できない（標本が0）", n_samples=None,
                                                         sm_clock_median=None, power_median=None))
    ivs[:] = [dict(base, flag=True, interp=None), dict(base, flag=None, interp=None),
              dict(base, B=6 * U, flag=False, t_table_s=None, rel_diff=None,
                   interp=dict(t_s=0.8285, extrapolated=False, rel_diff=0.9 / 0.8285 - 1, flag=True, outcome="出た")),
              dict(base, B=40 * U, flag=True, t_table_s=None, interp=dict(
                  t_s=None, extrapolated=None, rel_diff=None, flag=None, outcome="計算できない（Bが時間の表の外）"))]
    unit = next(iter(rec["records"]["by_unit"]))
    for k in ("n_probes", "n_usable", "n_batch_changes"):
        rec["records"]["by_unit"][unit][0][k] = None
    d = dict(times=rec["time"]["runs"], q2={k: rec[k] for k in ("records", "time8", "time_excess", "dn")})
    md = D.appendix_md(d)
    mine = [x for x in md if x.startswith(f"- {rid} B ")]
    head = f"- {rid} B 524288 step 0〜9：写しの印 "
    assert mine == [head + "あり、内挿の欄なし（時間の表にあるB）：計算できない（標本が0）",
                    head + "記録なし、内挿の欄なし（時間の表にあるB）：計算できない（標本が0）",
                    f"- {rid} B 393216 step 0〜9：写しの印 なし、内挿の欄の印 あり（相対差 {D.num_text(0.9 / 0.8285 - 1)}）："
                    "計算できない（標本が0）",
                    f"- {rid} B 2621440 step 0〜9：写しの印 あり、内挿の欄 計算できない（Bが時間の表の外）：計算できない（標本が0）"]
    line = next(x for x in md if x.startswith(f"- {unit}："))
    assert line.split("；")[0].endswith("：probe -、使える点 -、更新 -") and python_words("\n".join(md)) == []


@pytest.mark.parametrize("scene", ["main", "alternative", "no_input2b", "file_missing"])
def test_q2_table_t4_md_has_no_none_true_or_false(case2, scene):
    """Fix 2, H3: table_t4.md of the made-up copy has no lone None, True or False on the main way, the other way,
    without input2b/ and with files of a run missing (listed in missing[])."""
    if scene == "alternative":
        write_ref(case2, lambda s: s.update(sigma_hat=s["sigma_hat"] + 0.5))
    elif scene == "no_input2b":
        shutil.rmtree(case2.snap / "input2b")
    elif scene == "file_missing":
        rid = copy_ids(case2, "adapt_up")[0]
        for name in ("gpu_clock.csv", "s3_steps.jsonl"):
            (case2.snap / "input2b" / "runs" / rid / name).unlink()
            edit_manifest2b(case2.snap, lambda m, name=name: (m.update(files=[f for f in m["files"] if not (
                f["run_id"] == rid and f["name"] == name)]), m["missing"].append(dict(run_id=rid, name=name, orig="x"))))
    describe(case2)
    d = record(case2)
    assert d["canonical"]["path"] == ("alternative" if scene == "alternative" else "main")
    md = (case2.snap / "out2b" / "table_t4.md").read_text()
    assert any("：写しの印 " in x for x in md.splitlines()) and python_words(md) == []


def flagged_kinds_dn(steps):
    """A dn of T1 in `steps` steps with a flagged interval of each kind: a B of the time table flagged by the copy (1x,
    median 1.2 s), a B outside the table flagged by the interpolated column (6 x 65,536, 0.9 s against 0.8285), a B
    beyond the table (40 x 65,536 > 4x) flagged by the copy (made up: the copy compares the table's B only); the rest
    of two multiples of 65,536 around the mean."""
    seq = [(8 * U, 900, 1.2, True), (6 * U, 1000, 0.9, False), (40 * U, 10, 5.0, True)]
    rest_steps = steps - sum(n for _, n, _, _ in seq)
    rest_u = T1 // U - sum(b // U * n for b, n, _, _ in seq)
    lo = rest_u // rest_steps
    n_hi = rest_u - lo * rest_steps  # lo a + (lo + 1) b = rest_u with a + b = rest_steps
    seq += [(lo * U, rest_steps - n_hi, 0.6, False), ((lo + 1) * U, n_hi, 0.8, False)]
    dn, first = [], 0
    for b, n, med, flag in seq:
        t = T_TABLE.get(b)
        dn.append(dict(B=b, first_step=first, last_step=first + n - 1, n_steps=n, n_kept=n - 4, median_s=med,
                       t_table_s=t, rel_diff=None if t is None else med / t - 1, flag=flag))
        first += n
    assert sum(v["B"] * v["n_steps"] for v in dn) == T1 and first == steps and 0 < n_hi < rest_steps
    return dn


def test_q2_table_t4_md_has_no_none_true_or_false_on_a_world_of_odd_runs(tmp_path, few):
    """Fix 2, H3: a world with a run without dn (its steps from input2b/), a run whose dn has a flagged interval of
    each kind (a B of the time table, a B outside it, a B beyond it), a run whose ledger lacks n_probes, n_usable,
    n_batch_changes and dn_flag, and the nocal runs: no lone None, True or False in table_t4.md, on the main way and
    on the other way; the three kinds of flagged intervals and the counts by unit in words."""
    def prepare(w):
        prepare_nocal_and_extrapolated(w)
        label = f"adapt_up_mu0975_T{T1}"
        w.dn_of[label] = flagged_kinds_dn(w.steps[label])
        rid = next(p.stem for p in w.ledger.glob(f"*{label}*"))
        w.write(w.rec(rid))  # DWorld.write makes s3_summary.json of dn_of
        rid = next(p.stem for p in w.ledger.glob(f"*simple_mu0975_T{T1}*"))
        rec = w.rec(rid)
        w.file_rows[rid] = dn_rows(rec["open_fields"]["s3_summary.json"].pop("dn"))
        TJ.World.write(w, rec)
        rid = next(p.stem for p in w.ledger.glob(f"*adapt_s1_mu0950_T{T1}*"))
        rec = w.rec(rid)
        for k in ("n_probes", "n_usable", "n_batch_changes", "dn_flag"):
            rec["open_fields"]["s3_summary.json"].pop(k)
        TJ.World.write(w, rec)
    with pytest.MonkeyPatch.context() as mp:
        # Q2World's files take each step's seconds from t_hand, which has no t beyond 4x: a made-up one for the clock
        mp.setattr(sys.modules[__name__], "t_hand", lambda B, f=t_hand: f(B) if B <= 2097152 else 4.274 * B / 2097152)
        c = build_q2(tmp_path, mp, prepare=prepare)
    for way in ("main", "alternative"):
        if way == "alternative":
            shutil.rmtree(c.snap / "out2b")
            write_ref(c, lambda s: s.update(sigma_hat=s["sigma_hat"] + 0.5))
        describe(c)
        d = record(c)
        md = (c.snap / "out2b" / "table_t4.md").read_text()
        assert d["canonical"]["path"] == way and python_words(md) == [], way
        rid = next(r for r in d["dn"]["runs"] if f"adapt_up_mu0975_T{T1}" in r)
        lines = [x for x in md.splitlines() if x.startswith(f"- {rid} B ")]
        assert any(x.startswith(f"- {rid} B 524288 step ") and "：写しの印 あり、内挿の欄なし（時間の表にあるB）：" in x
                   for x in lines)
        assert any(x.startswith(f"- {rid} B 393216 step ") and "：写しの印 なし、内挿の欄の印 あり（相対差 " in x for x in lines)
        assert any(x.startswith(f"- {rid} B 2621440 step ") and "：写しの印 あり、内挿の欄 計算できない（Bが時間の表の外）："
                   in x for x in lines)
        no_dn = next(r for r in d["steps"] if f"simple_mu0975_T{T1}" in r)
        assert d["steps"][no_dn]["source"] == "s3_steps.jsonl" and d["dn"]["runs"][no_dn]["outcome"] == (
            "計算できない（ledgerにdnがない）")
        assert "：probe -、使える点 -、更新 -" in md and d["nocal"]["roles"]["nocal_up"]


def test_q2_t0_and_calib_open_never_reach_q2s_outputs(case2, capsys):
    """Sec. 15: the markers of t0 and calib_open.json's target are not in dn_intervals.csv, f5.csv, describe.json's
    new fields, fig2b_*/, the console or --precheck's lines."""
    _, _, pre = describe(case2, precheck=True)
    _, files, lines = describe(case2)
    out = D.figures(case2.snap, now=AFTER, porcelain="", head="e" * 40)
    d = record(case2)
    texts = [data.decode() for _, data in files] + ["\n".join(lines), "\n".join(pre)]
    texts += [json.dumps(d[k], ensure_ascii=False) for k in Q2_KEYS]
    texts += [p.read_bytes().decode("latin-1") for p in out.iterdir()]
    for mark in (MARK_T0_Q, str(MARK_TARGET), MARK_RATIO, "8642097531", "97531086420"):
        for t in texts:
            assert mark not in t


# ============================================================================= the remaining branches (step 10)

def test_q2_the_branches_of_the_files_the_clock_and_the_excess(tmp_path):
    """An unreadable gpu_clock.csv (not UTF-8), a start_time that cannot be read, a blank line of gpu_clock.csv, a run
    without a flagged interval, a flagged interval whose steps have no wall, T_run + the excess not above 0."""
    p = tmp_path / "gpu_clock.csv"
    p.write_bytes(b"\xff\xfe not text\n")
    x = dict(marks=[], files={"gpu_clock.csv": p, "s3_steps.jsonl": tmp_path / "none.jsonl"}, rows=None)
    got = D.run_files("r", x, dict(used=True, kind="used", missing=[]))
    assert got["gpu_clock.csv"] == (None, "unreadable") and got["s3_steps.jsonl"] == (None, "unreadable")
    assert D.start_offset(dict(start_time=None)) is None and D.start_offset(dict(start_time="28 Nov")) is None
    samples, bad_time, bad_num = D.read_clock("\n   \n2026/11/28 08:00:00.5, 1980, 50, 600\n\n", timedelta(0))
    assert len(samples) == 1 and (bad_time, bad_num) == (0, 0)
    dn = [dict(B=8 * U, first_step=0, last_step=9, n_steps=10, n_kept=60, median_s=1.1, t_table_s=1.096,
               rel_diff=0.0036, flag=False)]
    rows = [dict(step=s, read=s * 8 * U, B_actual=8 * U) for s in range(10)]
    rec = dict(start_time="2026-11-28T08:00:00-05:00", open_fields={"s3_summary.json": dict(dn=dn, dn_flag="no")})
    got = D.run_dn(dict(rows=rows, dn=dn, problems=[]), rec, files_of([], None, ""))
    assert got["outcome"] == "出た" and got["clock_file"] is None and got["intervals"][0]["clock"] is None
    flagged = [dict(dn[0], flag=True)]
    steps = [dict(step=s, wall=1.0e9 + s) for s in range(1, 10)]  # step 0 has no wall
    got = D.run_dn(dict(rows=rows, dn=flagged, problems=[]), dict(rec, open_fields={"s3_summary.json": dict(
        dn=flagged)}), files_of(steps, None, "2026/11/28 08:00:00, 1, 1, 1\n"))
    assert got["intervals"][0]["clock"]["outcome"] == "計算できない（区間の最初か最後のstepのwallがs3_steps.jsonlにない）"
    row = dict(case="a", role="adapt_up", pts=[dict(run_id="r1", T=T1), dict(run_id="r2", T=3_000_000_000)],
               xs=[_math.log(T1), _math.log(3e9)], ln_T_star=_math.log(2e9))
    got = D.config_excess(row, dict(outcome="出た", reason=None), {"r1": dict(T_run_s=50.0), "r2": dict(T_run_s=90.0)},
                          {"r1": dict(excess_s=-50.0, outcome="出た"), "r2": dict(excess_s=1.0, outcome="出た")})
    assert got["outcome"] == "計算できない（T_run＋超過が0以下のrunがある）"


def test_q2_delta_at_the_first_point_and_e_without_bridges_2_points():
    pts = {131072: 12400.0, 524288: 3300.0, 1048576: 1840.0}
    c = J.Curve(nodes_of(pts), [], set())
    ds, dt = D.delta_s_t(c, J.lnb(0) + _math.log(12400.0), _math.log(12400.0))  # exactly the first point
    assert ds == 0.0 and dt == 0.0
    batches = [131072, 262144]
    ctx = dict(batches=batches, cls={b: "curve" for b in batches}, idx={b: J.grid_index(b) for b in batches},
               point=[_math.log(12400.0), _math.log(6250.0)])
    row = dict(ln_T_star=_math.log(2 ** 17.5 * 9000), ln_steps_star=_math.log(9000.0))
    none = dict(json_ok=True, levels={"0929": dict(batches=[(131072, "lower", 1.0)])})
    got = D.interval_points(row, ctx, "0929", none, np.zeros((2, 2)), np.zeros(2), np.zeros(2))
    assert got["outcome"] == "計算できない（Bridges-2の曲線の点がない）" and got["bridges2_points"] == []


def test_q2_alt_runs_reads_the_ledgers_as_2a_counts_and_lists_unreadable_end_times():
    """Reading 24: complete runs with an end_time by t* only (read with its offset as 2a's count); not complete, no
    run_id of the stage-3 runs, an end_time that cannot be read (listed), after t* (its unit and end time)."""
    def rec(label, job, **kw):
        return dict(dict(run_id=L.run_id_of(label, job), status="complete", end_time=TJ.END, invalid=False,
                         calibration_run=None), **kw)
    recs = [rec(f"adapt_up_mu0929_T{T1}", 5), rec(f"adapt_up_mu0929_T{T1}", 6, status="failed"),
            dict(run_id="other", status="complete"), rec(f"simple_mu0950_T{T1}", 7, end_time="2026-11-28T10:00:00"),
            rec(f"simple_mu0950_T{T1}", 8, end_time="2026-12-01T00:00:00-05:00"),  # t* is 2026-11-30 23:59:59 EST
            rec("fixed_mu0929_B131072_K13000", 9, invalid=True)]
    copy, fixed, after, unread = D.alt_runs(recs)
    assert [r["run_id"] for r in copy] == [recs[0]["run_id"]] and copy[0]["unit"] == "adapt_up_mu0929"
    assert [r["run_id"] for r in fixed] == [recs[5]["run_id"]] and fixed[0]["invalid"] is True
    assert after == {"simple_mu0950": ["2026-12-01T00:00:00-05:00"]} and unread == [recs[3]["run_id"]]


def test_q2_the_other_way_with_input2b_not_used_as_a_whole_and_the_precheck_marks(tmp_path, few):
    """Sec. 5's other way with two runs' s3_steps.jsonl different from their dn (input2b/ not used as a whole, its
    reason's kind), and --precheck counting the runs' and configurations' marks by name."""
    def prepare(w):
        w.full()
        rid = next(p.stem for p in w.ledger.glob("*adapt_s1_mu0929*"))
        TJ.World.write(w, dict(w.rec(rid), open_fields=dict(w.rec(rid)["open_fields"], **{"s3_summary.json": dict(
            w.rec(rid)["open_fields"]["s3_summary.json"], n_probes=99)})))
        (w.ledger / f"{next(p.stem for p in w.ledger.glob('*rep_up_mu0975*'))}.json").unlink()  # no sigma-hat
    with pytest.MonkeyPatch.context() as mp:
        c = build_q2(tmp_path, mp, prepare=prepare)
    for rid in copy_ids(c, "adapt_up")[:2]:
        p = c.snap / "input2b" / "runs" / rid / "s3_steps.jsonl"
        xs = [json.loads(y) for y in p.read_text().splitlines()]
        xs[3]["read"] += 1
        p.write_text("".join(json.dumps(y) + "\n" for y in xs))
        edit_manifest2b(c.snap, lambda m, rid=rid, p=p: [f.update(sha256=sha(p)) for f in m["files"]
                                                        if f["run_id"] == rid and f["name"] == "s3_steps.jsonl"])
    _, _, pre = describe(c, precheck=True)
    assert "input2b/：使わない（種類 steps_differ_2plus）" in pre
    marks = next(x for x in pre if x.startswith("印（runと構成"))
    assert "n_probes_differ 1" in marks and "0.0013だけ（σ̂なし） 9" in marks  # a run's and the configurations'
    write_ref(c, lambda s: s.update(sigma_hat=1.0))
    describe(c)
    d = record(c)
    assert d["canonical"]["path"] == "alternative" and d["input2b"]["used"] is False
    assert d["input2b"]["reason"].startswith("s3_steps.jsonlが2つ以上のrunでdnの列と違う")
    r = d["records"]["runs"][copy_ids(c, "simple")[0]]
    assert r["steps_file"] == "ファイルなし（input2b/全体を使わない）"
