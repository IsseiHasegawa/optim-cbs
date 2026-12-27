"""exp07 part 6 (the request of 2026-12-23, sec. 3, tests 1 to 6): todo1.md revision 4 after stage 1's attempt 1.
Line 1's polar from the float64 SVD, the Drive usage read with the kernel's authentication (notebook 0-2b) and refused
on another account, the summary's earlier test 1 records, the notebook and todo1.md, and stage 1 again with attempt
1's records left on Drive. CPU only, no GPU, no network.

Tests 5 and 6 make attempt 1 with the tools themselves (session, setup, ns5gpu random) on one fake VM and stage 1 again
on another (a new local disk and boot id, the same Drive). setup runs with part 5's fake exp04 fetch_data.py and its
real test-4 child; ns5gpu's GPU child is replaced by a function that writes its out file, and real_dump (gpucheck's
dump, which no run made here) by a fixed dump.

文書のテストは部分17で test_exp07_docs.py に移した
"""
import ast
import builtins
import importlib.util
import inspect
import json
import re
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 5's fake VM, fake exp04 fetch_data.py and records in todo1_run's form
from test_exp07_part5 import BIG, fake_env, fake_fetch, put_session, put_setup  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("todo1_run", "exp07_todo1_run_tool")
TC, C, I = R.TC, R.C, R.I
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")
GT = _load("todo1_gputests", "exp07_todo1_gputests_tool")
T = GT.T


def measured(label, value):
    print(f"MEASURED {label}: {value}")


# ----------------------------------------------------------------------------- test 1: polar_via_svd

@pytest.mark.parametrize("shape", [(384, 384), (1536, 384), (384, 1536)])
def test_01_polar_via_svd_is_the_float64_svd_returned_in_float32(shape, monkeypatch):
    g = torch.Generator().manual_seed(6)
    Cm = torch.randn(*shape, generator=g)
    real_svd, seen = torch.linalg.svd, []

    def svd(A, *args, **kw):
        seen.append((A.dtype, tuple(A.shape), args, kw))
        return real_svd(A, *args, **kw)
    monkeypatch.setattr(torch.linalg, "svd", svd)
    P = T.polar_via_svd(Cm)
    monkeypatch.undo()
    assert seen == [(torch.float64, shape, (), dict(full_matrices=False))]
    assert P.dtype == torch.float32 and P.shape == Cm.shape and Cm.dtype == torch.float32
    dev = (torch.linalg.svdvals(P.double()) - 1).abs().max().item()
    U, _, Vh = real_svd(Cm.double(), full_matrices=False)
    P64 = U @ Vh
    rel = ((P.double() - P64).norm() / P64.norm()).item()
    judge = GT.svd_judge(Cm, P)  # test 1 (b)'s own judge, the same as on the GPU
    measured(f"test 1 polar_via_svd {shape[0]}x{shape[1]}", f"max |sv - 1| {dev:.3e}, rel diff from float64 U V^T "
             f"{rel:.3e}; test 1 (b): max |sv - 1| {judge['max_abs_sv_minus_1']:.3e}, rel <C, P> {judge['rel_diff']:.3e}")
    assert dev <= 1e-6 and rel <= 1e-6
    assert judge["passed"] is True


# ----------------------------------------------------------------------------- test 2: drive_usage

FOLDER = "application/vnd.google-apps.folder"
EMAIL = "someone.part6@example.com"
QUOTA = dict(limit="2199023255552", usage="123456789", usageInDrive="100000000", usageInDriveTrash="2030")
RUN_FOLDER = "exp07-todo1-gpucheck_ns5_mu0950_b524288_s1_a100_a1"
FOLDER_Q = re.compile(r"^'([^']+)' in parents and name = '([^']+)' and mimeType = '" + re.escape(FOLDER)
                      + r"' and trashed = false$")


def folder(fid, name, parent, trashed=False):
    return dict(id=fid, name=name, parents=[parent], mimeType=FOLDER, trashed=trashed)


def file(fid, name, parent, size, trashed=True):
    return dict(id=fid, name=name, parents=[parent], mimeType="application/octet-stream", trashed=trashed,
                size=str(size), trashedTime="2026-12-23T15:00:00.000Z" if trashed else None)


def tree(*, exp07="here"):
    """My Drive with optim-cbs/exp07/todo1/<run>/ (exp07: "here", "trashed", "none", "elsewhere": only under
    My Drive/other/optim-cbs/, or "no-optim": no optim-cbs folder) and trashed files in and out of it."""
    out = [dict(id="root0", name="My Drive", mimeType=FOLDER, trashed=False),
           folder("f-other", "other", "root0"), folder("f-exp04", "exp04", "f-opt")]
    if exp07 != "no-optim":
        out.append(folder("f-opt", "optim-cbs", "root0"))
    if exp07 in ("here", "trashed"):
        out.append(folder("f-exp07", "exp07", "f-opt", trashed=exp07 == "trashed"))
    if exp07 == "elsewhere":
        out += [folder("f-opt2", "optim-cbs", "f-other"), folder("f-exp07", "exp07", "f-opt2")]
    out += [folder("f-todo1", "todo1", "f-exp07"), folder("f-run", RUN_FOLDER, "f-todo1"),
            file("t1", "state.pt", "f-run", 2000), file("t2", "state.pt.part6.tmp", "f-run", 30),
            file("t3", "notes.txt", "f-run", 7), file("t4", "state.pt", "f-exp04", 5000),
            file("t5", "x.tmp", "f-other", 11), file("t6", "state.pt", "f-todo1", 900, trashed=False),
            file("t7", "state.pt", "f-todo1", 400)]
    return out


class _Call:
    def __init__(self, fn):
        self.fn = fn

    def execute(self):
        return self.fn()


class FakeDrive:
    """Drive API v3 as drive_usage uses it: about().get(fields), files().list(q, fields, pageToken, pageSize) with
    q "trashed = true" (two files a page) or a folder by name in a parent, and files().get(fileId, fields). about
    returns the account's e-mail too, whatever fields asks."""

    def __init__(self, files, *, about_error=None, list_error=None):
        self.by_id = {f["id"]: f for f in files}
        self.about_error, self.list_error, self.calls = about_error, list_error, []

    def about(self):
        def get(fields):
            def run():
                self.calls.append(("about.get", fields))
                if self.about_error:
                    raise self.about_error
                return dict(storageQuota=dict(QUOTA), user=dict(emailAddress=EMAIL, displayName="Someone"))
            return _Call(run)
        return SimpleNamespace(get=get)

    def files(self):
        return SimpleNamespace(list=lambda **kw: _Call(lambda: self.list(**kw)),
                               get=lambda **kw: _Call(lambda: self.get(**kw)))

    def list(self, q, fields, pageToken=None, pageSize=100):
        self.calls.append(("files.list", q))
        if self.list_error:
            raise self.list_error
        if q == "trashed = true":
            hits = [f for f in self.by_id.values() if f["trashed"]]
            start = int(pageToken or 0)
            page = [{k: f[k] for k in ("id", "name", "size", "parents", "trashedTime") if k in f}
                    for f in hits[start:start + 2]]
            more = start + 2 < len(hits)
            return dict(files=page, **({"nextPageToken": str(start + 2)} if more else {}))
        m = FOLDER_Q.match(q)
        assert m, q
        parent = "root0" if m.group(1) == "root" else m.group(1)
        return dict(files=[dict(id=f["id"]) for f in self.by_id.values() if f["mimeType"] == FOLDER and not
                           f["trashed"] and f["name"] == m.group(2) and parent in f.get("parents", [])])

    def get(self, fileId, fields):
        self.calls.append(("files.get", fileId))
        f = self.by_id[fileId]
        return {k: f[k] for k in ("name", "parents") if k in f}


def fake_api(monkeypatch, service, build_error=None):
    """googleapiclient.discovery with a build that returns service (or raises build_error); the calls are logged."""
    calls = []

    def build(name, version, **kw):
        calls.append((name, version, kw))
        if build_error:
            raise build_error
        return service
    disc = types.ModuleType("googleapiclient.discovery")
    disc.build = build
    pkg = types.ModuleType("googleapiclient")
    pkg.__path__ = []
    pkg.discovery = disc
    monkeypatch.setitem(sys.modules, "googleapiclient", pkg)
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", disc)
    return calls


def colab_poisoned(monkeypatch):
    """google.colab that fails when anything is taken from it, and a log of every import of it."""
    colab = types.ModuleType("google.colab")
    colab.__getattr__ = lambda name: (_ for _ in ()).throw(AssertionError(f"google.colab.{name} used"))
    google = types.ModuleType("google")
    google.__path__ = []
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    imports, real_import = [], builtins.__import__

    def recording(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("google.colab") or (name == "google" and fromlist and "colab" in fromlist):
            imports.append((name, tuple(fromlist or ())))
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", recording)
    return imports


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


@pytest.fixture
def denv(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(R, "this_gpu", lambda: "a100")
    C.runtime_id(create=True)
    return env


def test_02_drive_usage_reads_with_the_kernels_authentication(denv, monkeypatch):
    """(a) google.colab is not imported, (b) the record holds when, the usage and the trashed state.pt and *.tmp
    under MyDrive/optim-cbs/exp07/ only, nothing naming the account."""
    imports = colab_poisoned(monkeypatch)
    api = FakeDrive(tree())
    builds = fake_api(monkeypatch, api)
    assert R.drive_usage("gpucheck_before", denv.drive) == 0
    # (a) neither imported nor used, and the code imports googleapiclient.discovery alone
    assert imports == []
    body = ast.parse(inspect.getsource(R.drive_usage))
    mods = {n.module for n in ast.walk(body) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(body) if isinstance(n, ast.Import) for a in n.names}
    assert mods == {"googleapiclient.discovery"}
    assert builds == [("drive", "v3", dict(cache_discovery=False))]
    # the order: about.get, the folder check (optim-cbs in My Drive, exp07 in it), then the trash
    assert api.calls[:3] == [
        ("about.get", "storageQuota"),
        ("files.list", f"'root' in parents and name = 'optim-cbs' and mimeType = '{FOLDER}' and trashed = false"),
        ("files.list", f"'f-opt' in parents and name = 'exp07' and mimeType = '{FOLDER}' and trashed = false")]
    # 6 trashed files, 2 a page
    assert [c for c in api.calls[3:] if c[0] == "files.list"] == [("files.list", "trashed = true")] * 3
    # (b) one drivecheck record of this GPU kind, its drive_usage the one entry
    folders = TC.record_folders(denv.drive, "drivecheck", "a100")
    assert [f.name for f in folders] == ["exp07-todo1-drivecheck_a100_a1"]
    text = (folders[0] / "record.json").read_text()
    rec = json.loads(text)
    assert rec["parts"] == {} and rec["status"] == "running" and len(rec["drive_usage"]) == 1
    entry = rec["drive_usage"][0]
    assert set(entry) == {"when", "at", "storage_quota", "trashed"} and entry["when"] == "gpucheck_before"
    assert entry["storage_quota"] == QUOTA
    where = f"My Drive/optim-cbs/exp07/todo1/{RUN_FOLDER}"
    assert entry["trashed"] == dict(count=3, bytes=2430, files=[
        dict(name="state.pt", size=2000, folder=where, trashed_time="2026-12-23T15:00:00.000Z"),
        dict(name="state.pt.part6.tmp", size=30, folder=where, trashed_time="2026-12-23T15:00:00.000Z"),
        dict(name="state.pt", size=400, folder="My Drive/optim-cbs/exp07/todo1",
             trashed_time="2026-12-23T15:00:00.000Z")])
    for value in (EMAIL, "Someone", "root0", "f-opt", "f-exp07"):
        assert value not in text
    # a second reading in the same runtime goes into the same record
    assert R.drive_usage("gpucheck_after", denv.drive) == 0
    rec = C.read_json(folders[0] / "record.json")
    assert [u["when"] for u in rec["drive_usage"]] == ["gpucheck_before", "gpucheck_after"]
    assert imports == []


@pytest.mark.parametrize("where", ["about", "build"])
def test_02_c_the_api_not_allowed_is_a_tool_error_naming_0_2b(denv, monkeypatch, capsys, where):
    """(c) about.get (or build) raising: ToolError with the exception and 0-2b, and the records stay as they were."""
    colab_poisoned(monkeypatch)
    fake_api(monkeypatch, FakeDrive(tree()))
    assert R.drive_usage("gpucheck_before", denv.drive) == 0  # a record there already
    before = snapshot(denv.content / "drive")
    err = RuntimeError("no credentials in this process")
    api = FakeDrive(tree(), about_error=err if where == "about" else None)
    fake_api(monkeypatch, api, build_error=err if where == "build" else None)
    with pytest.raises(C.ToolError) as e:
        R.drive_usage("gpucheck_after", denv.drive)
    msg = str(e.value)
    assert msg == ("Drive APIを読めない（RuntimeError: no credentials in this process）。0-2b（`from google.colab "
                   "import auth; auth.authenticate_user()`）をこのランタイムで、0-2のmountと同じアカウントで実行してから、"
                   "もう一度")
    assert "0-2b" in msg and not isinstance(e.value, C.Refused)
    assert api.calls == ([("about.get", "storageQuota")] if where == "about" else [])
    assert snapshot(denv.content / "drive") == before
    # the command line: exit 1, the message on stderr, no record
    capsys.readouterr()
    assert R.main(["drive", "--when", "gpucheck_after"]) == 1
    assert capsys.readouterr().err == f"ERROR: {msg}\n"
    assert snapshot(denv.content / "drive") == before


def test_02_c_the_folder_check_failing_is_a_tool_error(denv, monkeypatch):
    colab_poisoned(monkeypatch)
    before = snapshot(denv.content / "drive")
    fake_api(monkeypatch, FakeDrive(tree(), list_error=RuntimeError("429 rate limit")))
    with pytest.raises(C.ToolError, match=r"^Drive APIでMyDrive/optim-cbs/exp07を探せない（RuntimeError: 429 rate "
                                          r"limit）$"):
        R.drive_usage("gpucheck_before", denv.drive)
    assert snapshot(denv.content / "drive") == before


@pytest.mark.parametrize("exp07", ["none", "trashed", "elsewhere", "no-optim"])
def test_02_d_another_account_without_exp07_is_refused(denv, monkeypatch, exp07):
    """(d) no MyDrive/optim-cbs/exp07 (not in the trash, directly in My Drive's optim-cbs): ToolError, nothing written
    (the trash is not read either)."""
    colab_poisoned(monkeypatch)
    fake_api(monkeypatch, FakeDrive(tree()))
    assert R.drive_usage("gpucheck_before", denv.drive) == 0
    before = snapshot(denv.content / "drive")
    api = FakeDrive(tree(exp07=exp07))
    fake_api(monkeypatch, api)
    with pytest.raises(C.ToolError) as e:
        R.drive_usage("gpucheck_after", denv.drive)
    assert str(e.value) == ("Drive APIのアカウントにMyDrive/optim-cbs/exp07がない。0-2のmountと同じアカウントで0-2bを"
                            "実行する")
    assert ("files.list", "trashed = true") not in api.calls and not any(c[0] == "files.get" for c in api.calls)
    assert snapshot(denv.content / "drive") == before


# ----------------------------------------------------------------------------- tests 5 and 6: stage 1 again

WORST1 = dict(ns5=3.5e-7, ns5_compiled=3.5e-7, svd_sv=8.9e-5, svd_rel=5.9e-5)  # attempt 1's, as recorded on Colab
WORST2 = dict(ns5=3.5e-7, ns5_compiled=3.5e-7, svd_sv=3.6e-8, svd_rel=2.0e-8)
DUMP = dict(path="/content/exp07_runs/x/dump_step109.pt", sha256="d" * 64,
            run_id="exp07-todo1-gpucheck_ns5_mu0950_b524288_s1_a100_a1", mirror_row={})


def ns5_child(monkeypatch, passed, worst):
    """ns5gpu's GPU child replaced: writes its out file with passed and worst; every other command runs."""
    real_run, calls = R.subprocess.run, []

    def run(cmd, **kw):
        if str(R.GPUTESTS) not in cmd:
            return real_run(cmd, **kw)
        part = cmd[cmd.index("--part") + 1]
        calls.append(part)
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(dict(
            part=part, passed=passed, worst=worst, precision=dict(float32_matmul_precision="highest", passed=True))))
        return SimpleNamespace(returncode=0 if passed else 1, stdout="", stderr="")
    monkeypatch.setattr(R.subprocess, "run", run)
    return calls


def ns5gpu(monkeypatch, part, passed, worst):
    with monkeypatch.context() as m:
        calls = ns5_child(m, passed, worst)
        m.setattr(R, "real_dump", lambda drive: dict(DUMP))
        code = R.ns5gpu(part, TC.default_drive())
    assert calls == [part]
    return code


def new_vm(tmp_path, monkeypatch, name, boot):
    """Another VM: a new local disk (/content) holding only the mounted Drive, moved over from the last one, and a
    new boot id; returns its Drive folder."""
    old = TC.mount_point()
    content = tmp_path / name
    content.mkdir()
    shutil.move(str(old), str(content / "drive"))
    bootf = tmp_path / f"boot_id_{name}"
    bootf.write_text(boot + "\n")
    monkeypatch.setenv("EXP07_CONTENT", str(content))
    monkeypatch.setenv("EXP07_BOOT_ID_FILE", str(bootf))
    assert C.runtime_id() is None and C.boot_id() == boot and TC.drive_mounted()
    return TC.default_drive()


def attempt1(tmp_path, monkeypatch):
    """Stage 1's attempt 1 on its VM: session (311.03 at the start), setup (test 4 passed), ns5gpu random failed
    (line 1's SVD), the session closed at 309.01."""
    env = fake_env(monkeypatch, tmp_path)
    fake_fetch(monkeypatch, tmp_path, BIG)
    s1 = R.session_begin(env.drive, "311.03", "2026-12-23T09:59:00-05:00")
    rec = R.setup(env.drive)
    assert rec["status"] == "complete" and rec["test4"]["passed"] is True, rec.get("traceback")
    assert rec["record_id"] == "exp07-todo1-setup_a100_a1" and rec["session_id"] == s1["session_id"]
    assert ns5gpu(monkeypatch, "random", False, WORST1) == 1
    R.session_end(env.drive, "309.01")
    return env, s1


def records_of(drive):
    return {p.name: (p / "record.json").read_bytes() for p in sorted(Path(drive).glob(f"{I.PREFIX}*_a*"))
            if (p / "record.json").exists()}


def test_06_stage_1_again_with_attempt_1_left_on_drive(tmp_path, monkeypatch):
    """The request's sec. 1.6, 1 and 2: on a new VM a session opens, its setup (a2) passes setup_problems without
    setup_a100_a1 (another boot id), ns5gpu random makes a2 and real writes into a2, not a1."""
    env1, s1 = attempt1(tmp_path, monkeypatch)
    one = records_of(env1.drive)
    assert sorted(one) == ["exp07-todo1-ns5gpu_a1", "exp07-todo1-setup_a100_a1"]
    a1 = json.loads(one["exp07-todo1-ns5gpu_a1"])
    assert set(a1["parts"]) == {"random"} and a1["parts"]["random"]["passed"] is False
    assert a1["parts"]["random"]["result"]["worst"] == WORST1
    drive = new_vm(tmp_path, monkeypatch, "content2", "boot-a100-redo")
    # 1. a new session opens (attempt 1's is closed); this VM has a new runtime id
    assert R.setup_problems(drive) == [f"{TC.reserved_json_local()} does not exist: run setup in this runtime"]
    s2 = R.session_begin(drive, "309.01", "2026-12-23T11:00:00-05:00")
    assert s2["session_id"] != s1["session_id"] and s2["runtime_id"] != s1["runtime_id"]
    assert [s["session_id"] for s in TC.open_sessions(drive)] == [s2["session_id"]]
    rec = R.setup(drive)
    assert rec["status"] == "complete" and rec["record_id"] == "exp07-todo1-setup_a100_a2", rec.get("traceback")
    assert rec["boot_id"] == "boot-a100-redo" and rec["test4"]["passed"] is True
    assert R.setup_problems(drive) == []
    # setup_a100_a1 (complete, test 4 passed) is not this machine's: without a2 nothing may start here
    a2_dir = Path(drive) / rec["record_id"]
    shutil.move(str(a2_dir), str(tmp_path / "a2_aside"))
    assert R.setup_problems(drive) == ["no complete setup record of this machine"]
    shutil.move(str(tmp_path / "a2_aside"), str(a2_dir))
    assert R.setup_problems(drive) == []
    # 2. ns5gpu random makes a2, real writes into a2 (the latest without real), not a1
    assert ns5gpu(monkeypatch, "random", True, WORST2) == 0
    assert [f.name for f in TC.record_folders(drive, "ns5gpu")] == ["exp07-todo1-ns5gpu_a1", "exp07-todo1-ns5gpu_a2"]
    assert ns5gpu(monkeypatch, "real", True, WORST2) == 0
    assert [f.name for f in TC.record_folders(drive, "ns5gpu")] == ["exp07-todo1-ns5gpu_a1", "exp07-todo1-ns5gpu_a2"]
    a2 = TC.latest_record(drive, "ns5gpu")
    assert a2["record_id"] == "exp07-todo1-ns5gpu_a2" and set(a2["parts"]) == {"random", "real"}
    assert a2["status"] == "complete" and a2["boot_id"] == "boot-a100-redo" and a2["parts"]["real"]["dump"] == DUMP
    assert all(a2["parts"][p]["passed"] is True for p in ("random", "real"))
    # attempt 1's records are as they were, byte for byte
    now = records_of(drive)
    assert {k: now[k] for k in one} == one


def test_05_the_summary_judges_test_1_by_the_latest_and_lists_attempt_1(tmp_path, monkeypatch):
    """The request's sec. 1.6, 3: test 1 by ns5gpu_a2's random and real, earlier holds ns5gpu_a1's random (passed
    False), the units used count attempt 1's 2.02, and 測ること 6 holds for attempt 1's closed session."""
    env1, s1 = attempt1(tmp_path, monkeypatch)
    # the summary after attempt 1 alone: random failed, real not yet, nothing earlier
    t1 = K.test1(env1.drive)
    assert t1["random"]["record"] == "exp07-todo1-ns5gpu_a1" and t1["random"]["passed"] is False
    assert t1["real"] == K.NOT_YET and t1["passed"] is False and t1["earlier"] == []
    md = K.markdown(K.summarize(env1.drive))
    assert "\n  - 前の試行: なし\n" in md
    drive = new_vm(tmp_path, monkeypatch, "content2", "boot-a100-redo")
    s2 = R.session_begin(drive, "309.01", "2026-12-23T11:00:00-05:00")
    assert R.setup(drive)["status"] == "complete"
    assert ns5gpu(monkeypatch, "random", True, WORST2) == 0
    assert ns5gpu(monkeypatch, "real", True, WORST2) == 0
    R.session_end(drive, "297.50")
    res = K.summarize(drive)
    t1 = res["tests"]["test1"]
    assert t1["random"]["record"] == t1["real"]["record"] == "exp07-todo1-ns5gpu_a2"
    assert t1["random"]["passed"] is True and t1["real"]["passed"] is True and t1["passed"] is True
    assert t1["random"]["worst"] == t1["real"]["worst"] == WORST2
    assert t1["real"]["dump"] == dict(run_id=DUMP["run_id"], sha256=DUMP["sha256"])
    assert t1["earlier"] == [dict(record="exp07-todo1-ns5gpu_a1", part="random", status="complete", passed=False,
                                  worst=WORST1)]
    # the units: attempt 1's 2.02 and this session's 11.51
    assert res["units_used"] == "13.53"
    assert [(s["session_id"], s["units_used"], s["closed"]) for s in res["sessions"]] == [
        (s1["session_id"], "2.02", True), (s2["session_id"], "11.51", True)]
    # 測ること 6: attempt 1's session is closed with both readings; only the L4's session is still to come
    m6 = res["measures_6_8_9"]["m6"]
    assert m6["problems"] == ["l4のセッションがない"]
    assert m6["kinds"] == {s1["session_id"]: ["a100"], s2["session_id"]: ["a100"]}
    put_session(drive, "20261224T020000Z", "l4")
    put_setup(drive, "l4", "20261224T020000Z")
    res = K.summarize(drive)
    assert res["measures_6_8_9"]["m6"]["passed"] is True and res["tests"]["test1"]["passed"] is True
    assert res["units_used"] == "23.53"  # the L4 session's 100 -> 90 as part 5's records have it
    # the Markdown: test 1's line without earlier, then attempt 1's record under it, not judged
    md = K.markdown(res)
    part = md[md.index("## テスト\n"):md.index("## 決めること")]
    lines = part.splitlines()
    k = next(i for i, line in enumerate(lines) if line.startswith("- test1: "))
    shown = json.loads(lines[k][len("- test1: "):])
    assert shown == {key: v for key, v in t1.items() if key != "earlier"} and "earlier" not in shown
    assert lines[k + 1] == ("  - 前の試行（合否には使わない）: `exp07-todo1-ns5gpu_a1` random: status complete, passed "
                            "False, worst " + json.dumps(WORST1, ensure_ascii=False))
    assert lines[k + 2].startswith("- test2: ")
