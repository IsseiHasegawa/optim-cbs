"""exp07 part 6 (the request of 2026-12-23, sec. 3, tests 1 to 6): todo1.md revision 4 after stage 1's attempt 1.
Line 1's polar from the float64 SVD, the Drive usage read with the kernel's authentication (notebook 0-2b) and refused
on another account, the summary's earlier test 1 records, the notebook and todo1.md, and stage 1 again with attempt
1's records left on Drive. CPU only, no GPU, no network.

Tests 5 and 6 make attempt 1 with the tools themselves (session, setup, ns5gpu random) on one fake VM and stage 1 again
on another (a new local disk and boot id, the same Drive). setup runs with part 5's fake exp04 fetch_data.py and its
real test-4 child; ns5gpu's GPU child is replaced by a function that writes its out file, and real_dump (gpucheck's
dump, which no run made here) by a fixed dump.
"""
import ast
import builtins
import hashlib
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
# part 7 (todo1.md revision 5) undone first in tests 3 and 4: the notebook (part 5's helper), todo1.md and the README
from test_exp07_part5 import undo_part7  # noqa: E402
from test_exp07_part7 import undo_part7_readme, undo_part7_todo1  # noqa: E402
# part 9 (stage 1's results in todo1.md; the README's status, todo1 line and Data section) undone first in test 4
from test_exp07_part9 import undo_part9_readme, undo_part9_todo1  # noqa: E402
# part 10 (the README's status, todo2 line and part 10 tools) undone before part 9 in test 4
from test_exp07_part10 import undo_part10_readme  # noqa: E402
# part 11 (the README's part 11 tools) undone first in the README's test
from test_exp07_part11b import undo_part11_readme  # noqa: E402
# stage 2's results (the README's status and todo2 line) undone first in the README's test
from test_exp07_stage2_results import undo_stage2_readme  # noqa: E402
# part 13 (the README's status, todo3 line and part 12 and 13 tools) undone first in the README's test
from test_exp07_part13b import undo_part13_readme  # noqa: E402
# stage 3's results (the README's status line and todo3 line) undone first in the README's test
from test_exp07_stage3_results import undo_stage3_readme  # noqa: E402
# todo4 (the README's precedence note and todo4 line) undone first in the README's test
from test_exp07_todo4 import undo_todo4_readme  # noqa: E402
# part 14b (README line 8 and the tools of parts 14a and 14b) undone first in the README's test
from test_exp07_part14b_docs import undo_part14b_readme  # noqa: E402
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
TODO1 = EXP / "todo" / "todo1.md"
NOTEBOOK_BEFORE_SHA256 = "aa88b583a4a06d768b7e45e938be52a2b7f68a349b20f9235b8865344d39135f"  # 4153e31 (part 5)
TODO1_BEFORE_SHA256 = "d8bbbaee75ac255dc5e3945de1ffc2489f05fc14a9daa8118e9f642f615b58bf"  # revision 3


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


# ----------------------------------------------------------------------------- test 3: the notebook

MD_02B = ["### 0-2b. Drive APIの認証（測ること9）\n",
          "`drive --when`（A1-4・A2-2・L1-3）が子processからDrive APIを読めるように、Googleのアカウントの許可をカーネルで"
          "先に済ませる（子processの中では許可を求められない。todo1.md 改定4）。許可の画面が出たら、0-2と同じアカウントを"
          "選ぶ。正常なら `auth ok` と出る。"]
CODE_02B = 'from google.colab import auth\nauth.authenticate_user()\nprint("auth ok")'
A14_BEFORE = "初めてのときは Google のアカウントの許可を求める画面が出る。"
A14_AFTER = "許可は0-2bで済ませてある。`WARNING ... httplib2 ...` の行が出ても正常。"


def heading(cells, head):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and c["source"][0].startswith(head)]
    assert len(hits) == 1, head
    return hits[0]


def test_03_the_notebook_adds_0_2b_and_changes_cell_0_and_a1_4_only():
    text = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    undo_part7(nb)  # the checks below are part 6's, on its notebook (c8eead7)
    cells = nb["cells"]
    k02, k02b, k03 = heading(cells, "### 0-2. "), heading(cells, "### 0-2b. "), heading(cells, "### 0-3. ")
    assert "".join(cells[k02 + 1]["source"]) == 'from google.colab import drive\ndrive.mount("/content/drive")'
    assert (k02b, k03) == (k02 + 2, k02 + 4)
    assert cells[k02b] == dict(cell_type="markdown", metadata={}, source=MD_02B)
    assert cells[k02b + 1] == dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                                   source=CODE_02B.splitlines(keepends=True))
    assert "".join(cells[k02b + 1]["source"]) == CODE_02B
    first = "".join(cells[0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定4）。") == 1
    assert "（改定3）" not in first and "もう一度" not in first
    assert first.count("（そのときテスト5の `drivecheck` は、A100のセッションの後に、別のVMで行う）。") == 1
    a14 = heading(cells, "### A1-4. ")
    src14 = "".join(cells[a14]["source"])
    assert src14.count(A14_AFTER) == 1 and A14_BEFORE not in src14
    assert sum("authenticate_user" in "".join(c["source"]) for c in cells) == 1  # only 0-2b's cell calls it
    # with those changes undone, every byte is the notebook of 4153e31: no other cell changed or moved
    del cells[k02b:k02b + 2]
    for k, old, new in ((0, "（改定4）", "（改定3）"), (0, "別のVMで行う", "別のVMでもう一度行う"),
                        (a14 - 2, A14_AFTER, A14_BEFORE)):
        src = cells[k]["source"]
        hits = [i for i, line in enumerate(src) if old in line]
        assert len(hits) == 1 and src[hits[0]].count(old) == 1, (k, old)
        src[hits[0]] = src[hits[0]].replace(old, new)
    before = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == NOTEBOOK_BEFORE_SHA256


# ----------------------------------------------------------------------------- test 4: todo1.md

A_OLD = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）**。runの前にcommitする（CLAUDE.md 4.1）。\n")
A_NEW = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）**。runの前にcommitする"
         "（CLAUDE.md 4.1）。\n")
B_NEW = (
    "- 改定4（2026-12-23、段1の試行1の後。runは1本も走らせていない）【承認済み（ユーザー、2026-12-23 10:26 EST）】：\n"
    "  (1) 段1の試行1の経過：2026-12-23 09:59〜10:16 EST、Colab Pro+のA100-SXM4-40GB。準備、`setup`（テスト4は通った）"
    "の後、テスト1の乱数の行列の部分で、線1のSVDのpolarが基準を越えた（3つの行列とも、$P$の特異値と1の差の最大が$8.2$〜"
    "$8.9\\times10^{-5}$、$\\langle C,P\\rangle$と$\\lVert C\\rVert_{\\mathcal S_1}$の相対差が$5.2$〜$5.9\\times10^{-5}$。"
    "基準は$10^{-5}$）。NS5とcompileした経路のNS5は通った（最大$3.5\\times10^{-7}$）。行列積の精度は`highest`、TF32は"
    "offだった。測ること9の道具（`drive --when`）は、Colabの認証（`auth.authenticate_user()`）を子processの中で呼ぶ誤り"
    "で落ちた。止める規則のとおり止め、セッションを閉じた（使ったユニット2.02）。runは1本も走らせていない。試行1の記録"
    "（セッション、`setup`、`ns5gpu`の記録）はDriveに残し、使ったユニットは段1の上限（30）に数える。\n"
    "  (2) 線1の厳密なpolar（図A v3の1節「SVDの$UV^\\top$」）を、float64のthin SVDで計算し、$UV^\\top$をfloat32に戻して"
    "使う（試行1まではfloat32のthin SVD）。テスト1の(b)の基準（$10^{-5}$）は変えない。理由：A100のfloat32のSVD（既定。"
    "同じ値が出たことから、cuSOLVERのgesvdjが使われたと推測）は基準を越えた。試行1のセッションの中で、記録を変えない別の"
    "processで、同じ乱数の行列を測った：float64は$1.8$〜$3.6\\times10^{-8}$（1行列あたり約31 ms）、float32のgesvdは"
    "$4.0$〜$6.2\\times10^{-6}$（34〜45 ms）、float32のgesvdaは$1.3$〜$2.6\\times10^{-7}$（約5 ms）、float32の既定は"
    "$8.2$〜$8.9\\times10^{-5}$（19〜24 ms）。float64は精度が行列の条件に左右されにくく、時間は既定の約1.6倍【推測：1 "
    "stepの48行列で約1.5秒】。gesvdは余裕が約2倍しかなく、gesvdaは近似の手法を「厳密なpolar」の線に使う根拠が足りない"
    "ので採らない。決めたのはユーザー（2026-12-23）。限界：基準を越えた結果を見た後に、計算のしかたを変えた。基準は変えて"
    "いない。線1の1 stepの時間は、段1の時間のrunで測る。\n"
    "  (3) 測ること9の道具の直し：Colabの認証をnotebookのカーネルで先に行い（0の準備に足すセル）、道具の子processはその"
    "認証でDrive APIを読む。2026-12-23に、CPUのランタイムで、カーネルで認証した後に子processからDrive APIの`about.get`と"
    "`files.list`が読めることを確かめた。事前登録の中身（測ること9）は変えないコードの直しだが、試行1で止まった理由なので"
    "記録する。\n"
    "  (4) やり直し：直しを確かめた後、段1をA100のセッションの初めから（0、A1-1から）やり直す。`setup`とテスト1もやり直す。"
    "まとめのテスト1は、部分（乱数の行列、実際の入力）ごとに最新の記録で判定し、前の試行の記録も並べて出す。\n")
C_OLD = "- 線1のSVDは1 stepあたり0.3〜1秒（図A v3の7節の仮定。未確認）。\n"
C_NEW = ("- 線1のSVDは1 stepあたり0.3〜1秒（図A v3の7節の仮定。未確認）。【改定4】float64のSVDにしたので、1 stepあたり約1.5秒"
         "の見込み（48行列×約31 ms。試行1の測定からの推測。段1の時間のrunで測る）。\n")
D_NEW = "   - 【改定4】線1のpolarは、float64のthin SVDで計算した$UV^\\top$をfloat32に戻したもの。(b)の基準は同じ。\n"


def test_04_todo1_md_has_revision_4_in_its_four_places_only():
    # the checks below are part 6's, on c8eead7's file: part 9, then part 7, undone
    text = undo_part7_todo1(undo_part9_todo1(TODO1.read_text(encoding="utf-8")))
    lines = text.splitlines(keepends=True)
    for part in (A_NEW, B_NEW, C_NEW, D_NEW):
        assert text.count(part) == 1, part[:40]
    # (b) right after the line of 改定3, (d) right after the line of 【改定2】 in test 1, (a) the third line
    b0 = lines.index(B_NEW.splitlines(keepends=True)[0])
    assert lines[b0 - 1].startswith("- 改定3（") and lines[2] == A_NEW
    d0 = lines.index(D_NEW)
    assert lines[d0 - 1].startswith("   - 【改定2】同じ行列で、(a) compileした学習の経路")
    assert len(B_NEW.splitlines()) == 5 and all(x.startswith(f"  ({k}) ") for k, x in
                                                  enumerate(B_NEW.splitlines()[1:], 1))
    # the four undone: every byte is revision 3's file
    before = text.replace(A_NEW, A_OLD).replace(B_NEW, "").replace(C_NEW, C_OLD).replace(D_NEW, "")
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == TODO1_BEFORE_SHA256
    readme = undo_part7_readme(undo_part9_readme(undo_part10_readme(undo_part11_readme(undo_stage2_readme(
        undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
            undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
                (EXP / "README.md").read_text(encoding="utf-8"))))))))))))))
    assert readme.count("[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 4).") == 1
    assert "revision 3" not in readme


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
