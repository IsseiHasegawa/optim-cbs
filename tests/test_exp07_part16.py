"""exp07 part 16 (commit 36, 部分16の依頼（2026-12-27）): todo4_run.py's close-setup, which closes a setup record that an
interrupted setup left running from another VM, the notebook's two C-1b cells and the README's line. CPU only: no GPU,
no network, no Drive (the drive is a tmp_path folder), wandb is a stand-in and nothing is uploaded.

The README's line and the notebook's cells are kept here once: undo_part16_readme and undo_part16_notebook give back
commit 35's bytes. The README tests of parts 6, 7, 9, 10, 11b, 13b, 14b and 15b, of
tests/test_exp07_stage2_results.py, tests/test_exp07_stage3_results.py, tests/test_exp07_todo4.py and
tests/test_exp07_todo5.py apply undo_part16_readme as their outermost undo but commit 37's, and test 16 of
tests/test_exp07_part14b_docs.py applies undo_part16_notebook. This file imports no other test file but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme, which test 7 applies first (that file imports no
test file, so those imports cannot loop).
"""
import copy
import hashlib
import importlib.util
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
README = EXP / "README.md"
NOTEBOOK = EXP / "notebooks" / "todo4_colab.ipynb"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- the README and the notebook (sec. 2.3, 2.4)

README_SHA256 = "fc597292cd12868453f75dfd86bd9fe1892d0f806082feb3b324f9fd6ea80f08"  # commit 36
README_LINES, README_BYTES = 88, 11_932
README_COMMIT35_SHA256 = "6c50bb8d14c412407cb43638f16094daca0f51c058a4748a8fa9f5fb2103b848"
README_LINE = ("- `todo4_run.py` (part 16): `close-setup` closes a setup record left `running` by an interrupted setup as "
               "`interrupted`, from another VM than the one that wrote it.\n")
NOTEBOOK_COMMIT35_SHA256 = "75939af12b7b15ca4e820361271cc547cd181a87eb9994efd3adea240f4cdff3"
C1B_MD = """### C-1b. 中断したsetupの記録を閉じる（`status`が`running`のsetupの記録があるときだけ）
setupをCtrl+Cなどで途中で止めると、そのsetupの記録は`running`のまま残り、W&Bに上がらず、まとめの合格基準5を満たせない。別のVM（このCPUのランタイム）から、その記録を`interrupted`として閉じる。`RECORD`に記録の名前（例 `exp07-todo4-setup_a100_a2`）、`NOTE`に理由を入れてから実行する。今のVMが書いた記録は閉じない。正常なら `<名前>: closed as interrupted (...)` と出る。閉じる記録がなければ、このセルは飛ばす。"""
C1B_CODE = '''RECORD = ""
NOTE = ""
!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py close-setup --record "{RECORD}" --note "{NOTE}"'''
C1B_CELLS = [dict(cell_type="markdown", metadata={}, source=C1B_MD.splitlines(keepends=True)),
             dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                  source=C1B_CODE.splitlines(keepends=True))]


def undo_part16_readme(text):
    """Commit 35's README from today's: the close-setup line found exactly once and taken out."""
    assert text.count(README_LINE) == 1
    return text.replace(README_LINE, "", 1)


def undo_part16_notebook(text):
    """Commit 35's notebook (its text) from today's: the two C-1b cells, found once and next to each other, taken
    out."""
    nb = json.loads(text)
    at = [i for i, c in enumerate(nb["cells"]) if c in C1B_CELLS]
    assert len(at) == 2 and nb["cells"][at[0]:at[0] + 2] == C1B_CELLS
    del nb["cells"][at[0]:at[0] + 2]
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def test_06_the_notebook_has_the_two_cells_after_c1_and_every_other_cell_is_commit_35s():
    text = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    c1 = [i for i, t in enumerate(src) if t.startswith("### C-1. ")]
    assert len(c1) == 1
    i = c1[0]
    assert cells[i + 1]["cell_type"] == "code" and "todo4_run.py session begin " in src[i + 1]
    assert cells[i + 2:i + 4] == C1B_CELLS and src[i + 2:i + 4] == [C1B_MD, C1B_CODE]
    assert src[i + 4].startswith("### C-2. ")
    # without the two cells: commit 35's notebook byte for byte, so every other cell's source is as it was
    undone = undo_part16_notebook(text)
    assert sha(undone) == NOTEBOOK_COMMIT35_SHA256
    assert json.loads(undone)["cells"] == cells[:i + 2] + cells[i + 4:]
    with pytest.raises(AssertionError):
        undo_part16_notebook(undone)
    # the cell's command as the shell reads it, with a record and a note of several words
    M = _load("todo4_run", "exp07_todo4_run_tool")
    line = C1B_CODE.splitlines()[-1].replace("{RECORD}", RECORD).replace("{NOTE}", "stopped with Ctrl+C, 理由")
    argv = shlex.split(line.lstrip("!"))
    assert argv[:3] == ["python", "-u", "/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py"]
    args = M.parse(argv[3:])
    assert (args.cmd, args.record, args.note) == ("close-setup", RECORD, "stopped with Ctrl+C, 理由")


def test_07_the_readme_has_the_close_setup_line_once_and_undoes_to_commit_35():
    # the checks below are commit 36's (commit 37's todo4 line is checked in tests/test_exp07_todo4_results.py)
    text = undo_todo4_results_readme(README.read_bytes().decode("utf-8"))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256
    assert len(text.splitlines()) == README_LINES and len(data) == README_BYTES
    lines = text.splitlines(keepends=True)
    i = lines.index(README_LINE)
    assert lines.count(README_LINE) == 1
    assert lines[i - 1].startswith("- `todo4_run.py`: the Colab tool of production (probe, session, setup, ")
    assert lines[i + 1].startswith("- `todo4_rules.py` (part 14b): ")
    assert "\u2014" not in text  # no em dash
    undone = undo_part16_readme(text)
    assert sha(undone) == README_COMMIT35_SHA256 and undone == "".join(lines[:i] + lines[i + 1:])
    with pytest.raises(AssertionError):
        undo_part16_readme(undone)


# ----------------------------------------------------------------------------- the command (sec. 2.1)

RECORD = "exp07-todo4-setup_a100_a2"
OLD_BOOT, NEW_BOOT = "boot-a100-session2", "boot-cpu-now"
NOTE = "session 2's first setup was stopped with Ctrl+C (KeyboardInterrupt) at the data step"
HEAD = "c" * 40


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A drive folder with setup records a1 (complete), a2 (left running by the real setup, stopped by a
    KeyboardInterrupt in its data step) and a3 (complete), then another VM: a new boot id and runtime id, no session
    and no GPU."""
    M = _load("todo4_run", "exp07_todo4_run_tool")
    TC, C = M.TC, M.C
    drive = tmp_path / "todo4"
    drive.mkdir()
    ns = SimpleNamespace(M=M, TC=TC, C=C, drive=drive, boot=OLD_BOOT, runtime="rt-a100", processes=[])
    monkeypatch.delenv("EXP07_TEST", raising=False)
    monkeypatch.setattr(C, "boot_id", lambda: ns.boot)
    monkeypatch.setattr(C, "runtime_id", lambda create=False: ns.runtime)
    monkeypatch.setattr(TC, "commit", lambda: HEAD)
    monkeypatch.setattr(TC, "require_drive", lambda: None)
    monkeypatch.setattr(M, "processes_here", lambda: list(ns.processes))

    def stopped(rec):
        rec["steps"].append(dict(step="data"))
        raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        mp.setattr(M, "current_session", lambda d: dict(session_id="20261225T200000Z"))
        mp.setattr(M, "probe", lambda: dict(gpu_kind="a100", failures=[], env=["HOME"], pip_freeze_sha256="p" * 64))
        mp.setattr(M, "setup_data", stopped)
        put(ns, 1, status="complete", boot_id=OLD_BOOT, wandb_status="ok", wandb_url="u1")
        with pytest.raises(KeyboardInterrupt):
            M.setup(drive)
        put(ns, 3, status="complete", boot_id=OLD_BOOT, wandb_status="ok", wandb_url="u3")
    ns.path = drive / RECORD / "record.json"
    ns.boot, ns.runtime = NEW_BOOT, "rt-cpu"
    # what production's setup leaves behind today: running, with no ended_at and no error
    rec = C.read_json(ns.path)
    assert rec["status"] == "running" and rec["boot_id"] == OLD_BOOT and rec["record_id"] == RECORD
    assert "ended_at" not in rec and "error" not in rec and "closed" not in rec
    return ns


def put(ns, k, **fields):
    """A setup record a<k> written by hand."""
    folder = ns.drive / f"exp07-todo4-setup_a100_a{k}"
    rec = dict(record_id=folder.name, role="setup", gpu="a100", attempt=k, steps=[], notes=[], test_mode=False)
    rec.update(fields)
    ns.TC.drive_write(folder / "record.json", ns.C.json_text(rec))
    return folder / "record.json"


def change(ns, **fields):
    """a2's record with these fields changed (None: taken out), and its bytes."""
    rec = ns.C.read_json(ns.path)
    for k, v in fields.items():
        if v is None:
            rec.pop(k)
        else:
            rec[k] = v
    ns.path.write_text(ns.C.json_text(rec))
    return ns.path.read_bytes()


def files_of(drive):
    return {p.relative_to(drive).as_posix(): p.read_bytes() for p in Path(drive).rglob("*") if p.is_file()}


def close(ns, *, record=RECORD, note=NOTE):
    return ns.M.main(["close-setup", "--record", record, "--note", note, "--drive", str(ns.drive)])


def test_01_a_running_record_of_another_boot_id_is_closed_and_nothing_else_changes(world, monkeypatch, capsys):
    M, C = world.M, world.C
    # wandb_status as an earlier upload may have left it: kept as it is
    change(world, wandb_status="failed", wandb_error="ConnectionError: x")
    before_files, before = files_of(world.drive), C.read_json(world.path)
    monkeypatch.setattr(C, "iso", lambda dt=None: "2026-12-27T15:00:00Z")
    for name in ("probe", "this_gpu", "gpu_state", "current_session"):  # a CPU runtime with no open session
        monkeypatch.setattr(M, name, lambda *a, **k: pytest.fail("close-setup needs no GPU, probe or session"))
    assert close(world) == 0
    out = capsys.readouterr()
    assert out.out == (f"{RECORD}: closed as interrupted (written from boot {OLD_BOOT}; closed from boot "
                       f"{NEW_BOOT})\n") and out.err == ""
    after = C.read_json(world.path)
    assert after["closed"] == dict(by="close-setup", at="2026-12-27T15:00:00Z", runtime_id="rt-cpu", boot_id=NEW_BOOT,
                                   commit=HEAD, note=NOTE, previous_status="running")
    want = copy.deepcopy(before)
    want.update(status="interrupted", closed=after["closed"])
    assert after == want and list(after) == list(before) + ["closed"]
    assert "ended_at" not in after and "error" not in after and after["wandb_status"] == "failed"
    # the written bytes are the record's as setup writes it, and no other file on the drive changed or appeared
    assert world.path.read_text() == C.json_text(want)
    after_files = files_of(world.drive)
    rel = f"{RECORD}/record.json"
    assert {k: v for k, v in after_files.items() if k != rel} == {k: v for k, v in before_files.items() if k != rel}
    # a second close is refused: the record is interrupted now
    now = world.path.read_bytes()
    assert close(world) == 1
    assert "its status is 'interrupted', not 'running'" in capsys.readouterr().err
    assert world.path.read_bytes() == now


def refused(ns, capsys, message, **kw):
    before = files_of(ns.drive)
    assert close(ns, **kw) == 1
    out = capsys.readouterr()
    assert out.out == "" and out.err.startswith("ERROR: ") and message in out.err, out.err
    assert files_of(ns.drive) == before


@pytest.mark.parametrize("name", ["exp07-todo4-setup_a100_a9", "setup_a100_a2", "exp07-todo4-setup_a100_a", "",
                                  "exp07-todo4-drivecheck_cpu_a1"])
def test_02_a_a_record_that_is_not_a_setup_record_here_is_refused(world, capsys, name):
    folder = world.drive / "exp07-todo4-drivecheck_cpu_a1"
    folder.mkdir()
    (folder / "record.json").write_text(json.dumps(dict(record_id=folder.name, status="running", boot_id=OLD_BOOT)))
    refused(world, capsys, f"no setup record {name!r}", record=name)


@pytest.mark.parametrize("note", ["", " ", "\n\t 　"])
def test_02_b_an_empty_note_is_refused(world, capsys, note):
    refused(world, capsys, "the note is empty", note=note)


@pytest.mark.parametrize("status", ["complete", "failed", "interrupted", None])
def test_02_c_a_record_that_is_not_running_is_refused_with_its_status(world, capsys, status):
    change(world, status=status)
    refused(world, capsys, f"its status is {status!r}, not 'running'")


def test_02_d_a_record_of_this_vm_is_refused(world, capsys):
    world.boot = OLD_BOOT
    refused(world, capsys, f"written from this machine's boot id ({OLD_BOOT})")


def test_02_e_a_record_without_a_boot_id_is_refused(world, capsys):
    change(world, boot_id=None)
    refused(world, capsys, "it has no boot id")


def test_02_f_an_unreadable_boot_id_of_this_vm_is_refused(world, capsys):
    world.boot = None
    refused(world, capsys, "this machine's boot id cannot be read")


def test_02_g_a_live_todo4_process_here_is_refused(world, capsys):
    world.processes = ["20261227T150000Z"]
    refused(world, capsys, "todo4 processes still run here: ['20261227T150000Z']")


def test_02_h_an_unmounted_drive_is_refused(world, monkeypatch, capsys):
    def unmounted():
        raise world.C.ToolError("Google Drive is not mounted")
    monkeypatch.setattr(world.TC, "require_drive", unmounted)
    refused(world, capsys, "Google Drive is not mounted")


def test_02_i_the_checks_come_in_the_requests_order(world, monkeypatch, capsys):
    """Every check fails at first; each one mended shows the next."""
    def unmounted():
        raise world.C.ToolError("Google Drive is not mounted")
    change(world, status="complete")
    world.boot, world.processes = OLD_BOOT, ["p1"]
    with monkeypatch.context() as mp:
        mp.setattr(world.TC, "require_drive", unmounted)
        refused(world, capsys, "Google Drive is not mounted", record="x", note="")
    refused(world, capsys, "todo4 processes still run here", record="x", note="")
    world.processes = []
    refused(world, capsys, "no setup record 'x'", record="x", note="")
    refused(world, capsys, "the note is empty", note="")
    refused(world, capsys, "its status is 'complete'")
    change(world, status="running")
    refused(world, capsys, "written from this machine's boot id")
    world.boot = NEW_BOOT
    assert close(world) == 0


# ----------------------------------------------------------------------------- the tools after it (sec. 2.2)

class FakeRun:
    def __init__(self, kw):
        self.kw, self.summary, self.url, self.finished = kw, {}, f"https://wandb.ai/x/{kw['id']}", False

    def finish(self):
        self.finished = True


def test_03_and_04_the_upload_and_the_summary_take_the_closed_record_as_they_are(world, monkeypatch, capsys):
    U = _load("todo4_upload_wandb", "exp07_todo4_upload_wandb_tool")
    K = _load("exp07_todo4_check", "exp07_todo4_check_tool")
    names = [f"exp07-todo4-setup_a100_a{k}" for k in (1, 2, 3)]
    inits = []
    monkeypatch.setattr(U, "wandb_init", lambda **kw: inits.append(FakeRun(kw)) or inits[-1])
    # before the close: not uploaded, and the summary's value for it is not "ok" (criterion 5 fails)
    before = world.path.read_bytes()
    assert U.upload_record(world.drive, world.path.parent) == 2
    assert capsys.readouterr().err == f"{RECORD}: still running; not uploaded\n"
    assert inits == [] and world.path.read_bytes() == before
    assert K.wandb_rows(world.drive, {}) == {names[0]: "ok", names[1]: None, names[2]: "ok"}
    assert close(world) == 0
    capsys.readouterr()
    closed = world.C.read_json(world.path)
    assert K.wandb_rows(world.drive, {})[RECORD] is None  # closing alone uploads nothing
    # after it: uploaded once, under its own name, as interrupted
    assert U.upload_record(world.drive, world.path.parent) == 0
    assert capsys.readouterr().out == f"{RECORD}: uploaded https://wandb.ai/x/{RECORD}\n"
    (run,) = inits
    assert run.finished and run.summary == dict(status="interrupted")
    assert (run.kw["name"], run.kw["id"], run.kw["job_type"], run.kw["group"]) == (RECORD, RECORD, "setup",
                                                                                   "exp07-todo4")
    assert run.kw["config"]["closed"] == closed["closed"] and run.kw["config"]["status"] == "interrupted"
    rec = world.C.read_json(world.path)
    assert rec == dict(closed, wandb_status="ok", wandb_url=run.url, wandb_error=None)
    assert K.wandb_rows(world.drive, {}) == {n: "ok" for n in names}
    assert U.upload_record(world.drive, world.path.parent) == 2 and len(inits) == 1  # not twice


# ----------------------------------------------------------------------------- the command line

def test_05_close_setup_needs_a_record_and_a_note(capsys):
    M = _load("todo4_run", "exp07_todo4_run_tool")
    args = M.parse(["close-setup", "--record", RECORD, "--note", "why it stopped"])
    assert (args.cmd, args.record, args.note, args.drive) == ("close-setup", RECORD, "why it stopped", None)
    assert M.parse(["close-setup", "--record", RECORD, "--note", "w", "--drive", "/d"]).drive == "/d"
    for argv, missing in ((["--record", RECORD], "--note"), (["--note", "w"], "--record"), ([], "--record, --note")):
        with pytest.raises(SystemExit) as e:
            M.parse(["close-setup", *argv])
        assert e.value.code == 2
        assert f"the following arguments are required: {missing}" in capsys.readouterr().err
