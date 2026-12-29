"""exp07 part 19c (commit 46), sec. 2.1: todo6_upload_wandb shows no value on the screen. wandb runs silent (WANDB_SILENT,
Settings quiet, silent and console off), the tool's own lines go to stdout, any other exception is ERROR: <type> on
stdout, and the notebook's three W&B cells show stdout only, stderr going to a file. CPU only; the real wandb runs
offline in a child process, with no network.
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_exp07_part19b_env import EXP, R6, U6, C, env6, put_trial  # noqa: E402
from test_exp07_part19b_gate import FakeArtifact, FakeRun  # noqa: E402

IN = R6.IN()
SILENT = dict(quiet=True, silent=True, console="off")
# five significant digits: wandb's own lines at finish() would show them as they are
MARK_LOSS, MARK_TOKENS, MARK_SUMMARY = "0.71728", "123457", "0.41428"


class FakeSettings:
    def __init__(self, **kw):
        self.kw = kw


def fake_wandb(mp, store, settings=True):
    mod = types.ModuleType("wandb")
    mod.init = lambda **kw: FakeRun(store, **kw)
    mod.Artifact = FakeArtifact
    if settings:
        mod.Settings = FakeSettings
    mp.setitem(sys.modules, "wandb", mod)
    mp.delenv("WANDB_SILENT", raising=False)


def marked_trial(ns):
    """A finished trial whose history and summary hold the marker numbers (the history's last row has them)."""
    rid = put_trial(ns, "l3_adapt_s1", 1, "unreached")
    d = R6.runs_root(ns.t6) / rid
    (d / "train_loss.jsonl").write_text("".join(json.dumps(dict(
        step=s, tokens=int(MARK_TOKENS) - 3 + s, batch=64, train_loss=float(MARK_LOSS) + 3 - s, lr_mult=1.0,
        matrix_lr=0.01, adam_beta2=0.95)) + "\n" for s in (1, 2, 3)))
    (d / "val.jsonl").write_text(json.dumps(dict(step=2, tokens=int(MARK_TOKENS), kinds=["grid"], subset_m=8,
                                                 versions={"raw": dict(loss=float(MARK_LOSS))},
                                                 train_time_s=float(MARK_SUMMARY))) + "\n")
    (d / "end.json").write_text(json.dumps(dict(status="complete", stop_reason="token_cap",
                                                train_time_s=float(MARK_SUMMARY), tokens=int(MARK_TOKENS))))
    return rid


def both(fn, *a):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*a)
    return code, out.getvalue(), err.getvalue()


# ----------------------------------------------------------------------------- (a) the fake wandb

def test_19c_1_a_every_init_gets_the_silent_settings(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    rid = marked_trial(ns)
    store = []
    fake_wandb(monkeypatch, store)
    code, out, err = both(U6.main, ["--only", "trial"])
    assert code == 0 and err == ""
    assert [r.kw["id"] for r in store] == [rid]
    assert store[0].kw["settings"].kw == SILENT
    assert os.environ["WANDB_SILENT"] == "true"  # set before the import
    assert out.strip() == f"{rid}: ok"


def test_19c_1_b_a_wandb_without_settings_fails_the_record_and_says_so_on_stdout(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    rid = marked_trial(ns)
    store = []
    fake_wandb(monkeypatch, store, settings=False)
    code, out, err = both(U6.main, ["--only", "trial"])
    assert code == 1 and err == "" and store == []
    assert out.strip() == f"{rid}: failed（AttributeError）"
    assert C.read_json(R6.runs_root(ns.t6) / rid / "supervisor" / "ledger.json")["wandb_status"] == "failed"


def test_19c_1_c_the_tools_own_lines_are_on_stdout(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    store = []
    fake_wandb(monkeypatch, store)
    code, out, err = both(U6.main, ["--only", "cap"])
    assert code == 2 and err == "" and out.strip() == "cap: no record of this kind"
    put_trial(ns, "l3_adapt_s1", 1, "running")
    monkeypatch.setattr(U6, "running", lambda t6: ["a process"])
    code, out, err = both(U6.main, [])
    assert code == 2 and err == "" and "nothing is uploaded" in out


def test_19c_1_d_any_other_exception_is_its_type_on_stdout(monkeypatch, tmp_path):
    env6(monkeypatch, tmp_path)

    def boom(t6, only=None):
        raise IN.StopAndAsk(f"made up {MARK_LOSS}")
    monkeypatch.setattr(U6, "upload_all", boom)
    code, out, err = both(U6.main, [])
    assert code == 1 and err == "" and out.strip() == "ERROR: StopAndAsk" and MARK_LOSS not in out

    def tool(t6, only=None):
        raise C.ToolError("the drive is not mounted")
    monkeypatch.setattr(U6, "upload_all", tool)
    code, out, err = both(U6.main, [])
    assert code == 1 and err == "" and out.strip() == "ERROR: ToolError（the drive is not mounted）"


# ----------------------------------------------------------------------------- (b) the real wandb, offline

def test_19c_1_e_the_real_wandb_offline_shows_no_value(monkeypatch, tmp_path):
    if importlib.util.find_spec("wandb") is None:
        pytest.skip("wandb not importable")
    ns = env6(monkeypatch, tmp_path)
    rid = marked_trial(ns)
    home = tmp_path / "wandb_home"
    env = dict(os.environ, WANDB_MODE="offline", WANDB_CONFIG_DIR=str(home / "config"),
               WANDB_CACHE_DIR=str(home / "cache"), WANDB_DATA_DIR=str(home / "data"), WANDB_API_KEY="",
               HOME=str(home))
    env.pop("WANDB_SILENT", None)
    res = subprocess.run([sys.executable, "-u", str(EXP / "todo6_upload_wandb.py"), "--only", "trial"], env=env,
                         capture_output=True, text=True, timeout=600, check=False)
    screen = res.stdout + res.stderr
    assert res.returncode == 0, screen[-2000:]
    assert res.stdout.strip() == f"{rid}: ok", screen[-2000:]
    for word in (MARK_LOSS, MARK_TOKENS, MARK_SUMMARY, "Run summary", "Run history"):
        assert word not in screen, (word, screen[-2000:])
    # it ran: the offline run is in the content folder's wandb, and the ledger says ok
    assert list((C.content() / "wandb").rglob("*.wandb"))
    assert C.read_json(R6.runs_root(ns.t6) / rid / "supervisor" / "ledger.json")["wandb_status"] == "ok"


# ----------------------------------------------------------------------------- (c) the notebook

def test_19c_1_f_the_three_wandb_cells_show_stdout_only():
    nb = json.loads((EXP / "notebooks" / "todo6_colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    upload = [i for i, s in enumerate(cells) if "todo6_upload_wandb.py" in s and "subprocess.run" in s]
    assert upload == [27, 93, 97]
    for i in upload:
        src = cells[i]
        assert "r.stdout + r.stderr" not in src
        lines = src.splitlines()
        prints = [x for x in lines if x.startswith("print(")]
        assert prints == ['print(out.strip(), "exit", r.returncode)',
                          'print(f"標準エラー：{len(err.splitlines())} 行（{err_file}。画面には出さない）")']
        assert 'out = r.stdout.replace(env["WANDB_API_KEY"], "<key>")' in lines
        assert 'err = r.stderr.replace(env["WANDB_API_KEY"], "<key>")' in lines
        assert '    f.write(err)' in lines and 'err_file = "/content/todo6_wandb_stderr_" + ' in src
        # the key is replaced before anything is written or shown, and dropped before the file is written
        assert src.index("err = r.stderr.replace") < src.index("del env") < src.index("f.write(err)")
        assert "は画面に出さず" in cells[i - 1]


def test_19c_6_the_r_section_states_the_flow():
    nb = json.loads((EXP / "notebooks" / "todo6_colab.ipynb").read_text(encoding="utf-8"))
    text = "".join(nb["cells"][53]["source"])
    assert text.startswith("# R. 図Cのrun（GPUのランタイム）\n")
    assert ("流れ：セッションを開く（R-1）→ `setup`（R-2）→ `next`（R-3）→ `start`（R-4）→ `watch`（R-5）→（見ていられる"
            "なら、同じランタイムで `next` → `start` → `watch` を続ける）→ セッションを閉じる（R-6）→ `finish-check`（R-7）→ "
            "`OK` のときだけ切る（R-8）。") in text
    assert "1つの`start`は1つのrun。" in text
    assert "新しいランタイム（新しいセッション）で `classify` → `start`（`next` が再開を出す）" in text
    assert "同じランタイムで `classify` すると `tool_error`（相談）になる" in text
    assert "次のrunは新しいランタイムの新しいセッションで始める" not in text
