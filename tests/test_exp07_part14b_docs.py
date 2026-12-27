"""exp07 part 14b (commit 31, the request of 2026-12-25, sec. 9.1 items 16 and 17): production's Colab notebook
(notebooks/todo4_colab.ipynb) and the README (line 8 replaced, the tools of parts 14a and 14b at its end). Text only: no
GPU, no network, nothing run; todo4_run.py is loaded (standard library only) to parse the notebook's commands.

The README's part-14b texts are kept here once: undo_part14b_readme gives back commit 30's README byte for byte. The
README tests of parts 6, 7, 9, 10, 11b and 13b, of tests/test_exp07_stage2_results.py,
tests/test_exp07_stage3_results.py and tests/test_exp07_todo4.py import it and apply it before their other undos. This
file imports no test file but tests/test_exp07_todo4_results.py's undo_todo4_results_readme,
tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme and tests/test_exp07_todo5.py's
undo_todo5_readme, which test 17 applies first, in that order, and tests/test_exp07_part16.py's
undo_part16_notebook, which test 16 applies first.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line, the notebook's C-1b cells) undone first in the README's and the notebook's
# tests
from test_exp07_part16 import undo_part16_notebook, undo_part16_readme  # noqa: E402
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


M = _load("todo4_run", "exp07_todo4_run_tool")

# ----------------------------------------------------------------------------- the README (sec. 8)

README_SHA256 = "e4e85a59f57b2d2901992aa150c96e202a85422b071782f86e303e214c1f8af5"  # commit 31
README_LINES, README_BYTES = 76, 10_070
README_COMMIT30_SHA256 = "a5605739dd8a31611a2705e27f5828a0ecb50b05273acee51a19f4140574ebe9"
README_COMMIT30_LINES = 61
LINE8_OLD = ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
             'polar factor (SVD); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.\n')
LINE8_NEW = ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
             'polar factor (legend "MuonH, exact polar"; computed by ns_converged, the method stage 2 adopted: '
             'todo2.md, change log row 4); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.\n')
TOOLS14 = """
## Tools (part 14a)
- `exp07_group_rules.py`: a group's LR-point rules as pure functions (moved from `exp07_group.py`), with the stopping check (the point the adaptive rule selects within 1.03 times the least S of every point the group ran) and the first check (points 4 and 5 against stage 3's S, 0.85 to 1.15).
- `todo4_items.py`: production's groups (their `group.json`), group and run ids, the five input files with their SHA-256, the values taken from stages 2 and 3, a group process's inputs and the cost table's form.
- `todo4_rules.py`: production's judgements (the stopping check, rule 13, the 5% rule of the auxiliary runs), the cost rule and the Drive and disk limits as pure functions.
- `train_exp07.py` (part 14a): a non-finite input to line 1's polar factor ends the run as nonfinite, and the optional run key `common_step` writes the val row and checkpoint of rule X's common length and lets seed 2 run on past it until a stop version is below the target (end.json's `common`).
- `exp07_group.py` (part 14a): `polar_impl` in the run template, the stopping check, the resume from the two slots, rule X, the Drive estimate before each run, the S of a run that went non-finite after the target, run ids with every field, the first check, the auxiliary runs on seed 2 and the result in `state.json`.

## Tools (part 14b)
- `todo4_run.py`: the Colab tool of production (probe, session, setup, next, decide, ack, start, watch, stop, classify, drivecheck, finish-check): start's ordered checks (cost, trash, Drive's storageQuota, the local checkpoints and free disk, the input files) and the detached supervisor of one group process, which opens and closes the run ledgers from the group's records.
- `todo4_rules.py` (part 14b): the decisions (when each is due and its value), `next_step` (what production does next) and `group_units` (each group's units from the sessions).
- `exp07_todo4_check.py`: production's summary (groups, decisions, runs, units, Drive and trash readings, local deletions, W&B, drivecheck, pass criteria 1 to 5) from the records on Drive.
- `todo4_upload_wandb.py`: uploads production's runs and records to W&B (group `exp07-todo4`) and writes the W&B fields to the local ledger too.
- `notebooks/todo4_colab.ipynb`: the Colab notebook of production's A100 sessions and of the CPU runtime after them.
- Part 14b's fixes: `todo4_items.read_cost_table` takes any finite number of runs of at least 0 in a group row, and `exp07_group.py` writes one `process_end` row (with `ended_by`) as the last row of every exit after `process_start`.
"""


def undo_part14b_readme(text):
    """Commit 30's README from today's: the Tools sections of parts 14a and 14b taken off its end and line 8 put back,
    each found exactly once."""
    assert text.endswith(TOOLS14) and text.count(TOOLS14) == 1
    text = text[:-len(TOOLS14)]
    assert text.count(LINE8_NEW) == 1 and text.splitlines(keepends=True)[7] == LINE8_NEW
    return text.replace(LINE8_NEW, LINE8_OLD)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_17_the_readme_has_part_14b_in_its_two_places_and_undoes_to_commit_30():
    # the checks below are commit 31's
    text = undo_todo5_readme(undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
        README.read_bytes().decode("utf-8")))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256
    assert len(text.splitlines()) == README_LINES and len(data) == README_BYTES
    lines = text.splitlines(keepends=True)
    assert lines[7] == LINE8_NEW and text.count(LINE8_NEW) == 1  # (1) line 8, as the request writes it
    assert LINE8_NEW == ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
                         'polar factor (legend "MuonH, exact polar"; computed by ns_converged, the method stage 2 '
                         'adopted: todo2.md, change log row 4); line 2 = no momentum, NS5; line 3 = Nesterov beta '
                         '0.95, NS5.\n')
    assert text.endswith(TOOLS14)  # (2) after the last line: a blank line, part 14a's section, a blank line, 14b's
    assert TOOLS14.startswith("\n## Tools (part 14a)\n") and TOOLS14.endswith(".\n")
    parts = TOOLS14[1:-1].split("\n\n")
    assert len(parts) == 2 and "\n\n" not in TOOLS14[1:-1].replace("\n\n## Tools (part 14b)", "")
    assert parts[0].splitlines()[0] == "## Tools (part 14a)" and parts[1].splitlines()[0] == "## Tools (part 14b)"
    a, b = parts[0].splitlines()[1:], parts[1].splitlines()[1:]
    assert [x.split(":")[0] for x in a] == ["- `exp07_group_rules.py`", "- `todo4_items.py`", "- `todo4_rules.py`",
                                            "- `train_exp07.py` (part 14a)", "- `exp07_group.py` (part 14a)"]
    assert [x.split(":")[0] for x in b] == ["- `todo4_run.py`", "- `todo4_rules.py` (part 14b)",
                                            "- `exp07_todo4_check.py`", "- `todo4_upload_wandb.py`",
                                            "- `notebooks/todo4_colab.ipynb`", "- Part 14b's fixes"]
    assert "\u2014" not in text  # no em dash
    before = undo_part14b_readme(text)
    assert sha(before) == README_COMMIT30_SHA256 and len(before.splitlines()) == README_COMMIT30_LINES
    assert before.count(LINE8_OLD) == 1 and "## Tools (part 14a)" not in before
    with pytest.raises(AssertionError):
        undo_part14b_readme(before)


# ----------------------------------------------------------------------------- the notebook (sec. 7)

SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-26T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", GROUP="l3_b524288", STOP_RUN_ID="exp07-todo4-x_a1", CLASSIFY_RUN_ID="exp07-todo4-x_a1",
              OLD_SESSION="20261226T140000Z")
TOOL = "/content/optim-cbs/experiments/exp07_colab_abcd/"


def steps_of(src):
    """The steps of a code cell, in order: todo4_run.py's arguments (from its !python lines and its subprocess lists)
    and the summary's and W&B's scripts by name."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo4_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run\.py", "([\w-]+)"', line)
        if m:
            out.append([m.group(1)] + (["stopping_check", "--note", "the user's words"] if m.group(1) == "ack"
                                       else []))
        for script in ("exp07_todo4_check.py", "todo4_upload_wandb.py"):
            if TOOL + script in line:
                out.append([script])
    return out


def sections(nb):
    """{section: [steps]} by the notebook's top headings (0, S, C, the unattended end of commit 32, the cells when
    needed)."""
    out, name = {}, None
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            for line in src.splitlines():
                if line.startswith("## 0.") or line.startswith("# S.") or line.startswith("# C.") \
                        or line.startswith("# 見ていなくてよいとき") or line.startswith("# 必要なときだけ"):
                    name = line.split()[1]
            out.setdefault(name, [])
            continue
        out.setdefault(name, []).extend(steps_of(src))
    return out


def test_16_the_notebook_is_valid_its_commands_parse_and_its_cells_are_in_order():
    # the checks below are commit 32's (part 16's two C-1b cells are checked in tests/test_exp07_part16.py)
    text = undo_part16_notebook(NOTEBOOK.read_text(encoding="utf-8"))
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "A100"
    assert text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert "\u2014" not in text  # no em dash
    code = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            src = "".join(c["source"])
            code.append(src)
            for args in steps_of(src):
                if args[0].endswith(".py"):
                    continue
                M.parse(args)  # argparse exits on a bad command
    sec = sections(nb)
    assert list(sec) == [None, "0.", "S.", "C.", "見ていなくてよいとき（任意）", "必要なときだけ"]
    assert sec["0."] == [["probe"]]
    assert sec["S."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"], ["setup"], ["next"],
        ["decide"], ["ack", "stopping_check", "--note", "the user's words"],
        ["start", "l3_b524288", "--units-now", "90"], ["watch"], ["session", "end", "--units", "80"],
        ["finish-check"]]
    assert sec["C."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"], ["drivecheck"],
        ["todo4_upload_wandb.py"], ["exp07_todo4_check.py"], ["session", "end", "--units", "80"], ["finish-check"]]
    assert sec["見ていなくてよいとき（任意）"] == [["watch"], ["finish-check"]]
    assert sec["必要なときだけ"] == [
        ["stop", "--run-id", "exp07-todo4-x_a1"], ["classify", "--run-id", "exp07-todo4-x_a1"],
        ["session", "units", "--units", "90"], ["session", "purchase", "--units-added", "10"],
        ["session", "end", "--units", "90", "--session", "20261226T140000Z", "--from-other-runtime"]]
    cells = nb["cells"]
    md = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    # section 0: COMMIT empty, the mount, the Drive API's permission, the clone checked against COMMIT, torch, wandb
    c_at = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# C."))
    before = ["".join(c["source"]) for c in cells[:c_at] if c["cell_type"] == "code"]
    after = ["".join(c["source"]) for c in cells[c_at:] if c["cell_type"] == "code"]
    assert sum('COMMIT = ""' == t for t in before) == 1 and sum('COMMIT = ""' == t for t in after) == 1
    assert any('drive.mount("/content/drive")' in t for t in before) and any("auth.authenticate_user()" in t
                                                                             for t in before)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in before) == 1
    assert any("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in before)
    assert any("wandb==0.30.0" in t for t in before)
    # section C: no torch, no probe, no Drive API permission
    assert not any("torch" in t or " probe" in t or "authenticate_user" in t for t in after)
    assert any("wandb==0.30.0" in t for t in after)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in after) == 1
    # the inputs are empty: no example numbers (the user reads the units from Colab)
    for t in code:
        for name in ("UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED", "READ_AT", "GROUP", "ACK_NAME",
                     "ACK_NOTE", "STOP_RUN_ID", "CLASSIFY_RUN_ID", "OLD_SESSION"):
            for m in re.finditer(rf"^{name} = (.*)$", t, re.M):
                assert m.group(1) == '""', (name, m.group(1))
    # ack takes the user's words as one argument (a list, no shell)
    ack = [t for t in code if '"ack", ACK_NAME, "--note", ACK_NOTE' in t]
    assert len(ack) == 1 and "subprocess.run([sys.executable" in ack[0]
    # the stop signs are named in the cells that can show them
    joined = "\n".join(md)
    for sign in ("REFUSED:", "next: talk", "differs", "NOT OK", "next: ack", "ended_by exception"):
        assert sign in joined, sign
    start_md = next(t for t in md if t.startswith("## S-6."))
    assert "REFUSED:" in start_md and "340" in start_md and "10分" in start_md
    assert "differs" in next(t for t in md if t.startswith("## S-4."))
    assert "next: talk" in next(t for t in md if t.startswith("## S-3."))
    assert "NOT OK" in next(t for t in md if t.startswith("## S-9."))
    # the lost-runtime procedure: session end --from-other-runtime and classify
    lost = next(t for t in md if t.startswith("### 失われたランタイムから続ける手順"))
    assert "classify" in lost and "0節" in lost
    # the unmount and the runtime's end only after finish-check says OK
    for t in code:
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            assert "if FINISH_OK:" in t, t
    # the W&B key only in the child's environment
    wb = [t for t in code if "todo4_upload_wandb.py" in t]
    assert len(wb) == 1 and 'env["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")' in wb[0] and "env=env" in wb[0]
    assert ".replace(env[\"WANDB_API_KEY\"], \"<key>\")" in wb[0]
    assert not any(re.search(r"todo[123]_run\.py|todo[123]_upload_wandb|exp07_todo[123]_check", t) for t in code)
