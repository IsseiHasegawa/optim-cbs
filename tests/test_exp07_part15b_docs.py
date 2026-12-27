"""exp07 part 15b (commit 35, the request of 2026-12-26, sec. 8.1 items 13 to 15): todo5's Colab notebook
(notebooks/todo5_colab.ipynb), the README's part 15 section and part 15a's figure appearance fixes (sec. 7). Text and
made-up figure inputs only: no GPU, no network, nothing run on Colab; todo5_run.py is loaded only to parse the
notebook's commands.

The README's part 15 text is kept here once: undo_part15_readme gives back commit 34's README byte for byte. The README
tests of parts 6, 7, 9, 10, 11b, 13b and 14b, of tests/test_exp07_stage2_results.py,
tests/test_exp07_stage3_results.py, tests/test_exp07_todo4.py and tests/test_exp07_todo5.py import it and apply it as
their outermost undo but those of part 16 and commit 37. This file imports no other test file at import time but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme and tests/test_exp07_part16.py's
undo_part16_readme, which test 14 applies first, in that order (the first imports no test file and the second
only the first, so those imports cannot loop).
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
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
README = EXP / "README.md"
NOTEBOOK = EXP / "notebooks" / "todo5_colab.ipynb"
TOOL = "/content/optim-cbs/experiments/exp07_colab_abcd/"
TOOLS5 = ("todo5_run.py", "exp07_todo5_check.py", "todo5_upload_wandb.py")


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


# ----------------------------------------------------------------------------- item 14: the README (sec. 6)

README_SHA256 = "6c50bb8d14c412407cb43638f16094daca0f51c058a4748a8fa9f5fb2103b848"  # commit 35
README_LINES, README_BYTES = 87, 11_767
README_COMMIT34_SHA256 = "6abd29fd0f7e697f977605ded06216b2c7effa040c52322fd02fed88aeb3de11"
README_COMMIT34_LINES = 77
TOOLS15 = """
## Tools (part 15)
- `todo5_items.py` (part 15a): todo5's runs (the required and appendix runs in their order), each run's checkpoints and the estimate plan.
- `todo5_estimate.py` (part 15a): F16, figb_estimate's estimate at many checkpoints in one process with one model, and the first check's comparison.
- `todo5_figa.py` (part 15a): Figure A's analysis, figure, captions and the files Figures C and D read.
- `todo5_figb.py` (part 15a): Figure B's analysis (windows, P1 and P2), figures, captions and the files Figures C and D read.
- `todo5_run.py`: todo5's Colab tool (sessions, setup, next, Figure A's analysis, the first GPU check, estimate processes under a supervisor with one retry, the cost checks against 340 and 50, Figure B's analysis, watch, stop, classify, drivecheck, finish-check and consult flags).
- `todo5_upload_wandb.py`: uploads todo5's records to W&B (group `exp07-todo5`) without any estimate value and writes the W&B fields back into the records.
- `exp07_todo5_check.py`: todo5's summary (pass criteria 1 to 9) from the records on Drive, with no value in its Markdown.
- `notebooks/todo5_colab.ipynb`: the Colab notebook of todo5's CPU runtimes (Figure A's and Figure B's analyses, drivecheck, W&B and the summary) and A100 sessions (the first check and the estimates).
"""


def undo_part15_readme(text):
    """Commit 34's README from today's: the part 15 section (with its line breaks) found exactly once and taken out."""
    assert text.count(TOOLS15) == 1
    return text.replace(TOOLS15, "", 1)


def test_14_the_readme_has_the_part_15_section_once_and_undoes_to_commit_34():
    # the checks below are commit 35's
    text = undo_part16_readme(undo_todo4_results_readme(README.read_bytes().decode("utf-8")))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256
    assert len(text.splitlines()) == README_LINES and len(data) == README_BYTES
    assert text.count(TOOLS15) == 1 and text.endswith(TOOLS15)  # after the last Tools section, nothing after it
    assert text.count("## Tools (part 15)") == 1
    before = text[:-len(TOOLS15)]
    assert before.rstrip("\n").split("\n## ")[-1].startswith("Tools (part 14b)\n")
    lines = TOOLS15[1:-1].split("\n")
    assert lines[0] == "## Tools (part 15)"
    assert [x.split(":")[0] for x in lines[1:]] == [
        "- `todo5_items.py` (part 15a)", "- `todo5_estimate.py` (part 15a)", "- `todo5_figa.py` (part 15a)",
        "- `todo5_figb.py` (part 15a)", "- `todo5_run.py`", "- `todo5_upload_wandb.py`", "- `exp07_todo5_check.py`",
        "- `notebooks/todo5_colab.ipynb`"]
    for x in lines[1:]:  # one sentence each
        assert x.endswith(".") and ". " not in x, x
    assert "\u2014" not in text  # no em dash
    undone = undo_part15_readme(text)
    assert sha(undone) == README_COMMIT34_SHA256 and len(undone.splitlines()) == README_COMMIT34_LINES
    assert undone == before
    with pytest.raises(AssertionError):
        undo_part15_readme(undone)
    with pytest.raises(AssertionError):
        undo_part15_readme(text + TOOLS15)


# ----------------------------------------------------------------------------- item 13: the notebook (sec. 5)

# Test-only inputs for argparse; the notebook's own cells stay empty strings
SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-26T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", RUN="l3_b262144_s2", STOP_PROCESS="20261226T150000Z",
              CLASSIFY_PROCESS="20261226T150000Z", OLD_SESSION="20261226T140000Z")
EMPTY = ("COMMIT", "UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED", "READ_AT", "RUN", "STOP_PROCESS",
         "CLASSIFY_PROCESS", "FLAG", "NOTE", "OLD_SESSION")
UNIT_NAMES = ("UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED")
SECRET_NOTE = "新しく上げたnotebookでは、Colabのシークレット `WANDB_API_KEY` の「ノートブックからのアクセス」をもう一度オンにしてから実行する"


def steps_of(src):
    """The steps of a code cell, in order: todo5_run.py's arguments (from its !python lines and its subprocess lists)
    and the summary's and W&B's scripts by name."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo5_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo5_run\.py", "([\w-]+)"', line)
        if m:
            out.append([m.group(1)] + (["flag_x", "--note", "the user's words"] if m.group(1) == "resolve" else []))
        for script in ("exp07_todo5_check.py", "todo5_upload_wandb.py"):
            if TOOL + script in line:
                out.append([script])
    return out


HEADS = ("## 0.", "# A.", "# S.", "# B1.", "# B2.", "# 見ていなくてよいとき", "# 必要なときだけ")


def sections(cells):
    """{section: [(cell index, cell)]} by the notebook's top headings."""
    out, name = {}, None
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown":
            for line in "".join(c["source"]).splitlines():
                if line.startswith(HEADS):
                    name = line.split()[1]
        out.setdefault(name, []).append((i, c))
    return out


def src(c):
    return "".join(c["source"])


def test_13_the_notebook_is_valid_and_uses_only_todo5s_three_tools_in_order():
    R5 = _load("todo5_run", "exp07_todo5_run_tool")
    text = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert "\u2014" not in text  # no em dash
    cells = nb["cells"]
    code = []
    for c in cells:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            code.append(src(c))
    # every command is one of the three tools', and todo5_run.py's arguments parse
    for t in code:
        for line in t.splitlines():
            if line.startswith("!"):
                assert (line.startswith("!python -m pip install ") or line.startswith('!python -c "import torch;')
                        or any(line.startswith(f"!python -u {TOOL}{x}") for x in TOOLS5)), line
            for path in re.findall(r"/content/optim-cbs/experiments/[\w/.-]+\.py", line):
                assert path in {TOOL + x for x in TOOLS5}, path
        for args in steps_of(t):
            if args[0].endswith(".py"):
                continue
            R5.parse(args)  # argparse exits on a bad command
        assert not re.search(r"todo[1-4]_run\.py|todo[1-4]_upload_wandb|exp07_todo[1-4]_check|exp07_group\.py|"
                             r"train_exp07\.py|figb_estimate\.py|todo5_estimate\.py|todo5_fig[ab]\.py", t), t
    sec = {k: [x for _, c in v if c["cell_type"] == "code" for x in steps_of(src(c))]
           for k, v in sections(cells).items()}
    begin = ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"]
    end = ["session", "end", "--units", "80"]
    assert list(sec) == [None, "0.", "A.", "S.", "B1.", "B2.", "見ていなくてよいとき（任意）", "必要なときだけ"]
    assert sec[None] == [] and sec["0."] == [["probe"]]
    assert sec["A."] == [begin, ["setup", "--cpu"], ["next"], ["figa", "--units-now", "90"], end, ["finish-check"]]
    assert sec["S."] == [begin, begin + ["--appendix"], ["setup"], ["next"], ["first-check", "--units-now", "90"],
                         ["start", "l3_b262144_s2", "--units-now", "90"], ["watch"], end, ["finish-check"]]
    assert sec["B1."] == [begin, ["setup", "--cpu"], ["next"], ["figb", "--scope", "line3", "--units-now", "90"],
                          ["figb", "--scope", "all", "--units-now", "90"], end, ["finish-check"]]
    # B2: drivecheck, W&B, the summary, W&B (the summary uploaded)
    assert sec["B2."] == [begin, ["setup", "--cpu"], ["drivecheck"], ["todo5_upload_wandb.py"],
                          ["exp07_todo5_check.py"], ["todo5_upload_wandb.py"], end, ["finish-check"]]
    assert sec["見ていなくてよいとき（任意）"] == [["watch"], ["finish-check"]]
    assert sec["必要なときだけ"] == [
        ["stop", "--process", "20261226T150000Z"], ["classify", "--process", "20261226T150000Z"],
        ["resolve", "flag_x", "--note", "the user's words"], ["session", "units", "--units", "90"],
        ["session", "purchase", "--units-added", "10"],
        ["session", "end", "--units", "90", "--session", "20261226T140000Z", "--from-other-runtime"]]
    # section 0: one COMMIT, the mount, the Drive API's permission, the clone checked against COMMIT, the packages
    assert sum(t == 'COMMIT = ""' for t in code) == 1
    assert any('drive.mount("/content/drive")' in t for t in code) and any("auth.authenticate_user()" in t
                                                                           for t in code)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in code) == 1
    assert sum("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in code) == 1
    assert sum(t.strip() == "!python -m pip install wandb==0.30.0" for t in code) == 2  # A100 and CPU
    assert not any(re.search(r"pip install .*(numpy|matplotlib)", t) for t in code)  # their versions not pinned


def test_13_unit_cells_are_empty_and_their_explanations_give_no_example_number():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    seen = set()
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        t = src(c)
        for name in EMPTY:
            for m in re.finditer(rf"^{name} = (.*)$", t, re.M):
                assert m.group(1) == '""', (i, name, m.group(1))
                seen.add(name)
        if any(re.search(rf"^{n} = ", t, re.M) for n in UNIT_NAMES + ("READ_AT",)):
            j = i - 1
            while cells[j]["cell_type"] != "markdown":
                j -= 1
            md = src(cells[j])
            assert "例" not in md and "e.g." not in md and "for example" not in md, (i, md)
            assert not re.search(r"\d\s*(ユニット|units?\b)", md), (i, md)  # no number of units
            assert not re.search(r"(UNITS_\w+|READ_AT)`?\s*(=|に|:|：)\s*[`\"]?\d", md), (i, md)
            assert not re.search(r"\d{4}-\d{2}-\d{2}", md), (i, md)  # no example date for READ_AT
    assert seen == set(EMPTY)


def test_13_the_unmount_and_the_runtimes_end_only_after_finish_check_says_ok():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sec_of = {i: k for k, v in sections(cells).items() for i, _ in v}
    ok_line = 'FINISH_OK = r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == ["OK"]'
    setters = []
    ends = 0
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        t = src(c)
        if "FINISH_OK =" in t:
            assert ok_line in t and f'"{TOOL}todo5_run.py", "finish-check"]' in t, t
            assert t.index('"finish-check"') < t.index(ok_line)
            setters.append(i)
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            ends += 1
            lines = t.splitlines()
            at = lines.index("if FINISH_OK:")
            for k, line in enumerate(lines):
                if "runtime.unassign()" in line or "flush_and_unmount" in line:
                    assert k > at and line.startswith("    "), t  # inside the if
            if ok_line in t:  # the unattended cell runs finish-check itself
                assert t.index(ok_line) < t.index("if FINISH_OK:")
            last = max(s for s in setters if s <= i)  # FINISH_OK from this section's own finish-check
            assert sec_of[last] == sec_of[i], (i, last)
            assert 'print("finish-check が OK でないので、mountを外さず、ランタイムも切らない")' in t
    assert ends == 5  # A, S, B1, B2 and the unattended section


def test_13_the_secret_note_comes_before_every_cell_that_reads_the_wandb_key():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    users = 0
    for i, c in enumerate(cells):
        t = src(c)
        if c["cell_type"] != "code" or "WANDB_API_KEY" not in t:
            continue
        users += 1
        assert cells[i - 1]["cell_type"] == "markdown" and SECRET_NOTE in src(cells[i - 1]), i
        # the key goes only into the child's environment and never onto the screen
        assert 'env["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")' in t and "env=env" in t
        assert '.replace(env["WANDB_API_KEY"], "<key>")' in t and "del env" in t
        assert TOOL + "todo5_upload_wandb.py" in t
    assert users == 2


# ----------------------------------------------------------------------------- item 15: sec. 7's appearance fixes

@pytest.fixture
def kept_figs(monkeypatch):
    """The figures a drawing function makes, kept open (its plt.close only records them) and closed afterwards."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    real, figs = plt.close, []
    monkeypatch.setattr(plt, "close", lambda fig=None: figs.append(fig))
    yield figs
    for f in figs:
        real(f)


def write_point(est, rid, step, values, factor):
    """A made-up estimate .json with only what draw_appendix_matrices reads (main per-matrix U values and the
    bound factor)."""
    from test_exp07_part15a_world import FB
    prefix = Path(est) / rid / f"step{step:07d}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    per = {name: dict(token=v) for name, v in values.items()}
    comps = dict(bnd_factors={FB.BND: factor}, versions=dict(main=dict(per_matrix=dict(U=per))))
    prefix.with_name(prefix.name + ".json").write_text(json.dumps(dict(composites=comps)))


def main_run(line, points):
    from test_exp07_part15a_world import I5
    return dict(run_id=f"run_l{line}_b{I5.MAIN_BATCH}_p4_s2", line=line, batch=I5.MAIN_BATCH, seed=2,
                role="required", points=points)


def test_15_the_per_matrix_figure_keeps_left_out_points_apart_and_counts_the_matrices(kept_figs, tmp_path):
    from test_exp07_part15a_world import FB
    factor = 3.0
    five = [f"m{k}" for k in range(5)]
    val = {(s, n): 1000.0 * (k + 1) + s for s in (100, 141, 200, 400, 566) for k, n in enumerate(five)}
    # line 3: five matrices, left-out points at 141 (off the grid) and 566, non-finite weights at 283
    pts3 = [dict(step=100, status="estimated", drawn=True), dict(step=141, status="estimated", drawn=False),
            dict(step=200, status="estimated", drawn=True), dict(step=283, status="nonfinite_weights", drawn=False),
            dict(step=400, status="estimated", drawn=True), dict(step=566, status="estimated", drawn=False)]
    r3 = main_run(3, pts3)
    for p in pts3:
        if p["status"] == "estimated":
            write_point(tmp_path, r3["run_id"], p["step"], {n: val[(p["step"], n)] for n in five}, factor)
    # line 2: two points whose composites hold 2 and 3 matrices
    pts2 = [dict(step=100, status="estimated", drawn=True), dict(step=200, status="estimated", drawn=True)]
    r2 = main_run(2, pts2)
    write_point(tmp_path, r2["run_id"], 100, dict(a=10.0, b=20.0), factor)
    write_point(tmp_path, r2["run_id"], 200, dict(a=11.0, b=21.0, c=31.0), factor)
    # line 1: no estimated point
    r1 = main_run(1, [dict(step=100, status="missing", drawn=False)])
    figs = kept_figs
    FB.draw_appendix_matrices([r1, r2, r3], tmp_path, tmp_path / "m.png", tmp_path / "m.pdf")
    fig = figs[-1]
    ax1, ax2, ax3 = fig.axes
    assert [a.get_title() for a in (ax1, ax2, ax3)] == [f"{FB.LEGEND[1]}: no estimated point",
                                                        f"{FB.LEGEND[2]}: up to 3 matrices",
                                                        f"{FB.LEGEND[3]}: 5 matrices"]
    assert all("48" not in a.get_title() for a in fig.axes)
    # line 3: the left-out points kept with their values as hollow markers, one set per matrix
    out = [ln for ln in ax3.get_lines() if ln.get_gid() == "appendix_matrices_left_out"]
    assert len(out) == 5
    for ln in out:
        assert list(ln.get_xdata()) == [141, 566] and ln.get_marker() == "o" and ln.get_linestyle() == "None"
        assert ln.get_markerfacecolor() == "white"
    assert sorted(tuple(ln.get_ydata()) for ln in out) == sorted(
        (val[(141, n)] * factor, val[(566, n)] * factor) for n in five)
    plain = [ln for ln in ax3.get_lines() if ln.get_gid() is None]
    solid = [ln for ln in plain if ln.get_linestyle() == "-"]
    dotted = [ln for ln in plain if ln.get_linestyle() == ":"]
    assert sorted(tuple(ln.get_xdata()) for ln in solid) == [(200, 400)] * 5  # only drawn points joined solid
    assert sorted(tuple(ln.get_xdata()) for ln in dotted) == sorted([(100, 141), (141, 200), (400, 566)] * 5)
    assert all(d.get_alpha() < s.get_alpha() for d in dotted for s in solid)  # fainter
    nf = [ln for ln in ax3.get_lines() if ln.get_gid() == "appendix_matrices_nonfinite_weights"]
    assert len(nf) == 1 and list(nf[0].get_xdata()) == [283, 283]
    # line 2: every point drawn, so nothing hollow or dotted
    assert not [ln for ln in ax2.get_lines() if ln.get_gid() or ln.get_linestyle() == ":"]
    assert not ax1.get_lines()
    (leg,) = fig.legends
    assert [t.get_text() for t in leg.get_texts()] == ["point drawn in the main figure",
                                                       "point left out of the main figure",
                                                       "non-finite weights (no values)"]
    assert leg.get_frame().get_alpha() == 1
    # the caption names how left-out points are drawn and no longer says 48
    assert "the 48 matrices' values" not in FB.CAPTION and "figB_appendix_matrices (the per-matrix values;" in FB.CAPTION
    assert "hollow markers with dotted, fainter segments" in FB.CAPTION


def versions_point(step, v):
    from test_exp07_part15a_world import FB
    vals = {name: dict(bnd_tau0p9=v * (k + 1), token=v * (k + 1), nonfinite=False, infinite=False)
            for k, (name, _) in enumerate(FB.APPX_VERSIONS)}
    return dict(step=step, status="estimated", drawn=True, values=vals)


def test_15_the_versions_figures_legends_sit_outside_their_axes_and_figure_as_legend_is_opaque(kept_figs, tmp_path):
    from test_exp07_part15a_world import FA, FB
    runs = [main_run(line, [versions_point(s, 100.0 * line + s) for s in (100, 200, 400)]) for line in (1, 2, 3)]
    figs = kept_figs
    FB.draw_appendix_versions(runs, tmp_path / "v.png", tmp_path / "v.pdf")
    fig = figs[-1]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    assert len(fig.axes) == 4
    for ax in fig.axes:
        leg = ax.get_legend()
        assert leg is not None and leg.get_frame().get_alpha() == 1
        lb, ab = leg.get_window_extent(r), ax.get_window_extent(r)
        assert lb.y1 <= ab.y0  # below the axes: it covers no line
        assert lb.x0 >= 0 and lb.y0 >= 0 and lb.x1 <= fw and lb.y1 <= fh  # and inside the figure
    # Figure A: the legend opaque, where it was
    grecs = [dict(line=3, batch=b, main=dict(Sbar=s, S1=s, marks={})) for b, s in ((65536, 4000.0), (262144, 1500.0))]
    lines_out = [dict(k=0, line=3, fits=dict(main=dict(status="not_fitted")))]
    FA.draw(grecs, lines_out, tmp_path / "a.png", tmp_path / "a.pdf")
    leg = figs[-1].axes[0].get_legend()
    assert leg.get_frame().get_alpha() == 1 and leg._loc == 1  # upper right
    assert [t.get_text() for t in leg.get_texts()] == [FA.LEGEND[3], "slope $-1$"]
