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

文書のテストは部分17で test_exp07_docs.py に移した
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)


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
