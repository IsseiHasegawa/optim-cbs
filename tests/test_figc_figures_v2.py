"""Spec 16-6 (exp03 TODO14, Figure C drawn again after the results): scripts/track3_figc_figures_v2.py, from the made-up
bundle of tests/test_figc_figures.py (S-A's world) and, where it is in the repository, the opened bundle. Nothing is
written outside tmp_path but matplotlib's cache folder."""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="figc_mpl_"))
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
import track3_figc_figures as G  # noqa: E402
import track3_figc_figures_v2 as V  # noqa: E402
from test_figc_figures import ref_bundle, write_bundle  # noqa: E402

LEVELS = ("0929", "0975")
OPENED = REPO / "experiments" / "exp03_track3_baseline" / "results" / "todo14_open" / "figc_bundle.json"


def files(out, tag="_v2"):
    return [out / f"todo14_figC{tag}_b{lv}.{ext}" for lv in LEVELS for ext in ("pdf", "png")] + \
        [out / f"todo14_captions{tag}.md"]


def fit(bundle):
    """The made-up curves may start above the fixed top of the vertical axis; scale every loss into (y_bottom, top)
    so that the checks below test the tool, not the made-up numbers."""
    b = copy.deepcopy(bundle)
    for r in b["runs"].values():
        r["evals"] = [[k, t, min(l, 5.0)] for k, t, l in r["evals"]]
        r["final_val_loss"] = r["evals"][-1][2]
    return b


def test_five_files_and_captions(tmp_path):
    res, out = tmp_path / "res", tmp_path / "fig"
    write_bundle(res, fit(ref_bundle()))
    assert V.main(["--results", str(res), "--out", str(out)]) == 0
    assert all(f.exists() for f in files(out))
    text = files(out)[-1].read_text()
    for lv in LEVELS:
        assert f"## todo14_figC_v2_b{lv}" in text
    assert text.count("Drawn after the results; the pre-registered form (with the token axis) is in the appendix.") == 2
    from PIL import Image
    for lv in LEVELS:
        dpi = Image.open(out / f"todo14_figC_v2_b{lv}.png").info.get("dpi")
        assert dpi is not None and round(dpi[0]) == 300


def test_no_overwrite_and_the_pre_registered_figures_untouched(tmp_path):
    res, out = tmp_path / "res", tmp_path / "fig"
    write_bundle(res, fit(ref_bundle()))
    out.mkdir()
    old = out / "todo14_figC.png"
    old.write_bytes(b"pre-registered figure")
    assert V.main(["--results", str(res), "--out", str(out)]) == 0
    assert old.read_bytes() == b"pre-registered figure"
    before = {f: f.read_bytes() for f in files(out)}
    assert V.main(["--results", str(res), "--out", str(out)]) == 2
    assert {f: f.read_bytes() for f in files(out)} == before


def test_a_fix_bundle_adds_fix_before_v2(tmp_path):
    res, out = tmp_path / "res", tmp_path / "fig"
    write_bundle(res, fit(ref_bundle()))
    write_bundle(res / "fix1", fit(ref_bundle()))
    assert V.main(["--results", str(res), "--out", str(out)]) == 0
    assert all(f.exists() for f in files(out, "_fix1_v2"))


@pytest.mark.parametrize("batch, text", [(2 * 524288, "2×"), (4 * 524288, "4×")])
def test_the_big_label_is_read_from_the_bundle(batch, text):
    b = ref_bundle()
    b["figure_inputs"]["levels"]["0929"]["big_batch"] = batch
    assert V.label(b, "big", "0929") == f"Constant batch ($B$ = {text})"


def test_a_big_batch_that_is_neither_2x_nor_4x_is_refused():
    b = ref_bundle()
    b["figure_inputs"]["levels"]["0975"]["big_batch"] = 3 * 524288
    with pytest.raises(V.Refuse):
        V.big_text(b, "0975")


def test_a_value_above_the_fixed_top_is_refused(tmp_path):
    res, out = tmp_path / "res", tmp_path / "fig"
    b = fit(ref_bundle())
    unit = b["figure_inputs"]["conditions"]["0929|adapt"]["units"][0]
    ev = b["runs"][unit]["evals"]
    ev[len(ev) // 2][2] = V.Y_TOP + 0.5
    write_bundle(res, b)
    assert V.main(["--results", str(res), "--out", str(out)]) == 2
    assert not any(f.exists() for f in files(out))


def test_a_level_without_S_bar_is_refused(tmp_path):
    res, out = tmp_path / "res", tmp_path / "fig"
    b = fit(ref_bundle())
    b["figure_inputs"]["levels"]["0975"]["S_bar"] = None
    write_bundle(res, b)
    assert V.main(["--results", str(res), "--out", str(out)]) == 2


def test_the_data_side_is_the_spec_16_5_tool():
    assert V.base is G


@pytest.mark.skipif(not OPENED.exists(), reason="the opened bundle is not in this tree")
def test_the_opened_bundle(tmp_path):
    b = json.loads(OPENED.read_text())
    assert [V.big_text(b, lv) for lv in LEVELS] == ["4×", "2×"]
    assert [f"{b['figure_inputs']['levels'][lv]['L_A']:.3f}" for lv in LEVELS] == ["3.279", "3.279"]
    rg = G.ranges(b, G.MAIN_CONDS)
    for lv in LEVELS:
        d = V.drawn(b, rg, lv)
        assert set(d) == set(V.ORDER)
        assert all(v["x"][0] >= V.X_LEFT for v in d.values())
