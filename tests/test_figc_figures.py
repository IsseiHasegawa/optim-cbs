"""Spec 16-5 sec. 9 and 12 (exp03 TODO14, Figure C): scripts/track3_figc_figures.py, from made-up bundles. The curves
and the expected ranges are the reference values' (todo14_design/16-5_reference_values_2026-12-07.json, figure: S-A's
world, computed apart from the tool); nothing is written outside tmp_path but matplotlib's cache folder."""
import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="figc_mpl_"))
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_figc_figures as G  # noqa: E402
import track3_figc_open as O  # noqa: E402

REF = json.loads((REPO / O.REF_REL).read_text())
FIG = REF["figure"]
LEVELS = ("0929", "0975")
NAMES = ["todo14_figC", "todo14_figS_replay", "todo14_figS_dataorder"]
REL = 1e-12


def close(x, y):
    return x == 0 if y == 0 else abs(x - y) <= REL * abs(y)


def moved_curves():
    """The reference curves, each moved up or down onto S-A's final loss. In the reference values (version 3) the six
    curves of bbar|0975 end at S-D's final losses while figure_C and appendix_F7 were computed with S-A's; a curve is
    its final loss plus a shape (sec. 3), so moving it by the difference gives the curve the ranges were computed
    from. Returns the curves and the keys moved."""
    LA, out, moved = REF["worlds"]["S-A"]["L"], {}, []
    for key, c in FIG["curves"].items():
        d = LA[key] - c["evals"][-1][2]
        if d:
            moved.append(key)
        out[key] = dict(steps=c["steps"], evals=[[k, t, l + d] for k, t, l in c["evals"]] if d else c["evals"])
    return out, moved


def ref_bundle():
    """A bundle of S-A's world: the reference curves (moved_curves) as the counted runs of the main data order."""
    res = REF["results"]["S-A"]
    runs, units = {}, {}
    for key, c in moved_curves()[0].items():
        cond, lv, seed = key.split("|")
        unit = f"{cond}-mu{lv}-s{seed}"
        B = {"q": 131072, "x1": 524288, "big": FIG["curve_params"]["big_batch"][lv]}.get(cond)
        runs[unit] = {"steps": c["steps"], "evals": c["evals"], "batch_tokens": B,
                      "final_val_loss": c["evals"][-1][2], "class": "counted", "reason": None}
        units.setdefault(f"{lv}|{cond}", []).append(unit)
    levels = {lv: dict(S_bar=res["levels"][lv]["S_bar"], L_A=res["levels"][lv]["L_A"], T=REF["common"]["T"][lv],
                       big_batch=FIG["curve_params"]["big_batch"][lv]) for lv in LEVELS}
    conditions = {f"{lv}|{c}": dict(units=units.get(f"{lv}|{c}", []), left_out=[]) for lv in LEVELS
                  for c in O.FIG_CONDS}
    f8 = {}
    for no in (4, 7, 8, 9, 10, 11):
        for lv in LEVELS:
            r = res["comps"][f"{no}|{lv}"]
            f8[f"{no}|{lv}"] = dict(no=no, label=r["label"], seeds=r["seeds"], d=r["d"], n=r["n"], dbar=r.get("dbar"),
                                   thr=r.get("thr"), n_diverged=0, n_missing=0)
    return dict(schema=O.BUNDLE_SCHEMA, runs=runs, figure_inputs=dict(levels=levels, conditions=conditions,
                                                                      appendix_f8=f8))


def write_bundle(folder, bundle):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "figc_bundle.json").write_text(json.dumps(bundle))


def run(results, out, *extra):
    return G.main(["--results", str(results), "--out", str(out), *extra])


def outputs(out, tag=""):
    return [out / f"{n}{tag}.{e}" for n in NAMES for e in ("pdf", "png")] + [out / f"todo14_captions{tag}.md"]


def test_the_reference_curves_moved():
    """Only bbar|0975's six curves are moved, and they ended at S-D's final losses (reported, not decided here)."""
    _, moved = moved_curves()
    assert moved == [f"bbar|0975|{s}" for s in (211, 307, 419, 503, 607, 701)]
    assert all(FIG["curves"][k]["evals"][-1][2] == REF["worlds"]["S-D"]["L"][k] for k in moved)


def test_three_figures_and_captions(tmp_path, capsys):
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, ref_bundle())
    assert run(res, out) == 0
    for p in outputs(out):
        assert p.exists() and p.stat().st_size > 0
    assert (out / "todo14_figC.pdf").read_bytes()[:5] == b"%PDF-"
    assert (out / "todo14_figC.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    cap = (out / "todo14_captions.md").read_text()
    assert "Lines: mean over the seeds run for each condition" in cap and "Fig. S?" in cap
    assert "Losses above the highest mean loss at 10% of $S_A$ are cut." in cap
    assert "Runs per condition (levels 0.929/0.975): Adaptive (A) 6/6; Constant 1/4× 3/3" in cap


def test_width_and_dpi(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import image
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, ref_bundle())
    assert run(res, out) == 0
    w = image.imread(out / "todo14_figC.png").shape[1]
    assert w == round(6.5 * 300)


def test_every_run_ends_at_S_bar(tmp_path):
    """J2: (k / steps) * S_bar, the ramp whose steps differ from S_A included; J1: the runs ending at T keep their
    tokens."""
    b = ref_bundle()
    for lv in LEVELS:
        S_bar = b["figure_inputs"]["levels"][lv]["S_bar"]
        for cond in O.FIG_CONDS:
            for r, unit in zip(G.level_runs(b, lv, cond), b["figure_inputs"]["conditions"][f"{lv}|{cond}"]["units"]):
                assert r["xs"][-1] == S_bar
                if cond in ("adapt", "bbar", "ramp", "replay"):
                    assert list(r["xt"]) == [float(t) for _, t, _ in b["runs"][unit]["evals"]]
                    assert r["xt"][-1] == REF["common"]["T"][lv]
                else:
                    assert r["xt"][-1] == S_bar * b["runs"][unit]["batch_tokens"]
    ramp = [b["runs"][f"ramp-mu0929-s{s}"]["steps"] for s in (211, 307, 419)]
    assert len(set(ramp)) == 3  # S_A + 7, - 3, + 11 in the reference curves


def test_the_order_of_the_rescaling():
    """The reference values (sec. 3): k * S_bar / steps misses S_bar at k = steps for some runs; (k / steps) * S_bar
    never does."""
    b = ref_bundle()
    bad_other = 0
    for lv in LEVELS:
        S_bar = b["figure_inputs"]["levels"][lv]["S_bar"]
        for cond in O.FIG_CONDS:
            for unit in b["figure_inputs"]["conditions"][f"{lv}|{cond}"]["units"]:
                k = b["runs"][unit]["steps"]
                assert (k / k) * S_bar == S_bar
                bad_other += k * S_bar / k != S_bar
    assert bad_other == 24


@pytest.mark.parametrize("which, conds", [("figure_C", G.MAIN_CONDS), ("appendix_F7", G.REPLAY_CONDS)])
def test_ranges_are_the_reference_values(which, conds):
    """J3 .. J5."""
    want = FIG[which]
    got = G.ranges(ref_bundle(), conds)
    assert close(got["y_top"], want["y_top"]) and close(got["y_bottom"], want["y_bottom"])
    for lv in LEVELS:
        assert all(close(a, b) for a, b in zip(got["token_range"][lv], want["token_range"][lv]))
    assert set(got["mean_at_tenth"]) == set(want["mean_at_tenth"])
    for k, v in want["mean_at_tenth"].items():
        assert close(got["mean_at_tenth"][k], v)
    assert set(got["per_condition"]) == set(want["per_condition"])
    for k, v in want["per_condition"].items():
        for f in ("start", "end", "first_below", "mean_at_end"):
            assert close(got["per_condition"][k][f], v[f]), (k, f)


def test_a_diverged_run_is_not_drawn(tmp_path):
    """J6: a run the bundle leaves out (diverged, missing) is not in the lines; a condition with no counted run is
    written in the legend with the reason."""
    b = ref_bundle()
    c = b["figure_inputs"]["conditions"]["0929|bbar"]
    unit = c["units"].pop(0)
    c["left_out"].append({"unit": unit, "class": "diverged", "reason": None})
    b["runs"][unit]["evals"][-1][2] = float("nan")
    gone = b["figure_inputs"]["conditions"]["0975|ramp"]
    gone["left_out"] = [{"unit": u, "class": "missing", "reason": "a_diverged"} for u in gone["units"]]
    gone["units"] = []
    rg = G.ranges(b, G.MAIN_CONDS)
    assert rg["lines"][("bbar", "0929")]["n"] == 5 and ("ramp", "0975") not in rg["lines"]
    assert all(math.isfinite(v) for v in rg["lines"][("bbar", "0929")]["mean_s"])
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, b)
    assert run(res, out) == 0
    cap = (out / "todo14_captions.md").read_text()
    assert f"{unit} (diverged)" in cap and "Constant b̄ 5/6" in cap and "Simple ramp 3/0" in cap


def test_dataorder_figure_with_missing_and_diverged_pairs():
    """C6: the pairs only; under a position the diverged and missing pairs; no mean or threshold for n' < 2."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.collections import LineCollection, PathCollection
    b = ref_bundle()
    f8 = b["figure_inputs"]["appendix_f8"]
    f8["9|0929"].update(seeds=[809], d=f8["9|0929"]["d"][:1], n=1, dbar=None, thr=None, n_diverged=1, n_missing=1)
    f8["7|0975"].update(seeds=[], d=[], n=0, dbar=None, thr=None, n_missing=6)
    plt = G.setup_matplotlib()
    fig = G.dataorder_figure(plt, b)
    ax929, ax975 = fig.axes
    texts = [t.get_text() for t in ax929.texts]
    assert "発散1組\n欠け1" in texts
    assert "欠け6" in [t.get_text() for t in ax975.texts]
    # 0929: six positions with points; five with a mean and a threshold (the shifted A vs b-bar has n' = 1)
    assert sum(isinstance(c, PathCollection) for c in ax929.collections) == 6
    assert sum(isinstance(c, LineCollection) for c in ax929.collections) == 2 * 5
    # 0975: replay vs b-bar of the main order has no pair: five positions with points
    assert sum(isinstance(c, PathCollection) for c in ax975.collections) == 5
    plt.close(fig)


def test_no_overwrite_suffix_and_fix(tmp_path):
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, ref_bundle())
    assert run(res, out) == 0
    before = {p: p.read_bytes() for p in outputs(out)}
    assert run(res, out) == 2
    assert {p: p.read_bytes() for p in outputs(out)} == before
    assert run(res, out, "--suffix", "_v2") == 0 and all(p.exists() for p in outputs(out, "_v2"))
    assert run(res, out, "--suffix", "v2") == 2
    b = ref_bundle()
    b["figure_inputs"]["levels"]["0929"]["L_A"] += 0.001
    write_bundle(res / "fix1", b)
    assert run(res, out) == 0 and all(p.exists() for p in outputs(out, "_fix1"))
    (res / "fix2").mkdir()  # not finished: fix1's bundle is not taken
    n = len(os.listdir(out))
    assert run(res, out) == 2 and len(os.listdir(out)) == n


def test_no_bundle(tmp_path):
    assert run(tmp_path / "todo14_open", tmp_path / "figures") == 2
    assert not (tmp_path / "figures").exists()


def test_a_level_without_S_bar_is_not_drawn(tmp_path):
    """E7: |M| = 0 at a level: S_bar and L_A null, the level not drawn, the captions say so."""
    b = ref_bundle()
    b["figure_inputs"]["levels"]["0975"].update(S_bar=None, L_A=None)
    for c in O.FIG_CONDS:
        x = b["figure_inputs"]["conditions"][f"0975|{c}"]
        x["left_out"] = [{"unit": u, "class": "missing", "reason": "a_diverged"} for u in x["units"]]
        x["units"] = []
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, b)
    assert run(res, out) == 0
    assert "Level(s) 0975 are not drawn" in (out / "todo14_captions.md").read_text()


def test_stage2_tokens_must_be_steps_times_B(tmp_path):
    b = ref_bundle()
    b["runs"]["q-mu0929-s211"]["evals"][3][1] += 1
    res, out = tmp_path / "todo14_open", tmp_path / "figures"
    write_bundle(res, b)
    assert run(res, out) == 2 and not out.exists()


def test_no_torch():
    assert "torch" not in sys.modules or "track3_figc_figures" in sys.modules
    src = (REPO / "scripts" / "track3_figc_figures.py").read_text()
    assert "import torch" not in src and "track3_figc_open" not in src
