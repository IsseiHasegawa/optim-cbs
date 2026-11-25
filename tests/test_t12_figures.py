"""Spec 14-9 sec. 11 (exp03 TODO12, implementation 1): scripts/track3_cmp_t12_figures.py, the part t12s33, the gate,
the strings (track3_cmp_t12_strings) and the overlap check (track3_fig_overlap).

The inputs are never hand-written (sec. 9): the 14-8 outputs are made by the real 14-8 tool on the records and
ledgers the real driver writes (tests/test_t12s33_fit.py's world and fit, NB draws), from three scenarios (normal,
many missing, extreme), and committed into a third repository at sec. 1's places. Where the driver's scenarios cannot
make a case, the test changes the read inputs in memory and says so. CPU only; no network, no real cluster folders.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_driver as TD  # noqa: E402
import test_t12s33_fit as TF  # noqa: E402
import test_t12s33_plan as TP  # noqa: E402
import track3_cmp_t12_figures as T  # noqa: E402
import track3_cmp_t12_strings as S  # noqa: E402
import track3_cmp_t12s33_fit as FIT  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
import track3_fig_overlap as OV  # noqa: E402

from matplotlib import pyplot as plt  # noqa: E402

SCRIPTS = ("scripts/track3_cmp_t12_figures.py", "scripts/track3_cmp_t12_strings.py", "scripts/track3_fig_overlap.py")
FIGS = ("t12_fig_A", "t12_fig_F1", "t12_fig_F2", "t12_fig_F3", "t12_fig_F4")
TABLES = ("t12_table_T1", "t12_table_T2", "t12_table_T3", "t12_table_T4", "t12_table_T5", "t12_table_T6",
          "t12_table_T8")
REFUSED = re.compile(r"t12 figures: refused: [a-zA-Z -]+\n")


@pytest.fixture(autouse=True)
def no_project(monkeypatch):
    monkeypatch.delenv("PROJECT", raising=False)


# ----------------------------------------------------------------------------- sec. 9: the three scenarios

def loss(pt, K, scale=1.0, slope=0.15):
    """TD.loss with K* times scale and the slope given (5 decimals, as the log prints)."""
    return 3.28 + slope * (math.log(TF.KSTAR[pt.batch] * scale) - math.log(K))


def scenario_of(scale=None, special=None, seed_shift=0.0):
    """The driver's scenario: K* times scale[(method, beta, batch)]; special[point name] decides that point's runs;
    seed_shift moves the final losses of seeds 2 and 3 at the base beta's 1x (3-2) up and down (sigma-hat tables)."""
    scale, special = scale or {}, special or {}

    def sc(env, pt, K):
        if pt.name in special:
            return special[pt.name](env, pt, K)
        L = loss(pt, K, scale.get((pt.method, pt.beta, pt.batch), 1.0))
        if pt.base_1x and seed_shift:
            L += {"2": seed_shift, "3": -seed_shift}.get(env["CMP_SEED"], 0.0)
        return ("complete", f"{L:.5f}")
    return sc


ALL = [(b, x) for b in PL.BETAS for x in PL.BATCHES]
SCENARIOS = {
    # every point identified; Muon1's K* 8% above MuonW's (a WD effect); MuonH's r(1) above 0.6 (its band at 1x-2x)
    "normal": dict(scale={**{("muon1", b, x): 1.08 for b, x in ALL}, ("muonh", "95", 1048576): 1.3,
                          ("muonh", "975", 2097152): 0.9, ("muon2", "929", 131072): 1.1}),
    # diverged, not bracketed (above and below), unidentified, check pending, a pair stopped short of 0.6 (case 3),
    # the smallest pair missing (case 1), a CI across 0.6, case 4 with R14 below 1/4 (out of range), sigma-hat
    # tables (3-2's seeds apart), a mark of the list the table does not cover
    "missing": dict(scale={("muonh", "95", 2097152): 1020 / 1330, ("muon2", "95", 2097152): 840 / 1330,
                           ("muon1", "929", 1048576): 8.0},  # K* above K_max: not reached, an extrapolated K*
                    special={"muonw_975_131072": lambda env, pt, K: ("diverged", "nan"),
                             "muon2_975_262144": lambda env, pt, K: ("complete", "3.10000"),
                             "muonh_929_2097152": lambda env, pt, K: ("complete", f"{loss(pt, K, slope=0.0003):.5f}")},
                    seed_shift=0.012, waiting=("muon2_929_524288",),
                    marks=[dict(kind="区分B", points=["muonw_95_524288"], text="テストの印", source="改定14")]),
    # Muon2's K* a tenth of the others'; MuonH's R14 just above 1/4 at beta 0.975 and just below 1 at 0.929, so
    # that rho_meas's interval reaches +inf and 0
    "extreme": dict(scale={**{("muon2", b, x): 0.1 for b, x in ALL}, ("muonh", "975", 2097152): 851.7 / 1330,
                           ("muonh", "929", 1048576): 2.0, ("muonh", "929", 2097152): 3397 / 1330}),
}
CACHE = {}


def git(r, *a):
    return subprocess.run(["git", "-C", str(r), "-c", "core.hooksPath=/dev/null", *a], capture_output=True,
                          text=True, check=True)


def commit(r, msg="mock"):
    git(r, "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", msg)


def s33_outputs(name, tmp, monkeypatch):
    """The four 14-8 outputs of a scenario (bytes), made once per session."""
    if name in CACHE:
        return CACHE[name]
    sc = SCENARIOS[name]
    monkeypatch.setattr(TP.LW, "FROZEN", tuple(f for f in TP.LW.FROZEN if (REPO / f).exists()))  # frozen_files
    monkeypatch.setattr(TP.LA, "REPLICA_LEDGER", Path("/nonexistent-replica/ledger/runs"))
    tools = tmp / "tools_clone"
    (tools / FIT.MARKS).parent.mkdir(parents=True)
    (tools / FIT.MARKS).write_text(json.dumps(dict(marks=sc.get("marks", [])), ensure_ascii=False) + "\n")
    subprocess.run(["git", "init", "-q", str(tools)], check=True)
    commit(tools)
    w = TF.world(tmp, monkeypatch, labels=tuple(PL.JOBS), waiting=sc.get("waiting", ()),
                 scenario=scenario_of(sc.get("scale"), sc.get("special"), sc.get("seed_shift", 0.0)))
    _, _, out = TF.fit(w, tools)
    CACHE[name] = {n: (out / n).read_bytes() for n in T.S33_FILES}
    return CACHE[name]


def mock_repo(tmp, files, s33_run=None):
    """The third repository: the four files at results/ (and at results/t12s33_r<n>/), committed; clean."""
    r = tmp / "repo"
    for rel, data in files.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_bytes(data)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    commit(r)
    return r


def placed(files, s33_run=None):
    base = T.RESULTS / (f"t12s33_r{s33_run}" if s33_run else "")
    return {(base / n).as_posix(): b for n, b in files.items()}


@pytest.fixture
def scenario(request, tmp_path, monkeypatch):
    """(name, the four outputs, a clean third repository holding them at results/)."""
    name = request.param
    files = s33_outputs(name, tmp_path / "make", monkeypatch)
    return name, files, mock_repo(tmp_path, placed(files))


def run(repo, out, **kw):
    return T.run("t12s33", out, repo=repo, **kw)


def inputs_of(files):
    return T.Inputs(T.input_files("t12s33", None), placed(files))


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Each scenario's third repository and one run of the part t12s33 on it: {name: dict(files, repo, out, ...)}."""
    got = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("PROJECT", raising=False)
        for name in SCENARIOS:
            tmp = tmp_path_factory.mktemp(name)
            files = s33_outputs(name, tmp / "make", mp)
            repo = mock_repo(tmp, placed(files))
            lines, code = run(repo, tmp / "out")
            got[name] = dict(files=files, repo=repo, out=tmp / "out", lines=lines, code=code)
    return got


def record(r, fig):
    return json.loads((r["out"] / f"{fig}.json").read_text())


def built(files):
    """The figures (drawn, not saved) and the tables of the part t12s33 from the four outputs."""
    return T.build(inputs_of(files), S.Translator())


# ----------------------------------------------------------------------------- 1: the gate

def refused_line(capsys):
    err = capsys.readouterr().err
    assert REFUSED.fullmatch(err), err
    assert not re.search(r"[0-9]|/", err.split("refused: ")[1])  # no number, no path
    return err.split("refused: ")[1].strip()


@pytest.mark.parametrize("name", ["normal"])
def test_1_the_gate_refuses_with_one_line_and_exit_2(name, tmp_path, monkeypatch, capsys):
    files = s33_outputs(name, tmp_path / "make", monkeypatch)
    repo = mock_repo(tmp_path, placed(files))
    monkeypatch.setattr(T, "REPO", repo)  # main() reads this repository; the command line cannot replace it
    out = tmp_path / "out"

    def main(*extra, part="t12s33", where=out):
        return T.main([part, "--out-dir", str(where), *extra])

    assert main(part="all") == 2 and refused_line(capsys) == "not implemented"
    (repo / "stray.txt").write_text("x")
    assert main() == 2 and refused_line(capsys) == "not clean"
    (repo / "stray.txt").unlink()
    rel = next(r for r in placed(files) if r.endswith("t12s33_runs.csv"))
    data = (repo / rel).read_bytes()
    (repo / rel).write_bytes(data + b"\n")
    assert main() == 2 and refused_line(capsys) == "not clean"
    git(repo, "update-index", "--assume-unchanged", rel)  # clean to git status, other bytes than HEAD
    assert main() == 2 and refused_line(capsys) == "input differs from HEAD"
    git(repo, "update-index", "--no-assume-unchanged", rel)
    (repo / rel).write_bytes(data)
    assert main(where=repo / "inside") == 2 and refused_line(capsys) == "out-dir inside the working tree"
    out.mkdir()
    (out / "x").write_text("x")
    assert main() == 2 and refused_line(capsys) == "out-dir not empty"
    (out / "x").unlink()
    git(repo, "rm", "-q", "--cached", rel)
    (repo / ".gitignore").write_text(Path(rel).name + "\n")  # the file stays, ignored, not in HEAD
    commit(repo)
    assert main() == 2 and refused_line(capsys) == "input not committed"
    assert not any(out.iterdir())


def test_1_a_check_inputs_output_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(TP.LW, "FROZEN", tuple(f for f in TP.LW.FROZEN if (REPO / f).exists()))
    monkeypatch.setattr(TP.LA, "REPLICA_LEDGER", Path("/nonexistent-replica/ledger/runs"))
    tools = tmp_path / "tools_clone"
    (tools / FIT.MARKS).parent.mkdir(parents=True)
    (tools / FIT.MARKS).write_text('{"marks": []}\n')
    subprocess.run(["git", "init", "-q", str(tools)], check=True)
    commit(tools)
    w = TD.check_world(tmp_path / "w", monkeypatch)
    assert w.run(mode="check", label="check") == 0
    _, res, out = TF.fit(w, tools)
    assert res["mode"] == "check inputs"  # the real 14-8 --check-inputs output
    repo = mock_repo(tmp_path, placed({n: (out / n).read_bytes() for n in T.S33_FILES}))
    monkeypatch.setattr(T, "REPO", repo)
    monkeypatch.setattr(T, "Inputs", lambda *a: pytest.fail("an input was read after the gate refused"))
    assert T.main(["t12s33", "--out-dir", str(tmp_path / "o")]) == 2
    assert refused_line(capsys) == "check inputs output"


def test_1_the_mode_the_gate_wants_is_what_14_8_writes():
    src = (REPO / "scripts" / "track3_cmp_t12s33_fit.py").read_text()
    assert f'"check inputs" if check_inputs\n                  else "{T.PRODUCTION}"' in src


# ----------------------------------------------------------------------------- 2: what is never read

def test_2_the_tools_name_no_place_they_must_not_read():
    for rel in SCRIPTS:
        src = (REPO / rel).read_text()
        for word in ("q2/points", "q2/logs", "runs_q2", "runs_t12s33", "t12s33_plan", "PROJECT", "os.environ"):
            assert word not in src, (rel, word)


RUNNER = '''
import json, os, sys
from pathlib import Path
sys.path.insert(0, {scripts!r})
import matplotlib
import track3_cmp_t12_figures as T
repo, out1, out2 = sys.argv[1:4]
T.run("t12s33", Path(out1), repo=Path(repo))  # the font cache is made here
opened = []

def hook(event, args):
    if event == "open":
        path, mode, flags = args
        if isinstance(path, int):
            return
        if isinstance(mode, str):
            write = any(c in mode for c in "wax+")
        else:
            write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        if not write:
            opened.append(os.fspath(path))
sys.addaudithook(hook)
T.run("t12s33", Path(out2), repo=Path(repo))
print(json.dumps(dict(opened=opened, mpl=str(Path(matplotlib.__file__).parent), prefixes=[sys.prefix, sys.base_prefix])))
'''


def test_2_only_the_inputs_are_opened_for_reading_while_drawing(ran, tmp_path):
    r = ran["normal"]
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER.format(scripts=str(REPO / "scripts")))
    env = {k: v for k, v in os.environ.items() if k != "PROJECT"}
    env["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
    res = subprocess.run([sys.executable, str(runner), str(r["repo"]), str(tmp_path / "o1"), str(tmp_path / "o2")],
                         capture_output=True, text=True, env=env, check=True)
    got = json.loads(res.stdout.splitlines()[-1])
    skip = [Path(got["mpl"]).resolve(), (tmp_path / "mplconfig").resolve()] + [Path(p).resolve()
                                                                                for p in got["prefixes"]]
    seen = {Path(p).resolve() for p in got["opened"]}
    left = {p for p in seen if not any(p == s or s in p.parents for s in skip)}
    want = {(r["repo"] / rel).resolve() for rel in placed(r["files"])}
    assert left == want


# ----------------------------------------------------------------------------- 3: every file, no overlap, 8 pt

@pytest.mark.parametrize("name", list(SCENARIOS))
def test_3_t12s33_writes_every_figure_and_table_without_overlaps(ran, name):
    r = ran[name]
    names = sorted(p.name for p in r["out"].iterdir())
    want = sorted([f"{f}{ext}" for f in FIGS for ext in (".pdf", ".png", "_caption.tex", ".json")]
                  + [f"{t}.{ext}" for t in TABLES for ext in ("csv", "tex")] + ["t12_record_t12s33.json"])
    assert names == want
    assert r["code"] == 0
    for f in FIGS:
        assert record(r, f)["overlaps"] == []
        assert (r["out"] / f"{f}.pdf").read_bytes().startswith(b"%PDF")
    figs, _ = built(r["files"])
    for F in figs:
        sizes = [t.get_fontsize() for t, _ in OV.texts_of(F.fig)]
        assert sizes and min(sizes) >= 8
        assert {t.get_fontsize() for t, _ in OV.texts_of(F.fig) if t.get_gid() == OV.HEADING} == {T.FS_HEAD}
        plt.close(F.fig)


# ----------------------------------------------------------------------------- 4: what is not drawn

def test_4_points_without_a_value_are_not_drawn_but_listed(ran):
    r = ran["missing"]
    d = inputs_of(r["files"])
    gone = {p["name"]: p for p in d.points.values() if p["state"] != FIT.IDENT}
    assert {p["state"] for p in gone.values()} == {"発散", "はさめず（届かず）", "未同定", "はさめず", "確かめ未了"}
    rec = record(r, "t12_fig_F3")
    drawn = {x["item"] for x in rec["drawn"] if x["what"] == "point"}
    missed = {x["item"]: x for x in rec["not_drawn"]}
    cap = (r["out"] / "t12_fig_F3_caption.tex").read_text()
    t8 = (r["out"] / "t12_table_T8.csv").read_text()
    for p in gone.values():
        lab = T.point_label(p)
        assert lab not in drawn and missed[lab]["state"] == p["state"]
        assert missed[lab]["state_en"] == S.lookup(p["state"]) and T.latex(lab) in cap
        assert f"not drawn,{lab},state,{p['state']},{S.lookup(p['state'])}" in t8
    figs, _ = built(r["files"])
    for F in figs:
        texts = [t.get_text() for t in F.fig.texts]
        n = len(F.not_drawn)
        if F.name != "t12_fig_A":  # A counts its panel (below)
            assert any((f"Not drawn: {n} (caption)" if n else "Not drawn: none") in t for t in texts)
        plt.close(F.fig)
    a = record(r, "t12_fig_A")
    nd_a = [x for x in a["not_drawn"] if x["panel"] == "A"]
    assert any(f"Not drawn: {len(nd_a)} (caption)" in t for t in [x for x in _fig_texts(r, "t12_fig_A")])


def _fig_texts(r, fig):
    figs, _ = built(r["files"])
    out = [t.get_text() for F in figs if F.name == fig for t in F.fig.texts]
    for F in figs:
        plt.close(F.fig)
    return out


def test_4_extrapolated_values_are_never_drawn(ran):
    r = ran["missing"]
    res = json.loads(r["files"]["t12s33_result.json"])
    ext = {p["kstar_extrapolated"] for p in res["points"] if p["kstar_extrapolated"] is not None}
    assert ext
    for f in FIGS:
        for x in record(r, f)["drawn"]:
            assert x.get("y") not in ext and x.get("low") not in ext and x.get("high") not in ext


def test_4_rule_result_and_not_drawn_are_written_apart(ran):
    r = ran["missing"]
    a = record(r, "t12_fig_A")
    assert [x["item"] for x in a["rule_results"]] == ["Muon2 measured CBS"]
    assert a["rule_results"][0]["text_en"] == "no pair above 0.6 up to 4× (rule result)"
    assert [x["item"] for x in a["not_drawn"] if x["what"] == "band"] == ["MuonH measured CBS band"]
    assert "Muon2 measured CBS" not in {x["item"] for x in a["not_drawn"]}
    cap = (r["out"] / "t12_fig_A_caption.tex").read_text()
    assert "Rule result: Muon2 measured CBS: no pair above 0.6 up to 4$\\times$ (rule result)." in cap
    assert "Not drawn (1): MuonH measured CBS band (undetermined within error (a CI crosses 0.6))." in cap
    assert any("; Rule result: 1 (caption)" in t for t in _fig_texts(r, "t12_fig_A"))


# ----------------------------------------------------------------------------- 5: the bands of A

def test_5_the_bands_of_a(ran):
    bands = {n: [x for x in record(ran[n], "t12_fig_A")["drawn"] if x["what"] == "band"] for n in ran}
    assert sorted((x["tokens"], x["members"], x["color"]) for x in bands["normal"]) == [
        ([524288, 1048576], ["MuonH"], T.BLUE), ([1048576, 2097152], ["MuonW", "Muon1", "Muon2"], T.GRAY)]
    assert [(x["tokens"], x["members"], x["color"]) for x in bands["missing"]] == [
        ([1048576, 2097152], ["MuonW", "Muon1"], T.ORANGE)]
    d = inputs_of(ran["normal"]["files"])
    for x in bands["normal"]:
        for name in x["members"]:
            m = next(k for k, v in T.NAME.items() if v == name)
            c = d.q2cond[(m, "95")]["cbs"]
            assert c["status"] == T.DECIDED and c["pair_tokens"] == x["tokens"]
    figs, _ = built(ran["normal"]["files"])
    ax = figs[0].fig.axes[0]
    spans = [p for p in ax.patches if p.get_alpha() == 0.15]
    assert len(spans) == 2  # one band per range
    for F in figs:
        plt.close(F.fig)


# ----------------------------------------------------------------------------- 8: the strings

def test_8_every_row_of_the_table_is_translated():
    fill = {"{X}": "r(1)", "{name}": "WD", "{rest}": "何か"}
    for ja, en in S.ROWS:
        text = ja
        for k, v in fill.items():
            text = text.replace(k, v)
        want = en.replace("{X}", "1×→2×").replace("{name}", "WD").replace("{rest}", "何か")
        assert S.lookup(text) == want, ja


def test_8_templates_are_filled_and_the_rest_is_other():
    assert S.lookup("決まらない（r(1/2)より上の組が欠けている）") == "undetermined (pairs above ½×→1× missing)"
    assert S.lookup("決まらない（r(1/4x)より上の組が欠けている）") == "undetermined (pairs above ¼×→½× missing)"
    assert S.lookup("Hyperballの効果（帯の下）") == "Hyperball effect (below band)"
    assert S.lookup("決まらない（r(1)より上の組が欠けている）。r(1)までの組は0.6以下") == (
        "undetermined (pairs above 1×→2× missing); pairs up to 1×→2× are ≤ 0.6")
    assert S.lookup("(job 30000001, serial 011) seedのずれ") == "(job 30000001, serial 011) seed shifted"
    assert S.lookup("r(2)") == "2×→4×" and S.lookup("ledger_dir, status") == "ledger_dir, status"
    tr = S.Translator()
    assert tr("区分B：テストの印（改定14）") == S.OTHER and tr("同定") == "identified"
    assert tr.unmapped_list() == ["区分B：テストの印（改定14）"]


def test_8_unmapped_strings_go_to_the_record(ran):
    r = ran["missing"]
    rec = json.loads((r["out"] / "t12_record_t12s33.json").read_text())
    assert "区分B：テストの印（改定14）" in rec["unmapped"]
    assert "区分B：テストの印（改定14）" in record(r, "t12_fig_A")["unmapped"]
    t8 = (r["out"] / "t12_table_T8.csv").read_text()
    assert "mark,MuonW β 0.95 1×,marks,区分B：テストの印（改定14）,other (see record)" in t8


# ----------------------------------------------------------------------------- 10: the axis ranges

def test_10_the_ranges_of_a_and_f3_follow_sec_4_10(ran):
    for name, r in ran.items():
        for fig, panels, pad in (("t12_fig_A", ["A"], 1.5), ("t12_fig_F3", None, 1.5)):
            rec = record(r, fig)
            pts = [x for x in rec["drawn"] if x["what"] == "point" and (panels is None and x["panel"].endswith("K*")
                                                                         or panels and x["panel"] in panels)]
            vals = [x["y"] for x in pts] + [e for x in pts for e in (x["low"], x["high"])
                                            if e not in (None, "+inf") and e > 0]
            for p, rng in rec["axes"].items():
                if panels and p not in panels or not panels and not p.endswith("K*"):
                    continue
                assert rng["y"] == pytest.approx([min(vals) / pad, max(vals) * pad], rel=1e-12)


def test_10_unbounded_ends_are_arrows_and_an_empty_panel_says_so(ran):
    import matplotlib
    with plt.rc_context(T.RC):
        F = T.Figure("x", 5.5, 200, S.Translator())
        ax = F.axes(40, 10, 300, 150)
        ax.set_yscale("log")
        items = [dict(panel="p", name="a", x=1.0, y=10.0, lo=0.0, hi=math.inf, color=T.BLUE, marker="o",
                      how="tested")]
        ylim, _ = T.log_range(items, 1.5, (1e3, 1e7))
        assert ylim == pytest.approx((10 / 1.5, 15.0))  # the ends 0 and +inf do not make the range
        ax.set_ylim(*ylim)
        T.draw_items(F, ax, items, ylim)
        arrows = [p for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
        ends = sorted(p._posA_posB[1][1] for p in arrows)
        assert len(arrows) == 2 and ends == pytest.approx([ylim[0], ylim[1]])
        assert all(p._posA_posB[0][1] == 10.0 for p in arrows)  # from the point to the frame's edge
        plt.close(F.fig)
    d = inputs_of(ran["normal"]["files"])
    for p in d.points.values():  # changed in memory: no point of beta 0.95 has a value (no driver scenario does)
        if p["beta"] == "95":
            p["state"] = "未同定"
    with plt.rc_context(T.RC):
        F = T.fig_A(d, S.Translator())
    assert {"panel": "A", "text": "No value to draw"} in F.notes and F.ranges["A"]["y"] == [1e3, 1e7]
    assert any(t.get_text().startswith("No value to draw.") for t in F.fig.texts)
    assert OV.find_overlaps(F.fig) == []
    plt.close(F.fig)


# ----------------------------------------------------------------------------- 11: the forms of the values

def test_11_the_forms_of_the_values():
    assert [T.how_of(f"{h}（{j}）", "x") for h, j in FIT.HOW.items()] == list(FIT.HOW)
    with pytest.raises(T.Stopped):
        T.how_of("tried（試した）", "x")
    assert (T.truth_s33("True", "x"), T.truth_s33("False", "x")) == (True, False)
    assert (T.truth_q2("true", "x"), T.truth_q2("false", "x")) == (True, False)
    for f, bad in ((T.truth_s33, "true"), (T.truth_s33, ""), (T.truth_q2, "True"), (T.truth_q2, "1")):
        with pytest.raises(T.Stopped):
            f(bad, "x")
    assert [T.beta_value(b) for b in ("95", "975", "929")] == [0.95, 0.975, 0.929]
    with pytest.raises(T.Stopped):
        T.beta_value("0.95")
    assert T.pair_tokens({"pair_tokens": [1048576, 2097152]}, "x") == (1048576, 2097152)
    assert T.pair_tokens({"pair_tokens": None}, "x") is None
    for bad in ([1048576, 1048576], [1048576], ["1048576", "2097152"]):
        with pytest.raises(T.Stopped):
            T.pair_tokens({"pair_tokens": bad}, "x")


def test_11_an_unknown_truth_text_in_14_8s_csv_stops(ran):
    files = dict(ran["normal"]["files"])
    lines = files["t12s33_kstar.csv"].decode().split("\n")
    lines[1] = lines[1].replace(",False,", ",false,", 1)  # changed in memory: 14-8 never writes false
    files["t12s33_kstar.csv"] = "\n".join(lines).encode()
    with pytest.raises(T.Stopped, match="neither True nor False"):
        inputs_of(files)


# ----------------------------------------------------------------------------- 12: one meaning, one mark

@pytest.mark.parametrize("name", list(SCENARIOS))
def test_12_fills_are_the_lr_source_only(ran, name):
    want = {"tested": "full", "interpolated": "full", "from_beta": "left"}
    for f in FIGS:
        for x in record(ran[name], f)["drawn"]:
            if x["what"] != "point":
                continue
            assert x["fillstyle"] == want[x["how"]]
            assert (x["facecolor"] == "white") == (x["how"] == "interpolated")
    figs, _ = built(ran[name]["files"])
    for F in figs:
        markers = {line.get_marker() for ax in F.fig.axes for line in ax.lines
                   if line.get_marker() not in (None, "None", "none", "")}
        assert markers <= {"o", "s", "D"}  # no + (B's dropped points) and no _ (D's measured) in t12s33
        plt.close(F.fig)


# ----------------------------------------------------------------------------- 13: a second output

def test_13_s33_run_reads_its_folder_and_names_its_files(ran, tmp_path, monkeypatch):
    first, again = ran["normal"]["files"], ran["extreme"]["files"]
    repo = mock_repo(tmp_path, {**placed(first), **placed(again, 1)})
    monkeypatch.setattr(T, "REPO", repo)
    assert T.main(["t12s33", "--out-dir", str(tmp_path / "o0")]) == 0
    before = {p.name: p.read_bytes() for p in (tmp_path / "o0").iterdir()}
    assert T.main(["t12s33", "--out-dir", str(tmp_path / "o1"), "--s33-run", "1"]) == 0
    names = sorted(p.name for p in (tmp_path / "o1").iterdir())
    assert names == sorted(n.replace("t12s33.json", "t12s33_r1.json") if n.startswith("t12_record") else
                           re.sub(r"(t12_(?:fig|table)_[A-Z0-9]+)", r"\1_r1", n) for n in before)
    rec = json.loads((tmp_path / "o1" / "t12_fig_A_r1.json").read_text())
    assert rec["inputs_sha256"] == {rel: hashlib.sha256(b).hexdigest() for rel, b in placed(again, 1).items()}
    assert rec["s33_run"] == 1
    assert {p.name: p.read_bytes() for p in (tmp_path / "o0").iterdir()} == before  # the first stays


# ----------------------------------------------------------------------------- 14: the same bytes again

def test_14_the_same_inputs_give_the_same_bytes(ran, tmp_path):
    r = ran["missing"]
    run(r["repo"], tmp_path / "again")
    for p in r["out"].iterdir():
        if p.suffix == ".png":
            continue
        assert (tmp_path / "again" / p.name).read_bytes() == p.read_bytes(), p.name


# ----------------------------------------------------------------------------- 15: the record

def test_15_the_record_of_a_figure_has_every_item_of_sec_4_4(ran):
    r = ran["missing"]
    head = git(r["repo"], "rev-parse", "HEAD").stdout.strip()
    shas = {rel: hashlib.sha256(b).hexdigest() for rel, b in placed(r["files"]).items()}
    for f in FIGS:
        rec = record(r, f)
        assert {"inputs_sha256", "head", "gate", "drawn", "not_drawn", "marks", "axes", "overlaps", "unmapped",
                "tool", "tool_sha256", "spec", "files"} <= set(rec)
        assert rec["inputs_sha256"] == shas and rec["head"] == head and rec["gate"]["result"] == "passed"
        assert set(rec["tool_sha256"]) == set(SCRIPTS)
        for x in rec["not_drawn"]:
            assert x["state"] and x["state_en"] and ("reason_en" in x)
        for x in rec["marks"]:
            assert x["symbol"] in "†‡¶" and len(x["texts"]) == len(x["texts_en"])
        for name, sha in rec["files"].items():
            assert hashlib.sha256((r["out"] / name).read_bytes()).hexdigest() == sha
    marks = {(x["symbol"], x["item"]) for f in FIGS for x in record(r, f)["marks"]}
    assert ("¶", "MuonW β 0.95 1×") in marks  # the mark of the list
    assert ("‡", "Muon1 β 0.975 4×") in marks  # 14-8's r14 mark
    d = inputs_of(r["files"])
    cased = [p for p in d.points.values() if p["case_c"]]
    assert cased and all(T.CASE_C_MARK in p["marks"] for p in cased)  # the words 14-8 writes inline
    assert all(T.CASE_C_MARK not in p["marks"] for p in d.points.values() if not p["case_c"])


# ----------------------------------------------------------------------------- 16: the overlap check

def small_figure(*draw):
    with plt.rc_context(T.RC):
        fig = plt.figure(figsize=(3, 2), dpi=100)
        ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.plot([5], [5], marker="o", linestyle="none", ms=6, label="pt")
        for f in draw:
            f(fig, ax)
    return fig


@pytest.mark.parametrize("draw,kind", [
    (lambda fig, ax: ax.text(5, 5, "on the point", ha="center", va="center"), "text and drawn"),
    (lambda fig, ax: (ax.set_xlabel("label"), fig.text(0.55, 0.06, "label too", ha="center")), "text and text"),
    (lambda fig, ax: (fig.lines.append(plt.Line2D([0, 1], [0.95, 0.95], transform=fig.transFigure, label="sep")),
                      fig.text(0.5, 0.95, "across", ha="center", va="center")), "text and separator"),
    (lambda fig, ax: fig.text(0.98, 0.5, "leaves the figure"), "outside the figure"),
    (lambda fig, ax: fig.text(0.02, 0.02, "tiny", fontsize=7), "small text"),
])
def test_16_each_kind_of_overlap_is_found(draw, kind):
    fig = small_figure(draw)
    assert kind in {x["kind"] for x in OV.find_overlaps(fig)}
    plt.close(fig)


def test_16_a_figure_without_overlaps_has_none():
    fig = small_figure(lambda fig, ax: (ax.set_xlabel("x"), ax.set_ylabel("y"), fig.text(0.02, 0.97, "title",
                                                                                         va="top")))
    assert OV.find_overlaps(fig) == []
    plt.close(fig)


# ----------------------------------------------------------------------------- 17: the existing tests

def test_17_the_existing_code_and_tests_this_file_uses_are_unchanged():
    used = ["tests/test_t12s33_fit.py", "tests/test_t12s33_driver.py", "tests/test_t12s33_plan.py",
            "scripts/track3_cmp_t12s33_fit.py", "scripts/track3_cmp_q2.py"]
    res = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", *used])
    assert res.returncode == 0
