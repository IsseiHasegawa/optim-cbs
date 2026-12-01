"""Spec 14-9 sec. 11 with revision 2 (exp03 TODO12, implementation 2): the part all of
scripts/track3_cmp_t12_figures.py (B, C and D, revision 3.2; F5-F7, T7a-T7d and the Q2 rows of T8) on aggregate's
outputs.

aggregate needs torch, so this file is skipped without it (sec. 15-1 (5)); tests/test_t12_figures.py is not. The
inputs are never hand-written (sec. 9): the 14-8 outputs are test_t12_figures' scenarios (the real 14-8 tool), and
aggregate's six outputs are made by the real aggregate in tests/test_q2_aggregate.py's World, with its SUB set to the
14-8 outputs' place (results/, or results/t12s33_r1/ for the second output). The four 14-8 files and the six of
aggregate are committed into a third repository that is a clone of the World's, so that the manifest's head (with
aggregate's source copied into it before aggregate runs) is there for gate 6.

Changes to what the tools write, each needed because no driver or World scenario makes it:
- missing: one mark the tables do not cover is added to the marks of MuonW beta 0.929 in t12s33_q2_input.json before
  that file goes to aggregate and to the figures (the unmapped string of sec. 9); null values are written into one
  point record of MuonW beta 0.95 (s1_d0) and of MuonH beta 0.975 (muonh_up) as the driver would write them.
- gate tests: the manifest's head or the committed outputs are changed in the third repository.
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import csv  # noqa: E402  (test 21: nothing new before the skip)
import io  # noqa: E402
from collections import Counter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_q2_aggregate as TA  # noqa: E402
import test_t12_figures as TT  # noqa: E402
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_aggregate as A  # noqa: E402
import track3_cmp_t12_figures as T  # noqa: E402
import track3_cmp_t12_strings as S  # noqa: E402
import track3_fig_overlap as OV  # noqa: E402
import track3_sweep_plan as SP  # noqa: E402

from matplotlib import pyplot as plt  # noqa: E402

RESULTS = "/".join(A.RESULTS)
FIGS = TT.FIGS + ("t12_fig_B", "t12_fig_C", "t12_fig_D", "t12_fig_F5", "t12_fig_F6", "t12_fig_F7")  # revision 3.2
TABLES = TT.TABLES[:6] + ("t12_table_T7a", "t12_table_T7b", "t12_table_T7c", "t12_table_T7d", "t12_table_T8",
                          "t12_table_T9")  # revision 3.3: T9
UNKNOWN_MARK = "模したデータの印（表にない文）"


@pytest.fixture(autouse=True)
def no_project(monkeypatch):
    monkeypatch.delenv("PROJECT", raising=False)


# ----------------------------------------------------------------------------- sec. 9: aggregate's worlds

def null_edit(name, nulls):
    """A point record with the value of a form null in every part (the driver's null), at the j given."""
    def edit(j, rec):
        for form, jj in nulls.get(name, ()):
            if j == jj:
                path = A.VALUE_AT[form]
                for part in A.PARTS:
                    A.get(rec["estimates"][part], *path[:-1])[path[-1]] = None
        return rec
    return edit


# The World's own scales give every optimizer the same S1 values; here each optimizer and beta has its own (B in
# sequences per j at seed 1; seeds 2 and 3 of MuonH keep the World's), so that the points do not lie on each other
S1_SCALE = {"muonw": {"95": 10.0, "975": 8.0, "929": 12.0}, "muon1": {"95": 14.0, "975": 10.5, "929": 18.0},
            "muonh": {"95": 7.0, "975": 4.5, "929": 9.5}, "muon2": {"95": 20.0, "975": 17.0, "929": 26.0}}


def s1_scales(factor=None):
    """The World's scale dict of S1_SCALE, each optimizer's values times factor[method] (all betas)."""
    factor = factor or {}
    return {(f"q2_{m}_{b}_s1", "s1"): v * factor.get(m, 1.0) for m, bs in S1_SCALE.items() for b, v in bs.items()}


def world_normal(tmp, mp, q2, res):
    return TA.World(tmp, mp, q2=q2, res=res, scale=s1_scales())


MISSING_UNSELECTED = ("q2_muon2_95_s1", "q2_muon2_975_s1")
MISSING_UNLOCALIZED = "q2_muon1_975_s1"
MISSING_LATE = "q2_muonw_929_s1"
MISSING_NULLS = {"q2_muonw_95_s1": (("s1_d0", 3),), "q2_muonh_975_s1": (("muonh_up", 2),)}


def world_missing(tmp, mp, q2, res):
    """Two groups not selected, one not localized, one measured after the deadline (the row closed), null points."""
    w = TA.World(tmp, mp, selected=[n for n in Q.ORDER if n not in MISSING_UNSELECTED], measure=False, settle=False,
                 localized={MISSING_UNLOCALIZED}, q2=q2, res=res, scale=s1_scales())
    for name in w.contents:
        if name == MISSING_UNLOCALIZED:
            continue
        if name == MISSING_LATE:
            w.measure(name, end=TA.END_LATE)
        else:
            w.measure(name, edit=null_edit(name, MISSING_NULLS))
    w.settle(now=TA.LATE)
    return w


def extreme_factors(q2):
    """MuonW's S1 times what puts its beta 0.95 level near 100 × its B-hat, Muon1's near 1/100 (the level of S1 is
    about 4.5 × its scale × 1024 tokens over the points j1-j8 with LR multiplier >= 0.1); the same factor at every
    beta, so that D's ratios stay as they are."""
    out = {}
    for m, want in (("muonw", 100.0), ("muon1", 0.01)):
        c = next(c for c in q2["conditions"] if (c["method"], c["beta"]) == (m, "95"))
        b_hat = c["b_hat"]["value"] * c["b_hat"]["unit_tokens"]
        out[m] = want * b_hat / (4.5 * 1024 * S1_SCALE[m]["95"])
    return out


def world_extreme(tmp, mp, q2, res):
    """MuonW's s1_d0 at beta 0.95 about 100 × B-hat and Muon1's about 1/100 (test 3 checks the factor)."""
    return TA.World(tmp, mp, q2=q2, res=res, scale=s1_scales(extreme_factors(q2)))


WORLDS = {"normal": world_normal, "missing": world_missing, "extreme": world_extreme}


def add_mark(q2_bytes):
    """missing: the mark the tables do not cover, on MuonW beta 0.929 (see the module's docstring)."""
    q2 = json.loads(q2_bytes)
    c = next(c for c in q2["conditions"] if (c["method"], c["beta"]) == ("muonw", "929"))
    c["marks"] = list(c.get("marks") or []) + [UNKNOWN_MARK]
    return (json.dumps(q2, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()


def aggregate_run(kind, s33, tmp, mp, sub):
    """aggregate on the 14-8 outputs s33 placed at sub: (the World, the 14-8 files as aggregate read them)."""
    mp.setattr(TA, "SUB", sub)
    files = dict(s33)
    if kind == "missing":
        files["t12s33_q2_input.json"] = add_mark(files["t12s33_q2_input.json"])
    w = WORLDS[kind](tmp, mp, json.loads(files["t12s33_q2_input.json"]), json.loads(files["t12s33_result.json"]))
    for name in ("t12s33_q2_input.json", "t12s33_result.json"):
        assert (w.repo / sub / name).read_bytes() == files[name]  # 14-8's write and the World's give the same bytes
    (w.repo / T.AGG_SOURCE).write_bytes((REPO / T.AGG_SOURCE).read_bytes())  # for gate 6 at the manifest's head
    TA.commit(w.repo)
    w.run()
    return w, files


def put(repo, sub, files):
    for name, data in files.items():
        (repo / sub / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / sub / name).write_bytes(data)


def all_repo(kind, tmp, mp):
    """The third repository of a scenario (kind normal, missing, extreme, or r1: normal's outputs and, as the second
    ones, extreme's 14-8 outputs at t12s33_r1/ with their aggregate at todo12_q2_r1/). Returns (repo, {what: files})."""
    base = "normal" if kind == "r1" else kind
    tmp = Path(tmp).resolve()
    s33 = TT.s33_outputs(base, tmp / "s33", mp)
    w, files = aggregate_run(base, s33, tmp / "world", mp, RESULTS)
    repo = tmp / "repo"
    TT.git(tmp, "clone", "-q", str(w.repo), str(repo))
    put(repo, RESULTS, files)
    put(repo, f"{RESULTS}/{T.Q2_DIR}", {n: (w.out / n).read_bytes() for n in A.OUT_FILES})
    got = dict(first=dict(s33=files, q2={n: (w.out / n).read_bytes() for n in A.OUT_FILES}))
    if kind == "r1":
        s33b = TT.s33_outputs("extreme", tmp / "s33b", mp)
        w2, files2 = aggregate_run("extreme", s33b, tmp / "world2", mp, f"{RESULTS}/t12s33_r1")
        put(repo, f"{RESULTS}/t12s33_r1", files2)
        put(repo, f"{RESULTS}/{T.Q2_DIR}_r1", {n: (w2.out / n).read_bytes() for n in A.OUT_FILES})
        TT.git(repo, "fetch", "-q", str(w2.repo), "HEAD")  # the second manifest's head
        got["r1"] = dict(s33=files2, q2={n: (w2.out / n).read_bytes() for n in A.OUT_FILES})
    TT.commit(repo)
    return repo, got


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Each scenario's third repository and one run of the part all on it."""
    got = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("PROJECT", raising=False)
        for kind in ("normal", "missing", "extreme"):
            tmp = tmp_path_factory.mktemp(f"all_{kind}")
            repo, files = all_repo(kind, tmp, mp)
            lines, code = T.run("all", tmp / "out", repo=repo)
            got[kind] = dict(repo=repo, files=files, out=tmp / "out", lines=lines, code=code)
    return got


def record(r, fig):
    return json.loads((r["out"] / f"{fig}.json").read_text())


def figs_of(r):
    """The figures of the part all: F7 only when the 14-8 result has the sigma-hat tables (sec. 6)."""
    res = json.loads(r["files"]["first"]["s33"]["t12s33_result.json"])
    return tuple(f for f in FIGS if f != "t12_fig_F7" or res["sigma_hat_tables"] is not None)


def built(r):
    rel = {f"{T.RESULTS.as_posix()}/{n}": b for n, b in r["files"]["first"]["s33"].items()}
    rel.update({f"{T.RESULTS.as_posix()}/{T.Q2_DIR}/{n}": b for n, b in r["files"]["first"]["q2"].items()})
    files = T.input_files("all", None)
    d, q = T.Inputs(files, rel), T.Q2Inputs(files, rel)
    return T.build(d, S.Translator(), q), d, q


def close(figs):
    for F in figs:
        plt.close(F.fig)


# ----------------------------------------------------------------------------- 1: gates 5 and 6

def refused(capsys):
    err = capsys.readouterr().err
    assert TT.REFUSED.fullmatch(err), err
    return err.split("refused: ")[1].strip()


def test_1_gates_5_and_6(ran, tmp_path, monkeypatch, capsys):
    src = ran["normal"]["repo"]
    repo = tmp_path / "repo"
    TT.git(tmp_path, "clone", "-q", str(src), str(repo))
    monkeypatch.setattr(T, "REPO", repo)
    monkeypatch.setattr(T, "Inputs", lambda *a: pytest.fail("an input was read after the gate refused"))

    def main():
        return T.main(["all", "--out-dir", str(tmp_path / "out")])
    q2dir = repo / RESULTS / T.Q2_DIR
    points = (q2dir / "q2_points.csv").read_bytes()
    (q2dir / "q2_points.csv").write_bytes(points + b"\n")  # an output that is not the manifest's
    TT.commit(repo)
    assert main() == 2 and refused(capsys) == "inputs disagree"
    (q2dir / "q2_points.csv").write_bytes(points)
    TT.commit(repo)
    man_bytes = (q2dir / "manifest.json").read_bytes()
    man = json.loads(man_bytes)
    for change in ("path", "sha256"):
        bad = json.loads(man_bytes)
        row = next(x for x in bad["inputs"] if x["what"] == "14-8 t12s33_result.json")
        row[change] = row[change] + "x"
        (q2dir / "manifest.json").write_text(json.dumps(bad, indent=1, ensure_ascii=False) + "\n")
        TT.commit(repo)
        assert main() == 2 and refused(capsys) == "inputs disagree", change
    # gate 6: a head the clone does not have, then a head whose aggregate has another constant
    bad = dict(man, head="f" * 40)
    (q2dir / "manifest.json").write_text(json.dumps(bad, indent=1, ensure_ascii=False) + "\n")
    TT.commit(repo)
    assert main() == 2 and refused(capsys) == "aggregate constants unknown"
    agg = repo / T.AGG_SOURCE
    good = agg.read_bytes()
    agg.write_bytes(good.replace(b"SEQ = 1024", b"SEQ = 2048"))
    TT.commit(repo)
    other = TT.git(repo, "rev-parse", "HEAD").stdout.strip()
    agg.write_bytes(good)
    (q2dir / "manifest.json").write_text(json.dumps(dict(man, head=other), indent=1, ensure_ascii=False) + "\n")
    TT.commit(repo)
    assert main() == 2 and refused(capsys) == "aggregate constants differ"
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


# ----------------------------------------------------------------------------- 2: what is opened

RUNNER = TT.RUNNER.replace('T.run("t12s33"', 'T.run("all"')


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
    assert left == {(r["repo"] / rel).resolve() for _, rel in T.input_files("all", None)}


# ----------------------------------------------------------------------------- 3: every file, no overlap, 8 pt

@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_3_all_writes_every_figure_and_table_without_overlaps(ran, kind):
    r = ran[kind]
    names = sorted(p.name for p in r["out"].iterdir())
    figs_ = figs_of(r)
    want = sorted([f"{f}{ext}" for f in figs_ for ext in (".pdf", ".png", "_caption.tex", ".json")]
                  + [f"{t}.{ext}" for t in TABLES for ext in ("csv", "tex")] + ["t12_record_all.json"])
    assert names == want
    assert r["code"] == 0, r["lines"]
    for f in figs_:
        assert record(r, f)["overlaps"] == [], f
    for p in r["out"].glob("*.tex"):
        assert p.read_text().isascii(), p.name  # no Japanese, and every other sign written for LaTeX
    part = json.loads((r["out"] / "t12_record_all.json").read_text())
    assert part["figures_not_drawn"] == ({} if "t12_fig_F7" in figs_ else {
        "t12_fig_F7": "not drawn: sigma_hat_tables is None"})
    (figs, _), _, _ = built(r)
    for F in figs:
        sizes = [t.get_fontsize() for t, _ in OV.texts_of(F.fig)]
        assert sizes and min(sizes) >= 8
    close(figs)
    for p in "BCD":  # revision 3.2: B, C and D as figures of their own
        assert record(r, f"t12_fig_{p}")["layout"]["axes_height"] > 90  # pt


def test_3_f7_is_not_made_without_the_sigma_hat_tables(ran, tmp_path):
    r = ran["normal"]
    (figs, _), d, q = built(r)
    close(figs)
    d.result["sigma_hat_tables"] = None  # changed in memory: no scenario of the driver leaves 3-2's seeds this close
    names = [n for n, f in T.makers("all", d, q, S.Translator())[0] if f is None]
    assert names == ["t12_fig_F7"]


# ----------------------------------------------------------------------------- 4: what is not drawn

def test_4_b_counts_its_points_and_the_tables_list_q2_rows(ran):
    r = ran["missing"]
    rec = record(r, "t12_fig_B")
    nd = [x for x in rec["not_drawn"] if x["panel"] == "B"]
    n = sum(x.get("points", 1) for x in nd)
    assert any(x["item"] == "MuonW β 0.95 seed 1 s1_d0 j3" and x["state"] == "null" for x in nd)
    assert any(x["item"] == "Muon2 β 0.95 seed 1 s1_d0 j1–j8" and x["points"] == 8 for x in nd)  # not selected
    assert any(t["panel"] == "B" and t["text"].startswith(f"Not drawn: {n} points (see caption)")
               for t in rec["note_lines"])
    drawn = {x["item"] for x in rec["drawn"] if x["what"] == "point"}
    assert "MuonW β 0.95 seed 1 s1_d0 j3" not in drawn
    t8 = (r["out"] / "t12_table_T8.csv").read_text()
    assert "not drawn,MuonW β 0.95 seed 1 s1_d0 j3,state,null,null" in t8
    assert f"not used,Muon2 β 0.95 seed 1,reason_not_used,{A.NOT_SELECTED}：{Q.NO_RUN}" in t8
    late = next(x for x in json.loads(r["files"]["first"]["q2"]["q2_aggregate.json"])["measurements"]
                if x["group"] == MISSING_LATE)
    assert f"mark,MuonW β 0.929 seed 1 {late['folder']},marks,{A.LATE},{S.lookup(A.LATE)}" in t8
    assert "excluded from level mean" in t8  # the points of LR multiplier < 0.1
    cap = (r["out"] / "t12_fig_B_caption.tex").read_text()
    assert "Not drawn (" in cap and "MuonW $\\beta$ 0.95 seed 1 spectral noise scale checkpoint 3 (null)" in cap


# ----------------------------------------------------------------------------- 6: the marks

def test_6_section_mark_follows_the_n_null_of_the_two_groups(ran):
    r = ran["missing"]
    (figs, _), d, q = built(r)
    close(figs)
    got = {T.comp_label(x) for x in q.comps if q.section(x)}
    want = set()
    for x in q.comps:
        if x["comparison"] != 3 or x["aggregation"] != "G0" or x["estimator"] not in T.MAIN_FORMS:
            continue
        lvs = [q.level(g, x["estimator"]) for g in (x["group"], x["base_group"])]
        if any(v is not None and (v["n_null"] or 0) >= 1 for v in lvs):
            want.add(T.comp_label(x))
    assert got == want and got
    assert not any("kappa" in g for g in got)
    assert "comparison 3 MuonH β 0.975 muonh_up rho_meas G0" in got  # the main row
    rec = record(r, "t12_fig_D")
    assert any(t["panel"] == "D" and t["text"].startswith("Bold: MuonH, the pre-registered main test, § applies.")
               for t in rec["note_lines"])
    cap = (r["out"] / "t12_fig_D_caption.tex").read_text()
    assert "(\\S{}). Draft" in cap  # the main row has §: "(§)" after the main test's notes
    (figs, _), _, _ = built(r)
    sections = next(F for F in figs if F.name == "t12_fig_D").sections
    close(figs)
    assert ("MuonH β 0.975 muonh_up", 1) in sections  # revision 3.3: the count and Table T8 in the caption
    assert f"\\S{{}} null points (bound vacuous) excluded ({len(sections)}; list in Table T8)." in cap
    t7a = (r["out"] / "t12_table_T7a.csv").read_text().splitlines()
    assert any(",§" in line or "§¶" in line or line.endswith("§") for line in t7a)


def test_6_every_mark_string_of_the_q2_inputs_is_in_t8(ran):
    for kind, r in ran.items():
        (figs, _), d, q = built(r)
        close(figs)
        t8 = (r["out"] / "t12_table_T8.csv").read_text()
        texts = {m for x in q.points for m in x["marks"]} | {m for x in q.comps for m in x["marks"] + x["marks_14_8"]}
        texts |= {x["half_note"] for x in q.levels if x["half_note"]}
        texts |= set(q.doc["main_judgment"].get("notes") or [])
        for t in texts:
            assert f",{t}," in t8 or f',"{t}",' in t8, (kind, t)


# ----------------------------------------------------------------------------- 7: names and notes

def test_7_names_and_notes(ran):
    r = ran["normal"]
    (figs, _), _, _ = built(r)
    labels = [t.get_text().replace("\n", " ") for F in figs for leg in F.fig.legends for t in leg.get_texts()]
    close(figs)
    joined = " | ".join(labels)
    # revision 3 (sec. 16-3.2): the names on the figures are the new words, the old ones are gone
    assert T.MATH_B_MUONH + " as implemented" in joined and "baseline; no momentum factor κ" in joined
    assert "no change (ratio 1)" in joined
    assert "(muonh_up)" not in joined and "baseline; no κ" not in joined and "1 (no change)" not in joined
    assert "proposed estimator" not in joined.lower()
    texts = [t for F in figs for t in [x.get_text() for x in F.fig.texts]]
    assert any("secondary" in t for t in texts)
    for key, fig in (("A", "A"), ("B", "B"), ("C", "C"), ("LR", "D")):  # revision 3.2: each its own figure
        assert T.latex(T.caption_note(key), caption=True) in (r["out"] / f"t12_fig_{fig}_caption.tex").read_text()
    cap = (r["out"] / "t12_fig_D_caption.tex").read_text()
    assert T.latex("𝔅_MuonH vs spectral noise scale: ", caption=True) in cap and T.latex("𝔅 vs S1") not in cap
    assert T.latex(T.caption_note("C"), caption=True) in (r["out"] / "t12_fig_F6_caption.tex").read_text()
    assert T.latex(T.caption_note("B"), caption=True) in (r["out"] / "t12_fig_F5_caption.tex").read_text()


# ----------------------------------------------------------------------------- 8: the unmapped strings

def test_8_the_unmapped_strings_are_the_one_put_in(ran):
    for kind, r in ran.items():
        rec = json.loads((r["out"] / "t12_record_all.json").read_text())
        assert rec["unmapped"] == ([UNKNOWN_MARK] if kind == "missing" else []), kind


# ----------------------------------------------------------------------------- 9, 10: D

def test_9_the_kappa_line(ran):
    rec = record(ran["normal"], "t12_fig_D")
    line = next(x for x in rec["drawn"] if x["item"] == "Draft formula: κ ratio")
    assert round(line["at"]["0.929"], 4) == 1.5193 and round(line["at"]["0.975"], 4) == 0.4566


def test_10_the_range_of_d_and_its_arrows(ran):
    for kind, r in ran.items():
        rec = record(r, "t12_fig_D")
        pts = [x for x in rec["drawn"] if x["panel"] == "D" and x["what"] == "point"]
        vals = [x["y"] for x in pts] + [e for x in pts for e in (x["low"], x["high"])
                                        if e not in (None, "+inf") and e > 0]
        lo, hi = rec["axes"]["D"]["y"]
        assert lo == min(2.0 ** math.floor(math.log2(min(vals) / 1.2)), 0.25)
        assert hi == max(2.0 ** math.ceil(math.log2(max(vals) * 1.2)), 4.0)
        assert rec["axes"]["D"]["x"] == [0.0125, 0.1]
    ext = [x for x in record(ran["extreme"], "t12_fig_D")["drawn"] if x["panel"] == "D" and x["what"] == "point"]
    assert any(x["high"] == "+inf" for x in ext) and any(x["low"] == 0 for x in ext)
    (figs, _), _, _ = built(ran["extreme"])
    main = next(F for F in figs if F.name == "t12_fig_D")
    import matplotlib
    ax = main.fig.axes[0]
    arrows = [p for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
    assert len(arrows) >= 2
    close(figs)


# ----------------------------------------------------------------------------- 12: one meaning, one mark

@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_12_the_marks_keep_their_meaning(ran, kind):
    r = ran[kind]
    for f in figs_of(r):
        for x in record(r, f)["drawn"]:
            if x["what"] != "point":
                continue
            if x["how"] is None:  # not a K* point: filled whole
                assert x["fillstyle"] == "full" and x["facecolor"] != "white", (f, x["item"])
            if x["marker"] == "+":
                assert x["lr_mult"] < 0.1
            if x["marker"] == "_":
                assert x["kind"] == "measured"
            if x.get("lr_mult") is not None and x["lr_mult"] < 0.1:
                assert x["marker"] == "+"


# ----------------------------------------------------------------------------- 13: the second outputs

def test_13_q2_run_reads_its_folder_and_names_its_files(ran, tmp_path, monkeypatch):
    with pytest.MonkeyPatch.context() as mp:
        repo, files = all_repo("r1", tmp_path / "make", mp)
    monkeypatch.setattr(T, "REPO", repo)
    assert T.main(["all", "--out-dir", str(tmp_path / "o0")]) == 0
    before = {p.name: p.read_bytes() for p in (tmp_path / "o0").iterdir()}
    assert T.main(["all", "--out-dir", str(tmp_path / "o1"), "--s33-run", "1", "--q2-run", "1"]) == 0
    names = sorted(p.name for p in (tmp_path / "o1").iterdir())
    sfx = "_s33r1_q2r1"  # revision 2.1: the names say which output is the second one
    assert names == sorted(n.replace("all.json", f"all{sfx}.json") if n.startswith("t12_record") else
                           re.sub(r"(t12_(?:fig|table)_[A-Za-z0-9]+)", rf"\1{sfx}", n) for n in before)
    rec = json.loads((tmp_path / "o1" / f"t12_fig_D{sfx}.json").read_text())
    assert rec["q2_run"] == 1 and rec["s33_run"] == 1
    want = {f"{RESULTS}/t12s33_r1/{n}": hashlib.sha256(b).hexdigest() for n, b in files["r1"]["s33"].items()}
    want.update({f"{RESULTS}/{T.Q2_DIR}_r1/{n}": hashlib.sha256(b).hexdigest() for n, b in files["r1"]["q2"].items()})
    assert rec["inputs_sha256"] == want
    assert {p.name: p.read_bytes() for p in (tmp_path / "o0").iterdir()} == before
    # the second aggregate read the second 14-8 outputs: with the first ones it is refused
    assert T.main(["all", "--out-dir", str(tmp_path / "o2"), "--q2-run", "1"]) == 2


# ----------------------------------------------------------------------------- 14: the same bytes again

def test_14_the_same_inputs_give_the_same_bytes(ran, tmp_path):
    r = ran["missing"]
    T.run("all", tmp_path / "again", repo=r["repo"])
    for p in r["out"].iterdir():
        if p.suffix == ".png":
            continue
        assert (tmp_path / "again" / p.name).read_bytes() == p.read_bytes(), p.name


# ----------------------------------------------------------------------------- 15: the records

def test_15_the_records_have_every_item(ran):
    r = ran["missing"]
    for f in figs_of(r):
        rec = record(r, f)
        assert {"caption_notes", "note_lines", "rule_results", "versions", "inputs_sha256", "head", "gate", "drawn",
                "not_drawn", "marks", "axes", "overlaps", "unmapped"} <= set(rec), f
        assert set(rec["versions"]) == {"python", "matplotlib", "numpy", "platform"}
        assert len(rec["inputs_sha256"]) == 10 and rec["gate"]["checks"][-2:] == [
            "aggregate's manifest names these inputs", "aggregate constants at the manifest's head"]
    part = json.loads((r["out"] / "t12_record_all.json").read_text())
    assert part["versions"] == T.VERSIONS
    assert "longtable" in part["latex_packages"]
    assert (r["out"] / "t12_table_T7a.tex").read_text().startswith("% needs \\usepackage{longtable}")


# ----------------------------------------------------------------------------- 19: the symbols

@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_19_each_symbol_is_nearest_its_own_point(ran, kind):
    (figs, _), _, _ = built(ran[kind])
    seen = 0
    for F in figs:
        F.fig.canvas.draw()
        rend = F.fig.canvas.get_renderer()
        for ax, t, members in F.symbol_places:
            b = t.get_window_extent(renderer=rend)
            cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            pts = TT.point_centres(ax)
            own = min(math.hypot(cx - x, cy - y) for lab, x, y in pts if lab in members)
            assert all(own < math.hypot(cx - x, cy - y) for lab, x, y in pts if lab not in members), (
                F.name, t.get_text(), members)
            seen += 1
    close(figs)
    assert seen


# ----------------------------------------------------------------------------- 22: the mark cells of aggregate

def test_22_the_mark_cells_of_aggregate(ran):
    r = ran["normal"]
    (figs, _), d, q = built(r)
    close(figs)
    states = {p["state"] for p in d.points.values()}
    for x in q.comps:
        assert not set(x["marks_14_8"]) & states  # 同定 and the other states are never marks
    row = next(x for x in q.comps if x["comparison"] == 3 and x["method"] == "muon1" and x["beta"] == "975")
    raw = json.loads(row["raw"]["marks_14_8"])
    assert raw["condition"]["points"]  # the 1x and 4x points' states are there
    assert T.FROM_BETA_4X in row["marks_14_8"]


# ----------------------------------------------------------------------------- 24: F7

def test_24_f7_says_sigma_from_the_sweep_plan_and_is_not_bold(ran):
    r = ran["missing"]
    cap = (r["out"] / "t12_fig_F7_caption.tex").read_text()
    assert cap.startswith(T.latex(f"Sensitivity figure: measured ratios recomputed with σ̂. The main test uses "
                                  f"σ = {SP.SIGMA:g} (Fig. D)."))
    assert SP.SIGMA == 0.0013
    res = json.loads(r["files"]["first"]["s33"]["t12s33_result.json"])
    assert res["sigma"]["value"] != SP.SIGMA and f"{res['sigma']['value']:g}" not in cap.split("(Fig. D)")[0]
    rec = record(r, "t12_fig_F7")
    assert not any("Bold: main test" in t["text"] or T.MAIN_TEST in t["text"] for t in rec["note_lines"])
    sig = {(x["method"], x["beta"]): x for x in res["sigma_hat_tables"]["r14"]}
    for x in rec["drawn"]:
        if x.get("kind") == "measured":
            m, b = next(k for k, v in T.NAME.items() if x["item"].startswith(v)), x["item"].split()[2][2:]
            assert x["y"] == pytest.approx(T.num(sig[(m, b)]["rho_meas"]["value"], "x"))
    (figs, _), _, _ = built(r)
    f7 = next(F for F in figs if F.name == "t12_fig_F7")
    widths = {(ln.get_marker(), ln.get_markeredgewidth(), ln.get_markersize(), ln.get_alpha())
              for ax in f7.fig.axes for ln in ax.lines if ln.get_marker() in ("_", "^", "x")}
    close(figs)
    assert len({w for w in widths if w[0] == "^"}) == 1 and len({w for w in widths if w[0] == "x"}) == 1
    assert len({w for w in widths if w[0] == "_"}) <= 1  # no row drawn bolder (here every measured ratio is 出ない)


# ----------------------------------------------------------------------------- revision 2.1

def test_26_c_and_f6_get_the_double_dagger_of_comparison_2s_condition(ran):
    r = ran["normal"]
    (figs, _), d, q = built(r)
    close(figs)
    row = q.comp(2, "muon1", "975", "s1_d0")
    assert isinstance(json.loads(row["raw"]["marks_14_8"])["condition"], list)  # comparison 2's form
    assert T.FROM_BETA_4X in row["marks_14_8"]
    f6 = {(m["symbol"], m["item"]) for m in record(r, "t12_fig_F6")["marks"]}
    assert ("‡", "Muon1 β 0.975 s1_d0") in f6 and ("‡", "Muon2 β 0.929 s1_d0") in f6
    t7a = (r["out"] / "t12_table_T7a.csv").read_text()
    assert "‡" in t7a


def test_27_a_note_that_needs_two_lines_gets_them_and_the_figure_grows(ran, monkeypatch):
    r = ran["missing"]
    (figs, _), d, q = built(r)
    close(figs)
    tr = S.Translator()
    with plt.rc_context(T.RC):
        one = T.fig_D(d, q, tr)
        assert not one.wants_two  # revision 3.2: at 6.5 in D's note fits one line
        h1 = one.H
        plt.close(one.fig)
        monkeypatch.setattr(T, "MAIN_TEST", T.MAIN_TEST + ", in words made longer for this test so that the note line "
                            "needs a second line")  # one line no longer fits
        F = T.two_if_needed(lambda two: T.fig_D(d, q, tr, two=two))
        assert F.two == {"note"} and F.H == pytest.approx(h1 + T.LH) and F.layout["axes_height"] == one.layout[
            "axes_height"]
        note = next(x for x in F.note_lines if x["panel"] == "D")
        assert note["lines"] == 2
        texts = [t.get_text() for t in F.fig.texts]
        i = next(i for i, t in enumerate(texts) if t.startswith(T.MAIN_TEST))
        assert texts[i] == T.MAIN_TEST + ", § applies." and texts[i + 1].startswith("Not drawn: ")  # the order kept
        assert OV.find_overlaps(F.fig) == []
        plt.close(F.fig)


@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_28_d_and_f7_put_symbols_on_the_main_tests_two_rows_only(ran, kind):
    r = ran[kind]
    (figs, _), d, q = built(r)
    main_items = {f"MuonH β {b} {w}" for b in ("0.975", "0.929") for w in ("muonh_up", "measured")}
    seen_off = 0
    for F in figs:
        if F.name not in ("t12_fig_D", "t12_fig_F7"):
            continue
        panel = "D" if F.name == "t12_fig_D" else "F7"
        ax = F.fig.axes[0]
        for a, _, members in F.symbol_places:
            if a is ax:
                assert set(members) <= main_items, members
        for m in F.marks:
            if m["panel"] == panel and m["symbol"] in T.SYMBOLS:
                assert m.get("in_figure", True) == (m["item"] in main_items), m
                seen_off += not m.get("in_figure", True)
        rings = {ln.get_label() for ln in ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "none"}
        assert rings == {row for row, _ in F.sections}  # § on every estimate it applies to, main or not
    close(figs)
    if kind == "missing":
        assert seen_off  # marks of other points went to the caption and T8 only
        cap = (r["out"] / "t12_fig_D_caption.tex").read_text()
        rec = record(r, "t12_fig_D")
        para = [m for m in rec["marks"] if m["symbol"] == "¶"]
        assert any(m["item"] == "MuonW β 0.975 measured" and m.get("in_figure") is False for m in para)
        assert (f"\\P{{}} other marks, see Table T8 ({len(para)}, drawn only on the bold points; list in Table T8)."
                in cap)  # revision 3.3, with where D's symbols are put (2026-12-01)
        t8 = (r["out"] / "t12_table_T8.csv").read_text()
        assert all(f",{t}," in t8 or f',"{t}",' in t8 for m in para for t in m["texts"])  # their words in T8


def test_29_the_not_drawn_list_has_no_repeated_state_and_one_point(ran):
    for kind, r in ran.items():
        for p in r["out"].glob("*_caption.tex"):
            cap = p.read_text()
            for w in ("not available: not available", "out of range: out of range", "not used: not used"):
                assert w not in cap, (kind, p.name, w)
            assert not re.search(r"\b1 points\b", cap), (kind, p.name)
    # revision 3.3: the lists of these scenarios' D and C went to T8 (four items or more); a list of three, made here
    with plt.rc_context(T.RC):
        F = T.Figure("x", T.W_IN, 100, S.Translator())
        F.miss("B", "MuonW β 0.95 seed 1 s1_d0 j3", "null")
        F.miss("B", "Muon2 β 0.95 seed 1 s1_d0 j1–j8", "使わない", "選ばれていない：no run", n=8)
        F.miss("C", "Muon2 β 0.95 s1_d0", "出ない", "出ない（入る点が4未満）")
        F.compare, F.caption = "x.", []
        parts = T.caption_parts(F, "0" * 40, [])[3]
        plt.close(F.fig)
    assert parts[0] == ("Not drawn (10): MuonW β 0.95 seed 1 spectral noise scale checkpoint 3 (null); Muon2 β 0.95 "
                        "seed 1 spectral noise scale checkpoints 1–8 [8 points] (not used: not selected: no run); "
                        "Muon2 β 0.95 spectral noise scale (not available (fewer than 4 points)).")


@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_30_b_hat_sigma_hat_and_fraktur_b_are_mathtext_in_the_figures(ran, kind):
    (figs, _), _, _ = built(ran[kind])
    seen = set()
    for F in figs:
        texts = [t.get_text() for t, _ in OV.texts_of(F.fig)]
        assert not [t for t in texts if "̂" in t or "𝔅" in t], F.name
        seen |= {k for k in ("$\\hat{B}$", "$\\hat{\\sigma}$", "\\mathfrak{B}") if any(k in t for t in texts)}
    close(figs)
    assert {"$\\hat{B}$", "\\mathfrak{B}"} <= seen  # C's and F6's axis, the legends of B and D
    if kind == "missing":
        assert "$\\hat{\\sigma}$" in seen  # F7's heading


# ----------------------------------------------------------------------------- revision 3 and 3.1 (sec. 16)

BASELINE = REPO / "tests" / "data" / "t12_figures_rev2_1_baseline.json"  # revision 2.1's tool on the four sets


@pytest.fixture(scope="module")
def ran_r1(tmp_path_factory):
    """The fourth set of sec. 15-1 (6): the second outputs (--s33-run 1 --q2-run 1) of the repository of test 13."""
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("PROJECT", raising=False)
        tmp = tmp_path_factory.mktemp("all_r1")
        repo, files = all_repo("r1", tmp / "make", mp)
        lines, code = T.run("all", tmp / "out", repo=repo, s33_run=1, q2_run=1)
    return dict(repo=repo, files=files, out=tmp / "out", lines=lines, code=code)


def sets(ran, ran_r1):
    return dict(ran, r1=ran_r1)


def built_any(r, run=None):
    """The figures of the part all from a set's committed inputs (run 1: the second outputs)."""
    files = T.input_files("all", run, q2_run=run)
    data = {rel: (r["repo"] / rel).read_bytes() for _, rel in files}
    return T.build(T.Inputs(files, data), S.Translator(), T.Q2Inputs(files, data))


def test_31_no_listed_word_is_left_on_the_figures_or_in_the_captions(ran, ran_r1):
    for name, r in sets(ran, ran_r1).items():
        run = 1 if name == "r1" else None
        sfx = T.suffix_of("all", run, run)
        assert r["code"] == 0
        figs, _ = built_any(r, run)
        for F in figs:
            TT.check_face_and_caption(F, (r["out"] / f"{F.name}{sfx}_caption.tex").read_text())
        close(figs)


def test_32_the_tables_are_revision_2_1s_bytes(ran, ran_r1):
    base = json.loads(BASELINE.read_text())
    assert base["tool_head"].startswith("8ed154e")  # main before revision 3
    for name, r in sets(ran, ran_r1).items():
        want = base["sets"][name]["tables"]
        assert len(want) == 22
        got = {n: hashlib.sha256((r["out"] / n).read_bytes()).hexdigest() for n in want}
        assert got == want, name


def test_33_what_is_drawn_is_revision_2_1s(ran, ran_r1):
    """The points, lines, bands and bars with their places, forms, colors and marks; only the words may differ.
    Revision 3.2 (sec. 16-11 (6)): the drawn items of A, B, C and D together are revision 2.1's main figure's (as a
    multiset), A's alone are revision 2.1's A's. F3's drawn_span is the band less the 2 pt white gap between bands
    side by side (revision 1), which the 6.5 in width moves in data units: it is checked against its band and gap."""
    base = json.loads(BASELINE.read_text())
    cut = tuple(base["text_fields_removed"])
    assert cut == ("panel", "item", "points", "members")

    def key(x):
        return json.dumps(x, sort_keys=True)
    for name, r in sets(ran, ran_r1).items():
        sfx = T.suffix_of("all", 1, 1) if name == "r1" else ""
        want = base["sets"][name]["drawn"]
        got = {}
        for f in want:
            if not f.startswith(("t12_fig_main", "t12_fig_F1", "t12_fig_F4")):
                got[f] = json.loads((r["out"] / f"{f}.json").read_text())["drawn"]
        def bag(figs):
            return Counter(key({k: v for k, v in x.items() if k not in cut}) for f in figs
                           for x in json.loads((r["out"] / f"t12_fig_{f}{sfx}.json").read_text())["drawn"])
        assert bag("ABCD") == Counter(key(x) for x in want[f"t12_fig_main{sfx}"]), name
        # revision 3.4: F1a and F1b together are F1; revision 3.3: F4's panels in another order
        assert bag(("F1a", "F1b")) == Counter(key(x) for x in want[f"t12_fig_F1{sfx}"]), name
        assert bag(("F4",)) == Counter(key(x) for x in want[f"t12_fig_F4{sfx}"]), name
        for fig, drawn in want.items():
            if fig.startswith(("t12_fig_main", "t12_fig_F1", "t12_fig_F4")):
                continue
            mine = [{k: v for k, v in x.items() if k not in cut} for x in got[fig]]
            if fig.startswith("t12_fig_F3"):
                for x, y in zip(mine, drawn):
                    if "drawn_span" in x:
                        t0, t1 = x["tokens"]
                        assert t0 <= x["drawn_span"][0] < x["drawn_span"][1] <= t1 and x["tokens"] == y["tokens"]
                        assert (x["drawn_span"][0] == t0) == (y["drawn_span"][0] == t0)  # the same ends are gapped
                        assert (x["drawn_span"][1] == t1) == (y["drawn_span"][1] == t1)
                        x.pop("drawn_span")
                        y = dict(y)
                        y.pop("drawn_span")
                    assert x == y, (name, fig)
                assert len(mine) == len(drawn)
                continue
            assert mine == drawn, (name, fig)


def test_34_the_figure_words_of_the_part_all(ran, ran_r1):
    for name, r in sets(ran, ran_r1).items():
        run = 1 if name == "r1" else None
        sfx = T.suffix_of("all", run, run)
        figs, _ = built_any(r, run)
        for F in figs:
            TT.check_figure_words(F, json.loads((r["out"] / f"{F.name}{sfx}.json").read_text()))
        close(figs)
    for p in "ABCD":  # revision 3.2: at 6.5 in every top legend has its full words
        rec = record(ran["normal"], f"t12_fig_{p}")
        assert not [e for e in rec["figure_words"]["table"] if e["form"] == "short"], p
    steps = {(x["rule"], x["old"]) for x in record(ran["normal"], "t12_fig_D")["figure_words"]["word_steps"]}
    assert (7, "𝔅 vs S1") in steps and (1, "CBS") in steps  # D's sentence and the draft's


DISCLOSURES_ALL = {  # sec. 16-5, by figure (revision 3.2: each panel's own)
    "t12_fig_B": ("Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.",),
    "t12_fig_C": ("β = 0.975 / 0.929: Fig. F6. Adaptive batch size (Q3): reported separately. Order-of-magnitude check "
                  "only; this comparison was chosen after the values of the learning-rate search (stage 3-1) were "
                  "seen. B̂ is not a measurement of B_noise. The spectral noise scale has no κ factor.",),
    "t12_fig_D": ("Effects of β include the learning rate chosen for each β (same learning rate as β 0.95 only: MuonW, "
                  "Muon1/2 β 0.929). One seed per estimate (MuonH β 0.95: seeds 1–3). 𝔅_MuonH vs spectral noise "
                  "scale: ", "Draft: smaller critical batch size at larger β."),
    "t12_fig_F5": ("Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.",
                   TT.DISCLOSURES["F3"][0]),
    "t12_fig_F6": ("Order-of-magnitude check only; this comparison was chosen after the values of the learning-rate "
                   "search (stage 3-1) were seen. B̂ is not a measurement of B_noise. The spectral noise scale has no "
                   "κ factor.", TT.DISCLOSURES["F3"][0]),
    "t12_fig_F7": (TT.DISCLOSURES["F3"][0], "One seed per estimate (MuonH β 0.95: seeds 1–3).",
                   "𝔅_MuonH vs spectral noise scale: "),
}
KEY = {"t12_fig_B": "B", "t12_fig_C": "C", "t12_fig_D": "D", "t12_fig_F5": "F5", "t12_fig_F6": "F6",
       "t12_fig_F7": "F7"}
ALWAYS = {"t12_fig_C", "t12_fig_D"}  # sec. 16-11 (3): "Average over checkpoints" put in whatever they show


def test_35_the_captions_of_the_part_all(ran):
    for name, r in ran.items():
        for fig in ("t12_fig_B", "t12_fig_C", "t12_fig_D", "t12_fig_F5", "t12_fig_F6") + (
                ("t12_fig_F7",) if "t12_fig_F7" in figs_of(r) else ()):
            caption_check(r, fig)
    cap = (ran["normal"]["out"] / "t12_fig_C_caption.tex").read_text()
    assert "$B_{\\mathrm{noise}}$" in cap and "B\\_noise" not in cap  # sec. 16-5: B_noise with its subscript
    for p in "CD":
        assert "Average over checkpoints: " in (ran["normal"]["out"] / f"t12_fig_{p}_caption.tex").read_text()
    cap = (ran["normal"]["out"] / "t12_fig_D_caption.tex").read_text()
    for t in ("Ratio to $\\beta$ = 0.95: for the same optimizer", "$\\hat{B}$: two-point conversion of the steps"):
        assert t in cap  # revision 3.3's short phrases


def caption_check(r, fig):
    """Tests 35 and 40 on a figure of the part all (TT.check_caption_text, as on the part t12s33)."""
    (figs, _), _, _ = built(r)
    F = next(x for x in figs if x.name == fig)
    face = TT.face_texts(F)
    parts = T.caption_parts(F, TT.git(r["repo"], "rev-parse", "HEAD").stdout.strip(), face)
    close(figs)
    cap = (r["out"] / f"{fig}_caption.tex").read_text()
    first = T.COMPARE.get(KEY[fig]) or T.CAPTION_NOTE["F7"].format(sigma=SP.SIGMA)
    TT.check_caption_text(fig, parts, face, cap, first, DISCLOSURES_ALL[fig],
                          always=("Average over checkpoints",) if fig in ALWAYS else ())


def test_36_the_top_legends_of_a_to_d(ran, ran_r1):
    for name, r in sets(ran, ran_r1).items():
        sfx = T.suffix_of("all", 1, 1) if name == "r1" else ""
        for p in "ABCD":
            lay = json.loads((r["out"] / f"t12_fig_{p}{sfx}.json").read_text())["layout"]
            assert lay["top_legend_rows"] == (3 if p == "A" else 2), (name, p)  # sec. 16-11 (1)
    (figs, _), _, _ = built(ran["normal"])
    for F in figs:
        if F.name in ("t12_fig_A", "t12_fig_B", "t12_fig_C", "t12_fig_D"):
            pairs = [[t.get_text() for t in leg.get_texts()] for leg in F.fig.legends[:2]]
            assert pairs == [[S.FIG_WORDS["MuonW"][0], S.FIG_WORDS["Muon1"][0]],
                             [S.FIG_WORDS["MuonH"][0], S.FIG_WORDS["Muon2"][0]]], F.name  # the two rows by pair
            lr = [S.FIG_WORDS[T.HOW_TEXT[h]][0] for h in T.HOWS]
            assert ([t.get_text() for t in F.fig.legends[2].get_texts()] == lr) == (F.name == "t12_fig_A"), F.name
            texts = [t.get_text() for t in F.fig.texts]
            assert ("Learning rate:" in texts) == (F.name == "t12_fig_A")
            assert S.FIG_WORDS[T.COMPARED][0] in texts
            assert min(t.get_fontsize() for t, _ in OV.texts_of(F.fig)) >= 8 and OV.find_overlaps(F.fig) == []
    close(figs)


def test_38_every_figure_is_6_5_in_wide_and_fits_a_page(ran, ran_r1):
    """Sec. 16-11 (2), (4): the width of every figure; page_fit in every record, fits in the four sets."""
    for name, r in sets(ran, ran_r1).items():
        for p in sorted(r["out"].glob("t12_fig_*.json")):
            rec = json.loads(p.read_text())
            pf = rec["page_fit"]
            assert set(pf) == {"figure_height_in", "caption_chars", "caption_height_in", "total_in", "fits"}
            cap = (r["out"] / f"{p.stem}_caption.tex").read_text()
            again = T.page_fit(pf["figure_height_in"], cap)  # from the rounded height: the total to 1e-3
            assert {k: v for k, v in pf.items() if k != "total_in"} == {k: v for k, v in again.items() if k != "total_in"}
            assert pf["total_in"] == pytest.approx(again["total_in"], abs=1e-3)
            png = (r["out"] / f"{p.stem}.png").read_bytes()
            w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
            assert w / T.DPI == pytest.approx(6.5, abs=0.01) and h / T.DPI == pytest.approx(pf["figure_height_in"],
                                                                                            abs=0.01)
    # revision 3.4 (sec. 16-13 (2)): fits is required of normal, extreme and _r1; missing has its page_fit only
    bad = [(name, p.stem, json.loads(p.read_text())["page_fit"]["total_in"]) for name, r in sets(ran, ran_r1).items()
           if name != "missing" for p in sorted(r["out"].glob("t12_fig_*.json"))
           if not json.loads(p.read_text())["page_fit"]["fits"]]
    assert not bad, bad


def test_39_the_part_all_has_b_c_and_d_and_no_main_figure(ran, ran_r1):
    for name, r in sets(ran, ran_r1).items():
        stems = {p.name.split(".")[0] for p in r["out"].iterdir()}
        sfx = T.suffix_of("all", 1, 1) if name == "r1" else ""
        assert not any(x.startswith("t12_fig_main") for x in stems)
        assert {f"t12_fig_{p}{sfx}" for p in "BCD"} <= stems, name
        assert f"t12_fig_F1{sfx}" not in stems and {f"t12_fig_F1a{sfx}", f"t12_fig_F1b{sfx}"} <= stems  # revision 3.4
    assert not hasattr(T, "fig_main") and [f.__name__ for f in T.FIGURES_Q2][:3] == ["fig_B", "fig_C", "fig_D"]


def test_41_table_t9_in_the_part_all(ran, ran_r1):
    rows = TT.spec_table("| 用語 | 一言 |")
    for name, r in sets(ran, ran_r1).items():
        sfx = T.suffix_of("all", 1, 1) if name == "r1" else ""
        got = list(csv.reader(io.StringIO((r["out"] / f"t12_table_T9{sfx}.csv").read_text())))
        assert got == [["Term", "Definition"]] + rows + [list(S.T9_LAST)], name


def test_42_the_lists_of_marks_and_of_what_is_not_drawn_in_the_part_all(ran, ran_r1):
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        for p in sorted(r["out"].glob("t12_fig_*.json")):
            k = TT.check_marks_and_not_drawn(json.loads(p.read_text()),
                                             (r["out"] / f"{p.stem}_caption.tex").read_text())
            seen.add("none" if k == 0 else "listed" if k <= 3 else "T8")
    assert seen == {"none", "listed", "T8"}


def test_42_d_and_f7_say_where_their_marks_are_drawn(ran, ran_r1):
    """D's †, ‡ and ¶ are put on the bold points only, F7's on MuonH's two rows only (sec. 15-3): their captions say
    so; § (a ring on every estimate it applies to) does not, nor does any other figure."""
    bold, muonh = T.latex("drawn only on the bold points", caption=True), T.latex(
        "drawn only on MuonH's 𝔅_MuonH and measured points", caption=True)
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        for p in sorted(r["out"].glob("*_caption.tex")):
            cap = p.read_text()
            base = re.match(r"t12_fig_[A-Za-z0-9]+", p.name)[0]
            for line in re.findall(r"\\S\{\} null points[^.]*\.", cap):
                assert bold not in line and muonh not in line, (name, p.name)
            if base == "t12_fig_D":
                assert muonh not in cap and (bold in cap) == bool(re.search(r"\\(?:dag|ddag|P)\{\} ", cap))
                seen.add("D" if bold in cap else "D without symbols")
            elif base == "t12_fig_F7":
                assert bold not in cap and (muonh in cap) == bool(re.search(r"\\(?:dag|ddag|P)\{\} ", cap))
                seen.add("F7" if muonh in cap else "F7 without symbols")
            else:
                assert bold not in cap and muonh not in cap, (name, p.name)
    assert {"D", "F7"} <= seen
