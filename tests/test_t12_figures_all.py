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
BOLD = S.FIG_WORDS["Bold: main test (MuonH)"][0]  # revision 3's D note, gone from D and F7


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
                  + [f"{t}.{ext}" for t in TABLES for ext in ("csv", "tex")] + ["t12_record_all.json"]
                  + ["t12_fig_D.svg"])  # revision 4 (sec. 16-14 (11)): D only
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
    for p in "BC":  # revision 3.2: B and C as figures of their own
        assert record(r, f"t12_fig_{p}")["layout"]["axes_height"] > 90  # pt
    h = record(r, "t12_fig_D")["layout"]["axes_height"]  # revision 4 (sec. 16-14 (1)): D's three frames, (b) and (c)
    assert list(h) == list(D_PANELS) and h["D(b)"] == h["D(c)"] and all(h[p] >= T.D_MIN_H[p] for p in h)  # alike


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
    # revision 4 (sec. 16-14 (9)): no "Bold: main test"; the two panels that draw the main row say § applies
    assert {t["panel"] for t in rec["note_lines"] if t["text"].startswith("§ applies. Not drawn: ")} == {"D(a)", "D(c)"}
    assert not any("Bold" in t["text"] or BOLD in t["text"] for t in rec["note_lines"])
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


def test_10_the_range_of_d_and_its_arrows(ran, ran_r1):
    """Revision 4.1 (sec. 16-15 (1)): a panel's fixed range when every point and every finite interval end is in it,
    else sec. 4-10's range, never narrower than the fixed one, recorded in the layout as "range widened"; the arrows
    of the ends 0 and +inf as before."""
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        rec = d_record(r, name)
        for p in D_PANELS:
            pts = [x for x in rec["drawn"] if x["panel"] == p and x["what"] == "point"]
            vals = [x["y"] for x in pts] + [e for x in pts for e in (x["low"], x["high"])
                                            if e not in (None, "+inf") and e > 0]
            lo_f, hi_f = D_FIXED_Y[p]
            ax = rec["axes"][p]
            if all(lo_f <= v <= hi_f for v in vals):
                assert ax["y"] == [lo_f, hi_f] and not ax["widened"] and p not in rec["layout"]["range widened"]
                seen.add(("fixed", p))
            else:
                lo = min(2.0 ** math.floor(math.log2(min(vals) / 1.2)), lo_f)
                hi = max(2.0 ** math.ceil(math.log2(max(vals) * 1.2)), hi_f)
                assert ax["y"] == [lo, hi] and ax["widened"], (name, p)
                assert rec["layout"]["range widened"][p] == dict(fixed=[lo_f, hi_f], widened=[lo, hi])
                seen.add(("widened", p))
            assert ax["x"] == list(D_FIXED_X[p]) and (ax["xscale"], ax["yscale"]) == ("linear", "log2")
        assert set(rec["layout"]["range widened"]) <= set(D_PANELS)
    assert {w for w, _ in seen} == {"fixed", "widened"} and {p for w, p in seen if w == "widened"} == set(D_PANELS)
    ext = [x for x in record(ran["extreme"], "t12_fig_D")["drawn"] if x["what"] == "point"]
    for p in D_PANELS:  # each panel has an end +inf and an end 0
        assert any(x["high"] == "+inf" for x in ext if x["panel"] == p) and any(
            x["low"] == 0 for x in ext if x["panel"] == p), p
    (figs, _), _, _ = built(ran["extreme"])
    main = next(F for F in figs if F.name == "t12_fig_D")
    import matplotlib
    for ax in main.fig.axes:
        arrows = [p for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrowPatch)]
        assert len(arrows) >= 2
    assert len(main.fig.axes) == 3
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
    assert not any("Bold: main test" in t["text"] or BOLD in t["text"] for t in rec["note_lines"])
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
        assert not one.wants_two  # revision 4: at 6.5 in each of D's notes fits one line
        h1 = one.H
        plt.close(one.fig)
        # revision 4: (c)'s note, the narrowest with "§ applies", no longer fits one line; (a)'s still does
        monkeypatch.setitem(T.D_NOTE, "section", "§ applies, in longer words for this test. ")
        F = T.two_if_needed(lambda two: T.fig_D(d, q, tr, two=two))
        assert F.two == {"note D(c)"} and F.H == pytest.approx(h1 + T.LH) and F.layout["axes_height"] == one.layout[
            "axes_height"]
        note = next(x for x in F.note_lines if x["panel"] == "D(c)")
        assert note["lines"] == 2 and next(x for x in F.note_lines if x["panel"] == "D(a)")["lines"] == 1
        texts = [t.get_text() for t in F.fig.texts]
        i = texts.index("§ applies, in longer words for this test.")
        assert texts[i + 1].startswith("Not drawn: ")  # the order kept
        assert OV.find_overlaps(F.fig) == []
        plt.close(F.fig)


@pytest.mark.parametrize("kind", ["normal", "missing", "extreme"])
def test_28_d_and_f7_put_symbols_on_the_main_tests_two_rows_only(ran, kind):
    """F7 as in revision 2.1. Revision 4 (sec. 16-14 (9), 16-15 (3) 4): D's (a) and (c) keep the symbols on MuonH's
    points only, (b) puts † and ‡ on every measured point that has them and ¶ in the caption and T8 only."""
    r = ran[kind]
    (figs, _), d, q = built(r)
    main_items = {f"MuonH β {b} {w}" for b in ("0.975", "0.929") for w in ("muonh_up", "measured")}
    on = {"D(a)": main_items, "D(b)": {f"{T.NAME[m]} β {b} measured" for m in T.METHODS for b in ("0.975", "0.929")},
          "D(c)": {f"MuonH β {b} {f} ÷ measured" for b in ("0.975", "0.929") for f in T.MAIN_FORMS}}
    seen_off = 0
    for F in figs:
        if F.name == "t12_fig_F7":
            ax = F.fig.axes[0]
            for a, _, members in F.symbol_places:
                if a is ax:
                    assert set(members) <= main_items, members
            for m in F.marks:
                if m["panel"] == "F7" and m["symbol"] in T.SYMBOLS:
                    assert m.get("in_figure", True) == (m["item"] in main_items), m
                    seen_off += not m.get("in_figure", True)
            rings = {ln.get_label() for ln in ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "none"}
            assert rings == {row for row, _ in F.sections}  # § on every estimate it applies to, main or not
        if F.name != "t12_fig_D":
            continue
        rings = set()
        for p, ax in zip(D_PANELS, F.fig.axes):
            for a, _, members in F.symbol_places:
                if a is ax:
                    assert set(members) <= on[p], (p, members)
            for m in F.marks:
                if m["panel"] == p and m["symbol"] in T.SYMBOLS:
                    assert m["item"] in on[p], m
                    put = m["symbol"] in ("†", "‡") if p == "D(b)" else True
                    assert m.get("in_figure", True) == put, m
                    seen_off += not m.get("in_figure", True)
            here = {ln.get_label() for ln in ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "none"}
            assert here == {m["item"] for m in F.marks if m["panel"] == p and m["symbol"] == "§"}, p
            assert p != "D(b)" or not here  # no estimate in (b)
            rings |= {x.replace(" ÷ measured", "") for x in here}
        assert rings == {row for row, _ in F.sections}  # § on every estimate it applies to, once in the caption
    close(figs)
    if kind == "missing":
        assert seen_off  # marks of other points went to the caption and T8 only
        cap = (r["out"] / "t12_fig_D_caption.tex").read_text()
        rec = record(r, "t12_fig_D")
        para = [m for m in rec["marks"] if m["symbol"] == "¶"]
        assert any(m["item"] == "MuonW β 0.975 measured" and m["panel"] == "D(b)" and m.get("in_figure") is False
                   for m in para)
        n = len({m["item"] for m in para})  # revision 4: a point drawn in two panels counted once
        assert f"\\P{{}} other marks, see Table T8 ({n}; list in Table T8)." in cap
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
        # revision 4: D's drawn items changed; revision 3.4's D (the baseline of test 44) stands in for them
        old_d = Counter(key({k: v for k, v in x.items() if k not in cut})
                        for x in json.loads(BASELINE_34.read_text())["sets"][name]["d_record"]["drawn"])
        assert bag("ABC") + old_d == Counter(key(x) for x in want[f"t12_fig_main{sfx}"]), name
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
    for p in "ABC":  # revision 3.2: at 6.5 in every top legend has its full words
        rec = record(ran["normal"], f"t12_fig_{p}")
        assert not [e for e in rec["figure_words"]["table"] if e["form"] == "short"], p
    # revision 4: D has no top legend; (b)'s names take the short form exactly when the full words do not fit one line
    for name, r in sets(ran, ran_r1).items():
        rec = d_record(r, name)
        width = rec["layout"]["names_width"]["D(b)"]
        forms = {e["old"]: e["form"] for e in rec["figure_words"]["table"] if e["old"] in T.NAME.values()}
        assert set(forms) == set(T.NAME.values()), name
        for old, form in forms.items():  # a name without a short form keeps its full words
            long_ = T.text_width(S.FIG_WORDS[old][0]) + T.D_HANDLE > width
            assert form == ("short" if long_ and S.FIG_WORDS[old][1] else "full"), (name, old)
    steps = {(x["rule"], x["old"]) for x in record(ran["normal"], "t12_fig_D")["figure_words"]["word_steps"]}
    assert (7, "𝔅 vs S1") in steps and (1, "CBS") in steps  # D's sentence and the draft's


DISCLOSURES_ALL = {  # sec. 16-5, by figure (revision 3.2: each panel's own)
    "t12_fig_B": ("Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.",),
    "t12_fig_C": ("β = 0.975 / 0.929: Fig. F6. Adaptive batch size (Q3): reported separately. Order-of-magnitude check "
                  "only; this comparison was chosen after the values of the learning-rate search (stage 3-1) were "
                  "seen. B̂ is not a measurement of B_noise. The spectral noise scale has no κ factor.",),
    "t12_fig_D": ("𝔅_MuonH vs spectral noise scale: ", "Draft: smaller critical batch size at larger β. Effects of β "
                  "include the learning rate chosen for each β (same learning rate as β 0.95 only: MuonW, Muon1/2 β "
                  "0.929). Differences between optimizers and between pairs in the change with β are not tested. One "
                  "seed per estimate (MuonH β 0.95: seeds 1–3)."),  # revision 4 (sec. 16-14 (10)): in this order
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
    assert "$\\hat{B}$: two-point conversion of the steps" in cap  # revision 3.3's short phrases
    # revision 4 (sec. 16-14 (10)): D's Terms are a fixed list without "Ratio to β = 0.95"
    assert "Ratio to $\\beta$ = 0.95: for the same optimizer" not in cap


def caption_check(r, fig):
    """Tests 35 and 40 on a figure of the part all (TT.check_caption_text, as on the part t12s33)."""
    (figs, _), _, _ = built(r)
    F = next(x for x in figs if x.name == fig)
    face = TT.face_texts(F)
    parts = T.caption_parts(F, TT.git(r["repo"], "rev-parse", "HEAD").stdout.strip(), face)
    close(figs)
    cap = (r["out"] / f"{fig}_caption.tex").read_text()
    first = T.COMPARE.get(KEY[fig]) or T.CAPTION_NOTE["F7"].format(sigma=SP.SIGMA)
    fixed = None
    if fig == "t12_fig_D":  # revision 4 (sec. 16-14 (10)): (i) with the panels' sentence, the Terms a fixed list
        first = D_SPEC["compare"] + " " + D_SPEC["panels"]
        fixed = (D_SPEC["terms"], d_phrases())
    TT.check_caption_text(fig, parts, face, cap, first, DISCLOSURES_ALL[fig],
                          always=("Average over checkpoints",) if fig in ALWAYS else (), fixed=fixed)


def test_36_the_top_legends_of_a_to_d(ran, ran_r1):
    for name, r in sets(ran, ran_r1).items():
        sfx = T.suffix_of("all", 1, 1) if name == "r1" else ""
        for p in "ABC":
            lay = json.loads((r["out"] / f"t12_fig_{p}{sfx}.json").read_text())["layout"]
            assert lay["top_legend_rows"] == (3 if p == "A" else 2), (name, p)  # sec. 16-11 (1)
        assert "top_legend_rows" not in d_record(r, name)["layout"]  # revision 4 (sec. 16-14 (8)): no legend box
    (figs, _), _, _ = built(ran["normal"])
    for F in figs:
        if F.name in ("t12_fig_A", "t12_fig_B", "t12_fig_C"):
            pairs = [[t.get_text() for t in leg.get_texts()] for leg in F.fig.legends[:2]]
            assert pairs == [[S.FIG_WORDS["MuonW"][0], S.FIG_WORDS["Muon1"][0]],
                             [S.FIG_WORDS["MuonH"][0], S.FIG_WORDS["Muon2"][0]]], F.name  # the two rows by pair
            lr = [S.FIG_WORDS[T.HOW_TEXT[h]][0] for h in T.HOWS]
            assert ([t.get_text() for t in F.fig.legends[2].get_texts()] == lr) == (F.name == "t12_fig_A"), F.name
            texts = [t.get_text() for t in F.fig.texts]
            assert ("Learning rate:" in texts) == (F.name == "t12_fig_A")
            assert S.FIG_WORDS[T.COMPARED][0] in texts
        elif F.name == "t12_fig_D":  # revision 4 (sec. 16-14 (8)): each panel's names right of its frame, no box
            assert len(F.fig.legends) == 3
            got = [[t.get_text().replace("\n", " ") for t in leg.get_texts()] for leg in F.fig.legends]
            short = {e["old"] for e in F.wd.record()["table"] if e["form"] == "short"}
            opt = [S.FIG_WORDS[T.NAME[m]][1 if T.NAME[m] in short else 0] for m in T.METHODS]
            assert got == [[T.math_text(x) for x in names] for names in (
                [D_SPEC["measured"], D_SPEC["muonh_up"], D_SPEC["kappa"], D_SPEC["star"], D_SPEC["one"]],
                opt + [D_SPEC["star"], D_SPEC["one"]],
                [D_SPEC["muonh_up"], D_SPEC["s1_d0"], D_SPEC["bar"], D_SPEC["band"], D_SPEC["one"]])]
            assert not any(leg.get_frame_on() for leg in F.fig.legends)
            for leg, ax in zip(F.fig.legends, F.fig.axes):  # outside the frame, on its right
                F.fig.canvas.draw()
                rend = F.fig.canvas.get_renderer()
                assert leg.get_window_extent(renderer=rend).x0 > ax.get_window_extent(renderer=rend).x1
            texts = [t.get_text() for t in F.fig.texts]
            assert "Learning rate:" not in texts and S.FIG_WORDS[T.COMPARED][0] not in texts
        else:
            continue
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
    """F7's †, ‡ and ¶ are put on MuonH's two rows only (sec. 15-3), D's on MuonH's points in (a) and (c) and † and ‡ on
    every measured point in (b) (revision 4, sec. 16-14 (10)): their captions say so, D's once for all its symbols;
    § (a ring on every estimate it applies to) does not, nor does any other figure."""
    bold, muonh = T.latex("drawn only on the bold points", caption=True), T.latex(
        "drawn only on MuonH's 𝔅_MuonH and measured points", caption=True)
    where = T.latex("Symbols are drawn only on MuonH's points in (a) and (c)", caption=True)
    tex = {"†": "\\dag{}", "‡": "\\ddag{}", "¶": "\\P{}"}
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        for p in sorted(r["out"].glob("*_caption.tex")):
            cap = p.read_text()
            base = re.match(r"t12_fig_[A-Za-z0-9]+", p.name)[0]
            for line in re.findall(r"\\S\{\} null points[^.]*\.", cap):
                assert bold not in line and muonh not in line and where not in line, (name, p.name)
            assert bold not in cap, (name, p.name)
            if base == "t12_fig_D":
                shown = [s for s in ("†", "‡", "¶") if tex[s] + " " in cap]
                assert muonh not in cap and (where in cap) == bool(shown)
                if shown:
                    b = [s for s in shown if s != "¶"]
                    tail = (", and " + " and ".join(b) + " on all measured points in (b)") if b else ""
                    assert cap.count(where) == 1 and T.latex(
                        "Symbols are drawn only on MuonH's points in (a) and (c)" + tail + ".", caption=True) in cap
                seen.add("D" if shown else "D without symbols")
            elif base == "t12_fig_F7":
                assert where not in cap and (muonh in cap) == bool(re.search(r"\\(?:dag|ddag|P)\{\} ", cap))
                seen.add("F7" if muonh in cap else "F7 without symbols")
            else:
                assert muonh not in cap and where not in cap, (name, p.name)
    assert {"D", "F7"} <= seen


# ----------------------------------------------------------------------------- revision 4 and 4.1 (sec. 16-14, 16-15)

BASELINE_34 = REPO / "tests" / "data" / "t12_figures_rev3_4_baseline.json"  # revision 3.4's tool on the four sets
INPUTS_SENTENCE = re.compile(r"Inputs: outputs at commit [0-9a-f]{7};")
D_PANELS = ("D(a)", "D(b)", "D(c)")
# the spec's values (sec. 16-14 (1)-(3), (5), (6), (8), (10)), written here so that the tool is checked against them
D_FIXED_X = {"D(a)": (0.90, 0.99), "D(b)": (0.915, 0.99), "D(c)": (0.915, 0.99)}  # (b): revision 4.2
D_FIXED_Y = {"D(a)": (0.2, 4.5), "D(b)": (0.5, 2.0), "D(c)": (0.25, 4.0)}
D_TICKS_X = {"D(a)": ["0.90", "0.929", "0.95", "0.975", "0.99"], "D(b)": ["0.929", "0.95", "0.975"],
             "D(c)": ["0.929", "0.975"]}
D_TICKS_Y = {"D(a)": ["0.25×", "0.5×", "1×", "2×", "4×"], "D(b)": ["0.5×", "1×", "2×"],
             "D(c)": ["0.25×", "0.5×", "1×", "2×", "4×"]}
D_SHIFT = {"MuonW": -0.009, "Muon1": -0.003, "MuonH": 0.003, "Muon2": 0.009, "muonh_up": -0.003, "s1_d0": 0.003}
D_SPEC = dict(
    compare="How the estimates and the measured two-point conversion change with momentum β, as a ratio to β = 0.95 "
            "within each optimizer (1 at β = 0.95 by construction), together with the draft formula's ratio of the "
            "momentum factor κ.",  # revision 4.2 (sec. 16-16 (2), (3))
    panels="(a) MuonH, the pre-registered main test. (b) Points in a β column are offset horizontally (weight-decay pair "
           "left, Hyperball pair right). (c) 1 is perfect agreement; shaded: factor-of-2 range used by the "
           "pre-registered test (not a confidence interval); bars: measured-side 95% interval, estimate held fixed "
           "(excludes checkpoint-averaging and seed variation; the test used point values); absolute values: Fig. C.",
    noise=("plotted as estimated (not converted to the bound-based critical batch size)",
           "not converted to the bound-based critical batch size"),  # sec. 16-16 (4)
    terms=("Noise scale", "𝔅_MuonH as implemented", "Spectral noise scale", "κ", "Average over checkpoints", "B̂"),
    spectral="in (c) it is a baseline, not part of the main test.",
    undetermined=", so the test does not support the statement that 𝔅_MuonH predicted the direction of the change",
    s1="𝔅_MuonH vs spectral noise scale: compared, no statement (rule not met: direction undetermined).",  # 16-16 (7)
    draft="Draft: smaller critical batch size at larger β.",
    pairs="Differences between optimizers and between pairs in the change with β are not tested.",
    seeds="One seed per estimate (MuonH β 0.95: seeds 1–3).",
    reference="Marks on the β = 0.95 reference settings: Fig. A and Table T8.",
    title="D. Effect of Momentum Parameter (β)",
    title_a="(a) MuonH: measured change with β not resolved (95% intervals include 1)",
    title_a_plain="(a) MuonH: measured and predicted change with β",
    title_b="(b) Measured ratio for the four Muon variants", title_c="(c) MuonH: predicted ratio ÷ measured ratio",
    xlabel="Momentum parameter β", ylabel_ab="Ratio to β = 0.95", ylabel_c="Predicted ratio ÷ measured ratio",
    measured="measured: ratio of B̂ (two-point conversion), 95% interval",
    muonh_up="𝔅_MuonH as implemented: ratio of averages", kappa="draft formula: ratio of κ (other factors fixed)",
    s1_d0="spectral noise scale (baseline): ratio of averages", star="β = 0.95 (reference)", one="no change (ratio 1)",
    band="factor-of-2 range (pre-registered; not a confidence interval)",
    bar="measured-side 95% interval (estimate held fixed)",
)
D_FORBIDDEN = ("proposed", "Measured CBS", "Relative critical batch size", "accuracy")  # sec. 16-14 (14) 47
D_REMOVED = (  # sec. 16-16 (2)-(7): the words replaced, in none of D's captions
    "as a ratio to β = 0.95 (each series is normalized within one optimizer and equals 1 at β = 0.95 by construction),",
    "(b) Measured ratio for the four Muon variants; points in a β column are offset horizontally (weight-decay pair "
    "left, Hyperball pair right).",
    "(c) MuonH: predicted ratio ÷ measured ratio; 1 is perfect agreement;",
    "bars: measured-side 95% interval with the estimate held fixed (it excludes variation from how checkpoints are "
    "averaged and from seeds; the test used the point values)",
    "plotted as estimated (not converted to the bound-based critical batch size)",
    "; the measured direction is undetermined at both β, so the test does not support the statement that 𝔅_MuonH "
    "predicted the direction of the change",
    "(rule not met: the measured direction is undetermined)",
)
COUNTS = re.compile(r"\((?:direction|measured|no estimated|within|off by)[^()]* [0-9]+(?:, [^()]* [0-9]+)?\)")  # 16-16 (5)
UNDETERMINED = "実測の向きが決まらない"


def suffix(name):
    return T.suffix_of("all", 1, 1) if name == "r1" else ""


def d_phrases():
    """D's own phrases of two Terms (sec. 16-14 (10), 16-16 (4)) from revision 3.3's."""
    phrase = {t: x for t, x, *_ in S.TERMS}
    assert D_SPEC["noise"][0] in phrase["Noise scale"]
    return {"Noise scale": phrase["Noise scale"].replace(*D_SPEC["noise"]),
            "Spectral noise scale": phrase["Spectral noise scale"].rstrip(".") + "; " + D_SPEC["spectral"]}


def d_record(r, name):
    return json.loads((r["out"] / f"t12_fig_D{suffix(name)}.json").read_text())


def t7a_rows(r, name):
    """T7a's rows by (comparison, method, beta, estimator, measured, aggregation)."""
    rows = csv.DictReader(io.StringIO((r["out"] / f"t12_table_T7a{suffix(name)}.csv").read_text()))
    return {(x["comparison"], x["method"], x["beta"], x["estimator"], x["measured"], x["aggregation"]): x for x in rows}


def enc(v):
    """A number as the records write it (+inf as "+inf")."""
    return "+inf" if math.isinf(v) else v


def d_inputs(r, name):
    """(d, q) of a set (the second outputs for r1), read from its committed inputs."""
    run = 1 if name == "r1" else None
    files = T.input_files("all", run, q2_run=run)
    data = {rel: (r["repo"] / rel).read_bytes() for _, rel in files}
    return T.Inputs(files, data), T.Q2Inputs(files, data)


def test_43_every_output_but_d_is_revision_3_4s(ran, ran_r1):
    """Sec. 16-14 (14) 43 with 16-15 (2) and 16-17 (3): every figure but D (F7 included) and every table, PDF, PNG, CSV
    and LaTeX, byte for byte as revision 3.4's tool wrote them on the four sets, but B's PDF and PNG (its title,
    revision 4.3); their records' drawn alike (B's too); their captions alike but for the commit in the Inputs
    sentence (the records' head, tool hash and times are not compared)."""
    base = json.loads(BASELINE_34.read_text())
    assert base["tool_head"].startswith("901f185")  # main before revision 4
    # the baseline's environment; Python by its minor version only (spec 14-12): Homebrew moved the Mac from 3.14.10
    # to 3.14.11 on 2026-12-09, and this file's run on 3.14.11 failed only at this check
    assert T.VERSIONS["python"].split(".")[:2] == base["versions"]["python"].split(".")[:2]
    keep = ("matplotlib", "numpy")
    assert {k: T.VERSIONS[k] for k in keep} == {k: base["versions"][k] for k in keep}
    f7 = []
    for name, r in sets(ran, ran_r1).items():
        sfx = suffix(name)
        want = base["sets"][name]
        figs = sorted(p.stem for p in r["out"].glob("t12_fig_*.json") if p.stem != f"t12_fig_D{sfx}")
        assert figs == want["figures"], name
        f7 += [name for f in figs if f == f"t12_fig_F7{sfx}"]
        title_b = {f"t12_fig_B{sfx}{e}" for e in (".pdf", ".png")}  # revision 4.3: B's title band
        assert title_b <= set(want["files"]), name
        files = sorted(p.name for p in r["out"].iterdir() if p.name not in title_b and (
            p.name.startswith("t12_table_") or (p.stem in figs and p.suffix in (".pdf", ".png"))))
        assert files == sorted(set(want["files"]) - title_b), name
        got = {n: hashlib.sha256((r["out"] / n).read_bytes()).hexdigest() for n in files}
        assert got == {n: h for n, h in want["files"].items() if n not in title_b}, (
            name, [n for n in files if got[n] != want["files"][n]])
        for f in figs:
            cap = (r["out"] / f"{f}_caption.tex").read_text()
            assert len(INPUTS_SENTENCE.findall(cap)) == 1, (name, f)
            assert INPUTS_SENTENCE.sub("Inputs: outputs at commit <commit>;", cap) == want["captions"][
                f"{f}_caption.tex"], (name, f)
            assert record(r, f)["drawn"] == want["drawn"][f], (name, f)
    assert f7 == ["missing"]  # F7 is drawn in the set missing only, as in revision 3.4 (revision 4.1)


def test_44_d_draws_revision_3_4s_values_and_t7a_factors(ran, ran_r1):
    """Sec. 16-14 (14) 44: (a)'s and (b)'s points, intervals and line are revision 3.4's D's; (c)'s points are T7a's
    factors (comparison 3, measured rho_meas, G0) and its bars the estimate ÷ the ends of the measured interval."""
    base = json.loads(BASELINE_34.read_text())
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        old = base["sets"][name]["d_record"]["drawn"]
        rec = d_record(r, name)
        old_pts = {x["item"]: x for x in old if x["what"] == "point"}
        pts = {p: [x for x in rec["drawn"] if x["panel"] == p and x["what"] == "point"] for p in D_PANELS}

        def same(x):
            o = old_pts[x["item"]]
            return (x["y"], x["low"], x["high"], x["kind"]) == (o["y"], o["low"], o["high"], o["kind"])
        want_a = {k for k in old_pts if k.startswith("MuonH β ") and k.endswith((" measured", " muonh_up"))}
        assert {x["item"] for x in pts["D(a)"]} == want_a and want_a, name
        for x in pts["D(a)"]:  # at beta itself (no offset in (a))
            assert same(x) and x["x"] == float(x["item"].split()[2]), (name, x["item"])
        assert [x for x in rec["drawn"] if x["what"] == "line"] == [
            dict(x, panel="D(a)") for x in old if x["what"] == "line"], name  # the draft formula's κ line
        want_b = {k for k in old_pts if k.endswith(" measured")}
        assert {x["item"] for x in pts["D(b)"]} == want_b and want_b, name
        for x in pts["D(b)"]:
            m, b = x["item"].split()[0], float(x["item"].split()[2])
            assert same(x) and x["x"] == pytest.approx(b + D_SHIFT[m], abs=1e-12), (name, x["item"])
        t7a = t7a_rows(r, name)
        want_c = {}
        for b in ("975", "929"):
            for f in T.MAIN_FORMS:
                row = t7a.get(("3", "muonh", b, f, "rho_meas", "G0"))
                if row and row["factor"] and math.isfinite(float(row["factor"])) and float(row["factor"]) > 0:
                    want_c[f"MuonH β 0.{b} {f} ÷ measured"] = row
        assert {x["item"] for x in pts["D(c)"]} == set(want_c), name
        for x in pts["D(c)"]:
            row = want_c[x["item"]]
            est = float(row["value"])
            assert x["y"] == float(row["factor"]) and x["estimate"] == est, (name, x["item"])
            assert x["x"] == pytest.approx(float(x["item"].split()[2]) + D_SHIFT[x["estimator"]], abs=1e-12)
            if not row["reference_interval"]:
                assert x["low"] is None and x["high"] is None
                continue
            lo, hi = (float(v) for v in row["reference_interval"].split("; "))
            assert x["measured_interval"] == [enc(lo), enc(hi)]
            assert x["low"] == pytest.approx(est / hi) and x["high"] == ("+inf" if lo == 0 else pytest.approx(est / lo))
            seen.add("+inf" if lo == 0 else "0" if math.isinf(hi) else "finite")
            meas = old_pts.get(f"MuonH β {x['item'].split()[2]} measured")  # the interval (a) draws
            assert meas is None or [meas["low"], meas["high"]] == x["measured_interval"]
    assert seen == {"finite", "+inf", "0"}


def d_ticks(ax):
    return ([t.get_text() for t in ax.get_xticklabels() if t.get_text()],
            [t.get_text() for t in ax.get_yticklabels() if t.get_text()])


def test_45_d_axes_offsets_and_titles(ran, ran_r1):
    """Sec. 16-14 (14) 45: axes, ranges and ticks (2, 3; a widened range in test 10), the offsets (5, 6), the panels'
    titles (1); (a)'s title says the judgment only when both levels are exactly 実測の向きが決まらない (16-15 (3) 1)."""
    for name, r in sets(ran, ran_r1).items():
        rec = d_record(r, name)
        figs, _ = built_any(r, 1 if name == "r1" else None)
        F = next(x for x in figs if x.name == "t12_fig_D")
        texts = [t.get_text() for t in F.fig.texts]
        heads = [t for t in texts if t.startswith(("D. ", "(a) ", "(b) ", "(c) "))]
        assert heads == [D_SPEC["title"], D_SPEC["title_a_plain"], D_SPEC["title_b"], D_SPEC["title_c"]], name
        assert not F.fig.patches  # no heading band (sec. 16-14 (1))
        F.fig.canvas.draw()
        for p, ax in zip(D_PANELS, F.fig.axes):
            assert ax.get_xscale() == "linear" and ax.get_yscale() == "log"
            assert tuple(round(v, 6) for v in ax.get_xlim()) == D_FIXED_X[p]
            xt, yt = d_ticks(ax)
            assert xt == D_TICKS_X[p] and [float(v) for v in xt] == list(rec["axes"][p]["xticks"])
            if not rec["axes"][p]["widened"]:
                assert yt == D_TICKS_Y[p], (name, p, yt)
            assert ax.get_xlabel() == D_SPEC["xlabel"]
            assert ax.get_ylabel().replace("\n", " ") == (D_SPEC["ylabel_c"] if p == "D(c)" else D_SPEC["ylabel_ab"])
            assert all(set(t.get_text()) <= set(T.SYMBOLS) for t in ax.texts)  # only symbols in a frame (16-14 (8))
        close(figs)
        for x in rec["drawn"]:
            if x["what"] != "point":
                continue
            b = float(x["item"].split()[2])
            shift = {"D(a)": 0.0, "D(b)": D_SHIFT.get(x["item"].split()[0]), "D(c)": D_SHIFT.get(x.get("estimator"))}
            assert x["x"] == pytest.approx(b + shift[x["panel"]], abs=1e-12), (name, x["item"])
    # the title of (a) under other main judgments: both levels undetermined, one of them without an interval
    r = ran["normal"]
    tr = S.Translator()
    for both, title in ((UNDETERMINED, D_SPEC["title_a"]), (UNDETERMINED + "（区間がない）", D_SPEC["title_a_plain"])):
        d, q = d_inputs(r, "normal")
        rows = q.doc["main_judgment"]["rows"]
        rows["0.975"]["direction"], rows["0.929"]["direction"] = UNDETERMINED, both
        with plt.rc_context(T.RC):
            F = T.fig_D(d, q, tr)
            texts = [t.get_text() for t in F.fig.texts]
            plt.close(F.fig)
        assert texts[1] == title and texts.count(D_SPEC["title_a"]) == (title == D_SPEC["title_a"])
        assert (D_SPEC["undetermined"] in " ".join(F.caption)) == (title == D_SPEC["title_a"])


def test_46_d_marks(ran, ran_r1):
    """Sec. 16-14 (14) 46 with 16-15 (3) 4: (a) the marks of revision 3.4's main-test points; (b) every measured
    point's symbols of revision 3.4, † and ‡ on the point, ¶ in the caption and T8 only; (c) T7a's symbols of the
    row. Every symbol put on a point is drawn by it, and no other."""
    base = json.loads(BASELINE_34.read_text())
    main = {f"MuonH β {b} {w}" for b in ("0.975", "0.929") for w in ("measured", "muonh_up")}
    seen = Counter()
    for name, r in sets(ran, ran_r1).items():
        rec = d_record(r, name)
        old = base["sets"][name]["d_record"]["marks"]

        def marks(p):
            return sorted((m["item"], m["symbol"], m.get("in_figure", True)) for m in rec["marks"] if m["panel"] == p)
        assert marks("D(a)") == sorted((m["item"], m["symbol"], m.get("in_figure", True)) for m in old
                                       if m["item"] in main), name
        assert marks("D(b)") == sorted((m["item"], m["symbol"], m["symbol"] in ("†", "‡")) for m in old
                                       if m["item"].endswith(" measured") and m["symbol"] in T.SYMBOLS), name
        t7a = t7a_rows(r, name)
        for x in rec["drawn"]:
            if x["panel"] == "D(c)" and x["what"] == "point":
                row = t7a[("3", "muonh", x["item"].split()[2][2:], x["estimator"], "rho_meas", "G0")]
                got = {m["symbol"] for m in rec["marks"] if m["panel"] == "D(c)" and m["item"] == x["item"]}
                assert got == set(row["symbols"]), (name, x["item"], row["symbols"])
                assert all(m.get("in_figure", True) for m in rec["marks"] if m["item"] == x["item"])
        seen.update(m[1] for p in D_PANELS for m in marks(p))
        figs, _ = built_any(r, 1 if name == "r1" else None)
        F = next(x for x in figs if x.name == "t12_fig_D")
        put = {(p, s, it) for p, ax in zip(D_PANELS, F.fig.axes) for a, t, members in F.symbol_places if a is ax
               for s in t.get_text() for it in members}
        assert put == {(m["panel"], m["symbol"], m["item"]) for m in rec["marks"] if m["symbol"] in T.SYMBOLS
                       and m.get("in_figure", True)}, name
        close(figs)
    assert {"†", "‡", "¶", "§"} <= set(seen)


def descriptive(rec_drawn, t7a):
    """The descriptive sentence of sec. 16-14 (10) made here from T7a's values and measured intervals: per beta the
    series outside, then inside, the interval (its ends inside); a beta without an interval, a series without a value,
    left out (16-15 (3) 5)."""
    clauses = []
    for b in ("975", "929"):
        rows = {f: t7a.get(("3", "muonh", b, f, "rho_meas", "G0")) for f in T.MAIN_FORMS}
        rows["kappa"] = t7a.get(("3", "muonh", b, "kappa", "rho_meas", "kappa"))
        ivs = {x["reference_interval"] for x in rows.values() if x}
        assert len(ivs) <= 1  # one measured interval per beta
        if not ivs or not next(iter(ivs)):
            continue
        lo, hi = (float(v) for v in next(iter(ivs)).split("; "))
        name = {"muonh_up": "𝔅_MuonH", "kappa": "the draft formula", "s1_d0": "the spectral noise scale"}
        vals = [(name[k], float(rows[k]["value"])) for k in ("muonh_up", "kappa", "s1_d0")
                if rows[k] and rows[k]["value"] and 0 < float(rows[k]["value"]) < math.inf]
        if not vals:
            continue
        two = (lambda v: "+∞" if math.isinf(v) else f"{v:.2f}")
        span = f"[{two(lo)}, {two(hi)}]"
        side = [[f"{n} ({two(v)})" for n, v in vals if (lo <= v <= hi) is inside] for inside in (False, True)]
        said = [f"{T.d_and(g)} {'lies' if len(g) == 1 else 'lie'} {w}" for g, w in zip(side, ("outside", "inside")) if g]
        where = f"the measured 95% interval {span}" if not clauses else f"it ({span})"
        clauses.append(f"at β = 0.{b}, {said[0]} {where}" + (f" and {said[1]}" if len(said) > 1 else ""))
    return ("Descriptive, not part of the pre-registered test: " + "; ".join(clauses) + ".") if clauses else None


def test_47_d_caption(ran, ran_r1):
    """Sec. 16-14 (14) 47 with 16-16 (9): the decided strings in their order and none of the replaced ones; the main
    judgment without counts, a word the same at both levels once (both cases); the descriptive sentence's outside and
    inside from the values and intervals; the sentences of the readings 2 and 3 exactly when their conditions hold;
    no forbidden word on D's face or in its caption (the other figures' captions: test 43)."""
    phrase = {t: x for t, x, *_ in S.TERMS}
    phrase.update(d_phrases())
    terms = "Terms: " + " ".join(phrase[t] for t in D_SPEC["terms"]) + " Full definitions: Table T9."
    seen = set()
    for name, r in sets(ran, ran_r1).items():
        cap = (r["out"] / f"t12_fig_D{suffix(name)}_caption.tex").read_text()
        rec = d_record(r, name)
        assert cap.startswith(T.latex(D_SPEC["compare"] + " " + D_SPEC["panels"] + " " + terms, caption=True) + " ")
        order = ["Pre-registered result (MuonH): ", "Draft formula ÷ measured: ", "𝔅_MuonH vs spectral noise scale: ",
                 D_SPEC["draft"], "Effects of β include the learning rate", D_SPEC["pairs"], D_SPEC["seeds"], "Not drawn",
                 D_SPEC["reference"], "Inputs: outputs at commit "]
        at = [cap.find(T.latex(s, caption=True)) for s in order]
        assert -1 not in at and at == sorted(at), (name, at)
        for w in D_REMOVED:
            assert T.latex(w, caption=True) not in cap, (name, w)
        _, q = d_inputs(r, name)
        mj = q.doc["main_judgment"]
        result = cap[at[0]:cap.index(". ", at[0])]
        assert not COUNTS.search(result), (name, result)
        if mj["counts"] is not None:  # aggregate's judgment per level
            tr = S.Translator()
            for key, word in (("direction", "direction"), ("magnification", "factor")):
                ws = [tr(mj["rows"][b][key]) for b in ("0.975", "0.929")]
                want = (f"{word}: {ws[0]} at both β" if ws[0] == ws[1]
                        else f"{word}: β 0.975 {ws[0]}, β 0.929 {ws[1]}")
                assert T.latex(want, caption=True) in result, (name, want)
                seen.add("same" if ws[0] == ws[1] else "different")
        t7a = t7a_rows(r, name)
        kap = [t7a.get(("3", "muonh", b, "kappa", "rho_meas", "kappa")) for b in ("975", "929")]
        two = [f"{float(x['factor']):.2f}" if x and x["factor"] else "not available" for x in kap]
        assert T.latex(f"Draft formula ÷ measured: {two[0]} at β = 0.975, {two[1]} at β = 0.929 (Table T7a).",
                       caption=True) in cap
        want = descriptive(rec["drawn"], t7a)
        assert (want is None and "Descriptive" not in cap) or T.latex(want, caption=True) in cap, (name, want)
        assert T.latex(D_SPEC["undetermined"], caption=True) not in cap and T.latex(D_SPEC["s1"], caption=True) not in cap
        figs, _ = built_any(r, 1 if name == "r1" else None)
        F = next(x for x in figs if x.name == "t12_fig_D")
        face = "\n".join(TT.face_texts(F))
        close(figs)
        for w in D_FORBIDDEN:
            assert w.lower() not in face.lower() and w.lower() not in cap.lower(), (name, w)
    assert seen == {"same", "different"}  # extreme: the same words; normal: different ones
    # made here: an interval with a series at each end (both inside), and both readings' conditions
    r = ran["normal"]
    d, q = d_inputs(r, "normal")
    s1 = q.comp(3, "muonh", "929", "s1_d0", "rho_meas")["value"]
    d.q2cond[("muonh", "929")]["rho_meas"]["interval"] = [s1, 1.5]
    rows = q.doc["main_judgment"]["rows"]
    rows["0.975"]["direction"] = rows["0.929"]["direction"] = UNDETERMINED
    for lv in q.doc["s1_comparison"]["levels"]:
        lv["direction"] = {k: UNDETERMINED for k in lv["direction"]}
    with plt.rc_context(T.RC):
        F = T.fig_D(d, q, S.Translator())
        plt.close(F.fig)
    text = " ".join(F.caption)
    assert f"{s1:.2f}" == "1.36" and ("at β = 0.929, the draft formula (1.52) lies outside it ([1.36, 1.50]) and "
                                       "𝔅_MuonH (1.50) and the spectral noise scale (1.36) lie inside.") in text
    # sec. 16-16 (6): the result's form; no main-test notes when there are none
    assert text.startswith("Pre-registered result (MuonH): direction: measured direction undetermined at both β"
                           + D_SPEC["undetermined"] + "; factor: β 0.975 off by more than 2×, β 0.929 within 2×; "
                           "predicted ÷ measured: 0.34 at β = 0.975, 1.50 at β = 0.929. Draft formula")
    assert D_SPEC["s1"] in text and not any(w in text for w in D_REMOVED)
    rows["0.975"]["magnification"] = rows["0.929"]["magnification"]
    with plt.rc_context(T.RC):
        F = T.fig_D(d, q, S.Translator())
        plt.close(F.fig)
    assert "; factor: within 2× at both β; predicted ÷ measured: " in " ".join(F.caption)
    q.doc["s1_comparison"]["text"] = "x"  # reading 2: only without a text
    with plt.rc_context(T.RC):
        F = T.fig_D(d, q, S.Translator())
        plt.close(F.fig)
    assert D_SPEC["s1"] not in " ".join(F.caption)


def test_48_d_writes_svg_and_fits_a_page(ran, ran_r1):
    """Sec. 16-14 (14) 48 with (11), (13): D's .svg (and no other figure's), its hash in the record; page_fit's fits
    true for D in the sets normal, extreme and _r1."""
    for name, r in sets(ran, ran_r1).items():
        sfx = suffix(name)
        svgs = sorted(p.name for p in r["out"].glob("*.svg"))
        assert svgs == [f"t12_fig_D{sfx}.svg"], name
        data = (r["out"] / svgs[0]).read_bytes()
        assert data.startswith(b"<?xml") and b"<svg" in data and b"<dc:date>" not in data
        rec = d_record(r, name)
        assert rec["files"][svgs[0]] == hashlib.sha256(data).hexdigest()
        if name != "missing":
            assert rec["page_fit"]["fits"] is True, (name, rec["page_fit"])


def test_49_d_marks_in_a_beta_column_stand_apart(ran, ran_r1):
    """Sec. 16-16 (9) 49: in (b) and (c), marks next to each other in a beta column are at least a mark's width
    (size + edge width) + 1 pt apart, measured in pt on the figure at every offset of the column, whether its point
    is drawn or not (the worst case, whatever the values); the points drawn are at those offsets."""
    offsets = {"D(b)": sorted(D_SHIFT[n] for n in ("MuonW", "Muon1", "MuonH", "Muon2")),
               "D(c)": sorted(D_SHIFT[n] for n in ("muonh_up", "s1_d0"))}
    for name, r in sets(ran, ran_r1).items():
        rec = d_record(r, name)
        figs, _ = built_any(r, 1 if name == "r1" else None)
        F = next(x for x in figs if x.name == "t12_fig_D")
        F.fig.canvas.draw()
        for p, ax in zip(D_PANELS[1:], F.fig.axes[1:]):
            items = {x["item"]: x for x in rec["drawn"] if x["panel"] == p and x["what"] == "point"}
            marks = [ln for ln in ax.lines if ln.get_label() in items and ln.get_markerfacecolor() != "none"]
            assert {ln.get_label() for ln in marks} == set(items), (name, p)
            width = max(ln.get_markersize() + ln.get_markeredgewidth() for ln in marks)
            for b in (0.929, 0.975):
                xs = [b + o for o in offsets[p]]
                pt = [ax.transData.transform((x, 1.0))[0] * 72.0 / F.fig.dpi for x in xs]
                gaps = [v - u for u, v in zip(pt, pt[1:])]
                assert min(gaps) >= width + 1.0, (name, p, b, gaps, width)
            for x in items.values():
                b = float(x["item"].split()[2])
                assert any(abs(x["x"] - (b + o)) < 1e-12 for o in offsets[p]), (name, x["item"])
        close(figs)


def test_50_d_fits_a_page_when_both_levels_are_undetermined(ran):
    """Sec. 16-16 (9) 50: D of test 45's case "both levels 実測の向きが決まらない" fits a page (page_fit)."""
    r = ran["normal"]
    d, q = d_inputs(r, "normal")
    rows = q.doc["main_judgment"]["rows"]
    rows["0.975"]["direction"] = rows["0.929"]["direction"] = UNDETERMINED
    with plt.rc_context(T.RC):
        F = T.fig_D(d, q, S.Translator())
        texts = [t.get_text() for t in F.fig.texts]
        compare, terms, notes, parts = T.caption_parts(F, "0" * 40, TT.face_texts(F))
        plt.close(F.fig)
    assert D_SPEC["title_a"] in texts
    tex = T.caption_text(compare, terms, notes, parts, F.term_phrase)
    assert T.latex(D_SPEC["undetermined"], caption=True) in tex
    fit = T.page_fit(F.H / 72.0, tex)
    assert fit["fits"] is True, fit


TITLES = {"t12_fig_A": "A. Observation of Critical Batch Size", "t12_fig_B": "B. Evolution of Estimated Noise Scale",
          "t12_fig_C": "C. Estimated Noise Scale vs. Two-Point Conversion", "t12_fig_D": "D. Effect of Momentum Parameter (β)"}
TITLE_B_OLD = "B. Evolution of Estimated Critical Batch Size"


def test_51_b_title_names_the_noise_scale(ran, ran_r1):
    """Sec. 16-17 (3) 51: on the four sets, B's record has its new title in figure_words and the old title is in none
    of the words drawn on B; A's, C's and D's titles as before."""
    for name, r in sets(ran, ran_r1).items():
        sfx = suffix(name)
        rec = record(r, f"t12_fig_B{sfx}")
        assert dict(old=TITLE_B_OLD, new=TITLES["t12_fig_B"], form="full") in rec["figure_words"]["table"], name
        figs, _ = built_any(r, 1 if name == "r1" else None)
        faces = {F.name: TT.face_texts(F) for F in figs}
        close(figs)
        assert not [t for t in faces["t12_fig_B"] if TITLE_B_OLD in t], name
        for f, title in TITLES.items():
            assert title in faces[f], (name, f)
