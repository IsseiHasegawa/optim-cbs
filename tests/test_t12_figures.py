"""Spec 14-9 sec. 11 (exp03 TODO12, implementation 1): scripts/track3_cmp_t12_figures.py, the part t12s33, the gate,
the strings (track3_cmp_t12_strings) and the overlap check (track3_fig_overlap).

The inputs are never hand-written (sec. 9): the 14-8 outputs are made by the real 14-8 tool on the records and
ledgers the real driver writes (tests/test_t12s33_fit.py's world and fit, NB draws), from three scenarios (normal,
many missing, extreme), and committed into a third repository at sec. 1's places. Where the driver's scenarios cannot
make a case, the test changes the read inputs in memory and says so. CPU only; no network, no real cluster folders.
"""
import csv
import hashlib
import io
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
FIGS = ("t12_fig_A", "t12_fig_F1a", "t12_fig_F1b", "t12_fig_F2", "t12_fig_F3", "t12_fig_F4")  # revision 3.4: F1 in two
TABLES = ("t12_table_T1", "t12_table_T2", "t12_table_T3", "t12_table_T4", "t12_table_T5", "t12_table_T6",
          "t12_table_T8", "t12_table_T9")  # revision 3.3: T9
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
                             # 3-2's slot S2 diverges at seed 2 and is run again with seed 11 (F2's rerun)
                             "muon1_95_524288": lambda env, pt, K: ("diverged", "nan") if env["CMP_SEED"] == "2"
                             else ("complete", f"{loss(pt, K):.5f}"),
                             # a middle point of A (beta 0.95) not drawn: Muon1's joining line breaks there
                             "muon1_95_262144": lambda env, pt, K: ("diverged", "nan"),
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

    assert main(part="all") == 2 and refused_line(capsys) == "input not committed"  # no aggregate output here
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
        assert missed[lab]["state_en"] == S.lookup(p["state"])
        assert f"not drawn,{lab},state,{p['state']},{S.lookup(p['state'])}" in t8
    # revision 3.3 (sec. 16-12 (4)): four items or more, their count and Table T8 in the caption
    assert len(rec["not_drawn"]) >= 4 and f"Not drawn: {len(rec['not_drawn'])} (list with reasons in Table T8)." in cap
    figs, _ = built(r["files"])
    for F in figs:
        texts = [t.get_text() for t in F.fig.texts]
        n = len(F.not_drawn)
        if F.name != "t12_fig_A":  # A counts its panel (below)
            assert any((f"Not drawn: {n} (see caption)" if n else "Not drawn: none") in t for t in texts)
        plt.close(F.fig)
    a = record(r, "t12_fig_A")
    nd_a = [x for x in a["not_drawn"] if x["panel"] == "A"]
    assert any(f"Not drawn: {len(nd_a)} (see caption)" in t for t in [x for x in _fig_texts(r, "t12_fig_A")])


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
    assert [x["item"] for x in a["not_drawn"] if x["what"] == "band"] == ["Muon1 measured CBS band",
                                                                          "MuonH measured CBS band"]
    assert "Muon2 measured CBS" not in {x["item"] for x in a["not_drawn"]}
    cap = (r["out"] / "t12_fig_A_caption.tex").read_text()
    # revision 3.1 (sec. 16-9 (2)): the caption's item names and reasons in the word steps; the record keeps them
    assert "Rule result: Muon2 measured critical batch size: no pair above 0.6 up to 4$\\times$ (rule result)." in cap
    assert ("Not drawn (3): Muon1 $\\beta$ 0.95 $\\frac{1}{2}$$\\times$ (diverged); Muon1 measured critical batch "
            "size (undetermined (smallest-batch pair missing)); MuonH measured critical batch size (not determined (an "
            "interval crosses 0.6)).") in cap  # revision 3.2: rule 12
    assert any("; Rule result: 1 (see caption)" in t for t in _fig_texts(r, "t12_fig_A"))


# ----------------------------------------------------------------------------- 5: the bands of A

def test_5_the_bands_of_a(ran):
    bands = {n: [x for x in record(ran[n], "t12_fig_A")["drawn"] if x["what"] == "band"] for n in ran}
    assert sorted((x["tokens"], x["members"], x["color"]) for x in bands["normal"]) == [
        ([524288, 1048576], ["MuonH"], T.BLUE), ([1048576, 2097152], ["MuonW", "Muon1", "Muon2"], T.GRAY)]
    assert [(x["tokens"], x["members"], x["color"]) for x in bands["missing"]] == [
        ([1048576, 2097152], ["MuonW"], T.ORANGE)]  # Muon1's 1/2x diverged (revision 1.1): its smallest pair is gone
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
    assert tr("これは表にない文") == S.OTHER and tr("同定") == "identified"
    assert tr("区分B：テストの印（改定14）") == "category B: テストの印 (改定14)"  # sec. 3-2's {kind}：{rest}（{rest2}）
    assert tr.unmapped_list() == ["これは表にない文"]


UNKNOWN = "これは表にない文（テスト）"


def test_8_unmapped_strings_go_to_the_record(ran, tmp_path):
    files = dict(ran["missing"]["files"])
    res = json.loads(files["t12s33_result.json"])
    res["comparisons"]["WD"]["multiple_comparison"] = UNKNOWN  # changed in memory: 14-8 writes no such sentence
    files["t12s33_result.json"] = (json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    repo = mock_repo(tmp_path, placed(files))
    run(repo, tmp_path / "out")
    rec = json.loads((tmp_path / "out" / "t12_record_t12s33.json").read_text())
    assert rec["unmapped"] == [UNKNOWN]
    assert json.loads((tmp_path / "out" / "t12_fig_F1a.json").read_text())["unmapped"] == [UNKNOWN]  # WD's figure
    t3 = (tmp_path / "out" / "t12_table_T3.csv").read_text()
    assert S.OTHER in t3 and UNKNOWN not in t3  # the original is in the record only
    t8 = (ran["missing"]["out"] / "t12_table_T8.csv").read_text()
    assert "mark,MuonW β 0.95 1×,marks,区分B：テストの印（改定14）,category B: テストの印 (改定14)" in t8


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
                           re.sub(r"(t12_(?:fig|table)_[A-Za-z0-9]+)", r"\1_r1", n) for n in before)  # F1a, F1b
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


def test_16_a_bar_marker_is_as_thin_as_its_edge():
    def draw(fig, ax):
        ax.plot([2], [5], marker="_", ms=20, mew=1, linestyle="none", label="bar")
        ax.text(2, 5.6, "x", ha="center", va="bottom", fontsize=8)  # above the bar, inside its width
    fig = small_figure(draw)
    assert not [x for x in OV.find_overlaps(fig) if x["b"] == "marker bar"]
    plt.close(fig)
    fig = small_figure(lambda f, ax: (ax.plot([2], [5], marker="_", ms=20, mew=1, linestyle="none", label="bar"),
                                      ax.text(2, 5, "x", ha="center", va="center", fontsize=8)))
    assert [x for x in OV.find_overlaps(fig) if x["b"] == "marker bar"]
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


# ----------------------------------------------------------------------------- revision 1

FILL_JA = {"X": "r(1/2)", "pairs": "r(1), r(2)", "n": "3", "job": "123", "q": "rho_meas", "m": "muon1", "b": "975",
           "s": "identified", "s2": "None", "slot": "S2", "rest": "abc", "rest2": "def", "tr": "発散", "name": "WD",
           "kind": "区分B", "how": "tested", "howja": "試した"}
FILL_EN = {"X": "½×→1×", "pairs": "1×→2×, 2×→4×", "n": "3", "job": "123", "q": "rho_meas", "m": "Muon1",
           "b": "0.975", "s": "identified", "s2": "None", "slot": "S2", "rest": "abc", "rest2": "def",
           "tr": "diverged", "name": "WD", "kind": "category B", "how": "LR tested"}


def test_8_every_word_and_form_of_sec_3_2_is_translated_with_one_inserted_example():
    for ja, en in S.WORDS + S.TEMPLATES:
        text = ja
        for k, v in FILL_JA.items():
            text = text.replace("{" + k + "}", v)
        assert S.lookup(text) == en.format(**{k: FILL_EN.get(k, "") for k in S.SLOTS}), ja
    assert S.lookup("TODO8の形の印（すべての組）はなしがまたぐ") == "TODO8-style mark (all pairs): CI crosses 0.6 at none"
    assert S.lookup("表にない組み合わせ：point_end なし, job_end time") == (
        "unlisted combination: point_end none, job_end time")
    assert S.lookup("範囲の外（上）") == "out of range (above)"
    assert S.lookup("muonwのnが0, muon1のnが0") == "n = 0 for MuonW, n = 0 for Muon1"
    assert S.lookup("欠けた組：r(1/4)（1/4x はさめず（届かず）, 1/2x 発散）, r(1/2)（1/2x 発散）") == (
        "missing pairs: ¼×→½× (¼× not bracketed (did not reach 3.28), ½× diverged), ½×→1× (½× diverged)")
    assert S.lookup("3-3のLは`final_val_loss_text`（5桁）。TODO3・TODO8の照合は`final_val_loss_full`") == (
        "L of 3-3 is final_val_loss_text (5 digits); TODO3/TODO8 matched on final_val_loss_full")


def test_8_rules_5_6_and_7():
    assert S.lookup("βの側（0.975）：出ない; 基準のβの側（0.95）：R14の点推定が(1/4, 1)の外") == (
        "β side (0.975): not available; base β side (0.95): R14 point estimate outside (1/4, 1)")
    assert S.lookup("βの側（0.975）：出ない; これは表にない文") is None  # rule 5: one part not covered
    assert S.lookup("1/4x 発散") == "¼× diverged"
    assert S.lookup("muonw_975_131072 発散") == "MuonW β 0.975 ¼× diverged"
    assert S.lookup("muonh_929_2097152 はさめず（届かず）") == "MuonH β 0.929 4× not bracketed (did not reach 3.28)"
    assert S.lookup("1/4x 未同定, 1/2x 発散") == "¼× unidentified (unbounded CI), ½× diverged"
    assert S.lookup("muon2_95_131072 未同定, muon2_95_262144 発散") == (
        "Muon2 β 0.95 ¼× unidentified (unbounded CI), Muon2 β 0.95 ½× diverged")
    assert S.lookup("1/4x 未同定, 1/2x 表にない状態") is None  # rule 7: one reason not of rule 6's form
    tr = S.Translator()
    assert tr("1/4x 未同定, 何か") == S.OTHER and tr.unmapped_list() == ["1/4x 未同定, 何か"]


def test_8_the_two_rows_of_12_5_follow_revision_17():
    assert S.lookup("12/5までに行えなかった（GPU時間の上限）") == "not done (30 GPU-hour cap)"
    assert S.lookup("12/5までに行えなかった（期限）") == "not done (deadline 2026-11-30)"


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_10_ratio_ticks_are_decimals_chosen_in_the_order_of_revision_1(ran, name):
    figs, _ = built(ran[name]["files"])
    r = OV.EPS_PT * T.DPI / 72.0
    for F in figs:
        F.fig.canvas.draw()
        rend = F.fig.canvas.get_renderer()
        for ax, ticks in F.ratio_axes:
            assert 1.0 in ticks and set(ticks) <= set(T.RATIO_TICKS)
            labs = [t for t in ax.get_yticklabels() if t.get_text() and t.get_visible()]
            if not ax.yaxis.get_tick_params()["labelleft"]:  # F3's other panels share the left panel's labels
                continue
            assert [t.get_text() for t in labs] == [f"{v:.3g}" for v in ticks]
            assert all(re.fullmatch(r"[0-9.]+", t.get_text()) for t in labs)  # decimals, not 2^n
            boxes = [t.get_window_extent(renderer=rend) for t in labs]
            assert not any(OV._overlap(a, b, r) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        plt.close(F.fig)
    if name != "extreme":
        for f in ("t12_fig_F1a", "t12_fig_F1b", "t12_fig_F3"):
            assert all(len(v["yticks"]) >= 3 for v in record(ran[name], f)["axes"].values() if v.get("yticks"))


def test_10_the_extreme_f1_ratio_row_keeps_0_25_and_1_without_overlaps(ran):
    for col, fig in (("WD", "t12_fig_F1a"), ("Hyperball", "t12_fig_F1b")):  # revision 3.4: F1 in two
        rec = record(ran["extreme"], fig)
        ticks = rec["axes"][f"F1 {col} ratio"]["yticks"]
        assert 0.25 in ticks and 1.0 in ticks
        assert ticks == [0.25, 0.5, 0.8, 1.0]  # (1) 1, (2) 0.25 then 1.1 (on 1's label), (3) 0.9 no, 0.8, 2/3 no, 0.5
        assert rec["overlaps"] == []


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_4_the_note_outside_the_frames_is_one_line(ran, name):
    figs, _ = built(ran[name]["files"])
    for F in figs:
        texts = [t.get_text() for t in F.fig.texts]
        lines = [t for t in texts if "Not drawn" in t]
        assert len(lines) == len(F.note_lines) == 1, F.name
        assert "\n" not in lines[0]
        assert not any(t.startswith(tuple(T.SYMBOLS)) for t in texts)  # no line of the symbols apart
        for s in {m["symbol"] for m in F.marks}:
            assert f"{s} {F.symbol_words(s)} (" in lines[0] or (f"{s} (" in lines[0] and lines[0].endswith(", see caption"))
        plt.close(F.fig)


def test_6_f1_names_its_axes_from_ratio_of_and_difference_of(ran):
    wd, hb = record(ran["normal"], "t12_fig_F1a")["axes"], record(ran["normal"], "t12_fig_F1b")["axes"]
    assert wd["F1 WD ratio"]["ylabel"] == "K*(Muon1) / K*(MuonW)"
    assert hb["F1 Hyperball ratio"]["ylabel"] == "K*(Muon2) / K*(MuonH)"
    assert wd["F1 WD diff"]["ylabel"] == "r(Muon1) − r(MuonW)"
    assert hb["F1 Hyperball diff"]["ylabel"] == "r(Muon2) − r(MuonH)"
    assert set(wd) == {"F1 WD ratio", "F1 WD diff"} and set(hb) == {"F1 Hyperball ratio", "F1 Hyperball diff"}
    for part in ("ratio", "diff"):  # revision 3.4: the two figures keep F1's one range per part
        assert wd[f"F1 WD {part}"]["y"] == hb[f"F1 Hyperball {part}"]["y"]
    res = json.loads(ran["normal"]["files"]["t12s33_result.json"])
    assert res["comparisons"]["WD"]["ratio_of"] == "muon1÷muonw"  # what 14-8 writes
    with pytest.raises(T.Stopped):
        T.compare_label("muon1/muonw", "ratio")


def test_6_f2_places_the_runs_by_their_slot_and_names_the_reruns(ran):
    for name, r in ran.items():
        pts = [x for x in record(r, "t12_fig_F2")["drawn"] if x["what"] == "point"]
        assert pts
        for x in pts:
            method = T.METHODS.index(next(k for k, v in T.NAME.items() if x["item"].startswith(v + " ")))
            assert x["x"] == pytest.approx(method + T.SLOT_OFFSET[x["slot"]])
    pts = [x for x in record(ran["missing"], "t12_fig_F2")["drawn"] if x["what"] == "point"]
    rerun = [x for x in pts if x["seed"] not in (1, 2, 3)]
    assert [(x["item"].split()[0], x["slot"]) for x in rerun] == [("Muon1", "S2")]  # seed 2 diverged, run again
    cap = (ran["missing"]["out"] / "t12_fig_F2_caption.tex").read_text()
    assert f"Muon1: Slot S2: seed {rerun[0]['seed']} (rerun)." in cap
    assert f"Muon1: Slot S2: seed {rerun[0]['seed']} (rerun)." in record(ran["missing"], "t12_fig_F2")["caption_notes"]
    runs = [x for x in pts if x["item"].startswith("Muon1 ") and x["slot"] == "S2"]
    assert len(runs) == 1  # one counted run per slot here, so no count line
    assert not any("counted runs" in n for n in record(ran["missing"], "t12_fig_F2")["caption_notes"])
    figs, _ = built(ran["missing"]["files"])
    heading = [t.get_text() for t in fig_named(figs, "t12_fig_F2").fig.texts if t.get_gid() == OV.HEADING][0]
    assert heading.endswith("(β = 0.95, 1× batch, three repeated runs)")  # revision 3 (sec. 16-3.3 F2)
    for F in figs:
        plt.close(F.fig)


def test_6_f3_moves_points_by_beta_draws_no_perfect_scaling_and_parts_adjacent_bands(ran):
    for name, r in ran.items():
        rec = record(r, "t12_fig_F3")
        for x in rec["drawn"]:
            if x["what"] != "point":
                continue
            beta = re.search(r"β (0\.[0-9]+)", x["item"])[1]
            b = {v: k for k, v in T.BETA_TEXT.items()}[beta]
            batch = next(bb for bb in T.BATCHES if T.batch_label(bb) in x["item"].split()[-1])
            assert x["x"] == pytest.approx(batch * T.OFFSET_F3[b])
    figs, _ = built(ran["normal"]["files"])
    F3 = fig_named(figs, "t12_fig_F3")
    for ax in F3.fig.axes:
        for line in ax.lines:
            assert "perfect scaling" not in line.get_label()
            if line.get_linestyle() == ":":
                assert line.get_label().endswith(("β 0.929", "β 0.929 ratio")) or line.get_label() == "1"
    bands = [x for x in record(ran["normal"], "t12_fig_F3")["drawn"] if x["what"] == "band" and "MuonH" in x["panel"]]
    assert sorted(x["tokens"] for x in bands) == [[524288, 1048576], [1048576, 2097152]]
    ax = next(ax for ax in F3.fig.axes if ax.get_ylabel() == "" and any("MuonH β" in ln.get_label() for ln in ax.lines))
    lo, hi = ax.get_xlim()
    per_pt = ax.bbox.width / math.log2(hi / lo) / (F3.fig.dpi / 72.0)
    left = next(x for x in bands if x["tokens"][1] == 1048576)["drawn_span"][1]
    right = next(x for x in bands if x["tokens"][0] == 1048576)["drawn_span"][0]
    assert math.log2(right / left) * per_pt == pytest.approx(2.0)  # the white gap is 2 pt
    for F in figs:
        plt.close(F.fig)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_6_no_tex_the_tool_writes_has_japanese(ran, name):
    out = ran[name]["out"]
    for p in out.glob("*.tex"):
        assert not S.JAPANESE.search(p.read_text()), p.name
    t8 = (out / "t12_table_T8.tex").read_text()
    assert "Original" not in t8.splitlines()[2]
    rec = json.loads((out / "t12_record_t12s33.json").read_text())
    if name == "missing":  # the kept text of the list of marks (category B: テストの印 (改定14))
        assert rec["tex_japanese_replaced"]["t12_table_T8.tex"] >= 1 and T.SEE_CSV.replace("(", "") in t8.replace(
            "(", "")
    for tab in ("t12_table_T5", "t12_table_T6"):
        assert (out / f"{tab}.csv").read_text().splitlines()[0] == "Item,Field,Value"


# ----------------------------------------------------------------------------- revision 1.1

def a_name(m, b):
    return f"{T.NAME[m]} β 0.95 {T.batch_label(b)}"


def point_centres(ax):
    """[(label, x, y)] in display px of the points of an axes (each point is a line of one marker)."""
    return [(ln.get_label(), *xy) for ln in ax.lines
            if ln.get_linestyle() in ("None", "none", "", " ") and ln.get_marker() not in (None, "None", "none", "")
            for xy in ln.get_transform().transform(ln.get_xydata())]


def test_18_a_joins_each_optimizer_and_breaks_at_a_point_not_drawn(ran):
    for name, r in ran.items():
        rec = record(r, "t12_fig_A")
        drawn = {x["item"] for x in rec["drawn"] if x["what"] == "point"}
        for m in T.METHODS:
            runs, cur = [], []
            for b in T.BATCHES:
                if a_name(m, b) in drawn:
                    cur.append(a_name(m, b))
                else:
                    runs.append(cur)
                    cur = []
            want = [x for x in runs + [cur] if len(x) >= 2]
            got = [x["points"] for x in rec["drawn"]
                   if x["what"] == "line" and x["item"] == f"{T.NAME[m]} joining line"]
            assert got == want, (name, m)
        assert not any("joining" in x["item"] for x in rec["not_drawn"])  # a break is not counted apart
    rec = record(ran["missing"], "t12_fig_A")
    assert "Muon1 β 0.95 ½×" in {x["item"] for x in rec["not_drawn"]}
    assert [x["points"] for x in rec["drawn"] if x["item"] == "Muon1 joining line"] == [
        ["Muon1 β 0.95 1×", "Muon1 β 0.95 2×", "Muon1 β 0.95 4×"]]  # ¼× stays a point alone
    figs, _ = built(ran["missing"]["files"])
    A = figs[0]
    ax = A.fig.axes[0]
    for m in T.METHODS:
        joins = [ln for ln in ax.lines if ln.get_label() == f"{T.NAME[m]} joining line"]
        assert joins
        for ln in joins:
            assert (ln.get_linestyle(), ln.get_linewidth(), ln.get_color(), ln.get_zorder()) == (
                T.DASH[m], 1.0, T.COLOR[m], 2)
            assert [round(x / T.OFFSET_A[m]) for x in ln.get_xdata()] == sorted(
                round(x / T.OFFSET_A[m]) for x in ln.get_xdata())  # in batch order, at the moved places
    (muon1,) = [ln for ln in ax.lines if ln.get_label() == "Muon1 joining line"]
    assert min(muon1.get_xdata()) == pytest.approx(T.X1 * T.OFFSET_A["muon1"])  # nothing across ½×
    handles = A.fig.legends[0].legend_handles + A.fig.legends[1].legend_handles  # revision 3: a row per pair
    assert [h.get_linewidth() for h in handles] == [1.0] * 4  # as the joining lines drawn
    pts = {x["item"]: x for x in rec["drawn"] if x["what"] == "point"}
    for m in T.METHODS:
        (ps,) = [ln for ln in ax.lines if ln.get_label() == f"{T.NAME[m]} perfect scaling"]
        p1 = pts[a_name(m, T.X1)]
        assert ps.get_linewidth() == 0.6 and ps.get_zorder() == 2
        assert all(x * y == pytest.approx(p1["x"] * p1["y"]) for x, y in ps.get_xydata())  # through the drawn 1x
    assert all(p.get_zorder() == 0 for p in ax.patches if p.get_alpha() == 0.15)
    assert {c.get_zorder() for c in ax.collections} == {3}  # the intervals
    assert {ln.get_zorder() for ln in ax.lines if ln.get_label() in pts} == {4}  # the points, white inside
    band = A.fig.legends[3]  # after the three rows on top (revision 3)
    assert [t.get_text().replace("\n", " ") for t in band.get_texts()] == [S.FIG_WORDS[T.BAND_NAME][0]]
    dots = A.fig.legends[4]  # revision 3 (sec. 16-3.2 A): the dotted lines' legend
    assert [t.get_text().replace("\n", " ") for t in dots.get_texts()] == [S.FIG_WORDS["[A's dotted lines]"][0]]
    assert (dots.legend_handles[0].get_linestyle(), dots.legend_handles[0].get_linewidth()) == (":", T.LW_PERFECT)
    (box,) = band.get_patches()
    assert box.get_facecolor() == matplotlib_rgba("white") and box.get_edgecolor() == matplotlib_rgba(T.GRAY)
    A.fig.canvas.draw()
    rend = A.fig.canvas.get_renderer()
    note = next(t for t in A.fig.texts if t.get_text().startswith("Not drawn"))
    xlab = ax.xaxis.label.get_window_extent(renderer=rend)
    leg, low = band.get_window_extent(renderer=rend), dots.get_window_extent(renderer=rend)
    assert xlab.y0 >= leg.y1 and low.y0 >= note.get_window_extent(renderer=rend).y1  # between them
    # revision 3: the figure grows by the legends' rows beyond revision 2.1's one each (its axes keep their height)
    grow = T.legend_height(T.top_legend(T.Words(), T.W_IN * 72 - 8)) - T.LH + T.legend_height(
        T.plan_legend(T.W_IN * 72 - 11, [(None, T.a_legend(T.Words()))])) - T.LH
    assert tuple(A.fig.get_size_inches()) == pytest.approx((6.5, 3.75 + grow / 72))  # revision 3.2: 6.5 in wide
    for F in figs:
        plt.close(F.fig)
    cap = (ran["missing"]["out"] / "t12_fig_A_caption.tex").read_text()
    # revision 3.1 (sec. 16-9 (3)): the band's colors stay, its first half and the K* sentence are left to the Terms
    assert T.latex(T.caption_note("band"), caption=True) in cap and T.caption_note("kstar") == ""
    assert T.latex("K*: fitted steps", caption=True) not in cap
    assert T.latex(dict((t, x) for t, x, *_ in S.TERMS)["K*"], caption=True) in cap  # revision 3.3's short phrase
    assert T.latex(T.caption_note("band"), caption=True) in (ran["missing"]["out"] / "t12_fig_F3_caption.tex").read_text()


def fig_named(figs, name):
    return next(F for F in figs if F.name == name)


def matplotlib_rgba(c):
    from matplotlib.colors import to_rgba
    return to_rgba(c)


def test_4_axis_names_and_the_gray_band_name_of_revision_1_1(ran):
    figs, _ = built(ran["normal"]["files"])
    A, F3 = fig_named(figs, "t12_fig_A"), fig_named(figs, "t12_fig_F3")
    ax = A.fig.axes[0]
    new_k = S.FIG_WORDS[T.YLABEL_K][0]  # revision 3 (an axis name longer than its frame on lines)
    assert (ax.get_ylabel().replace("\n", " "), ax.get_xlabel()) == (new_k, T.XLABEL_BATCH)
    f3 = F3.fig.axes
    assert f3[0].get_ylabel().replace("\n", " ") == new_k and {a.get_xlabel() for a in f3} == {T.XLABEL_BATCH}
    for f in ("t12_fig_F1a", "t12_fig_F1b"):
        assert [a.get_xlabel() for a in fig_named(figs, f).fig.axes] == [T.XLABEL_BATCH, "Pair (b, 2b)"]
    gray = [t for t in ax.texts if t.get_text() == "MuonW, Muon1, Muon2"]  # the band of mixed pairs
    assert len(gray) == 1 and gray[0].get_color() == T.GRAY_TEXT
    assert [p.get_facecolor()[:3] for p in ax.patches if p.get_alpha() == 0.15 and
            p.get_facecolor()[:3] == matplotlib_rgba(T.GRAY)[:3]]  # the fill stays GRAY
    for F in figs:
        plt.close(F.fig)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_19_each_symbol_is_nearest_its_own_point_in_every_figure(ran, name):
    figs, _ = built(ran[name]["files"])  # revision 2 (sec. 15-3): every figure, F1 and F4 too
    seen = set()
    for F in figs:
        F.fig.canvas.draw()
        rend = F.fig.canvas.get_renderer()
        for ax, t, members in F.symbol_places:
            b = t.get_window_extent(renderer=rend)
            cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            pts = point_centres(ax)
            own = min(math.hypot(cx - x, cy - y) for lab, x, y in pts if lab in members)
            assert all(own < math.hypot(cx - x, cy - y) for lab, x, y in pts if lab not in members), (
                F.name, t.get_text(), members)
            seen.add(F.name)
        plt.close(F.fig)
    assert {"t12_fig_A", "t12_fig_F3"} <= seen
    if name == "missing":
        assert {"t12_fig_F1a", "t12_fig_F1b", "t12_fig_F4"} & seen  # the extended figures have symbols to place


# ----------------------------------------------------------------------------- revision 2 (without torch)

def test_20_the_constants_kept_here_are_aggregates_by_ast():
    src = (REPO / T.AGG_SOURCE).read_text()
    got = T.agg_constants(src)
    assert T.agg_differences(src) == []
    assert {k: got[k] for k in T.AGG} == T.AGG
    loaded = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                             "import track3_cmp_t12_figures; "
                             "print(sorted(m for m in ('track3_cmp_q2_aggregate', 'torch') if m in sys.modules))",
                             str(REPO / "scripts")], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == "[]"  # aggregate is read, never imported (it needs torch)
    changed = src.replace('KAPPA = "kappa"', 'KAPPA = "kappa2"')
    assert T.agg_differences(changed) == ["KAPPA"]
    assert T.agg_differences(src.replace('INVALID, NULL, VALUE = "無効", "null", "値あり"',
                                         'INVALID, NULL, VALUE = "無効", "null", "値"')) == ["VALUE"]
    assert T.agg_differences("x = 1\n") == list(T.AGG)


def test_21_the_all_tests_skip_without_torch_and_these_do_not():
    body = (REPO / "tests" / "test_t12_figures_all.py").read_text().split('"""', 2)[2]
    assert 'pytest.importorskip("torch")' in body
    before = body.split('pytest.importorskip("torch")')[0]
    assert set(re.findall(r"^(?:import|from) (\S+)", before, re.M)) <= {
        "hashlib", "json", "math", "os", "re", "shutil", "subprocess", "sys", "pathlib", "pytest"}
    assert not re.search(r"^pytest\.importorskip", Path(__file__).read_text(), re.M)  # this file is never skipped


def test_22_the_mark_cells_are_read_as_sec_15_3_says():
    assert T.split_marks("") == [] and T.split_marks("a; b") == ["a", "b"]
    cell = json.dumps(dict(condition=dict(marks=["4×のLRがβから移した値"], points={
        "muon1_975_524288": dict(state="同定", marks=[]), "muon1_975_2097152": dict(state="未同定", marks=["印1"])}),
        base_condition=dict(marks=None, points=None),
        measured=dict(failed_mark=False, undefined_counted_as_1=0, mark="点推定が区間の外")), ensure_ascii=False)
    got = T.marks_of_14_8(cell, "x")
    assert got == ["4×のLRがβから移した値", "印1", "点推定が区間の外"]  # no state, no key, no bool or count
    assert T.marks_of_14_8("", "x") == []
    with pytest.raises(T.Stopped):
        T.marks_of_14_8("4×のLRがβから移した値", "x")  # not JSON
    assert T.symbols_of([T.CASE_C_MARK, T.FROM_BETA_4X, "x", "y"]) == {
        "†": [T.CASE_C_MARK], "‡": [T.FROM_BETA_4X], "¶": ["x", "y"]}


@pytest.mark.parametrize("lim,height,want", [
    ((2e4, 3e6), 150, [3e4, 1e5, 3e5, 1e6, 3e6]),  # (1) 10^k, (2) 3×10^k
    ((1.5e5, 4e5), 150, [2e5, 3e5]),  # one 3×10^k only: (3) 2×10^k and 5×10^k
    ((1.21e5, 1.79e5), 150, [1.3e5, 1.7e5]),  # none of those: (4) the ends to two digits, rounded inwards
    ((1e3, 1e9), 60, [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]),  # a 3×10^k whose label touches a 10^k's is left out
])
def test_23_the_ticks_of_a_tokens_axis(lim, height, want):
    with plt.rc_context(T.RC):
        F = T.Figure("x", 2.0, 200, S.Translator())
        ax = F.axes(40, 10, 100, height)
        got = T.token_axis(F, ax, "y", lim)
        assert got == pytest.approx(want)
        labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        assert labels == [T.token_label(v) for v in got]
        assert not [t for t in ax.get_yticklabels(minor=True) if t.get_text()]
        plt.close(F.fig)
    assert [T.token_label(v) for v in (500, 3e4, 1.3e5, 2e6, 2.5e7, 2e9, 1e10)] == [
        "500", "30K", "130K", "2M", "25M", "2×10$^{9}$", "1×10$^{10}$"]


FILL3 = {"rest": "abc", "tr": "発散", "g": "q2_muonh_975_s1", "b": "975", "b2": "929", "dir": "向きが合う",
         "dir2": "実測の向きが決まらない（区間がない）", "dir3": "向きが合う", "dir4": "実測の向きが決まらない（区間がない）",
         "mag": "2倍以内で合う", "mag2": "2倍を超えてずれる", "mag3": "2倍以内で合う", "mag4": "2倍を超えてずれる",
         "k": "1", "k2": "1"}
FILL3_EN = {"rest": "abc", "tr": "diverged", "g": "MuonH β 0.975 seed 1", "b": "0.975", "b2": "0.929",
            "dir": "direction agrees", "dir2": "measured direction undetermined (no CI)", "dir3": "direction agrees",
            "dir4": "measured direction undetermined (no CI)", "mag": "within 2×", "mag2": "off by more than 2×",
            "mag3": "within 2×", "mag4": "off by more than 2×", "k": "1", "k2": "1"}


def test_25_every_row_and_form_of_sec_3_3_is_translated():
    for ja, en in S.AGG_WORDS:
        assert S.lookup(ja) == en, ja
    for ja, en in S.AGG_TEMPLATES:
        text = ja
        for k, v in sorted(FILL3.items(), key=lambda kv: -len(kv[0])):
            text = text.replace("{" + k + "}", v)
        assert S.lookup(text) == en.format(**{k: FILL3_EN.get(k, "") for k in S.SLOTS}), ja
    # the row that replaces sec. 3's form with {rest}
    assert S.lookup("投入の記録にないjobがあった（そのjobの測りは使わない）") == (
        "a job not in the submission record (its measurements are not used)")
    assert S.lookup("投入の記録にないjobがあった（何か）") is None
    assert S.lookup("記録の鎖：使う測りのledgerがない") == "record chain: no ledger for the measurement used"
    assert S.lookup("記録の鎖：表にない鎖") is None  # {tr}: the whole is other if the inside is not covered


def test_25_rules_8_and_9():
    one = "出ない（q2_muonh_975_s1を使わない：12/5までに行えなかった（期限）：a job is waiting or running）"
    assert S.lookup(one) == ("not available (MuonH β 0.975 seed 1 not used: not done (deadline 2026-11-30): a job "
                             "is waiting or running)")
    two = ("出ない（q2_muon2_975_s1を使わない：選ばれていない：no run、q2_muon2_95_s1を使わない：記録の鎖："
           "測ったクラスタの中身の_final.jsonへの鎖が通らない（a、b））")
    assert S.lookup(two) == ("not available (Muon2 β 0.975 seed 1 not used: not selected: no run; Muon2 β 0.95 seed 1 "
                             "not used: record chain: measured cluster's selection record does not chain to "
                             "_final.json (a、b))")  # the 、 inside a reason does not cut
    assert S.lookup("出ない（q2_muonw_95_s1を使わない：表にない理由）") is None
    three = "、".join(f"q2_muonw_{b}_s1を使わない：選ばれていない" for b in ("95", "975", "929"))
    assert S.lookup(f"出ない（{three}）") is None  # one or two items only
    text = ("向き：β0.975 向きが合う、β0.929 実測の向きが決まらない（区間がない）（向きが合う 1、実測の向きが決まらない（区間がない） 1）。"
            "倍率：β0.975 2倍以内で合う、β0.929 2倍以内で合う（2倍以内で合う 2）")
    assert S.lookup(text) == ("direction: β 0.975 direction agrees, β 0.929 measured direction undetermined (no CI) "
                              "(direction agrees 1, measured direction undetermined (no CI) 1); factor: β 0.975 within "
                              "2×, β 0.929 within 2× (within 2× 2)")
    assert S.lookup("向き：β0.975 向きが合う、β0.929 向きが合う（向きが合う 3）") is None  # a count is 1 or 2


# ----------------------------------------------------------------------------- revision 2.1 (without torch)

def test_13_the_names_of_the_second_outputs_of_revision_2_1():
    assert [T.suffix_of("t12s33", n, None) for n in (None, 1)] == ["", "_r1"]
    assert [T.suffix_of("all", a, b) for a, b in ((None, None), (1, None), (None, 2), (1, 2), (3, 3))] == [
        "", "_s33r1", "_q2r2", "_s33r1_q2r2", "_s33r3_q2r3"]
    assert T.suffix_of("t12s33", None, 2) == ""  # t12s33 does not use --q2-run


def test_26_marks_14_8_of_revision_2_1():
    two = json.dumps(dict(condition=["4×のLRがβから移した値", "印A"], points={
        "muon1_975_524288": dict(state="同定", marks=[])}, b_hat=dict(failed_mark=True, undefined_counted_as_1=3,
                                                                     mark="点推定が区間の外")), ensure_ascii=False)
    assert T.marks_of_14_8(two, "x") == ["4×のLRがβから移した値", "印A", "failed_mark: true",
                                          "undefined_counted_as_1: 3", "点推定が区間の外"]  # (a), (b), (c)
    three = json.dumps(dict(condition=dict(marks=["印B"], points={"p": dict(state="未同定", marks=["印C"])}),
                            measured=dict(failed_mark=False, undefined_counted_as_1=0)), ensure_ascii=False)
    assert T.marks_of_14_8(three, "x") == ["印B", "印C"]  # comparison 3's condition by the four keys; false and 0
    assert T.marks_of_14_8(json.dumps(dict(measured=dict(undefined_counted_as_1=1))), "x") == [
        "undefined_counted_as_1: 1"]
    tr = S.Translator()
    assert T.mark_en(tr, "failed_mark: true") == "bootstrap failures above the limit (failed_mark)"
    assert T.mark_en(tr, "undefined_counted_as_1: 3") == "undefined draws counted as 1: 3"
    assert T.mark_en(tr, "failed_mark: True") == "failed_mark: True"  # 14-8's own form (part t12s33) is kept
    assert T.symbols_of(T.marks_of_14_8(two, "x")) == {"‡": ["4×のLRがβから移した値"], "¶": [
        "印A", "failed_mark: true", "undefined_counted_as_1: 3", "点推定が区間の外"]}
    assert tr.unmapped_list() == []


def note_figure(two=frozenset(), edge=None):
    F = T.Figure("x", 8.0, 120, S.Translator())
    F.two = two
    F.miss("p", "a", "出ない")
    for i in range(3):
        F.mark("p", f"i{i}", "†", [T.CASE_C_MARK])
    F.mark("p", "j", "¶", ["何か"])
    F.mark("p", "k", "‡", [T.FROM_BETA_4X], in_figure=False)  # not on a point: not counted in the note
    return F


def test_27_the_steps_of_the_note_line():
    bold = S.FIG_WORDS["Bold: main test (MuonH)"][0]  # revision 3's D note, a prefix as any
    prefix = bold + ", § applies. "
    got = []
    with plt.rc_context(T.RC):
        for edge in (555, 350, 320, 268):  # pt; the four steps need about 547, 345, 314 and 261 (revision 3)
            F = note_figure()
            F.note_line(4, 60, prefix, panel="p", edge=edge)
            got.append(F.note_lines[-1]["text"])
            assert not F.wants_two
            plt.close(F.fig)
        F = note_figure()
        F.note_line(4, 60, prefix, panel="p", edge=200)
        assert F.wants_two == {"note"} and F.note_lines[-1]["lines"] == 1
        plt.close(F.fig)
        F = note_figure(two=frozenset({"note"}))
        F.note_line(4, 60, prefix, panel="p", edge=200)
        two = [t.get_text() for t in F.fig.texts]
        assert F.note_lines[-1]["lines"] == 2 and two == [bold + ", § applies.", "Not drawn: 1 (see caption)"]
        assert OV.find_overlaps(F.fig) == []
        plt.close(F.fig)
    head = "Bold: MuonH, the pre-registered main test, § applies. Not drawn: 1 (see caption)"
    assert got == [head + " · † learning-rate search widened on a second cluster (3) · ¶ other marks, see Table T8 (1)",
                   head + " · † (3) · ¶ (1), see caption", head + " · †¶ see caption", head]  # (1)-(4); ‡ is off


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_30_no_combining_mark_is_left_in_the_figures_text(ran, name):
    figs, _ = built(ran[name]["files"])
    for F in figs:
        texts = [t.get_text() for t, _ in OV.texts_of(F.fig)]
        assert not [t for t in texts if "̂" in t or "𝔅" in t], F.name
        plt.close(F.fig)
    assert T.math_text("B̂ (tokens) and σ̂, 𝔅") == "$\\hat{B}$ (tokens) and $\\hat{\\sigma}$, $\\mathfrak{B}$"
    assert T.XLABEL_BHAT.startswith("$\\hat{B}$: two-point conversion")  # revision 3


# ----------------------------------------------------------------------------- revision 3 and 3.1 (sec. 16)

# Sec. 16-1: the words left on a figure are errors; in a caption muonh_up and s1_d0 stay in the Terms' code names,
# Anvil in the one-liner of †, 3-1 as "stage 3-1"
FORBIDDEN = (r"\bWD\b", r"\bLR\b", r"val loss", r"\bCI\b", r"\bCBS\b", r"\bGNS\b", r"muonh_up", r"s1_d0", r"case C",
             r"Anvil", r"slots", r"level mean", r"LR mult", r"todo12\.md", r"\bG0\b", r"3-1", r"3-2")
ALLOWED_IN_CAPTION = ("(code name muonh_up)", "(code name s1_d0)", "(stage 3-1)")
# Sec. 16-5: the disclosures a caption keeps, in the words revision 3 gives them, by figure (revision 3.4: F1a, F1b)
F1_DISCLOSURES = ("Effective learning rate not matched; band is an assumption, not a measurement. No "
                  "multiple-comparison correction.", "Multiple comparisons: the chance shown is a pre-registered "
                  "estimate.")
DISCLOSURES = {
    "A": ("Across-pair differences are not tested; Weight decay and Hyperball comparisons: Figs. F1a and F1b.",
          "Dotted lines: perfect scaling through each optimizer's K* at 1×.",
          "Band color is the pair color, gray when the pairs are mixed."),
    "F1a": F1_DISCLOSURES,
    "F1b": F1_DISCLOSURES,
    "F2": (),
    "F3": ("Effects of β include the learning rate chosen for each β (same learning rate as β 0.95 only: MuonW, "
           "Muon1/2 β 0.929).", "Band color is the pair color, gray when the pairs are mixed."),
    "F4": ("Effects of β include the learning rate chosen for each β (same learning rate as β 0.95 only: MuonW, "
           "Muon1/2 β 0.929).", "Values from the main analysis (σ = 0.0013)."),
}
# Sec. 16-12 (1) with 16-9 (8): each Term, the names and signs that put it in, whether without case, its figures
TERM_KEYS = {"K*": (("K*",), False, None), "r(b)": (("r(b)",), False, None),
             "Measured critical batch size": (("measured critical batch size",), True, ("t12_fig_F3", "t12_fig_F4")),
             "Noise scale": (("noise scale",), True, None), "𝔅_MuonH as implemented": (("𝔅_MuonH",), False, None),
             "Spectral noise scale": (("spectral noise scale",), True, None), "κ": (("κ",), False, None),
             "Average over checkpoints": (("average over checkpoints",), True, None), "B̂": (("B̂",), False, None),
             "Ratio to β = 0.95": (("Ratio to β = 0.95",), False, None)}
SPEC = REPO / "specs" / "exp03" / "14-9_t12_figures.md"


def spec_table(head, cols=2):
    """The rows of the first Markdown table after the line that starts with head in the spec (backticks left out)."""
    lines = SPEC.read_text().split("\n")
    i = next(i for i, x in enumerate(lines) if x.strip().startswith(head))
    rows = []
    for x in lines[i + 1:]:
        x = x.strip()
        if not x.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip().replace("`", "") for c in x.strip("|").split("|")]
        if len(cells) == cols and not set(cells[0]) <= set("-") and cells[0] not in ("用語", "用語（名前か記号）"):
            rows.append(cells)
    return rows


def words_left(text):
    return [w for w in FORBIDDEN if re.search(w, text)]


def caption_words_left(cap):
    """Sec. 16-1 in a caption (.tex): the words left outside the allowed forms."""
    t = cap.replace("\\_", "_")
    for allowed in ALLOWED_IN_CAPTION + (T.latex(S.SYMBOL_LINES["†"].rstrip("."), caption=True).replace("\\_", "_"),):
        t = t.replace(allowed, "")
    return words_left(t)


def face_texts(F):
    return [T.plain(t.get_text()) for t, _ in OV.texts_of(F.fig)]


def check_face_and_caption(F, cap):
    left = [(s, words_left(s)) for s in face_texts(F) if words_left(s)]
    assert not left, (F.name, left)
    assert not caption_words_left(cap), (F.name, caption_words_left(cap))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_31_no_listed_word_is_left_on_the_figures_or_in_the_captions(ran, name):
    figs, _ = built(ran[name]["files"])
    for F in figs:
        check_face_and_caption(F, (ran[name]["out"] / f"{F.name}_caption.tex").read_text())
        plt.close(F.fig)
    assert words_left("Steps to val loss 3.28, K* (LR, CI)") == [r"\bLR\b", r"val loss", r"\bCI\b"]  # the check works
    assert caption_words_left("(code name muonh\\_up) (stage 3-1)") == [] and caption_words_left("3-1 s1\\_d0")


def test_32_the_translation_tables_are_revision_2_1s():
    blob = json.dumps([S.ROWS, S.WORDS, S.TEMPLATES, S.AGG_WORDS, S.AGG_TEMPLATES], ensure_ascii=False).encode()
    assert hashlib.sha256(blob).hexdigest() == "f4e2a1b54360f679ce94feea0f22556ec3bfffc09a2324232e1c7f03a2bff37a"
    assert S.lookup("区別できるが格子の偏りの範囲") == "distinguishable, within LR-grid band"  # FIG_WORDS is apart
    assert S.lookup("誤差の範囲で決まらない") == "undetermined within error (a CI crosses 0.6)"


def legend_labels(F):
    return [t.get_text().replace("\n", " ") for leg in F.fig.legends for t in leg.get_texts()]


def check_figure_words(F, rec):
    """Test 34: the record's figure_words; no old string of an entry used is left on the figure."""
    fw = rec["figure_words"]
    assert {"table", "word_steps", "compare", "terms"} <= set(fw) and fw["table"]
    face, legend = face_texts(F), [T.plain(x) for x in legend_labels(F)]
    for e in fw["table"]:
        old = e["old"]
        assert e["form"] in ("full", "short") and S.FIG_WORDS[old][1 if e["form"] == "short" else 0] == e["new"]
        if old.startswith("[") or old in ("Effect: ", "Main: ") or "…" in old:
            continue  # a legend new in revision 3, a prefix the new words begin with, a caption sentence
        if len(old) <= 5:  # an optimizer's name or 0.5, 0.6: as a legend's label only
            assert old not in legend, (F.name, old)
            continue
        def rx(t):  # a FIG_WORDS string with its put-in values as any short text
            return ".{1,40}?".join(re.escape(x) for x in re.split(r"\{[^}]*\}", t))
        new = S.FIG_WORDS[old][1 if e["form"] == "short" else 0]
        left = [s for s in face if re.search(rx(old), re.sub(rx(new), "", s))]  # outside the new words
        assert not left, (F.name, old, left)
    for x in fw["word_steps"]:
        assert x["count"] >= 1 and (x["rule"], x["old"], x["new"]) in [w[:3] for w in S.WORD_STEPS]


def test_34_the_figure_words_are_recorded_and_the_old_words_are_gone(ran):
    for name, r in ran.items():
        figs, _ = built(r["files"])
        for F in figs:
            check_figure_words(F, record(r, F.name))
            plt.close(F.fig)
    rec = record(ran["normal"], "t12_fig_A")
    short = {e["old"]: e["new"] for e in rec["figure_words"]["table"] if e["form"] == "short"}
    assert short == {}  # revision 3.2: at 6.5 in the learning rate's row fits in its full words
    figs, _ = built(ran["normal"]["files"])
    assert {"searched at this batch size", "interpolated between searched batch sizes", "carried over from β = 0.95",
            "Learning rate:"} <= set(legend_labels(figs[0]) + [t.get_text() for t in figs[0].fig.texts])
    for F in figs:
        plt.close(F.fig)


def caption_of(r, fig):
    """(the caption's parts as revision 3 writes them, the figure's face texts, the .tex)."""
    figs, _ = built(r["files"])
    F = next(x for x in figs if x.name == fig)
    face = face_texts(F)
    head = git(r["repo"], "rev-parse", "HEAD").stdout.strip()
    parts = T.caption_parts(F, head, face)
    for x in figs:
        plt.close(x.fig)
    return parts, face, (r["out"] / f"{fig}_caption.tex").read_text()


def check_caption_text(fig, parts, face, cap, first, disclosures, always=(), fixed=None):
    """Tests 35 and 40 on a caption: (i) first; then "Terms:" with the short phrases of the Terms on the figure (or
    the caption outside the Terms) and "Full definitions: Table T9.", or without a Term only "Full definitions of
    terms: Table T9." (revision 3.4); then the disclosures of sec. 16-5 (by the strings decided); no one-liner of
    sec. 16-4 (they are in T9); no Japanese. fixed: (Terms, {Term: phrase}) of a figure whose Terms are a fixed
    list with phrases of its own (D, revisions 4 and 4.2, sec. 16-14 (10), 16-16 (4))."""
    compare, terms, notes, rest_parts = parts
    head = T.latex(first, caption=True)
    assert compare == first and cap.startswith(head + " "), fig
    phrase = {t: x for t, x, *_ in S.TERMS}
    if fixed:
        assert terms == list(fixed[0]), fig
        phrase.update(fixed[1])
    terms_part = ("Terms: " + " ".join(phrase[t] for t in terms) + " " + S.TERMS_END) if terms else S.TERMS_NONE
    want = T.latex(terms_part, caption=True)
    assert cap[len(head) + 1:].startswith(want + " "), (fig, cap[len(head) + 1:][:200])  # (ii) right after (i)
    rest = cap[len(head) + 1 + len(want):]
    for s in disclosures + ("Not drawn", "Inputs: outputs at commit "):
        assert T.latex(s, caption=True) in rest, (fig, s)
    seen = "\n".join(face + [compare] + notes + rest_parts[:-1])
    for t, (keys, nocase, only) in TERM_KEYS.items():
        if fixed:
            break
        on = (only is None or fig in only) and any((k.lower() in seen.lower()) if nocase else (k in seen) for k in keys)
        assert (t in terms) == (on or t in always), (fig, t)
    for _, line in S.LONG_TERMS:
        assert T.latex(line, caption=True) not in cap, (fig, line[:40])
    assert "Terms:" not in rest and not S.JAPANESE.search(cap) and cap.isascii()


def check_caption(r, fig, key, disclosures):
    (compare, terms, notes, parts), face, cap = caption_of(r, fig)
    first = T.COMPARE[key] if key in T.COMPARE else T.CAPTION_NOTE[key].format(sigma=0.0013)
    check_caption_text(fig, (compare, terms, notes, parts), face, cap, first, disclosures)
    return terms, cap


def test_35_the_captions_have_three_parts_and_the_terms_on_the_figure(ran):
    assert {t: (keys, nocase, only) for t, _, keys, nocase, only in S.TERMS} == TERM_KEYS
    for name, r in ran.items():
        for fig in FIGS:
            check_caption(r, fig, fig.replace("t12_fig_", ""), DISCLOSURES[fig.replace("t12_fig_", "")])
    terms, cap = check_caption(ran["normal"], "t12_fig_A", "A", DISCLOSURES["A"])
    assert terms == ["K*"]  # no optimizer's name nor the learning rate (revision 3.3); A's legend says the band
    assert "\\dag{} learning-rate search widened on a second cluster (6; list in Table T8)." in cap
    terms, cap = check_caption(ran["normal"], "t12_fig_F2", "F2", ())
    assert terms == [] and S.TERMS_NONE in cap and "Terms:" not in cap  # revision 3.4 (sec. 16-13 (4))


def test_40_the_terms_are_the_short_phrases_and_t9_has_the_definitions():
    """Sec. 16-12 (1), (7) 40: the short phrases are the spec's; a caption's Terms are checked in test 35 (and the
    part all's) with check_caption_text, which also finds no one-liner of sec. 16-4 in it."""
    rows = spec_table("| 用語（名前か記号） | 短い句 |")
    assert [x for _, x, *_ in S.TERMS] == [phrase for _, phrase in rows]
    assert len(rows) == 10 and S.TERMS_END == "Full definitions: Table T9."
    assert S.TERMS_NONE == "Full definitions of terms: Table T9."


def test_41_table_t9_holds_the_fifteen_one_liners(ran):
    rows = spec_table("| 用語 | 一言 |")
    assert len(rows) == 15
    assert [list(x) for x in S.LONG_TERMS] == rows  # sec. 16-4 as it is (its backticks are Markdown)
    for name, r in ran.items():
        got = list(csv.reader(io.StringIO((r["out"] / "t12_table_T9.csv").read_text())))
        assert got[0] == ["Term", "Definition"] and got[1:16] == rows and got[16] == list(S.T9_LAST)
        assert len(got) == 17
        tex = (r["out"] / "t12_table_T9.tex").read_text()
        assert tex.isascii() and not S.JAPANESE.search(tex)
    assert "muonh_up" in S.T9_LAST[1] and "s1_d0" in S.T9_LAST[1] and "j<n>: checkpoint n" in S.T9_LAST[1]


def check_marks_and_not_drawn(rec, cap):
    """Test 42 on a figure: each symbol as "<sym> <words> (<n>; list in Table T8)." with no list of its items; the
    not-drawn items listed up to three, from four their count and Table T8."""
    base = re.match(r"t12_fig_[A-Za-z0-9]+", rec["figure"])[0]
    once = base == "t12_fig_D"  # revision 4 (sec. 16-14 (10)): a point drawn in two of D's panels counted once
    by = {}
    for m in rec["marks"]:
        if m["symbol"] in T.SYMBOLS:
            by.setdefault(m["symbol"], []).append(m["item"])
    by = {k: len(set(v)) if once else len(v) for k, v in by.items()}
    words = {"†": S.FIG_WORDS["† extended on Anvil (case C)"][0][2:], "‡": S.FIG_WORDS["‡ 4× LR taken from another β"][0][2:],
             "¶": T.SYMBOL_TEXT["¶"]}
    tex = {"†": "\\dag{}", "‡": "\\ddag{}", "¶": "\\P{}"}
    # F7 (2026-12-01); D says where its symbols are in a sentence of its own (test 42 of the part all)
    drawn = ", " + S.FIG_WORDS[T.MARKS_DRAWN[base]][0] if base in T.MARKS_DRAWN else ""
    for sym in T.SYMBOLS:
        want = T.latex(f"{sym} {words[sym]} ({by[sym]}{drawn}; list in Table T8).", caption=True) if sym in by else None
        assert (want in cap) if want else (tex[sym] + " " not in cap), (rec["figure"], sym)
    nd = rec["not_drawn"]
    if once:
        nd = [x for i, x in enumerate(nd) if x["item"] not in [y["item"] for y in nd[:i]]]
    n = sum(x.get("points", 1) for x in nd)
    if not nd:
        assert "Not drawn: none." in cap
    elif len(nd) <= 3:
        assert f"Not drawn ({n}): " in cap and "list with reasons in Table T8" not in cap
    else:
        assert f"Not drawn: {n} (list with reasons in Table T8)." in cap and f"Not drawn ({n}):" not in cap
    return len(nd)


def test_42_the_lists_of_marks_and_of_what_is_not_drawn(ran):
    seen = set()
    for name, r in ran.items():
        for f in FIGS:
            k = check_marks_and_not_drawn(record(r, f), (r["out"] / f"{f}_caption.tex").read_text())
            seen.add("none" if k == 0 else "listed" if k <= 3 else "T8")
    assert seen == {"none", "listed", "T8"}  # each form is met in these scenarios


def test_39_no_f1_but_f1a_and_f1b(ran):
    for name, r in ran.items():
        stems = {p.name.split(".")[0] for p in r["out"].iterdir()}
        assert "t12_fig_F1" not in stems and {"t12_fig_F1a", "t12_fig_F1b"} <= stems
    assert [f.__name__ for f in T.FIGURES_T12S33] == ["fig_A", "fig_F1a", "fig_F1b", "fig_F2", "fig_F3", "fig_F4"]


def test_36_the_top_legend_has_three_rows_at_most(ran):
    for name, r in ran.items():
        assert record(r, "t12_fig_A")["layout"]["top_legend_rows"] <= 3
    figs, _ = built(ran["normal"]["files"])
    A = figs[0]
    assert [len(leg.get_texts()) for leg in A.fig.legends[:3]] == [2, 2, 3]  # the two pairs, the learning rate
    assert min(t.get_fontsize() for t, _ in OV.texts_of(A.fig)) >= 8 and OV.find_overlaps(A.fig) == []
    for F in figs:
        plt.close(F.fig)


def test_37_before_dir_is_recorded_only_when_given(ran, tmp_path, monkeypatch, capsys):
    before = tmp_path / "before"
    before.mkdir()
    (before / "a.json").write_bytes(b"{}\n")
    (before / "b.pdf").write_bytes(b"%PDF")
    lines, code = T.run("t12s33", tmp_path / "out", repo=ran["normal"]["repo"], before_dir=before)
    rec = json.loads((tmp_path / "out" / "t12_record_t12s33.json").read_text())
    assert code == 0 and rec["before_rev3"] == dict(folder=str(before), files=2, sha256={
        "a.json": hashlib.sha256(b"{}\n").hexdigest(), "b.pdf": hashlib.sha256(b"%PDF").hexdigest()})
    assert "before_rev3" not in json.loads((ran["normal"]["out"] / "t12_record_t12s33.json").read_text())
    monkeypatch.setattr(T, "REPO", ran["normal"]["repo"])
    assert T.main(["t12s33", "--out-dir", str(tmp_path / "o2"), "--before-dir", str(tmp_path / "none")]) == 2
    assert refused_line(capsys) == "before-dir not a folder"


def test_38_every_figure_is_6_5_in_wide_with_its_page_fit(ran):
    """Sec. 16-11 (2), (4) on the part t12s33: the width, and page_fit as the tool computes it from the height and the
    caption (whether each fits is tested on the four sets of the part all)."""
    for name, r in ran.items():
        for f in FIGS:
            pf = record(r, f)["page_fit"]
            again = T.page_fit(pf["figure_height_in"], (r["out"] / f"{f}_caption.tex").read_text())  # rounded height
            assert {k: v for k, v in pf.items() if k != "total_in"} == {k: v for k, v in again.items() if k != "total_in"}
            assert pf["total_in"] == pytest.approx(again["total_in"], abs=1e-3)
            png = (r["out"] / f"{f}.png").read_bytes()
            w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
            assert w / T.DPI == pytest.approx(6.5, abs=0.01) and h / T.DPI == pytest.approx(pf["figure_height_in"],
                                                                                            abs=0.01)
    assert T.page_fit(4.0, "a" * 95 + "\n") == dict(figure_height_in=4.0, caption_chars=95,
                                                    caption_height_in=round(12 / 72, 4),
                                                    total_in=round(4.0 + 12 / 72 + 0.3, 4), fits=True)
    assert T.page_fit(1.0, "$\\beta$ \\# {x}") == dict(figure_height_in=1.0, caption_chars=4,
                                                       caption_height_in=round(12 / 72, 4),
                                                       total_in=round(1.0 + 12 / 72 + 0.3, 4), fits=True)
    assert T.page_fit(8.6, "a" * 96)["fits"] is False  # two lines: 8.6 + 1/3 + 0.3 > 9
