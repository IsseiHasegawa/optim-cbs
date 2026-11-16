"""todo/todo12.md "段階3-2・3-3", "`select`の後の照合": scripts/track3_cmp_s33_lr_match.py on select outputs whose lr
table is made by the frozen track3_cmp_s31.lr_table (the code that writes the real one, through
track3_cmp_s31_anvil.select), so the keys read here are the real output's. CPU only, no network, no clock."""
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cmp_s31 as S  # noqa: E402
import track3_cmp_s31_anvil as A  # noqa: E402
import track3_cmp_s33_lr_match as M  # noqa: E402

SCRIPT = REPO / "scripts" / "track3_cmp_s33_lr_match.py"
R2 = math.sqrt(2.0)
# The section's table of m, written again by hand (a second transcription of the approved text)
WANT = {
    ("muonw", "95"): (1, 1, 1, 1, 1),
    ("muonw", "975"): (1, 1, 1, 1, 1),
    ("muonw", "929"): (1, 1, 1, 1, 1),
    ("muon1", "95"): (1, 1, 1, 1, 1),
    ("muon1", "975"): (1 / R2, 1 / R2, 1 / R2, 1 / R2, 1 / R2),
    ("muon1", "929"): (1, 1, 1, 1, 1),
    ("muonh", "95"): (1, 1, 1, 2 ** -0.25, 1 / R2),
    ("muonh", "975"): (1 / R2, 1 / R2, 1 / R2, 1 / R2, 1 / R2),
    ("muonh", "929"): (R2, R2, R2, 2 ** 0.25, 1),
    ("muon2", "95"): (2, 2, 2, R2, 1),
    ("muon2", "975"): (1, 1, 1, 1 / R2, 0.5),
    ("muon2", "929"): (2, 2, 2, R2, 1),
}
B = M.BATCHES
ALL = set(B)
# The section's column 案Cの注記が付くバッチ
CASE_C_BATCHES = {
    ("muon1", "975"): ALL, ("muonh", "95"): {1048576, 2097152}, ("muonh", "975"): ALL,
    ("muonh", "929"): ALL - {2097152}, ("muon2", "95"): ALL - {2097152}, ("muon2", "975"): ALL - {524288},
    ("muon2", "929"): ALL,
}
MARKERS = ("3.24681", "3.22468", "3.21357", "3.31313")  # loss values placed outside lr_table; never shown


def marks_of_the_record():
    """The 24 marks of 3-1 as recorded (the section's 前提): all inside, the 16 conditions of Bridges-2 at the centre,
    the 8 of case C at their re-measured edge point A (the point Bridges-2 chose, track3_cmp_s31_anvil.EXPECTED)."""
    edge = {c: p for c, p, _ in A.EXPECTED}
    return {c: dict(mark="inside", m=float(S.mults(c.method)[edge.get(c, "c")]), selected=edge.get(c, "c"), reason=None)
            for c in S.CONDITIONS}


def output(marks=None, stopped=None, partial=False):
    """A select output shaped as track3_cmp_s31_anvil.select writes it, with loss values outside lr_table."""
    ev = types.SimpleNamespace(marks=marks or marks_of_the_record(), pairs=("w", "h"), stopped=stopped or {})
    entries, withheld = S.lr_table(ev, set())
    for e in entries:  # what select adds (spec 14-5 sec. 7-9)
        e["case_c"] = bool({c.name for c in A.CASE_C} & set(e["sources"]))
        e["needs_cluster_check"] = False
    return dict(
        spec="14-5 sec. 7-9", complete=not partial,
        conditions=[dict(condition="x", A=dict(value=MARKERS[1]), O=dict(value=MARKERS[2]),
                         downstream_loss=dict(value=MARKERS[0]), cluster_diff=dict(d="-0.001"))],
        four=[dict(name="x", anvil=MARKERS[3], diff="0.0001")], summary=dict(d_mean=0.0001),
        lr_table=dict(partial=partial, entries=entries, withheld=withheld), e4=dict(checks=[dict(value=MARKERS[0])]))


def run(tmp_path, data, capsys, todo=None):
    p = tmp_path / "select.json"
    p.write_text(json.dumps(data, indent=1))
    rc = M.main([str(p)] + (["--todo", str(todo)] if todo else []))
    out = capsys.readouterr()
    assert not any(v in out.out + out.err for v in MARKERS)
    return rc, out.out, out.err


def test_the_table_and_centres_read_from_todo12_md():
    table, centres = M.read_table(M.TODO.read_text(encoding="utf-8"))
    assert set(table) == set(WANT)
    for key, ms in WANT.items():
        assert all(math.isclose(table[key][b][1], m, rel_tol=1e-12) for b, m in zip(B, ms)), key
    for method in M.METHODS.values():  # the section's centres are the frozen code's
        assert centres[method] == {b: S.center(method, b) for b in B}


def test_the_record_gives_the_sections_table_through_the_frozen_rules():
    """The section's 【計算】: the frozen transfer rules (track3_cmp_s31.multiplier) on the recorded marks give its m,
    its sources of lr (tested, interpolated, from beta) and its column of case C, and its sentence on which conditions
    keep the base beta's lr at every batch."""
    entries, withheld = S.lr_table(types.SimpleNamespace(marks=marks_of_the_record(), pairs=("w", "h"), stopped={}),
                                   set())
    assert withheld == [] and len(entries) == 60
    case_c = {c.name for c in A.CASE_C}
    for e in entries:
        key, b = (e["method"], e["beta"]), e["batch"]
        assert math.isclose(float(e["m"]), WANT[key][B.index(b)], rel_tol=1e-12), (key, b)
        assert math.isclose(e["lr"], S.center(*key[:1], b) * WANT[key][B.index(b)], rel_tol=1e-12)
        if key[1] == "95":
            how = "tested" if b in (131072, 524288, 2097152) else "interpolated"
        elif key[0] in ("muonw", "muonh"):
            how = "tested" if b in (524288, 2097152) else "interpolated" if b == 1048576 else "from_beta"
        else:
            how = "tested" if b == 524288 else "from_beta"
        assert e["how"] == how, (key, b)
        assert bool(case_c & set(e["sources"])) == (b in CASE_C_BATCHES.get(key, set())), (key, b)
        assert e["marks"] == []  # every mark inside
    same = sorted(k for k in WANT if k[1] != "95" and WANT[k] == WANT[(k[0], "95")])
    assert same == [("muon1", "929"), ("muon2", "929"), ("muonw", "929"), ("muonw", "975")]


def test_a_matching_output_prints_only_the_word(tmp_path, capsys):
    assert run(tmp_path, output(), capsys) == (0, "一致\n", "")


def test_the_command_line(tmp_path):
    p = tmp_path / "select.json"
    p.write_text(json.dumps(output()))
    res = subprocess.run([sys.executable, str(SCRIPT), str(p)], capture_output=True, text=True, cwd=tmp_path)
    assert (res.returncode, res.stdout, res.stderr) == (0, "一致\n", "")


def test_only_the_lr_table_is_read(tmp_path, monkeypatch, capsys):
    read = set()

    class Seen(dict):
        def __getitem__(self, k):
            read.add(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            read.add(k)
            return super().get(k, default)

        def __contains__(self, k):
            read.add(k)
            return super().__contains__(k)

        def __iter__(self):
            read.update(super().keys())
            return super().__iter__()

    real = json.load
    monkeypatch.setattr(M.json, "load", lambda f: real(f, object_hook=Seen))
    assert run(tmp_path, output(), capsys)[0] == 0
    assert read == {"lr_table", "partial", "entries", "withheld", "method", "beta", "batch", "m", "lr"}


def test_a_different_m_prints_the_points_and_both_m(tmp_path, capsys):
    marks = marks_of_the_record()
    marks[S.Cond("muonh", 2097152, "975")].update(m=1.0, selected="c")  # changes 4x (tested) and 2x (interpolated)
    rc, out, err = run(tmp_path, output(marks), capsys)
    assert (rc, err) == (1, "")
    assert out.splitlines() == [
        "食い違い muonh β0.975 1048576（2×）：表のm 1/√2、selectのm 0.8408964152537146",
        "食い違い muonh β0.975 2097152（4×）：表のm 1/√2、selectのm 1.0",
    ]


def test_a_corrected_table_in_todo12_md_is_used_as_it_is(tmp_path, capsys):
    """Case 1 of the section (the table was miscalculated): the corrected todo12.md is checked without code changes."""
    marks = marks_of_the_record()
    marks[S.Cond("muonh", 2097152, "975")].update(m=1.0, selected="c")
    text = M.TODO.read_text(encoding="utf-8")
    old = "| MuonH β0.975 | 1/√2 | 1/√2 | 1/√2 | 1/√2 | 1/√2 |"
    assert text.count(old) == 1
    todo = tmp_path / "todo12.md"
    todo.write_text(text.replace(old, "| MuonH β0.975 | 1/√2 | 1/√2 | 1/√2 | 2^(−1/4) | 1 |"), encoding="utf-8")
    assert run(tmp_path, output(marks), capsys, todo) == (0, "一致\n", "")


def test_a_different_lr_with_the_same_m(tmp_path, capsys):
    data = output()
    e = next(x for x in data["lr_table"]["entries"] if (x["method"], x["beta"], x["batch"]) == ("muon2", "95", 131072))
    e["lr"] *= 1.001
    assert run(tmp_path, data, capsys) == (1, "食い違い muon2 β0.95 131072（1/4×）：表のm 2、selectのm 2.0（LRが違う）\n", "")


def test_a_stopped_pair_is_30_points_without_m(tmp_path, capsys):
    rc, out, _ = run(tmp_path, output(stopped={"h": ["x"]}), capsys)
    lines = out.splitlines()
    assert rc == 1 and len(lines) == 30 and all(x.endswith("selectのm なし") for x in lines)
    assert {x.split()[1] for x in lines} == {"muonh", "muon2"}


def test_an_undecided_m_is_a_difference(tmp_path, capsys):
    data = output()
    e = next(x for x in data["lr_table"]["entries"] if (x["method"], x["beta"], x["batch"]) == ("muonw", "929", 2097152))
    e.update(m=None, lr=None)
    assert run(tmp_path, data, capsys) == (1, "食い違い muonw β0.929 2097152（4×）：表のm 1、selectのm なし\n", "")


@pytest.mark.parametrize("change, message", [
    (lambda d: d["lr_table"].update(partial=True), "not complete"),
    (lambda d: d.pop("lr_table"), "no lr_table"),
    (lambda d: d["lr_table"].pop("withheld"), "no lr_table with partial"),
    (lambda d: d["lr_table"]["entries"].append(dict(d["lr_table"]["entries"][0])), "two entries"),
    (lambda d: d["lr_table"]["entries"][0].update(method="muon3"), "unknown point"),
    (lambda d: d["lr_table"]["entries"][0].pop("lr"), "has no method, beta, batch, m or lr"),
    (lambda d: d["lr_table"]["entries"][0].update(m=1.0), "not a text or a number"),
])
def test_what_cannot_be_compared_stops(tmp_path, capsys, change, message):
    data = output()
    change(data)
    rc, out, err = run(tmp_path, data, capsys)
    assert (rc, out) == (2, "") and err.startswith("ERROR: ") and message in err


@pytest.mark.parametrize("old, new, message", [
    ("| MuonH β0.95 | 1 | 1 | 1 | 2^(−1/4) |", "| MuonH β0.95 | 1 | 1 | 1 | 2^(-1/4) |", "not one of"),
    ("| Muon2 β0.929 | 2 |", "| Muon3 β0.929 | 2 |", "unknown condition"),
    ("MuonH 0.009、0.0127279、", "MuonH 0.009、", "not 5 values"),
    ("## 段階3-2・3-3：揺れと全バッチの到達step数", "## 段階3-2・3-3", "lines '## 段階3-2"),
])
def test_a_table_that_cannot_be_read_stops(tmp_path, capsys, old, new, message):
    text = M.TODO.read_text(encoding="utf-8")
    assert text.count(old) == 1
    todo = tmp_path / "todo12.md"
    todo.write_text(text.replace(old, new), encoding="utf-8")
    rc, out, err = run(tmp_path, output(), capsys, todo)
    assert (rc, out) == (2, "") and message in err
