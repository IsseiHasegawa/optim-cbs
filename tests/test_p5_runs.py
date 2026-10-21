"""Tests for spec 5-1 (specs/exp01/5-1_p5_jobs_and_check.md sec. 6, T1, with sec. 10):
experiments/exp01_pilot/p5_runs.py gives the P5 rows and the budget rules.

CPU only. The horizon table is compared with train.py; the estimates are checked on a synthetic p2_verdict.json against
values computed here from spec 5-1 sec. 2, written out; the LR strings against p4_check.upper_lr and the committed P4
upper-end run list; the budget on both sacct forms (the -n output at submission and sacct.txt with its header line).
"""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
P4_STAGE1 = JOBS_DIR / "results" / "p4_stage1.json"
P4_UPPER_TSV = JOBS_DIR / "p4_upper_runs.tsv"
METHODS = ("adamw", "soap", "muon", "klsoap")
# Spec 5-1 sec. 1, written out: S, K, S - K, N, last allowed update, last point at or before it, first three points.
TABLE = {256: (20_423, 2_042, 18_381, 1_022, 12_512, 12_459, [103, 205, 307]),
         512: (10_211, 1_021, 9_190, 511, 6_256, 6_229, [52, 103, 154]),
         1024: (5_106, 511, 4_595, 256, 3_128, 3_115, [26, 52, 77]),
         2048: (2_553, 255, 2_298, 128, 1_564, 1_558, [13, 26, 39]),
         4096: (1_276, 128, 1_148, 64, 781, 779, [7, 13, 20])}
FIRST_LR = {("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 256): "3e-3", ("soap", 4096): "3e-3",
            ("muon", 256): "0.02", ("muon", 4096): "0.06", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
U8_LR = {"adamw": ("0.000740083", "0.000547723", "0.00040536"), "soap": ("0.003", "0.003", "0.003"),
         "muon": ("0.0263215", "0.034641", "0.0455901"), "klsoap": ("0.00227951", "0.00173205", "0.00131607")}
TAU = "19.785115694999902"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def R():
    return load_module(JOBS_DIR / "p5_runs.py", "p5_runs")


@pytest.fixture(scope="module")
def T():
    sys.path.insert(0, str(REPO / "scripts"))
    import train
    return train


def write_p2(path, rates):
    """A synthetic p2_verdict.json: rates[(method, B)] tokens/s; B = 16 has an r1 and an r2 run, as in P2."""
    runs = [dict(method=m, batch=b, tag=None, recorded=dict(tokens_per_s=v)) for (m, b), v in rates.items()]
    runs += [dict(method=m, batch=16, tag=t, recorded=dict(tokens_per_s=1.0)) for m in METHODS for t in ("r1", "r2")]
    path.write_text(json.dumps(dict(runs=runs)))
    return path


def write_p4_stage1(path, tau=19.785115694999902, sigma=0.4689655172413793):
    v = json.loads(P4_STAGE1.read_text())["values"]
    v["tau"]["value"] = tau
    v["sigma_m"]["adamw"] = sigma
    path.write_text(json.dumps(dict(values=v)))
    return path


RATES = {(m, b): 1.0e6 + 1.0e5 * i + 1.0e4 * j for i, m in enumerate(METHODS)
         for j, b in enumerate((64, 256, 1024, 4096))}


@pytest.fixture
def runs(R, tmp_path):
    return R.Runs(write_p2(tmp_path / "p2.json", RATES), write_p4_stage1(tmp_path / "p4s1.json"))


def hand_est(m, b):
    """Spec 5-1 sec. 2: (S B L / tokens/s + 200 x 11,791 x 0.309 ms + 27.1 + 20 x 0.85 + 644) / 3,600 GPU-h."""
    q = {512: (RATES[(m, 256)] + RATES[(m, 1024)]) / 2, 2048: (RATES[(m, 1024)] + RATES[(m, 4096)]) / 2}.get(b)
    q = q or RATES[(m, b)]
    return (TABLE[b][0] * b * 1024 / q + 200 * 11791 * 0.309e-3 + 27.1 + 20 * 0.85 + 644) / 3600


def ceil2(x):
    return math.ceil(round(x * 100, 6)) / 100


def minutes(cap, step1):
    return math.ceil(round(cap * 60 + 15 + 1.5 * step1 * 60, 9))


STEP1 = (3 * (256 + 1024 + 2048 + 11791) * (1.14 + 2.15) * 1e-3 + 3 * 5 + 33) / 3600  # 0.05478 GPU-h


# ----------------------------------------------------------------------------- T1

def test_t1_table_equals_train_py(R, T, runs):
    for b, (S, K, S_K, N, last, last_point, first) in TABLE.items():
        assert R.horizon(b, runs.sigma) == (S, K, S_K, N, last)
        assert T.horizon_steps(33_460_992, b, 1024, 8.0, 0.10) == (S, K) and -(-S // 20) == N
        pts = T.token_point_steps(S * b * 1024, b * 1024)
        assert len(pts) == 200 and pts[-1] == S and pts[:3] == first
        assert max(u for u in pts if u <= last) == last_point and last not in pts


def test_t1_rows_first(R, runs):
    rows = runs.first()
    assert [(r["row"][0], r["row"][1]) for r in rows] == [(m, str(b)) for m in METHODS for b in (256, 4096)]
    for r in rows:
        m, b = r["row"][0], int(r["row"][1])
        S, K, _, N, last = TABLE[b][:5]
        est = hand_est(m, b)
        cap = ceil2(1.5 * est)
        step1 = STEP1 if b == 256 else 0.0
        total = minutes(cap, step1)
        assert r["row"] == (m, str(b), FIRST_LR[(m, b)], f"lr{FIRST_LR[(m, b)]}", str(S), str(K), str(N), str(last),
                            "11791", "bf16", "on", TAU, f"{ceil2(est):.2f}", f"{cap:.2f}",
                            "0.06" if b == 256 else "0.00", f"{total // 60:02d}:{total % 60:02d}:00")
        assert r["est"] == pytest.approx(est, rel=1e-12) and r["step1"] == pytest.approx(step1, rel=1e-12)


@pytest.mark.parametrize("U", [512, 1024, 2048])
def test_t1_rows_u8x(R, runs, U):
    P4 = load_module(JOBS_DIR / "p4_check.py", "p4_check")
    tsv = {(x.split("\t")[0], x.split("\t")[1]): x.split("\t")[2] for x in P4_UPPER_TSV.read_text().splitlines()
           if x and not x.startswith("#")}
    rows = runs.u8x(U)
    i = (512, 1024, 2048).index(U)
    for m, r in zip(METHODS, rows):
        lr = r["row"][2]
        assert lr == U8_LR[m][i] == P4.upper_lr(m, U) == tsv[(m, str(U))] and r["row"][3] == f"lr{lr}"
        assert r["row"][4:8] == tuple(str(x) for x in (TABLE[U][0], TABLE[U][1], TABLE[U][3], TABLE[U][4]))
        assert r["est"] == pytest.approx(hand_est(m, U), rel=1e-12) and r["row"][14] == "0.00"  # means of rates


def test_t1_cap_from_the_unrounded_estimate(R, runs):
    """cap = 1.5 x the unrounded estimate, rounded up (spec 4-1 6a Q12); on these rates it differs from 1.5 x the
    rounded estimate in some rows (adamw B = 256: est 1.8660 -> 1.87, cap 2.7990 -> 2.80, not 2.81)."""
    differ = 0
    for r in runs.first() + runs.u8x(512):
        est = hand_est(r["row"][0], int(r["row"][1]))
        assert r["row"][13] == f"{ceil2(1.5 * est):.2f}"
        differ += ceil2(1.5 * est) != ceil2(1.5 * ceil2(est))
    r = runs.row("adamw", 256)
    assert differ > 0 and r["est"] == pytest.approx(1.86599, abs=1e-5) and r["row"][12:14] == ("1.87", "2.80")


def test_t1_s1_row(R, runs):
    """Spec 5-1 sec. 2: (3 x 15,119 x 3.29 ms + 3 x 5 s + 644 s) / 3,600 = 0.2245 GPU-h; 1.5 x 0.2245 h + 15 min =
    35.2 -> 36 min; the unrounded estimate printed too (sec. 10 item 3)."""
    r = runs.s1()
    est = (3 * 15119 * 3.29e-3 + 3 * 5 + 644) / 3600
    assert r["est"] == pytest.approx(est, rel=1e-12) and r["row"] == ("s1", "0.23", repr(r["est"]), "00:36:00")


def test_t1_time_rounding(R):
    assert R.time_text(25, 0) == "00:30:00"  # 15 + 15 min exactly
    assert R.time_text(25, 1) == "00:31:00"
    assert R.time_text(265, R.STEP1_TOTAL_US) == "02:59:00"  # 159 + 15 + 4.93 min


@pytest.mark.parametrize("argv", [["rows", "u8x", "256"], ["rows", "u8x", "4096"], ["rows", "u8x", "300"],
                                  ["row", "adamw", "16"], ["row", "sgd", "256"], ["rows", "second"]])
def test_t1_refusals(R, tmp_path, capsys, argv):
    files = ["--p2-verdict", str(write_p2(tmp_path / "p2.json", RATES)), "--p4-stage1",
             str(write_p4_stage1(tmp_path / "p4s1.json"))]
    assert R.main(argv + files) == 1 and "ERROR" in capsys.readouterr().err


@pytest.mark.parametrize("tau, sigma, message", [(19.785115695, 0.4689655172413793, "tau"),
                                                 (19.785115694999902, 0.4689656, "sigma_m")])
def test_t1_tau_or_sigma_differ(R, tmp_path, tau, sigma, message):
    with pytest.raises(R.RunsError, match=message):
        R.Runs(write_p2(tmp_path / "p2.json", RATES), write_p4_stage1(tmp_path / "p4s1.json", tau, sigma))


def test_t1_table_differs(R, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "P", 34_000_000)
    with pytest.raises(R.RunsError, match="spec 5-1 sec. 1 says"):
        R.Runs(write_p2(tmp_path / "p2.json", RATES), write_p4_stage1(tmp_path / "p4s1.json"))


def test_t1_command_line(R, tmp_path, capsys):
    files = ["--p2-verdict", str(write_p2(tmp_path / "p2.json", RATES)), "--p4-stage1",
             str(write_p4_stage1(tmp_path / "p4s1.json"))]
    assert R.main(["rows", "first"] + files) == 0
    out = capsys.readouterr().out.splitlines()
    rows = [x.split("\t") for x in out if not x.startswith("#")]
    assert out[0] == "# p5_runs.py rows first" and len(rows) == 8 and all(len(r) == 16 for r in rows)
    total = 2 * sum(hand_est(m, b) + (STEP1 if b == 256 else 0) for m in METHODS for b in (256, 4096))
    assert out[-1].startswith(f"# expected_su {total:.2f} ")
    assert R.main(["row", "muon", "1024"] + files) == 0
    assert capsys.readouterr().out.strip().split("\t")[:3] == ["muon", "1024", "0.034641"]
    assert R.main(["s1"] + files) == 0
    assert capsys.readouterr().out.splitlines()[2].split("\t")[3] == "00:36:00"


def test_t1_committed_inputs_give_the_times_of_spec_5_1(R):
    """With the committed p2_verdict.json and p4_stage1.json: the --time values of spec 5-1 sec. 2, and estimates
    within 0.1% of spec 5-1's computation from the README P2 table (tokens/s rounded to 3 digits there; muon B = 256
    gives 1.8298 -> 1.83 against the spec's 1.8304 -> 1.84)."""
    rows = {(r["row"][0], int(r["row"][1])): r for r in R.Runs().first()}
    times = {256: ("02:59:00", "03:15:00", "03:05:00", "03:16:00"), 4096: ("02:54:00", "02:55:00", "02:54:00",
                                                                           "02:54:00")}
    readme = {256: (1.084, 0.965, 1.035, 0.961), 4096: (1.084, 1.079, 1.085, 1.090)}  # README 501-504, million/s
    for b in (256, 4096):
        for m, t, q in zip(METHODS, times[b], readme[b]):
            est = (TABLE[b][0] * b * 1024 / (q * 1e6) + 200 * 11791 * 0.309e-3 + 27.1 + 17 + 644) / 3600
            assert rows[(m, b)]["row"][15] == t and rows[(m, b)]["est"] == pytest.approx(est, rel=1e-3)


# ----------------------------------------------------------------------------- budget (sec. 4; sec. 10 Q1)

SACCT_N = ("49531803|exp01-P4-jeval|COMPLETED|01:25:22\n49535830|exp01-P4-reeval4096|COMPLETED|00:14:38\n"
           "49499450|exp01-P3-r2-adamw|COMPLETED|03:00:00\n")
SACCT_TXT = ("JobID|JobName|State|ExitCode|Elapsed|NodeList\n"
             "49531803|exp01-P4-jeval|COMPLETED|0:0|01:25:22|w001\n"
             "49535830|exp01-P4-reeval4096|COMPLETED|0:0|00:14:38|w002\n"
             "49499450|exp01-P3-r2-adamw|COMPLETED|0:0|03:00:00|w003\n")


def test_budget_both_sacct_forms(R):
    PC = load_module(JOBS_DIR / "p1_check.py", "p1_check")
    a, b = R.parse_sacct(SACCT_N), R.parse_sacct(SACCT_TXT)
    assert a == b == [("exp01-P4-jeval", "COMPLETED", "01:25:22"), ("exp01-P4-reeval4096", "COMPLETED", "00:14:38"),
                      ("exp01-P3-r2-adamw", "COMPLETED", "03:00:00")]
    for text in ("01:25:22", "1-02:00:00", "59:30", "00:00:00"):
        assert R.elapsed_hours(text) == PC.elapsed_hours(text)
    with pytest.raises(R.RunsError):
        R.parse_sacct("1|exp01-P5-x|RUNNING\n")


def test_budget_terms(R):
    """use = 60.43 + 2 x (1:25:22 + 0:14:38 = 1.6667 h) = 63.76 (the P3 row is in the constant); pilot: + 2 x jobs +
    1.0 + 3.9."""
    res = R.budget("first", [("exp01-P5-adamw-B256", 1.0), ("exp01-P5-adamw-B4096", 2.0)], R.parse_sacct(SACCT_N))
    assert res["use"]["total"] == pytest.approx(60.43 + 2 * (5122 + 878) / 3600)
    assert res["pilot"]["total"] == pytest.approx(res["use"]["total"] + 6.0 + 1.0 + 3.9) and res["passes"]
    assert res["p5"]["total"] == pytest.approx(6.0)  # no exp01-P5- row yet


def test_budget_pilot_refuses(R):
    sacct = R.parse_sacct(SACCT_N + "49600001|exp01-P4-upper-adamw|COMPLETED|25:00:00\n")
    res = R.budget("first", [("x", 3.0)], sacct)
    assert res["pilot"]["total"] == pytest.approx(63.7633 + 50 + 6 + 1 + 3.9, abs=1e-3) and res["passes"]  # 124.66
    res = R.budget("first", [("x", 3.2)], sacct)
    assert res["pilot"]["total"] == pytest.approx(125.0633, abs=1e-3) and not res["passes"]


def test_budget_reserve(R):
    base = R.parse_sacct(SACCT_N)
    assert R.budget("first", [], base)["reserve"]["su"] == 3.9
    assert R.budget("re", [], base)["reserve"]["su"] == 0.0  # this submission is the rerun
    p5_rerun = R.parse_sacct(SACCT_N + "49700001|exp01-P5-re-soap-B4096|COMPLETED|01:00:00\n")
    assert R.budget("s1", [], p5_rerun)["reserve"]["su"] == 0.0
    p4_rerun = R.parse_sacct(SACCT_N + "49700002|exp01-P4-rerun-soap|COMPLETED|01:00:00\n")
    assert R.budget("s1", [], p4_rerun)["reserve"]["su"] == 3.9  # a P4 rerun does not release it


def test_budget_u8x_due(R, runs):
    rows = runs.u8x(1024)
    res = R.budget("s1", [], R.parse_sacct(SACCT_N), u8x_due=1024, u8x_rows=rows)
    assert res["u8x"]["su"] == pytest.approx(2 * sum(r["est"] for r in rows))
    after = R.parse_sacct(SACCT_N + "49800001|exp01-P5-U8-adamw-B1024|RUNNING|00:10:00\n")
    assert R.budget("s1", [], after, u8x_due=1024, u8x_rows=rows)["u8x"]["su"] == 0.0


def test_budget_p5_limit(R):
    sacct = R.parse_sacct("1|exp01-P5-adamw-B256|COMPLETED|15:00:00\n2|exp01-P5-U8-adamw-B1024|COMPLETED|10:00:00\n"
                          "3|exp01-P5-re-soap-B1024|COMPLETED|10:00:00\n4|exp01-P5-re-soap-B256|COMPLETED|01:00:00\n")
    res = R.budget("re", [("exp01-P5-re-muon-B256", 1.99)], sacct, b=256)
    assert res["p5"]["sacct_gpu_hours"] == pytest.approx(16.0)  # U8 and the B = 1024 rerun are outside it
    assert res["p5"]["total"] == pytest.approx(32 + 3.98) and not res["p5"]["passes"] and not res["passes"]
    assert R.budget("re", [("exp01-P5-re-muon-B1024", 1.99)], sacct, b=1024)["p5"] is None
    assert R.budget("u8x", [], sacct)["p5"] is None


def test_budget_command_line(R, tmp_path):
    files = ["--p2-verdict", str(write_p2(tmp_path / "p2.json", RATES)), "--p4-stage1",
             str(write_p4_stage1(tmp_path / "p4s1.json"))]
    cmd = [sys.executable, str(JOBS_DIR / "p5_runs.py"), "budget"]
    res = subprocess.run(cmd + ["first"] + files, input=SACCT_N, capture_output=True, text=True)
    subs = [x.split() for x in res.stdout.splitlines() if x.startswith("submit ")]
    assert res.returncode == 0 and len(subs) == 8 and subs[0][1:] == ["exp01-P5-adamw-B256", subs[0][2], "first",
                                                                        "adamw", "256"]
    for argv in (["re", "adamw", "256"], ["s1", "exp01-pilot-P5_adamw_B256_ot8_s101_j1_lr1e-3"]):
        res = subprocess.run(cmd + argv + files, input=SACCT_N, capture_output=True, text=True)
        assert res.returncode == 1 and "--u8x-not-due" in res.stderr
    res = subprocess.run(cmd + ["s1", "exp01-pilot-P5_adamw_B256_ot8_s101_j1_lr3e-3", "--u8x-not-due"] + files,
                         input=SACCT_N, capture_output=True, text=True)
    assert res.returncode == 1 and "is not the run_id" in res.stderr  # adamw's tag is lr1e-3


@pytest.mark.parametrize("elapsed", ["INVALID", "1:xx:00", "a-01:00:00"])
def test_budget_unreadable_elapsed(R, tmp_path, elapsed):
    """Sec. 11 item 13: an Elapsed that cannot be read is an ERROR line and exit 1, not a traceback, in both forms."""
    files = ["--p2-verdict", str(write_p2(tmp_path / "p2.json", RATES)), "--p4-stage1",
             str(write_p4_stage1(tmp_path / "p4s1.json"))]
    res = subprocess.run([sys.executable, str(JOBS_DIR / "p5_runs.py"), "budget", "first"] + files,
                         input=f"1|exp01-P4-jeval|COMPLETED|{elapsed}\n", capture_output=True, text=True)
    assert res.returncode == 1 and res.stderr.startswith("ERROR: sacct Elapsed") and "Traceback" not in res.stderr
    with pytest.raises(R.RunsError, match="Elapsed"):
        R.parse_sacct(f"JobID|JobName|State|ExitCode|Elapsed|NodeList\n1|exp01-P5-x|FAILED|1:0|{elapsed}|w001\n")
