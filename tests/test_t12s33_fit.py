"""Spec 14-8 sec. 11 (exp03 TODO12 stages 3-2 and 3-3): scripts/track3_cmp_t12s33_fit.py, items 1-12. The records and
ledgers are made by the real driver (tests/test_t12s33_driver.py's World: the driver with stand-in copies that write
each ledger through the real train_start_record), so they have the driver's form and types: serial an int, run_serial
"001", plan_log.line counted from 1, plan_log.file an absolute path, k_max with text keys. A few rows of sec. 3's table
are made by changing a record after the driver wrote it. Synthetic losses only; CPU, no network, no real $PROJECT.
Item 12 reads the repository's lr table and select copy and prints nothing of them."""
import ast
import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_driver as TD  # noqa: E402
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_t12s33_fit as FIT  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
import track3_sweep_fit as SF  # noqa: E402
import track3_sweep_plan as P  # noqa: E402

AFTER = PL.CUTOFF + datetime.timedelta(hours=1)
NB = 300  # draws in the tests; the tool's own number is FIT.N_BOOT
SCRIPT = REPO / "scripts" / "track3_cmp_t12s33_fit.py"
H = "(job 30000001, serial 001)"
VALUE = re.compile(r"[0-9]\.[0-9]{3}|exp03-step6|_K[0-9]")  # a loss, a run_id or a K


@pytest.fixture(autouse=True)
def no_project(monkeypatch):
    monkeypatch.delenv("PROJECT", raising=False)


def git(r, *a):
    return subprocess.run(["git", "-C", str(r), *a], capture_output=True, text=True, check=True)


def commit(r):
    git(r, "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "marks")


@pytest.fixture
def repo(tmp_path):
    """A clean working tree with the list of marks (the tools clone)."""
    r = tmp_path / "tools_clone"
    (r / FIT.MARKS).parent.mkdir(parents=True)
    (r / FIT.MARKS).write_text('{"marks": []}\n')
    git(r, "init", "-q")
    commit(r)
    return r


def places(w):
    return dict(ledger=w.ledger_dir, plan=w.plan_dir,
                runs=w.project / "runs" / "exp03" / ("t12s33" if w.kind == "job" else "t12s33_check"))


def fit(w, repo, out=None, n_boot=NB, **kw):
    out = out or w.tmp / f"out{len(list(w.tmp.glob('out*')))}"

    def show(commit_, path):
        assert commit_ == FIT.FROZEN_COMMIT
        return w.files[path]
    lines = FIT.run(out, places=places(w), now=AFTER, queue="", check_inputs=w.kind == "check", repo=repo,
                    git_show=kw.pop("git_show", show), n_boot=n_boot, **kw)
    return lines, json.loads((out / "t12s33_result.json").read_text()), out


def states(res):
    return {p["point"]: p["state"] for p in res["points"]}


def point(res, name):
    return next(p for p in res["points"] if p["point"] == name)


def world(tmp_path, monkeypatch, labels=("w1",), scenario=None, **kw):
    w = TD.World(tmp_path, monkeypatch, scenario=scenario, **kw)
    for i, label in enumerate(labels):
        w.run(label=label, job=f"3000000{i + 1}")
    return w


def edit_ledger(w, run_id, drop=(), **fields):
    p = w.ledger_dir / f"{run_id}.json"
    rec = json.loads(p.read_text())
    for k in drop:
        rec.pop(k, None)
    rec.update(fields)
    p.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def edit_record(w, job, fn):
    path = next(w.plan_dir.glob(f"*_j{job}.jsonl"))
    lines = fn([json.loads(x) for x in path.read_text().splitlines()])
    path.write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines))


def loss_scaled(scale):
    """TD.loss with K* times scale[method] (1 if not named)."""
    def loss(pt, K):
        kstar = {131072: 13600, 262144: 6800, 524288: 3400, 1048576: 1700, 2097152: 1330}[pt.batch]
        return f"{3.28 + 0.15 * (math.log(kstar * scale.get(pt.method, 1)) - math.log(K)):.5f}"
    return lambda env, pt, K: ("complete", loss(pt, K))


# ----------------------------------------------------------------------------- 1: refusals

def readers_that_raise(monkeypatch, keep=()):
    def opened(*a, **k):
        raise AssertionError("an input was opened")
    for name in ("Record", "read_records", "read_marks", "frozen_inputs", "check_out_dir", "head_of", "link",
                 "make_runs"):
        if name not in keep:
            monkeypatch.setattr(FIT, name, opened)
    monkeypatch.setattr(PL, "ledgers", opened)
    monkeypatch.setattr(PL, "read_unstop", opened)


@pytest.fixture
def locked(tmp_path):
    """$PROJECT inside a folder nobody may read: opening anything under it raises."""
    d = tmp_path / "locked"
    (d / "project").mkdir(parents=True)
    d.chmod(0)
    yield d / "project"
    d.chmod(0o755)


@pytest.mark.parametrize("now,queue,reason", [
    (PL.CUTOFF, "", "before the cutoff"),
    (PL.CUTOFF - datetime.timedelta(days=4), "", "before the cutoff"),
    (PL.CUTOFF, None, "before the cutoff"),
    (AFTER, None, "squeue failed"),
    (AFTER, "51000001|t12s33-w3|" + "c" * 40 + " t12s33 w3\n", "a 3-3 job is in the queue"),
    (AFTER, "51000002|t12s33-check|anything\n", "a 3-3 job is in the queue"),
    (AFTER, "51000003|renamed|" + "c" * 40 + " t12s33 h3\n", "a 3-3 job is in the queue"),
    (AFTER, "a line without the fields\n", "squeue failed")])
def test_1_refused_with_one_line_before_any_input_is_opened(monkeypatch, locked, capsys, now, queue, reason):
    readers_that_raise(monkeypatch)
    monkeypatch.setenv("PROJECT", str(locked))
    monkeypatch.setattr(FIT, "utc_now", lambda: now)
    monkeypatch.setattr(FIT, "squeue_text", lambda: queue)
    out_dir = locked.parent.parent / "out"
    assert FIT.main(["--out-dir", str(out_dir)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.splitlines() == [f"t12s33 fit: refused: {reason}"]
    assert not re.search(r"[0-9/]", err.split("refused: ")[1].replace("a 3-3 job", ""))  # 3-3: the spec's own text
    assert not out_dir.exists()


def test_1_other_jobs_in_the_queue_do_not_refuse(monkeypatch, locked):
    readers_that_raise(monkeypatch)
    monkeypatch.setenv("PROJECT", str(locked))
    queue = ("52000001|exp03-todo9-s3-b01|" + "c" * 40 + " todo9 b01\n52000002|t12q2-check|x y\n"
             "52000003|t12s33|not the prefix\n")
    with pytest.raises(AssertionError, match="an input was opened"):  # past the refusals
        FIT.run(locked.parent.parent / "out", places=FIT.places_of(locked, "job"), now=AFTER, queue=queue,
                substituted=False)


def test_1_the_clock_and_squeue_are_read_once_in_main_and_replaced_by_run_s_arguments_only(tmp_path, monkeypatch):
    calls, got = {"now": 0, "squeue": 0}, {}

    def now():
        calls["now"] += 1
        return AFTER

    def squeue():
        calls["squeue"] += 1
        return ""
    monkeypatch.setattr(FIT, "utc_now", now)
    monkeypatch.setattr(FIT, "squeue_text", squeue)
    monkeypatch.setattr(FIT, "run", lambda *a, **k: got.update(k) or [])
    monkeypatch.setenv("PROJECT", str(tmp_path / "p"))
    assert FIT.main(["--out-dir", str(tmp_path / "o")]) == 0
    assert calls == {"now": 1, "squeue": 1} and got["substituted"] is False and got["now"] == AFTER
    assert got["queue"] == "" and got["places"] == FIT.places_of(tmp_path / "p", "job")
    calls.update(now=0, squeue=0)
    assert FIT.main(["--out-dir", str(tmp_path / "o"), "--check-inputs"]) == 0
    assert calls == {"now": 1, "squeue": 0} and got["places"] == FIT.places_of(tmp_path / "p", "check")
    # the command line has --out-dir and --check-inputs only
    res = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert res.returncode == 0 and set(re.findall(r"--[a-z-]+", res.stdout)) == {"--out-dir", "--check-inputs",
                                                                                  "--help"}
    with pytest.raises(SystemExit):
        FIT.main(["--out-dir", str(tmp_path / "o"), "--now", "2026-12-01"])
    # the environment: PROJECT (where the inputs are) and USER (squeue -u) only
    names = set()
    for node in ast.walk(ast.parse(SCRIPT.read_text())):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            names.add("environ")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and ast.unparse(node.func.value) == "os.environ"):
            names.add(node.args[0].value)
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
            names.add("subscript")
    assert names == {"environ", "PROJECT", "USER"}
    assert "getenv" not in SCRIPT.read_text()


def test_1_replaced_arguments_with_a_production_place_are_refused(tmp_path, monkeypatch):
    readers_that_raise(monkeypatch)
    proj = tmp_path / "proj"
    monkeypatch.setenv("PROJECT", str(proj))
    for p in (FIT.places_of(proj, "job"), dict(FIT.places_of(tmp_path / "x", "job"), runs=proj / "runs/exp03/t12s33")):
        with pytest.raises(FIT.Refused, match="^a replaced clock or queue with a production place$"):
            FIT.run(tmp_path / "o", places=p, now=AFTER, queue="")
    with pytest.raises(FIT.Refused, match="^a place of the check inputs is a production place$"):
        FIT.run(tmp_path / "o", places=dict(FIT.places_of(proj, "check"), plan=proj / "ledger" / "t12s33_plan"),
                check_inputs=True)
    with pytest.raises(AssertionError, match="an input was opened"):  # the check job's places are not production's
        FIT.run(tmp_path / "o", places=FIT.places_of(proj, "check"), check_inputs=True)


def test_1_the_out_dir_and_a_clean_working_tree(tmp_path, monkeypatch, repo):
    readers_that_raise(monkeypatch, keep=("check_out_dir", "head_of"))
    p = FIT.places_of(tmp_path / "p", "job")
    other = tmp_path / "another_clone"
    other.mkdir()
    git(other, "init", "-q")
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x\n")
    for out, reason in ((REPO / "t12s33_fit_out_test", "inside a git working tree"),
                        (repo / "out", "inside the working tree"), (other / "a" / "b", "inside a git working tree"),
                        (full, "not an empty directory")):
        with pytest.raises(FIT.Refused, match=f"^the out-dir is {reason}$"):
            FIT.run(out, places=p, now=AFTER, queue="", repo=repo)
        assert out == full or not out.exists()
    with pytest.raises(AssertionError, match="an input was opened"):
        FIT.run(tmp_path / "empty_or_absent", places=p, now=AFTER, queue="", repo=repo)
    (repo / "untracked.txt").write_text("x\n")
    with pytest.raises(FIT.Refused, match="^the working tree is not clean$"):
        FIT.run(tmp_path / "o2", places=p, now=AFTER, queue="", repo=repo)
    (repo / "untracked.txt").unlink()
    (repo / FIT.MARKS).write_text('{"marks": []}\n\n')
    with pytest.raises(FIT.Refused, match="^the working tree is not clean$"):
        FIT.run(tmp_path / "o3", places=p, now=AFTER, queue="", repo=repo)


# ----------------------------------------------------------------------------- 2: the inputs tied together

def before_line(w, job, serial):
    path = next(w.plan_dir.glob(f"*_j{job}.jsonl"))
    lines = path.read_text().splitlines()
    i = next(i for i, x in enumerate(lines, 1) if json.loads(x).get("kind") == "before"
             and json.loads(x)["serial"] == serial)
    return path, i, json.loads(lines[i - 1])


@pytest.mark.parametrize("change,item", [
    ("folder", "t12s33.plan_log.file (another folder)"), ("name", "t12s33.plan_log.file (no such record)"),
    ("line", "t12s33.plan_log.line (not a before line)"), ("past", "t12s33.plan_log.line"),
    ("run_id", "run_id"), ("serial", "t12s33.run_serial"), ("no_field", "t12s33.plan_log")])
def test_2_a_ledger_that_does_not_tie_to_its_before_line_stops(tmp_path, monkeypatch, frozen_files, repo, change,
                                                               item):
    w = world(tmp_path, monkeypatch)
    path, line, before = before_line(w, "30000001", 1)
    rec = json.loads((w.ledger_dir / f"{before['run_id']}.json").read_text())
    t = rec["t12s33"]
    assert t["plan_log"] == dict(file=str(path), line=line) and t["run_serial"] == "001"
    assert isinstance(before["serial"], int) and isinstance(t["plan_log"]["line"], int)
    if change == "folder":
        t["plan_log"]["file"] = str(tmp_path / "elsewhere" / path.name)
    elif change == "name":
        t["plan_log"]["file"] = str(path.with_name("t12s33-w1_j39999999.jsonl"))
    elif change == "line":
        t["plan_log"]["line"] = 1  # the job_start line
    elif change == "past":
        t["plan_log"]["line"] = 10_000
    elif change == "serial":
        t["run_serial"] = "002"
    elif change == "no_field":
        t.pop("plan_log")
    if change == "run_id":
        edit_record(w, "30000001", lambda xs: [dict(x, run_id=x["run_id"] + "x") if x.get("kind") == "before"
                                               and x["serial"] == 1 else x for x in xs])
    else:
        edit_ledger(w, before["run_id"], t12s33=t)
    with pytest.raises(FIT.Stopped) as e:
        fit(w, repo)
    h = H if change != "serial" else H.replace("serial 001", "serial 002")  # the handle the ledger gives
    assert str(e.value) == f"{h}: {item}"
    assert not list(tmp_path.glob("out*/*"))  # nothing written


def test_2_counted_is_compared_with_the_after_line(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    rid = w.runs()[0]["run_id"]
    edit_ledger(w, rid, code_in_log_matches=False)
    with pytest.raises(FIT.Stopped) as e:
        fit(w, repo)
    assert str(e.value) == f"{H}: the record's after line and the analysis differ on counted (items: " \
                           "code_in_log_matches)" and not VALUE.search(str(e.value))
    # marked invalid after the job: no stop, not counted, the mark of class A
    edit_ledger(w, rid, code_in_log_matches=True, invalid=True, invalid_reason="[t12s33:A] a test")
    _, res, _ = fit(w, repo)
    u = next(x for x in res["unused_runs"] if x["handle"] == H)
    assert u["counted_fails"] == ["invalid"] and u["after_outcome"] == "counted"
    assert f"{H} 区分A：[t12s33:A] a test" in point(res, "muonw_95_524288")["marks"]
    # the after line says not counted while the analysis counts it
    edit_ledger(w, rid, drop=("invalid", "invalid_reason"))
    edit_record(w, "30000001", lambda xs: [dict(x, outcome="failed") if x.get("kind") == "after"
                                           and x["serial"] == 1 else x for x in xs])
    with pytest.raises(FIT.Stopped, match=re.escape(f"{H}: the record's after line and the analysis differ on "
                                                    "counted (items: none)")):
        fit(w, repo)


def test_2_a_run_without_its_after_line_and_the_kinds_of_lines(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    _, base, _ = fit(w, repo)
    edit_record(w, "30000001", lambda xs: [dict(kind="gone") if x.get("kind") == "after" and x["serial"] == 1 else x
                                           for x in xs] + [dict(kind="stale_lock", point="muonw_95_524288"),
                                                           dict(kind="foo", x=1)])
    _, res, out = fit(w, repo)
    assert f"{H} afterの行がない" in point(res, "muonw_95_524288")["marks"]
    assert res["unknown_kinds"] == {"gone": 1, "foo": 1} and res["record_kinds"]["stale_lock"] == 1
    assert res["record_kinds"]["after"] == base["record_kinds"]["after"] - 1
    assert states(res) == states(base)  # read past, nothing else changes
    rows = (out / "t12s33_runs.csv").read_text().splitlines()
    assert any(r.startswith(f'"{H}"') and "afterの行がない" in r for r in rows)
    # a last line cut off is counted and read past; one in the middle stops
    path = next(w.plan_dir.glob("*_j30000001.jsonl"))
    path.write_text(path.read_text() + '{"kind": "aft')
    _, res, _ = fit(w, repo)
    assert res["record_kinds"][FIT.NOT_JSON] == 1 and states(res) == states(base)
    assert "記録の最後の行が読めない（job 30000001）" in point(res, "muon1_95_2097152")["marks"]
    path.write_text('{"kind": "aft\n' + path.read_text())
    with pytest.raises(FIT.Stopped, match=r"^a line of the record of \(job 30000001\) other than its last is not"):
        fit(w, repo)


def test_2_the_versions_of_the_lr_table_and_k_max(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    _, res, _ = fit(w, repo)
    assert not any("版が違う" in m or "K_max" in m for p in res["points"] for m in p["marks"])
    first = w.runs()[0]
    edit_ledger(w, first["run_id"], t12s33=dict(json.loads((w.ledger_dir / f"{first['run_id']}.json").read_text())[
        "t12s33"], lr_table_sha256="0" * 64))
    edit_record(w, "30000001", lambda xs: [dict(x, sha256=dict(x["sha256"], lr_table="1" * 64),
                                                k_max=dict(x["k_max"], **{"131072": 1})) if x.get("kind") ==
                                           "job_start" else x for x in xs])
    _, res, _ = fit(w, repo)
    m = point(res, "muonw_95_524288")["marks"]
    assert f"{H} LRの表の版が違う" in m and "LRの表の版が違う（job 30000001のjob_start）" in m
    assert all("LRの表の版が違う（job 30000001のjob_start）" in point(res, pt.name)["marks"]
               for pt in PL.point_order("w1"))
    k = [p["point"] for p in res["points"] if "K_maxが違う（job 30000001のjob_start）" in p["marks"]]
    assert sorted(k) == ["muon1_95_131072", "muonw_95_131072"]
    assert not any("版が違う" in m for p in res["points"] if p["label"] == "w2" for m in p["marks"])


def test_2_the_frozen_lr_table_and_select_copy(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    with pytest.raises(FIT.Stopped, match="^the select copy's SHA-256 is not that of spec 14-6 sec. 1-4$"):
        fit(w, repo, git_show=lambda c, p: w.files[p] + (b" " if p == PL.SELECT_COPY else b""))
    bad = json.loads(w.files[PL.LR_TABLE])
    bad["entries"][0]["m"] = "2.0"
    with pytest.raises(FIT.Stopped, match="in the lr table is not the select copy's m"):
        fit(w, repo, git_show=lambda c, p: json.dumps(bad).encode() if p == PL.LR_TABLE else w.files[p])
    with pytest.raises(FIT.Stopped, match=r"^git show of the lr_table at the frozen commit failed \(KeyError\)$"):
        fit(w, repo, git_show=lambda c, p: {PL.SELECT_COPY: w.files[PL.SELECT_COPY]}[p])


# ----------------------------------------------------------------------------- 3: the runs of 3-2

def test_3_the_runs_of_3_2_are_slots_f_s2_s3_with_their_retries_and_not_the_k_rule(tmp_path, monkeypatch,
                                                                                    frozen_files, repo):
    def scenario(env, pt, K):
        if pt.name == "muon1_95_524288" and env["SLURM_JOB_ID"] == "30000001":
            if env["CMP_SEED"] == "1":
                return ("diverged", "nan")  # F: div_retry with seed 11
            if env["CMP_SEED"] == "2":
                return ("tree", TD.loss(pt, K))  # S2: stops the job, unstopped, then stop_retry
        return ("complete", TD.loss(pt, K))
    w = TD.World(tmp_path, monkeypatch, scenario=scenario)
    assert w.run(job="30000001") == 1
    s2 = next(r for r in w.runs() if r["point"] == "muon1_95_524288" and r["slot"] == "S2")
    TD.unstop_record(w, s2["run_id"], "tree_changed")
    assert w.run(mode="resume", n=1, job="30000002") == 0
    mine = [r for j in ("30000001", "30000002") for r in w.runs(j) if r["point"] == "muon1_95_524288"]
    got = [(r["slot"], r["purpose"]) for r in mine]
    assert got[:4] == [("F", "first"), ("F", "div_retry"), ("S2", "s32"), ("S2", "stop_retry")]
    assert ("S3", "s32") in got and any(s.startswith("K") for s, _ in got)
    _, res, _ = fit(w, repo)
    s32 = res["s32"]["methods"]["muon1"]
    by = {(r["slot"], r["purpose"]): r for j in ("30000001", "30000002") for r in w.runs(j)
          if r["point"] == "muon1_95_524288"}
    jobs = {r["run_id"]: j for j in ("30000001", "30000002") for r in w.runs(j)}
    hd = {k: f"(job {jobs[r['run_id']]}, serial {r['serial']:03d})" for k, r in by.items()}
    assert sorted(s32["handles"]) == sorted([hd[("F", "div_retry")], hd[("S2", "stop_retry")], hd[("S3", "s32")]])
    assert s32["n"] == 3 and s32["marks"] == []
    k_rule = [hd[k] for k in by if k[0].startswith("K")]
    assert k_rule and not set(k_rule) & set(s32["handles"])
    assert res["s32"]["methods"]["muonw"]["n"] == 3 and res["s32"]["methods"]["muonh"]["n"] == 0


# ----------------------------------------------------------------------------- 4: the states of a point

def runs_of(pt, *kl):
    return [dict(point=pt, K=k, L=v, run_id=f"r{i}", counted=True) for i, (k, v) in enumerate(kl)]


@pytest.mark.parametrize("kl,state,side", [
    (((3250, 3.2790), (3250, 3.2830)), FIT.CENS, FIT.UPPER),  # one K on both sides: the mean sets the side
    (((3250, 3.2790), (3250, 3.2805)), FIT.CENS, FIT.LOWER),
    (((19475, 3.2900),), FIT.CENS_MAX, FIT.UPPER),  # K_max (1x) above
    (((9000, 3.2950), (19475, 3.2900)), FIT.CENS_MAX, FIT.UPPER),
    (((9000, 3.2950), (12000, 3.2900)), FIT.CENS, FIT.UPPER),
    (((3000, 3.2700), (4000, 3.2650)), FIT.CENS, FIT.LOWER),
    (((3000, 3.2850), (4000, 3.2900)), FIT.CENS, FIT.UPPER),
    (((3000, 3.2700), (4000, 3.2850)), FIT.UNFIT, FIT.BOTH),  # both sides, the slope >= 0
    (((3000, 3.2900), (4000, 3.2700)), FIT.IDENT, FIT.BOTH),
    (((3000, 3.2805), (3100, 3.2795)), FIT.UNIDENT, FIT.BOTH)])  # both sides, not bounded
def test_4_the_states_of_a_point_with_counted_runs_are_decides(kl, state, side):
    pt = PL.Point("muonw", "95", PL.X1)
    st = FIT.fit_point(pt, runs_of(pt, *kl), P.SIGMA)
    assert (st["state"], st["side"]) == (state, side)
    final = P.decide(pt.batch, [dict(K=k, L=v, new=True) for k, v in kl] * 2, PL.KMAX[pt.batch],
                     {"value": P.BETA1_TODO8})["state"]  # decide's own (MAX_NEW runs, so that it ends)
    if final in P.FINAL:
        assert FIT.DECIDE_SAME[final] == (state, side if final.startswith("censored") else None)
    if state == FIT.CENS and len({k for k, _ in kl}) >= 2:
        assert st["kstar_extrapolated"] == SF.fit_batch([dict(K=k, L=v, run_id="x") for k, v in kl])[1]["kstar"]


def sb(**s):
    return json.dumps(dict(spec="14-6 sec. 13", s=dict(TP.S_TABLE, **s))).encode()


def test_4_a_first_run_the_time_rule_did_not_start_and_labels_without_a_record(tmp_path, monkeypatch, frozen_files,
                                                                              repo):
    w = TD.World(tmp_path, monkeypatch)
    w.files[PL.SB_TABLE] = sb(**{"2097152": 1e6})
    assert w.run() == 0
    rec = w.record()
    assert [x["state"] for x in rec if x.get("point") == "muonw_95_2097152"] == ["time"]
    assert rec[-1]["reason"] == "done"
    _, res, _ = fit(w, repo)
    st = states(res)
    assert st["muonw_95_2097152"] == st["muon1_95_2097152"] == FIT.TIME
    assert all(st[pt.name] == FIT.TIME for label in ("w2", "h2", "w3", "h3", "h1") for pt in PL.point_order(label))
    assert st["muonw_95_131072"] == FIT.IDENT


def test_4_check_pending_and_the_mark_of_the_lr_table(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch, waiting=("muonw_95_131072",))
    assert [x["state"] for x in w.record() if x.get("point") == "muonw_95_131072"] == ["check_pending"]
    _, res, _ = fit(w, repo)
    p = point(res, "muonw_95_131072")
    assert p["state"] == FIT.CHECK and "確かめ未了（LRの表のcheck_status）" in p["marks"]


def test_4_a_point_whose_counted_runs_were_marked_invalid(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    for r in w.runs():
        if r["point"] == "muon1_95_131072":
            edit_ledger(w, r["run_id"], invalid=True, invalid_reason="[t12s33:A] x")
    _, res, _ = fit(w, repo)
    assert states(res)["muon1_95_131072"] == FIT.INVALID


def test_4_stopped_wait_and_the_stops_of_the_pair(tmp_path, monkeypatch, frozen_files, repo):
    w = TD.World(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("d4", TD.loss(pt, K)) if env["T12_RUN_SERIAL"] == "001" else ("complete", TD.loss(pt, K))))
    assert w.run(label="w2", job="30000001") == 1
    d4_w2 = w.runs("30000001")[0]
    TD.unstop_record(w, d4_w2["run_id"], "D4")
    assert w.run(label="w1", job="30000002") == 1
    d4_w1 = w.runs("30000002")[0]
    assert [x["state"] for x in w.record("30000002") if x["kind"] == "point_end"] == ["stopped_wait"]
    assert w.record("30000001")[-1]["reason"] == w.record("30000002")[-1]["reason"] == "group_stop"
    _, res, _ = fit(w, repo)
    st = states(res)
    assert st["muonw_975_524288"] == FIT.STOPPED  # released, but w2's job ended by a stop of the pair still on
    assert st["muonw_95_524288"] == FIT.STOPPED  # stopped_wait, not released
    assert st["muon1_95_524288"] == st["muonw_929_524288"] == FIT.STOPPED  # not reached: the job ended by the stop
    TD.unstop_record(w, d4_w1["run_id"], "D4")
    _, res, _ = fit(w, repo)
    st = states(res)
    assert st["muonw_975_524288"] == st["muonw_95_524288"] == st["muon1_95_524288"] == FIT.TIME
    assert st["muonh_95_524288"] == FIT.TIME  # pair h: its labels have no record


def test_4_the_seeds_used_up(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("diverged", "nan") if pt.name == "muon1_95_131072" else ("complete", TD.loss(pt, K))))
    assert [x["state"] for x in w.record() if x.get("point") == "muon1_95_131072" and x["kind"] == "point_end"] == \
        ["diverged_out"]
    _, res, _ = fit(w, repo)
    assert states(res)["muon1_95_131072"] == FIT.DIVERGED


def test_4_failed_incomplete_and_two_failures_in_a_row(tmp_path, monkeypatch, frozen_files, repo):
    fails = {"muon1_95_131072": "failed"}
    w = world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        (fails.get(pt.name, "complete"), TD.loss(pt, K)) if env["SLURM_JOB_ID"] == "30000001"
        else ("complete", TD.loss(pt, K))))
    _, res, _ = fit(w, repo)
    assert states(res)["muon1_95_131072"] == FIT.INCOMPLETE  # failed_wait
    w.queue.add("30000001")  # the retry is refused while the first job is queued: incomplete
    assert w.run(mode="resume", n=1, job="30000002") == 0
    assert [x["state"] for x in w.record("30000002") if x.get("point") == "muon1_95_131072"] == ["incomplete"]
    _, res, _ = fit(w, repo)
    assert states(res)["muon1_95_131072"] == FIT.INCOMPLETE
    w2 = TD.World(tmp_path / "b", monkeypatch, scenario=lambda env, pt, K: (
        ("failed" if pt.name in ("muon1_95_131072", "muonw_95_131072") else "complete", TD.loss(pt, K))))
    assert w2.run() == 1 and w2.record()[-1]["reason"] == "job_stop"
    _, res, _ = fit(w2, repo)
    st = states(res)
    assert st["muon1_95_131072"] == st["muonw_95_131072"] == st["muonw_95_262144"] == FIT.INCOMPLETE


def test_4_config_usr1_and_a_record_cut_off(tmp_path, monkeypatch, frozen_files, repo):
    w = TD.World(tmp_path, monkeypatch)
    w.matcher = (1, "")
    assert w.run() == 2 and [x["kind"] for x in w.record()] == ["job_end"]
    _, res, _ = fit(w, repo)
    assert {states(res)[pt.name] for pt in PL.point_order("w1")} == {FIT.INCOMPLETE}
    w = TD.World(tmp_path / "b", monkeypatch, scenario=lambda env, pt, K: (
        ("complete", TD.loss(pt, K)) if env["T12_RUN_SERIAL"] != "002" else ("complete", TD.loss(pt, K), "failed")))
    w.hold_waits, w.usr1_at = 0, TD.T_START + 3250 * 0.2 + 300  # the USR1 comes while run 2 runs
    assert w.run() == 0 and w.record()[-1]["reason"] == "usr1"
    assert [x["kind"] for x in w.record()][-4:] == ["signal", "after", "point_end", "job_end"]
    _, res, _ = fit(w, repo)
    assert states(res)["muonw_95_2097152"] == FIT.TIME
    edit_record(w, "30000001", lambda xs: xs[:-1])  # no job_end, a signal line
    _, res, _ = fit(w, repo)
    assert states(res)["muonw_95_2097152"] == FIT.TIME
    edit_record(w, "30000001", lambda xs: [x for x in xs if x.get("kind") != "signal"])  # neither: fell
    _, res, _ = fit(w, repo)
    p = point(res, "muonw_95_2097152")
    assert p["state"] == FIT.INCOMPLETE and "job_endの行がない" in p["marks"]


@pytest.mark.parametrize("how", ["time", "cutoff"])
def test_4_jobs_that_ended_by_the_limit_or_by_the_cutoff(tmp_path, monkeypatch, frozen_files, repo, how):
    if how == "time":  # run 2 stopped by the limit: its point "time", the job ends
        w = TD.World(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
            ("complete", TD.loss(pt, K)) if env["T12_RUN_SERIAL"] != "002" else ("complete", TD.loss(pt, K),
                                                                               "stopped")))
        w.hold_waits = 2
    else:  # the cutoff comes while run 1 runs (track3_cmp_t12s33_driver sec. 20-2 K5's world)
        w = TD.World(tmp_path, monkeypatch, scenario=lambda env, pt, K: ("complete", TD.loss(pt, K), "tree"))
        w.clock = PL.CUTOFF.timestamp() - 3250 * 1.11 * 0.9987 * 1.2 - 10 - 325
        w.hold_waits = 0
    assert w.run() == 0 and w.record()[-1]["reason"] == how
    _, res, _ = fit(w, repo)
    st = states(res)
    assert st["muon1_95_524288"] == st["muon1_95_2097152"] == FIT.TIME  # not reached
    if how == "cutoff":  # run 1 reached step K: no point_end, then the job's end
        assert not [x for x in w.record() if x["kind"] == "point_end"] and st["muonw_95_524288"] == FIT.TIME
    else:
        assert st["muonw_95_524288"] == FIT.CENS  # its first run counts


def test_4_a_combination_the_table_does_not_have(tmp_path, monkeypatch, frozen_files, repo):
    w = TD.World(tmp_path, monkeypatch)
    w.files[PL.SB_TABLE] = sb(**{str(b): 1e6 for b in PL.BATCHES})
    assert w.run(label="h3") == 0
    assert {x["state"] for x in w.record() if x["kind"] == "point_end"} == {"time"}
    edit_record(w, "30000001", lambda xs: [dict(x, state="identified") if x.get("point") == "muon2_975_524288"
                                           else x for x in xs])
    _, res, _ = fit(w, repo)
    p = point(res, "muon2_975_524288")
    assert p["state"] == FIT.INCOMPLETE and "表にない組み合わせ：point_end identified, job_end done" in p["marks"]
    assert point(res, "muon2_929_524288")["state"] == FIT.TIME


def test_4_the_mark_when_the_drivers_decide_differs(tmp_path, monkeypatch, frozen_files, repo):
    def scenario(env, pt, K):
        if pt.name == "muonw_95_524288":
            seed = int(env["CMP_SEED"])
            return ("complete", "3.28500" if seed == 1 else "3.26000" if seed in (2, 3) else "3.27000")
        return ("complete", TD.loss(pt, K))
    w = world(tmp_path, monkeypatch, scenario=scenario)
    end = [x for x in w.record() if x.get("point") == "muonw_95_524288" and x["kind"] == "point_end"]
    assert end[-1]["state"] == "identified"  # the driver's decide, without 3-2's slots
    _, res, _ = fit(w, repo)
    p = point(res, "muonw_95_524288")
    assert p["state"] == FIT.UNFIT  # with them
    assert "driverのdecideの状態 identified が主の状態と違う（driverのdecideは3-2の枠を入れない）" in p["marks"]
    assert p["last_point_end"]["state"] == "identified" and set(p["last_point_end"]["why"]) == {"state", "rule"}
    assert p["job_end"] == "done"
    assert not any("decide" in m for m in point(res, "muon1_95_131072")["marks"])


# ----------------------------------------------------------------------------- 5: Fieller and the recorded fields

def test_5_the_fit_and_the_recorded_fields_are_fit_batchs(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    _, res, out = fit(w, repo)
    checked = 0
    for p in res["points"]:
        if p["state"] != FIT.IDENT:
            continue
        led = [json.loads((w.ledger_dir / f"{r['run_id']}.json").read_text()) for r in w.runs()
               if r["point"] == p["point"]]
        pts = sorted([dict(K=x["train_steps"], L=float(x["final_val_loss_text"]), run_id=x["run_id"]) for x in led],
                     key=lambda d: (d["K"], d["run_id"]))
        fit_, rec = SF.fit_batch(pts)
        assert (p["alpha"], p["beta_hat"], p["kstar"], p["kstar_low"], p["kstar_high"], p["se_ln_kstar"]) == (
            rec["alpha"], rec["beta"], rec["kstar"], rec["kstar_low"], rec["kstar_high"], rec["se_ln_kstar"])
        assert (p["resid_sigma"], p["outliers"], p["kstar_window"], p["residuals"]) == (
            rec["resid_sigma"], rec["outliers"], rec["kstar_window"], rec["residuals"])
        assert p["kstar_3p29"] == rec["side"].get("3.29", {}).get("kstar")
        checked += 1
    assert checked == 10
    header = (out / "t12s33_kstar.csv").read_text().splitlines()[0].split(",")
    assert header == list(FIT.KSTAR_COLS)


# ----------------------------------------------------------------------------- 6: the bootstrap

def full(tmp_path, monkeypatch, scenario=None):
    return world(tmp_path, monkeypatch, labels=tuple(PL.JOBS), scenario=scenario)


def test_6_the_families_draw_one_matrix_each_in_the_order_of_the_runs(tmp_path, monkeypatch, frozen_files, repo):
    w = full(tmp_path, monkeypatch, scenario=loss_scaled({"muon1": 1.1}))
    _, res, _ = fit(w, repo)
    led = {r["run_id"]: json.loads((w.ledger_dir / f"{r['run_id']}.json").read_text())
           for j in (f"3000000{i}" for i in range(1, 7)) for r in w.runs(j)}

    def key(x):
        return (PL.METHODS.index(x["cmp_method"]), {"q95": 0, "q975": 1, "q929": 2}[x["test"]], x["batch_tokens"],
                x["train_steps"], x["run_id"])
    cols = [x["run_id"] for x in sorted(led.values(), key=key)]
    assert {f: (b["seed"], b["n"], b["columns"]) for f, b in res["bootstrap"].items()} == {
        f: (s, NB, cols) for f, s in FIT.SEEDS.items()}
    import csv
    with open(tmp_path / "out0" / "t12s33_runs.csv", newline="") as f:
        table = list(csv.DictReader(f))
    assert [r["run_id"] for r in table if r["counted"] == "True"] == cols  # the run table's order

    def kstars(family, pt):
        noise = np.random.default_rng(FIT.SEEDS[family]).normal(0.0, P.SIGMA, size=(NB, len(cols)))
        mine = [x for x in led.values() if (x["cmp_method"], x["test"], x["batch_tokens"]) == pt]
        f = P.ols([dict(K=x["train_steps"], L=float(x["final_val_loss_text"])) for x in mine])
        x = np.log([m["train_steps"] for m in mine])
        y = np.array([f.at(m["train_steps"]) for m in mine]) + noise[:, [cols.index(m["run_id"]) for m in mine]]
        b = ((y - y.mean(axis=1, keepdims=True)) * (x - x.mean())).sum(axis=1) / ((x - x.mean()) ** 2).sum()
        a = y.mean(axis=1) - b * x.mean()
        return np.where(b < 0, np.exp((P.TARGET - a) / b), np.nan)
    k = {b: kstars("A", ("muonw", "q95", b)) for b in (131072, 262144, 524288)}
    cond = next(c for c in res["conditions"] if (c["method"], c["beta"]) == ("muonw", "95"))
    for (b, b2), row in zip(((131072, 262144), (262144, 524288)), cond["r"][:2]):
        assert row["interval"] == list(np.percentile(k[b2] / k[b], [2.5, 97.5]))  # 1/2x's draws in both: one matrix
    kb = {m: kstars("B", (m, "q95", 524288)) for m in ("muonw", "muon1")}
    wd = res["comparisons"]["WD"]["ratio"][2]
    assert wd["interval"] == list(np.percentile(kb["muon1"] / kb["muonw"], [2.5, 97.5]))
    kc = {t: kstars("C", ("muonh", t, 131072)) for t in ("q95", "q929")}
    mom = res["momentum"]["muonh"]["ratio"]["929"][0]
    assert mom["interval"] == list(np.percentile(kc["q929"] / kc["q95"], [2.5, 97.5]))
    kd = {b: kstars("D", ("muon2", "q975", b)) for b in (524288, 2097152)}
    r14 = next(x for x in res["r14"] if (x["method"], x["beta"]) == ("muon2", "975"))["r14"]
    assert r14["interval"] == list(np.percentile(kd[2097152] / kd[524288], [2.5, 97.5]))


def fake_states(spec):
    """{Point: state} and the columns from {Point: [(K, L)]}; every point with two K or more is fitted."""
    st, cols = {}, []
    for pt, kl in spec.items():
        rs = [dict(point=pt, K=k, L=v, run_id=f"{pt.name}_{i}", counted=True) for i, (k, v) in enumerate(kl)]
        cols += rs
        st[pt] = FIT.fit_point(pt, rs, P.SIGMA)
    return st, sorted(cols, key=FIT.run_key)


def test_6_failed_draws_are_counted_and_marked_above_2_5_percent():
    # two points just identified (|beta| / se(beta) about 2.1): each draw's beta >= 0 about 1.7% of the time, the pair
    # fails when either does
    a, b = PL.Point("muonw", "95", 131072), PL.Point("muonw", "95", 262144)
    st, cols = fake_states({a: [(10000, 3.2820), (12000, 3.2781)], b: [(5000, 3.2820), (6000, 3.2781)]})
    assert st[a]["state"] == st[b]["state"] == FIT.IDENT
    fam = FIT.family(FIT.SEEDS["A"], P.SIGMA, 4000, cols, st)
    na, nb = int(np.sum(np.isnan(fam[a][0]))), int(np.sum(np.isnan(fam[b][0])))
    assert 0 < na < 0.025 * 4000 and 0 < nb < 0.025 * 4000
    assert list(np.isnan(fam[a][0])) == list(fam[a][2]) and list(np.isnan(fam[b][0])) == list(fam[b][2])
    states_all = {pt: (st.get(pt) or dict(state=FIT.TIME)) for pt in [PL.Point("muonw", "95", x) for x in PL.BATCHES]}
    row = FIT.pair_rows("muonw", "95", states_all, fam, 4000)[0]
    assert row["failed"] == int(np.sum(np.isnan(fam[a][0]) | np.isnan(fam[b][0]))) > 0.025 * 4000
    assert row["failed_mark"] is True and row["n_ok"] + row["failed"] == 4000
    assert row["failed_fraction"] == row["failed"] / 4000


@pytest.mark.parametrize("n", [7, 40, 41, 400, 9876, 10000])
def test_6_intervals_with_infinite_values(n):
    rng = np.random.default_rng(n)
    v = rng.normal(size=n)
    assert FIT.interval(v) == tuple(np.percentile(v, [2.5, 97.5]))
    assert (FIT._at(np.sort(v), 0.025, False), FIT._at(np.sort(v), 0.975, True)) == tuple(np.percentile(v, [2.5,
                                                                                                          97.5]))
    w = np.sort(v)
    w[-max(1, n // 20):] = np.inf  # the top 5%: the upper end takes the outer, +inf
    lo, hi = FIT.interval(w)
    assert hi == math.inf and lo == np.percentile(v, 2.5)
    w = np.sort(np.abs(v))
    w[:max(2, n // 10)] = 0.0  # 10% zeros (B^ at R14 >= 1) and a +inf at the top
    w[-1] = np.inf
    lo, hi = FIT.interval(w)
    assert lo == 0.0 and (hi == math.inf) == ((n - 1) * 0.975 > n - 2)
    w = np.full(n, np.inf)
    assert FIT.interval(w) == (math.inf, math.inf)


def test_6_one_neighbour_infinite_and_no_interval():
    v = np.array([1.0, 2.0, 3.0, np.inf])  # 97.5%: between 3 and +inf, the outer; 2.5%: between 1 and 2
    assert FIT.interval(v) == (1.0 + 0.075 * 1.0, math.inf)
    s = FIT.summary(np.array([1.0, 2.0]), np.array([False, False]), 2)
    assert s["interval"] is None and s["failed"] == 2 and s["failed_mark"] is True


# ----------------------------------------------------------------------------- 7: the measured CBS

def rows(*spec):
    out = []
    for (b, _), x in zip(FIT.PAIRS, spec):
        if x is None:
            out.append(dict(pair=SF.r_name(b), b=b, out=False, r=None, interval=None, reason=f"{P.b_text(b)}x 未同定"))
        else:
            out.append(dict(pair=SF.r_name(b), b=b, out=True, r=x[0], interval=None if x[1] is None else list(x[1]),
                            reason=None))
    return out


OK = (0.5, (0.45, 0.55))


@pytest.mark.parametrize("spec,case,status,pair,straddle,reference", [
    ((None, OK, (0.7, (0.65, 0.75)), OK), 1, "決まらない（小さいバッチの組が欠けている）", None, [], ["r(1)"]),
    ((None, OK, OK, OK), 1, "決まらない（小さいバッチの組が欠けている）", None, [], []),
    ((OK, (0.7, (0.65, 0.75)), None, None), 2, "決まる", "r(1/2)", [], []),
    (((0.5, (0.4, 0.62)), (0.7, (0.65, 0.75)), OK, OK), 2, "誤差の範囲で決まらない", "r(1/2)", ["r(1/4)"], []),
    (((0.5, None), (0.7, (0.65, 0.75)), OK, OK), 2, "誤差の範囲で決まらない（区間が作れない組がある）", "r(1/2)",
     [], []),  # revision 1: a pair without an interval is in no_interval only
    (((0.7, (0.61, 0.8)), None, OK, OK), 2, "決まる", "r(1/4)", [], []),
    ((OK, (0.55, (0.5, 0.65)), None, (0.9, (0.8, 1.0))), 3, "決まらない（r(1/2)より上の組が欠けている）", None,
     ["r(1/2)"], ["r(2)"]),
    ((OK, None, (0.9, (0.8, 1.0)), (0.7, (0.6, 0.8))), 3, "決まらない（r(1/4)より上の組が欠けている）", None, [],
     ["r(1)", "r(2)"]),
    ((OK, OK, OK, OK), 4, "測った範囲（4×まで）で0.6を超えない", None, [], []),
    ((OK, OK, (0.58, (0.5, 0.6)), OK), 4, "誤差の範囲で決まらない", None, ["r(1)"], [])])
def test_7_the_four_cases(spec, case, status, pair, straddle, reference):
    c = FIT.cbs(rows(*spec))
    assert (c["case"], c["status"], c["pair"], c["straddle"], c["reference"]) == (case, status, pair, straddle,
                                                                                  reference)
    if case == 3:
        assert c["below"].endswith("までの組は0.6以下") and c["text"].startswith(status)


def test_7_line_780_a_later_pair_spans_while_the_main_result_is_determined():
    r = rows((0.7, (0.65, 0.75)), (0.9, (0.55, 1.2)), (0.5, (0.45, 0.62)), OK)
    c = FIT.cbs(r)
    assert (c["case"], c["status"], c["pair"]) == (2, "決まる", "r(1/4)")
    flags, sentence = FIT.todo8_flags(r, c)
    assert flags == ["r(1/2)", "r(1)"] and "TODO8の形の印" in sentence
    c2 = FIT.cbs(rows((0.5, (0.45, 0.62)), (0.7, (0.65, 0.75)), OK, OK))
    assert FIT.todo8_flags(rows((0.5, (0.45, 0.62)), (0.7, (0.65, 0.75)), OK, OK), c2) == (["r(1/4)"], None)


def test_7_secondary_and_s6():
    r = rows((0.5, (0.5, 0.6)), (0.55, (0.501, 0.6)), (0.45, (0.4, 0.4999)), (0.45, (0.4, 0.5)))
    assert FIT.secondary(r) == ["r(1/2)"]  # above 0.5, strictly
    st = {}
    for b in PL.BATCHES:
        pt = PL.Point("muonh", "95", b)
        st[pt] = dict(state=FIT.IDENT, kstar=1000.0 * b / PL.X1, low=900.0, high=1100.0)
    runs = [dict(point=PL.Point("muonh", "95", 524288), counted=True, handle="(job 1, serial 001)")]
    s6 = FIT.s6_rows("muonh", "95", r, st, runs)
    assert [x["pair"] for x in s6] == ["r(1)"]  # below 0.5, strictly
    one = s6[0]["batches"]
    assert one[0]["kstar_over_dang_steps"] == 1000.0 / 3250 and one[1]["kstar_over_dang_steps"] == 2000.0 / 1625
    assert one[0]["handles"] == ["(job 1, serial 001)"] and s6[0]["r_interval_width"] == 0.4999 - 0.4
    s6h = FIT.s6_rows("muonh", "95", rows(OK, (0.45, (0.4, 0.49)), OK, OK), st, [])
    assert s6h[0]["batches"][0]["note"] == "このバッチの長さはDangらの表の値でない（計画の値）"  # 1/2x of pair h


# ----------------------------------------------------------------------------- 8: the comparisons

@pytest.mark.parametrize("iv,point,band,zero,want", [
    ([0.99, 1.02], 1.005, (0.993, 1.007), 1.0, ("区別できない", None)),
    ([1.0, 1.02], 1.01, (0.993, 1.007), 1.0, ("区別できない", None)),  # 1 at the end of the interval
    ([1.001, 1.01], 1.007, (0.993, 1.007), 1.0, ("区別できるが格子の偏りの範囲", None)),  # the band's end
    ([1.001, 1.01], 1.0071, (0.993, 1.007), 1.0, ("区別できる", "帯の上")),
    ([0.9, 0.995], 0.993, (0.993, 1.028), 1.0, ("区別できるが格子の偏りの範囲", None)),
    ([0.9, 0.995], 0.9929, (0.993, 1.028), 1.0, ("区別できる", "帯の下")),
    ([-0.01, -0.001], -0.007, (-0.007, 0.007), 0.0, ("区別できるが格子の偏りの範囲", None)),
    ([-0.01, 0.0], -0.005, (-0.007, 0.007), 0.0, ("区別できない", None)),
    (None, 1.5, (0.993, 1.007), 1.0, ("区別できない（区間なし）", None))])
def test_8_the_three_states_and_the_ends_of_the_band(iv, point, band, zero, want):
    assert FIT.state_of(iv, point, band, zero) == want


def ratio(batch, state, direction=None):
    return dict(batch=batch, state=state, direction=direction)


@pytest.mark.parametrize("ratios,want", [
    ([ratio(131072, "区別できる", "帯の上"), ratio(524288, "区別できる", "帯の上"), ratio(2097152, "区別できない")],
     "WDの効果（帯の上）"),
    ([ratio(131072, "区別できる", "帯の下"), ratio(524288, "出ない"), ratio(2097152, "区別できる", "帯の下")],
     "WDの効果（帯の下）"),
    ([ratio(131072, "区別できる", "帯の上"), ratio(524288, "区別できる", "帯の上"),
      ratio(2097152, "区別できる", "帯の下")], "バッチによって向きが変わる"),
    ([ratio(131072, "区別できる", "帯の上"), ratio(262144, "区別できる", "帯の上"), ratio(524288, "区別できない")],
     None),  # 1/2x is not a tested batch
    ([ratio(131072, "区別できる", "帯の上"), ratio(524288, "区別できるが格子の偏りの範囲"),
      ratio(2097152, "区別できる", "帯の下")], None)])
def test_8_the_sentence_of_the_effect(ratios, want):
    assert FIT.effect("WD", ratios) == want


def test_8_a_how_that_is_not_line_694s_stops(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    t = json.loads(w.files[PL.LR_TABLE])
    for e in t["entries"]:
        if (e["method"], e["beta"], e["batch"]) == ("muon1", "95", 131072):
            e["how"] = "interpolated"
    with pytest.raises(FIT.Stopped, match=r"^the lr table's how is not todo12.md 694's at muon1_95_131072$"):
        fit(w, repo, git_show=lambda c, p: json.dumps(t).encode() if p == PL.LR_TABLE else w.files[p])
    table = {pt: dict(how=FIT.expected_how(*pt)) for pt in FIT.all_points()}
    FIT.check_table(table)
    table[PL.Point("muonh", "95", 2097152)] = dict(how="from_beta")
    with pytest.raises(FIT.Stopped, match="muonh_95_2097152"):
        FIT.check_table(table)


def test_8_the_comparisons_end_to_end(tmp_path, monkeypatch, frozen_files, repo):
    w = full(tmp_path, monkeypatch, scenario=loss_scaled({"muon1": 1.2}))
    _, res, _ = fit(w, repo)
    wd, hb = res["comparisons"]["WD"], res["comparisons"]["Hyperball"]
    assert [x["state"] for x in wd["ratio"]] == ["区別できる"] * 5 and wd["effect"] == "WDの効果（帯の上）"
    assert all(abs(x["value"] - 1.2) < 0.01 for x in wd["ratio"]) and wd["items"] == 9 and wd["items_compared"] == 9
    assert [x["state"] for x in hb["ratio"]] == ["区別できない"] * 5 and hb["effect"] is None
    assert all(x["state"] == "区別できない" for x in wd["r_difference"])  # the same r(b)
    assert "約27〜52%" in wd["multiple_comparison"] and "約17〜37%" in hb["multiple_comparison"]
    assert set(wd["cbs"]) == {"muonw", "muon1"}
    mom = res["momentum"]["muon1"]["ratio"]["975"]
    assert all(x["includes_1"] for x in mom) and "判定ではない" in res["momentum"]["muon1"]["note"]


# ----------------------------------------------------------------------------- 9: R14, B^, rho_meas, b_c

def test_9_b_hat_and_the_divisions():
    assert list(FIT.b_hat([0.2, 0.25, 0.5, 1.0, 1.2])) == [math.inf, math.inf, 2.0, 0.0, 0.0]
    inf = math.inf
    q, u = FIT.divide([inf, 0, inf, 2, 2, 0, inf, 0, 6], [inf, 0, 2, inf, 0, 2, 0, inf, 3])
    assert list(q) == [1.0, 1.0, inf, 0.0, inf, 0.0, inf, 0.0, 2.0]
    assert list(u) == [True, True] + [False] * 7


def test_9_ratios_out_and_out_of_range_and_the_undefined_draws():
    na, oor = dict(value=FIT.NA, reason="a"), dict(value=FIT.OUT_OF_RANGE)
    assert FIT.ratio_of(oor, na, None, None, 4, "975") == dict(value=FIT.NA, reason="基準のβの側（0.95）：a")
    assert FIT.ratio_of(oor, dict(value=2.0), None, None, 4, "975")["value"] == FIT.OUT_OF_RANGE  # 出ない first
    a = (np.array([math.inf, 0.0, 3.0, 1.0]), np.array([True, True, True, False]))
    b = (np.array([math.inf, 0.0, 1.5, 2.0]), np.array([True, True, True, True]))
    out = FIT.ratio_of(dict(value=3.0), dict(value=1.5), a, b, 4, "929")
    assert out["value"] == 2.0 and out["undefined_counted_as_1"] == 2 and out["n_ok"] == 3 and out["failed"] == 1
    assert out["includes_1"] is True


def test_9_b_c_by_interpolation_and_its_draws():
    assert FIT.interp_bc(2, 0.5, 0.7) == 2 ** (math.log2(262144) + 0.5)
    pts = {}
    n = 6
    # draws: 0 r(1/4) > 0.6; 1 r(1/2); 2 none above, all 4 pairs out; 3 a K* missing; 4 r(1); 5 r(2)
    r = {131072: [0.7, 0.5, 0.5, 0.5, 0.5, 0.5], 262144: [0.5, 0.65, 0.5, 0.5, 0.5, 0.5],
         524288: [0.5, 0.5, 0.5, 0.5, 0.8, 0.5], 1048576: [0.5, 0.5, 0.5, 0.5, 0.5, 0.9]}
    k = {131072: np.full(n, 10000.0)}
    for b, b2 in FIT.PAIRS:
        k[b2] = k[b] * np.array(r[b])
    k[524288][3] = np.nan
    for b in PL.BATCHES:
        pts[PL.Point("muonw", "95", b)] = (k[b], None, None, k[b])
    rw = [dict(x, method="muonw", beta="95") for x in rows(OK, OK, OK, OK)]
    d = FIT.bc_draws(rw, pts, n)
    # by hand: log2 b = 17 + (0.6 - 0.5) / (0.65 - 0.5) = 17 + 2/3; 18 + 0.1 / 0.3 = 18 + 1/3; 19 + 0.1 / 0.4 = 19.25
    assert d[0] == 0.0 and d[1] == pytest.approx(2 ** (17 + 2 / 3), rel=1e-12) and d[2] == math.inf
    assert math.isnan(d[3]) and d[4] == pytest.approx(2 ** (18 + 1 / 3), rel=1e-12)
    assert d[5] == pytest.approx(2 ** 19.25, rel=1e-12)
    rw[2]["out"] = False  # r(1) missing: the draws that do not pass 0.6 before it fail
    d = FIT.bc_draws(rw, pts, n)
    assert d[0] == 0.0 and d[1] == pytest.approx(2 ** (17 + 2 / 3), rel=1e-12) and all(math.isnan(x) for x in d[2:])


def test_9_r14_rows_with_out_of_range_and_the_order_of_out_and_out_of_range(tmp_path):
    st, fam = {}, {}
    kst = {131072: 8000.0, 262144: 4000.0, 524288: 1000.0, 1048576: 400.0, 2097152: 200.0}
    by_method = {"muonh": {**kst, 262144: 7200.0},  # r(1/4) = 0.9: b_c out of range below
                 "muon1": {**kst, 524288: 2800.0}}  # r(1/4) 0.5, r(1/2) 0.7: b_c interpolated
    for m in PL.METHODS:
        for beta in PL.BETAS:
            for b in PL.BATCHES:
                pt = PL.Point(m, beta, b)
                ident = not (m == "muon2" and beta == "975" and b == 2097152)
                kb = by_method.get(m, kst)[b]
                st[pt] = dict(state=FIT.IDENT if ident else FIT.UNIDENT, kstar=kb, low=1.0, high=2.0)
                k = np.full(NB, kb)
                k[:30] *= 1.3 if b == 2097152 else 1.0  # R14 0.26 in 30 draws
                fam[pt] = (k, None, None, k)
    rows_a = {(m, beta): FIT.pair_rows(m, beta, st, fam, NB) for m in PL.METHODS for beta in PL.BETAS}
    cbs_of = {k: FIT.cbs(v) for k, v in rows_a.items()}
    out = FIT.r14_rows(st, fam, rows_a, cbs_of, NB)
    row = out[("muonw", "95")]
    assert row["r14"]["value"] == 0.2 and row["b_hat"]["value"] == FIT.OUT_OF_RANGE
    assert row["b_hat"]["interval"][1] == math.inf and row["b_hat"]["reason"] == "R14の点推定が(1/4, 1)の外"
    assert row["b_c"]["value"] == FIT.OUT_OF_RANGE and row["b_c"]["side"] == "上"  # r(b) 0.5, 0.25, 0.4, 0.5
    r975 = out[("muonw", "975")]
    assert r975["rho_meas"]["value"] == FIT.OUT_OF_RANGE and r975["rho_meas"]["undefined_counted_as_1"] == NB - 30
    assert r975["b_c_ratio"]["value"] == FIT.OUT_OF_RANGE and r975["b_c_ratio"]["includes_1"] is True
    m2 = out[("muon2", "975")]
    assert m2["r14"]["value"] == FIT.NA and m2["rho_meas"]["value"] == FIT.NA and m2["marks"] == [
        "4×のLRがβから移した値"]
    assert cbs_of[("muon2", "975")]["case"] == 3 and m2["b_c"]["value"] == FIT.NA and "interval" not in m2["b_c"]
    assert m2["b_c_ratio"]["value"] == FIT.NA and "interval" not in m2["b_c_ratio"]
    h = out[("muonh", "975")]
    assert out[("muonh", "95")]["b_c"]["value"] == FIT.OUT_OF_RANGE and out[("muonh", "95")]["b_c"]["side"] == "下"
    assert h["b_c_ratio"]["value"] == FIT.OUT_OF_RANGE and h["b_c_ratio"]["undefined_counted_as_1"] == NB  # 0 / 0
    assert out[("muon1", "95")]["b_c"]["value"] == FIT.interp_bc(1, 0.5, 0.7) == 2 ** (math.log2(131072) + 0.5)
    assert out[("muon1", "975")]["b_c_ratio"]["value"] == 1.0
    text = json.dumps(FIT.clean(list(out.values())), allow_nan=False)
    assert '"+inf"' in text


# ----------------------------------------------------------------------------- 10: 3-2 and sigma

def s32_runs(spec):
    out = []
    for m, Ls in spec.items():
        for i, v in enumerate(Ls):
            out.append(dict(point=PL.Point(m, "95", PL.X1), slot=("F", "S2", "S3")[i], counted=True, L=v,
                            L_text=f"{v:.5f}", handle=f"(job 1, serial {i:03d})", K=3250, run_id=f"{m}{i}"))
    return out


def test_10_the_test_of_3_2_with_n_3_2_1_0():
    r = s32_runs({"muonw": [3.2780, 3.2790, 3.2800], "muon1": [3.2830, 3.2850], "muonh": [3.2770]})
    out = FIT.s32(r)
    m = out["methods"]
    assert (m["muonw"]["n"], m["muon1"]["n"], m["muonh"]["n"], m["muon2"]["n"]) == (3, 2, 1, 0)
    assert m["muonw"]["sd"] == pytest.approx(0.001) and m["muonh"]["sd"] is None and m["muon2"]["mean"] == FIT.NA
    assert m["muon1"]["marks"] == ["nが3でない（2）"] and m["muonw"]["marks"] == []
    wd = out["comparisons"]["WD"]
    assert wd["value"] == pytest.approx(abs(3.2840 - 3.2790) / math.sqrt(1 / 3 + 1 / 2))
    assert wd["verdict"] == "区別できる" and wd["marks"]
    assert out["comparisons"]["Hyperball"] == dict(value=FIT.NA, reason="muon2のnが0")
    r3 = s32_runs({"muonw": [3.2780, 3.2790, 3.2800], "muon1": [3.2810, 3.2820, 3.2830]})
    # n = 3: |difference| / sqrt(2/3) >= 0.004, |difference| about 0.00327 (todo12.md 814)
    assert FIT.s32(r3)["comparisons"]["WD"]["verdict"] == "区別できない"
    r4 = s32_runs({"muonw": [3.2780, 3.2790, 3.2800], "muon1": [3.2823, 3.2823, 3.2823]})
    assert FIT.s32(r4)["comparisons"]["WD"]["verdict"] == "区別できる"
    one = s32_runs({"muonw": [3.2780], "muon1": [3.2850]})
    assert FIT.s32(one)["comparisons"]["WD"]["value"] == pytest.approx(0.007 / math.sqrt(2))


@pytest.mark.parametrize("dof,lo,hi", [(8, 2.1797, 17.5345), (1, 0.000982, 5.0239), (2, 0.0506, 7.3778),
                                       (4, 0.4844, 11.1433), (10, 3.2470, 20.4832), (20, 9.5908, 34.1696)])
def test_10_the_points_of_chi2(dof, lo, hi):
    assert FIT.chi2_point(0.975, dof) == pytest.approx(lo, rel=1e-3, abs=1e-6)
    assert FIT.chi2_point(0.025, dof) == pytest.approx(hi, rel=1e-4)


def test_10_sigma_hat_and_its_interval():
    r = s32_runs({"muonw": [3.2780, 3.2790, 3.2800], "muon1": [3.2830, 3.2850]})
    a = PL.Point("muonw", "975", 131072)
    b = PL.Point("muonw", "95", PL.X1)
    st, _ = fake_states({a: [(10000, 3.2900), (13000, 3.2790), (16000, 3.2720)], b: [(3250, 3.28)]})
    st[PL.Point("muonw", "929", 131072)] = FIT.fit_point(PL.Point("muonw", "929", 131072), [
        dict(K=10000, L=3.29, run_id="x"), dict(K=13000, L=3.27, run_id="y")], P.SIGMA)  # 2 runs: not used
    out = FIT.sigma_hat(r, st)
    rss = sum(e["residual"] ** 2 for e in st[a]["record"]["residuals"])
    ss = 2 * 0.001 ** 2 + (0.002 ** 2) / 2 + rss
    assert out["dof"] == 2 + 1 + 1 and out["points"] == [a.name]
    assert out["value"] == pytest.approx(math.sqrt(ss / 4))
    assert out["interval"] == pytest.approx([math.sqrt(ss / FIT.chi2_point(0.025, 4)),
                                             math.sqrt(ss / FIT.chi2_point(0.975, 4))])
    assert FIT.sigma_hat([], {})["value"] == FIT.NA


def test_10_the_tables_at_sigma_hat_and_their_differences(tmp_path, monkeypatch, frozen_files, repo):
    def scenario(env, pt, K):
        L = float(TD.loss(pt, K)) + (0.012 if env["CMP_SEED"] == "2" else -0.012 if env["CMP_SEED"] == "3" else 0)
        return ("complete", f"{L:.5f}")
    w = full(tmp_path, monkeypatch, scenario=scenario)
    _, res, _ = fit(w, repo)
    sig = res["sigma"]
    assert sig["dof"] == 8 and sig["interval"][0] > P.SIGMA
    tab = res["sigma_hat_tables"]
    assert tab["sigma"] == sig["value"] and tab["differences"]
    kinds = {d["what"] for d in tab["differences"]}
    assert kinds <= {"点の状態", "実測CBSの場合・状態・組", "副の組", "S6の組", "比べ方の状態", "効果の文"} | {
        f"{q}の「出ない」「範囲の外」" for q in ("r14", "b_hat", "rho_meas", "b_c", "b_c_ratio")} | {
        "rho_measの区間が1を含むか", "b_c_ratioの区間が1を含むか"}  # revision 1: no difference of values
    assert "点の状態" in kinds
    assert res["sigma"]["value"] > P.SIGMA and res["n_boot"] == NB and res["sigma"] is not None
    assert res["points"][0]["kstar_low"] is not None  # the main table stays at sigma 0.0013
    _, res2, _ = fit(full(tmp_path / "b", monkeypatch), repo)
    assert res2["sigma_hat_tables"] is None and res2["sigma"]["value"] == 0.0


# ----------------------------------------------------------------------------- 11: the marks and the four files

@pytest.mark.parametrize("marks,why", [
    ([dict(kind="区分C", points=["muonw_95_524288"], text="t", source="改定14")], "unknown kind"),
    ([dict(kind="区分B", points=["muonx_95_524288"], text="t", source="改定14")], "unknown point: muonx_95_524288"),
    ([dict(kind="区分B", points=[], text="t", source="改定14")], "unknown point"),
    ([dict(kind="区分B", points=["muonw_95_524288"], text="t")], "does not have kind, points, text and source"),
    ("x", "is not {\"marks\": [...]}")])
def test_11_the_list_of_marks_stops_on_an_unknown_kind_or_point(tmp_path, monkeypatch, frozen_files, repo, marks,
                                                                 why):
    w = world(tmp_path, monkeypatch)
    (repo / FIT.MARKS).write_text(json.dumps(dict(marks=marks), ensure_ascii=False) + "\n")
    commit(repo)
    with pytest.raises(FIT.Stopped, match=re.escape(why)):
        fit(w, repo)


def test_11_a_mark_of_the_list_and_the_four_files(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    (repo / FIT.MARKS).write_text(json.dumps(dict(marks=[
        dict(kind="誤りで走らせ直した（3-2・3-3の誤り）", points=["muonw_95_524288", "muon2_929_131072"], text="t",
             source="改定14")]), ensure_ascii=False) + "\n")
    commit(repo)
    lines, res, out = fit(w, repo)
    want = "誤りで走らせ直した（3-2・3-3の誤り）：t（改定14）"
    assert want in point(res, "muonw_95_524288")["marks"] and want in point(res, "muon2_929_131072")["marks"]
    assert sorted(p.name for p in out.iterdir()) == sorted(FIT.OUT_FILES)
    text = {(c["method"], c["beta"]): c["cbs"]["text"] for c in res["conditions"]}
    assert lines[:12] == [f"{m} β0.{b}: {text[(m, b)]}" for m in PL.METHODS for b in PL.BETAS]
    import hashlib
    assert lines[12:] == [f"{n} {hashlib.sha256((out / n).read_bytes()).hexdigest()}" for n in FIT.OUT_FILES]

    def no_constants(x):
        raise AssertionError(x)
    for name in ("t12s33_result.json", "t12s33_q2_input.json"):
        json.loads((out / name).read_text(), parse_constant=no_constants)
    q2 = json.loads((out / "t12s33_q2_input.json").read_text())
    assert [(c["method"], c["beta"]) for c in q2["conditions"]] == [(m, b) for m in PL.METHODS for b in PL.BETAS]
    assert set(q2["conditions"][1]) >= {"r14", "b_hat", "b_c", "rho_meas", "b_c_ratio", "cbs", "marks"}
    assert (out / "t12s33_runs.csv").read_text().splitlines()[0].split(",") == list(FIT.RUN_COLS)
    assert len((out / "t12s33_kstar.csv").read_text().splitlines()) == 61
    assert set(res["inputs_sha256"]) >= {FIT.MARKS, *(str(p) for p in w.plan_dir.glob("*.jsonl"))}
    assert res["head"] == git(repo, "rev-parse", "HEAD").stdout.strip() and res["generated_at"] == AFTER.isoformat()
    with pytest.raises(FIT.Refused, match="not an empty directory"):  # never over the files
        fit(w, repo, out=out)
    assert FIT.clean({"a": [math.inf, np.float64(2.0), (1, np.int64(3))]}) == {"a": ["+inf", 2.0, [1, 3]]}


# ----------------------------------------------------------------------------- 12: the lr table of the repository

def test_12_the_repositorys_lr_table_has_line_694s_how_and_the_tested_batches():
    sel = (REPO / PL.SELECT_COPY).read_bytes()
    table = PL.check_lr_table(json.loads((REPO / PL.LR_TABLE).read_bytes()), json.loads(sel))
    assert PL.sha256_bytes(sel) == PL.SELECT_SHA256 and len(table) == 60
    assert [pt.name for pt, row in table.items() if row["how"] != FIT.expected_how(*pt)] == []
    for m in PL.METHODS:
        for b in FIT.TESTED:
            assert table[PL.Point(m, PL.BASE_BETA, b)]["how"] == "tested"
    FIT.check_table(table)  # the two stops of sec. 6 and 9 do not happen with it
    assert subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", FIT.FROZEN_COMMIT, "--", PL.SELECT_COPY,
                           PL.LR_TABLE]).returncode == 0


# ----------------------------------------------------------------------------- the check inputs (sec. 1)

def test_check_inputs_reads_the_check_jobs_runs_only(tmp_path, monkeypatch, frozen_files, repo):
    w = TD.check_world(tmp_path, monkeypatch)
    assert w.run(mode="check", label="check") == 0
    lines, res, out = fit(w, repo)
    assert lines[0] == "check inputs" and len(lines) == 1 + 12 + 4
    assert all(x.endswith("出ない（check inputs）") for x in lines[1:13])
    assert res["mode"] == "check inputs" and res["conditions"] == dict(value=FIT.NA, reason="check inputs")
    assert states(res) == {"muonw_95_524288": FIT.CENS, "muonh_95_524288": FIT.TIME}
    assert point(res, "muonw_95_524288")["side"] == FIT.UPPER
    unused = res["unused_runs"]
    assert [(u["point"], u["after_outcome"]) for u in unused] == [("muonh_95_524288", "time")]
    assert json.loads((out / "t12s33_q2_input.json").read_text()) == dict(value=FIT.NA, reason="check inputs")


# ----------------------------------------------------------------------------- 13: revision 1 (code review 1)

def synthetic_runs(kstar_of):
    """Two counted runs per point (K* x 0.95 and x 1.05, L on the line of slope -0.15) for the 60 points."""
    runs = []
    for pt in FIT.ordered(FIT.all_points()):
        k = kstar_of(pt)
        for i, K in enumerate((round(k * 0.95), round(k * 1.05))):
            runs.append(dict(point=pt, K=K, L=3.28 + 0.15 * math.log(k / K), run_id=f"{pt.name}_{i}", counted=True,
                             handle=f"(job 1, serial {len(runs) + 1:03d})", slot="F" if i == 0 else "K1"))
    return sorted(runs, key=FIT.run_key)


KSTAR = {131072: 13600, 262144: 6800, 524288: 3400, 1048576: 1700, 2097152: 1330}


def by_hand(led_runs, cols, seed, sigma, pt, n=NB):
    """K* per draw of one point, by hand: one draw x run matrix of default_rng(seed), the point's columns."""
    noise = np.random.default_rng(seed).normal(0.0, sigma, size=(n, len(cols)))
    mine = [r for r in led_runs if r["point"] == pt]
    f = P.ols(mine)
    x = np.log([r["K"] for r in mine])
    y = np.array([f.at(r["K"]) for r in mine]) + noise[:, [cols.index(r["run_id"]) for r in mine]]
    b = ((y - y.mean(axis=1, keepdims=True)) * (x - x.mean())).sum(axis=1) / ((x - x.mean()) ** 2).sum()
    a = y.mean(axis=1) - b * x.mean()
    return np.where(b < 0, np.exp((P.TARGET - a) / b), np.nan)


def counted_runs(w):
    out = []
    for j in sorted({p.name.split("_j")[1].split(".")[0] for p in w.plan_dir.glob("*.jsonl")}):
        for r in w.runs(j):
            led = json.loads((w.ledger_dir / f"{r['run_id']}.json").read_text())
            if led.get("status") == "complete":
                out.append(dict(point=PL.point_of(r["point"]), K=led["train_steps"],
                                L=float(led["final_val_loss_text"]), run_id=r["run_id"]))
    return sorted(out, key=FIT.run_key)


def test_13a_k_star_beyond_the_floats_does_not_stop_the_tool():
    pt = PL.Point("muonw", "95", PL.X1)
    one = FIT.fit_point(pt, runs_of(pt, (3000, 3.35000), (4000, 3.34999)), P.SIGMA)  # above only, beta about -3e-5
    assert (one["state"], one["side"]) == (FIT.CENS, FIT.UPPER)
    assert one["kstar_extrapolated"] == math.inf and one["record"]["kstar"] == math.inf
    assert math.isfinite(one["ln_kstar"]) and one["ln_kstar"] > 709 and math.isfinite(one["record"]["se_ln_kstar"])
    assert one["ln_kstar"] == (3.28 - one["alpha"]) / one["beta"] and FIT.OVERFLOW_MARK in one["marks"]
    assert one["record"]["kstar_window"] is None and one["record"]["made_here"]
    assert [round(r["residual"], 12) for r in one["record"]["residuals"]] == [0.0, 0.0]
    both = FIT.fit_point(pt, runs_of(pt, (3000, 3.290000), (3000, 3.279000), (4000, 3.284499), (4000, 3.284500)),
                         P.SIGMA)  # both sides, beta about -1.7e-6: not bounded
    assert (both["state"], both["side"]) == (FIT.UNIDENT, FIT.BOTH) and both["kstar"] == math.inf
    assert math.isfinite(both["se"]) and both["se"] == FIT.safe_se(both["fit"], both["ln_kstar"], P.SIGMA)
    assert both["record"]["resid_sigma"] is not None and len(both["record"]["outliers"]) == 2
    # a Fieller end beyond the floats: not bounded, marked
    far = P.ols([dict(K=100, L=3.72), dict(K=78125, L=3.716)])
    assert far.beta < 0 and far.beta ** 2 * far.sxx > (P.Z * P.SIGMA) ** 2
    assert FIT.safe_fieller(far, P.SIGMA) == (None, True)
    k, ln, left = FIT.safe_kstar(P.ols([dict(K=3000, L=3.2700000), dict(K=4000, L=3.2699999)]))
    assert (k, left) == (0.0, True) and ln < -745  # below: exp gives 0, ln K* is kept
    low = FIT.fit_point(pt, runs_of(pt, (3000, 3.2700000), (4000, 3.2699999)), P.SIGMA)  # fit_batch: log(0)
    assert (low["state"], low["side"], low["kstar_extrapolated"]) == (FIT.CENS, FIT.LOWER, 0.0)
    assert low["record"]["made_here"] and math.isfinite(low["record"]["se_ln_kstar"])
    assert FIT.OVERFLOW_MARK in low["marks"]
    with pytest.raises(ValueError):  # what fit_point catches
        SF.fit_batch([dict(K=3000, L=3.2700000, run_id="a"), dict(K=4000, L=3.2699999, run_id="b")])


def test_13a_a_fieller_end_beyond_the_floats_makes_the_point_unidentified(monkeypatch):
    pt = PL.Point("muonw", "95", PL.X1)
    real = P.Fit.fieller

    def over(self, *a, **k):
        raise OverflowError("math range error")
    monkeypatch.setattr(P.Fit, "fieller", over)
    st = FIT.fit_point(pt, runs_of(pt, (3000, 3.2900), (4000, 3.2700)), P.SIGMA)
    assert st["state"] == FIT.UNIDENT and FIT.FIELLER_MARK in st["marks"] and st["record"]["made_here"]
    monkeypatch.setattr(P.Fit, "fieller", real)
    assert FIT.fit_point(pt, runs_of(pt, (3000, 3.2900), (4000, 3.2700)), P.SIGMA)["state"] == FIT.IDENT


def test_13a_the_tool_runs_through_a_point_whose_k_star_overflows(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch, scenario=lambda env, pt, K: (
        ("complete", "3.35000" if env["CMP_SEED"] == "1" else "3.34999") if pt.name == "muonw_95_131072"
        else ("complete", TD.loss(pt, K))))
    _, res, out = fit(w, repo)
    p = point(res, "muonw_95_131072")
    assert p["state"] == FIT.CENS_MAX and p["kstar_extrapolated"] == "+inf" and FIT.OVERFLOW_MARK in p["marks"]
    assert isinstance(p["ln_kstar"], float) and isinstance(p["side_targets"], dict)
    rows = (out / "t12s33_kstar.csv").read_text()
    assert "+inf" in rows and "inf," not in rows.replace("+inf,", "")


def test_13b_case_3_with_a_pair_without_an_interval_and_the_two_lists():
    c = FIT.cbs(rows((0.5, (0.45, 0.62)), (0.55, None), None, (0.9, (0.8, 1.0))))
    assert (c["case"], c["status"]) == (3, "誤差の範囲で決まらない（区間が作れない組がある）")
    assert (c["straddle"], c["no_interval"], c["reference"]) == (["r(1/4)"], ["r(1/2)"], ["r(2)"])
    assert c["text"] == ("誤差の範囲で決まらない（区間が作れない組がある）。決まらない（r(1/2)より上の組が欠けている）。"
                         "r(1/2)までの組は0.6以下。区間が0.6をまたぐ組：r(1/4)。区間が作れない組：r(1/2)。参考：r(2)")
    assert FIT.cbs(rows((0.5, (0.45, 0.62)), OK, None, None))["status"] == "決まらない（r(1/2)より上の組が欠けている）"
    c2 = FIT.cbs(rows((0.5, (0.45, 0.62)), (0.55, None), (0.7, (0.65, 0.75)), OK))
    assert (c2["case"], c2["straddle"], c2["no_interval"]) == (2, ["r(1/4)"], ["r(1/2)"])
    assert c2["text"] == ("誤差の範囲で決まらない（区間が作れない組がある）。最初に超えた組：r(1)。またいだ組：r(1/4)。"
                          "区間が作れない組：r(1/2)")
    c4 = FIT.cbs(rows(OK, (0.5, None), OK, (0.55, (0.5, 0.61))))
    assert (c4["case"], c4["straddle"], c4["no_interval"]) == (4, ["r(2)"], ["r(1/2)"])
    assert c4["text"].endswith("。またいだ組：r(2)。区間が作れない組：r(1/2)")
    assert FIT.cbs(rows(OK, (0.5, None), OK, OK))["status"] == "誤差の範囲で決まらない（区間が作れない組がある）"
    r = rows(OK, (0.55, None), (0.7, (0.65, 0.75)), OK)
    assert FIT.todo8_flags(r, FIT.cbs(r)) == ([], None)  # the pair without an interval is not in either list


def test_13c_the_reasons_of_the_ratios():
    bh = dict(value=FIT.OUT_OF_RANGE, reason="R14の点推定が(1/4, 1)の外")
    na = dict(value=FIT.NA, reason="muonw_975_2097152 未同定")
    ok = dict(value=2.0)
    assert FIT.ratio_of(ok, bh, None, None, 4, "975") == dict(
        value=FIT.OUT_OF_RANGE, reason="基準のβの側（0.95）：R14の点推定が(1/4, 1)の外")
    assert FIT.ratio_of(bh, bh, None, None, 4, "929")["reason"] == (
        "βの側（0.929）：R14の点推定が(1/4, 1)の外; 基準のβの側（0.95）：R14の点推定が(1/4, 1)の外")
    assert FIT.ratio_of(na, bh, None, None, 4, "975") == dict(value=FIT.NA,
                                                              reason="βの側（0.975）：muonw_975_2097152 未同定")
    low = dict(value=FIT.OUT_OF_RANGE, side="下", reason="r(1/4)の点推定が0.6を超える")
    assert FIT.ratio_of(low, ok, None, None, 4, "975")["reason"] == "βの側（0.975）：r(1/4)の点推定が0.6を超える"
    assert "reason" not in FIT.ratio_of(ok, ok, None, None, 4, "975")


def kstar_scaled(scale):
    """TD.loss with K* times scale[(method, beta, batch)] (1 if not named)."""
    def loss(pt, K):
        k = KSTAR[pt.batch] * scale.get((pt.method, pt.beta, pt.batch), 1)
        return f"{3.28 + 0.15 * (math.log(k) - math.log(K)):.5f}"
    return lambda env, pt, K: ("complete", loss(pt, K))


def test_13d_the_input_of_q2(tmp_path, monkeypatch, frozen_files, repo):
    w = full(tmp_path, monkeypatch, scenario=kstar_scaled({("muonh", "95", 2097152): 846.6 / 1330}))  # R14 0.249
    _, res, out = fit(w, repo)
    text = (out / "t12s33_q2_input.json").read_text()
    q2 = json.loads(text)
    assert '"+inf"' in text
    by = {(c["method"], c["beta"]): c for c in q2["conditions"]}
    c = by[("muonw", "95")]
    assert c["cbs"]["pair"] == "r(2)" and c["cbs"]["pair_tokens"] == [1048576, 2097152]
    assert set(c["cbs"]) == {"case", "status", "pair", "straddle", "no_interval", "missing", "text", "pair_tokens"}
    assert set(c["points"]) == {"muonw_95_524288", "muonw_95_2097152"}
    for name, x in c["points"].items():
        assert x == dict(state=point(res, name)["state"], marks=point(res, name)["marks"])
    h = by[("muonh", "95")]
    assert h["b_hat"]["value"] == FIT.OUT_OF_RANGE and h["b_hat"]["interval"][1] == "+inf"
    h975 = by[("muonh", "975")]
    assert h975["rho_meas"]["value"] == FIT.OUT_OF_RANGE and isinstance(h975["rho_meas"]["includes_1"], bool)
    assert h975["rho_meas"]["reason"] == "基準のβの側（0.95）：R14の点推定が(1/4, 1)の外"
    assert isinstance(by[("muonw", "975")]["b_c_ratio"]["includes_1"], bool)
    assert "rho_meas" not in c and c["marks"] == []


def test_13e_the_tables_at_sigma_hat_hold_sections_3_to_7(tmp_path, monkeypatch, frozen_files, repo):
    def scenario(env, pt, K):
        L = float(TD.loss(pt, K)) + (0.0025 if env["CMP_SEED"] == "2" else -0.0025 if env["CMP_SEED"] == "3" else 0)
        return ("complete", f"{L:.5f}")
    w = full(tmp_path, monkeypatch, scenario=scenario)
    _, res, _ = fit(w, repo)
    tab, s = res["sigma_hat_tables"], res["sigma"]["value"]
    assert res["sigma"]["interval"][0] > P.SIGMA and tab["sigma"] == s
    assert set(tab) == {"sigma", "differences", "points", "conditions", "comparisons", "momentum", "r14"}
    assert all(set(x) == {"state", "side", "kstar", "kstar_low", "kstar_high", "se_ln_kstar"}
               for x in tab["points"].values()) and len(tab["points"]) == 60
    assert [(c["method"], c["beta"]) for c in tab["conditions"]] == list(FIT.CONDITIONS)
    for c in tab["conditions"]:
        assert set(c) == {"method", "beta", "r", "cbs", "secondary", "s6"}
        assert all(set(x) == set(FIT.R_FIELDS) for x in c["r"]) and "no_interval" in c["cbs"]
    assert set(tab["momentum"]) == set(PL.METHODS) and len(tab["r14"]) == 12
    # one interval by hand: r(1/2) of muonw beta 0.975 (one matrix of 20261025 at sigma^)
    runs = counted_runs(w)
    cols = [r["run_id"] for r in runs]
    k1, k2 = (by_hand(runs, cols, FIT.SEEDS["A"], s, PL.Point("muonw", "975", b)) for b in (262144, 524288))
    row = next(c for c in tab["conditions"] if (c["method"], c["beta"]) == ("muonw", "975"))["r"][1]
    assert row["out"] and row["interval"] == list(np.percentile((k2 / k1)[np.isfinite(k1) & np.isfinite(k2)],
                                                                [2.5, 97.5]))
    main_row = next(c for c in res["conditions"] if (c["method"], c["beta"]) == ("muonw", "975"))["r"][1]
    assert main_row["interval"] != row["interval"]  # another sigma, another interval: listed, not marked
    assert not any(d["what"] in ("区間", "値") for d in tab["differences"])


def test_13e_differences_are_marked_on_states_not_on_values():
    runs = synthetic_runs(lambda pt: KSTAR[pt.batch])
    points = FIT.ordered(FIT.all_points())
    zero = {pt: (None, []) for pt in points}
    a = FIT.analyse(runs, points, zero, P.SIGMA, NB, False)
    b = FIT.analyse(runs, points, zero, P.SIGMA * 1.01, NB, False)
    assert a["conditions"][("muonw", "95")]["r"][0]["interval"] != b["conditions"][("muonw", "95")]["r"][0][
        "interval"]
    assert FIT.differences(a, b) == []
    pt = PL.Point("muonh", "929", 131072)
    b["states"][pt] = dict(b["states"][pt], state=FIT.UNIDENT)
    b["comparisons"]["WD"]["effect"] = "WDの効果（帯の上）"
    b["r14"][("muon1", "975")]["rho_meas"] = dict(b["r14"][("muon1", "975")]["rho_meas"], includes_1=False)
    got = [(d["what"], d["where"]) for d in FIT.differences(a, b)]
    assert got == [("点の状態", "muonh_929_131072"), ("効果の文", "WD"), ("rho_measの区間が1を含むか", "muon1_975")]


def test_13g_border_is_track3_sweep_fits_bootstrap():
    ks = {131072: 14000, 262144: 7300, 524288: 3900, 1048576: 2200, 2097152: 1350}
    spec = {PL.Point("muonw", "95", b): [(round(k * 0.97), 3.28 + 0.15 * math.log(1 / 0.97) + 0.0004),
                                         (round(k * 1.04), 3.28 + 0.15 * math.log(1 / 1.04) - 0.0003)]
            for b, k in ks.items()}
    st, cols = fake_states(spec)
    assert all(s["state"] == FIT.IDENT for s in st.values())
    fam = FIT.family(FIT.SEEDS["A"], P.SIGMA, 600, cols, st)
    states_all = {pt: st.get(pt, dict(state=FIT.TIME)) for pt in FIT.all_points()}
    got = FIT.border("muonw", "95", states_all, fam, 600)
    want = SF.bootstrap([(r["point"].batch, r["K"]) for r in cols], {pt.batch: s["fit"] for pt, s in st.items()},
                        sorted(ks), 600, FIT.SEEDS["A"])
    assert (got["bcrit_interval"], got["bstar_interval"]) == (want["bcrit"], want["bstar"])
    assert got["failures"] == want["failures"] and got["n_ok"] == want["n_ok"]


def test_13h_k_hat_over_k_of_the_repositorys_select_copy():
    select = json.loads((REPO / PL.SELECT_COPY).read_bytes())  # values are not printed
    rows_k = FIT.khat(select)
    assert len(rows_k) == 24 and {(r["method"], r["beta"]) for r in rows_k} == set(FIT.CONDITIONS)
    assert all(isinstance(r["value"], float) and math.isfinite(r["value"]) and isinstance(r["outside"], bool)
               for r in rows_k)
    c = [r for r in rows_k if "source" in r]
    assert len(c) == 8 and all(set(r["source"]) == {"cluster", "job_id"} and r["source"]["cluster"] for r in c)


def test_13i_the_marks_of_the_comparison_with_dang_et_al():
    pt = PL.Point("muonw", "95", PL.X1)
    runs = [dict(point=pt, counted=True, slot="F", seed=s, L=3.278, L_text="3.27800", handle=f"(job 1, serial {i})",
                 rec_index=0, line=line, K=3250, run_id=f"x{i}") for i, (s, line) in enumerate(((1, 9), (11, 4)))]
    states = {p: dict(fit=None) for p in FIT.all_points()}
    out = FIT.dang(runs, states, FIT.s32(runs))
    w1x = next(r for r in out["rows"] if r["point"] == "muonw_95_524288")
    assert w1x["first"]["handle"] == "(job 1, serial 1)"  # the earliest line of the records
    assert w1x["first"]["marks"] == ["seedが1でない", "枠Fの数えるrunが2本ある（記録で最も早いものを使う）"]
    h = next(r for r in out["rows"] if r["point"] == "muonh_95_262144")
    assert h["note"] == "このバッチのref_stepsはDangらの表の値でなく計画の値" and h["dang_val_loss"] == "表にない"
    assert not any("note" in r for r in out["rows"] if r["point"] != "muonh_95_262144")
    one = FIT.dang(runs[:1], states, FIT.s32(runs[:1]))
    assert next(r for r in one["rows"] if r["point"] == "muonw_95_524288")["first"]["marks"] == []


def test_13j_the_band_and_the_interval_of_the_difference_of_r(tmp_path, monkeypatch, frozen_files, repo):
    w = full(tmp_path, monkeypatch, scenario=kstar_scaled({("muon2", "95", 262144): 1.15}))
    _, res, _ = fit(w, repo)
    runs = counted_runs(w)
    cols = [r["run_id"] for r in runs]
    hb = res["comparisons"]["Hyperball"]
    row = hb["r_difference"][0]  # r(1/4): K*(1/2x) / K*(1/4x)
    k = {(m, b): by_hand(runs, cols, FIT.SEEDS["B"], P.SIGMA, PL.Point(m, "95", b)) for m in ("muonh", "muon2")
         for b in (131072, 262144)}
    d = k[("muon2", 262144)] / k[("muon2", 131072)] - k[("muonh", 262144)] / k[("muonh", 131072)]
    assert row["interval"] == list(np.percentile(d[np.isfinite(d)], [2.5, 97.5]))
    kst = {p["point"]: p["kstar"] for p in res["points"]}
    r1 = kst["muonh_95_262144"] / kst["muonh_95_131072"]
    r2 = kst["muon2_95_262144"] / kst["muon2_95_131072"]
    assert row["value"] == r2 - r1 and row["r_mean"] == (r1 + r2) / 2
    assert row["band"] == [(r1 + r2) / 2 * -0.034, (r1 + r2) / 2 * 0.035] and row["state"] == "区別できる"
    assert res["comparisons"]["WD"]["r_difference"][0]["band"] == [
        res["comparisons"]["WD"]["r_difference"][0]["r_mean"] * x for x in (-0.014, 0.014)]


def test_13k_the_stops_of_decisions_15_and_16(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    s2 = next(r for r in w.runs() if r["point"] == "muonw_95_524288" and r["slot"] == "S2")
    edit_record(w, "30000001", lambda xs: [dict(x, K=3300) if x.get("kind") == "before" and x["serial"] == s2["serial"]
                                           else x for x in xs])
    edit_ledger(w, s2["run_id"], train_steps=3300, matrix_rows=3300)
    with pytest.raises(FIT.Stopped, match=re.escape(f"(job 30000001, serial {s2['serial']:03d}): K of a slot of 3-2")):
        fit(w, repo)
    w2 = world(tmp_path / "b", monkeypatch)
    first = w2.runs()[0]
    for text in ("x", "inf", "nan"):
        edit_ledger(w2, first["run_id"], final_val_loss_text=text)
        with pytest.raises(FIT.Stopped, match=re.escape(f"{H}: final_val_loss_text")):
            fit(w2, repo)


def test_13l_the_mark_of_cannot_plan(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    edit_record(w, "30000001", lambda xs: [dict(x, state="cannot_plan", why=dict(state="cannot_plan", rule="r"))
                                           if x.get("kind") == "point_end" and x["point"] == "muon1_95_131072" else x
                                           for x in xs])
    _, res, _ = fit(w, repo)
    p = point(res, "muon1_95_131072")
    assert "driverのdecideの状態 cannot_plan が主の状態と違う（driverの最後の状態ではない）" in p["marks"]
    assert not any("3-2の枠" in m for m in p["marks"])


def test_13_the_failures_of_the_bootstrap_per_family(tmp_path, monkeypatch, frozen_files, repo):
    w = world(tmp_path, monkeypatch)
    _, res, _ = fit(w, repo)
    runs = counted_runs(w)
    cols = [r["run_id"] for r in runs]
    ident = {p["point"] for p in res["points"] if p["state"] == FIT.IDENT}
    for f, seed in FIT.SEEDS.items():
        b = res["bootstrap"][f]
        assert b["n_columns"] == len(cols) == len(b["columns"]) and set(b["draws_without_kstar"]) == ident
        pt = PL.Point("muon1", "95", 131072)
        assert b["draws_without_kstar"][pt.name] == int(np.sum(np.isnan(by_hand(runs, cols, seed, P.SIGMA, pt))))
