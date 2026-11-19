"""Spec 14-7 part 1 sec. 7 (exp03 TODO12 Q2): the tool scripts/track3_cmp_q2.py, items 9-12 (select, check-groups,
status, their screens). The synthetic 3-3 ledgers are made by the real train_start_record through patched() (the
helpers of tests/test_t12s33_plan.py); the records are written as the 3-3 driver writes its lines before the runs. CPU
only, no network, no clock."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
from track3_ledger import read_ledger, write_ledger  # noqa: E402

WHEN = "2026-11-24T09:00:00-05:00"
K = 3250


# ----------------------------------------------------------------------------- helpers

def ledger_path(project, rid):
    return Path(project) / "ledger" / "runs_t12s33" / f"{rid}.json"


def add_saves(project, rec, n=8, steps=None):
    """The save lines train-finish writes (track3_sweep_ledger.save_lines), with the files' SHA-256 made up."""
    steps = list(steps if steps is not None else rec["save_steps"])[:n]
    path = ledger_path(project, rec["run_id"])
    r = read_ledger(path)
    r["saves"] = [dict(step=s, path=f"/anvil/projects/x/checkpoints/{rec['run_id']}/step{s:06d}.pt", bytes=10,
                       sha256=hashlib.sha256(f"{rec['run_id']}{s}".encode()).hexdigest()) for s in steps]
    write_ledger(path, r)
    return r


def before(rec, pt, slot, purpose, serial=1, saves=None):
    """The 3-3 driver's line before the run (track3_cmp_t12s33_driver.run_copy)."""
    return dict(kind="before", serial=serial, point=pt.name, slot=slot, purpose=purpose, test=rec["test"],
                K=rec["train_steps"], seed=rec["seed"], saves=list(rec["save_steps"] if saves is None else saves),
                lr_mult=repr(rec["lr_mult"]), retry_of_job=None, run_id=rec["run_id"], why="x", at=1.0)


def write_records(project, lines, name="t12s33-h1_j23000001.jsonl"):
    d = Path(project) / "ledger" / "t12s33_plan"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "a") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")


def run(project, slot="F", pt=None, seed=1, job="23000001", serial=1, purpose="first", end="2026-11-20T00:00:00-05:00",
        outcome="complete", saves_n=8, record=True, record_name=None, **kw):
    pt = pt or PL.Point("muonh", "95", 524288)
    saves = PL.save_steps(K)
    rec = TP.make_rec(project, pt, K, seed, job=job, serial=serial, purpose=purpose, saves=saves, outcome=outcome,
                      end=end, **kw)
    rec = add_saves(project, rec, n=saves_n)
    if record:
        write_records(project, [before(rec, pt, slot, purpose, serial=serial, saves=saves)],
                      name=record_name or f"t12s33-{PL.label_of(pt)}_j{job}.jsonl")
    return rec


def screen_clean(lines, markers=()):
    """No number but in a group's name and the counts of status, no path, no marker (K, run_id, ...)."""
    text = "\n".join(lines)
    for g in Q.GROUPS + Q.CHECK_GROUPS:
        text = text.replace(g.name, "<g>")
    text = re.sub(r"points measured [0-9] of [18]", "points measured", text)
    return not re.search(r"[0-9]", text) and "/" not in text and not any(m in "\n".join(lines) for m in markers)


@pytest.fixture
def project(tmp_path, monkeypatch, frozen_files):  # noqa: F811
    monkeypatch.setenv("PROJECT", str(tmp_path))
    return tmp_path


def group(name):
    return Q.BY_NAME[name]


# ----------------------------------------------------------------------------- 4-1 (checked before the implementation)

def test_counted_takes_the_runs_of_3_2s_slots_as_they_are(project):
    """Spec 14-7 sec. 4-1: counted(rec, planned, ledger_dir, identity=True) of the frozen plan module counts a run of
    3-2's slots S2 and S3 (purpose s32) with the record's line before it, and refuses the same run against another
    seed or other saves."""
    pt = PL.Point("muonh", "95", 524288)
    ledger_dir = Path(project) / "ledger" / "runs_t12s33"
    for seed, slot in ((2, "S2"), (3, "S3")):
        rec = run(project, slot=slot, seed=seed, job=f"2300000{seed}", purpose="s32")
        planned = before(rec, pt, slot, "s32", saves=PL.saves_of(pt, slot, K))
        assert PL.saves_of(pt, slot, K) == PL.save_steps(K)
        assert PL.counted(rec, planned, ledger_dir, identity=True) == (True, [])
        assert PL.counted(rec, dict(planned, seed=1), ledger_dir, identity=True) == (False, ["seed"])
        assert PL.counted(rec, dict(planned, saves=[]), ledger_dir, identity=True) == (False, ["save_steps"])


# ----------------------------------------------------------------------------- 7-9: select

def test_7_9_a_counted_run_is_chosen_and_its_content_written(project):
    rec = run(project)
    lines, code = Q.select(project, WHEN)
    assert code == 0
    assert lines == [f"{g.name} {'selected' if g.name == 'q2_muonh_95_s1' else 'not yet'}" for g in Q.GROUPS]
    c = json.loads((Path(project) / "q2" / "select" / "q2_muonh_95_s1.json").read_text())
    assert c["run_id"] == rec["run_id"] and c["K_run"] == K and c["kind"] == "q2" and c["group"] == "q2_muonh_95_s1"
    assert c["method"] == "muonh" and c["beta"] == "95" and c["beta_value"] == 0.95 and c["mu"] is None
    assert c["seed"] == 1 and c["seed_of_name"] == 1 and c["slot"] == "F" and c["purpose"] == "first"
    assert c["setting"] == "dang" and c["batch_tokens"] == 524288 and c["lr_mult"] == 1.0
    saves = read_ledger(ledger_path(project, rec["run_id"]))["saves"]
    assert [(p["j"], p["s"], p["path"], p["sha256"]) for p in c["points"]] == [
        (j, s["step"], s["path"], s["sha256"]) for j, s in enumerate(saves, start=1)]
    assert [p["s"] for p in c["points"]] == [407, 813, 1219, 1625, 2032, 2438, 2844, 3250]
    assert c["code_file"] == "scripts/track3_cmp_h.py"
    assert c["code_sha256"] == rec["code_sha256"]["scripts/track3_cmp_h.py"]
    assert c["common_sha256"] == rec["code_sha256"]["scripts/track3_sweep_common.py"]
    assert c["selected_at"] == WHEN and c["ledger_sha256"] == Q.sha256_file(ledger_path(project, rec["run_id"]))


@pytest.mark.parametrize("why", ["d4", "diverged", "tree", "invalid", "end_after_cutoff", "seed", "seven_saves",
                                 "other_steps", "failed_status"])
def test_7_9_a_run_that_does_not_count_or_has_no_eight_saves_is_not_chosen(project, why):
    kw = {}
    if why in ("d4", "diverged", "tree"):
        kw["outcome"] = why
    if why == "invalid":
        kw["invalid"] = True
    if why == "end_after_cutoff":
        kw["end"] = "2026-11-26T00:00:00-05:00"
    rec = run(project, saves_n=7 if why == "seven_saves" else 8, **kw)
    if why == "seed":  # the record's line names another seed than the ledger's
        p = Path(project) / "ledger" / "t12s33_plan" / "t12s33-h1_j23000001.jsonl"
        p.write_text(p.read_text().replace('"seed": 1', '"seed": 2'))
    if why == "other_steps":
        add_saves(project, rec, steps=[s + 1 for s in rec["save_steps"]])
    if why == "failed_status":
        r = read_ledger(ledger_path(project, rec["run_id"]))
        r["status"] = "failed"
        write_ledger(ledger_path(project, rec["run_id"]), r)
    lines, code = Q.select(project, WHEN)
    assert code == 0 and "q2_muonh_95_s1 not yet" in lines
    assert not (Path(project) / "q2" / "select" / "q2_muonh_95_s1.json").exists()


def test_7_9_a_run_again_of_the_slot_is_chosen_when_the_first_does_not_count(project):
    run(project, outcome="diverged")
    again = run(project, seed=11, job="23000002", serial=1, purpose="div_retry", record_name="t12s33-h1r1_j23000002.jsonl")
    Q.select(project, WHEN)
    c = json.loads((Path(project) / "q2" / "select" / "q2_muonh_95_s1.json").read_text())
    assert c["run_id"] == again["run_id"] and c["seed"] == 11 and c["purpose"] == "div_retry"


@pytest.mark.parametrize("purpose", ["fail_retry", "stop_retry"])
def test_7_9_of_two_counted_runs_the_first_to_end_complete_is_chosen(project, purpose):
    late = run(project, end="2026-11-21T00:00:00-05:00")
    seed = 1 if purpose == "fail_retry" else 11
    early = run(project, seed=seed, job="23000002", purpose=purpose, end="2026-11-19T00:00:00-05:00",
                record_name="t12s33-h1r1_j23000002.jsonl")
    assert late["run_id"] != early["run_id"]
    Q.select(project, WHEN)
    c = json.loads((Path(project) / "q2" / "select" / "q2_muonh_95_s1.json").read_text())
    assert c["run_id"] == early["run_id"]


def test_7_9_choosing_again_keeps_the_same_run_and_stops_on_another(project):
    rec = run(project)
    assert Q.select(project, WHEN)[1] == 0
    path = Path(project) / "q2" / "select" / "q2_muonh_95_s1.json"
    first = path.read_bytes()
    lines, code = Q.select(project, "2026-11-25T09:00:00-05:00")
    assert code == 0 and "q2_muonh_95_s1 selected" in lines and path.read_bytes() == first
    # a run of the slot that ended earlier now counts: another run would be chosen, so select stops
    run(project, seed=11, job="23000002", purpose="stop_retry", end="2026-11-19T00:00:00-05:00",
        record_name="t12s33-h1r1_j23000002.jsonl")
    lines, code = Q.select(project, WHEN)
    assert code == 1 and lines[-1].startswith("q2_muonh_95_s1 stop:") and path.read_bytes() == first
    assert screen_clean(lines, markers=(rec["run_id"], "3250"))


def test_7_9_the_chosen_run_marked_invalid_later_stops_select(project):
    rec = run(project)
    assert Q.select(project, WHEN)[1] == 0
    path = Path(project) / "q2" / "select" / "q2_muonh_95_s1.json"
    first = path.read_bytes()
    r = read_ledger(ledger_path(project, rec["run_id"]))
    r.update(invalid=True, invalid_reason="[t12s33:A] x")
    write_ledger(ledger_path(project, rec["run_id"]), r)
    lines, code = Q.select(project, WHEN)
    assert code == 1 and lines[-1].startswith("q2_muonh_95_s1 stop:") and path.read_bytes() == first


def test_7_9_the_slots_of_3_2_and_the_k_rule(project):
    pt = PL.Point("muonh", "95", 524288)
    f = run(project)
    s2 = run(project, slot="S2", seed=2, serial=2, purpose="s32")
    s3 = run(project, slot="S3", seed=3, serial=3, purpose="s32", record_name="t12s33-h1_j23000001.jsonl")
    kr = run(project, slot="K1", seed=11, serial=4, purpose="krule", saves_n=0)
    other = run(project, pt=PL.Point("muonh", "975", 524288), seed=1, job="23000005", label="h2")
    lines, code = Q.select(project, WHEN)
    got = {g.name: json.loads((Path(project) / "q2" / "select" / f"{g.name}.json").read_text())["run_id"]
           for g in Q.GROUPS if (Path(project) / "q2" / "select" / f"{g.name}.json").exists()}
    assert got == {"q2_muonh_95_s1": f["run_id"], "q2_muonh_95_s2": s2["run_id"], "q2_muonh_95_s3": s3["run_id"],
                   "q2_muonh_975_s1": other["run_id"]}
    assert kr["run_id"] not in got.values()
    c2 = json.loads((Path(project) / "q2" / "select" / "q2_muonh_95_s2.json").read_text())
    assert c2["slot"] == "S2" and c2["purpose"] == "s32" and c2["seed"] == 2 and c2["seed_of_name"] == 2
    assert pt.name == "muonh_95_524288"


def test_7_9_a_line_of_the_slot_with_another_purpose_is_not_a_run_of_the_slot(project):
    """Sec. 4-1: the slot's runs are those of its purposes only (F: first, div_retry, fail_retry, stop_retry; S2, S3:
    s32 and its runs again), even if a line names the slot."""
    pt = PL.Point("muonh", "95", 524288)
    rec = TP.make_rec(project, pt, K, 1, purpose="first", saves=PL.save_steps(K))
    add_saves(project, rec)
    write_records(project, [before(rec, pt, "F", "krule", saves=PL.save_steps(K))])
    lines, code = Q.select(project, WHEN)
    assert code == 0 and "q2_muonh_95_s1 not yet" in lines


def test_7_12_a_measurement_folder_is_never_shared(project, monkeypatch):
    pts = Path(project) / "q2" / "points"
    Q.new_points_dir(pts, "q2_muon1_929_s1")
    monkeypatch.setattr(Q, "points_dirs", lambda root, group: {})  # another job made the folder in between
    with pytest.raises(FileExistsError):
        Q.new_points_dir(pts, "q2_muon1_929_s1")


def test_7_9_the_14_groups_and_their_names():
    names = [g.name for g in Q.GROUPS]
    assert len(names) == 14 and len(set(names)) == 14
    assert set(names) == {f"q2_{m}_{b}_s1" for m in Q.METHODS for b in Q.BETAS} | {"q2_muonh_95_s2", "q2_muonh_95_s3"}
    assert [g.name for g in Q.CHECK_GROUPS] == ["q2chk_muonw", "q2chk_muon1", "q2chk_muonh", "q2chk_muon2"]
    assert all(g.n_points == 8 for g in Q.GROUPS) and all(g.n_points == 1 for g in Q.CHECK_GROUPS)
    assert sorted(g.name for g in Q.GROUPS if g.first_24) == ["q2_muonh_929_s1", "q2_muonh_95_s1", "q2_muonh_975_s1"]


# ----------------------------------------------------------------------------- 7-10: check-groups

def b6_ledger(ledger_dir, method, ckpt, content=b"save of b6"):
    rid = Q.B6_RUN_ID.format(method=method)
    old = f"/ocean/projects/cis260285p/ihasegaw/checkpoints/{rid}/step000250.pt"
    rec = dict(run_id=rid, stage=1, sub_run=f"short-{method}", cmp_method=method, setting="rec", batch_tokens=524288,
               train_steps=3250, seed=0, save_steps=[250], status="complete", code_file="scripts/track3_cmp_x.py",
               code_sha256={"scripts/track3_cmp_x.py": "a" * 64, "scripts/track3_sweep_common.py": "b" * 64},
               saves=[dict(step=250, path=old, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())])
    Path(ledger_dir).mkdir(parents=True, exist_ok=True)
    (Path(ledger_dir) / f"{rid}.json").write_text(json.dumps(rec))
    d = Path(ckpt) / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "step000250.pt").write_bytes(content)
    return rec


def test_7_10_check_groups_reads_the_paths_again_under_the_folder_given(project, tmp_path):
    ledger_dir, ckpt = tmp_path / "b6ledger", tmp_path / "b6ckpt"
    recs = {m: b6_ledger(ledger_dir, m, ckpt) for m in Q.METHODS}
    lines, code = Q.check_groups(project, ledger_dir, ckpt, WHEN)
    assert code == 0 and lines == [f"q2chk_{m} selected" for m in Q.METHODS]
    for m in Q.METHODS:
        c = json.loads((Path(project) / "q2" / "select" / f"q2chk_{m}.json").read_text())
        rid = recs[m]["run_id"]
        assert c["kind"] == "q2chk" and c["run_id"] == rid and c["K_run"] == 3250 and c["setting"] == "rec"
        assert c["beta"] == "95" and c["beta_value"] == 0.95 and c["mu"] is None
        assert [(p["j"], p["s"]) for p in c["points"]] == [(1, 250)]
        assert c["points"][0]["path"] == str(ckpt / rid / "step000250.pt")
        assert c["points"][0]["ledger_path"] == recs[m]["saves"][0]["path"]
        assert c["code_sha256"] == "a" * 64 and c["common_sha256"] == "b" * 64
    # again: the same content is left as it is
    assert Q.check_groups(project, ledger_dir, ckpt, WHEN) == (lines, 0)


def test_7_10_a_save_whose_sha256_differs_is_not_written(project, tmp_path):
    ledger_dir, ckpt = tmp_path / "b6ledger", tmp_path / "b6ckpt"
    for m in Q.METHODS:
        b6_ledger(ledger_dir, m, ckpt)
    rid = Q.B6_RUN_ID.format(method="muonh")
    (ckpt / rid / "step000250.pt").write_bytes(b"another file")
    (ckpt / Q.B6_RUN_ID.format(method="muon2") / "step000250.pt").unlink()
    lines, code = Q.check_groups(project, ledger_dir, ckpt, WHEN)
    assert code == 1
    assert lines[2] == "q2chk_muonh refused: the hash of the save is not the ledger's"
    assert lines[3] == "q2chk_muon2 refused: the save is not under the folder given"
    assert not (Path(project) / "q2" / "select" / "q2chk_muonh.json").exists()
    assert not (Path(project) / "q2" / "select" / "q2chk_muon2.json").exists()
    assert (Path(project) / "q2" / "select" / "q2chk_muonw.json").exists()
    assert screen_clean(lines, markers=(rid, str(tmp_path)))


def test_7_10_a_missing_ledger_is_refused(project, tmp_path):
    lines, code = Q.check_groups(project, tmp_path / "none", tmp_path / "none", WHEN)
    assert code == 1 and all(x.endswith("refused: no ledger of the run") for x in lines)


# ----------------------------------------------------------------------------- 7-11: the screens; status

def test_7_11_select_and_status_show_no_number_or_path(project):
    rec = run(project)
    lines, _ = Q.select(project, WHEN)
    assert screen_clean(lines, markers=(rec["run_id"], "3250", "407", str(project)))
    st = Q.status(project)
    assert screen_clean(st, markers=(rec["run_id"], "3250", str(project)))
    assert st[Q.GROUPS.index(group("q2_muonh_95_s1"))] == \
        "q2_muonh_95_s1: selected yes, points measured 0 of 8, stopped no"
    assert st[-1] == "q2chk_muon2: selected no, points measured 0 of 1, stopped no"
    assert len(st) == 18


def test_7_11_status_counts_the_latest_measurement_and_its_stop(project):
    pts = Path(project) / "q2" / "points"
    led = Path(project) / "ledger" / "runs_q2"
    led.mkdir(parents=True)
    d0 = Q.new_points_dir(pts, "q2_muonw_95_s1")
    for j in (1, 2, 3):
        (d0 / f"j{j}.json").write_text("{}")
    (led / "q2_muonw_95_s1_j1.json").write_text(json.dumps(dict(points_dir=d0.name, status="stopped")))
    st = dict(x.split(": ", 1) for x in Q.status(project))
    assert st["q2_muonw_95_s1"] == "selected no, points measured 3 of 8, stopped yes"
    d1 = Q.new_points_dir(pts, "q2_muonw_95_s1")
    assert d1.name == "q2_muonw_95_s1_r1"
    for j in range(1, 9):
        (d1 / f"j{j}.json").write_text("{}")
    (d1 / "other.json").write_text("{}")
    (led / "q2_muonw_95_s1_j2.json").write_text(json.dumps(dict(points_dir=d1.name, status="complete")))
    st = dict(x.split(": ", 1) for x in Q.status(project))
    assert st["q2_muonw_95_s1"] == "selected no, points measured 8 of 8, stopped no"
    assert Q.new_points_dir(pts, "q2_muonw_95_s1").name == "q2_muonw_95_s1_r2"


def test_7_11_main_prints_only_the_lines(project, capsys):
    run(project)
    assert Q.main(["select"]) == 0
    out, err = capsys.readouterr()
    assert err == "" and out.splitlines()[0] == "q2_muonw_95_s1 not yet"
    assert Q.main(["status"]) == 0
    out, _ = capsys.readouterr()
    assert len(out.splitlines()) == 18


def test_7_11_errors_show_the_type_only(project, capsys, monkeypatch):
    def boom(*a, **k):
        raise ValueError(f"{project}/ledger/runs_t12s33/x_K3250.json is not JSON")
    monkeypatch.setattr(Q, "select", boom)
    assert Q.main(["select"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == "ERROR: ValueError\n"
    monkeypatch.delenv("PROJECT")
    assert Q.main(["status"]) == 1
    assert capsys.readouterr().err == "ERROR: PROJECT is not set\n"


# ----------------------------------------------------------------------------- 7-12: exclusive files of the tool

def test_7_12_the_tool_never_overwrites_a_content(project):
    p = Path(project) / "q2" / "select" / "x.json"
    Q.write_new(p, dict(a=1))
    with pytest.raises(FileExistsError):
        Q.write_new(p, dict(a=2))
    assert json.loads(p.read_text()) == dict(a=1)
