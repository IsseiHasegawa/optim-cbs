"""Spec 14-7 part 2b sec. 10-1 (exp03 TODO12 Q2, the production): the tool's select --final, stage-transfer, localize,
final_chain, submit-plan, measurement_sequence and submit-log (scripts/track3_cmp_q2.py), the driver's branch of 3-9
and its constant (scripts/track3_cmp_q2_probe.py), the job script's modes run and check3 and the submit script's modes
check3 and run. The 3-3 ledgers and records are made by the real train_start_record (tests/test_t12s33_plan.py's
make_rec, as tests/test_q2_tool.py does); the driver runs the small model of tests/test_q2_probe.py; the shell files
run in tests/test_q2_job.py's temporary $HOME/soap-cbs-q2 with stand-ins. CPU only, no network, no real clock in a
decision (every clock is an argument or a replaced function)."""
import datetime
import errno
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_q2_job as TJ  # noqa: E402  (the temporary tree of the shell files)
import test_q2_probe as TQ  # noqa: E402  (the small model, its saves and the driver's runs)
import test_q2_tool as TT  # noqa: E402  (the 3-3 driver's lines before the runs)
import test_t12s33_plan as TP  # noqa: E402  (the 3-3 ledgers)
from test_q2_probe import data_dir, small  # noqa: E402,F401  (the fixtures)
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_probe as D  # noqa: E402
import track3_cmp_t12s33_fit as FIT  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
from track3_ledger import read_ledger, write_ledger  # noqa: E402

UTC = datetime.timezone.utc
AT_CUTOFF = datetime.datetime(2026, 11, 26, 4, 59, tzinfo=UTC)
AFTER = datetime.datetime(2026, 11, 26, 5, 0, tzinfo=UTC)
AT_DEADLINE = datetime.datetime(2026, 12, 1, 4, 59, tzinfo=UTC)
LATE = datetime.datetime(2026, 12, 1, 5, 0, tzinfo=UTC)
WHEN = "2026-11-26T00:00:00-05:00"
K = 3250
BLOCK0 = "6cbab44df787c399571f346f4d0d4e689ff21607050622405541c9a61c3e1702"
H40 = "a" * 40


# ----------------------------------------------------------------------------- helpers: the screens

def screen_clean(lines, markers=()):
    """No number but in a group's name, an allowed count or a j, and no path or marker (K, step, run_id, ...)."""
    text = "\n".join(lines)
    for g in Q.GROUPS + Q.CHECK_GROUPS:
        text = text.replace(g.name, "<g>")
    for pattern in (r"written, [0-9]+ of 14 selected", r"[0-9]+ files, [0-9]+\.[0-9] GB", r"\bj[1-8]\b",
                    r"over [0-9]+\.[0-9]{2}, running [0-9]+\.[0-9]{2}, this [0-9]+\.[0-9]{2}, cap 30",
                    r"spec 14-7 part 1 D8", r"rule [123]", r"^submit <g> [-1-8]$", r"^q2 plan: "):
        text = re.sub(pattern, "", text, flags=re.M)
    whole = "\n".join(lines)
    return not re.search(r"[0-9]", text) and "/" not in text and not any(m in whole for m in markers), text


# ----------------------------------------------------------------------------- helpers: 3-3 runs as select reads them

_JOBS = iter(range(23100001, 23199999))


def point_of(name):
    g = Q.BY_NAME[name]
    return PL.Point(g.method, g.beta, Q.X1), g.slot


def make_run(project, name, seed=None, torch_saves=False, purpose=None, end="2026-11-20T00:00:00-05:00"):
    """A counted complete 3-3 run of the group's slot: its ledger (the real train_start_record) with the 8 save lines
    of files written here (torch saves of the small model with the ledger's hashes, or a few bytes), and the 3-3
    driver's line before it."""
    g = Q.BY_NAME[name]
    pt, slot = point_of(name)
    seed = g.seed if seed is None else seed
    purpose = purpose or ("first" if slot == "F" else "s32")
    job = str(next(_JOBS))
    saves = PL.saves_of(pt, slot, K)
    rec = TP.make_rec(project, pt, K, seed, job=job, purpose=purpose, saves=saves, end=end)
    code, common = rec["code_sha256"][rec["code_file"]], rec["code_sha256"][Q.SWEEP_COMMON]
    ck = Path(project) / "checkpoints" / rec["run_id"]
    ck.mkdir(parents=True, exist_ok=True)
    lines = []
    for j, s in enumerate(saves, start=1):
        f = ck / f"step{s:06d}.pt"
        if torch_saves:
            torch.save(TQ.payload_of(TQ.tiny(10 + j), s, K, mu=Q.BETA_VALUE[g.beta], code_sha256=code,
                                     common_sha256=common), f)
        else:
            f.write_bytes(f"{rec['run_id']} {s}".encode())
        lines.append(dict(step=s, path=str(f), bytes=f.stat().st_size, sha256=Q.sha256_file(f)))
    path = Path(project) / "ledger" / "runs_t12s33" / f"{rec['run_id']}.json"
    r = read_ledger(path)
    r["saves"] = lines
    write_ledger(path, r)
    TT.write_records(project, [TT.before(rec, pt, slot, purpose, saves=saves)],
                     name=f"t12s33-{PL.label_of(pt)}_j{job}.jsonl")
    return r


# ----------------------------------------------------------------------------- helpers: contents and _final by hand

def hand_content(project, name, run_id=None, n=8):
    run_id = run_id or f"run_{name}"
    ck = Path(project) / "checkpoints" / run_id
    ck.mkdir(parents=True, exist_ok=True)
    points = []
    for j in range(1, n + 1):
        f = ck / f"step{407 * j:06d}.pt"
        f.write_bytes(f"{run_id} save {j}".encode() * (j + 1))
        points.append(dict(j=j, s=407 * j, path=str(f), sha256=Q.sha256_file(f), bytes=f.stat().st_size))
    return dict(spec="14-7 part 1", group=name, kind="q2", run_id=run_id, K_run=K, points=points)


def write_final(project, contents):
    """The contents and a _final.json selecting exactly them (the others: no counted complete run)."""
    sel = Q.places(project)["select"]
    sel.mkdir(parents=True, exist_ok=True)
    groups = {}
    for g in Q.GROUPS:
        if g.name in contents:
            path = sel / f"{g.name}.json"
            Q.write_new(path, contents[g.name])
            groups[g.name] = dict(selected=True, run_id=contents[g.name]["run_id"], select_sha256=Q.sha256_of(path))
        else:
            groups[g.name] = dict(selected=False, reason=Q.NO_RUN)
    Q.write_new(sel / Q.FINAL_NAME, dict(spec="14-7 part 2b sec. 2", final=True, groups=groups,
                                         n_selected=len(contents)))
    return groups


def transferred(tmp_path, names=("q2_muonh_95_s1", "q2_muonw_975_s1")):
    """Anvil's $PROJECT with the groups' contents and _final.json, stage-transfer run, and q2_transfer copied to a
    DeltaAI $PROJECT as Globus would (not hard links there)."""
    anvil, delta = tmp_path / "anvil", tmp_path / "delta"
    write_final(anvil, {n: hand_content(anvil, n) for n in names})
    assert Q.stage_transfer(anvil)[1] == 0
    shutil.copytree(anvil / Q.TRANSFER, delta / Q.TRANSFER)
    return anvil, delta


def localize(delta, **kw):
    args = dict(from_dir=delta / Q.TRANSFER, ckpt_dir=None, when=WHEN, now=AFTER, machine="aarch64")
    args.update(kw)
    return Q.localize(delta, args["from_dir"], args["ckpt_dir"], args["when"], args["now"], args["machine"])


# ============================================================================= sec. 2: select --final

def test_2_the_gate_refuses_before_anything_is_written(tmp_path, frozen_files):  # noqa: F811
    make_run(tmp_path, "q2_muonh_95_s1")
    for now, queue, why in ((AT_CUTOFF, "", "before the cutoff"), (None, "", "before the cutoff"),
                            (AFTER, None, "squeue failed"), (AFTER, "x\n", "squeue failed"),
                            (AFTER, "1|t12s33-h1|abc\n", "a 3-3 job is in the queue"),
                            (AFTER, "1|other|" + H40 + " t12s33 x\n", "a 3-3 job is in the queue")):
        with pytest.raises(Q.Refused) as e:
            Q.select_final(tmp_path, WHEN, now, queue)
        assert str(e.value) == why
    assert not (tmp_path / "q2").exists()
    # another user's job names, Q2's own jobs: not 3-3's
    assert Q.select_final(tmp_path, WHEN, AFTER, "5|q2_muonh_95_s1|" + H40 + " q2 run\n6|q2-check3|x y\n")[1] == 0


@pytest.mark.parametrize("place", ["/anvil/projects/x-cis261753", "/work/hdd/bjyc/ihasegawa",
                                   "/anvil/projects/x-cis261753/sub"])
def test_2_a_replaced_clock_or_queue_with_a_production_place_is_refused(place):
    with pytest.raises(Q.Refused) as e:
        Q.select_final(place, WHEN, AFTER, "", substituted=True)
    assert str(e.value) == "a replaced clock or queue with a production place"


def test_2_the_production_places_are_the_cluster_tables():
    table = TJ.table_of((REPO / TJ.SUBMIT).read_text())
    assert set(Q.PRODUCTION) == {table["ANVIL_PROJECT"], table["DELTAAI_PROJECT"]}
    assert Q.SQUEUE_COMMAND == 'squeue -h -u <user> -o "%i|%j|%k"'


def test_2_all_14_groups_are_looked_at_and_final_is_written(tmp_path, frozen_files):  # noqa: F811
    recs = {n: make_run(tmp_path, n) for n in ("q2_muonw_95_s1", "q2_muonh_95_s1", "q2_muonh_95_s2")}
    lines, code = Q.select_final(tmp_path, WHEN, AFTER, "")
    assert code == 0
    want = [f"{g.name} selected" if g.name in recs else f"{g.name} not selected: no counted complete run"
            for g in Q.GROUPS]
    assert lines == want + ["final: written, 3 of 14 selected"]
    sel = Q.places(tmp_path)["select"]
    final = json.loads((sel / "_final.json").read_text())
    assert final["spec"] == "14-7 part 2b sec. 2" and final["final"] is True and final["written_at"] == WHEN
    assert final["now_utc"] == "2026-11-26T05:00:00+00:00" and final["cutoff_utc"] == "2026-11-26T04:59:00+00:00"
    assert final["squeue"] == dict(command='squeue -h -u <user> -o "%i|%j|%k"', t12s33_jobs=0)
    assert final["n_selected"] == 3 and list(final["groups"]) == [g.name for g in Q.GROUPS]
    for g in Q.GROUPS:
        e = final["groups"][g.name]
        if g.name in recs:
            assert e == dict(selected=True, run_id=recs[g.name]["run_id"],
                             select_sha256=hashlib.sha256((sel / f"{g.name}.json").read_bytes()).hexdigest())
            c = json.loads((sel / f"{g.name}.json").read_text())
            assert c["run_id"] == recs[g.name]["run_id"] and c["selected_at"] == WHEN
        else:
            assert e == dict(selected=False, reason="no counted complete run")
            assert not (sel / f"{g.name}.json").exists()
    ok, text = screen_clean(lines, markers=[r["run_id"] for r in recs.values()] + [str(K), str(tmp_path)])
    assert ok, text


def test_2_a_group_whose_run_changed_is_not_selected_and_the_others_go_on(tmp_path, frozen_files):  # noqa: F811
    first = make_run(tmp_path, "q2_muonw_95_s1")
    other = make_run(tmp_path, "q2_muon2_929_s1")  # after it in the order of GROUPS
    assert Q.select(tmp_path, WHEN)[1] == 0  # an ordinary select before (it should not have run, sec. 9)
    sel = Q.places(tmp_path)["select"]
    before = (sel / "q2_muonw_95_s1.json").read_bytes()
    # a run of the slot that ended earlier now counts: the run chosen now is another
    make_run(tmp_path, "q2_muonw_95_s1", seed=11, purpose="stop_retry", end="2026-11-19T00:00:00-05:00")
    lines, code = Q.select_final(tmp_path, WHEN, AFTER, "")
    assert code == 0 and lines[-1] == "final: written, 1 of 14 selected"
    assert "q2_muonw_95_s1 not selected: the run chosen now is not the one in its file" in lines
    assert "q2_muon2_929_s1 selected" in lines
    final = json.loads((sel / "_final.json").read_text())
    assert final["groups"]["q2_muonw_95_s1"] == dict(selected=False,
                                                     reason="the run chosen now is not the one in its file")
    assert final["groups"]["q2_muon2_929_s1"]["run_id"] == other["run_id"]
    assert (sel / "q2_muonw_95_s1.json").read_bytes() == before and first["run_id"] in before.decode()


def test_2_a_file_whose_run_is_no_longer_chosen_is_not_selected(tmp_path, frozen_files):  # noqa: F811
    rec = make_run(tmp_path, "q2_muonh_975_s1")
    assert Q.select(tmp_path, WHEN)[1] == 0
    path = TT.ledger_path(tmp_path, rec["run_id"])
    r = read_ledger(path)
    r.update(invalid=True, invalid_reason="[t12s33:A] x")
    write_ledger(path, r)
    lines, code = Q.select_final(tmp_path, WHEN, AFTER, "")
    assert code == 0 and "q2_muonh_975_s1 not selected: the run chosen now is not the one in its file" in lines
    assert lines[-1] == "final: written, 0 of 14 selected"


def test_2_final_already_written_the_same_or_refused(tmp_path, frozen_files):  # noqa: F811
    make_run(tmp_path, "q2_muonh_95_s1")
    assert Q.select_final(tmp_path, WHEN, AFTER, "")[1] == 0
    sel = Q.places(tmp_path)["select"]
    first = {p.name: p.read_bytes() for p in sel.iterdir()}
    lines, code = Q.select_final(tmp_path, "2026-11-27T00:00:00-05:00", AFTER, "")
    assert code == 0 and lines[-1] == "final: already written, the same"
    assert {p.name: p.read_bytes() for p in sel.iterdir()} == first
    # a group that would be selected now but was not before: nothing written, refused
    make_run(tmp_path, "q2_muon1_95_s1")
    lines, code = Q.select_final(tmp_path, WHEN, AFTER, "")
    assert code == 1 and lines[-1] == "final: refused: the final file exists with other groups"
    assert "q2_muon1_95_s1 not selected: not written: the final file exists" in lines
    assert {p.name: p.read_bytes() for p in sel.iterdir()} == first


def test_2_main_reads_the_clock_and_squeue_once(tmp_path, frozen_files, monkeypatch, capsys):  # noqa: F811
    make_run(tmp_path, "q2_muonh_95_s1")
    monkeypatch.setenv("PROJECT", str(tmp_path))
    calls = []
    monkeypatch.setattr(Q, "utc_now", lambda: calls.append("clock") or AFTER)
    monkeypatch.setattr(FIT, "squeue_text", lambda: calls.append("squeue") or "")
    assert Q.main(["select", "--final"]) == 0
    out, err = capsys.readouterr()
    assert calls == ["clock", "squeue"] and err == "" and out.splitlines()[-1] == "final: written, 1 of 14 selected"
    monkeypatch.setattr(Q, "utc_now", lambda: AT_CUTOFF)
    assert Q.main(["select", "--final"]) == 2
    assert capsys.readouterr().err == "select --final: refused: before the cutoff\n"
    monkeypatch.setattr(Q, "utc_now", lambda: AFTER)
    monkeypatch.setattr(FIT, "squeue_text", lambda: None)
    assert Q.main(["select", "--final"]) == 2
    assert capsys.readouterr().err == "select --final: refused: squeue failed\n"


# ============================================================================= sec. 3: stage-transfer

def test_3_hard_links_select_copies_and_the_manifest(tmp_path):
    names = ("q2_muonh_95_s1", "q2_muon1_929_s1")
    contents = {n: hand_content(tmp_path, n) for n in names}
    groups = write_final(tmp_path, contents)
    lines, code = Q.stage_transfer(tmp_path)
    assert code == 0
    total = sum(p["bytes"] for c in contents.values() for p in c["points"])
    assert lines == [f"{g.name} staged" if g.name in names else f"{g.name} not selected" for g in Q.GROUPS] + [
        f"stage-transfer: 16 files, {total / 1e9:.1f} GB"]
    tr = tmp_path / "q2_transfer"
    for n, c in contents.items():
        for p in c["points"]:
            dst = tr / "checkpoints" / c["run_id"] / Path(p["path"]).name
            assert os.stat(dst).st_ino == os.stat(p["path"]).st_ino and os.path.samefile(dst, p["path"])
        assert (tr / "select" / f"{n}.json").read_bytes() == (tmp_path / "q2" / "select" / f"{n}.json").read_bytes()
    assert (tr / "select" / "_final.json").read_bytes() == (tmp_path / "q2" / "select" / "_final.json").read_bytes()
    assert sorted(p.name for p in (tr / "select").iterdir()) == sorted(["_final.json"] + [f"{n}.json" for n in names])
    m = json.loads((tr / "manifest.json").read_text())
    assert m["spec"] == "14-7 part 2b sec. 3" and m["linked"] is True and m["n_files"] == 16
    assert m["final_sha256"] == Q.sha256_of(tmp_path / "q2" / "select" / "_final.json")
    assert list(m["groups"]) == [g.name for g in Q.GROUPS if g.name in names]
    for n, c in contents.items():
        assert m["groups"][n] == dict(run_id=c["run_id"], select_sha256=groups[n]["select_sha256"],
                                      files=[dict(j=p["j"], name=Path(p["path"]).name, bytes=p["bytes"],
                                                  sha256=p["sha256"]) for p in c["points"]])
    assert not (tr / "folders.txt").exists()
    # again: the same lines, nothing changed
    before = {p: p.read_bytes() for p in tr.rglob("*") if p.is_file()}
    assert Q.stage_transfer(tmp_path) == (lines, 0)
    assert {p: p.read_bytes() for p in tr.rglob("*") if p.is_file()} == before
    ok, text = screen_clean(lines, markers=[c["run_id"] for c in contents.values()] + [str(tmp_path), "407"])
    assert ok, text


def test_3_an_existing_link_that_is_another_file_is_refused(tmp_path):
    c = hand_content(tmp_path, "q2_muonh_95_s1")
    write_final(tmp_path, {"q2_muonh_95_s1": c})
    dst = tmp_path / "q2_transfer" / "checkpoints" / c["run_id"] / Path(c["points"][2]["path"]).name
    dst.parent.mkdir(parents=True)
    shutil.copyfile(c["points"][2]["path"], dst)  # the same bytes, not the same file
    with pytest.raises(Q.ToolError) as e:
        Q.stage_transfer(tmp_path)
    assert str(e.value) == "q2_muonh_95_s1 j3: the file in the transfer folder is not the save"
    assert not (tmp_path / "q2_transfer" / "manifest.json").exists()


@pytest.mark.parametrize("what", ["folder", "name", "size", "missing", "hash", "run_id"])
def test_3_what_stage_transfer_refuses(tmp_path, what):
    c = hand_content(tmp_path, "q2_muonh_95_s1")
    p = c["points"][4]
    if what == "folder":
        other = tmp_path / "checkpoints" / "another_run" / Path(p["path"]).name
        other.parent.mkdir(parents=True)
        os.replace(p["path"], other)
        p["path"] = str(other)
    elif what == "name":
        new = Path(p["path"]).with_name("step01625.pt")
        os.replace(p["path"], new)
        p["path"] = str(new)
    write_final(tmp_path, {"q2_muonh_95_s1": c})
    sel = Q.places(tmp_path)["select"]
    if what == "size":
        with open(p["path"], "ab") as f:
            f.write(b"more")
    elif what == "missing":
        os.remove(p["path"])
    elif what == "hash":
        (sel / "q2_muonh_95_s1.json").write_text(json.dumps(c) + " ")
    elif what == "run_id":
        final = json.loads((sel / "_final.json").read_text())
        final["groups"]["q2_muonh_95_s1"]["run_id"] = "another_run"
        (sel / "_final.json").write_text(json.dumps(final))
    with pytest.raises(Q.ToolError) as e:
        Q.stage_transfer(tmp_path)
    assert not isinstance(e.value, Q.Refused)
    assert str(e.value) == {
        "folder": "q2_muonh_95_s1 j5: the save is not a step file in the folder of its run",
        "name": "q2_muonh_95_s1 j5: the save is not a step file in the folder of its run",
        "size": "q2_muonh_95_s1 j5: the size of the save is not the content's",
        "missing": "q2_muonh_95_s1 j5: the save is missing",
        "hash": "q2_muonh_95_s1: its content's hash is not the final file's",
        "run_id": "q2_muonh_95_s1: its content is not the final file's run"}[what]
    assert not (tmp_path / "q2_transfer" / "manifest.json").exists()
    if what in ("folder", "name", "hash", "run_id"):  # checked before anything is made
        assert not (tmp_path / "q2_transfer").exists()


def test_3_a_refused_hard_link_writes_folders_txt_and_exits_1(tmp_path, monkeypatch, capsys):
    contents = {n: hand_content(tmp_path, n) for n in ("q2_muonh_95_s1", "q2_muonw_975_s1")}
    write_final(tmp_path, contents)

    def refuse(src, dst):
        raise OSError(errno.EXDEV, "Invalid cross-device link")
    monkeypatch.setattr(os, "link", refuse)
    lines, code = Q.stage_transfer(tmp_path)
    assert code == 1 and lines == ["stage-transfer: hard link refused (EXDEV); folders.txt written"]
    tr = tmp_path / "q2_transfer"
    folders = (tr / "folders.txt").read_text().splitlines()
    assert folders == [str(Path(contents[n]["points"][0]["path"]).parent)
                       for n in ("q2_muonw_975_s1", "q2_muonh_95_s1")]  # the order of GROUPS
    assert not (tr / "manifest.json").exists() and not any((tr / "checkpoints").rglob("*.pt"))
    # the select/ copies are there for localize --ckpt-dir $PROJECT/checkpoints (the fallback of sec. 3)
    assert sorted(p.name for p in (tr / "select").iterdir()) == ["_final.json", "q2_muonh_95_s1.json",
                                                                 "q2_muonw_975_s1.json"]
    # an existing folders.txt is not written again
    (tr / "folders.txt").write_text("kept\n")
    assert Q.stage_transfer(tmp_path)[1] == 1 and (tr / "folders.txt").read_text() == "kept\n"
    monkeypatch.setenv("PROJECT", str(tmp_path))
    assert Q.main(["stage-transfer"]) == 1
    assert capsys.readouterr().out == "stage-transfer: hard link refused (EXDEV); folders.txt written\n"


def test_3_no_final_file_or_not_final_is_refused_at_the_gate(tmp_path, monkeypatch, capsys):
    with pytest.raises(Q.Refused) as e:
        Q.stage_transfer(tmp_path)
    assert str(e.value) == "no final file"
    sel = Q.places(tmp_path)["select"]
    sel.mkdir(parents=True)
    (sel / "_final.json").write_text(json.dumps(dict(final=False, groups={})))
    monkeypatch.setenv("PROJECT", str(tmp_path))
    assert Q.main(["stage-transfer"]) == 2
    assert capsys.readouterr().err == "stage-transfer: refused: the final file is not final\n"
    assert not (tmp_path / "q2_transfer").exists()


def test_3_select_copies_that_differ_are_refused(tmp_path):
    write_final(tmp_path, {"q2_muonh_95_s1": hand_content(tmp_path, "q2_muonh_95_s1")})
    d = tmp_path / "q2_transfer" / "select"
    d.mkdir(parents=True)
    (d / "_final.json").write_text("{}\n")
    with pytest.raises(Q.ToolError) as e:
        Q.stage_transfer(tmp_path)
    assert str(e.value) == "_final.json exists with other bytes"


# ============================================================================= sec. 4: localize

def test_4_localize_writes_the_contents_with_the_new_paths_and_the_chain(tmp_path):
    anvil, delta = transferred(tmp_path)
    lines, code = localize(delta)
    assert code == 0
    assert lines == [f"{g.name} localized" if g.name in ("q2_muonh_95_s1", "q2_muonw_975_s1")
                     else f"{g.name} not selected" for g in Q.GROUPS]
    tr = (delta / "q2_transfer").resolve()
    sel = Q.places(delta)["select"]
    assert (sel / "_final.json").read_bytes() == (anvil / "q2" / "select" / "_final.json").read_bytes()
    final_sha = Q.sha256_of(sel / "_final.json")
    for n in ("q2_muonh_95_s1", "q2_muonw_975_s1"):
        old = json.loads((anvil / "q2" / "select" / f"{n}.json").read_text())
        new = json.loads((sel / f"{n}.json").read_text())
        assert new["localized"] == dict(from_sha256=Q.sha256_of(tr / "select" / f"{n}.json"), final_sha256=final_sha,
                                        from_dir=str(tr), ckpt_dir=str(tr / "checkpoints"), at=WHEN)
        assert new["localized"]["from_sha256"] == Q.sha256_of(anvil / "q2" / "select" / f"{n}.json")
        for a, b in zip(old["points"], new["points"]):
            assert b["path"] == str(tr / "checkpoints" / old["run_id"] / Path(a["path"]).name)
            assert b["ledger_path"] == a["path"] and b["sha256"] == a["sha256"] and b["j"] == a["j"]
            assert Q.sha256_file(b["path"]) == b["sha256"]
        assert {k: v for k, v in new.items() if k not in ("points", "localized")} == \
            {k: v for k, v in old.items() if k != "points"}
        assert Q.final_chain(n, new, sel) == final_sha
    ok, text = screen_clean(lines, markers=[str(tmp_path), "run_q2"])
    assert ok, text


def test_4_already_localized_groups_are_not_hashed_again(tmp_path, monkeypatch):
    _, delta = transferred(tmp_path)
    assert localize(delta)[1] == 0
    sel = Q.places(delta)["select"]
    before = {p.name: p.read_bytes() for p in sel.iterdir()}

    def no_hash(path):
        raise AssertionError("sha256_file called")
    monkeypatch.setattr(Q, "sha256_file", no_hash)
    lines, code = localize(delta, when="2026-11-27T00:00:00-05:00")
    assert code == 0 and "q2_muonh_95_s1 already" in lines and "q2_muonw_975_s1 already" in lines
    assert {p.name: p.read_bytes() for p in sel.iterdir()} == before


def test_4_an_existing_content_that_differs_is_refused(tmp_path):
    _, delta = transferred(tmp_path)
    assert localize(delta)[1] == 0
    other = tmp_path / "other_ckpt"
    shutil.copytree(delta / "q2_transfer" / "checkpoints", other)
    lines, code = localize(delta, ckpt_dir=other)  # other paths than the ones written
    assert code == 1 and "q2_muonh_95_s1 refused: its content exists and differs" in lines


@pytest.mark.parametrize("what,why", [("hash", "j4: the hash of the save is not the content's"),
                                      ("size", "j4: the size of the save is not the content's"),
                                      ("missing", "j4: the save is missing"),
                                      ("select", "the content's hash is not the final file's"),
                                      ("no_content", "no content in the transfer folder")])
def test_4_what_localize_refuses_per_group(tmp_path, what, why):
    _, delta = transferred(tmp_path)
    tr = delta / "q2_transfer"
    c = json.loads((tr / "select" / "q2_muonh_95_s1.json").read_text())
    f = tr / "checkpoints" / c["run_id"] / Path(c["points"][3]["path"]).name
    if what == "hash":
        data = bytearray(f.read_bytes())
        data[0] ^= 1
        f.write_bytes(bytes(data))
    elif what == "size":
        f.write_bytes(f.read_bytes() + b"x")
    elif what == "missing":
        f.unlink()
    elif what == "select":
        (tr / "select" / "q2_muonh_95_s1.json").write_text(json.dumps(c))
    else:
        (tr / "select" / "q2_muonh_95_s1.json").unlink()
    lines, code = localize(delta)
    assert code == 1
    assert f"q2_muonh_95_s1 refused: {why}" in lines and "q2_muonw_975_s1 localized" in lines
    assert not (Q.places(delta)["select"] / "q2_muonh_95_s1.json").exists()
    ok, text = screen_clean(lines, markers=[str(tmp_path)])
    assert ok, text


def test_4_the_ckpt_dir_of_the_fallback(tmp_path):
    _, delta = transferred(tmp_path)
    ck = delta / "checkpoints"
    shutil.move(str(delta / "q2_transfer" / "checkpoints"), str(ck))
    lines, code = localize(delta, ckpt_dir=ck)
    assert code == 0
    new = json.loads((Q.places(delta)["select"] / "q2_muonh_95_s1.json").read_text())
    assert new["localized"]["ckpt_dir"] == str(ck.resolve())
    assert all(p["path"].startswith(str(ck.resolve()) + "/") for p in new["points"])


def test_4_the_gate_and_the_final_copy(tmp_path, monkeypatch, capsys):
    _, delta = transferred(tmp_path)
    for kw, why in ((dict(now=AT_CUTOFF), "before the cutoff"), (dict(machine="x86_64"), "uname -m is not aarch64"),
                    (dict(from_dir=tmp_path / "nowhere"), "no final file")):
        with pytest.raises(Q.Refused) as e:
            localize(delta, **kw)
        assert str(e.value) == why
    assert not (delta / "q2").exists()
    sel = Q.places(delta)["select"]
    sel.mkdir(parents=True)
    (sel / "_final.json").write_text("{}\n")
    with pytest.raises(Q.Refused) as e:
        localize(delta)
    assert str(e.value) == "the final file here exists with other bytes"
    assert sorted(p.name for p in sel.iterdir()) == ["_final.json"]
    (sel / "_final.json").unlink()
    final = delta / "q2_transfer" / "select" / "_final.json"
    final.write_text(json.dumps(dict(json.loads(final.read_text()), final=False)))
    monkeypatch.setenv("PROJECT", str(delta))
    monkeypatch.setattr(Q, "utc_now", lambda: AFTER)
    assert Q.main(["localize", "--from", str(delta / "q2_transfer")]) == 2
    assert capsys.readouterr().err == "localize: refused: " + (
        "the final file is not final\n" if os.uname().machine == "aarch64" else "uname -m is not aarch64\n")


# ============================================================================= sec. 5, 6: final_chain and the driver

def test_6_the_constants():
    assert D.BLOCK0_SHA256 == BLOCK0 and D.MEASURE_HALVES is True
    assert 304.2 * 112 / 3600 <= 25  # part 1 sec. 6-3


def chain_case(project, name, final_over=None, entry_over=None, loc_over=None):
    """The group's content (tests/test_q2_probe.py's write_group) localized by hand, and _final.json."""
    sel = Q.places(project)["select"]
    path = sel / f"{name}.json"
    c = json.loads(path.read_text())
    entry = dict(dict(selected=True, run_id=c["run_id"], select_sha256="e" * 64), **(entry_over or {}))
    (sel / "_final.json").write_text(json.dumps(dict(dict(final=True, groups={name: entry}), **(final_over or {}))))
    c["localized"] = dict(dict(from_sha256="e" * 64, final_sha256=Q.sha256_of(sel / "_final.json")),
                          **(loc_over or {}))
    path.write_text(json.dumps(c))
    return c


@pytest.mark.parametrize("what,why", [
    ("ok", None), ("no_final", "no final file"),
    ("final_sha", "the final file is not the one the content was localized from"),
    ("not_final", "the final file is not final"), ("not_selected", "the final file does not select the group"),
    ("not_in_final", "the final file does not select the group"),
    ("run_id", "the final file selects another run"),
    ("select_sha", "the final file's content hash is not the one the content was localized from"),
    ("loc_not_dict", "the content's localized is not a record")])
def test_5_final_chain(tmp_path, what, why):
    name = "q2_muonh_95_s1"
    sel = Q.places(tmp_path)["select"]
    sel.mkdir(parents=True)
    Q.write_new(sel / f"{name}.json", dict(group=name, run_id="r1"))
    kw = dict(final_sha=dict(loc_over=dict(final_sha256="0" * 64)), not_final=dict(final_over=dict(final=False)),
              not_selected=dict(entry_over=dict(selected=False)), run_id=dict(entry_over=dict(run_id="r2")),
              select_sha=dict(entry_over=dict(select_sha256="1" * 64))).get(what, {})
    c = chain_case(tmp_path, name, **kw)
    if what == "no_final":
        (sel / "_final.json").unlink()
    if what == "not_in_final":
        (sel / "_final.json").write_text(json.dumps(dict(final=True, groups={})))
        c["localized"]["final_sha256"] = Q.sha256_of(sel / "_final.json")
    if what == "loc_not_dict":
        c["localized"] = "x"
    if why is None:
        assert Q.final_chain(name, c, sel) == Q.sha256_of(sel / "_final.json")
    else:
        with pytest.raises(Q.ToolError) as e:
            Q.final_chain(name, c, sel)
        assert str(e.value) == why
    assert Q.final_chain(name, {k: v for k, v in c.items() if k != "localized"}, sel) is None


@pytest.fixture
def driver(small, monkeypatch):  # noqa: F811
    """The small driver of tests/test_q2_probe.py, with block 0 of the small data (spec 14-7 part 2b sec. 10-2)."""
    monkeypatch.setattr(D, "BLOCK0_SHA256", None)


def no_choose(*a, **k):
    raise AssertionError("choose called")


def test_6_a_localized_content_on_deltaai_is_not_chosen_again(driver, capfd, tmp_path, data_dir,  # noqa: F811
                                                              monkeypatch):
    name = "q2_muonh_975_s1"
    TQ.write_group(tmp_path, name, beta="975")
    chain_case(tmp_path, name)
    monkeypatch.setattr(Q, "choose", no_choose)
    code, out, err = TQ.run_driver(capfd, tmp_path, data_dir, name, extra=("--cluster", "deltaai"))
    assert code == 0 and err == "" and out.splitlines()[-1] == f"q2 {name} end" and TQ.screen_ok(out, name)
    led = TQ.ledger(tmp_path, name)
    assert led["status"] == "complete" and led["reselect"] == "skipped (final)"
    assert led["final_sha256"] == Q.sha256_of(Q.places(tmp_path)["select"] / "_final.json")
    assert led["block0_sha256_constant"] is None  # the fixture's; the real one is BLOCK0


@pytest.mark.parametrize("what", ["no_final", "final_sha", "not_final", "not_selected", "run_id", "select_sha",
                                  "anvil", "no_cluster"])
def test_6_the_stops_of_the_branch(driver, capfd, tmp_path, data_dir, monkeypatch, what):  # noqa: F811
    name = "q2_muonw_95_s1"
    TQ.write_group(tmp_path, name)
    kw = dict(final_sha=dict(loc_over=dict(final_sha256="0" * 64)), not_final=dict(final_over=dict(final=False)),
              not_selected=dict(entry_over=dict(selected=False)), run_id=dict(entry_over=dict(run_id="other")),
              select_sha=dict(entry_over=dict(select_sha256="1" * 64))).get(what, {})
    chain_case(tmp_path, name, **kw)
    if what == "no_final":
        (Q.places(tmp_path)["select"] / "_final.json").unlink()
    monkeypatch.setattr(Q, "choose", no_choose)
    extra = {"anvil": ("--cluster", "anvil"), "no_cluster": ()}.get(what, ("--cluster", "deltaai"))
    code, out, err = TQ.run_driver(capfd, tmp_path, data_dir, name, extra=extra)
    assert code == 2 and out == f"q2 {name} stop: check\n" and err == ""
    led = TQ.ledger(tmp_path, name)
    assert led["status"] == "stopped" and led["stop"]["code"] == "check" and "reselect" not in led
    assert led["points_measured"] == 0 and "block" not in led and "final_sha256" not in led
    assert "Traceback" in TQ.log_text(tmp_path, name)
    assert ("not deltaai" in led["stop"]["detail"]) is (what in ("anvil", "no_cluster"))


def test_6_without_localized_the_group_is_chosen_again(driver, capfd, tmp_path, data_dir, monkeypatch):  # noqa: F811
    name = "q2_muon2_929_s1"
    TQ.write_group(tmp_path, name, beta="929")
    calls = []
    monkeypatch.setattr(Q, "choose", lambda g, plan, runs: calls.append(g.name) or (None, dict(run_id=f"run_{name}"),
                                                                                     "x"))
    code, out, _ = TQ.run_driver(capfd, tmp_path, data_dir, name, extra=("--cluster", "anvil"))
    assert code == 0 and calls == [name]
    led = TQ.ledger(tmp_path, name)
    assert led["reselect"] == "done" and "final_sha256" not in led
    # a run chosen again that is another stops it (the stop of part 1 sec. 3-9, kept)
    monkeypatch.setattr(Q, "choose", lambda g, plan, runs: (None, dict(run_id="another"), "x"))
    code, out, _ = TQ.run_driver(capfd, tmp_path, data_dir, name, job="7002", extra=("--cluster", "anvil"))
    assert code == 2 and "reselect" not in TQ.ledger(tmp_path, name, "7002")


def test_6_a_check_group_has_no_reselect_field(driver, capfd, tmp_path, data_dir, monkeypatch):  # noqa: F811
    TQ.write_group(tmp_path, "q2chk_muonh")
    monkeypatch.setattr(Q, "final_chain", lambda *a: (_ for _ in ()).throw(AssertionError("final_chain called")))
    code, out, _ = TQ.run_driver(capfd, tmp_path, data_dir, "q2chk_muonh", extra=("--cluster", "deltaai"))
    assert code == 0 and "reselect" not in TQ.ledger(tmp_path, "q2chk_muonh")


def test_6_the_real_constant_stops_the_small_data_with_sha256(small, capfd, tmp_path, data_dir):  # noqa: F811
    TQ.write_group(tmp_path, "q2chk_muonw")
    out, led = TQ.stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "sha256")
    assert led["block0_sha256_constant"] == BLOCK0 and BLOCK0 in led["stop"]["detail"]


def test_6_the_drivers_diff_is_the_two_places_of_sec_6():
    """Sec. 6: the driver differs from the branch's start (origin/main a9fc7c2, the same file as part 2a's merge
    ddb2d46) only in the docstring, BLOCK0_SHA256 (and its comment) and the branch of 3-9."""
    old = subprocess.run(["git", "-C", str(REPO), "show", "a9fc7c2:scripts/track3_cmp_q2_probe.py"],
                         capture_output=True, text=True, check=True).stdout
    new = (REPO / "scripts" / "track3_cmp_q2_probe.py").read_text()

    def body(text):
        """The text after the module docstring, with the constant's two lines and the branch of 3-9 cut out."""
        rest = text.split('"""', 2)[2]
        rest = re.sub(r"# Sec\. 3-3: the SHA-256 of block 0[^\n]*\nBLOCK0_SHA256 = [^\n]*\n", "", rest)
        a = rest.index('        if group.kind == "q2":\n')
        b = rest.index("        cf = cooldown_frac(content)\n")
        return rest[:a] + rest[b:]
    assert body(old) == body(new)
    assert 'BLOCK0_SHA256 = "6cbab44df787c399571f346f4d0d4e689ff21607050622405541c9a61c3e1702"' in new


# ============================================================================= the chain with the real outputs

def test_the_chain_select_final_stage_transfer_localize_and_the_driver(driver, capfd, tmp_path, data_dir,  # noqa: F811
                                                                       frozen_files, monkeypatch):  # noqa: F811
    """Sec. 10-1: 3-3 records select can choose -> select --final -> stage-transfer -> (Globus) -> localize -> the
    driver's run() on DeltaAI: complete, not chosen again, the saves the content's."""
    name = "q2_muonh_95_s1"
    anvil, delta = tmp_path / "anvil", tmp_path / "delta"
    rec = make_run(anvil, name, torch_saves=True)
    lines, code = Q.select_final(anvil, WHEN, AFTER, "")
    assert code == 0 and f"{name} selected" in lines
    lines, code = Q.stage_transfer(anvil)
    assert code == 0 and f"{name} staged" in lines
    shutil.copytree(anvil / Q.TRANSFER, delta / Q.TRANSFER)
    lines, code = localize(delta)
    assert code == 0 and f"{name} localized" in lines
    monkeypatch.setattr(Q, "choose", no_choose)  # Anvil's records are not on DeltaAI
    code, out, err = TQ.run_driver(capfd, delta, data_dir, name, extra=("--cluster", "deltaai"))
    assert code == 0 and err == "" and out.splitlines()[-1] == f"q2 {name} end"
    led = TQ.ledger(delta, name)
    sel = Q.places(delta)["select"]
    assert led["status"] == "complete" and led["reselect"] == "skipped (final)" and led["run_id"] == rec["run_id"]
    assert led["final_sha256"] == Q.sha256_of(sel / "_final.json") == \
        Q.sha256_of(anvil / "q2" / "select" / "_final.json")
    assert led["select_sha256"] == Q.sha256_of(sel / f"{name}.json")
    content = json.loads((sel / f"{name}.json").read_text())
    for p, line in zip(content["points"], rec["saves"]):
        point = json.loads((Q.places(delta)["points"] / name / f"j{p['j']}.json").read_text())
        assert point["save"]["sha256"] == p["sha256"] == line["sha256"] and point["s"] == line["step"]
        assert point["save"]["path"] == p["path"] and p["path"].startswith(str((delta / Q.TRANSFER).resolve()))
        assert p["ledger_path"] == line["path"]


# ============================================================================= sec. 8-3: measurement_sequence

def led(job, status, code=None, j=None, skip=None, end="2026-11-27T00:00:00-05:00"):
    return dict(job_id=job, status=status, stop=None if code is None else dict(code=code, j=j, detail="x"),
                skip_j=skip, end_time=end)


def seq(meas, submitted, ended=None, running=(), skips=None):
    m = [(n, "g" if n == 0 else f"g_r{n}", x) for n, x in enumerate(meas)]
    ended = ended or {}
    return Q.measurement_sequence("g", m, submitted, lambda j: ended.get(j, True), running, skips)


@pytest.mark.parametrize("meas,submitted,ended,running,want", [
    # no measurement
    ([], [], {}, (), ("submit", None, "not submitted yet")),
    ([], ["1"], {"1": False}, (), ("wait", None, "a job is waiting or running")),
    ([], ["1"], {"1": None}, (), ("wait", None, "a submitted job is not in sacct")),
    ([], [], {}, ("9",), ("wait", None, "a job not in the submit record")),
    ([], ["1"], {}, (), ("submit", None, "the jobs ended without measuring: submitted again")),
    ([], ["1", "2"], {}, (), ("submit", None, "the jobs ended without measuring: submitted again")),
    ([], ["1", "2", "3"], {}, (), ("none", None, "jobs ended without measuring")),
    # one measurement
    ([led("1", "complete")], ["1"], {}, (), ("none", None, "complete")),
    ([led("1", "running")], ["1"], {"1": False}, (), ("wait", None, "a job is waiting or running")),
    ([led("1", "stopped", "oom", 3)], ["1"], {}, (), ("again", None, "the first measurement stopped: measured again")),
    ([led("1", "running")], ["1"], {}, (), ("again", None, "the first measurement stopped: measured again")),
    ([led("1", "stopped", "nan", 3)], ["1", "2"], {}, (),
     ("again", None, "the first measurement stopped: measured again")),
    ([led("1", "stopped", "nan", 3)], ["1", "2", "3"], {}, (),
     ("again", None, "the first measurement stopped: measured again")),
    ([led("1", "stopped", "nan", 3)], ["1", "2", "3", "4"], {}, (), ("none", None, "jobs ended without measuring")),
    # two measurements
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3)], ["1", "2"], {}, (),
     ("again", 3, "two nan stops at the same j: measured again without it")),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3)], ["1", "2", "5"], {}, (),
     ("again", 3, "two nan stops at the same j: measured again without it")),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 4)], ["1", "2"], {}, (), ("none", None, Q.NO_MORE)),
    ([led("1", "stopped", "nan", None), led("2", "stopped", "nan", None)], ["1", "2"], {}, (),
     ("none", None, Q.NO_MORE)),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "oom", 3)], ["1", "2"], {}, (), ("none", None, Q.NO_MORE)),
    ([led("1", "running"), led("2", "stopped", "nan", 3)], ["1", "2"], {}, (), ("none", None, Q.NO_MORE)),
    ([led("1", "stopped", "nan", 3), led("2", "complete")], ["1", "2"], {}, (), ("none", None, "complete")),
    # three: used up
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3), led("3", "stopped", "oom", 5, [3])],
     ["1", "2", "3"], {}, (), ("none", None, Q.NO_MORE)),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3), led("3", "complete", skip=[3])],
     ["1", "2", "3"], {}, (), ("none", None, "complete")),
])
def test_8_3_next(meas, submitted, ended, running, want):
    got = seq(meas, submitted, ended, running)
    assert got["ok"] is True and (got["next"], got["skip"], got["why"]) == want


@pytest.mark.parametrize("meas,submitted,why", [
    ([None], ["1"], "rule 1: a measurement folder has no ledger"),
    ([led("1", "complete")], ["2"], "rule 1: a measurement's job is not in the submit record"),
    ([led(None, "complete")], ["1"], "rule 1: a measurement's job is not in the submit record"),
    ([led("1", "failed")], ["1"], "rule 1: a ledger has another status than complete, stopped or running"),
    ([led("1", "complete"), led("2", "stopped", "nan", 3)], ["1", "2"],
     "rule 2: a measurement before the last did not stop or end running"),
    ([led("1", "stopped", "nan", 3, [3]), led("2", "complete")], ["1", "2"],
     "rule 3: the first or the second measurement skipped a j"),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3, [3])], ["1", "2"],
     "rule 3: the first or the second measurement skipped a j"),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 4), led("3", "complete", skip=[3])],
     ["1", "2", "3"], "rule 3: the third measurement is not the one after two nan stops at the same j"),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3), led("3", "complete")],
     ["1", "2", "3"], "rule 3: the third measurement is not the one after two nan stops at the same j"),
    ([led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3), led("3", "stopped", "nan", 4, [3]),
      led("4", "complete")], ["1", "2", "3", "4"], "rule 3: a fourth measurement"),
])
def test_8_3_the_rules(meas, submitted, why):
    got = seq(meas, submitted)
    assert got == dict(got, ok=False, why=why, next="none", skip=None)


def test_8_3_a_running_measurement_before_the_last_breaks_rule_2():
    got = seq([led("1", "running"), led("2", "complete")], ["1", "2"], ended={"1": False})
    assert got["ok"] is False and got["why"].startswith("rule 2")


def test_8_3_what_it_returns():
    got = seq([led("1", "stopped", "nan", 3, end="e1"), led("2", "running", end=None)], ["1", "5", "2", "6"],
              ended={"6": False})
    assert got["measurements"] == [
        dict(dir="g", n=0, job_id="1", state="stopped", stop_code="nan", stop_j=3, skip_j=None, end_time="e1"),
        dict(dir="g_r1", n=1, job_id="2", state="ended-running", stop_code=None, stop_j=None, skip_j=None,
             end_time=None)]
    assert got["jobs_without_measurement"] == ["5"] and got["next"] == "wait"


# ============================================================================= sec. 8-2: submit-plan

def plan_project(tmp_path, cluster="deltaai", selected=Q.ORDER, localized=True, name="p"):
    """$PROJECT with _final.json selecting the groups and their contents (localized ones, or not)."""
    p = tmp_path / name
    sel = Q.places(p)["select"]
    sel.mkdir(parents=True)
    groups = {n: dict(selected=True, run_id=f"run_{n}", select_sha256="e" * 64) if n in selected
              else dict(selected=False, reason=Q.NO_RUN) for n in Q.ORDER}
    Q.write_new(sel / Q.FINAL_NAME, dict(final=True, groups=groups))
    fsha = Q.sha256_of(sel / Q.FINAL_NAME)
    for n in selected:
        c = dict(group=n, run_id=f"run_{n}")
        if localized:
            c["localized"] = dict(from_sha256="e" * 64, final_sha256=fsha)
        Q.write_new(sel / f"{n}.json", c)
    return p


def measure(project, name, n, job, status, code=None, j=None, skip=None):
    pl = Q.places(project)
    folder = name if n == 0 else f"{name}_r{n}"
    (pl["points"] / folder).mkdir(parents=True)
    (pl["points"] / folder / "j1.json").write_text("not opened by the plan")
    pl["ledger"].mkdir(parents=True, exist_ok=True)
    (pl["ledger"] / f"{name}_j{job}.json").write_text(json.dumps(dict(led(job, status, code, j, skip),
                                                                      points_dir=folder, group=name)))


def submitted(project, *pairs, mode="run", skip=None):
    path = Q.submit_log_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for group, job in pairs:
            f.write(json.dumps(dict(at=WHEN, cluster="deltaai", mode=mode, group=group, job_id=job, commit=H40,
                                    time_limit="01:31:00", skip=skip, outcome="submitted")) + "\n")


def sacct(*rows):
    return "".join("|".join(str(x) for x in r) + "\n" for r in rows)


def plan_of(project, cluster="deltaai", now=AFTER, text=""):
    return Q.plan(project, cluster, now, text)


def test_8_2_the_order_and_the_first_submission(tmp_path):
    assert sorted(Q.ORDER) == sorted(g.name for g in Q.GROUPS) and Q.ORDER[:5] == (
        "q2_muonh_95_s1", "q2_muonh_975_s1", "q2_muonh_929_s1", "q2_muonh_95_s2", "q2_muonh_95_s3")
    assert Q.ORDER[5:] == tuple(f"q2_{m}_{b}_s1" for m in ("muonw", "muon1", "muon2") for b in ("95", "975", "929"))
    p = plan_project(tmp_path)
    got = plan_of(p)
    assert got["submits"] == [(n, None) for n in Q.ORDER] and got["state"] == "open"
    lines = got["lines"]
    assert lines[0] == "q2 plan: GPU hours: over 0.00, running 0.00, this 9.46, cap 30"
    assert lines[1:15] == [f"q2 plan: {n} submit not submitted yet" for n in Q.ORDER]
    assert lines[15:29] == [f"submit {n} -" for n in Q.ORDER] and lines[29:] == ["state open"]
    ok, text = screen_clean(lines, markers=[str(tmp_path), "run_q2"])
    assert ok, text


def test_8_2_the_time_and_the_budget_numbers():
    assert Q.T_POINT == 304.2 and Q.RUN_SECONDS == pytest.approx(2433.6) and Q.CAP_GPU_SECONDS == 108000
    minutes = math.ceil((8 * 304.2 * 1.5 + 30 * 60) / 60)
    assert f"{minutes // 60:02d}:{minutes % 60:02d}:00" == "01:31:00"
    assert Q.DEADLINE == datetime.datetime(2026, 12, 1, 4, 59, tzinfo=UTC) and PL.CUTOFF == AT_CUTOFF


@pytest.mark.parametrize("tres,gpus", [("billing=16,cpu=16,gres/gpu=2,mem=100G,node=1", 2),
                                       ("gres/gpu:gh200=1,gres/gpu=1", 1), ("gres/gpu=1,gres/gpu:gh200=1", 1),
                                       ("cpu=12,gres/gpu:h100=3", 3), ("", 1), ("billing=1,cpu=16", 1),
                                       ("gres/gpu:a=2,gres/gpu:b=5", 2)])
def test_8_2_the_gpus_of_alloctres(tres, gpus):
    assert Q.gpus_of(tres) == gpus


def test_8_2_the_budget_ended_running_and_the_cap(tmp_path):
    p = plan_project(tmp_path)
    t8 = Q.RUN_SECONDS
    # ended: 40,000 s x 2 GPUs + 3,600 s; running: pending (8t) and a long running job (its elapsed)
    rows = [("100", "q2-check", "COMPLETED", 40000, "gres/gpu:gh200=2,gres/gpu=2"),
            ("101", "q2-check2", "CANCELLED by 1234", 3600, "gres/gpu=1"),
            ("102", "q2-check3", "PENDING", 0, ""), ("103", "q2_muonh_95_s1", "RUNNING", 9000, "gres/gpu=1"),
            ("104", "t12s33-h1", "COMPLETED", 999999, "gres/gpu=1"), ("105", "q2_x", "RUNNING", 99999, "")]
    submitted(p, ("q2_muonh_95_s1", "103"))
    got = plan_of(p, text=sacct(*rows))
    over, running = 80000 + 3600, t8 + 9000
    assert got["gpu_hours"] == dict(ended=over / 3600, running=running / 3600)
    left = 108000 - over - running
    n = int(left // t8)
    assert n == 5 and got["submits"] == [(x, None) for x in Q.ORDER[1:1 + n]]
    cut = [x for x in Q.ORDER[1 + n:]]
    assert all(got["groups"][x]["reason"] == "not submitted: GPU hours cap" for x in cut)
    assert got["groups"]["q2_muonh_95_s1"]["next"] == "wait"
    assert got["lines"][0] == (f"q2 plan: GPU hours: over {over / 3600:.2f}, running {running / 3600:.2f}, this "
                               f"{n * t8 / 3600:.2f}, cap 30")
    assert f"q2 plan: {cut[0]} submit not submitted: GPU hours cap" in got["lines"]


def test_8_2_the_first_group_over_the_cap_cuts_every_later_one(tmp_path):
    p = plan_project(tmp_path)
    # 105,566 + 2,433.6 <= 108,000: the first fits, the second does not and every later one is cut too
    got = plan_of(p, text=sacct(("1", "q2-check", "COMPLETED", 105566, "gres/gpu=1")))
    assert got["submits"] == [("q2_muonh_95_s1", None)] and got["state"] == "open"
    assert [got["groups"][n]["reason"] for n in Q.ORDER[1:]] == ["not submitted: GPU hours cap"] * 13
    # 105,567 + 2,433.6 > 108,000: none fits; nothing runs, so the state is settled
    got = plan_of(p, text=sacct(("1", "q2-check", "COMPLETED", 105567, "gres/gpu=1")))
    assert got["submits"] == [] and got["state"] == "settled"
    assert [got["groups"][n]["next"] for n in Q.ORDER] == ["submit"] * 14


@pytest.mark.parametrize("text", [None, "1|q2-check|COMPLETED|10\n", "1|q2-check|COMPLETED|x|gres/gpu=1\n",
                                  "|q2-check|COMPLETED|10|\n", "1|q2-check||10|\n",
                                  "1|q2-check|COMPLETED|10|gres/gpu=x\n",
                                  "1|a|b|COMPLETED|10|\n"])
def test_8_2_sacct_failed_or_unreadable_is_refused(tmp_path, text):
    p = plan_project(tmp_path)
    with pytest.raises(Q.Refused) as e:
        plan_of(p, text=text)
    assert str(e.value) == ("sacct failed" if text is None else "a line of sacct cannot be read")


def test_8_2_the_gate_and_the_period(tmp_path):
    p = plan_project(tmp_path)
    with pytest.raises(Q.Refused) as e:
        plan_of(p, now=AT_CUTOFF)
    assert str(e.value) == "before the cutoff"
    assert plan_of(p, now=AT_DEADLINE)["state"] == "open"
    got = plan_of(p, now=LATE)
    assert got["state"] == "closed" and got["submits"] == [] and got["lines"][-1] == "state closed"
    assert got["groups"]["q2_muonh_95_s1"]["reason"] == "not submitted: after the deadline"
    assert got["lines"][0].endswith("this 0.00, cap 30")
    with pytest.raises(Q.Refused) as e:
        plan_of(tmp_path / "empty")
    assert str(e.value) == "no final file"
    Q.submit_log_path(p).write_text("not json\n")
    with pytest.raises(Q.Refused) as e:
        plan_of(p)
    assert str(e.value) == "the submit record cannot be read"


def test_8_2_not_selected_no_content_and_the_chain(tmp_path):
    p = plan_project(tmp_path, selected=Q.ORDER[1:])
    sel = Q.places(p)["select"]
    (sel / "q2_muonh_975_s1.json").unlink()
    c = json.loads((sel / "q2_muonh_929_s1.json").read_text())
    c["localized"]["from_sha256"] = "0" * 64
    (sel / "q2_muonh_929_s1.json").write_text(json.dumps(c))
    c = json.loads((sel / "q2_muonh_95_s2.json").read_text())
    del c["localized"]
    (sel / "q2_muonh_95_s2.json").write_text(json.dumps(c))
    (sel / "q2_muonh_95_s3.json").write_text("not json")
    got = plan_of(p)
    reasons = {n: got["groups"][n]["reason"] for n in Q.ORDER[:5]}
    assert reasons == {"q2_muonh_95_s1": "not selected", "q2_muonh_975_s1": "no content",
                       "q2_muonh_929_s1": "chain: the final file's content hash is not the one the content was "
                                          "localized from",
                       "q2_muonh_95_s2": "not localized", "q2_muonh_95_s3": "chain: the content cannot be read"}
    assert all(got["groups"][n]["next"] == "none" for n in Q.ORDER[:5])
    assert got["submits"] == [(n, None) for n in Q.ORDER[5:]]
    # on Anvil: a localized content is not measured there, one without localized is
    a = plan_project(tmp_path, name="a", localized=False)
    assert plan_of(a, "anvil")["submits"] == [(n, None) for n in Q.ORDER]
    assert plan_of(a, "deltaai")["groups"]["q2_muonh_95_s1"]["reason"] == "not localized"
    assert plan_of(p, "anvil")["groups"]["q2_muonw_95_s1"]["reason"] == "localized on anvil"


def test_8_2_measurements_and_the_records_of_the_plan(tmp_path):
    p = plan_project(tmp_path, selected=Q.ORDER[:4])
    a, b, c, d = Q.ORDER[:4]
    measure(p, a, 0, "11", "complete")
    measure(p, b, 0, "12", "stopped", "nan", 4)
    measure(p, b, 1, "13", "stopped", "nan", 4)
    measure(p, c, 0, "14", "running")
    submitted(p, (a, "11"), (b, "12"), (b, "13"), (c, "14"), (d, "15"))
    text = sacct(("11", a, "COMPLETED", 2000, "gres/gpu=1"), ("12", b, "COMPLETED", 300, "gres/gpu=1"),
                 ("13", b, "COMPLETED", 300, "gres/gpu=1"), ("14", c, "RUNNING", 100, "gres/gpu=1"),
                 ("15", d, "FAILED", 5, "gres/gpu=1"))
    got = plan_of(p, text=text)
    assert [(n, got["groups"][n]["next"]) for n in (a, b, c, d)] == [(a, "none"), (b, "again"), (c, "wait"),
                                                                     (d, "submit")]
    assert got["submits"] == [(b, 4), (d, None)] and got["state"] == "open"
    assert f"submit {b} 4" in got["lines"] and f"submit {d} -" in got["lines"]
    assert got["groups"][d]["jobs_without_measurement"] == ["15"]
    assert got["groups"][b]["measurements"][1]["dir"] == f"{b}_r1"
    ok, text_ = screen_clean(got["lines"], markers=[str(tmp_path)])
    assert ok, text_


def test_8_2_settled_and_open(tmp_path):
    p = plan_project(tmp_path, selected=Q.ORDER[:2])
    a, b = Q.ORDER[:2]
    measure(p, a, 0, "11", "complete")
    measure(p, b, 0, "12", "stopped", "load", 2)
    measure(p, b, 1, "13", "stopped", "load", 2)
    submitted(p, (a, "11"), (b, "12"), (b, "13"))
    ended = sacct(("11", a, "COMPLETED", 2000, ""), ("12", b, "COMPLETED", 30, ""), ("13", b, "COMPLETED", 30, ""))
    got = plan_of(p, text=ended)
    assert got["state"] == "settled" and got["submits"] == [] and got["lines"][-1] == "state settled"
    # a q2 job still in the queue (here a check job): open
    assert plan_of(p, text=ended + sacct(("16", "q2-check3", "PENDING", 0, "")))["state"] == "open"
    # a group waiting on a job sacct does not list: open
    submitted(p, (a, "17"))
    assert plan_of(p, text=ended)["state"] == "open"


# ============================================================================= sec. 8-4, 8-5: submit-log

def test_8_4_submitted_rows(tmp_path):
    lines, code = Q.submit_log_submitted(tmp_path, WHEN, "deltaai", "run", "q2_muonh_95_s2", "4242", H40, "01:31:00",
                                         "3")
    assert code == 0 and lines == ["submit-log: q2_muonh_95_s2 recorded as submitted"]
    Q.submit_log_submitted(tmp_path, WHEN, "anvil", "check3", "q2chk_muonh", "4243", H40, "00:30:00", "-")
    rows = [json.loads(x) for x in Q.submit_log_path(tmp_path).read_text().splitlines()]
    assert rows == [dict(at=WHEN, cluster="deltaai", mode="run", group="q2_muonh_95_s2", job_id="4242", commit=H40,
                         time_limit="01:31:00", skip=3, outcome="submitted"),
                    dict(at=WHEN, cluster="anvil", mode="check3", group="q2chk_muonh", job_id="4243", commit=H40,
                         time_limit="00:30:00", skip=None, outcome="submitted")]


@pytest.mark.parametrize("args", [("bridges2", "run", "q2_muonh_95_s1", "1", H40, "01:31:00", "-"),
                                  ("deltaai", "check", "q2chk_muonh", "1", H40, "01:31:00", "-"),
                                  ("deltaai", "check3", "q2chk_muonw", "1", H40, "00:30:00", "-"),
                                  ("deltaai", "check3", "q2chk_muonh", "1", H40, "00:30:00", "2"),
                                  ("deltaai", "run", "q2_muonh_95_s4", "1", H40, "01:31:00", "-"),
                                  ("deltaai", "run", "q2_muonh_95_s1", "1", H40, "01:31:00", "9"),
                                  ("deltaai", "run", "q2_muonh_95_s1", "1;x", H40, "01:31:00", "-"),
                                  ("deltaai", "run", "q2_muonh_95_s1", "1", "abc", "01:31:00", "-"),
                                  ("deltaai", "run", "q2_muonh_95_s1", "1", H40, "1:31", "-"),
                                  ("deltaai", "run", None, "1", H40, "01:31:00", "-")])
def test_8_4_rows_out_of_form_are_refused(tmp_path, args):
    with pytest.raises(Q.ToolError):
        Q.submit_log_submitted(tmp_path, WHEN, *args)
    assert not Q.submit_log_path(tmp_path).exists()


def test_8_5_settle(tmp_path):
    p = plan_project(tmp_path, selected=Q.ORDER[:2])
    a, b = Q.ORDER[:2]
    measure(p, a, 0, "11", "complete")
    submitted(p, (a, "11"), (b, "12"))
    running = sacct(("11", a, "COMPLETED", 2000, "gres/gpu=1"), ("12", b, "RUNNING", 50, "gres/gpu=1"))
    assert Q.submit_log_settle(p, "deltaai", WHEN, AFTER, running, head=H40) == (
        ["submit-log: the state is open; nothing written"], 1)
    assert len(Q.submit_log_path(p).read_text().splitlines()) == 2
    # closed: after the deadline, the running measurement written as running
    measure(p, b, 0, "12", "running")
    lines, code = Q.submit_log_settle(p, "deltaai", WHEN, LATE, running, head=H40)
    assert (lines, code) == (["submit-log: closed written"], 0)
    row = json.loads(Q.submit_log_path(p).read_text().splitlines()[-1])
    assert set(row) == {"at", "cluster", "outcome", "commit", "groups", "gpu_hours"}
    assert row["outcome"] == "closed" and row["commit"] == H40 and row["cluster"] == "deltaai" and row["at"] == WHEN
    assert list(row["groups"]) == list(Q.ORDER)
    assert set(row["groups"][a]) == {"selected", "ok", "why", "next", "reason", "measurements",
                                     "jobs_without_measurement"}
    assert row["groups"][b]["measurements"][0]["state"] == "running" and row["groups"][b]["next"] == "wait"
    assert row["groups"][a]["next"] == "none" and row["groups"][a]["why"] == "complete"
    assert row["groups"][Q.ORDER[2]] == dict(selected=False, ok=True, why="not submitted yet", next="none",
                                              reason="not selected", measurements=[], jobs_without_measurement=[])
    assert row["gpu_hours"] == dict(ended=2000 / 3600, running=Q.RUN_SECONDS / 3600)
    # a second time: already, nothing written; the plan shows the recorded state
    n = len(Q.submit_log_path(p).read_text().splitlines())
    assert Q.submit_log_settle(p, "deltaai", WHEN, LATE, running, head=H40) == (
        ["submit-log: already closed; nothing written"], 0)
    assert len(Q.submit_log_path(p).read_text().splitlines()) == n
    got = plan_of(p, now=AFTER, text=running)
    assert got["state"] == "closed" and got["submits"] == []


def test_8_5_after_a_settled_or_closed_row_nothing_is_submitted(tmp_path):
    p = plan_project(tmp_path, selected=Q.ORDER[:1])
    got = plan_of(p, now=LATE)
    assert got["groups"][Q.ORDER[0]]["next"] == "submit" and got["submits"] == []
    assert Q.submit_log_settle(p, "deltaai", WHEN, LATE, "", head=H40)[0] == ["submit-log: closed written"]
    got = plan_of(p, now=AFTER)  # before the deadline, the record is closed
    assert got["state"] == "closed" and got["submits"] == [] and got["already"]["outcome"] == "closed"
    assert got["groups"][Q.ORDER[0]]["reason"] == "not submitted: the submit record is closed"
    assert got["lines"][-1] == "state closed" and not any(x.startswith("submit ") for x in got["lines"])


def test_8_5_settled_row_and_main(tmp_path, monkeypatch, capsys):
    p = plan_project(tmp_path, selected=Q.ORDER[:1])
    measure(p, Q.ORDER[0], 0, "11", "complete")
    submitted(p, (Q.ORDER[0], "11"))
    monkeypatch.setenv("PROJECT", str(p))
    monkeypatch.setattr(Q, "utc_now", lambda: AFTER)
    monkeypatch.setattr(Q, "sacct_text", lambda: sacct(("11", Q.ORDER[0], "COMPLETED", 100, "gres/gpu=1")))
    assert Q.main(["submit-plan", "deltaai"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "state settled" and not any(x.startswith("submit ") for x in out)
    assert Q.main(["submit-log", "--settle", "deltaai"]) == 0
    assert capsys.readouterr().out == "submit-log: settled written\n"
    row = json.loads(Q.submit_log_path(p).read_text().splitlines()[-1])
    assert row["outcome"] == "settled" and re.fullmatch(r"[0-9a-f]{40}", row["commit"])
    assert Q.main(["submit-log", "--settle", "deltaai", "--group", "x"]) == 2
    assert capsys.readouterr().err == "submit-log: refused: --settle takes only the cluster\n"
    monkeypatch.setattr(Q, "sacct_text", lambda: None)
    assert Q.main(["submit-plan", "deltaai"]) == 2
    assert capsys.readouterr().err == "q2 plan: refused: sacct failed\n"


def test_8_the_plan_reads_no_point_record(tmp_path):
    """Sec. 9-4: the point records (q2/points/<group>/j<j>.json) are not opened before aggregate (made unreadable
    here: opening one would raise)."""
    p = plan_project(tmp_path, selected=Q.ORDER[:2])
    measure(p, Q.ORDER[0], 0, "11", "complete")
    measure(p, Q.ORDER[1], 0, "12", "stopped", "nan", 2)
    measure(p, Q.ORDER[1], 1, "13", "stopped", "nan", 2)
    submitted(p, (Q.ORDER[0], "11"), (Q.ORDER[1], "12"), (Q.ORDER[1], "13"))
    files = list(Q.places(p)["points"].rglob("j1.json"))
    assert len(files) == 3
    for f in files:
        f.chmod(0)
    try:
        with pytest.raises(PermissionError):
            files[0].read_text()
        got = plan_of(p, text=sacct(("11", Q.ORDER[0], "COMPLETED", 1, ""), ("12", Q.ORDER[1], "COMPLETED", 1, ""),
                                    ("13", Q.ORDER[1], "COMPLETED", 1, "")))
        assert got["submits"] == [(Q.ORDER[1], 2)]
        Q.submit_log_settle(p, "deltaai", WHEN, LATE, "", head=H40)
    finally:
        for f in files:
            f.chmod(0o644)


# ============================================================================= sec. 7: the job script

def test_7_the_job_script_run_measures_q2_group_only(tmp_path):
    tree = TJ.Tree(tmp_path)
    res = tree.job("deltaai", "run", SLURM_JOB_NAME="q2_muonh_95_s2", Q2_GROUP="q2_muonh_95_s2", Q2_SKIP_J="")
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.splitlines()[-4:] == ["q2 q2_muonh_95_s2 j1 ok 12.3", "q2 q2_muonh_95_s2 end",
                                            "q2 q2_muonh_95_s2 torchrun exit 0", "q2 job end: groups 1, exit 0 in 1"]
    assert "q2 job: checks passed: mode run, cluster deltaai, HEAD = SUBMIT_COMMIT" in res.stdout
    assert tree.recorded("torchrun") == [TJ.want_torchrun(tree, "q2_muonh_95_s2")]


def test_7_the_job_script_passes_the_skip(tmp_path):
    tree = TJ.Tree(tmp_path)
    res = tree.job("anvil", "run", SLURM_JOB_NAME="q2_muon1_929_s1", Q2_GROUP="q2_muon1_929_s1", Q2_SKIP_J="5")
    assert res.returncode == 0, res.stdout
    call = tree.recorded("torchrun")[0]
    want = TJ.want_torchrun(tree, "q2_muon1_929_s1", "anvil")
    assert call == want[:11] + ["--skip-j", "5"] + want[11:]


def test_7_the_job_script_check3(tmp_path):
    tree = TJ.Tree(tmp_path / "a")
    assert "the job name" in TJ.stopped(tree.job("deltaai", "check3"), tree)  # Tree.job's default name q2-check2
    res = tree.job("deltaai", "check3", SLURM_JOB_NAME="q2-check3")
    assert res.returncode == 0, res.stdout
    assert "q2 job: checks passed: mode check3, cluster deltaai, HEAD = SUBMIT_COMMIT" in res.stdout
    assert tree.recorded("torchrun") == [TJ.want_torchrun(tree, "q2chk_muonh")]


GROUP_14 = [g.name for g in Q.GROUPS]


@pytest.mark.parametrize("env,why", [
    (dict(Q2_GROUP="q2_muonh_95_s4", SLURM_JOB_NAME="q2_muonh_95_s4"), "Q2_GROUP is not one of"),
    (dict(Q2_GROUP="q2chk_muonh", SLURM_JOB_NAME="q2chk_muonh"), "Q2_GROUP is not one of"),
    (dict(Q2_GROUP="", SLURM_JOB_NAME=""), "Q2_GROUP is not one of"),
    (dict(Q2_GROUP="q2_muonh_95_s1", SLURM_JOB_NAME="q2_muonh_95_s2"), "the job name is not the one of the mode"),
    (dict(Q2_GROUP="q2_muonh_95_s1", SLURM_JOB_NAME="q2_muonh_95_s1", Q2_SKIP_J="9"), "Q2_SKIP_J is not"),
    (dict(Q2_GROUP="q2_muonh_95_s1", SLURM_JOB_NAME="q2_muonh_95_s1", Q2_SKIP_J="3,4"), "Q2_SKIP_J is not"),
    (dict(Q2_GROUP="q2_muonh_95_s1", SLURM_JOB_NAME="q2_muonh_95_s1", Q2_SKIP_J="0"), "Q2_SKIP_J is not")])
def test_7_the_job_script_refuses_run_inputs_out_of_form(tmp_path, env, why):
    tree = TJ.Tree(tmp_path)
    assert why in TJ.stopped(tree.job("deltaai", "run", **env), tree)


@pytest.mark.parametrize("mode", ["check", "check2", "check3"])
@pytest.mark.parametrize("var", ["Q2_GROUP", "Q2_SKIP_J"])
def test_7_the_check_modes_refuse_q2_group_and_skip(tmp_path, mode, var):
    tree = TJ.Tree(tmp_path)
    name = {"check": "q2-check", "check2": "q2-check2", "check3": "q2-check3"}[mode]
    res = tree.job("deltaai", mode, SLURM_JOB_NAME=name, **{var: "q2_muonh_95_s1" if var == "Q2_GROUP" else "3"})
    assert "Q2_GROUP or Q2_SKIP_J is set in a check mode" in TJ.stopped(res, tree)


def test_7_the_job_scripts_group_pattern_is_the_14_groups():
    text = (REPO / TJ.JOB).read_text()
    pattern = re.search(r"GROUP_RE='([^']+)'", text).group(1)
    names = {f"q2_{m}_{b}_s{s}" for m in Q.METHODS for b in Q.BETAS for s in (1, 2, 3)} | {"q2chk_muonh", "q2-check3"}
    assert {n for n in names if re.fullmatch(pattern, n)} == set(GROUP_14)
    assert re.search(r"GROUP_RE='([^']+)'", (REPO / TJ.SUBMIT).read_text()).group(1) == pattern
    assert all(Q.GROUP_NAME.fullmatch(n) for n in GROUP_14) and not Q.GROUP_NAME.fullmatch("q2_muonw_95_s2")


# ============================================================================= sec. 8-1: the submit script

FAKE_PYTHON_2B = """#!/bin/sh
case "$1" in
    -m) if [ "$2 $3" = "pip freeze" ]; then printf '%s\\n' "FREEZE_TEXT"; exit 0; fi ;;
    -c) if [ "$2" = pass ]; then [ -z "$FAKE_PY_FAIL" ]; exit $?; fi ;;
    scripts/track3_cmp_q2.py)
        echo "PROJECT=$PROJECT $*" >> "$CALLS.tool"
        if [ -n "$REAL_TOOL" ]; then exec REALPY -B WRAPPER "$@"; fi
        case "$2" in
            submit-plan) [ -z "$FAKE_PLAN_ERR" ] || echo "$FAKE_PLAN_ERR" >&2
                         [ -z "$FAKE_PLAN" ] || cat "$FAKE_PLAN"
                         exit "${FAKE_PLAN_EXIT:-0}" ;;
            submit-log) if [ "$3" = --settle ]; then
                            echo "submit-log: settled written"
                            exit "${FAKE_SETTLE_EXIT:-0}"
                        fi
                        echo "submit-log: recorded"
                        exit "${FAKE_LOG_EXIT:-0}" ;;
        esac ;;
esac
echo "python stand-in: unexpected $*" >&2
exit 3
"""
# The real tool, its clock replaced (FAKE_NOW): the submit script with the tool's real lines
WRAPPER = """import datetime, os, sys
sys.path.insert(0, SCRIPTS)
import track3_cmp_q2 as Q
if os.environ.get("FAKE_NOW"):
    Q.utc_now = lambda: datetime.datetime.fromisoformat(os.environ["FAKE_NOW"])
sys.exit(Q.main(sys.argv[2:]))
"""
FAKE_SBATCH_2B = """#!/bin/sh
{ for a in "$@"; do echo "$a"; done; echo --; } >> "$CALLS.sbatch"
if [ -n "$FAKE_LOCK_PROBE" ]; then
    if [ -d "$FAKE_LOCK_PROBE" ]; then echo held; else echo free; fi >> "$CALLS.lock"
fi
n=$(cat "$CALLS.n" 2> /dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$CALLS.n"
case ",$FAKE_SBATCH_FAIL," in
    *",$n,"*) echo "sbatch: error: stand-in" >&2; exit 1 ;;
esac
for a in "$@"; do
    if [ "$a" = --parsable ]; then echo "$((5000 + n))${FAKE_SUFFIX-;delta}"; exit 0; fi
done
echo "Submitted batch job 4242"
"""
# date -u +%s: FAKE_EPOCHS, one value per call and the last one repeated (the default: before the deadline); any other
# date is the real one
FAKE_DATE = """#!/bin/sh
if [ "$*" = "-u +%s" ]; then
    n=$(cat "$CALLS.date" 2> /dev/null || echo 0)
    n=$((n + 1))
    echo "$n" > "$CALLS.date"
    set -- ${FAKE_EPOCHS:-DEFAULT_EPOCH}
    [ "$n" -le "$#" ] || n=$#
    eval "echo \\${$n}"
    exit 0
fi
exec /bin/date "$@"
"""
FAKE_SACCT = """#!/bin/sh
echo "$*" >> "$CALLS.sacct"
[ -z "$FAKE_SACCT_FAIL" ] || exit 1
[ -z "$FAKE_SACCT" ] || cat "$FAKE_SACCT"
"""


class Tree2b(TJ.Tree):
    """tests/test_q2_job.py's tree with a python stand-in that also answers the tool (a canned plan, or the real tool
    with FAKE_NOW), sbatch answering --parsable with 5001, 5002, ..., and sacct."""

    def __init__(self, tmp):
        super().__init__(tmp)
        wrapper = tmp / "wrapper.py"
        wrapper.write_text(WRAPPER.replace("SCRIPTS", repr(str(REPO / "scripts"))))
        for b in self.envbin.values():
            (b / "python").write_text(FAKE_PYTHON_2B.replace("FREEZE_TEXT", TJ.FREEZE)
                                      .replace("REALPY", sys.executable).replace("WRAPPER", str(wrapper)))
        for path, body in ((self.bin / "sbatch", FAKE_SBATCH_2B), (self.bin / "sacct", FAKE_SACCT),
                           (self.bin / "date", FAKE_DATE.replace("DEFAULT_EPOCH", str(int(AFTER.timestamp()))))):
            path.write_text(body)
            path.chmod(0o755)

    def plan(self, *lines):
        path = self.tmp / "plan.txt"
        path.write_text("".join(x + "\n" for x in lines))
        return path

    @property
    def lock(self):
        return self.project["deltaai"] / "q2" / "submit.lock"

    def tool_calls(self):
        path = Path(f"{self.calls}.tool")
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def tree2b(tmp_path):
    return Tree2b(tmp_path)


def run_args(tree, cluster, group, skip=""):
    t = {k.split("_", 1)[1]: v for k, v in TJ.SPEC_TABLE.items() if k.startswith(cluster.upper() + "_")}
    args = [f"--account={t['ACCOUNT']}", f"--partition={t['PARTITION']}", "--gpus-per-node=1",
            f"--cpus-per-task={t['CPUS']}"] + ([f"--mem={t['MEM']}"] if t["MEM"] else [])
    return args + ["--parsable", f"--job-name={group}", "--time=01:31:00", f"--comment={tree.head} q2 run",
                   f"--export=ALL,Q2_MODE=run,Q2_CLUSTER={cluster},SUBMIT_COMMIT={tree.head},Q2_GROUP={group},"
                   f"Q2_SKIP_J={skip}", "--output=logs/%x-%j.out", TJ.JOB]


def check3_args(tree, cluster):
    return run_args(tree, cluster, "x")[:-7] + [
        "--parsable", "--job-name=q2-check3", "--time=00:30:00", f"--comment={tree.head} q2 check3",
        f"--export=ALL,Q2_MODE=check3,Q2_CLUSTER={cluster},SUBMIT_COMMIT={tree.head},Q2_GROUP=,Q2_SKIP_J=",
        "--output=logs/%x-%j.out", TJ.JOB]


@pytest.mark.parametrize("cluster", ["deltaai"])  # anvil: refused (revision 1 item 7)
def test_8_1_check3_dry_run_and_yes(tree2b, cluster):
    res = tree2b.submit(cluster, "check3", DRY_RUN="1")
    assert res.returncode == 0 and res.stderr == "", res.stderr
    lines = res.stdout.splitlines()
    assert lines[-1] == "DRY_RUN: nothing was submitted"
    assert shlex.split(lines[-2])[2:] == check3_args(tree2b, cluster)
    assert "q2 submit: the groups' content in $PROJECT/q2/select: q2chk_muonh" in lines
    assert tree2b.recorded("sbatch") == [] and tree2b.tool_calls() == []
    res = tree2b.submit(cluster, "check3", stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert tree2b.recorded("sbatch") == [check3_args(tree2b, cluster)]
    assert res.stdout.splitlines()[-1] == "submit q2-check3? type yes: q2 submit: q2-check3 submitted: job 5001"
    assert tree2b.tool_calls() == [
        f"PROJECT={tree2b.project[cluster]} scripts/track3_cmp_q2.py submit-log --submitted --cluster {cluster} --mode "
        f"check3 --group q2chk_muonh --job-id 5001 --commit {tree2b.head} --time-limit 00:30:00 --skip -"]


def test_8_1_check3_needs_its_content_and_takes_no_job_id(tree2b):
    TJ.refused(tree2b.submit("deltaai", "check3", "4242", DRY_RUN="1"), tree2b)
    (tree2b.project["deltaai"] / "q2" / "select" / "q2chk_muonh.json").unlink()
    assert "content" in TJ.refused(tree2b.submit("deltaai", "check3", DRY_RUN="1"), tree2b)


def test_8_1_check3_sbatch_failure_or_no_record(tree2b):
    res = tree2b.submit("deltaai", "check3", stdin="yes\n", FAKE_SBATCH_FAIL="1")
    assert res.returncode == 2
    assert res.stderr.splitlines()[-1] == "q2 submit: ERROR: sbatch failed; nothing more is submitted"
    assert tree2b.tool_calls() == []
    res = tree2b.submit("deltaai", "check3", stdin="yes\n", FAKE_LOG_EXIT="1")
    assert res.returncode == 2 and "could not be added to the submit record" in res.stderr
    res = tree2b.submit("deltaai", "check3", stdin="yes\n", FAKE_SUFFIX="x")
    assert res.returncode == 2 and "sbatch gave no job id" in res.stderr


PLAN_LINES = ("q2 plan: GPU hours: over 0.44, running 0.00, this 1.35, cap 30",
              "q2 plan: q2_muonh_95_s1 again the first measurement stopped: measured again",
              "q2 plan: q2_muonh_975_s1 again two nan stops at the same j: measured again without it",
              "submit q2_muonh_95_s1 -", "submit q2_muonh_975_s1 3", "state open")


@pytest.mark.parametrize("cluster", ["deltaai"])  # anvil: refused (revision 1 item 7)
def test_8_1_run_dry_run_prints_the_plan_and_one_line_per_group(tree2b, cluster):
    res = tree2b.submit(cluster, "run", DRY_RUN="1", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 0 and res.stderr == "", res.stderr
    lines = res.stdout.splitlines()
    assert lines[3] == "q2 submit: the groups' content in $PROJECT/q2/select: checked by the tool's submit-plan"
    assert lines[6:9] == list(PLAN_LINES[:3]) and lines[9] == "q2 submit: state open"
    assert [shlex.split(x)[2:] for x in lines[10:12]] == [run_args(tree2b, cluster, "q2_muonh_95_s1"),
                                                          run_args(tree2b, cluster, "q2_muonh_975_s1", "3")]
    assert all(x.startswith("DRY_RUN: sbatch ") for x in lines[10:12]) and lines[12:] == [
        "DRY_RUN: nothing was submitted"]
    assert tree2b.recorded("sbatch") == []
    assert tree2b.tool_calls() == [f"PROJECT={tree2b.project[cluster]} scripts/track3_cmp_q2.py submit-plan {cluster}"]


@pytest.mark.parametrize("answer,submitted", [("yes\n", True), ("no\n", False), ("", False)])
def test_8_1_run_only_yes_submits_and_each_job_is_recorded(tree2b, answer, submitted):
    res = tree2b.submit("deltaai", "run", stdin=answer, FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert [shlex.split(x)[1:] for x in lines[10:12]] == [run_args(tree2b, "deltaai", "q2_muonh_95_s1"),
                                                          run_args(tree2b, "deltaai", "q2_muonh_975_s1", "3")]
    if not submitted:
        assert lines[12:] == ["submit the groups above? type yes: not submitted"] and tree2b.recorded("sbatch") == []
        assert len(tree2b.tool_calls()) == 1
        return
    assert lines[12:] == ["submit the groups above? type yes: q2 submit: q2_muonh_95_s1 submitted: job 5001",
                          "q2 submit: q2_muonh_975_s1 submitted: job 5002"]
    assert tree2b.recorded("sbatch") == [run_args(tree2b, "deltaai", "q2_muonh_95_s1"),
                                         run_args(tree2b, "deltaai", "q2_muonh_975_s1", "3")]
    p = tree2b.project["deltaai"]
    assert tree2b.tool_calls()[1:] == [
        f"PROJECT={p} scripts/track3_cmp_q2.py submit-log --submitted --cluster deltaai --mode run --group {g} "
        f"--job-id {j} --commit {tree2b.head} --time-limit 01:31:00 --skip {s}"
        for g, j, s in (("q2_muonh_95_s1", 5001, "-"), ("q2_muonh_975_s1", 5002, "3"))]


def test_8_1_run_a_failed_sbatch_stops_the_rest(tree2b):
    res = tree2b.submit("deltaai", "run", stdin="yes\n", FAKE_PLAN=tree2b.plan(*PLAN_LINES), FAKE_SBATCH_FAIL="2")
    assert res.returncode == 2
    assert res.stderr.splitlines()[-1] == ("q2 submit: ERROR: sbatch failed for q2_muonh_975_s1; nothing more is "
                                           "submitted")
    assert len(tree2b.recorded("sbatch")) == 2 and len(tree2b.tool_calls()) == 2  # the plan, the first job's row


def test_8_1_run_refuses_when_submit_plan_fails_or_is_out_of_form(tree2b):
    err = TJ.refused(tree2b.submit("deltaai", "run", FAKE_PLAN_EXIT="2",
                                   FAKE_PLAN_ERR="q2 plan: refused: before the cutoff"), tree2b)
    assert err == "q2 submit: ERROR: submit-plan: q2 plan: refused: before the cutoff; nothing is submitted"
    for lines in (("submit q2_muonh_95_s4 -", "state open"), ("submit q2_muonh_95_s1 0", "state open"),
                  ("submit q2_muonh_95_s1 - x", "state open"), ("submit q2_muonh_95_s1 -",), ("state maybe",)):
        res = tree2b.submit("deltaai", "run", stdin="yes\n", FAKE_PLAN=tree2b.plan(*lines))
        assert res.returncode == 2 and "submit-plan gave" in res.stderr and tree2b.recorded("sbatch") == []
    TJ.refused(tree2b.submit("deltaai", "run", "x", DRY_RUN="1"), tree2b)


@pytest.mark.parametrize("state", ["settled", "closed", "open"])
def test_8_1_run_settle_is_called_for_settled_and_closed(tree2b, state):
    res = tree2b.submit("deltaai", "run", stdin="", FAKE_PLAN=tree2b.plan("q2 plan: x", f"state {state}"))
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert "q2 submit: no group to submit" in lines and tree2b.recorded("sbatch") == []
    settle = f"PROJECT={tree2b.project['deltaai']} scripts/track3_cmp_q2.py submit-log --settle deltaai"
    assert (settle in tree2b.tool_calls()) is (state != "open")
    assert ("submit-log: settled written" in lines) is (state != "open")
    res = tree2b.submit("deltaai", "run", DRY_RUN="1", FAKE_PLAN=tree2b.plan(f"state {state}"))
    assert res.stdout.splitlines()[-1] == "DRY_RUN: nothing was submitted" and settle not in tree2b.tool_calls()[-1:]
    if state != "open":
        res = tree2b.submit("deltaai", "run", FAKE_PLAN=tree2b.plan(f"state {state}"), FAKE_SETTLE_EXIT="1")
        assert res.returncode == 2 and res.stderr.startswith("q2 submit: ERROR: submit-log --settle: ")


def test_8_1_run_with_the_real_tool(tree2b, tmp_path):
    """The submit script with the real submit-plan and submit-log (the clock replaced, sacct a stand-in): the jobs
    submitted are those of the plan, the submit record gets their rows, a later run waits, and once the jobs ended
    measured the state is settled and written once."""
    p = tree2b.project["deltaai"]
    shutil.rmtree(p / "q2" / "select")
    plan_project(p.parent, selected=Q.ORDER[:2], name=p.name)
    sacct_file = tmp_path / "sacct.txt"
    sacct_file.write_text(sacct(("100", "q2-check", "COMPLETED", 1600, "gres/gpu=1")))
    env = dict(REAL_TOOL="1", FAKE_NOW=AFTER.isoformat(), FAKE_SACCT=sacct_file)
    res = tree2b.submit("deltaai", "run", stdin="yes\n", **env)
    assert res.returncode == 0, res.stdout + res.stderr
    lines = res.stdout.splitlines()
    assert "q2 plan: q2_muonh_95_s1 submit not submitted yet" in lines and "q2 submit: state open" in lines
    assert tree2b.recorded("sbatch") == [run_args(tree2b, "deltaai", "q2_muonh_95_s1"),
                                         run_args(tree2b, "deltaai", "q2_muonh_975_s1")]
    rows = [json.loads(x) for x in Q.submit_log_path(p).read_text().splitlines()]
    assert [(r["group"], r["job_id"], r["skip"], r["mode"], r["commit"]) for r in rows] == [
        ("q2_muonh_95_s1", "5001", None, "run", tree2b.head), ("q2_muonh_975_s1", "5002", None, "run", tree2b.head)]
    # the jobs are waiting: nothing to submit, open
    sacct_file.write_text(sacct(("100", "q2-check", "COMPLETED", 1600, "gres/gpu=1"),
                                ("5001", "q2_muonh_95_s1", "PENDING", 0, ""),
                                ("5002", "q2_muonh_975_s1", "RUNNING", 10, "gres/gpu=1")))
    res = tree2b.submit("deltaai", "run", stdin="yes\n", **env)
    assert res.returncode == 0 and "q2 submit: state open" in res.stdout and len(tree2b.recorded("sbatch")) == 2
    assert "q2 plan: q2_muonh_95_s1 wait a job is waiting or running" in res.stdout
    # both measured and complete: settled, written once
    measure(p, "q2_muonh_95_s1", 0, "5001", "complete")
    measure(p, "q2_muonh_975_s1", 0, "5002", "complete")
    sacct_file.write_text(sacct(("100", "q2-check", "COMPLETED", 1600, "gres/gpu=1"),
                                ("5001", "q2_muonh_95_s1", "COMPLETED", 2400, "gres/gpu=1"),
                                ("5002", "q2_muonh_975_s1", "COMPLETED", 2300, "gres/gpu=1")))
    res = tree2b.submit("deltaai", "run", stdin="", **env)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[-2:] == ["q2 submit: no group to submit", "submit-log: settled written"]
    res = tree2b.submit("deltaai", "run", stdin="", **env)
    assert res.stdout.splitlines()[-1] == "submit-log: already settled; nothing written"
    rows = [json.loads(x) for x in Q.submit_log_path(p).read_text().splitlines()]
    assert [r["outcome"] for r in rows] == ["submitted", "submitted", "settled"]
    assert rows[2]["groups"]["q2_muonh_95_s1"]["measurements"][0]["state"] == "complete"
    assert all(c == ["-X", "-n", "-P", "-u", c[4], "-S", "2026-11-19", "-o", "JobID,JobName,State,ElapsedRaw,AllocTRES"]
               for c in (x.split() for x in Path(f"{tree2b.calls}.sacct").read_text().splitlines()))
    ok, text = screen_clean([x for x in res.stdout.splitlines() if x.startswith("q2 plan")], markers=[str(tmp_path)])
    assert ok, text


def test_8_1_run_with_the_real_tool_before_the_cutoff(tree2b, tmp_path):
    env = dict(REAL_TOOL="1", FAKE_NOW=AT_CUTOFF.isoformat(), FAKE_SACCT=tmp_path / "none.txt")
    err = TJ.refused(tree2b.submit("deltaai", "run", **env), tree2b)
    assert err == "q2 submit: ERROR: submit-plan: q2 plan: refused: before the cutoff; nothing is submitted"


def test_8_1_the_old_modes_keep_their_lines(tree2b):
    """check and check2 are as in part 2a (no --parsable, sbatch's own output, no submit record)."""
    res = tree2b.submit("deltaai", "check2", "4242", stdin="yes\n")
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "submit q2-check2? type yes: Submitted batch job 4242"
    assert "--parsable" not in tree2b.recorded("sbatch")[0] and tree2b.tool_calls() == []


def test_8_1_the_scripts_output_has_no_k_step_value_or_path(tree2b, tmp_path):
    res = tree2b.submit("deltaai", "run", stdin="yes\n", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 0
    text = res.stdout + res.stderr
    assert str(tmp_path) not in text
    # the sbatch lines hold the cluster table and the HEAD only (checked above against run_args)
    text = "\n".join(x for x in text.splitlines() if not x.startswith(("sbatch ", "DRY_RUN: sbatch ")))
    for g in Q.GROUPS:
        text = text.replace(g.name, "")
    text = text.replace(tree2b.head, "")
    text = re.sub(r"(over|running|this) [0-9]+\.[0-9]{2}|cap 30|job 500[0-9]|\bq2\b|aarch64", "", text)
    assert not re.search(r"[0-9]", text), text


# ============================================================================= revision 1 (sec. 12): code review 1

@pytest.mark.parametrize("what,reason", [
    ("not localized", "not localized"), ("no content", "no content"),
    ("chain", "chain: the final file's content hash is not the one the content was localized from"),
    ("unreadable", "chain: the content cannot be read"), ("anvil", "localized on anvil")])
def test_r1_1_a_group_localize_can_still_fix_keeps_the_state_open(tmp_path, what, reason):
    """Item 1: the other selected group complete and no q2 job running; the one group not ready to measure keeps the
    state open before the deadline (submit-log --settle writes nothing); after it, closed."""
    p = plan_project(tmp_path, selected=Q.ORDER[:2])
    a, b = Q.ORDER[:2]
    sel = Q.places(p)["select"]
    cluster = "anvil" if what == "anvil" else "deltaai"
    if what == "anvil":  # a is measured on anvil (no localized), b was localized
        c = json.loads((sel / f"{a}.json").read_text())
        del c["localized"]
        (sel / f"{a}.json").write_text(json.dumps(c))
    c = json.loads((sel / f"{b}.json").read_text())
    if what == "not localized":
        del c["localized"]
    elif what == "chain":
        c["localized"]["from_sha256"] = "0" * 64
    (sel / f"{b}.json").write_text(json.dumps(c))
    if what == "no content":
        (sel / f"{b}.json").unlink()
    elif what == "unreadable":
        (sel / f"{b}.json").write_text("not json")
    measure(p, a, 0, "11", "complete")
    submitted(p, (a, "11"))
    text = sacct(("11", a, "COMPLETED", 2000, "gres/gpu=1"))
    got = plan_of(p, cluster, text=text)
    assert (got["groups"][a]["next"], got["groups"][a]["reason"]) == ("none", "complete")
    assert (got["groups"][b]["next"], got["groups"][b]["reason"]) == ("none", reason)
    assert got["submits"] == [] and got["state"] == "open" and got["lines"][-1] == "state open"
    assert plan_of(p, cluster, now=AT_DEADLINE, text=text)["state"] == "open"
    record = Q.submit_log_path(p).read_text()
    assert Q.submit_log_settle(p, cluster, WHEN, AFTER, text, head=H40) == (
        ["submit-log: the state is open; nothing written"], 1)
    assert Q.submit_log_path(p).read_text() == record
    assert plan_of(p, cluster, now=LATE, text=text)["state"] == "closed"
    assert Q.submit_log_settle(p, cluster, WHEN, LATE, text, head=H40) == (["submit-log: closed written"], 0)
    row = json.loads(Q.submit_log_path(p).read_text().splitlines()[-1])
    assert row["outcome"] == "closed" and row["groups"][b]["reason"] == reason


def test_r1_1_the_group_is_measured_once_localize_fixed_it(tmp_path):
    """Item 1: a group localized late is not dropped: open, then submitted, then settled once measured. A group that
    is not selected does not keep the state open."""
    p = plan_project(tmp_path, selected=Q.ORDER[:2])
    a, b = Q.ORDER[:2]
    path = Q.places(p)["select"] / f"{b}.json"
    good = path.read_text()
    c = json.loads(good)
    del c["localized"]
    path.write_text(json.dumps(c))
    measure(p, a, 0, "11", "complete")
    submitted(p, (a, "11"))
    rows = [("11", a, "COMPLETED", 2000, "gres/gpu=1")]
    assert plan_of(p, text=sacct(*rows))["state"] == "open"
    path.write_text(good)  # localize run again
    got = plan_of(p, text=sacct(*rows))
    assert got["submits"] == [(b, None)] and got["state"] == "open"
    measure(p, b, 0, "12", "complete")
    submitted(p, (b, "12"))
    rows.append(("12", b, "COMPLETED", 2000, "gres/gpu=1"))
    got = plan_of(p, text=sacct(*rows))
    assert got["state"] == "settled" and got["groups"][Q.ORDER[2]]["reason"] == "not selected"


RULE3_THIRD = "rule 3: the third measurement is not the one after two nan stops at the same j"
TWO_NAN = [led("1", "stopped", "nan", 3), led("2", "stopped", "nan", 3)]


@pytest.mark.parametrize("third,ended,row,want", [
    # running, no skip_j yet: waited for (the record has the j, or neither has one)
    (led("3", "running"), {"3": False}, None, (True, "wait", "a job is waiting or running")),
    (led("3", "running"), {"3": False}, 3, (True, "wait", "a job is waiting or running")),
    (led("3", "running"), {"3": None}, None, (True, "wait", "a submitted job is not in sacct")),
    # ended before the driver wrote skip_j: the record's skip is the j of rule 3
    (led("3", "stopped", "check"), {}, 3, (True, "none", Q.NO_MORE)),
    (led("3", "running"), {}, 3, (True, "none", Q.NO_MORE)),
    (led("3", "complete"), {}, 3, (True, "none", "complete")),
    # ended, and the record has another j or none: out of rule 3
    (led("3", "stopped", "check"), {}, 4, (False, "none", RULE3_THIRD)),
    (led("3", "stopped", "check"), {}, None, (False, "none", RULE3_THIRD)),
    (led("3", "running"), {}, None, (False, "none", RULE3_THIRD)),
    (led("3", "complete"), {}, None, (False, "none", RULE3_THIRD)),
    # running, the record has another j: out of rule 3 already
    (led("3", "running"), {"3": False}, 4, (False, "none", RULE3_THIRD)),
    # once written, the ledger's skip_j is the one read
    (led("3", "stopped", "oom", 5, [3]), {}, 4, (True, "none", Q.NO_MORE)),
    (led("3", "stopped", "oom", 5, []), {}, 3, (False, "none", RULE3_THIRD)),
])
def test_r1_2_a_third_measurement_whose_ledger_has_no_skip_j(third, ended, row, want):
    got = seq(TWO_NAN + [third], ["1", "2", "3"], ended, skips={"3": row})
    assert (got["ok"], got["next"], got["why"]) == want
    assert got["measurements"][2]["skip_j"] == third["skip_j"]  # recorded as the ledger has it


@pytest.mark.parametrize("row,want", [(None, (True, "again", "the first measurement stopped: measured again")),
                                      (3, (False, "none", "rule 3: the first or the second measurement skipped a j"))])
def test_r1_2_a_first_measurement_whose_ledger_has_no_skip_j(row, want):
    got = seq([led("1", "stopped", "check")], ["1"], skips={"1": row})
    assert (got["ok"], got["next"], got["why"]) == want


@pytest.mark.parametrize("skip,ok", [(3, True), (4, False), (None, False)])
def test_r1_2_the_plan_reads_the_skip_of_the_submit_record(tmp_path, skip, ok):
    p = plan_project(tmp_path, selected=Q.ORDER[:1])
    g = Q.ORDER[0]
    measure(p, g, 0, "11", "stopped", "nan", 3)
    measure(p, g, 1, "12", "stopped", "nan", 3)
    measure(p, g, 2, "13", "stopped", "check")  # stopped before the driver wrote skip_j
    submitted(p, (g, "11"), (g, "12"))
    submitted(p, (g, "13"), skip=skip)
    got = plan_of(p, text=sacct(*[(j, g, "COMPLETED", 100, "gres/gpu=1") for j in ("11", "12", "13")]))
    grp = got["groups"][g]
    assert (grp["ok"], grp["next"], grp["why"]) == ((True, "none", Q.NO_MORE) if ok else (False, "none", RULE3_THIRD))
    assert grp["measurements"][2]["skip_j"] is None and got["state"] == "settled"


def test_r1_3_check3_exports_q2_group_and_q2_skip_j_empty(tree2b):
    res = tree2b.submit("deltaai", "check3", DRY_RUN="1", Q2_GROUP="q2_muonh_95_s1", Q2_SKIP_J="3")
    assert res.returncode == 0, res.stderr
    line = res.stdout.splitlines()[-2]
    assert line.startswith("DRY_RUN: sbatch ") and shlex.split(line)[2:] == check3_args(tree2b, "deltaai")
    export = f"--export=ALL,Q2_MODE=check3,Q2_CLUSTER=deltaai,SUBMIT_COMMIT={tree2b.head},Q2_GROUP=,Q2_SKIP_J="
    assert export in shlex.split(line)
    for mode in (("check",), ("check2", "4242")):  # unchanged
        res = tree2b.submit("deltaai", *mode, DRY_RUN="1")
        assert res.returncode == 0 and "Q2_GROUP" not in res.stdout and "Q2_SKIP_J" not in res.stdout


LOCKED = ("q2 submit: ERROR: another submission is in progress; if none is, remove $PROJECT/q2/submit.lock; nothing "
          "is submitted")


@pytest.mark.parametrize("mode", ["check3", "run"])
def test_r1_4_a_lock_already_there_refuses_and_dry_run_takes_none(tree2b, mode):
    tree2b.lock.mkdir()
    res = tree2b.submit("deltaai", mode, stdin="yes\n", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 2 and res.stderr.splitlines() == [LOCKED] and res.stdout == ""
    assert tree2b.recorded("sbatch") == [] and tree2b.tool_calls() == [] and tree2b.lock.is_dir()
    # DRY_RUN takes no lock: it goes on and leaves the lock there
    res = tree2b.submit("deltaai", mode, DRY_RUN="1", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "DRY_RUN: nothing was submitted", res.stderr
    assert tree2b.lock.is_dir()
    tree2b.lock.rmdir()
    res = tree2b.submit("deltaai", mode, DRY_RUN="1", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    assert res.returncode == 0 and not tree2b.lock.exists()


@pytest.mark.parametrize("mode,stdin,env,code", [
    ("check3", "yes\n", {}, 0), ("check3", "no\n", {}, 0), ("check3", "yes\n", dict(FAKE_SBATCH_FAIL="1"), 2),
    ("check3", "yes\n", dict(FAKE_LOG_EXIT="1"), 2),
    ("run", "yes\n", {}, 0), ("run", "no\n", {}, 0), ("run", "yes\n", dict(FAKE_SBATCH_FAIL="2"), 2),
    ("run", "", dict(FAKE_PLAN_EXIT="2", FAKE_PLAN_ERR="q2 plan: refused: before the cutoff"), 2),
    ("run", "yes\n", dict(FAKE_EPOCHS=str(int(LATE.timestamp()))), 2)])
def test_r1_4_the_lock_is_held_while_submitting_and_removed_at_the_end(tree2b, mode, stdin, env, code):
    res = tree2b.submit("deltaai", mode, stdin=stdin, FAKE_PLAN=tree2b.plan(*PLAN_LINES), FAKE_LOCK_PROBE=tree2b.lock,
                        **env)
    assert res.returncode == code, res.stdout + res.stderr
    assert not tree2b.lock.exists()
    probe = Path(f"{tree2b.calls}.lock")
    assert (probe.read_text().split() if probe.exists() else []) == ["held"] * len(tree2b.recorded("sbatch"))


def test_r1_4_a_refused_check_after_the_lock_removes_it(tree2b):
    (tree2b.repo / "untracked.txt").write_text("x\n")
    err = TJ.refused(tree2b.submit("deltaai", "check3", stdin="yes\n"), tree2b)
    assert "clean" in err and not tree2b.lock.exists()


def test_r1_4_two_terminals_at_once(tree2b):
    """The first run holds the lock while it waits for its answer; the second is refused; the first submits."""
    env = tree2b.env(FAKE_ARCH="aarch64", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    first = subprocess.Popen(["/bin/bash", TJ.SUBMIT, "deltaai", "run"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=tree2b.repo)
    try:
        give_up = time.monotonic() + 60
        while not tree2b.lock.is_dir() and first.poll() is None and time.monotonic() < give_up:
            time.sleep(0.05)
        assert tree2b.lock.is_dir()
        second = tree2b.submit("deltaai", "run", stdin="yes\n", FAKE_PLAN=tree2b.plan(*PLAN_LINES))
        assert second.returncode == 2 and second.stderr.splitlines() == [LOCKED]
        out, err = first.communicate("yes\n", timeout=120)
    finally:
        if first.poll() is None:
            first.kill()
    assert first.returncode == 0, err
    assert out.splitlines()[-1] == "q2 submit: q2_muonh_975_s1 submitted: job 5002"
    assert len(tree2b.recorded("sbatch")) == 2 and not tree2b.lock.exists()


def test_r1_5_sacct_has_a_time_limit(tmp_path, monkeypatch, capsys):
    seen = {}

    def hangs(cmd, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(Q.subprocess, "run", hangs)
    assert Q.sacct_text() is None and seen["timeout"] == Q.SACCT_TIMEOUT == 60
    p = plan_project(tmp_path, selected=Q.ORDER[:1])
    monkeypatch.setenv("PROJECT", str(p))
    monkeypatch.setattr(Q, "utc_now", lambda: AFTER)
    assert Q.main(["submit-plan", "deltaai"]) == 2
    assert capsys.readouterr() == ("", "q2 plan: refused: sacct failed\n")
    assert Q.main(["submit-log", "--settle", "deltaai"]) == 2
    assert capsys.readouterr() == ("", "submit-log: refused: sacct failed\n")
    assert not Q.submit_log_path(p).exists()


def test_r1_6_the_scripts_deadline_is_the_tools():
    m = re.findall(r"^DEADLINE_EPOCH=([0-9]+)$", (REPO / TJ.SUBMIT).read_text(), re.M)
    assert len(m) == 1 and int(m[0]) == Q.DEADLINE.timestamp()


@pytest.mark.parametrize("epochs,sent,last", [
    # the first group before the deadline, the second at it: the rest is not submitted
    (f"{int(Q.DEADLINE.timestamp()) - 1} {int(Q.DEADLINE.timestamp())}", 1, "the deadline has passed"),
    (str(int(LATE.timestamp())), 0, "the deadline has passed"),
    ("x", 0, "the clock cannot be read")])
def test_r1_6_after_the_yes_the_deadline_is_read_before_each_sbatch(tree2b, epochs, sent, last):
    res = tree2b.submit("deltaai", "run", stdin="yes\n", FAKE_PLAN=tree2b.plan(*PLAN_LINES), FAKE_EPOCHS=epochs)
    assert res.returncode == 2
    assert res.stderr.splitlines()[-1] == f"q2 submit: ERROR: {last}; nothing more is submitted"
    assert tree2b.recorded("sbatch") == [run_args(tree2b, "deltaai", "q2_muonh_95_s1")][:sent]
    assert len(tree2b.tool_calls()) == 1 + sent  # the plan and a row per job submitted; no settle
    assert not tree2b.lock.exists()


@pytest.mark.parametrize("dry", ["1", None])
@pytest.mark.parametrize("mode", ["check3", "run"])
def test_r1_7_check3_and_run_refuse_anvil(tree2b, mode, dry):
    res = tree2b.submit("anvil", mode, stdin="yes\n", DRY_RUN=dry, FAKE_PLAN=tree2b.plan(*PLAN_LINES))
    err = TJ.refused(res, tree2b)
    assert err == "q2 submit: ERROR: this mode runs on deltaai only, the place of Q2; nothing is submitted"
    assert res.stdout == "" and tree2b.tool_calls() == []
    assert not (tree2b.project["anvil"] / "q2" / "submit.lock").exists()
    # check and check2 still run on anvil
    assert tree2b.submit("anvil", "check", DRY_RUN="1").returncode == 0
