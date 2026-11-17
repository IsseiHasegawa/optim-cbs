"""Spec 14-6 sec. 14 (exp03 TODO12 stages 3-2 and 3-3): scripts/track3_cmp_t12s33.py, the tool's first stage:
lr-table, sb-table, status, unstop, invalidate, dry-plan, count-runs and pair-stop. No output holds a K of 3-2 and 3-3,
a run_id or a loss (markers in the synthetic ledgers). CPU only, no Slurm (its readers are replaced), no network."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_s31 as S  # noqa: E402
import track3_cmp_t12s33 as T  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402

MARK_K = 3275  # a K of 3-3 that no output may show (the runs below use it)


def no_values(text, *run_ids):
    assert not any(r in text for r in run_ids), text
    assert "exp03-step6" not in text and f"K{MARK_K}" not in text and str(MARK_K) not in text
    assert not any(m in text for m in TP.LOSS_MARKERS), text


# ----------------------------------------------------------------------------- lr-table

def run_lr(tmp_path, monkeypatch, capsys, sel_bytes):
    monkeypatch.setattr(PL, "SELECT_SHA256", hashlib.sha256(sel_bytes).hexdigest())
    src, out = tmp_path / "select.json", tmp_path / "lr.json"
    src.write_bytes(sel_bytes)
    rc = T.main(["lr-table", "--select", str(src), "--out", str(out)])
    cap = capsys.readouterr()
    return rc, (json.loads(out.read_text()) if out.exists() else None), cap


def test_lr_table_is_the_select_copys_with_no_check_needed(tmp_path, monkeypatch, capsys):
    sb = TP.select_bytes()
    rc, table, cap = run_lr(tmp_path, monkeypatch, capsys, sb)
    assert rc == 0, cap.err
    sel = json.loads(sb)
    assert table["select_sha256"] == hashlib.sha256(sb).hexdigest() and len(table["entries"]) == 60
    for row, e in zip(table["entries"], sel["lr_table"]["entries"]):
        assert (row["method"], row["beta"], row["batch"], row["m"]) == (e["method"], e["beta"], e["batch"], e["m"])
        assert row["check_status"] == "not_needed" and row["check_reasons"] == []
    assert len(PL.check_lr_table(table, sel)) == 60
    assert not any(TP.l0_of(c) in json.dumps(table) for c in S.CONDITIONS)  # no loss of 3-1 is copied
    rc, _, cap = run_lr(tmp_path, monkeypatch, capsys, sb)
    assert rc == 1 and "exists" in cap.err  # never overwritten


def test_lr_table_the_checks_wait_where_todo12_md_700_says(tmp_path, monkeypatch, capsys):
    case_c = next(c for c in S.CONDITIONS if c.name == "muonh_B524288_b975")
    sb = TP.select_bytes(e4=[("w", 131072)], four_needed=("dref_muonh",), cluster_needed=(case_c.name,))
    rc, table, cap = run_lr(tmp_path, monkeypatch, capsys, sb)
    assert rc == 0, cap.err
    for row in table["entries"]:
        pt = PL.Point(row["method"], row["beta"], row["batch"])
        why = row["check_reasons"]
        assert ("revision 7 (4)" in why) == (pt.pair == "h")
        assert ("revision 7 (3)" in why) == (case_c.name in row["sources"])
        assert ("E4" in why) == (pt.pair == "w" and any("_B131072_" in s for s in row["sources"]))
        assert row["check_status"] == ("waiting" if why else "not_needed")
    w = [r for r in table["entries"] if "E4" in r["check_reasons"]]
    assert {(r["method"], r["batch"]) for r in w} >= {("muonw", 131072), ("muonw", 262144), ("muon1", 131072)}


@pytest.mark.parametrize("change,err", [("partial", "not complete"), ("four", "four[]"), ("sha", "SHA-256")])
def test_lr_table_refusals(tmp_path, monkeypatch, capsys, change, err):
    sel = TP.select_output()
    if change == "partial":
        sel["complete"] = False
    if change == "four":
        del sel["four"][0]["check_needed"]
    sb = json.dumps(sel).encode()
    if change == "sha":
        src, out = tmp_path / "select.json", tmp_path / "lr.json"
        src.write_bytes(sb)
        rc = T.main(["lr-table", "--select", str(src), "--out", str(out)])
        cap = capsys.readouterr()
    else:
        rc, _, cap = run_lr(tmp_path, monkeypatch, capsys, sb)
    assert rc == 1 and err in cap.err


# ----------------------------------------------------------------------------- sb-table

def replica(tmp):
    """Bridges-2's ledgers as the replica holds them: 3-1's runs (i), stage 2's (ii), TODO8's (iii) and others left
    out; every one with a loss field that sb-table must not read."""
    d = tmp / "replica" / "ledger" / "runs"
    d.mkdir(parents=True)
    loss = dict(final_val_loss_text=TP.LOSS_MARKERS[0], final_val_loss=float(TP.LOSS_MARKERS[0]),
                val_curve=[[0, TP.LOSS_MARKERS[1]]])

    def s31(test, method, batch, s, job, **over):
        rec = dict(experiment="exp03", todo="todo12", stage=3, test=test, role=f"step6_muoncmp_s3_{test}",
                   cmp_method=method, batch_tokens=batch, cluster="bridges2", status="complete", step_seconds=s,
                   run_id=CL.train_run_id(3, test, method, batch, 3250, 0, job), **loss)
        rec.update(over)
        (d / f"{rec['run_id']}.json").write_text(json.dumps(rec))
    s31("lr95c", "muonw", 131072, 0.30, "1")
    s31("lr95n1", "muonh", 131072, 0.31, "2")
    s31("lr95c", "muon2", 524288, 1.10, "3")
    s31("lr95p1", "muonh", 2097152, 4.40, "4")
    s31("lr95c", "muonw", 2097152, 4.20, "5")
    s31("lr975c", "muonh", 131072, 9.0, "6")  # another beta: left out
    s31("lr95c", "muonw", 524288, 9.0, "7", invalid=True)  # invalid: left out
    s31("lr95c", "muonw", 524288, 9.0, "8", cluster="anvil")  # Anvil's: left out
    s31("lr95c", "muonw", 524288, 9.0, "9", status="failed")  # not complete: left out
    s31("repro", "muonh", 524288, 1.15, "10", stage=2, role="step6_muoncmp_s2_repro")
    s31("repro", "muonw", 524288, 1.12, "11", stage=2, role="step6_muoncmp_s2_repro")
    for b, t, n in ((131072, 3900.0, 13000), (262144, 3575.0, 6500), (524288, 3575.0, 3250), (1048576, 3412.5, 1625),
                    (2097152, 3577.0, 813), (524288, 3900.0, 3000)):
        rid = f"exp03-step4-todo8_muonw_B{b}_K{n}_j{b + n}"
        (d / f"{rid}.json").write_text(json.dumps(dict(
            experiment="exp03", todo="todo8", role="step4_sweep", run_id=rid, batch_tokens=b, status="complete",
            final_train_time_s=t, final_step=n, final_val_loss_full=float(TP.LOSS_MARKERS[2]))))
    lst = tmp / "list_anvil.txt"
    lst.write_text("the list\n")
    return d, lst


def test_sb_table_the_rule_of_sec_13(tmp_path, monkeypatch, capsys):
    d, lst = replica(tmp_path)
    monkeypatch.setattr(T, "REPLICA_LIST_SHA256", hashlib.sha256(b"the list\n").hexdigest())
    out = tmp_path / "sb.json"
    assert T.main(["sb-table", "--replica-ledger", str(d), "--replica-list", str(lst), "--out", str(out)]) == 0
    capsys.readouterr()
    data = json.loads(out.read_text())
    s = {int(k): v for k, v in data["s"].items()}
    t8 = {131072: 0.3, 262144: 0.55, 524288: (1.1 + 1.3) / 2, 1048576: 2.1, 2097152: 3577.0 / 813}
    assert s[131072] == 0.31 and s[524288] == 1.15 and s[2097152] == 4.40  # (i) and (ii) only, the largest
    assert s[262144] == pytest.approx(max(0.31 * t8[262144] / t8[131072], 1.15 * t8[262144] / t8[524288]))
    assert s[1048576] == pytest.approx(max(1.15 * t8[1048576] / t8[524288], 4.40 * t8[1048576] / t8[2097152]))
    assert {c["source"] for c in data["candidates"]} == {"i", "ii", "iii"}
    assert all(len(c["ledger_sha256"]) == 64 for c in data["candidates"])
    assert data["replica_list_sha256"] == hashlib.sha256(b"the list\n").hexdigest()
    text = out.read_text()
    assert not any(m in text for m in TP.LOSS_MARKERS)
    assert len(PL.check_sb_table(data)) == 5


def test_sb_table_keeps_no_loss_field(tmp_path):
    d, _ = replica(tmp_path)
    for p in d.glob("*.json"):
        rec, _ = T.read_kept(p)
        assert not {k for k in rec if "loss" in k or k == "val_curve"}
        assert set(rec) <= T.SB_KEEP


def test_sb_table_refuses_another_list(tmp_path, capsys):
    d, lst = replica(tmp_path)
    assert T.main(["sb-table", "--replica-ledger", str(d), "--replica-list", str(lst), "--out",
                   str(tmp_path / "sb.json")]) == 1
    assert "the replica's list" in capsys.readouterr().err


# ----------------------------------------------------------------------------- status, unstop, invalidate, count-runs

class Proj:
    """$PROJECT with 3-3 ledgers and the records of two jobs of w1 and one of h2."""

    def __init__(self, tmp, monkeypatch):
        self.project = tmp / "project"
        monkeypatch.setenv("PROJECT", str(self.project))
        self.led = self.project / "ledger" / "runs_t12s33"
        self.plan = self.project / "ledger" / "t12s33_plan"
        self.plan.mkdir(parents=True)
        a = TP.make_rec(self.project, PL.Point("muonw", "95", 524288), MARK_K, 1, job="40000001", serial=1,
                        L=TP.LOSS_MARKERS[0], saves=())
        b = TP.make_rec(self.project, PL.Point("muon1", "95", 524288), MARK_K, 1, job="40000001", serial=2,
                        outcome="d4", L=TP.LOSS_MARKERS[1], saves=())
        c = TP.make_rec(self.project, PL.Point("muonh", "975", 524288), MARK_K, 1, job="40000002", serial=1,
                        outcome="tree", L=TP.LOSS_MARKERS[2], lr="0.7071067811865476", saves=(), label="h2")
        self.recs = (a, b, c)
        lines = {"40000001": ("t12s33-w1", [(a, [7]), (b, [4])]), "40000002": ("t12s33-h2", [(c, [5])])}
        for job, (name, recs) in lines.items():
            body = [dict(kind="job_start")]
            for i, (r, rows) in enumerate(recs, 1):
                body += [dict(kind="before", serial=i, point=PL.point_of_rec(r).name, test=r["test"], K=MARK_K,
                              seed=1, saves=[], lr_mult=repr(r["lr_mult"]), run_id=r["run_id"]),
                         dict(kind="after", serial=i, run_id=r["run_id"], rows=rows)]
            body.append(dict(kind="job_end", reason="group_stop"))
            (self.plan / f"{name}_j{job}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in body))
        monkeypatch.setattr(T.CL, "queue_job_names", lambda: [])
        monkeypatch.setattr(T, "queue", lambda: {"40000003": ("t12s33-w3", "PENDING", "0:00")})
        monkeypatch.setattr(T, "sacct_rows", lambda: {
            "40000001": ("t12s33-w1", "COMPLETED", "2026-11-18T00:00:00", "10:00:00"),
            "40000002": ("t12s33-h2", "COMPLETED", "2026-11-18T00:00:00", "11:00:00")})
        monkeypatch.setattr(T, "accrue_time", lambda job: "2026-11-18T01:00:00")

    @property
    def run_ids(self):
        return [r["run_id"] for r in self.recs]


def test_status_shows_no_value(tmp_path, monkeypatch, capsys, frozen_files):
    p = Proj(tmp_path, monkeypatch)
    assert T.main(["status"]) == 0
    out = capsys.readouterr().out
    no_values(out, *p.run_ids)
    assert "w1 job 40000001 (t12s33-w1): COMPLETED, elapsed 10:00:00, runs finished 2" in out
    assert "w3 job 40000003 (t12s33-w3): PENDING, AccrueTime 2026-11-18T01:00:00" in out
    assert "pair w: stop yes; (job 40000001, serial 002) D4" in out and "pair h: stop no" in out
    assert "runs that stopped a job (candidates of kind A): (job 40000002, serial 001) tree_changed" in out
    assert "first wave (w1, h1, w2, h2) started or ended: no" in out and "ended group_stop" in out


def test_unstop(tmp_path, monkeypatch, capsys, frozen_files):
    p = Proj(tmp_path, monkeypatch)
    assert T.main(["unstop", "--job", "40000001", "--serial", "001", "--reason", "x"]) == 1
    err = capsys.readouterr().err
    assert "stops neither its pair" in err
    no_values(err, *p.run_ids)
    assert T.main(["unstop", "--job", "40000001", "--serial", "002", "--reason", "the cause is not an error"]) == 0
    assert capsys.readouterr().out == "1件足した\n"
    # sec. 20-1 2: a run that stopped a job (class 5, the tree changed) is accepted too, its kind recorded
    assert T.main(["unstop", "--job", "40000002", "--serial", "001", "--reason", "a pull, not an error"]) == 0
    assert capsys.readouterr().out == "1件足した\n"
    rows = [json.loads(x) for x in (p.plan / "unstop.jsonl").read_text().splitlines()]
    assert [(r["run_id"], r["kind"]) for r in rows] == [(p.run_ids[1], "D4"), (p.run_ids[2], "tree_changed")]
    assert rows[0]["reason"] == "the cause is not an error"
    assert T.main(["status"]) == 0
    assert "(job 40000002, serial 001) tree_changed released" in capsys.readouterr().out
    assert T.main(["unstop", "--job", "40000001", "--serial", "002", "--reason", "again"]) == 1
    err = capsys.readouterr().err
    assert "already" in err
    no_values(err, *p.run_ids)
    assert T.main(["pair-stop", "--pair", "w"]) == 0 and capsys.readouterr().out == "no\n"
    assert T.main(["unstop", "--job", "40000009", "--serial", "001", "--reason", "x"]) == 1


def test_invalidate(tmp_path, monkeypatch, capsys, frozen_files):
    p = Proj(tmp_path, monkeypatch)
    tags = []

    def tag(run_ids, project):
        print(f"W&B {run_ids[0]}: tag invalid added")  # the real one prints the run_id: caught
        tags.append((run_ids, project))
        return []
    monkeypatch.setattr(T.SL, "add_wandb_tag", tag)
    monkeypatch.setattr(T.CL, "job_in_queue", lambda job: False)
    path = p.led / f"{p.run_ids[0]}.json"
    before = json.loads(path.read_text())
    assert T.main(["invalidate", "--job", "40000001", "--serial", "001", "--reason", "no head"]) == 1
    assert "[t12s33:A]" in capsys.readouterr().err
    assert T.main(["invalidate", "--job", "40000001", "--serial", "001", "--reason", "[t12s33:A] the code"]) == 0
    cap = capsys.readouterr()
    no_values(cap.out + cap.err, *p.run_ids)
    assert cap.out == ("invalid: 1 run marked (job 40000001, serial 001)\n"
                       "W&B: tag invalid added for 1 run (0 warning(s))\n")
    after = json.loads(path.read_text())
    assert {k: v for k, v in after.items() if k not in ("invalid", "invalid_reason", "invalidated_at")} == before
    assert after["invalid"] is True and after["invalid_reason"] == "[t12s33:A] the code"
    assert list(after)[-3:] == ["invalid", "invalid_reason", "invalidated_at"]  # as track3_cmp_ledger.invalidate
    assert path.read_text() == json.dumps(after, indent=2, allow_nan=False) + "\n"
    assert tags == [([p.run_ids[0]], "soap-cbs-t12s33")]
    # again, a .tmp, a queued job, no ledger
    assert T.main(["invalidate", "--job", "40000001", "--serial", "001", "--reason", "[t12s33:A] x"]) == 1
    assert "marked already" in capsys.readouterr().err
    tmp = p.led / f"{p.run_ids[1]}.json.tmp"
    tmp.write_text("{}")
    assert T.main(["invalidate", "--job", "40000001", "--serial", "002", "--reason", "[t12s33:A] x"]) == 1
    assert ".tmp" in capsys.readouterr().err
    tmp.unlink()
    monkeypatch.setattr(T.CL, "job_in_queue", lambda job: True)
    assert T.main(["invalidate", "--job", "40000001", "--serial", "002", "--reason", "[t12s33:A] x"]) == 1
    assert "in the queue" in capsys.readouterr().err
    monkeypatch.setattr(T.CL, "job_in_queue", lambda job: False)
    # sec. 20-2 (K11): another job of the same label (w1) in the queue refuses; another label's does not
    monkeypatch.setattr(T.CL, "queue_job_names", lambda: ["t12s33-w1r1"])
    assert T.main(["invalidate", "--job", "40000001", "--serial", "002", "--reason", "[t12s33:A] x"]) == 1
    err = capsys.readouterr().err
    assert "a job of w1 is in the queue" in err
    no_values(err, *p.run_ids)

    def fails():
        raise T.LedgerError("squeue -u u failed")
    monkeypatch.setattr(T.CL, "queue_job_names", fails)
    assert T.main(["invalidate", "--job", "40000001", "--serial", "002", "--reason", "[t12s33:A] x"]) == 1
    assert "the queue cannot be read" in capsys.readouterr().err
    monkeypatch.setattr(T.CL, "queue_job_names", lambda: ["t12s33-h1", "t12s33-w10"])
    (p.led / f"{p.run_ids[2]}.json").unlink()
    assert T.main(["invalidate", "--job", "40000002", "--serial", "001", "--reason", "[t12s33:A] x"]) == 1
    err = capsys.readouterr().err
    assert "no ledger" in err
    no_values(err, *p.run_ids)


def test_invalidate_with_a_wandb_failure(tmp_path, monkeypatch, capsys, frozen_files):
    p = Proj(tmp_path, monkeypatch)

    def tag(run_ids, project):
        print(f"W&B {run_ids[0]}: failed", file=sys.stderr)
        return [f"W&B {run_ids[0]}: the tag was not added (ConnectionError: x); add it by hand"]
    monkeypatch.setattr(T.SL, "add_wandb_tag", tag)
    monkeypatch.setattr(T.CL, "job_in_queue", lambda job: False)
    assert T.main(["invalidate", "--job", "40000001", "--serial", "002", "--reason", "[t12s33:A] x"]) == 0
    cap = capsys.readouterr()
    no_values(cap.out + cap.err, *p.run_ids)
    assert "W&B: tag invalid not added for 1 run (1 warning(s))" in cap.out


def test_count_runs_and_pair_stop(tmp_path, monkeypatch, capsys, frozen_files):
    monkeypatch.setenv("PROJECT", str(tmp_path / "empty"))
    assert T.main(["count-runs"]) == 0 and capsys.readouterr().out == "0\n"
    p = Proj(tmp_path, monkeypatch)
    assert T.main(["count-runs"]) == 0 and capsys.readouterr().out == "3\n"
    assert T.main(["pair-stop", "--pair", "w"]) == 0 and capsys.readouterr().out == "yes\n"
    assert T.main(["pair-stop", "--pair", "h"]) == 0 and capsys.readouterr().out == "no\n"
    del p


# ----------------------------------------------------------------------------- dry-plan

def test_dry_plan(tmp_path, monkeypatch, capsys):
    sb = TP.select_bytes()
    monkeypatch.setattr(PL, "SELECT_SHA256", hashlib.sha256(sb).hexdigest())
    (tmp_path / "sel.json").write_bytes(sb)
    (tmp_path / "lr.json").write_text(json.dumps(TP.lr_table_of(sb)))
    (tmp_path / "sb.json").write_text(json.dumps(TP.sb_table()))
    data = tmp_path / "fineweb10B"
    data.mkdir()
    for k, n in enumerate([100_000_000] * 102 + [55_324_043], start=1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(struct.pack("<3i", 20240520, 1, n) + b"\0" * (1024 - 12))
    assert T.main(["dry-plan", "--select", str(tmp_path / "sel.json"), "--lr-table", str(tmp_path / "lr.json"),
                   "--sb-table", str(tmp_path / "sb.json"), "--data-dir", str(data)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 61 and lines[0].split()[:6] == ["label", "point", "method", "beta", "batch", "K"]
    rows = [x.split() for x in lines[1:]]
    assert [r[1] for r in rows] == [p.name for p in PL.all_points()]
    sel = json.loads(sb)
    for r in rows:
        pt = PL.point_of(r[1])
        assert int(r[5]) == PL.first_k(pt, sel, PL.KMAX[pt.batch])[0] and r[6] == "1"
        assert (r[7] != "-") == (pt.batch == 524288)
    text = "\n".join(lines)
    assert not any(TP.l0_of(c) in text for c in S.CONDITIONS)  # 3-1's losses are not shown, only the K


# ----------------------------------------------------------------------------- spec 14-6 revision 3 (sec. 21-2)

def test_21_k4_status_leaves_out_a_run_that_ended_after_the_signal_short_of_step_k(tmp_path, monkeypatch, capsys,
                                                                                  frozen_files):
    p = Proj(tmp_path, monkeypatch)
    # job 40000004 (h1): run 1 stopped the job before the signal line; run 2 after it, short of step K ("時間"); run 3
    # after it, at step K
    x = TP.make_rec(p.project, PL.Point("muonh", "95", 131072), MARK_K, 1, job="40000004", serial=1, outcome="failed",
                    tree_changed=True, saves=(), label="h1")
    y = TP.make_rec(p.project, PL.Point("muon2", "95", 131072), MARK_K, 1, job="40000004", serial=2, outcome="failed",
                    tree_changed=True, saves=(), label="h1")
    z = TP.make_rec(p.project, PL.Point("muonh", "95", 262144), MARK_K, 1, job="40000004", serial=3, outcome="tree",
                    L=TP.LOSS_MARKERS[3], saves=(), label="h1")
    body = [dict(kind="job_start")]
    for i, r in enumerate((x, y, z), 1):
        if i == 2:
            body.append(dict(kind="signal", signal="usr1", at=1))
        body += [dict(kind="before", serial=i, point=PL.point_of_rec(r).name, test=r["test"], K=MARK_K, seed=1,
                      saves=[], lr_mult=repr(r["lr_mult"]), run_id=r["run_id"]),
                 dict(kind="after", serial=i, run_id=r["run_id"], rows=[8, 5] if i < 3 else [5])]
    body.append(dict(kind="job_end", reason="usr1"))
    (p.plan / "t12s33-h1_j40000004.jsonl").write_text("".join(json.dumps(b) + "\n" for b in body))
    assert T.main(["status"]) == 0
    out = capsys.readouterr().out
    no_values(out, *p.run_ids, x["run_id"], y["run_id"], z["run_id"])
    line = next(s for s in out.splitlines() if s.startswith("runs that stopped a job"))
    assert line == ("runs that stopped a job (candidates of kind A): (job 40000002, serial 001) tree_changed, "
                    "(job 40000004, serial 001) tree_changed, (job 40000004, serial 003) tree_changed")
    assert T.reached_k(p.led, body, body[-2]) is True and T.reached_k(p.led, body, body[-4]) is False
