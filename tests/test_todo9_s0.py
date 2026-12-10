"""Spec 11-2 sec. 11 (exp03 stream M, MuonH stage 0): the names, the ledger (start, precheck, finish, record, close,
invalidate), the caps, blind_check on made-up records with marker values, the W&B upload with W&B replaced, the check
of sec. 7.1 on the copy's own optimizers and schedule, the recheck (the full-field table on real rows, made-up pairs,
MuonH's state order against an observation save, and a CPU run of the copy whose records the recheck reproduces bit for
bit), the verdicts, the job and submit scripts (DRY_RUN, stand-ins for squeue, sacct, sbatch, nvidia-smi and python),
and the SHA-256 of the files that must not change. CPU only, no GPU, no network, no W&B.

Marker values: every value put into a closed field (an estimate, an NS value, a squared gradient norm, the text of a
reason or a note) carries the digits MARK, and no output may hold them."""
import copy
import dataclasses
import hashlib
import json
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import test_todo3_sweep as T3  # noqa: E402
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_muonh_blind_check as BC  # noqa: E402
import track3_muonh_check as MC  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_recheck as R  # noqa: E402
import track3_muonh_s0_verdict as V  # noqa: E402
import track3_probe  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import upload_track3_muonh_wandb as UP  # noqa: E402

B, K = 524288, 3250
MARK = "321012"


def marker(i):
    """A positive value whose text holds MARK (1.3210120, 2.3210121, ...)."""
    return float(f"{i + 1}.{MARK}{i % 10}")


def no_mark(*texts):
    return all(MARK not in t for t in texts)


# ----------------------------------------------------------------------------- 1. names (sec. 4)

@pytest.mark.parametrize("role", ML.ROLES)
def test_run_id_role_method_and_job_name(role):
    rid = ML.run_id(role, "49999999")
    assert rid == f"exp03-step5-muonh-s0_{role}_B524288_K3250_j49999999" and len(rid) <= 64
    assert ML.RUN_ID.match(rid)["role"] == role
    spec = ML.ROLE_TABLE[role]
    want = "step5_muonh_s0" if role in ("dang", "rec37") else "step5_muonh_s0_" + role.replace("-", "_")
    assert spec["ledger_role"] == want and "-" not in spec["ledger_role"]
    assert spec["method"] == ("muonh_dang_tuned" if role == "dang" else "muonh37")
    unit = "det" if role.startswith("det") else role
    assert ML.UNIT_OF[role] == unit and ML.job_name(unit) == f"exp03-todo9-s0-{unit}"


def test_the_sixth_role_of_claude_md_is_not_here():
    # CLAUDE.md sec. 5 names six stage-0 roles; timing's job is spec 11-3a's (spec 11-2 sec. 0), so this ledger
    # refuses it, and its name would follow the same rule.
    with pytest.raises(TL.LedgerError):
        ML.run_id("timing", "1")
    assert not ML.RUN_ID.match("exp03-step5-muonh-s0_timing_B524288_K3250_j1")


def test_run_ids_do_not_mix_with_other_ledgers(tmp_path):
    led = tmp_path / "runs"
    led.mkdir()
    others = ["exp03-baseline-todo1_muon36_r1_j1", "exp03-step4-todo2_muon36_new_det_B524288_K3250_j2",
              "exp03-step4-todo3_muon36_B524288_K3250_j3", "exp03-step4-todo8_muonw_B524288_K3250_j4",
              "exp03-step4-todo7_gns_muonw_B524288_K3250_j5", "exp03-step5-check42_muonw_j6"]
    for name in others:
        (led / f"{name}.json").write_text(json.dumps(dict(run_id=name, experiment="exp03", role_name="dang",
                                                          todo="todo9", stage="s0", job_id="1")))
    assert ML.load_all(led) == []
    mine = ML.run_id("dang", "7")
    for glob in ("exp03-baseline-todo1_*", "exp03-step4-todo2_*", "exp03-step4-todo3_*", "exp03-step4-todo8_*",
                 "exp03-step4-todo7_*", "exp03-step5-check42_*"):
        assert not Path(f"{mine}.json").match(glob)


# ----------------------------------------------------------------------------- 2. the ledger (sec. 6)

def header(n):
    return struct.pack("<3i", 20240520, 1, n) + bytes(1024 - 12)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """$PROJECT: 103 shard headers (the real token counts), the manifest and an empty ledger directory; the W&B tag of
    invalidate is noted, never sent."""
    root = tmp_path / "project"
    data = root / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T37.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(header(n))
    manifest = root / "data" / "track3" / "manifest_103.json"
    manifest.write_text('{"files": []}\n')
    ledger = root / "ledger" / "runs"
    ledger.mkdir(parents=True)
    tags = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: tags.extend(ids) or [])
    return SimpleNamespace(root=root, data=data, manifest=manifest, ledger=ledger, tags=tags)


def run_dir(p, role, job):
    unit = ML.UNIT_OF[role]
    work = p.root / "runs" / "exp03" / f"exp03-todo9-s0-{unit}_j{job}"
    run = work if role == "recheck" else work / role
    (run / "data").mkdir(parents=True, exist_ok=True)
    link = run / "data" / "fineweb10B"
    if not link.exists():
        link.symlink_to(p.data)
    (work / "pip_freeze.txt").write_text("torch==2.14.0\n")
    return run, work / "pip_freeze.txt"


def env_of(p, role, run, rid):
    env = dict(ML.ROLE_TABLE[role]["env"], TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"),
               TRITON_CACHE_DIR=str(run / "triton_cache"))
    if role in ("det-orig", "det-copy"):
        env.update(PROBE_TARGET=str(ML.REPO / ML.ROLE_TABLE[role]["code"]), PROBE_OUT=str(run / "probe"))
    if role == "dang":
        env["SWEEP_SAVE_DIR"] = str(p.root / "checkpoints" / rid)
    if role == "det-copy":
        env["SWEEP_SAVE_DIR"] = str(run / "ckpt")
    return env


def start_run(p, role, job, env=None, **kw):
    run, pip = run_dir(p, role, job)
    rid = ML.run_id(role, job)
    rec = ML.start_record(p.ledger, role, job, "c0ffee", "NVIDIA H100 80GB HBM3", ML.cap_hours(ML.UNIT_OF[role]),
                          p.manifest, {"torch": "2.14.0+cu130"}, pip, run, "node1",
                          env=env if env is not None else env_of(p, role, run, rid), project=p.root,
                          cublas=ML.CUBLAS if ML.ROLE_TABLE[role]["mode"] == "det" else None, **kw)
    return ML.start(p.ledger, rec), rec


def write_log(run, code, steps, total=K, final=3.2791234567):
    (run / "logs").mkdir(parents=True, exist_ok=True)
    lines = [f"step:{s}/{total} val_loss:{(final if s == total else 4.0):.5f} train_time:{s / 10:.3f}s "
             f"step_avg:1.00ms" for s in steps]
    head = b"\n" + b"=" * 100 + b"\nRunning PyTorch fake\n"
    body = "".join(x + "\n" for x in lines).encode()
    (run / "logs" / "0f0f.txt").write_bytes((REPO / code).read_bytes() + head + body)


def write_train_outputs(rec, final=3.2791234567, steps=None, grads=True):
    """What a run of the copy writes: its Track 3 log, metrics.jsonl (eval, lr, grad with marker sums, save lines),
    summary.json, hparams.json and the hooks' files (no estimate: run 2's)."""
    run, out = Path(rec["work_dir"]), Path(rec["sweep_out"])
    steps = steps or S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    write_log(run, rec["code_file"], steps, final=final)
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(kind="eval", step=s, tokens=s * B, val_loss=final if s == K else 4.0, train_time_s=s / 10)
            for s in steps]
    if grads:
        rows += [dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                      first_mb_sqsum={g: marker(i) for i, g in enumerate(R.GROUP_ORDER)},
                      batch_sqsum={g: marker(i + 4) for i, g in enumerate(R.GROUP_ORDER)},
                      update_norm={g: 0.5 for g in R.GROUP_ORDER}, train_loss_first_mb=3.5, train_loss_batch=3.25)
                 for s in (0, 25)]
    for s in rec.get("save_steps") or []:
        path = Path(rec["save_dir"]) / f"step{s:06d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"save {s}".encode())
        rows.append(dict(kind="save", step=s, path=str(path), bytes=path.stat().st_size,
                         sha256=S.sha256_file(path), seconds=1.0))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(dict(
        finished=True, final_val_loss=final, group_names=MC.GROUP_NAMES,
        last_eval_step=steps[-1], batch_tokens=B, shard_plan=dict(consumed_tokens=K * B, discarded_tokens=385280))))
    hp = HP.hparams(rec["setting"], B)
    (out / "hparams.json").write_text(json.dumps(dict(
        setting=rec["setting"], batch_tokens=B, row=hp._asdict(), groups={}, muonh_config=rec["muonh_config"],
        table_sha256=rec["code_sha256"][ML.TABLE_FILE], cbs_sha256=rec["code_sha256"][ML.CBS_FILE])))
    (out / "cbs_events.jsonl").write_text(json.dumps(dict(kind="radius", step=0, w_frob=[1.0] * 72)) + "\n")
    (out / "cbs_summary.json").write_text(json.dumps(dict(finished=True, points={})))


def write_det_outputs(rec, final=3.2791234567):
    run = Path(rec["work_dir"])
    write_log(run, rec["code_file"], (0, 125, 250))
    probe = Path(rec["probe_out"])
    probe.mkdir(parents=True, exist_ok=True)
    for s in ML.PROBE_STEPS:
        (probe / f"s{s:06d}.pt").write_bytes(b"x")
    (probe / "probe_meta.json").write_text(json.dumps(dict(stopped_at=250, seed=1, target_sha256="t",
                                                           backend=dict(deterministic_algorithms=True))))
    if rec.get("sweep_out"):
        out = Path(rec["sweep_out"])
        out.mkdir(parents=True, exist_ok=True)
        rows = [dict(kind="eval", step=s, tokens=s * B, val_loss=4.0, train_time_s=1.0) for s in (0, 125, 250)]
        for s in rec["save_steps"]:
            path = Path(rec["save_dir"]) / f"step{s:06d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"save {s}".encode())
            rows.append(dict(kind="save", step=s, path=str(path), bytes=path.stat().st_size,
                             sha256=S.sha256_file(path), seconds=1.0))
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        hp = HP.hparams("rec37", B)
        (out / "hparams.json").write_text(json.dumps(dict(setting="rec37", batch_tokens=B, row=hp._asdict())))
        (out / "cbs_probe.jsonl").write_text(json.dumps(dict(kind="cbs_probe", step=1, reason=f"x: {MARK}")) + "\n")


def complete_det(p, job, **blind):
    """A complete det job: both ledgers, the comparison pass and det-copy's blind_check exit 0 recorded (or blind)."""
    out = {}
    for role in ("det-orig", "det-copy"):
        path, rec = start_run(p, role, job)
        write_det_outputs(rec)
        assert ML.finish(p.ledger, rec["run_id"], torchrun_exit=0) == (rec["run_id"], "complete")
        ML.record(p.ledger, rec["run_id"], compare_verdict="pass", compare_path=str(path.parent / "cmp.json"))
        out[role] = rec["run_id"]
    ML.record(p.ledger, out["det-copy"], **(blind or dict(blind_exit=0, blind_gate_ok=True)),
              blind_expect_steps=[1, 125])
    return out


def test_start_writes_the_fields_of_sec_4_and_6(project):
    for role, job in (("dang", "11"), ("rec37", "12")):
        path, rec = start_run(project, role, job)
        got = TL.read_ledger(path)
        TL.check_required(got)
        assert ML.closed_keys(got) == []
        assert (got["role"], got["method"], got["todo"], got["stage"], got["role_name"], got["check"], got["mode"],
                got["setting"]) == (ML.ROLE_TABLE[role]["ledger_role"], ML.ROLE_TABLE[role]["method"], "todo9", "s0",
                                    role, role, "prod", role)
        assert got["hparams_row"] == HP.hparams(role, B)._asdict()
        assert got["muonh_config"]["setting"] == role and got["sweep_config"]["batch_tokens"] == B
        assert got["code_sha256"] == {rel: S.sha256_file(REPO / rel) for rel in ML.CODE_FILES}
        assert len(got["code_sha256"]) == 12 and got["cublas_workspace_config"] is None
        assert "scripts/track3_gns_probe.py" in got["code_sha256"]  # revision 1 item 7: compared
        assert got["recorded_sha256"] == {rel: S.sha256_file(REPO / rel) for rel in ML.RECORDED_FILES}
        assert [r["index"] for r in got["reserved_shards"]] == list(range(95, 103))
        assert [r["tokens"] for r in got["reserved_shards"]] == T37.REAL_COUNTS[95:]
        assert got["data_manifest_hash"] == S.sha256_file(project.manifest)
        assert (got["estimated_gpu_hours"], got["hard_gpu_hour_cap"], got["retry_of"], got["diagnostic"]) == (
            ML.estimated_gpu_hours(role), ML.cap_hours(role), None, False)
        assert got["wandb_group"] == "exp03-step5-muonh-s0" and got["status"] == "running"
    assert TL.read_ledger(project.ledger / f"{ML.run_id('dang', '11')}.json")["save_steps"] == list(HP.save_steps(K))


def test_start_refuses_settings_that_are_not_the_roles(project):
    run, _ = run_dir(project, "dang", "11")
    env = env_of(project, "dang", run, ML.run_id("dang", "11"))
    for change in (dict(MUONH_NS="grid"), dict(MUONH_PROBE="off"), dict(SWEEP_BATCH_TOKENS="262144"),
                   dict(SWEEP_SAVE_DIR=str(project.root / "elsewhere")), dict(MUONH_CBS_DETERMINISM="off_during_cbs")):
        with pytest.raises(TL.LedgerError):
            start_run(project, "dang", "11", env={**env, **change})
    with pytest.raises(TL.LedgerError, match="time limit"):
        ML.start_record(project.ledger, "dang", "11", "c", "g", 2, project.manifest, {"t": 1},
                        run.parent / "pip_freeze.txt", run, "h", env=env, project=project.root)
    for role, cublas in (("rec37", ML.CUBLAS), ("det-orig", None)):  # the normal mode unset, the det runs :4096:8
        run, pip = run_dir(project, role, "13")
        with pytest.raises(TL.LedgerError, match="CUBLAS_WORKSPACE_CONFIG"):
            ML.start_record(project.ledger, role, "13", "c", "g", ML.cap_hours(ML.UNIT_OF[role]), project.manifest,
                            {"t": 1}, pip, run, "h", env=env_of(project, role, run, ML.run_id(role, "13")),
                            project=project.root, cublas=cublas)
    assert not list(project.ledger.glob("*.json"))


def test_precheck_stops_on_code_complete_and_running(project, monkeypatch):
    path, rec = start_run(project, "rec37", "21")
    with pytest.raises(TL.LedgerError, match="running ledgers"):
        ML.precheck(project.ledger, "rec37")
    write_train_outputs(rec)
    assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    with pytest.raises(TL.LedgerError, match="complete in job 21"):
        ML.precheck(project.ledger, "rec37")
    with pytest.raises(TL.LedgerError, match="complete in job 21"):  # a complete run is never retried
        ML.precheck(project.ledger, "rec37", retry_of="21")
    assert "second run for diagnosis" in ML.precheck(project.ledger, "rec37", retry_of="21", diagnostic=True)[-1]
    with pytest.raises(TL.LedgerError, match="--diagnostic needs --retry-of"):
        ML.precheck(project.ledger, "dang", diagnostic=True)
    assert ML.precheck(project.ledger, "dang")[-1] == "no complete, running, failed or stopped dang ledger"
    real = ML.code_files()
    monkeypatch.setattr(ML, "code_files", lambda: {**real, ML.COPY: "0" * 64})
    with pytest.raises(TL.LedgerError, match="the code differs"):
        ML.precheck(project.ledger, "dang")


def test_retry_only_of_a_failed_stopped_or_invalid_run(project):
    path, rec = start_run(project, "dang", "31")
    write_train_outputs(rec, steps=[0, 125])  # the log ends at step 125: failed
    rid, status = ML.finish(project.ledger, rec["run_id"], torchrun_exit=1)
    assert status == "failed" and TL.read_ledger(path)["status_detail"] == "failed"
    with pytest.raises(TL.LedgerError, match=r"failed or stopped ledgers in job 31 .*todo9_submit.sh retry 31"):
        ML.precheck(project.ledger, "dang")  # revision 1 item 12: a new run is the failed run's retry
    with pytest.raises(TL.LedgerError, match="failed or stopped ledgers in job 31"):
        start_run(project, "dang", "32")
    assert "retry of job 31 (dang=failed)" in ML.precheck(project.ledger, "dang", retry_of="31")[-1]
    with pytest.raises(TL.LedgerError, match="retries the latest, job 31, not 32"):  # revision 2 item 4
        ML.precheck(project.ledger, "dang", retry_of="32")
    path2, rec2 = start_run(project, "dang", "33", retry_of="31")
    assert (rec2["retry_of"], rec2["retry_of_job"]) == (rec["run_id"], "31")


def test_finish_maps_the_statuses_and_closes_by_hand(project):
    path, rec = start_run(project, "rec37", "41")
    write_train_outputs(rec, steps=[0, 125])
    assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)[1] == "stopped"
    got = TL.read_ledger(path)
    assert (got["status_detail"], got["stopped_cap"]) == ("stopped_cap", True)
    path, rec = start_run(project, "dang", "42")
    write_train_outputs(rec, final=float("nan"))
    assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "failed"
    assert TL.read_ledger(path)["status_detail"] == "diverged"
    # scancel: no log at all, closed by hand without a torchrun exit (a retry of 42, revision 1 item 12)
    path, rec = start_run(project, "dang", "43", retry_of="42")
    assert ML.finish(project.ledger, rec["run_id"], by_hand=True)[1] == "stopped"
    got = TL.read_ledger(path)
    assert got["stopped_by_hand"] is True and got["status_note"].startswith(ML.BY_HAND)
    with pytest.raises(TL.LedgerError, match="--torchrun-exit is required"):
        ML.finish(project.ledger, start_run(project, "rec37", "44", retry_of="41")[1]["run_id"])


def test_finish_of_a_complete_training_run(project):
    path, rec = start_run(project, "dang", "51")
    write_train_outputs(rec, final=3.2777777777)
    assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    got = TL.read_ledger(path)
    assert (got["final_val_loss_full"], got["final_val_loss"], got["consumed_tokens"],
            got["consumed_tokens_lower_bound"]) == (3.2777777777, 3.27778, K * B, K * B)
    assert [s["step"] for s in got["saves"]] == list(HP.save_steps(K)) and got["hparams_match"] is True
    assert ML.closed_keys(got) == [] and MARK not in path.read_text()
    path, rec = start_run(project, "rec37", "52")
    write_train_outputs(rec, steps=[0, 125, 250])  # stopped after step 250
    ML.finish(project.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)
    got = TL.read_ledger(path)  # revision 2 item 8: no consumed tokens unless complete; the last eval's lower bound
    assert (got["consumed_tokens"], got["consumed_tokens_lower_bound"]) == (None, 250 * B)


def test_invalidate_after_closing_a_stopped_run(project):
    path, rec = start_run(project, "dang", "61")
    with pytest.raises(TL.LedgerError, match="finish --run-id .* --stopped"):
        ML.invalidate(project.ledger, rec["run_id"], "det failed")
    ML.finish(project.ledger, rec["run_id"], by_hand=True)
    ML.invalidate(project.ledger, rec["run_id"], "det failed (decision 11-3)")
    got = TL.read_ledger(path)
    assert (got["invalid"], got["invalid_reason"], got["status"]) == (True, "det failed (decision 11-3)", "stopped")
    assert project.tags == [rec["run_id"]]
    with pytest.raises(TL.LedgerError, match="marked already"):
        ML.invalidate(project.ledger, rec["run_id"], "again")
    assert ML.latest(project.ledger, "dang") is None
    assert "retry of job 61" in ML.precheck(project.ledger, "dang", retry_of="61")[-1]


def test_recheck_precheck_needs_the_parents_conditions(project):
    with pytest.raises(TL.LedgerError, match="no det-copy ledger"):
        ML.precheck(project.ledger, "recheck")
    ids = complete_det(project, "71")
    assert ML.precheck(project.ledger, "recheck")[-1].startswith(f"parent {ids['det-copy']}")
    for field, value, message in (("compare_verdict", "fail", "compare_verdict 'fail'"),
                                  ("blind_gate_ok", False, "blind_gate_ok False"),
                                  ("blind_expect_steps", [1], "blind_expect_steps"), ("status", "failed", "status")):
        p = project.ledger / f"{ids['det-copy']}.json"
        saved = p.read_text()
        rec = json.loads(saved)
        rec[field] = value
        p.write_text(json.dumps(rec))
        with pytest.raises(TL.LedgerError, match=message):
            ML.precheck(project.ledger, "recheck")
        p.write_text(saved)


def test_recheck_ledger_is_written_and_stopped_when_its_precheck_fails(project):
    path, rec = start_run(project, "recheck", "81")
    assert rec["precheck_ok"] is False and "no det-copy ledger" in rec["precheck_lines"][0]
    TL.check_required(TL.read_ledger(path))
    assert ML.finish(project.ledger, rec["run_id"], recheck_exit=2)[1] == "stopped"
    assert TL.read_ledger(path)["status_note"].startswith("precheck:")


def test_recheck_ledger_of_a_complete_parent(project):
    ids = complete_det(project, "91")
    path, rec = start_run(project, "recheck", "92")
    assert rec["precheck_ok"] and rec["parent"]["run_id"] == ids["det-copy"] and rec["steps"] == [1, 125]
    assert [Path(x).name for x in rec["parent_checkpoint"]] == ["step000001.pt", "step000125.pt"]
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    tgz = res / "closed_recheck.tgz"
    tgz.write_bytes(b"x")
    (res / "recheck.json").write_text(json.dumps(dict(verdict="fail", summary=dict(exact=True, class1=False),
                                                      closed_recheck=dict(path=str(tgz), sha256="ab"))))
    assert ML.finish(project.ledger, rec["run_id"], recheck_exit=1)[1] == "complete"
    got = TL.read_ledger(path)
    assert (got["recheck_verdict"], got["closed_sha256"], got["recheck_summary"]["class1"]) == ("fail", "ab", False)
    path, rec = start_run(project, "recheck", "93", retry_of="92", diagnostic=True)
    assert ML.finish(project.ledger, rec["run_id"], recheck_exit=17)[1] == "failed"


def test_det_copy_starts_after_its_det_orig_only(project):
    with pytest.raises(TL.LedgerError, match="starts after its det-orig is complete"):
        start_run(project, "det-copy", "101")
    path, rec = start_run(project, "det-orig", "101")
    with pytest.raises(TL.LedgerError, match="starts after its det-orig is complete"):
        start_run(project, "det-copy", "101")


def test_record_close_and_notes(project):
    path, rec = start_run(project, "dang", "111")
    with pytest.raises(TL.LedgerError, match="still running"):
        ML.record(project.ledger, rec["run_id"], check_exit=0)
    write_train_outputs(rec)
    (Path(rec["sweep_out"]) / "cbs_probe.jsonl").write_text(json.dumps(dict(estimates=dict(N=marker(0)))) + "\n")
    ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    ML.record(project.ledger, rec["run_id"], check_exit=0, blind_exit=1, tree_clean_at_end=True)
    with pytest.raises(TL.LedgerError, match="written already"):
        ML.record(project.ledger, rec["run_id"], check_exit=1)
    with pytest.raises(TL.LedgerError, match="compare_verdict must be"):
        ML.record(project.ledger, rec["run_id"], compare_verdict="maybe")
    got = ML.close(project.ledger, rec["run_id"])
    with tarfile.open(got["closed_path"]) as tar:
        assert sorted(tar.getnames()) == ["sweep/cbs_probe.jsonl", "sweep/metrics.jsonl"]
    assert got["closed_sha256"] == S.sha256_file(got["closed_path"])
    assert (Path(rec["sweep_out"]) / "metrics.jsonl").exists()  # the files are kept
    with pytest.raises(TL.LedgerError, match="closed already"):
        ML.close(project.ledger, rec["run_id"])
    assert ML.add_note(project.ledger, rec["run_id"], "tree dirty") == "tree dirty"
    ledger = TL.read_ledger(path)
    assert (ledger["check_exit"], ledger["blind_exit"], ledger["tree_clean_at_end"]) == (0, 1, True)
    assert MARK not in path.read_text()


def test_a_closed_key_is_never_written(project):
    path, rec = start_run(project, "rec37", "121")
    bad = dict(TL.read_ledger(path), status="complete", reason="x")
    with pytest.raises(TL.LedgerError, match="closed fields"):
        ML.write(path, bad)
    assert ML.closed_keys(dict(a=[dict(note=1)], hparams=dict(row=dict(estimates=2)))) == ["a[0].note",
                                                                                           "hparams.row.estimates"]


def test_ledger_cli(project, capsys):
    assert ML.main(["run-id", "--role", "det-copy", "--job-id", "5"]) == 0
    assert capsys.readouterr().out.strip() == "exp03-step5-muonh-s0_det-copy_B524288_K3250_j5"
    assert ML.main(["save-steps", "--role", "dang"]) == 0
    assert capsys.readouterr().out.strip() == "407,813,1219,1625,2032,2438,2844,3250"
    assert ML.main(["save-steps", "--role", "det-copy"]) == 0 and capsys.readouterr().out.strip() == "1,125"
    assert ML.main(["latest", "--role", "dang", "--ledger-dir", str(project.ledger)]) == 2


# ----------------------------------------------------------------------------- 3. cap-h (sec. 6)

def test_cap_h_is_the_table_of_sec_6(capsys):
    assert {u: ML.cap_hours(u) for u in ML.UNITS} == dict(dang=3, rec37=2, det=2, recheck=1)
    assert 2 * sum(ML.cap_hours(u) for u in ML.UNITS) == 16 and ML.STAGE_LIMIT_SU == 20
    for unit, h in (("dang", 3), ("recheck", 1)):
        assert ML.main(["cap-h", "--unit", unit]) == 0 and capsys.readouterr().out.strip() == str(h)
    # ceil((1.3 T + 900) / 3600) of sec. 6's T; det's 2 h is the table's (TODO2's), the formula gives 1
    formula = {u: math.ceil((1.3 * t + 900) / 3600) for u, t in ML.T_SECONDS.items()}
    assert formula == dict(dang=3, rec37=2, det=1, recheck=1)
    with pytest.raises(TL.LedgerError):
        ML.cap_hours("timing")


# ----------------------------------------------------------------------------- real rows of the 13-2 records

@pytest.fixture(scope="module")
def real_rows(tmp_path_factory):
    """One row of 13-2's record_probe and one of record_train with 13-1's NS record, on Tiny72 (#37's 72 matrix
    names), as they are written to cbs_probe.jsonl and cbs_train.jsonl."""
    tmp = tmp_path_factory.mktemp("rows")
    torch.manual_seed(0)
    model = T37.Tiny72()
    names, params = R.matrices(model)
    n = T37.PROBE_SEQS * T37.SEQ_LEN
    buf = torch.randint(0, T37.V, (n + 1,), generator=torch.Generator().manual_seed(1))
    data = dict(inputs=buf[:-1].to(torch.int32).view(-1, T37.SEQ_LEN), targets=buf[1:].view(-1, T37.SEQ_LEN),
                block=dict(index=0, file="data/fineweb10B/fineweb_train_000096.bin", shard=95, pos=0, tokens=n + 1,
                           sha256="ab" * 32), seqs=T37.PROBE_SEQS, seq_len=T37.SEQ_LEN, error=None, seconds=0.25)
    probe = P.ProbeRecorder(tmp, "cbs_probe").record_probe(
        model, params, names, E.Alg1Tracker(P.PROBE_KEYS), data, step=1, tokens=T37.B_TINY, m=1, lr_mult=1.0,
        weights=params, beta=0.95, K=2, mb_seq=T37.PROBE_MB, k=1)
    inputs, targets = next(T37.batches(1))
    n_mb = len(inputs) // T37.MB_SEQ
    coll = P.collector_v2(params, n_mb, k=1, mb_seq=T37.MB_SEQ, names=names)
    for i in range(n_mb):
        model(inputs[i * T37.MB_SEQ:(i + 1) * T37.MB_SEQ], targets[i * T37.MB_SEQ:(i + 1) * T37.MB_SEQ]).backward()
        coll.after_microbatch(i)
    ns_fn = R.function_of(R.ORIG, "zeropower_via_newtonschulz5", "@torch.compile")
    train = P.ProbeRecorder(tmp, "cbs_train").record_train(
        coll, E.Alg1Tracker(P.PROBE_KEYS), step=1, tokens=T37.B_TINY, lr_mult=1.0, weights=params, beta=0.95, K=2,
        ns_sources=[(p.grad, torch.zeros_like(p)) for p in params], ns_fn=ns_fn)
    rows = [json.loads(json.dumps(r)) for r in (probe, train)]
    assert [r["status"] for r in rows] == ["ok", "ok"] and len(rows[1]["ns"]) == 72
    return dict(cbs_probe=rows[0], cbs_train=rows[1], shapes={n: list(p.shape) for n, p in zip(names, params)})


CLOSED_PARTS = ("estimates", "matrices", "alg1_terms", "alg1", "ns")
TEXTS = ("note", "corr_note", "invalid_reason")
KEEP = ("name", "shape", "status", "col_method", "transposed", "invalid")
IN_RANGE = float(f"3{MARK}7")  # 33,210,127 tokens: inside 1/100-100 x TODO7's 1x values at every point


def marked(row, start=0):
    """A copy of row whose numbers in the closed parts are markers and whose note texts hold MARK; the denominators
    stay positive (every marker is) and s1 d0's B in tokens lies inside the coarse range."""
    count = [start]

    def walk(v, key=None):
        if key in KEEP:
            return v
        if isinstance(v, dict):
            return {k: walk(x, k) for k, x in v.items()}
        if isinstance(v, list):
            if key == "reasons":
                return [f"{BC.kind_of(x)}: {MARK}" for x in v]
            return [walk(x) for x in v]
        if key in TEXTS and v is not None:
            return f"{BC.kind_of(v)}: {MARK}"
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            count[0] += 1
            return marker(count[0])
        return v

    row = copy.deepcopy(row)
    for part in CLOSED_PARTS:
        if part in row:
            row[part] = walk(row[part], part)
    if "estimates" in row:
        row["estimates"]["s1"]["d0"]["b_s1_tokens"] = IN_RANGE
    return row


def point(base, kind, step, m, status="ok", lr=1.0, reasons=None, reason=None):
    row = marked(base[kind], start=step * 1000)
    row.update(step=step, tokens=step * B, lr_mult=lr, status=status, reason=reason,
               seconds={k: 1.5 for k in BC.SECONDS[kind]}, first_call=step == 125)
    if kind == "cbs_probe":
        row.update(m=m, block=dict(row["block"], index=m - 1))
    if reasons is not None:
        for a in row["alg1"].values():
            a.update(status="no_estimate", reasons=list(reasons))
    return row


def blind_run(tmp, rows, metrics=True):
    """A made-up SWEEP_OUT with the hooks' files and metrics.jsonl (grad sums are markers)."""
    out = tmp / "sweep"
    out.mkdir(parents=True)
    w = [marker(500 + i) for i in range(72)]
    events = [dict(kind="radius", step=0, when="before step 0", names=["n"] * 72, w_frob=w)]
    for r in rows:
        if r["kind"] == "cbs_probe":
            events.append(dict(kind="probe_step", step=r["step"], m=r["m"], block=r["m"] - 1, status=r["status"],
                               w_frob=[x * (1 + 1e-7) for x in w], seconds=2.0))
        else:
            m = next(x["m"] for x in rows if x["kind"] == "cbs_probe" and x["step"] == r["step"])
            events += [dict(kind="train_batch", step=r["step"], m=m, sha256="cd" * 32, tokens=B + 1),
                       dict(kind="train_step", step=r["step"], m=m, record="cbs_train", status=r["status"],
                            sync_seconds=0.125, w_frob=w, seconds=2.0)]
    (out / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    for kind in ("cbs_probe", "cbs_train"):
        (out / f"{kind}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["kind"] == kind))
    planned = {k: sorted({(r["step"], r.get("m") or 0) for r in rows if r["kind"] == f"cbs_{k}"})
               for k in ("probe", "train")}
    planned["train"] = [[s, m] for s, _ in planned["train"] for t, m in planned["probe"] if t == s]
    planned["probe"] = [list(x) for x in planned["probe"]]
    (out / "cbs_summary.json").write_text(json.dumps(dict(finished=True, points=planned, errors=[])))
    if metrics:
        lines = [dict(kind="eval", step=0, tokens=0, val_loss=10.8, train_time_s=0.0),
                 dict(kind="lr", step=0, lr=[[0.6, 0.00625, 0.02], [0.018]]),
                 dict(kind="grad", step=0, tokens=0, batch_tokens=B, first_mb_tokens=65536,
                      first_mb_sqsum={g: marker(900 + i) for i, g in enumerate(R.GROUP_ORDER)},
                      batch_sqsum={g: marker(910 + i) for i, g in enumerate(R.GROUP_ORDER)},
                      update_norm={g: 0.5 for g in R.GROUP_ORDER}, train_loss_first_mb=10.75, train_loss_batch=10.5),
                 dict(kind="save", step=407, path="/x/step000407.pt", bytes=10, sha256="ef" * 32, seconds=3.0)]
        (out / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return out


def grid_rows(base):
    """Probe and training rows at three grid points, an LR-floor point (j = 25) and a denominator <= 0 point."""
    rows = []
    for m, step in ((1, 125), (2, 250), (3, 375)):
        rows += [point(base, "cbs_probe", step, m), point(base, "cbs_train", step, m)]
    rows.append(point(base, "cbs_probe", 3125, 25, status="no_estimate", lr=0.0385,
                      reasons=["lr below floor: x < 0.1"]))
    den = point(base, "cbs_probe", 500, 4, status="no_estimate", reasons=["m <= 0 or not finite: x"])
    den["estimates"]["muonh"]["up"]["D"] = -marker(7)
    rows.append(den)
    return rows


def run_blind(capsys, out, *args):
    code = BC.main([str(out), "--out", str(out.parent / "blind.json"), *args])
    console = capsys.readouterr()
    text = (out.parent / "blind.json").read_text()
    opened = (out / "metrics_open.jsonl").read_text() if (out / "metrics_open.jsonl").exists() else ""
    return code, json.loads(text), console.out + console.err, text, opened


# ----------------------------------------------------------------------------- 4. blind_check (sec. 5.1)

def test_blind_check_shows_no_value(tmp_path, capsys, real_rows):
    out = blind_run(tmp_path, grid_rows(real_rows))
    code, res, console, text, opened = run_blind(capsys, out, "--expect-steps", "125,250")
    assert code == 0, res["reasons"]
    assert no_mark(console, text, opened) and "metrics_open.jsonl" in res["metrics_open"]
    assert res["counts"] == dict(cbs_probe=dict(ok=3, no_estimate=2), cbs_train=dict(ok=3))
    assert res["no_estimate_causes"] == dict(cbs_probe=dict(lr=1, denominator=1))
    assert res["alg1_reason_points"]["cbs_probe"] == {"lr below floor": 1, "m <= 0 or not finite": 1}
    den = next(p for p in res["points"] if p["step"] == 500)
    assert den["denominators_positive"] == dict(muonh_up=False, muonh_lo=True, muonh_d0t0=True, s1_d0=True)
    first = res["points"][0]
    assert (first["kind"], first["step"], first["m"], first["block"], first["reason_null"], first["lr_at_least_floor"],
            first["estimates_finite"], first["coarse_range"]) == ("cbs_probe", 125, 1, 0, True, True, True, True)
    train = next(p for p in res["points"] if p["kind"] == "cbs_train")
    assert (train["m"], train["ns_finite"], train["sync_seconds"]) == (1, True, 0.125)
    assert 0 < first["w_frob_rel_diff_max"] < 2e-7 and res["expect"][0]["ok"] and res["metrics_rows"] == dict(
        eval=1, lr=1, grad=1, save=1)
    rows, opened_rows = (out / "metrics.jsonl").read_text().splitlines(), opened.splitlines()
    assert [r for r, o in zip(rows, opened_rows) if r != o] == [rows[2]]  # only the grad row changed
    assert json.loads(opened_rows[2]) == {k: v for k, v in json.loads(rows[2]).items()
                                          if k not in ("first_mb_sqsum", "batch_sqsum")}


def test_blind_check_exit_rules(tmp_path, capsys, real_rows):
    rows = grid_rows(real_rows)
    rows[0].update(status="invalid", reason=f"probe: ProbeError: the loss of microbatch 3 is {MARK}")
    out = blind_run(tmp_path / "a", rows)
    code, res, console, text, opened = run_blind(capsys, out)
    assert code == 1 and res["reasons"] == ["1 invalid points (reason kinds: probe)"] and no_mark(console, text)
    assert res["points"][0]["reason_kind"] == "probe" and not res["points"][0]["reason_null"]
    rows = [r for r in grid_rows(real_rows) if not (r["kind"] == "cbs_train" and r["step"] == 250)]
    code, res, *_ = run_blind(capsys, blind_run(tmp_path / "b", rows), "--expect-steps", "125,250")
    assert code == 1 and "--expect-steps not ok at steps [250]" in res["reasons"]
    rows = grid_rows(real_rows)
    rows[2]["estimates"]["s1"]["d0"]["b_s1_tokens"] = IN_RANGE * 1e6
    code, res, *_ = run_blind(capsys, blind_run(tmp_path / "c", rows))
    assert code == 1 and res["reasons"] == ["1 points outside the coarse range"]
    out = blind_run(tmp_path / "d", grid_rows(real_rows))
    with open(out / "cbs_probe.jsonl", "a") as f:
        f.write('{"kind": "cbs_probe", "estimates": {"N": 1.' + MARK + "\n")
    code, res, console, text, _ = run_blind(capsys, out)
    assert code == 2 and res["reasons"] == ["cbs_probe.jsonl line 6 is not JSON (Expecting ',' delimiter)"]
    assert no_mark(console, text) and not (out / "metrics_open.jsonl").exists()
    code, res, *_ = run_blind(capsys, blind_run(tmp_path / "e", grid_rows(real_rows), metrics=False))
    assert code == 2 and res["reasons"] == ["metrics.jsonl is missing"]


def test_blind_check_refuses_to_replace(tmp_path, capsys, real_rows):
    out = blind_run(tmp_path, grid_rows(real_rows))
    assert run_blind(capsys, out)[0] == 0
    assert BC.main([str(out), "--out", str(tmp_path / "other.json")]) == 2  # metrics_open.jsonl exists


def test_coarse_range_is_todo7s_1x_interpolated_log_linearly():
    ref = BC.todo7_reference(BC.TODO7)
    assert [x for x, _ in ref] == [s * B for s in (407, 813, 1219, 1625, 2032, 2438, 2844)]
    (x0, y0), (x1, y1) = ref[0], ref[1]
    assert BC.interpolate(ref, 0) == math.exp(y0) and BC.interpolate(ref, 3250 * B) == math.exp(ref[-1][1])
    mid = BC.interpolate(ref, (x0 + x1) // 2)
    assert math.isclose(mid, math.sqrt(math.exp(y0) * math.exp(y1)), rel_tol=1e-12)
    assert BC.in_range(math.exp(y0) / 100, math.exp(y0)) and not BC.in_range(math.exp(y0) / 100.01, math.exp(y0))
    assert BC.in_range(None, 1.0) is None


# ----------------------------------------------------------------------------- 5. the W&B upload (sec. 5.3)

class FakeRun:
    def __init__(self, kw):
        self.kw, self.step, self.logged, self.artifacts, self.url = kw, 0, [], [], "https://wandb.example/run"
        self.summary = {}

    def log(self, row, step):
        self.logged.append((step, row))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, path):
        self.files.append(Path(path))


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **kw: runs.append(FakeRun(kw)) or runs[-1], Artifact=FakeArtifact))
    return runs


def finished_dang(project, capsys, real_rows, job="131"):
    path, rec = start_run(project, "dang", job)
    write_train_outputs(rec)
    out = Path(rec["sweep_out"])
    rows = grid_rows(real_rows)
    for kind in ("cbs_probe", "cbs_train"):
        (out / f"{kind}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["kind"] == kind))
    ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    blind = Path(rec["work_dir"]) / "blind_check.json"
    made_up = blind_run(project.root / "made_up", rows)
    for name in ("cbs_events.jsonl", "cbs_summary.json"):
        shutil.copy(made_up / name, out / name)
    code = BC.main([str(out), "--out", str(blind)])
    capsys.readouterr()
    ML.record(project.ledger, rec["run_id"], blind_exit=code, blind_path=str(blind), check_exit=0)
    ML.close(project.ledger, rec["run_id"])
    return path, rec


def test_upload_sends_no_closed_value(project, capsys, real_rows, fake_wandb):
    path, rec = finished_dang(project, capsys, real_rows)
    assert UP.upload(path) == 0
    (run,) = fake_wandb
    assert run.kw["id"] == run.kw["name"] == rec["run_id"] and run.kw["job_type"] == "step5_muonh_s0"
    assert run.kw["group"] == "exp03-step5-muonh-s0" and ML.closed_keys(run.kw["config"]) == []
    assert no_mark(json.dumps(run.kw["config"]), json.dumps(run.logged), json.dumps(run.summary))
    keys = {k for _, row in run.logged for k in row}
    assert not any("sqsum" in k for k in keys) and "grad/update_norm/muonh_g0" in keys and "lr/muonh_g0" not in keys
    names = sorted(f.name for f in run.artifacts[0].files)
    assert names == ["0f0f.txt", "blind_check.json", "cbs_summary.json", "hparams.json", "metrics_open.jsonl",
                     "pip_freeze.txt", "summary.json"]
    assert all(MARK not in f.read_text() for f in run.artifacts[0].files)
    assert run.summary["closed_sha256"] == TL.read_ledger(path)["closed_sha256"] and run.summary["status"] == "complete"
    assert TL.read_ledger(path)["wandb_status"] == "ok" and UP.upload(path) == 2  # never sent again


def test_upload_refuses_closed_fields_and_files(project, capsys, real_rows, fake_wandb):
    path, rec = finished_dang(project, capsys, real_rows, job="141")
    for bad in ("metrics.jsonl", "cbs_events.jsonl", "cbs_train.jsonl", "closed.tgz", "closed_recheck.tgz"):
        assert UP.upload(path, attach=[str(Path(rec["sweep_out"]) / bad)]) == 2
    led = TL.read_ledger(path)
    led["hparams"]["note"] = f"x: {MARK}"
    TL.write_ledger(path, led)
    assert UP.upload(path) == 1 and fake_wandb == []
    got = TL.read_ledger(path)
    assert got["wandb_status"] == "failed" and "hparams.note" in got["wandb_error"]


# ----------------------------------------------------------------------------- 6. the check of sec. 7.1

def copy_output(tmp, setting, K=60, cooldowns=None, saves=(20, 60)):
    """SWEEP_OUT of a K-step run of the copy at 1x: hparams.json and the lr lines from the copy's own optimizer and
    set_hparams code (cooldowns: one cooldown_frac for every group, to make a wrong schedule), eval, grad and save
    lines and summary.json; with a ledger of the table's and the hooks' SHA-256."""
    hp = HP.TABLE[setting][B]
    out = tmp / "sweep"
    used, _ = T37.copy_hparams_json(out, setting, B)
    optimizers = T37.build(T37.COPY, T37.Tiny(), hp)
    if cooldowns is not None:
        for o in optimizers:
            for g in o.param_groups:
                g["cooldown_frac"] = cooldowns
    set_hparams = T37.set_hparams_of(T37.COPY, optimizers, K)
    rows = []
    for s in range(K + 1):
        if s in S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS):
            rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=4.0, train_time_s=float(s)))
        if s in saves:
            p = tmp / "ckpt" / f"step{s:06d}.pt"
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b"s")
            rows.append(dict(kind="save", step=s, path=str(p), bytes=1, sha256=S.sha256_file(p), seconds=0.5))
        if s < K:
            set_hparams(s)
            rows.append(dict(kind="lr", step=s, lr=[[g["lr"] for g in o.param_groups] for o in optimizers]))
            if s in S.record_steps(B, K, S.DEFAULT_RECORD_TOKENS):
                rows.append(dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                                 first_mb_sqsum={g: marker(s) for g in R.GROUP_ORDER},
                                 batch_sqsum={g: marker(s + 1) for g in R.GROUP_ORDER},
                                 update_norm={g: 0.5 for g in R.GROUP_ORDER}, train_loss_first_mb=3.5,
                                 train_loss_batch=3.25))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = S.Config(B, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(out), tuple(saves), "x")
    (out / "summary.json").write_text(json.dumps(dict(
        finished=True, config=dataclasses.asdict(cfg), group_names=S.group_names(optimizers),
        shard_plan=dict(consumed_tokens=K * B))))
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps(dict(setting=setting, code_sha256={rel: S.sha256_file(REPO / rel)
                                                                    for rel in (ML.TABLE_FILE, ML.CBS_FILE)})))
    return out, ledger


@pytest.mark.parametrize("setting", ["dang", "rec37"])
def test_check_71_passes_the_copys_own_schedule(tmp_path, capsys, setting):
    out, ledger = copy_output(tmp_path, setting)
    res = MC.check(out, setting, ledger)
    assert res["verdict"] == "pass", res["reasons"]
    assert (res["n_lr_lines"], res["n_grad_lines"], res["grad_steps_match"], res["group_names"]) == (
        60, 3, True, MC.GROUP_NAMES)
    assert MC.main([str(out), "--setting", setting, "--ledger", str(ledger)]) == 0
    assert no_mark(capsys.readouterr().out)


def test_check_71_catches_a_shared_cooldown_the_row_and_the_saves(tmp_path):
    out, ledger = copy_output(tmp_path / "a", "dang", cooldowns=0.4)  # MuonH with the AdamW groups' cooldown
    res = MC.check(out, "dang", ledger)
    assert res["verdict"] == "fail" and res["first_lr_mismatch"]["group"] == "muonh_g0"
    out, ledger = copy_output(tmp_path / "b", "dang")
    assert MC.check(out, "rec37", ledger)["verdict"] == "fail"  # the setting and the row of another setting
    used = json.loads((out / "hparams.json").read_text())
    used["groups"]["muonh_g0"]["cooldown_frac"] = 0.4
    (out / "hparams.json").write_text(json.dumps(used))
    assert any("muonh_g0 cooldown_frac" in r for r in MC.check(out, "dang", ledger)["reasons"])
    out, ledger = copy_output(tmp_path / "c", "rec37")
    (tmp_path / "c" / "ckpt" / "step000020.pt").write_bytes(b"other")
    assert "the saves of steps [20] are missing or differ from their lines" in MC.check(out, "rec37", ledger)["reasons"]
    out, ledger = copy_output(tmp_path / "d", "rec37")
    rows = (out / "metrics.jsonl").read_text().replace('"train_loss_batch": 3.25', '"x": 1')
    (out / "metrics.jsonl").write_text(rows)
    res = MC.check(out, "rec37", ledger)
    assert res["grad_missing_fields"] == ["train_loss_batch"] and no_mark(json.dumps(res))
    led = json.loads(ledger.read_text())
    led["code_sha256"][ML.CBS_FILE] = "0" * 64
    ledger.write_text(json.dumps(led))
    assert any("cbs_sha256" in r for r in MC.check(out, "rec37", ledger)["reasons"])


# ----------------------------------------------------------------------------- 7. the recheck (sec. 8)

def ranks(real_rows):
    return {n: min(s) for n, s in real_rows["shapes"].items()}


@pytest.mark.parametrize("kind", ["cbs_probe", "cbs_train"])
def test_7a_every_path_of_real_rows_is_in_the_table(real_rows, kind):
    paths = {R.normalise(p) for p in R.flatten(real_rows[kind])}
    assert [p for p in sorted(paths) if not R.classify(p)] == []
    classes = {cls for p in paths for cls, _, _ in R.classify(p)}
    assert classes >= {R.EXACT, R.C1, R.C2, R.C3, R.NOT} | ({R.NS_REL, R.NS_ABS} if kind == "cbs_train" else set())
    res = R.compare_rows(real_rows[kind], copy.deepcopy(real_rows[kind]), ranks(real_rows))
    assert all(res["classes"].values()) and res["unclassified"] == [] and res["excused"] == []
    assert all(f["max_diff"] in (None, 0.0) for f in res["fields"].values())


def scale_of(row, group="muonh"):
    return row["estimates"][group]["d0t0" if group == "muonh" else "d0"]["D"]


def compared(new, old, real_rows):
    return R.compare_rows(new, old, ranks(real_rows))


def test_7b_class_1_and_class_2_tolerances(real_rows):
    old = real_rows["cbs_probe"]
    for factor, ok in ((1 + 5e-5, True), (1 + 2e-4, False)):
        new = copy.deepcopy(old)
        new["estimates"]["N"] *= factor
        assert compared(new, old, real_rows)["classes"]["class1"] is ok
        new = copy.deepcopy(old)
        new["matrices"][3]["D0"] *= factor
        assert compared(new, old, real_rows)["classes"]["class1"] is ok
    s = scale_of(old)
    for delta, ok in ((5e-5, True), (2e-4, False)):
        new = copy.deepcopy(old)
        new["estimates"]["muonh"]["up"]["D"] += delta * s
        new["matrices"][5]["ip"] += delta * s
        res = compared(new, old, real_rows)
        assert res["classes"]["class2"] is ok and res["fields"]["matrices[].ip"]["ok"] is ok
    new = copy.deepcopy(old)
    new["estimates"]["s1"]["di"]["D"] += 2e-4 * scale_of(old, "s1")
    assert compared(new, old, real_rows)["classes"]["class2"] is False


def near_zero_pair(real_rows, d_old, d_new):
    """Rows whose muonh up denominator is d_old and d_new, with the note, alg1_terms m, alg1 status and reasons that
    composite2, alg1_terms2 and Alg1Tracker give for that sign."""
    rows = []
    for d in (d_old, d_new):
        row = copy.deepcopy(real_rows["cbs_probe"])
        row["estimates"]["muonh"]["up"]["D"] = d
        row["estimates"]["muonh"]["up"]["note"] = None if d > 0 else f"{E.SIGNAL_NOTE}: D = {d}"
        row["alg1_terms"]["muonh_up"].update(m=d * d if d > 0 else None, note=row["estimates"]["muonh"]["up"]["note"])
        row["alg1"]["muonh_up"].update(status="ok" if d > 0 else "no_estimate",
                                       reasons=[] if d > 0 else [f"m <= 0 or not finite: None ({E.SIGNAL_NOTE})"])
        rows.append(row)
    return rows


def test_7b_near_zero_relative_differences_and_sign_flips(real_rows):
    s = scale_of(real_rows["cbs_probe"])
    old, new = near_zero_pair(real_rows, 1e-9 * s, 3e-9 * s)  # 200% relative, far inside 1e-4 x the scale
    res = compared(new, old, real_rows)
    assert all(res["classes"].values()) and res["excused"] == [] and res["near_zero"] == []  # no exception applied
    # the sign turns inside the tolerance: excused. 4e-5, not 5e-5 (spec 14-13): with 5e-5 the difference is exactly
    # 1e-4 x the scale, and rounding put |a - b| / s above 1e-4 for some scales (CI run 2, 2026-12-10)
    old, new = near_zero_pair(real_rows, 4e-5 * s, -4e-5 * s)
    res = compared(new, old, real_rows)
    assert all(res["classes"].values()), res
    assert res["excused"] == ["alg1.muonh_up.reasons", "alg1.muonh_up.status", "alg1_terms.muonh_up.m",
                              "alg1_terms.muonh_up.note", "estimates.muonh.up.note"]
    assert res["excuse_note"].startswith("class-2 denominators within 1e-4")
    old, new = near_zero_pair(real_rows, 0.5 * s, -0.5 * s)  # far from 0: the same differences fail
    res = compared(new, old, real_rows)
    assert res["classes"]["exact"] is False and res["classes"]["class2"] is False and res["excused"] == []


def test_7b_ns_and_null_patterns_and_unclassified_paths(real_rows):
    old = real_rows["cbs_train"]
    r = ranks(real_rows)[old["ns"][0]["name"]]
    for delta, ok in ((5e-5, True), (2e-4, False)):
        new = copy.deepcopy(old)
        new["ns"][0]["s_min"] += delta / math.sqrt(r)
        assert compared(new, old, real_rows)["classes"]["ns_class"] is ok
    new = copy.deepcopy(old)
    new["ns"][1]["ell"] *= 1 + 2e-4
    assert compared(new, old, real_rows)["classes"]["ns_class"] is False
    new = copy.deepcopy(old)
    new["ns"][2]["a"] *= 2  # class 3: recorded, never judged
    res = compared(new, old, real_rows)
    assert all(res["classes"].values()) and res["fields"]["ns[].a"]["max_diff"] == 1.0
    new = copy.deepcopy(old)
    new["estimates"]["simple"]["corr_note"] = f"|G|^2 - tr Sigma / B = {MARK} <= 0"
    assert compared(new, old, real_rows)["classes"]["exact"] is False
    new = copy.deepcopy(old)
    new["write_error"] = "OSError: x"
    assert compared(new, old, real_rows)["classes"]["exact"] is False
    new = copy.deepcopy(old)
    new["estimates"]["extra"] = 1.0
    new["matrices"][0]["extra"] = 2.0
    res = compared(new, old, real_rows)
    assert res["unclassified"] == ["estimates.extra", "matrices[].extra"]
    assert R.verdict_of([res])[0] == "fail" and R.verdict_of([compared(old, old, real_rows)])[0] == "pass"
    new = copy.deepcopy(old)
    new["alg1"]["s1_d0"]["reasons"] = ["lr below floor: 1 < 0.1"]
    assert compared(new, old, real_rows)["classes"]["exact"] is False


def test_7c_the_output_holds_no_value(real_rows):
    old = {k: marked(real_rows[k]) for k in ("cbs_probe", "cbs_train")}
    new = copy.deepcopy(old)
    new["cbs_probe"]["estimates"]["N"] *= 1 + 1e-6
    new["cbs_train"]["ns"][0]["s_min"] += 1e-6  # NS s_min: an absolute tolerance, 1e-4 / sqrt(r)
    got = {1: dict(cbs_probe=new["cbs_probe"], cbs_train=new["cbs_train"], batch_sha256="ab", sqsum=None)}
    points = R.compare_all(got, {(k, 1): old[k] for k in old}, {1: "ab"}, None, ranks(real_rows))
    verdict, summary = R.verdict_of(points)
    text = json.dumps(dict(verdict=verdict, summary=summary, points=points))
    assert verdict == "pass" and no_mark(text)


def test_7d_muonh_state_order_and_the_observation_save():
    import track3_gns_probe as G
    torch.manual_seed(0)
    model = G.GPT(vocab_size=97, num_layers=12, model_dim=128)
    order = R.muonh_order(model)
    names = [n for n, _ in order]
    assert names == ([f"blocks.{i}.mlp.fc.weight" for i in range(12)]
                     + [f"blocks.{i}.mlp.proj.weight" for i in range(12)]
                     + [f"blocks.{i}.attn.{x}.weight" for i in range(12) for x in ("q", "k", "v", "proj")])
    assert [tuple(p.shape) for _, p in order] == [(512, 128)] * 12 + [(128, 512)] * 12 + [(128, 128)] * 48
    optimizers = T37.build(T37.COPY, model, HP.TABLE["rec37"][B])
    assert [id(p) for p in optimizers[1].param_groups[0]["params"]] == [id(p) for _, p in order]
    for _, p in order:
        p.grad = torch.randn_like(p)
    optimizers[1].step()
    buf = __import__("io").BytesIO()
    torch.save(dict(model=model.state_dict(), optimizers=[o.state_dict() for o in optimizers]), buf)
    buf.seek(0)
    save = torch.load(buf, weights_only=True)
    obs = dict(s=1, optimizers=track3_probe.snapshot(optimizers))
    mom = R.momenta(save["optimizers"][1], order)
    assert all(torch.equal(mom[n], optimizers[1].state[p]["momentum"]) for n, p in order)
    assert R.check_observation(save, obs, model) == len(list(model.parameters())) + 72
    bad = copy.deepcopy(save)
    st = bad["optimizers"][1]["state"]
    st[0]["momentum"], st[1]["momentum"] = st[1]["momentum"], st[0]["momentum"]  # two fc matrices swapped
    with pytest.raises(R.Stop, match="momentum 0"):
        R.check_observation(bad, obs, model)
    bad = copy.deepcopy(save)
    a, b = "blocks.0.attn.q.weight", "blocks.0.attn.k.weight"
    bad["model"][a], bad["model"][b] = bad["model"][b], bad["model"][a]
    with pytest.raises(R.Stop, match=r"group 3 parameter 24 \(blocks.0.attn.q.weight\)"):
        R.check_observation(bad, obs, model)
    with pytest.raises(R.Stop, match="one group of 72"):
        R.momenta(dict(param_groups=[dict(params=list(range(71)))], state={}), order)


@pytest.fixture
def small_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return T37.write_small_shards(tmp_path)


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def train_and_save(tmp, steps=(1, 3), K=6):
    """K updates of Tiny72 by the copy's training section with the copy's loader on the small shards, the Recorder
    (grad lines at every step) and the hooks as det-copy runs them (the probe and the record at steps); at the start
    of each of steps, the model's state and MuonH's momentum as the copy's save of that step holds them."""
    torch.manual_seed(0)
    model = T37.Tiny72()
    optimizers = T37.build(T37.COPY, model, HP.TABLE["rec37"][B])
    plan = S.shard_plan(C.TRAIN_PATTERN, T37.B_TINY, K)
    res = C.reserved(plan, seqs=T37.PROBE_SEQS, seq_len=T37.SEQ_LEN, expected_blocks=T37.SMALL_BLOCKS)
    cfg = S.Config(T37.B_TINY, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(tmp / "out"))
    lines = []
    rec = S.Recorder(cfg, optimizers, T37.B_TINY, K, plan, S.eval_steps(T37.B_TINY, K, T37.I), list(range(K)),
                     T37.print_to(lines))
    ccfg = T37.config(probe="steps", train_cbs="steps", steps=steps, setting="rec37")
    hooks = T37.hooks_for(tmp, model, optimizers, ccfg, T37.B_TINY, K, plan=plan, res=res, lines=lines,
                          load_shard=T37.load_shard_of_copy(), seq_len=T37.SEQ_LEN, probe_seqs=T37.PROBE_SEQS,
                          probe_mb_seq=T37.PROBE_MB, train_mb_seq=T37.MB_SEQ)
    names, params = R.matrices(model)
    saves, moms = {}, {}

    class Saving:
        """The hooks; the save of step s is taken before its probe, as the copy saves before before_step."""

        def __getattr__(self, name):
            return getattr(hooks, name)

        def before_step(self, step):
            if step in steps:
                saves[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                moms[step] = {n: optimizers[1].state[p]["momentum"].detach().clone() for n, p in zip(names, params)}
            hooks.before_step(step)

    ns = dict(model=model, optimizers=optimizers, mbs=T37.MB_SEQ, dist=T37.FAKE_DIST,
              train_loader=T37.loader_of_copy()(C.TRAIN_PATTERN, T37.B_TINY, seq_len=T37.SEQ_LEN),
              set_hparams=T37.set_hparams_of(T37.COPY, optimizers, K), rec=rec, record_steps=set(range(K)),
              hooks=Saving())
    code = compile(T37.between(T37.COPY, T37.TRAIN_START, T37.TRAIN_END), str(T37.COPY), "exec")
    for step in range(K):
        ns["step"] = step
        exec(code, ns)
    rec.finish()
    hooks.finish()
    return SimpleNamespace(saves=saves, moms=moms, plan=plan, res=res, out=tmp / "out")


def test_7e_the_recheck_reproduces_the_copys_records(small_shards, tmp_path, monkeypatch):
    run = train_and_save(tmp_path / "train")
    monkeypatch.setattr(R, "SQSUM_STEP", 3)  # a record step of this run (125 in stage 0)
    torch.manual_seed(7)
    model = T37.Tiny72()  # other weights until the saves are loaded
    closed = tmp_path / "recheck" / "closed"
    closed.mkdir(parents=True)
    recorders = {k: P.ProbeRecorder(closed, k) for k in ("cbs_probe", "cbs_train")}
    got = R.recompute(model, run.saves, run.moms, T37.load_shard_of_copy(), run.plan, run.res["blocks"],
                      R.function_of(R.ORIG, "zeropower_via_newtonschulz5", "@torch.compile"), recorders=recorders,
                      B=T37.B_TINY, K=6, mu=0.95, cooldown=1.0, det_mode="keep", device=torch.device("cpu"),
                      seq_len=T37.SEQ_LEN, probe_seqs=T37.PROBE_SEQS, probe_mb=T37.PROBE_MB, train_mb=T37.MB_SEQ,
                      steps=(1, 3))
    assert all(p.grad is None for p in model.parameters())
    # zero_grad between the two points: the second probe found every p.grad None (no ProbeError)
    assert [(got[s]["cbs_probe"]["status"], got[s]["cbs_probe"]["reason"]) for s in (1, 3)] == [("ok", None)] * 2
    old = {(r["kind"], r["step"]): r for k in ("cbs_probe", "cbs_train") for r in jsonl(run.out / f"{k}.jsonl")}
    train_sha = {e["step"]: e["sha256"] for e in jsonl(run.out / "cbs_events.jsonl") if e["kind"] == "train_batch"}
    grad = next(r for r in jsonl(run.out / "metrics.jsonl") if r["kind"] == "grad" and r["step"] == 3)
    names, params = R.matrices(model)
    points = R.compare_all(got, old, train_sha, grad["batch_sqsum"], {n: min(p.shape) for n, p in zip(names, params)})
    verdict, summary = R.verdict_of(points)
    assert verdict == "pass", [(p["kind"], p["step"], p["classes"], p["unclassified"]) for p in points]
    assert all(f["max_diff"] in (None, 0.0) and f["null_mismatches"] == 0 for p in points for f in p["fields"].values())
    assert [p["exact_items"] for p in points if p["kind"] == "cbs_train"] == [
        dict(batch_sha256=True), dict(batch_sha256=True, batch_sqsum=True, batch_sqsum_groups={g: True for g in
                                                                                               R.GROUP_ORDER})]
    tgz = R.close_rows(tmp_path / "recheck", recorders)
    with tarfile.open(tgz["path"]) as tar:
        assert sorted(tar.getnames()) == ["closed/cbs_probe.jsonl", "closed/cbs_train.jsonl"]
    # a recheck that skipped the momentum or read the batch elsewhere would not pass
    moms = {s: {n: torch.zeros_like(t) for n, t in m.items()} for s, m in run.moms.items()}
    recorders = {k: P.ProbeRecorder(tmp_path / "again", k) for k in ("cbs_probe", "cbs_train")}
    got = R.recompute(T37.Tiny72(), run.saves, moms, T37.load_shard_of_copy(), run.plan, run.res["blocks"],
                      R.function_of(R.ORIG, "zeropower_via_newtonschulz5", "@torch.compile"), recorders=recorders,
                      B=T37.B_TINY, K=6, mu=0.95, cooldown=1.0, det_mode="keep", device=torch.device("cpu"),
                      seq_len=T37.SEQ_LEN, probe_seqs=T37.PROBE_SEQS, probe_mb=T37.PROBE_MB, train_mb=T37.MB_SEQ,
                      steps=(1, 3))
    points = R.compare_all(got, old, train_sha, grad["batch_sqsum"], {n: min(p.shape) for n, p in zip(names, params)})
    assert R.verdict_of(points)[0] == "fail" and not all(p["classes"]["ns_class"] for p in points)


def test_recheck_inputs_stop_on_a_missing_or_changed_save(project):
    complete_det(project, "151")
    rid = ML.run_id("det-copy", "151")
    led = project.ledger / f"{rid}.json"
    rec = TL.read_ledger(led)
    sweep = Path(rec["sweep_out"])
    rows = [dict(kind=k, step=s) for k in ("cbs_probe",) for s in (1, 125)]
    (sweep / "cbs_probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (sweep / "cbs_train.jsonl").write_text("".join(json.dumps(dict(kind="cbs_train", step=s)) + "\n" for s in (1, 125)))
    (sweep / "cbs_events.jsonl").write_text("")
    with open(sweep / "metrics.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="grad", step=125, batch_sqsum={})) + "\n")
    got = R.inputs(led)
    assert got[0]["run_id"] == rid and sorted(got[2]) == [("cbs_probe", 1), ("cbs_probe", 125), ("cbs_train", 1),
                                                         ("cbs_train", 125)]
    Path(rec["saves"][0]["path"]).write_bytes(b"changed")
    with pytest.raises(R.Stop, match="SHA-256 differs from the ledger's save line"):
        R.inputs(led)
    rec["role_name"] = "dang"
    led.write_text(json.dumps(rec))
    with pytest.raises(R.Stop, match="a complete det-copy expected"):
        R.inputs(led)


# ----------------------------------------------------------------------------- 8. the verdicts (sec. 9)

def verdict_ledgers(tmp, finals=(3.2772, 3.278635), det=("pass", True, True), recheck="pass", where=None):
    """Stage-0 ledgers of complete runs with metrics_open.jsonl (and a metrics.jsonl of marker sums beside it);
    where, if given, is the prefix the ledgers' paths get in place of tmp (Bridges-2's paths read on the Mac)."""
    led = tmp / "ledger"
    led.mkdir(parents=True)

    def put(role, job, **kw):
        rid = ML.run_id(role, job)
        (led / f"{rid}.json").write_text(json.dumps(dict(run_id=rid, experiment="exp03", todo="todo9", stage="s0",
                                                         role_name=role, job_id=job, status="complete", **kw)))

    def path(p):
        return str(p).replace(str(tmp), where) if where else str(p)

    for role, job, v in (("dang", "1", finals[0]), ("rec37", "2", finals[1])):
        out = tmp / "runs" / "exp03" / f"exp03-todo9-s0-{role}_j{job}" / role / "sweep"
        out.mkdir(parents=True)
        (out / "metrics_open.jsonl").write_text(
            "".join(json.dumps(dict(kind="eval", step=s, tokens=s * B, val_loss=4.0 if s < K else v,
                                    train_time_s=s / 1.0)) + "\n" for s in (0, 125, K)))
        (out / "metrics.jsonl").write_text(json.dumps(dict(kind="grad", step=0, batch_sqsum={"x": marker(1)})) + "\n")
        put(role, job, sweep_out=path(out), gpu_memory_used_max_mib=40123, elapsed_s=4000.0)
    cmp_ = tmp / "runs" / "exp03" / "exp03-todo9-s0-det_j3" / "compare_orig_copy.json"
    cmp_.parent.mkdir(parents=True)
    cmp_.write_text(json.dumps(dict(verdict=det[0], records_b=dict(ok=det[1]),
                                    val_loss=dict(common_steps=list(V.VAL_STEPS)))))
    put("det-orig", "3")
    put("det-copy", "3", compare_verdict=det[0], compare_path=path(cmp_), blind_exit=0 if det[2] else 1,
        blind_gate_ok=det[2],
        blind_expect_steps=[1, 125])
    put("recheck", "4", recheck_verdict=recheck, recheck_summary=dict(exact=True))
    return led


@pytest.mark.parametrize("run, value, ok", [
    ("run1", 3.2772 + 0.00565, True), ("run1", 3.2772 - 0.00565, True), ("run1", 3.2772 + 0.00566, False),
    ("run1", 3.2772 - 0.00566, False), ("run2", 3.278635 + 0.00419, True), ("run2", 3.278635 - 0.00419, True),
    ("run2", 3.278635 + 0.0042, False), ("run2", 3.278635 - 0.0042, False)])
def test_8_runs_1_and_2_on_both_sides_of_the_boundary(tmp_path, run, value, ok):
    finals = (value, 3.278635) if run == "run1" else (3.2772, value)
    res = V.verdicts(verdict_ledgers(tmp_path, finals))
    r = res[run]
    assert r["verdict"] == ("pass" if ok else "fail") and r["value"] == value
    assert (r["statement"] is not None) is ok and (r["next"] is None) is ok
    n = 1 if run == "run1" else 10
    assert math.isclose(r["statistic"], abs(value - float(r["ref"])) / math.sqrt(1 + 1 / n), rel_tol=1e-9)
    if run == "run1":
        assert math.isclose(r["diff_alt"], value - 3.27768)
    assert no_mark(json.dumps(res, ensure_ascii=False))


def test_8_the_rule_is_decided_exactly():
    # the two floats nearest 3.2772 + 0.004 sqrt 2: the squared difference against 0.004^2 x 2, in fractions
    ref = V.DANG["ref"]
    up = float(ref + Fraction(4, 1000) * Fraction(14142135623730951, 10 ** 16))
    for v in (math.nextafter(up, 0), up, math.nextafter(up, 4)):
        want = (Fraction(v) - ref) ** 2 < Fraction(4, 1000) ** 2 * 2
        assert V.loss_rule(v, ref, 1)["passes"] is want
    assert [V.loss_rule(v, ref, 1)["passes"] for v in (math.nextafter(up, 0), math.nextafter(up, 4))] == [True, False]


@pytest.mark.parametrize("det, recheck", [(("pass", True, True), "pass"), (("fail", True, True), "pass"),
                                          (("pass", False, True), "pass"), (("pass", True, False), "pass"),
                                          (("pass", True, True), "fail"), (("fail", True, True), "fail")])
def test_8_run_3_and_connection_3_together(tmp_path, det, recheck):
    res = V.verdicts(verdict_ledgers(tmp_path, det=det, recheck=recheck))
    run3_ok = det == ("pass", True, True)
    assert res["run3"]["verdict"] == ("pass" if run3_ok else "fail")
    assert res["connection3"]["verdict"] == recheck
    u = res["uses"]
    assert u["run1_training_usable"] is run3_ok and u["loss_difference_of_runs_1_2_read_as_settings"] is run3_ok
    assert u["run1_in_training_estimates_usable"] is (run3_ok and recheck == "pass")
    assert u["stage2"].startswith("段階2の前提を満たす" if run3_ok and recheck == "pass" else "段階2に進まない")
    if not run3_ok:
        assert res["run3"]["next"].startswith("実装の不一致として止める（CLAUDE.md 8節）")
    if recheck == "fail":
        assert "run 1の学習の中の推定の記録は" in res["connection3"]["next"]


def test_8_no_verdict_without_a_complete_run_and_the_paths_of_the_mac(tmp_path, capsys):
    led = verdict_ledgers(tmp_path / "a", where="/ocean/projects/x/ihasegaw")
    res = V.verdicts(led)
    assert res["run1"]["verdict"] == "no verdict" and res["run3"]["verdict"] == "no verdict"
    res = V.verdicts(led, runs_dir=tmp_path / "a" / "runs" / "exp03")
    assert [res[k]["verdict"] for k in ("run1", "run2", "run3", "connection3")] == ["pass"] * 4
    assert res["uses"]["stage2"] == "段階2の前提を満たす"
    p = led / f"{ML.run_id('rec37', '2')}.json"
    rec = json.loads(p.read_text())
    rec["status"] = "stopped"
    p.write_text(json.dumps(rec))
    out = tmp_path / "v.json"
    assert V.main(["--ledger-dir", str(led), "--runs-dir", str(tmp_path / "a" / "runs" / "exp03"),
                   "--out", str(out)]) == 1
    got = json.loads(out.read_text())
    assert got["run2"]["verdict"] == "no verdict" and got["run2"]["next"].startswith("自動で進まない")
    assert "run2: no verdict (status stopped)" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("TRACK3_REPO"),
                    reason="TRACK3_REPO is not set (a clone of modded-nanogpt at 4ea6b93)")
def test_8_run_2_beside_the_public_logs(tmp_path):
    res = V.verdicts(verdict_ledgers(tmp_path), repo=os.environ["TRACK3_REPO"])
    side = res["run2_side_by_side"]
    assert len(side["public_logs"]) == 10 and side["public_train_time_s"]["n"] == 10
    assert sum(json.loads(json.dumps(side))["public_min"].values()) > 0 and side["run2"][str(K)] == 3.278635
    assert math.isclose(side["public_mean"][str(K)], 3.278635, abs_tol=5e-7)


# ----------------------------------------------------------------------------- 9. the job and submit scripts (sec. 10)

SCRIPTS = ["todo9_s0_train.sbatch", "todo9_s0_det.sbatch", "todo9_s0_recheck.sbatch", "todo9_submit.sh"]
# df -Pk: FAKE_DF_KB free (1024-byte blocks) when set, the real df otherwise
FAKE_DF = """#!/bin/sh
if [ -n "$FAKE_DF_KB" ]; then
    printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\nfake 1 1 %s 1%% /\\n' "$FAKE_DF_KB"
    exit 0
fi
exec /bin/df "$@"
"""
JOB = "4321"


class Tree:
    """$HOME/soap-cbs-muonh as a git repository (scripts/, third_party/modded_nanogpt and the four scripts), a
    $PROJECT and a bin/ of stand-ins (squeue, sacct, sbatch, nvidia-smi; python passes the scripts to the real one)."""

    def __init__(self, tmp):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-muonh", tmp / "bin", tmp / "project"
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=ignore)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt",
                        ignore=ignore)
        (self.repo / "experiments" / "exp03_track3_baseline").mkdir(parents=True)
        for name in SCRIPTS:
            shutil.copy(EXP / name, self.repo / "experiments" / "exp03_track3_baseline" / name)
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
        self.ledger = self.project / "ledger" / "runs"
        self.ledger.mkdir(parents=True)
        self.bin.mkdir()
        for path, body in ((envbin / "python", T3.FAKE_PYTHON), (envbin / "torchrun", "#!/bin/sh\nexit 0\n"),
                           (self.bin / "nvidia-smi", T3.FAKE_NVIDIA_SMI), (self.bin / "squeue", T3.FAKE_SQUEUE),
                           (self.bin / "sbatch", T3.FAKE_SBATCH), (self.bin / "sacct", T3.FAKE_SACCT),
                           (self.bin / "df", FAKE_DF)):
            path.write_text(body)
            path.chmod(0o755)
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF", "FAKE_", "SWEEP_", "PROBE_", "MUONH_", "CUBLAS_", "TODO9_",
             "DIAGNOSTIC"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def calls(self):
        path = self.tmp / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


def dry(out, prefix):
    return [x for x in out.splitlines() if x.startswith(prefix)]


def env_words(line):
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)
    return head, dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--")), words


@pytest.mark.parametrize("name", SCRIPTS)
def test_9_bash_syntax_and_the_tree_check(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert 'WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)' in text
    assert "TOP=$(git rev-parse --show-toplevel)" in text
    if name.endswith(".sbatch"):
        lines = text.splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
            assert line in lines, line
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)
        assert 'case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac' in text
        want = "unset CUBLAS_WORKSPACE_CONFIG" if name == "todo9_s0_train.sbatch" else \
            "export CUBLAS_WORKSPACE_CONFIG=:4096:8"
        assert want in lines


def test_9_submit_s0_dry_run(tree):
    sacct = ("100|exp03-todo9-s0-dang|00:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1\n"
             "101|exp03-todo8-B524288|09:00:00|gres/gpu:h100-80=1")
    res = tree.run("todo9_submit.sh", "s0", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display of the report (pytest -s)
    d = "experiments/exp03_track3_baseline"
    want = [f"DRY_RUN: sbatch --job-name=exp03-todo9-s0-dang --time=03:00:00 --export=ALL,TODO9_ROLE=dang,CAP_H=3,"
            f"RETRY_OF=,TODO9_DIAGNOSTIC= {d}/todo9_s0_train.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo9-s0-rec37 --time=02:00:00 --export=ALL,TODO9_ROLE=rec37,CAP_H=2,"
            f"RETRY_OF=,TODO9_DIAGNOSTIC= {d}/todo9_s0_train.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo9-s0-det --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF=,"
            f"TODO9_DIAGNOSTIC= {d}/todo9_s0_det.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo9-s0-recheck --time=01:00:00 --dependency=afterany:<det jobid> "
            f"--export=ALL,CAP_H=1,RETRY_OF=,TODO9_DIAGNOSTIC= {d}/todo9_s0_recheck.sbatch"]
    assert dry(res.stdout, "DRY_RUN: sbatch") == want
    assert "afterok" not in res.stdout and tree.calls() == []
    assert ("cost: spent 1.00 SU (sacct, JobName exp03-todo9-s0-*) + queued caps 0.00 SU + these jobs 16 SU = "
            "17.00 SU (limit 20)") in res.stdout
    assert "REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4" \
        in res.stdout
    assert "precheck recheck (scripts/track3_muonh_ledger.py precheck --no-parent):" in res.stdout
    assert "the parent is not checked here (--no-parent): the recheck's job checks it after det" in res.stdout


def test_9_submit_s0_submits_recheck_after_det(tree):
    res = tree.run("todo9_submit.sh", "s0", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = tree.calls()
    assert [c.split()[0] for c in calls] == ["--job-name=exp03-todo9-s0-dang", "--job-name=exp03-todo9-s0-rec37",
                                             "--job-name=exp03-todo9-s0-det", "--job-name=exp03-todo9-s0-recheck"]
    assert "--dependency=afterany:9003" in calls[3] and "--dependency" not in " ".join(calls[:3])
    assert res.stdout.splitlines()[-1] == "exp03-todo9-s0-recheck 9004"
    res = tree.run("todo9_submit.sh", "s0", dry=False, stdin="no\n")
    assert res.returncode == 1 and len(tree.calls()) == 4


def test_9_submit_refuses_outside_the_tree_the_queue_and_above_20_su(tree):
    res = tree.run("todo9_submit.sh", "s0", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muonh" in res.stderr
    spent = "1|exp03-todo9-s0-det|01:00:00|gres/gpu:h100-80=1\n2|exp03-todo9-s0-rec37|01:00:00|gres/gpu:h100-80=1"
    res = tree.run("todo9_submit.sh", "s0", FAKE_SACCT=spent)  # 4 SU spent + 16 = 20: allowed
    assert res.returncode == 0 and "= 20.00 SU (limit 20)" in res.stdout
    res = tree.run("todo9_submit.sh", "s0", FAKE_SACCT=spent + "\n3|exp03-todo9-s0-dang|00:01:00|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "20.03 SU is above the stage-0 limit of 20 SU" in res.stderr
    res = tree.run("todo9_submit.sh", "s0", FAKE_QUEUE="9 exp03-todo9-s0-det PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "a job exp03-todo9-s0-det is in the queue" in res.stderr
    for args in (("retry",), ("retry", "x"), ("x",), (), ("s0", "1")):
        res = tree.run("todo9_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args
    res = tree.run("todo9_submit.sh", "s0", DIAGNOSTIC="1")
    assert res.returncode == 1 and "DIAGNOSTIC=1 goes only with retry" in res.stderr


def test_9_submit_recheck_waits_for_a_queued_det(tree):
    res = tree.run("todo9_submit.sh", "recheck", FAKE_QUEUE="77 exp03-todo9-s0-det RUNNING 0:10 2:00:00")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s0-recheck --time=01:00:00 --dependency=afterany:77 "
        "--export=ALL,CAP_H=1,RETRY_OF=,TODO9_DIAGNOSTIC= experiments/exp03_track3_baseline/todo9_s0_recheck.sbatch"]
    assert "queued caps 4.00 SU + these jobs 2 SU" in res.stdout
    res = tree.run("todo9_submit.sh", "recheck")  # no det queued: its precheck runs here and finds no parent
    assert res.returncode == 1 and "no det-copy ledger" in res.stderr


def tree_project(tree, monkeypatch):
    """The tree's $PROJECT as the ledger tests' project (shard headers, manifest), W&B tags noted."""
    data = tree.project / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T37.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(header(n))
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: [])
    return SimpleNamespace(root=tree.project, data=data, ledger=tree.ledger, tags=[],
                           manifest=tree.project / "data" / "track3" / "manifest_103.json")


def test_9_submit_retry_and_a_second_run_for_diagnosis(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    path, rec = start_run(p, "dang", "55")
    write_train_outputs(rec, steps=[0, 125])
    ML.finish(p.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)
    res = tree.run("todo9_submit.sh", "retry", "55")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s0-dang --time=03:00:00 --export=ALL,TODO9_ROLE=dang,CAP_H=3,"
        "RETRY_OF=55,TODO9_DIAGNOSTIC= experiments/exp03_track3_baseline/todo9_s0_train.sbatch"]
    assert "retry of job 55 (dang=stopped)" in res.stdout and "never because of its values" in res.stdout
    complete_det(p, "66")
    res = tree.run("todo9_submit.sh", "retry", "66")
    assert res.returncode == 1 and "det is complete in job 66" in res.stderr
    res = tree.run("todo9_submit.sh", "retry", "66", DIAGNOSTIC="1")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s0-det --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF=66,"
        "TODO9_DIAGNOSTIC=1 experiments/exp03_track3_baseline/todo9_s0_det.sbatch"]
    res = tree.run("todo9_submit.sh", "retry", "67")
    assert res.returncode == 1 and "no stage-0 ledger of job 67" in res.stderr


def test_9_train_sbatch_dry_run(tree):
    res = tree.run("todo9_s0_train.sbatch", TODO9_ROLE="dang", CAP_H="3", FAKE_LIMIT="3:00:00", SWEEP_EVAL_TOKENS="1",
                   MUONH_NS="grid", PROBE_SEED="9", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-s0-dang_j{JOB}"
    rid = ML.run_id("dang", JOB)
    (line,) = dry(res.stdout, "DRY_RUN: run dang:")
    head, env, words = env_words(line)
    assert head == f"DRY_RUN: run dang: cd {work}/dang"
    assert env == dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="1", MUONH_SETTING="dang",
                       MUONH_PROBE="grid", MUONH_TRAIN_CBS="grid", MUONH_NS="off", MUONH_CBS_DETERMINISM="keep",
                       SWEEP_SAVE_STEPS="407,813,1219,1625,2032,2438,2844,3250",
                       SWEEP_SAVE_DIR=f"{tree.project}/checkpoints/{rid}",
                       TORCHINDUCTOR_CACHE_DIR=f"{work}/dang/inductor_cache",
                       TRITON_CACHE_DIR=f"{work}/dang/triton_cache")
    assert words[-1] == f"{tree.repo}/scripts/track3_sweep37_tuned.py"
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and not work.exists()
    (ledger,) = dry(res.stdout, "DRY_RUN: ledger:")
    lw = shlex.split(ledger.split(":", 1)[1])
    assert [lw[i + 1] for i, w in enumerate(lw) if w == "--env"] == [f"{k}={v}" for k, v in env.items()]
    for prefix, part in (("DRY_RUN: check (sec. 7.1):", "track3_muonh_check.py"),
                         ("DRY_RUN: blind_check (sec. 5.1):", "track3_muonh_blind_check.py"),
                         ("DRY_RUN: close (sec. 5.2):", "close"), ("DRY_RUN: W&B (sec. 5.3):", "upload_track3_muonh")):
        (x,) = dry(res.stdout, prefix)
        assert part in x
    res = tree.run("todo9_s0_train.sbatch", TODO9_ROLE="rec37", CAP_H="2", FAKE_LIMIT="2:00:00")
    assert res.returncode == 0, res.stderr
    (line,) = dry(res.stdout, "DRY_RUN: run rec37:")
    env = env_words(line)[1]
    assert "SWEEP_SAVE_STEPS" not in env
    assert (env["MUONH_PROBE"], env["MUONH_TRAIN_CBS"], env["MUONH_NS"]) == ("off",) * 3
    for kw, err in ((dict(CAP_H="2"), "spec 11-2 sec. 6 gives 3"),
                    (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
                    (dict(TODO9_ROLE="det"), "TODO9_ROLE must be dang or rec37"),
                    (dict(HOME=str(tree.home / "x")), "not $HOME/soap-cbs-muonh")):
        args = dict(TODO9_ROLE="dang", CAP_H="3", FAKE_LIMIT="3:00:00")
        args.update(kw)
        r = tree.run("todo9_s0_train.sbatch", **args)
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)


def test_9_det_and_recheck_sbatch_dry_runs(tree):
    res = tree.run("todo9_s0_det.sbatch", CAP_H="2", FAKE_LIMIT="2:00:00", MUONH_PROBE="grid")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-s0-det_j{JOB}"
    assert "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=:4096:8" in res.stdout
    (orig,) = dry(res.stdout, "DRY_RUN: run det-orig:")
    (copy_,) = dry(res.stdout, "DRY_RUN: run det-copy:")
    eo, ec = env_words(orig)[1], env_words(copy_)[1]
    assert eo == dict(PROBE_DETERMINISTIC="1", PROBE_SEED="1",
                      PROBE_TARGET=f"{tree.repo}/third_party/modded_nanogpt/track3_37_muonh.py",
                      PROBE_OUT=f"{work}/det-orig/probe", TORCHINDUCTOR_CACHE_DIR=f"{work}/det-orig/inductor_cache",
                      TRITON_CACHE_DIR=f"{work}/det-orig/triton_cache")
    assert ec == dict(PROBE_DETERMINISTIC="1", PROBE_SEED="1",
                      PROBE_TARGET=f"{tree.repo}/scripts/track3_sweep37_tuned.py",
                      SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="1", MUONH_SETTING="rec37",
                      MUONH_PROBE="steps", MUONH_TRAIN_CBS="steps", MUONH_CBS_STEPS="1,125",
                      MUONH_CBS_DETERMINISM="keep", SWEEP_SAVE_STEPS="1,125", SWEEP_SAVE_DIR=f"{work}/det-copy/ckpt",
                      PROBE_OUT=f"{work}/det-copy/probe", TORCHINDUCTOR_CACHE_DIR=f"{work}/det-copy/inductor_cache",
                      TRITON_CACHE_DIR=f"{work}/det-copy/triton_cache")
    assert env_words(orig)[2][-1] == f"{tree.repo}/scripts/track3_probe.py"
    (cmp_,) = dry(res.stdout, "DRY_RUN: compare:")
    assert cmp_.endswith(f"{work}/det-orig {work}/det-copy --out {work}/compare_orig_copy.json --check-records")
    (blind,) = dry(res.stdout, "DRY_RUN: blind_check (sec. 5.1):")
    assert shlex.split(blind.split(":", 1)[1])[-2:] == ["--expect-steps", "1,125"]
    res = tree.run("todo9_s0_recheck.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    (run,) = dry(res.stdout, "DRY_RUN: run recheck (if the precheck passes):")
    assert "track3_muonh_recheck.py --ledger" in run and "precheck failed: the ledger is written" in res.stdout
    assert "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=:4096:8" in res.stdout
    r = tree.run("todo9_s0_det.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00")
    assert r.returncode == 1 and "spec 11-2 sec. 6 gives 2 for det" in r.stderr


# ----------------------------------------------------------------------------- 10. the files that must not change

SHA_11_1 = {  # spec 11-1's files (merge 57fcffd)
    "scripts/track3_sweep37_tuned.py": "82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2",
    "scripts/track3_sweep37_cbs.py": "0eb59aa2ade88ad720efbfd07b7548fde7fea85fe5dd16a4e50de212a9136003",
    # spec 11-3b changed the table (it was 0da478cd...7732, merge 150ece2; spec 11-3a had changed b050e4a8...681d)
    "scripts/track3_muonh_hparams.py": "3fc744b2f512cfe9f9621624162b33d433ed5cf0df4441481b5d094e353688aa",
    "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403",
    "tests/test_sweep37.py": "aaf6211152256edafa1ac1c5c9df73f6ecf2736b260f0e990a54316fe43d9d67",
}
UNCHANGED = ["scripts/track3_ledger.py", "scripts/track3_sweep_ledger.py", "scripts/track3_check42_ledger.py",
             "scripts/track3_sweep_common.py", "scripts/track3_probe.py", "scripts/track3_probe_compare.py",
             "scripts/track3_cbs_probe.py", "scripts/track3_cbs_estimators.py", "scripts/track3_gns_probe.py",
             "scripts/upload_track3_sweep_wandb.py", "scripts/track3_sweep_check.py", "scripts/track3_log.py",
             "experiments/exp03_track3_baseline/todo8_run.sbatch", "experiments/exp03_track3_baseline/todo2_det.sbatch",
             "experiments/exp03_track3_baseline/check42.sbatch", "experiments/exp03_track3_baseline/check42_submit.sh",
             "experiments/exp03_track3_baseline/todo8_submit.sh", "experiments/exp03_track3_baseline/todo1_check.py",
             "third_party/modded_nanogpt/SHA256SUMS"]


def test_10_spec_11_1s_files_are_unchanged():
    assert {rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest() for rel in SHA_11_1} == SHA_11_1


@pytest.mark.parametrize("rel", UNCHANGED)
def test_10_existing_files_are_those_of_57fcffd(rel):
    old = subprocess.run(["git", "-C", str(REPO), "show", f"57fcffd:{rel}"], capture_output=True, check=True).stdout
    assert (REPO / rel).read_bytes() == old


@pytest.mark.parametrize("module", ["track3_muonh_ledger", "track3_muonh_blind_check", "track3_muonh_check",
                                    "track3_muonh_s0_verdict", "upload_track3_muonh_wandb"])
def test_10_login_node_parts_use_the_standard_library_only(module):
    code = f"import sys; sys.path.insert(0, 'scripts'); import {module}; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


# ----------------------------------------------------------------------------- spec 11-2 revision 1

def ledger_cmd(line):
    """The words of a "DRY_RUN: ledger...:" line: the command the job runs for the ledger's start."""
    return shlex.split(line.split(":", 2)[2])


def arg(words, name):
    return words[words.index(name) + 1]


def test_r1_16a_the_jobs_own_settings_start_all_five_roles(tree, monkeypatch):
    """Each role's start, run as the job prints it under DRY_RUN (its --env items are the variables the job exports);
    run 1's start failed before revision 1 item 1 (SWEEP_SAVE_STEPS was not in the ledger's table)."""
    p = tree_project(tree, monkeypatch)
    lines = {}
    for script, kw in (("todo9_s0_train.sbatch", dict(TODO9_ROLE="dang", CAP_H="3", FAKE_LIMIT="3:00:00")),
                       ("todo9_s0_train.sbatch", dict(TODO9_ROLE="rec37", CAP_H="2", FAKE_LIMIT="2:00:00")),
                       ("todo9_s0_det.sbatch", dict(CAP_H="2", FAKE_LIMIT="2:00:00")),
                       ("todo9_s0_recheck.sbatch", dict(CAP_H="1", FAKE_LIMIT="1:00:00"))):
        res = tree.run(script, **kw)
        assert res.returncode == 0, res.stderr
        for line in dry(res.stdout, "DRY_RUN: ledger"):
            words = ledger_cmd(line)
            lines[arg(words, "--role")] = words
    assert sorted(lines) == sorted(ML.ROLES)
    run_env = env_words(dry(tree.run("todo9_s0_train.sbatch", TODO9_ROLE="dang", CAP_H="3",
                                     FAKE_LIMIT="3:00:00").stdout, "DRY_RUN: run dang:")[0])[1]
    assert [w for i, w in enumerate(lines["dang"]) if i and lines["dang"][i - 1] == "--env"] == \
        [f"{k}={v}" for k, v in run_env.items()]  # the --env items are the run's variables

    def start(role):
        words = lines[role]
        run = Path(arg(words, "--work-dir"))
        (run / "data").mkdir(parents=True, exist_ok=True)
        if not (run / "data" / "fineweb10B").exists():
            (run / "data" / "fineweb10B").symlink_to(p.data)
        Path(arg(words, "--pip-freeze")).write_text("torch==2.14.0\n")
        extra = {"CUBLAS_WORKSPACE_CONFIG": ML.CUBLAS} if ML.ROLE_TABLE[role]["mode"] == "det" else {}
        res = subprocess.run(words, capture_output=True, text=True, env=tree.env(False, extra), cwd=tree.repo)
        assert res.returncode == 0, (role, res.stdout, res.stderr)
        return TL.read_ledger(tree.ledger / f"{ML.run_id(role, JOB)}.json")

    for role in ("dang", "rec37", "det-orig"):
        rec = start(role)
        assert rec["status"] == "running" and rec["env"] == dict(
            w.split("=", 1) for i, w in enumerate(lines[role]) if lines[role][i - 1] == "--env")
    assert TL.read_ledger(tree.ledger / f"{ML.run_id('dang', JOB)}.json")["save_steps"] == list(HP.save_steps(K))
    rec = TL.read_ledger(tree.ledger / f"{ML.run_id('det-orig', JOB)}.json")
    write_det_outputs(rec)
    assert ML.finish(tree.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    rec = start("det-copy")
    write_det_outputs(rec)
    assert ML.finish(tree.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    for role in ("det-orig", "det-copy"):
        ML.record(tree.ledger, ML.run_id(role, JOB), compare_verdict="pass")
    ML.record(tree.ledger, rec["run_id"], blind_exit=0, blind_gate_ok=True, blind_expect_steps=[1, 125])
    rec = start("recheck")
    assert rec["precheck_ok"] is True and rec["parent"]["run_id"] == ML.run_id("det-copy", JOB)


def recheck_ledger_with(project, result, job="182"):
    """A recheck ledger of a complete det job, finished on result written as recheck.json."""
    complete_det(project, str(int(job) - 1))
    path, rec = start_run(project, "recheck", job)
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    R.write_json(res / "recheck.json", result)
    return path, rec, res


def compared_result(real_rows, new=None, closed=None):
    """recheck.json as R.main writes it, from the real rows (new: the recomputed rows, the same by default)."""
    old = {k: real_rows[k] for k in ("cbs_probe", "cbs_train")}
    new = new or copy.deepcopy(old)
    got = {1: dict(cbs_probe=new["cbs_probe"], cbs_train=new["cbs_train"], batch_sha256="ab", sqsum=None)}
    points = R.compare_all(got, {(k, 1): old[k] for k in old}, {1: "ab"}, None, ranks(real_rows))
    return R.finish_result(dict(parent="p", closed_recheck=closed or dict(path="/x/closed_recheck.tgz", sha256="cd")),
                           points)


def test_r1_16b_the_recheck_summary_goes_through_the_ledger_and_the_upload(project, real_rows, fake_wandb):
    result = compared_result(real_rows)
    assert result["exit"] == 0 and result["summary"]["ns_class"] is True and "ns" not in result["summary"]
    assert set(result["summary"]) == set(ML.RECHECK_SUMMARY)  # revision 2 item 7
    path, rec, res = recheck_ledger_with(project, result)
    assert ML.finish(project.ledger, rec["run_id"], recheck_exit=result["exit"]) == (rec["run_id"], "complete")
    got = TL.read_ledger(path)
    assert got["recheck_verdict"] == "pass" and got["recheck_summary"] == {k: result["summary"][k]
                                                                            for k in ML.RECHECK_SUMMARY}
    assert ML.closed_keys(got) == [] and got["closed_sha256"] == "cd"
    assert UP.upload(path, attach=[str(res / "recheck.json")]) == 0
    (run,) = fake_wandb
    assert run.kw["job_type"] == "step5_muonh_s0_recheck" and [f.name for f in run.artifacts[0].files] == [
        "pip_freeze.txt", "recheck.json"]


def unfinished(row, reason):
    """A recomputed row whose computation did not end: record_probe's or record_train's row after an exception."""
    row = {k: v for k, v in copy.deepcopy(row).items() if k not in ("estimates", "matrices", "ns")}
    row.update(status="invalid", reason=reason, alg1_terms=None)
    return row


def test_r2_1_exit_2_only_for_a_recomputed_row_without_estimates(project, real_rows):
    new = {k: copy.deepcopy(real_rows[k]) for k in ("cbs_probe", "cbs_train")}
    new["cbs_probe"] = unfinished(new["cbs_probe"], f"probe: OutOfMemoryError: {MARK}")
    result = compared_result(real_rows, new)
    assert (result["exit"], result["verdict"], result["stop_kind"]) == (2, None, "recomputed_invalid")
    assert result["recomputed_without_estimates"] == [dict(kind="cbs_probe", step=1, reason_kind="probe")]
    p = next(x for x in result["points"] if x["kind"] == "cbs_probe")
    assert (p["status_training"], p["status_recomputed"], p["reason_kind_training"], p["reason_kind_recomputed"],
            p["recomputed_has_estimates"]) == ("ok", "invalid", None, "probe", False)
    assert no_mark(json.dumps(result))
    path, rec, _ = recheck_ledger_with(project, result)
    assert ML.finish(project.ledger, rec["run_id"], recheck_exit=2)[1] == "stopped"
    got = TL.read_ledger(path)
    assert got["recheck_stop_kind"] == "recomputed_invalid" and got["recheck_verdict"] is None
    assert got["status_note"].startswith("recomputed_invalid: recomputed rows without estimates")  # revision 2 item 5
    # with estimates, an invalid recomputed row is compared: its status and invalid marks fail the exact items
    new = {k: copy.deepcopy(real_rows[k]) for k in ("cbs_probe", "cbs_train")}
    new["cbs_train"]["matrices"][4]["invalid"] = True
    new["cbs_train"]["estimates"].update(invalid=True, invalid_reason="eigenvalue ratio below -1e-10: x")
    new["cbs_train"].update(status="invalid", reason="eigenvalue ratio below -1e-10: x")
    result = compared_result(real_rows, new)
    assert (result["exit"], result["verdict"], result["recomputed_without_estimates"]) == (1, "fail", [])
    fields = next(x for x in result["points"] if x["kind"] == "cbs_train")["fields"]
    assert all(fields[k]["mismatches"] for k in ("status", "estimates.invalid", "matrices[].invalid", "reason"))


@pytest.fixture
def two_dirs(tmp_path, monkeypatch):
    """The training's directory (the small shards) and the recheck's, whose data/ is a link to them, as each job's
    working directory links $PROJECT/data."""
    train, again = tmp_path / "train_job", tmp_path / "recheck_job"
    train.mkdir()
    again.mkdir()
    T37.write_small_shards(train)
    (again / "data").symlink_to(train / "data")
    monkeypatch.chdir(train)
    return SimpleNamespace(train=train, again=again, monkeypatch=monkeypatch)


def recheck_in(d, run, monkeypatch, K=6, moms=None):
    """The recheck of run's two points from the recheck's directory: its plan and blocks made there again."""
    monkeypatch.chdir(d.again)
    plan = S.shard_plan(C.TRAIN_PATTERN, T37.B_TINY, K)
    res = C.reserved(plan, seqs=T37.PROBE_SEQS, seq_len=T37.SEQ_LEN, expected_blocks=T37.SMALL_BLOCKS)
    closed = d.again / f"closed{len(list(d.again.glob('closed*')))}"
    closed.mkdir()
    recorders = {k: P.ProbeRecorder(closed, k) for k in ("cbs_probe", "cbs_train")}
    model = T37.Tiny72()
    return model, R.recompute(model, run.saves, moms or run.moms, T37.load_shard_of_copy(), plan, res["blocks"],
                              R.function_of(R.ORIG, "zeropower_via_newtonschulz5", "@torch.compile"),
                              recorders=recorders, B=T37.B_TINY, K=K, mu=0.95, cooldown=1.0, det_mode="keep",
                              device=torch.device("cpu"), seq_len=T37.SEQ_LEN, probe_seqs=T37.PROBE_SEQS,
                              probe_mb=T37.PROBE_MB, train_mb=T37.MB_SEQ, steps=(1, 3))


def in_training(run):
    old = {(r["kind"], r["step"]): r for k in ("cbs_probe", "cbs_train") for r in jsonl(run.out / f"{k}.jsonl")}
    sha = {e["step"]: e["sha256"] for e in jsonl(run.out / "cbs_events.jsonl") if e["kind"] == "train_batch"}
    grad = next(r for r in jsonl(run.out / "metrics.jsonl") if r["kind"] == "grad" and r["step"] == 3)
    return old, sha, grad["batch_sqsum"]


def test_r1_16c_the_recheck_from_another_working_directory(two_dirs, monkeypatch):
    run = train_and_save(two_dirs.train / "run")
    monkeypatch.setattr(R, "SQSUM_STEP", 3)
    model, got = recheck_in(two_dirs, run, monkeypatch)
    old, sha, sq = in_training(run)
    files = [(old[("cbs_probe", s)]["block"]["file"], got[s]["cbs_probe"]["block"]["file"]) for s in (1, 3)]
    assert all(a != b and Path(a).name == Path(b).name for a, b in files)  # the working directory differs
    assert str(two_dirs.train) in files[0][0] and str(two_dirs.again) in files[0][1]
    names, params = R.matrices(model)
    rank = {n: min(p.shape) for n, p in zip(names, params)}
    points = R.compare_all(got, old, sha, sq, rank)
    assert R.verdict_of(points)[0] == "pass", [(p["kind"], p["step"], p["classes"]) for p in points]
    assert all(p["fields"]["block.file"]["ok"] for p in points if p["kind"] == "cbs_probe")
    # the comparison before revision 1 item 2 (the whole path) fails a correct recheck
    monkeypatch.setitem(R.FIELDS, "block.file", [(R.EXACT, None, None)])
    points = R.compare_all(got, old, sha, sq, rank)
    assert R.verdict_of(points)[0] == "fail"
    assert [p["fields"]["block.file"]["mismatches"] for p in points if p["kind"] == "cbs_probe"] == [1, 1]


def test_r1_16e_a_training_batch_or_its_squared_norms_that_differ_fail(two_dirs, monkeypatch):
    run = train_and_save(two_dirs.train / "run")
    monkeypatch.setattr(R, "SQSUM_STEP", 3)
    model, got = recheck_in(two_dirs, run, monkeypatch)
    old, sha, sq = in_training(run)
    names, params = R.matrices(model)
    rank = {n: min(p.shape) for n, p in zip(names, params)}
    assert R.verdict_of(R.compare_all(got, old, sha, sq, rank))[0] == "pass"
    points = R.compare_all(got, old, {**sha, 3: "0" * 64}, sq, rank)
    p3 = next(p for p in points if p["kind"] == "cbs_train" and p["step"] == 3)
    assert R.verdict_of(points)[0] == "fail" and p3["exact_items"]["batch_sha256"] is False
    assert p3["classes"]["exact"] is False
    bad = dict(sq, muonh_g0=sq["muonh_g0"] * (1 + 1e-12))
    points = R.compare_all(got, old, sha, bad, rank)
    p3 = next(p for p in points if p["kind"] == "cbs_train" and p["step"] == 3)
    assert R.verdict_of(points)[0] == "fail" and p3["exact_items"]["batch_sqsum"] is False
    assert p3["exact_items"]["batch_sqsum_groups"] == dict(adamw_g0=True, adamw_g1=True, adamw_g2=True,
                                                           muonh_g0=False)


def test_r1_16d_gate_ok_lets_only_the_coarse_range_through(project, capsys, real_rows, tmp_path):
    rows = [point(real_rows, kind, s, m) for s, m in ((1, 1), (125, 2)) for kind in ("cbs_probe", "cbs_train")]
    rows[2]["estimates"]["s1"]["d0"]["b_s1_tokens"] = IN_RANGE * 1e6  # out of the coarse range only
    out = blind_run(tmp_path / "blind", rows)
    code, res, *_ = run_blind(capsys, out, "--expect-steps", "1,125")  # det-copy's
    assert (code, res["gate_ok"], res["reasons"]) == (1, True, ["1 points outside the coarse range"])
    ids = complete_det(project, "191", blind_exit=code, blind_path=str(out.parent / "blind.json"))
    rec = TL.read_ledger(project.ledger / f"{ids['det-copy']}.json")
    assert (rec["blind_exit"], rec["blind_gate_ok"]) == (1, True)
    assert ML.precheck(project.ledger, "recheck")[-1].endswith("gate_ok")
    led = verdict_ledgers(tmp_path / "v")
    p = led / f"{ML.run_id('det-copy', '3')}.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), blind_exit=1, blind_gate_ok=True)))
    assert V.verdicts(led)["run3"]["verdict"] == "pass"
    rows[0].update(status="invalid", reason="probe: x")  # an invalid point closes the gate
    code, res, *_ = run_blind(capsys, blind_run(tmp_path / "blind2", rows))
    assert (code, res["gate_ok"]) == (1, False)


def test_r1_16f_the_three_added_exit_1_conditions(tmp_path, capsys, real_rows):
    out = blind_run(tmp_path / "a", grid_rows(real_rows))
    with open(out / "cbs_events.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="probe_step", step=625, m=5, status="error",
                                error=f"RuntimeError: CUDA out of memory {MARK}")) + "\n")
    code, res, console, text, _ = run_blind(capsys, out)
    assert (code, res["gate_ok"], res["reasons"]) == (1, False, ["1 hook errors (kinds: RuntimeError)"])
    assert no_mark(console, text)
    out = blind_run(tmp_path / "b", grid_rows(real_rows))
    summary = json.loads((out / "cbs_summary.json").read_text())
    summary["points"]["probe"].append([750, 6])
    (out / "cbs_summary.json").write_text(json.dumps(summary))
    code, res, *_ = run_blind(capsys, out)
    assert (code, res["gate_ok"], res["missing_points"]) == (1, False, [dict(kind="cbs_probe", step=750)])
    rows = grid_rows(real_rows)
    rows[1]["write_error"] = f"OSError: disk full {MARK}"
    code, res, console, text, _ = run_blind(capsys, blind_run(tmp_path / "c", rows))
    assert (code, res["gate_ok"], res["reasons"]) == (1, False, ["1 rows with a write error"])
    assert no_mark(console, text)


def test_r1_11_an_unexpected_exception_is_exit_2_with_its_type_only(tmp_path, capsys, real_rows):
    out = blind_run(tmp_path, grid_rows(real_rows))
    summary = json.loads((out / "cbs_summary.json").read_text())
    summary["points"]["probe"] = [[125, 1, f"{MARK}"]]  # not a pair: a ValueError while reading the plan
    (out / "cbs_summary.json").write_text(json.dumps(summary))
    code, res, console, text, opened = run_blind(capsys, out)
    assert (code, res["gate_ok"], res["reasons"]) == (2, False, ["unexpected error: ValueError"])
    assert no_mark(console, text) and opened == ""


def test_r1_17_a_reason_that_is_not_text_shows_its_type_only(tmp_path, capsys, real_rows):
    rows = grid_rows(real_rows)
    rows[0].update(status="invalid", reason=float(f"7.{MARK}"))
    code, res, console, text, _ = run_blind(capsys, blind_run(tmp_path, rows))
    assert code == 1 and res["points"][0]["reason_kind"] == "<float>" and no_mark(console, text)
    assert R.kind_of(float(f"7.{MARK}")) == "<float>" and R.kind_of("probe: x") == "probe"


# allowed keys and the keys whose value may be a number (spec 11-2 sec. 5.1 and 8; revision 1 item 16)
BLIND_KEYS = {"sweep_out", "expect_steps", "todo7", "inputs", "exit", "reasons", "gate_ok", "points", "counts",
              "alg1_reason_points", "no_estimate_causes", "planned_points", "missing_points", "hook_errors", "expect",
              "metrics_rows", "w_frob_rel_diff_max", "summary_finished", "metrics_open"}
BLIND_POINT = {"kind", "step", "tokens", "m", "block", "status", "reason_null", "reason_kind", "no_estimate_cause",
               "alg1", "estimates_finite", "n_nonfinite", "denominators_positive", "ns_finite", "seconds",
               "sync_seconds", "first_call", "w_frob_rel_diff_max", "lr_mult", "lr_at_least_floor", "coarse_range",
               "write_error"}
BLIND_NUMBERS = {"exit", "expect_steps[]", "points[].step", "points[].tokens", "points[].m", "points[].block",
                 "points[].n_nonfinite", "points[].seconds.*", "points[].sync_seconds",
                 "points[].w_frob_rel_diff_max", "points[].lr_mult", "counts.*.*", "alg1_reason_points.*.*",
                 "no_estimate_causes.*.*", "planned_points.*[][]", "missing_points[].step", "hook_errors[].step",
                 "expect[].step", "metrics_rows.*", "w_frob_rel_diff_max"}
RECHECK_KEYS = {"parent", "inputs", "backend", "observation_check", "closed_recheck", "verdict", "verdict_if_compared",
                "summary", "points", "recomputed_without_estimates", "exit", "stop", "stop_kind", "seconds",
                "max_memory_allocated_bytes", "torch", "gpu", "hostname", "total_seconds"}
RECHECK_POINT = {"fields", "classes", "unclassified", "excused", "near_zero", "excuse_note", "kind", "step",
                 "status_training", "status_recomputed", "reason_kind_training", "reason_kind_recomputed",
                 "exact_items", "recomputed_has_estimates"}
RECHECK_FIELD = {"path", "cls", "n", "mismatches", "max_diff", "null_mismatches", "differences", "ok"}
RECHECK_NUMBERS = {"exit", "summary.n_unclassified", "summary.n_excused", "summary.points", "points[].step",
                   "points[].fields.*.n", "points[].fields.*.mismatches", "points[].fields.*.max_diff",
                   "points[].fields.*.null_mismatches", "points[].fields.*.differences",
                   "recomputed_without_estimates[].step",
                   "seconds.*", "max_memory_allocated_bytes", "total_seconds", "observation_check.tensors_equal"}
# dicts whose keys are names (of groups, statuses, kinds, steps, fields, alg1 keys), written * in the paths above
NAMED = ("counts", "counts.*", "alg1_reason_points", "alg1_reason_points.*", "no_estimate_causes",
         "no_estimate_causes.*", "metrics_rows", "planned_points", "inputs", "points[].alg1", "points[].seconds",
         "points[].denominators_positive", "points[].fields", "points[].classes", "points[].exact_items",
         "points[].exact_items.batch_sqsum_groups", "seconds", "backend")


def walk(obj, path=""):
    """(path, leaf) of a JSON output, list indices written [] and the keys of NAMED dicts written *."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = "*" if path in NAMED else k
            yield from walk(v, f"{path}.{key}" if path else key)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v, f"{path}[]")
    else:
        yield path, obj


def check_fields(out, top, point, numbers, field=None):
    for path, v in walk(out):
        head = path.split(".")[0].split("[")[0]
        assert head in top, path
        if path.startswith("points[]."):
            assert path.split(".")[1].split("[")[0] in point, path
        if field is not None and path.startswith("points[].fields.*."):
            assert path.split(".")[3] in field, path
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            assert path in numbers, (path, v)
        if isinstance(v, str):
            assert MARK not in v, path


def test_r1_16g_blind_check_and_recheck_outputs_hold_only_their_fields(tmp_path, capsys, real_rows):
    rows = grid_rows(real_rows)
    rows[0].update(status="invalid", reason=f"probe: ProbeError: {MARK}")
    code, res, *_ = run_blind(capsys, blind_run(tmp_path, rows), "--expect-steps", "125")
    assert code == 1
    check_fields(res, BLIND_KEYS, BLIND_POINT, BLIND_NUMBERS)
    old = {k: marked(real_rows[k]) for k in ("cbs_probe", "cbs_train")}
    new = copy.deepcopy(old)
    new["cbs_probe"]["estimates"]["N"] *= 1 + 1e-6
    old["cbs_train"]["ns"][3]["note"] = "s_min not finite"
    new["cbs_train"]["ns"][3]["note"] = f"s_min<=0: {MARK}"  # class 3: a difference counted, its text never shown
    got = {1: dict(cbs_probe=new["cbs_probe"], cbs_train=new["cbs_train"], batch_sha256="ab", sqsum=None),
           125: dict(cbs_probe=new["cbs_probe"], cbs_train=new["cbs_train"], batch_sha256="ab",
                     sqsum={g: marker(i) for i, g in enumerate(R.GROUP_ORDER)})}
    old_rows = {(k, s): old[k] for k in old for s in (1, 125)}
    points = R.compare_all(got, old_rows, {1: "ab", 125: "ab"}, {g: marker(i) for i, g in enumerate(R.GROUP_ORDER)},
                           ranks(real_rows))
    result = R.finish_result(dict(parent="p", inputs={"/x/a.pt": "ab"}, observation_check=dict(tensors_equal=1),
                                  closed_recheck=dict(path="/x", sha256="cd"), seconds={"1": 2.5},
                                  max_memory_allocated_bytes=10, torch="2.14", gpu="g", hostname="h",
                                  total_seconds=3.0), points)
    assert result["exit"] == 0
    assert next(p for p in points if p["kind"] == "cbs_train")["fields"]["ns[].note"]["differences"] == 1
    check_fields(json.loads(json.dumps(result)), RECHECK_KEYS, RECHECK_POINT, RECHECK_NUMBERS, RECHECK_FIELD)


def test_r1_12_13_retry_is_required_and_a_diagnosis_is_not_the_result(project):
    path, rec = start_run(project, "rec37", "201")
    write_train_outputs(rec, steps=[0, 125])
    ML.finish(project.ledger, rec["run_id"], torchrun_exit=1)  # failed
    with pytest.raises(TL.LedgerError, match="todo9_submit.sh retry 201"):
        ML.precheck(project.ledger, "rec37")
    path, rec = start_run(project, "rec37", "202", retry_of="201", diagnostic=True)
    write_train_outputs(rec)
    assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    # the complete second run for diagnosis is not rec37's result: a retry of the failed run may still run
    assert ML.precheck(project.ledger, "rec37", retry_of="201")[-1] == "retry of job 201 (rec37=failed)"
    assert ML.latest(project.ledger, "rec37")["job_id"] == "201"


def test_r1_10_14_the_uses_wait_for_every_verdict_and_an_observation_mismatch(tmp_path):
    led = verdict_ledgers(tmp_path)
    p = led / f"{ML.run_id('recheck', '4')}.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps(dict(rec, status="stopped", recheck_verdict=None, recheck_stop_kind="observation")))
    res = V.verdicts(led)
    u = res["uses"]
    assert res["connection3"]["verdict"] == "no verdict" and res["connection3"]["why"] == "status stopped (observation)"
    assert u["stage2"] == "つながり3が止まった（observation）。原因を切り分けてから、ユーザーが決める"  # revision 2 item 5
    assert (u["run1_training_usable"], u["run1_saves_usable"]) == (True, False)
    assert u["run1_saves_note"].startswith("原因が分かるまで使わない") and u["run1_in_training_estimates_usable"] is False
    p.write_text(json.dumps(dict(rec, status="stopped", recheck_verdict=None, recheck_stop_kind="input")))
    u = V.verdicts(led)["uses"]
    assert u["run1_saves_usable"] is True and u["stage2"] == "判定待ち（判定なし：つながり3）"
    d = led / f"{ML.run_id('dang', '1')}.json"
    d.write_text(json.dumps(dict(json.loads(d.read_text()), status="stopped")))
    res = V.verdicts(led)
    assert res["uses"]["run1_training_usable"] is False and res["uses"]["stage2"].startswith("判定待ち（判定なし：run 1")


def test_r1_8_the_det_job_checks_the_free_space(tree):
    res = tree.run("todo9_s0_det.sbatch", CAP_H="2", FAKE_LIMIT="2:00:00", FAKE_DF_KB=str(27_000_000_000 // 1024))
    assert res.returncode == 1 and "the 18 saves need more than 27000000000" in res.stderr
    res = tree.run("todo9_s0_det.sbatch", CAP_H="2", FAKE_LIMIT="2:00:00", FAKE_DF_KB=str(27_000_000_000 // 1024 + 1))
    assert res.returncode == 0 and "> 27000000000 bytes for 18 saves" in res.stdout
    res = tree.run("todo9_submit.sh", "s0")
    assert "det about 25 GB" in res.stdout and "finish --run-id <run_id>" in res.stdout


def test_r1_17_the_recheck_job_says_when_there_is_no_parent(tree):
    res = tree.run("todo9_s0_recheck.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00")
    assert res.returncode == 0 and "parent: none (no det-copy ledger" in res.stdout


# ----------------------------------------------------------------------------- spec 11-2 revision 2

def real_det_copy_saves(rec, swap):
    """det-copy's saves at s = 1 and 125 as the copy writes them (Recorder.save's payload) and the observation saves
    as track3_probe.py writes them (snapshot), from a small GPT with #37's 72 matrix names and the copy's optimizers
    after a MuonH step; swap: two of MuonH's momenta exchanged in the observation saves. The save lines of
    metrics.jsonl, the rows the recheck reads and a grad row at 125 are written too."""
    import track3_gns_probe as G
    torch.manual_seed(0)
    model = G.GPT(vocab_size=97, num_layers=12, model_dim=128)
    optimizers = T37.build(T37.COPY, model, HP.TABLE["rec37"][B])
    for _, p in R.muonh_order(model):
        p.grad = torch.randn_like(p)
    optimizers[1].step()
    sweep, probe, ckpt = Path(rec["sweep_out"]), Path(rec["probe_out"]), Path(rec["save_dir"])
    rows = [dict(kind="eval", step=s, tokens=s * B, val_loss=4.0, train_time_s=1.0) for s in (0, 125, 250)]
    for s in ML.RECHECK_STEPS:
        path = ckpt / f"step{s:06d}.pt"
        torch.save(dict(step=s, model=model.state_dict(), optimizers=[o.state_dict() for o in optimizers]), path)
        rows.append(dict(kind="save", step=s, path=str(path), bytes=path.stat().st_size, sha256=S.sha256_file(path)))
        obs = dict(s=s, optimizers=track3_probe.snapshot(optimizers))
        if swap:
            st = obs["optimizers"][1]["groups"][0]["state"]
            st[0], st[1] = st[1], st[0]
        (probe / f"s{s:06d}.pt").unlink()
        torch.save(obs, probe / f"s{s:06d}.pt")
    rows.append(dict(kind="grad", step=125, batch_sqsum={g: marker(i) for i, g in enumerate(R.GROUP_ORDER)}))
    (sweep / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for kind in ("cbs_probe", "cbs_train"):
        (sweep / f"{kind}.jsonl").write_text("".join(json.dumps(dict(kind=kind, step=s)) + "\n" for s in (1, 125)))
    (sweep / "cbs_events.jsonl").write_text("".join(json.dumps(dict(kind="train_batch", step=s, sha256="ab")) + "\n"
                                                    for s in (1, 125)))
    return model


@pytest.mark.parametrize("swap", [True, False])
def test_r2_2_an_observation_mismatch_reaches_the_verdict(project, monkeypatch, tmp_path, swap):
    """Stop(kind=observation) in the recheck -> recheck.json stop_kind -> the ledger's recheck_stop_kind -> the
    verdict's run1_saves_usable, with no ledger field written by hand."""
    path, rec = start_run(project, "dang", "301")  # run 1, complete
    write_train_outputs(rec)
    ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    for role in ("det-orig", "det-copy"):
        _, rec = start_run(project, role, "302")
        write_det_outputs(rec)
        if role == "det-copy":
            real_det_copy_saves(rec, swap)
        assert ML.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    cmp_ = tmp_path / "compare_orig_copy.json"
    cmp_.write_text(json.dumps(dict(verdict="pass", records_b=dict(ok=True),
                                    val_loss=dict(common_steps=list(V.VAL_STEPS)))))
    for role in ("det-orig", "det-copy"):
        ML.record(project.ledger, ML.run_id(role, "302"), compare_verdict="pass", compare_path=str(cmp_))
    ML.record(project.ledger, ML.run_id("det-copy", "302"), blind_exit=0, blind_gate_ok=True,
              blind_expect_steps=[1, 125])
    _, recheck = start_run(project, "recheck", "303")
    assert recheck["precheck_ok"] is True
    import track3_gns_probe as G

    def cpu_run(ledger_path, out):  # run() up to its comparison of the saves; the rest needs the GPU
        _, files, *_ = R.inputs(ledger_path)
        torch.manual_seed(1)
        return dict(loaded=R.load_saves(files, G.GPT(vocab_size=97, num_layers=12, model_dim=128), {})[2])

    monkeypatch.setattr(R, "run", cpu_run)
    parent = project.ledger / f"{ML.run_id('det-copy', '302')}.json"
    if not swap:
        assert cpu_run(parent, None) == dict(loaded=len(list(G.GPT(97, 12, 128).parameters())) * 2 + 72 * 2)
        return
    code = R.main(["--ledger", str(parent), "--out", recheck["results_dir"]])
    out = json.loads((Path(recheck["results_dir"]) / "recheck.json").read_text())
    assert (code, out["stop_kind"]) == (2, "observation") and "differs from the observation save" in out["stop"]
    assert ML.finish(project.ledger, recheck["run_id"], recheck_exit=code)[1] == "stopped"
    led = TL.read_ledger(project.ledger / f"{recheck['run_id']}.json")
    assert led["recheck_stop_kind"] == "observation" and led["status_note"].startswith("observation: Stop: MuonH's")
    res = V.verdicts(project.ledger)
    assert (res["run3"]["verdict"], res["connection3"]["why"]) == ("pass", "status stopped (observation)")
    u = res["uses"]
    assert (u["run1_training_usable"], u["run1_saves_usable"]) == (True, False)
    assert u["stage2"] == "つながり3が止まった（observation）。原因を切り分けてから、ユーザーが決める"


def test_r2_3_submit_recheck_runs_its_precheck_without_the_parent(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    queued = "77 exp03-todo9-s0-det RUNNING 0:10 2:00:00"
    res = tree.run("todo9_submit.sh", "recheck", FAKE_QUEUE=queued)
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    assert "precheck recheck (scripts/track3_muonh_ledger.py precheck --no-parent):" in res.stdout
    assert "the parent is not checked here (--no-parent)" in res.stdout
    path, rec = start_run(p, "recheck", "88")  # no parent: written and stopped
    ML.finish(p.ledger, rec["run_id"], recheck_exit=2)
    res = tree.run("todo9_submit.sh", "recheck", FAKE_QUEUE=queued)
    assert res.returncode == 1 and "todo9_submit.sh retry 88" in res.stderr
    res = tree.run("todo9_submit.sh", "retry", "88", FAKE_QUEUE=queued)
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s0-recheck --time=01:00:00 --dependency=afterany:77 "
        "--export=ALL,CAP_H=1,RETRY_OF=88,TODO9_DIAGNOSTIC= experiments/exp03_track3_baseline/todo9_s0_recheck.sbatch"]
    res = tree.run("todo9_submit.sh", "s0")  # s0 checks its recheck the same way before submitting anything
    assert res.returncode == 1 and "todo9_submit.sh retry 88" in res.stderr
    r = subprocess.run([sys.executable, "scripts/track3_muonh_ledger.py", "precheck", "--unit", "dang", "--no-parent",
                        "--ledger-dir", str(p.ledger)], cwd=tree.repo, capture_output=True, text=True)
    assert r.returncode == 1 and "--no-parent goes only with --unit recheck" in r.stderr


def test_r2_4_a_retry_names_the_latest_open_run(project):
    for job, retry in (("401", None), ("402", "401")):
        path, rec = start_run(project, "rec37", job, retry_of=retry)
        write_train_outputs(rec, steps=[0, 125])
        ML.finish(project.ledger, rec["run_id"], torchrun_exit=1)  # failed twice
    with pytest.raises(TL.LedgerError, match="retries the latest, job 402, not 401"):
        ML.precheck(project.ledger, "rec37", retry_of="401")
    assert ML.precheck(project.ledger, "rec37", retry_of="402")[-1] == "retry of job 402 (rec37=failed)"
    ML.invalidate(project.ledger, ML.run_id("rec37", "402"), "a broken node")
    assert ML.precheck(project.ledger, "rec37", retry_of="401")[-1] == "retry of job 401 (rec37=failed)"


def test_r2_5_a_fail_lists_the_verdicts_still_open(tmp_path):
    led = verdict_ledgers(tmp_path, det=("fail", True, True))
    p = led / f"{ML.run_id('recheck', '4')}.json"
    p.unlink()
    d = led / f"{ML.run_id('dang', '1')}.json"
    d.write_text(json.dumps(dict(json.loads(d.read_text()), status="running")))
    u = V.verdicts(led)["uses"]
    assert u["stage2"] == "段階2に進まない（原因を切り分けてから、ユーザーが決める）。まだ判定のない回：run 1、つながり3"


def test_r2_6_run_3_needs_the_val_losses_of_0_125_and_250(tmp_path):
    led = verdict_ledgers(tmp_path)
    assert V.verdicts(led)["run3"]["verdict"] == "pass"
    cmp_ = tmp_path / "runs" / "exp03" / "exp03-todo9-s0-det_j3" / "compare_orig_copy.json"
    for steps in ([0, 125], [0, 125, 250, 375], []):
        cmp_.write_text(json.dumps(dict(verdict="pass", records_b=dict(ok=True), val_loss=dict(common_steps=steps))))
        res = V.verdicts(led)["run3"]
        assert res["verdict"] == "fail" and res["parts"]["val_loss_steps"] is False, steps


def test_r2_8_consumed_tokens_of_the_det_runs(project):
    ids = complete_det(project, "501")
    for role in ("det-orig", "det-copy"):
        rec = TL.read_ledger(project.ledger / f"{ids[role]}.json")
        assert (rec["probe_stopped_at"], rec["consumed_tokens"], rec["consumed_tokens_lower_bound"]) == (
            250, 250 * B, 250 * B)


def test_r2_9_record_checks_the_expect_steps_of_the_output(project, capsys, real_rows, tmp_path):
    rows = [point(real_rows, kind, s, m) for s, m in ((1, 1), (125, 2)) for kind in ("cbs_probe", "cbs_train")]
    out = blind_run(tmp_path / "blind", rows)
    assert run_blind(capsys, out, "--expect-steps", "125")[0] == 0  # not det-copy's 1,125
    with pytest.raises(TL.LedgerError, match=r"was run with --expect-steps \[125\], not \[1, 125\]"):
        complete_det(project, "601", blind_exit=0, blind_path=str(out.parent / "blind.json"))


def test_r2_9_a_console_line_that_fails_is_exit_2(tmp_path, capsys, real_rows):
    rows = grid_rows(real_rows)
    rows[0]["seconds"]["total"] = f"{MARK} s"  # not a number: the console line cannot be formatted
    code, res, console, text, opened = run_blind(capsys, blind_run(tmp_path, rows))
    assert (code, res["reasons"]) == (2, ["unexpected error: ValueError"]) and no_mark(console, text) and opened == ""
