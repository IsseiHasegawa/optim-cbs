"""Spec 12-2 sec. 13 (exp03 stream K, KL-SOAP-H stage 0): the names, the ledger (start, precheck with todo10.md's rule
3b, finish, record, close, invalidate), the caps, blind_check on real and made-up records with a marker per closed
quantity and the sign check, the W&B upload with W&B replaced, the check of sec. 7, the comparison of run 3 on made-up
observation saves, the recheck (the table on real rows of the hooks, made-up pairs, and a CPU run of the copy whose
records the recheck reproduces bit for bit), the verdicts, the job and submit scripts (DRY_RUN, stand-ins for squeue,
sacct, sbatch, df, nvidia-smi and python), SIGTERM in child processes, and the files that must not change. CPU only,
no GPU, no network, no W&B.

Marker values: each closed quantity gets its own digits (0.<ten digits> ending in 5, its first nine digits searched
for), and no open output may hold any of them."""
import copy
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep19 as T19  # noqa: E402
import test_todo3_sweep as T3  # noqa: E402
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_klsoap_blind_check as BC  # noqa: E402
import track3_klsoap_check as CK  # noqa: E402
import track3_klsoap_det_compare as DC  # noqa: E402
import track3_klsoap_hparams as HP  # noqa: E402
import track3_klsoap_ledger as KL  # noqa: E402
import track3_klsoap_recheck as R  # noqa: E402
import track3_klsoap_s0_verdict as V  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_probe  # noqa: E402
import track3_sweep19_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import upload_track3_klsoap_wandb as UP  # noqa: E402

B1 = 524288
STEPS_CPU, K_CPU = (1, 2, 3), 6  # the CPU run's points (det-copy's are 1, 2 and 125)
ALL_RUNS = [(r, None) for r in KL.ROLES if r != "timing"] + [("timing", b) for b in KL.TIMING_BATCHES]


@pytest.fixture(autouse=True)
def unarmed():
    """UNORM is one object of the module: no test leaves it armed or holding another test's tensors."""
    C.UNORM.armed, C.UNORM._got = False, []
    yield
    C.UNORM.armed, C.UNORM._got = False, []


# ----------------------------------------------------------------------------- 1. names (sec. 4)

@pytest.mark.parametrize("role, batch", ALL_RUNS)
def test_1_run_id_role_unit_method_and_job_name(role, batch):
    rid = KL.run_id(role, "49999999", batch)
    B, K = KL.batch_steps(role, batch)
    assert rid == f"exp03-step5-klsoap-s0_{role}_B{B}_K{K}_j49999999" and len(rid) <= 64
    m = KL.RUN_ID.match(rid)
    assert (m["role"], int(m["batch"]), int(m["steps"])) == (role, B, K)
    spec = KL.ROLE_TABLE[role]
    want = "step5_klsoap_s0" if role in ("dang", "rec19") else "step5_klsoap_s0_" + role.replace("-", "_")
    assert spec["ledger_role"] == want and "-" not in spec["ledger_role"]
    method = {"dang": "klsoaph_dang_tuned"}.get(role, "klsoaph19")
    if role == "timing":
        method = "klsoaph_dang_interp" if batch == 262144 else "klsoaph_dang_tuned"
    assert KL.method(role, batch) == method
    unit = "det" if role.startswith("det") else role
    assert KL.UNIT_OF[role] == unit and KL.job_name(unit) == f"exp03-todo10-s0-{unit}"
    assert (B, K) == {"dang": (B1, 3250), "rec19": (B1, 3125), "timing": (batch, 100)}.get(role, (B1, 3125))


def test_1_the_eight_roles_and_what_is_refused():
    assert KL.ROLES == ("dang", "rec19", "det-orig1", "det-orig2", "det-orig3", "det-copy", "recheck", "timing")
    assert KL.UNITS["det"] == ("det-orig1", "det-copy", "det-orig2", "det-orig3")  # the order of the det job
    for bad in (("det-orig", "1", None), ("timing", "1", B1), ("dang", "1", 262144), ("dang", "x", None)):
        with pytest.raises(TL.LedgerError):
            KL.run_id(*bad)
    longest = max(len(KL.run_id(r, "99999999", b)) for r, b in ALL_RUNS)
    assert longest <= 64


def test_1_run_ids_do_not_mix_with_other_ledgers(tmp_path):
    led = tmp_path / "runs"
    led.mkdir()
    others = ["exp03-baseline-todo1_muon36_r1_j1", "exp03-step4-todo8_muonw_B524288_K3250_j4",
              "exp03-step5-muonh-s0_dang_B524288_K3250_j6", "exp03-step5-muonh-s2_lr_mu1_x1_B524288_K3250_j7",
              "exp03-step5-check42_muonw_j8"]
    for name in others:
        (led / f"{name}.json").write_text(json.dumps(dict(run_id=name, experiment="exp03", role_name="dang",
                                                          todo="todo10", stage="s0", job_id="1")))
    assert KL.load_all(led) == []
    mine = KL.run_id("dang", "7")
    for glob in ("exp03-step5-muonh-*", "exp03-step5-muonh-s0_*", "exp03-step4-todo8_*", "exp03-baseline-todo1_*"):
        assert not Path(f"{mine}.json").match(glob)
    assert not KL.RUN_ID.match("exp03-step5-muonh-s0_dang_B524288_K3250_j6")


# ----------------------------------------------------------------------------- 2. the ledger (sec. 6)

def header(n):
    return struct.pack("<3i", 20240520, 1, n) + bytes(1024 - 12)


def new_project(tmp):
    """$PROJECT under tmp: 103 shard headers (the real token counts), the manifest, an empty ledger directory and a
    node-local disk."""
    root = tmp / "project"
    data = root / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T19.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(header(n))
    manifest = root / "data" / "track3" / "manifest_103.json"
    manifest.write_text('{"files": []}\n')
    ledger = root / "ledger" / "runs"
    ledger.mkdir(parents=True)
    local = tmp / "local"
    local.mkdir()
    return SimpleNamespace(root=root, data=data, manifest=manifest, ledger=ledger, local=local, tags=[])


@pytest.fixture
def project(tmp_path, monkeypatch):
    """new_project, the W&B tag of invalidate noted, never sent."""
    p = new_project(tmp_path)
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: p.tags.extend(ids) or [])
    return p


def run_dir(p, role, job, batch=None):
    unit = KL.UNIT_OF[role]
    work = p.root / "runs" / "exp03" / f"exp03-todo10-s0-{unit}_j{job}"
    run = work / (f"timing_B{batch}" if role == "timing" else role)
    (run / "data").mkdir(parents=True, exist_ok=True)
    link = run / "data" / "fineweb10B"
    if not link.exists():
        link.symlink_to(p.data)
    (work / "pip_freeze.txt").write_text("torch==2.14.0\n")
    return run, work / "pip_freeze.txt"


def env_of(p, role, run, rid, job, batch=None):
    env = dict(KL.role_env(role, batch), TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"),
               TRITON_CACHE_DIR=str(run / "triton_cache"))
    if role in KL.DET_ROLES:
        env.update(PROBE_TARGET=str(KL.REPO / KL.ROLE_TABLE[role]["code"]),
                   PROBE_OUT=KL.local_probe_out(p.local, job, role))
    if role == "dang":
        env["SWEEP_SAVE_DIR"] = str(p.root / "checkpoints" / rid)
    if role == "det-copy":
        env["SWEEP_SAVE_DIR"] = str(run / "ckpt")
    return env


def start_run(p, role, job, batch=None, env=None, **kw):
    run, pip = run_dir(p, role, job, batch)
    rid = KL.run_id(role, job, batch)
    det = role in KL.DET_ROLES
    rec = KL.start_record(p.ledger, role, job, "c0ffee", "NVIDIA H100 80GB HBM3", KL.cap_hours(KL.UNIT_OF[role]),
                          p.manifest, {"torch": "2.14.0+cu130"}, pip, run, "node1",
                          env=env if env is not None else env_of(p, role, run, rid, job, batch), project=p.root,
                          cublas=KL.CUBLAS if KL.ROLE_TABLE[role]["mode"] == "det" else None, batch=batch,
                          local_dir=str(p.local) if det else None, local_free_kb="200000000" if det else None, **kw)
    return KL.start(p.ledger, rec), rec


def write_log(run, code, steps, total, final=3.2791234567, extra=()):
    (run / "logs").mkdir(parents=True, exist_ok=True)
    lines = list(extra) + [f"step:{s}/{total} val_loss:{(final if s == total else 4.0):.5f} train_time:{s / 10:.3f}s "
                           f"step_avg:1.00ms" for s in steps]
    head = b"\n" + b"=" * 100 + b"\nRunning PyTorch fake\n"
    body = "".join(x + "\n" for x in lines).encode()
    (run / "logs" / "0f0f.txt").write_bytes((REPO / code).read_bytes() + head + body)


def write_train_outputs(rec, final=3.2791234567, steps=None):
    """What a run of the copy writes (no estimate): its Track 3 log, metrics.jsonl (eval and grad lines), summary.json,
    hparams.json, cbs_events.jsonl (the save_min rows of run 1) and cbs_summary.json."""
    run, out = Path(rec["work_dir"]), Path(rec["sweep_out"])
    B, K = rec["batch_tokens"], rec["train_steps"]
    steps = steps or S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    write_log(run, rec["code_file"], steps, K, final=final)
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(kind="eval", step=s, tokens=s * B, val_loss=final if s == K else 4.0, train_time_s=s / 10)
            for s in steps]
    rows += [dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                  first_mb_sqsum={g: 0.5 for g in ("adamw0_g0", "klsoaph1_g0")},
                  batch_sqsum={g: 0.5 for g in ("adamw0_g0", "klsoaph1_g0")},
                  update_norm={g: 0.5 for g in ("adamw0_g0", "klsoaph1_g0")}, train_loss_first_mb=3.5,
                  train_loss_batch=3.25) for s in (0, 25)]
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    events = [dict(kind="radius", step=0, when="before step 0", names=["m"], shapes=[[2, 2]], w_frob=[1.0])]
    for s in rec.get("save_steps") or []:
        path = Path(rec["save_dir"]) / f"step{s:06d}_min.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"save {s}".encode())
        events.append(dict(kind="save_min", step=s, path=str(path), bytes=path.stat().st_size,
                           sha256=S.sha256_file(path), seconds=1.0))
    (out / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (out / "summary.json").write_text(json.dumps(dict(
        finished=True, final_val_loss=final, group_names=CK.GROUP_NAMES, last_eval_step=steps[-1], batch_tokens=B,
        shard_plan=dict(consumed_tokens=K * B, discarded_tokens=385280))))
    hp = HP.hparams(rec["setting"], B)
    (out / "hparams.json").write_text(json.dumps(dict(
        setting=rec["setting"], batch_tokens=B, row=hp._asdict(), groups={}, klsoaph_config=rec["klsoaph_config"],
        table_sha256=rec["code_sha256"][KL.TABLE_FILE], cbs_sha256=rec["code_sha256"][KL.CBS_FILE],
        composite_sha256=rec["code_sha256"][KL.COMPOSITE_FILE])))
    (out / "cbs_summary.json").write_text(json.dumps(dict(finished=True, points={})))


def write_det_outputs(rec, saves=KL.PROBE_STEPS, stopped_at=250):
    """What a det run writes: its Track 3 log to 250, the observation saves on the local disk (with the link), the
    probe meta; det-copy also its sweep outputs and the copy's saves."""
    run = Path(rec["work_dir"])
    write_log(run, rec["code_file"], (0, 125, 250), rec["train_steps"])
    probe = Path(rec["probe_out"])
    probe.mkdir(parents=True, exist_ok=True)
    if not (run / "probe").is_symlink():
        (run / "probe").symlink_to(probe)
    for s in saves:
        (probe / f"s{s:06d}.pt").write_bytes(b"x")
    (probe / "probe_meta.json").write_text(json.dumps(dict(stopped_at=stopped_at, stop=250, seed=1, target_sha256="t",
                                                           backend=dict(deterministic_algorithms=True))))
    if rec.get("sweep_out"):
        out = Path(rec["sweep_out"])
        out.mkdir(parents=True, exist_ok=True)
        rows = [dict(kind="eval", step=s, tokens=s * B1, val_loss=4.0, train_time_s=1.0) for s in (0, 1, 2, 125, 250)]
        for s in rec["save_steps"]:
            path = Path(rec["save_dir"]) / f"step{s:06d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"save {s}".encode())
            rows.append(dict(kind="save", step=s, path=str(path), bytes=path.stat().st_size,
                             sha256=S.sha256_file(path), seconds=1.0))
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        hp = HP.hparams("rec19", B1)
        (out / "hparams.json").write_text(json.dumps(dict(setting="rec19", batch_tokens=B1, row=hp._asdict())))


def det_job(p, job, verdict="pass", mode="bitwise", kind=None, own="pass", gate=True, fail_role=None, **kw):
    """A det job: the four ledgers finished (fail_role's with its saves missing: failed), the comparison's output
    recorded in each, and det-copy's blind_check and check. Returns {role: run_id}."""
    out = {}
    for role in KL.DET_ROLES:
        path, rec = start_run(p, role, job, **kw)
        write_det_outputs(rec, saves=KL.PROBE_STEPS[:3] if role == fail_role else KL.PROBE_STEPS)
        KL.finish(p.ledger, rec["run_id"], torchrun_exit=1 if role == fail_role else 0)
        out[role] = rec["run_id"]
    work = Path(rec["work_dir"]).parent
    cmp_ = work / "det_compare.json"
    cmp_.write_text(json.dumps(dict(verdict=verdict, mode=mode, undetermined_kind=kind, own_vs_obs=own)))
    for rid in out.values():
        KL.record(p.ledger, rid, compare_path=str(cmp_))
    KL.record(p.ledger, out["det-copy"], blind_exit=0 if gate else 1, blind_gate_ok=gate,
              blind_expect_steps=[1, 2, 125],
              blind_probe_meta="probe_meta.json", check_exit=0)
    return out


def test_2_start_writes_the_fields_of_sec_6(project):
    for job, (role, batch) in enumerate([("dang", None), ("rec19", None)] + [("timing", b) for b in KL.TIMING_BATCHES],
                                        11):
        jid = "21" if role == "timing" else str(job)
        path, rec = start_run(project, role, jid, batch)
        got = TL.read_ledger(path)
        TL.check_required(got)
        assert KL.closed_keys(got) == []
        setting = KL.setting_of(role, batch)
        assert (got["role"], got["method"], got["todo"], got["stage"], got["role_name"], got["check"], got["mode"],
                got["setting"]) == (KL.ROLE_TABLE[role]["ledger_role"], KL.method(role, batch), "todo10", "s0", role,
                                    role, "prod", setting)
        assert got["hparams_row"] == HP.hparams(setting, got["batch_tokens"])._asdict()
        assert got["klsoaph_config"]["setting"] == setting
        assert got["sweep_config"]["batch_tokens"] == got["batch_tokens"]
        assert got["kl_soap_seed"] == (7 if role == "rec19" else 1) and got["seed"].startswith("kl_soap_seed:")
        assert got["code_sha256"] == {rel: S.sha256_file(REPO / rel) for rel in KL.CODE_FILES}
        assert len(got["code_sha256"]) == 14 and got["cublas_workspace_config"] is None
        assert "scripts/track3_gns_probe.py" in got["code_sha256"]  # the recheck's GPT (revision 2, should 8 (3))
        assert (got["env_wandb_mode"], got["sigkill_after_sigterm"], got["not_started"]) == (None, None, None)
        assert got["recorded_sha256"] == {rel: S.sha256_file(REPO / rel) for rel in KL.RECORDED_FILES}
        assert [r["index"] for r in got["reserved_shards"]] == list(range(95, 103))
        assert [r["tokens"] for r in got["reserved_shards"]] == T19.REAL_COUNTS[95:]
        assert (got["estimated_gpu_hours"], got["hard_gpu_hour_cap"], got["retry_of"], got["diagnostic"]) == (
            KL.estimated_gpu_hours(role), KL.cap_hours(KL.UNIT_OF[role]), None, False)
        assert got["wandb_group"] == "exp03-step5-klsoap-s0" and got["status"] == "running"
    dang = TL.read_ledger(project.ledger / f"{KL.run_id('dang', '11')}.json")
    assert dang["save_steps"] == list(HP.save_steps(3250)) and dang["klsoaph_config"]["save"] == "min"
    assert dang["env"]["KLSOAPH_PROBE"] == "grid" and dang["env"]["KL_SOAP_SEED"] == "1"
    for role in KL.DET_ROLES:  # det: the local disk, its free space and the link
        path, rec = start_run(project, role, "31")
        assert rec["probe_out"] == str(project.local / "exp03-todo10-s0-det_j31" / role / "probe")
        assert rec["probe_link"] == str(Path(rec["work_dir"]) / "probe") and "dangles" in rec["probe_note"]
        assert "the job itself deletes at its end" in rec["probe_note"]  # revision 2, should 7
        assert (rec["local_dir"], rec["local_free_bytes"]) == (str(project.local), 200000000 * 1024)
        assert rec["seed"] == "probe:1,kl_soap_seed:1" and rec["cublas_workspace_config"] == KL.CUBLAS
        assert rec["planned_tokens"] == 250 * B1 and rec["mode"] == "det"
    assert TL.read_ledger(project.ledger / f"{KL.run_id('det-copy', '31')}.json")["save_steps"] == [1, 2, 125]


def test_2_start_refuses_settings_that_are_not_the_roles(project):
    run, _ = run_dir(project, "dang", "11")
    rid = KL.run_id("dang", "11")
    env = env_of(project, "dang", run, rid, "11")
    for change in (dict(KLSOAPH_PROBE="off"), dict(KL_SOAP_SEED="7"), dict(SWEEP_BATCH_TOKENS="262144"),
                   dict(SWEEP_SAVE_DIR=str(project.root / "elsewhere")), dict(KLSOAPH_SAVE="both"),
                   dict(KLSOAPH_CBS_DETERMINISM="off_during_cbs")):
        with pytest.raises(TL.LedgerError):
            start_run(project, "dang", "11", env={**env, **change})
    with pytest.raises(TL.LedgerError):
        start_run(project, "dang", "11", env={k: v for k, v in env.items() if k != "KL_SOAP_SEED"})
    with pytest.raises(TL.LedgerError, match="time limit"):
        KL.start_record(project.ledger, "dang", "11", "c", "g", 4, project.manifest, {"t": 1},
                        run.parent / "pip_freeze.txt", run, "h", env=env, project=project.root)
    run, pip = run_dir(project, "det-orig1", "13")
    denv = env_of(project, "det-orig1", run, KL.run_id("det-orig1", "13"), "13")
    for change in (dict(PROBE_OUT=str(run / "probe")), dict(KL_SOAP_SEED="2"), dict(PROBE_SEED="2")):
        with pytest.raises(TL.LedgerError):
            start_run(project, "det-orig1", "13", env={**denv, **change})
    with pytest.raises(TL.LedgerError, match="LOCAL"):
        KL.start_record(project.ledger, "det-orig1", "13", "c", "g", 3, project.manifest, {"t": 1}, pip, run, "h",
                        env=denv, project=project.root, cublas=KL.CUBLAS)
    for role, cublas in (("rec19", KL.CUBLAS), ("det-orig1", None)):  # the normal mode unset, the det runs :4096:8
        run, pip = run_dir(project, role, "14")
        with pytest.raises(TL.LedgerError, match="CUBLAS_WORKSPACE_CONFIG"):
            KL.start_record(project.ledger, role, "14", "c", "g", KL.cap_hours(KL.UNIT_OF[role]), project.manifest,
                            {"t": 1}, pip, run, "h", env=env_of(project, role, run, KL.run_id(role, "14"), "14"),
                            project=project.root, cublas=cublas, local_dir=str(project.local),
                            local_free_kb="200000000")
    with pytest.raises(TL.LedgerError):  # timing's settings are its batch's
        trun = run_dir(project, "timing", "15", 262144)[0]
        start_run(project, "timing", "15", 262144,
                  env=env_of(project, "timing", trun, KL.run_id("timing", "15", 262144), "15", 131072))
    assert not list(project.ledger.glob("*.json"))


def test_2_the_later_det_roles_and_timing_runs_need_the_first_of_their_job(project):
    with pytest.raises(TL.LedgerError, match="det-orig1 of that job has a ledger"):
        start_run(project, "det-copy", "41")
    start_run(project, "det-orig1", "41")
    start_run(project, "det-copy", "41")  # det-orig1 still running: sec. 6 asks for no complete before it
    with pytest.raises(TL.LedgerError, match="starts after the run at 131072"):
        start_run(project, "timing", "42", 262144)
    start_run(project, "timing", "42", 131072)
    start_run(project, "timing", "42", 262144)


def test_2_precheck_stops_on_code_complete_and_running(project, monkeypatch):
    path, rec = start_run(project, "rec19", "21")
    with pytest.raises(TL.LedgerError, match="running ledgers"):
        KL.precheck(project.ledger, "rec19")
    write_train_outputs(rec)
    assert KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    with pytest.raises(TL.LedgerError, match="complete in job 21"):
        KL.precheck(project.ledger, "rec19")
    with pytest.raises(TL.LedgerError, match="complete in job 21"):  # a complete run is never retried
        KL.precheck(project.ledger, "rec19", retry_of="21")
    assert "second run for diagnosis" in KL.precheck(project.ledger, "rec19", retry_of="21", diagnostic=True)[-1]
    with pytest.raises(TL.LedgerError, match="--diagnostic needs --retry-of"):
        KL.precheck(project.ledger, "dang", diagnostic=True)
    assert KL.precheck(project.ledger, "dang")[-1] == "no complete, running, failed or stopped dang ledger"
    real = KL.code_files()
    monkeypatch.setattr(KL, "code_files", lambda: {**real, KL.COPY: "0" * 64})
    with pytest.raises(TL.LedgerError, match="the code differs"):
        KL.precheck(project.ledger, "dang")


def test_2_retry_only_of_the_latest_failed_or_stopped_run(project):
    path, rec = start_run(project, "dang", "31")
    write_train_outputs(rec, steps=[0, 125])  # the log ends at step 125: failed
    assert KL.finish(project.ledger, rec["run_id"], torchrun_exit=1)[1] == "failed"
    with pytest.raises(TL.LedgerError, match=r"failed or stopped ledgers in job 31 .*todo10_submit.sh retry 31"):
        KL.precheck(project.ledger, "dang")
    with pytest.raises(TL.LedgerError, match="retries the latest, job 31, not 32"):
        KL.precheck(project.ledger, "dang", retry_of="32")
    assert "retry of job 31 (dang=failed)" in KL.precheck(project.ledger, "dang", retry_of="31")[-1]
    path2, rec2 = start_run(project, "dang", "33", retry_of="31")
    assert (rec2["retry_of"], rec2["retry_of_job"]) == (rec["run_id"], "31")
    # timing: the four runs of a job are its result; one failed run makes the job a retry
    for b in KL.TIMING_BATCHES:
        path, rec = start_run(project, "timing", "51", b)
        write_train_outputs(rec, steps=[0, 50] if b == 262144 else None)
        KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    with pytest.raises(TL.LedgerError, match="failed or stopped ledgers in job 51"):
        KL.precheck(project.ledger, "timing")
    assert "retry of job 51" in KL.precheck(project.ledger, "timing", retry_of="51")[-1]


def test_2_det_runs_again_only_as_rule_3b_allows(project):
    # 1. the comparison undetermined, incomplete (det-orig2 did not end): one more det job, the retry of the latest
    det_job(project, "61", verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig2")
    with pytest.raises(TL.LedgerError, match="retry of job 61"):
        KL.precheck(project.ledger, "det")
    with pytest.raises(TL.LedgerError, match="no det ledger of job 60"):
        KL.precheck(project.ledger, "det", retry_of="60")
    assert "rule 3b" in KL.precheck(project.ledger, "det", retry_of="61")[-1]
    # 2. the second det job undetermined again: no third (only a diagnosis)
    det_job(project, "62", verdict="undetermined", mode=None, kind="incomplete", retry_of="61")
    with pytest.raises(TL.LedgerError, match="run again once already"):
        KL.precheck(project.ledger, "det", retry_of="62")
    assert "diagnosis" in KL.precheck(project.ledger, "det", retry_of="62", diagnostic=True)[-1]


@pytest.mark.parametrize("verdict, kind", [("undetermined", "value"), ("pass", None), ("fail", None)])
def test_2_det_after_value_pass_or_fail_only_a_diagnosis(project, verdict, kind):
    det_job(project, "71", verdict=verdict, mode="tolerance", kind=kind)
    for retry in (None, "71"):
        with pytest.raises(TL.LedgerError, match="rule 3b"):
            KL.precheck(project.ledger, "det", retry_of=retry)
    assert "diagnosis" in KL.precheck(project.ledger, "det", retry_of="71", diagnostic=True)[-1]


def test_2_det_without_any_comparison_counts_as_incomplete(project):
    path, rec = start_run(project, "det-orig1", "81")  # det-orig1 failed: the job stopped before any comparison
    write_det_outputs(rec, saves=(0, 1))
    assert KL.finish(project.ledger, rec["run_id"], torchrun_exit=1)[1] == "failed"
    assert KL.det_outcome([TL.read_ledger(path)]) == ("undetermined", "incomplete")
    assert "retry of job 81" in KL.precheck(project.ledger, "det", retry_of="81")[-1]


def test_2_a_det_job_marked_invalid_still_counts_for_rule_3b(project):
    """Revision 2, should 1 (todo10.md's revision of 13:4x EDT, item 4): marking det ledgers invalid never makes room
    for another det job, neither the one retry after incomplete nor a run after pass or fail."""
    ids = det_job(project, "61", verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig2")
    for rid in ids.values():
        KL.invalidate(project.ledger, rid, "marked by hand")
    with pytest.raises(TL.LedgerError, match="is the retry of job 61"):
        KL.precheck(project.ledger, "det")  # not "no det ledger yet"
    assert "counted all the same: 61" in KL.precheck(project.ledger, "det", retry_of="61")[-1]
    ids = det_job(project, "62", verdict="undetermined", mode=None, kind="incomplete", retry_of="61")
    for rid in ids.values():
        KL.invalidate(project.ledger, rid, "marked by hand")
    with pytest.raises(TL.LedgerError, match="run again once already"):
        KL.precheck(project.ledger, "det", retry_of="62")


@pytest.mark.parametrize("verdict, kind", [("pass", None), ("fail", None), ("undetermined", "value")])
def test_2_a_det_job_marked_invalid_after_a_value_still_stops_the_next(project, verdict, kind):
    ids = det_job(project, "71", verdict=verdict, mode="tolerance", kind=kind)
    for rid in ids.values():
        KL.invalidate(project.ledger, rid, "marked by hand")
    for retry in (None, "71"):
        with pytest.raises(TL.LedgerError, match="rule 3b"):
            KL.precheck(project.ledger, "det", retry_of=retry)


def test_2_finish_after_usr1_sigkill_and_not_started(project, capsys):
    """Revision 2, should 5 (SIGKILL 120 s after the SIGTERM of USR1, recorded) and minor 3 (USR1 between the ledger's
    start and torchrun: the run not started, stopped)."""
    path, rec = start_run(project, "rec19", "131")
    for kw in (dict(sigkill=True), dict(not_started=True)):
        with pytest.raises(TL.LedgerError, match="only with --stopped-cap"):
            KL.finish(project.ledger, rec["run_id"], torchrun_exit=0, **kw)
    write_train_outputs(rec, steps=[0, 125])
    assert KL.finish(project.ledger, rec["run_id"], torchrun_exit=1, stopped_cap=True, sigkill=True)[1] == "stopped"
    got = TL.read_ledger(path)
    assert (got["sigkill_after_sigterm"], got["not_started"], got["stopped_cap"]) == (True, False, True)
    path, rec = start_run(project, "dang", "132")
    write_train_outputs(rec)
    KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    assert TL.read_ledger(path)["sigkill_after_sigterm"] is None  # no USR1: nothing to say
    path, rec = start_run(project, "det-orig1", "133")  # nothing ran: no log, no save
    assert KL.main(["finish", "--run-id", rec["run_id"], "--ledger-dir", str(project.ledger), "--stopped-cap",
                    "--not-started"]) == 0
    capsys.readouterr()
    got = TL.read_ledger(path)
    assert (got["status"], got["status_detail"], got["status_note"], got["not_started"], got["consumed_tokens"]) == (
        "stopped", "not_started", KL.NOT_STARTED, True, None)
    assert KL.det_outcome([got]) == ("undetermined", "incomplete")
    path, rec = start_run(project, "recheck", "134")
    with pytest.raises(TL.LedgerError, match="not the recheck"):
        KL.finish(project.ledger, rec["run_id"], recheck_exit=2, stopped_cap=True, not_started=True)
    KL.finish(project.ledger, rec["run_id"], recheck_exit=143, stopped_cap=True, sigkill=True)
    assert TL.read_ledger(path)["sigkill_after_sigterm"] is True


def test_2_the_local_disk_and_the_closed_members(project):
    """Revision 2, should 7: the det job's own directory on $LOCAL, its size before deletion and whether it was
    deleted, in each role's ledger once; must 2: closed_members hold names and SHA-256, never a size."""
    ids = det_job(project, "141")
    for bad in (dict(local_bytes_before_delete=-1), dict(local_bytes_before_delete=True), dict(local_deleted="yes")):
        with pytest.raises(TL.LedgerError, match="local_"):
            KL.record(project.ledger, ids["det-orig1"], **bad)
    for rid in ids.values():
        assert KL.main(["record", "--run-id", rid, "--ledger-dir", str(project.ledger), "--local-bytes", "123456",
                        "--local-deleted", "yes"]) == 0
        got = TL.read_ledger(project.ledger / f"{rid}.json")
        assert (got["local_bytes_before_delete"], got["local_deleted"]) == (123456, True)
    with pytest.raises(TL.LedgerError, match="written already"):
        KL.record(project.ledger, ids["det-copy"], local_deleted=False)
    path, rec = start_run(project, "dang", "142")
    write_train_outputs(rec)
    KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    with pytest.raises(TL.LedgerError, match="only a det run"):
        KL.record(project.ledger, rec["run_id"], local_deleted=True)
    KL.close(project.ledger, rec["run_id"])
    members = TL.read_ledger(path)["closed_members"]
    assert members and all(set(m) == {"name", "sha256"} for m in members)


def test_2_recheck_precheck_needs_the_parents_conditions(project):
    with pytest.raises(TL.LedgerError, match="no det-copy ledger"):
        KL.precheck(project.ledger, "recheck")
    ids = det_job(project, "91")
    assert KL.precheck(project.ledger, "recheck")[-1].startswith(f"parent {ids['det-copy']}")
    for field, value, message in (("compare_verdict", "fail", "compare_verdict 'fail'"),
                                  ("own_vs_obs", "fail", "own_vs_obs 'fail'"),
                                  ("blind_gate_ok", False, "blind_gate_ok False"),
                                  ("blind_expect_steps", [1, 125], "blind_expect_steps"),
                                  ("status", "failed", "status")):
        p = project.ledger / f"{ids['det-copy']}.json"
        saved = p.read_text()
        rec = json.loads(saved)
        rec[field] = value
        p.write_text(json.dumps(rec))
        with pytest.raises(TL.LedgerError, match=message):
            KL.precheck(project.ledger, "recheck")
        p.write_text(saved)
    assert "--no-parent" in KL.precheck(project.ledger, "recheck", parent=False)[-1]


def test_2_recheck_ledger_written_and_stopped_when_its_precheck_fails(project):
    path, rec = start_run(project, "recheck", "101")
    assert rec["precheck_ok"] is False and "no det-copy ledger" in rec["precheck_lines"][0]
    TL.check_required(TL.read_ledger(path))
    assert KL.finish(project.ledger, rec["run_id"], recheck_exit=2)[1] == "stopped"
    assert TL.read_ledger(path)["status_note"].startswith("precheck:")


def test_2_finish_record_close_notes_and_invalidate(project):
    path, rec = start_run(project, "dang", "111")
    with pytest.raises(TL.LedgerError, match="still running"):
        KL.record(project.ledger, rec["run_id"], check_exit=0)
    with pytest.raises(TL.LedgerError, match="finish --run-id .* --stopped"):
        KL.invalidate(project.ledger, rec["run_id"], "x")
    write_train_outputs(rec, final=3.2777777777)
    (Path(rec["sweep_out"]) / "cbs_probe.jsonl").write_text(json.dumps(dict(estimates=dict(N=1.5))) + "\n")
    assert KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    got = TL.read_ledger(path)
    assert (got["final_val_loss_full"], got["final_val_loss"], got["consumed_tokens"], got["hparams_match"]) == (
        3.2777777777, 3.27778, 3250 * B1, True)
    KL.record(project.ledger, rec["run_id"], check_exit=0, blind_exit=1, tree_clean_at_end=True)
    with pytest.raises(TL.LedgerError, match="written already"):
        KL.record(project.ledger, rec["run_id"], check_exit=1)
    for bad in (dict(compare_path="/nowhere.json"),):
        with pytest.raises(TL.LedgerError):
            KL.record(project.ledger, rec["run_id"], **bad)
    got = KL.close(project.ledger, rec["run_id"])
    with tarfile.open(got["closed_path"]) as tar:
        assert sorted(tar.getnames()) == ["sweep/cbs_events.jsonl", "sweep/cbs_probe.jsonl", "sweep/cbs_summary.json",
                                          "sweep/metrics.jsonl"]
    assert got["closed_sha256"] == S.sha256_file(got["closed_path"])
    assert (Path(rec["sweep_out"]) / "metrics.jsonl").exists()  # the files are kept
    with pytest.raises(TL.LedgerError, match="closed already"):
        KL.close(project.ledger, rec["run_id"])
    assert KL.add_note(project.ledger, rec["run_id"], "tree dirty") == "tree dirty"
    KL.invalidate(project.ledger, rec["run_id"], "det failed")
    got = TL.read_ledger(path)
    assert (got["invalid"], got["status"]) == (True, "complete") and project.tags == [rec["run_id"]]
    assert KL.latest(project.ledger, "dang") is None
    # a run stopped by hand (scancel), closed before invalidate; the det runs' consumed tokens are 250 x B
    path, rec = start_run(project, "rec19", "112")
    assert KL.finish(project.ledger, rec["run_id"], by_hand=True)[1] == "stopped"
    assert TL.read_ledger(path)["status_note"].startswith(KL.BY_HAND)
    ids = det_job(project, "113")
    got = TL.read_ledger(project.ledger / f"{ids['det-copy']}.json")
    assert (got["consumed_tokens"], got["probe_stopped_at"], got["compare_verdict"], got["own_vs_obs"]) == (
        250 * B1, 250, "pass", "pass")


def test_2_closed_keys_are_never_written_and_name_no_other_field(project):
    path, rec = start_run(project, "rec19", "121")
    bad = dict(TL.read_ledger(path), status="complete", reason="x")
    with pytest.raises(TL.LedgerError, match="closed fields"):
        KL.write(path, bad)
    assert KL.closed_keys(dict(a=[dict(note=1)], hparams=dict(row=dict(c=2)))) == ["a[0].note", "hparams.row.c"]
    # the names of every field a ledger, a result, the recheck's summary or the comparison's output can hold
    names = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                names.add(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    ids = det_job(project, "122")
    for p in project.ledger.glob("*.json"):
        walk(json.loads(p.read_text()))
    path, rec = start_run(project, "recheck", "123")
    walk(rec)
    for setting in ("dang", "dang_interp", "rec19"):  # the real hparams.json, whose fields the ledger copies (hparams)
        walk(T19.copy_hparams_json(project.root / f"hp_{setting}", setting, B1 // 2 if setting == "dang_interp"
                                   else B1))
    names |= set(KL.RESULT_FIELDS) | set(KL.RECHECK_SUMMARY) | set(DC_OUTPUT_KEYS) | set(RECHECK_KEYS)
    assert names & set(KL.CLOSED_KEYS) == set(), names & set(KL.CLOSED_KEYS)
    assert ids


LEAVES = {"num", "sig", "num_I", "sig_I", "num_E", "sig_E", "ip_g", "ip_pg", "ratio", "class3", "excused"}


def test_2_the_closed_leaves_are_closed_keys_and_in_the_closed_rows(real):
    """Revision 2, minor 6: the leaves of the closed rows (and of the recheck's closed comparison) are closed keys too;
    the test above checks that no other field has one of their names."""
    assert LEAVES <= set(KL.CLOSED_KEYS)
    names = set()

    def walk(x):
        if isinstance(x, dict):
            names.update(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for kind in ("cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite"):
        walk(rows_of(real.out / f"{kind}.jsonl"))
    assert LEAVES - {"class3", "excused"} <= names
    source = (REPO / "scripts" / "track3_klsoap_recheck.py").read_text()  # the closed comparison's two keys
    assert '"class3"' in source and "excused=sorted(excused)" in source


def test_2_ledger_cli(project, capsys):
    assert KL.main(["run-id", "--role", "timing", "--job-id", "5", "--batch", "262144"]) == 0
    assert capsys.readouterr().out.strip() == "exp03-step5-klsoap-s0_timing_B262144_K100_j5"
    assert KL.main(["save-steps", "--role", "dang"]) == 0
    assert capsys.readouterr().out.strip() == "407,813,1219,1625,2032,2438,2844,3250"
    assert KL.main(["save-steps", "--role", "det-copy"]) == 0 and capsys.readouterr().out.strip() == "1,2,125"
    assert KL.main(["latest", "--role", "dang", "--ledger-dir", str(project.ledger)]) == 2


# ----------------------------------------------------------------------------- 3. cap-h (sec. 6)

def test_3_cap_h_is_the_table_of_sec_6(capsys):
    assert {u: KL.cap_hours(u) for u in KL.UNITS} == dict(dang=5, rec19=4, det=3, recheck=1, timing=3)
    assert 2 * sum(KL.cap_hours(u) for u in KL.UNITS) == 32 and KL.STAGE_LIMIT_SU == 40
    formula = {u: math.ceil((1.3 * t + 900) / 3600) for u, t in KL.T_SECONDS.items()}
    assert formula == dict(dang=5, rec19=4, det=3, recheck=1, timing=3)
    assert KL.T_SECONDS == dict(dang=193 * 60, rec19=143 * 60, det=110 * 60, recheck=20 * 60, timing=82 * 60)
    for unit, h in (("dang", 5), ("timing", 3)):
        assert KL.main(["cap-h", "--unit", unit]) == 0 and capsys.readouterr().out.strip() == str(h)
    assert KL.estimated_gpu_hours("det-copy") == round(110 / 60 / 4, 3)
    with pytest.raises(TL.LedgerError):
        KL.cap_hours("det-orig1")


# ----------------------------------------------------------------------------- a CPU run of the copy (real rows)

def train_copy(run, kcfg, K=K_CPU, save_at=(), snap_at=()):
    """K updates of Tiny72 by the copy's training section (test_sweep19's parts), on the small shards through the
    copy's loader, so that the recheck can read the same batches, with the real Recorder and Hooks; the saves of save_at
    (D11's call) and, at the steps of snap_at, track3_probe's snapshot of the optimizers where track3_probe takes it
    (after the hooks' before_opt_step, before the first optimizer's step). The current directory holds the shards."""
    torch.manual_seed(0)
    model = T19.Tiny72()
    optimizers = T19.build(T19.COPY, model, T19.row_of("rec19", B1))
    plan = S.shard_plan(C.TRAIN_PATTERN, T19.B_TINY, K)
    res = C.reserved(plan, seqs=T19.PROBE_SEQS, seq_len=T19.SEQ_LEN, expected_blocks=T19.SMALL_BLOCKS)
    save_dir = run / "ckpt"
    cfg = S.Config(T19.B_TINY, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(run / "sweep"),
                   tuple(save_at), str(save_dir) if save_at else None)
    eval_steps = S.eval_steps(T19.B_TINY, K, T19.I)
    lines = []
    rec = S.Recorder(cfg, optimizers, T19.B_TINY, K, plan, eval_steps, list(range(K)), T19.print_to(lines))
    hooks = C.Hooks(kcfg, model, optimizers, T19.B_TINY, K, eval_steps, set(save_at), plan, res, out=cfg.out,
                    save_dir=str(save_dir) if save_at else None, print0=T19.print_to(lines),
                    load_shard=T19.load_shard_of_copy(), seq_len=T19.SEQ_LEN, probe_seqs=T19.PROBE_SEQS,
                    probe_mb_seq=T19.PROBE_MB, train_mb_seq=T19.MB_SEQ)
    snaps = {}

    class Snap:
        def __getattr__(self, name):
            return getattr(hooks, name)

        def before_opt_step(self, step):
            hooks.before_opt_step(step)
            if step in snap_at:
                snaps[step] = dict(s=step, optimizers=track3_probe.snapshot(optimizers))

    ns = dict(model=model, optimizers=optimizers, mbs=T19.MB_SEQ, dist=T19.FAKE_DIST, rec=rec, hooks=Snap(),
              train_loader=T19.loader_of_copy()(C.TRAIN_PATTERN, T19.B_TINY, seq_len=T19.SEQ_LEN),
              set_hparams=T19.set_hparams_of(T19.COPY, optimizers, K), record_steps=set(range(K)))
    code = compile(T19.between(T19.COPY, T19.TRAIN_START, T19.TRAIN_END), str(T19.COPY), "exec")
    for step in range(K):
        if step in save_at:
            hooks.save(step, rec)
        ns["step"] = step
        exec(code, ns)
    rec.finish()
    hooks.finish()
    return SimpleNamespace(model=model, optimizers=optimizers, plan=plan, res=res, out=Path(cfg.out),
                           save_dir=save_dir, snaps=snaps, lines=lines, hooks=hooks, kcfg=kcfg)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """One CPU run of the copy with the probe, the microbatch record, u_norm and the composites at s = 1, 2 and 3, the
    whole state and the smallest set saved there (det-copy's form at a small scale)."""
    tmp = tmp_path_factory.mktemp("real")
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        T19.write_small_shards(tmp)
        kcfg = C.Config("rec19", "steps", "steps", STEPS_CPU, "keep", "both")
        run = train_copy(tmp / "run", kcfg, save_at=STEPS_CPU, snap_at=STEPS_CPU)
    finally:
        os.chdir(cwd)
    C.UNORM.armed, C.UNORM._got = False, []
    return run


def rows_of(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_rows(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def copy_out(real, dest):
    shutil.copytree(real.out, dest)
    for name in ("metrics_open.jsonl", "cbs_events_open.jsonl", "cbs_summary_open.json"):
        (dest / name).unlink(missing_ok=True)
    return dest


def test_the_real_run_is_det_copys_form(real):
    kinds = {p.name: len(rows_of(p)) for p in real.out.glob("cbs_*.jsonl")}
    assert kinds == {"cbs_probe.jsonl": 3, "cbs_train.jsonl": 3, "cbs_unorm.jsonl": 3, "cbs_composite.jsonl": 6,
                     "cbs_events.jsonl": kinds["cbs_events.jsonl"]}
    assert all(r["status"] == "ok" for name in ("cbs_probe", "cbs_train", "cbs_unorm")
               for r in rows_of(real.out / f"{name}.jsonl"))
    assert json.loads((real.out / "cbs_summary.json").read_text())["finished"] is True
    assert sorted(p.name for p in real.save_dir.iterdir()) == [f"step{s:06d}{x}.pt" for s in STEPS_CPU
                                                              for x in ("", "_min")]


# ----------------------------------------------------------------------------- 4. blind_check (sec. 5.1)

QUANTITIES = ("num", "sig", "num_I", "sig_I", "num_E", "sig_E", "v_num", "v_sig", "v_m", "v_bph", "v_k1", "ip_g",
              "ip_pg", "r_sig", "ratio", "p_norm", "u_norm", "c", "main_num", "main_sig", "main_m", "main_bph",
              "main_k1", "weight", "c_min", "c_max", "c_ratio", "c_median", "alg1_n", "alg1_m", "alg1_N", "alg1_M",
              "alg1_b", "sqsum", "update_norm", "reason", "error", "errors", "event_error")
MARKS = {q: float(f"0.{(102938475 + 7919 * 104729 * i) % 10 ** 9:09d}5") for i, q in enumerate(QUANTITIES)}


def digits(mark):
    return repr(mark)[2:11]


def test_4_the_markers_are_distinct():
    assert all(len(repr(v)) == 12 for v in MARKS.values()), MARKS
    assert all(digits(a) not in repr(b) for a in MARKS.values() for b in MARKS.values() if a != b)


def marked(real, dest, invalid=True):
    """A copy of the real run's SWEEP_OUT with every closed quantity set to its marker; with invalid, the probe point
    of s = 2 invalid and the record point of s = 3 an error, their texts holding markers, and an error in the
    summary."""
    out = copy_out(real, dest)
    M = MARKS

    def variants(v, prefix):
        for x in v.values():
            x.update(num=M[f"{prefix}num"], sig=M[f"{prefix}sig"], m=M[f"{prefix}m"])
            for k in list(x):
                if k.startswith("b_ph"):
                    x[k] = M[f"{prefix}bph"]
                elif k.startswith("k1"):
                    x[k] = M[f"{prefix}k1"]
    for kind in ("cbs_probe", "cbs_train"):
        rows = rows_of(out / f"{kind}.jsonl")
        for r in rows:
            for m in r["matrices"]:
                m.update({k: M[k] for k in ("num", "sig", "num_I", "sig_I", "num_E", "sig_E")})
            variants(r["estimates"]["variants"], "v_")
            for x in r["radial"]:
                x.update(ip_g=M["ip_g"], ip_pg=M["ip_pg"], sig=M["r_sig"], ratio=M["ratio"])
            if invalid and kind == "cbs_probe" and r["step"] == 2:
                r.update(status="invalid", reason=f"probe: ValueError: the value {M['reason']}")
        write_rows(out / f"{kind}.jsonl", rows)
    rows = rows_of(out / "cbs_unorm.jsonl")
    for r in rows:
        for m in r["matrices"]:
            m.update(p_norm=M["p_norm"], u_norm=M["u_norm"], c=M["c"])
    write_rows(out / "cbs_unorm.jsonl", rows)
    rows = rows_of(out / "cbs_composite.jsonl")
    for r in rows:
        for holder in (r["main"], *r["variants"].values()):
            variants(holder["variants"], "main_")
            holder["weights"] = [M["weight"]] * len(holder["weights"])
        r["description"].update(c_min=M["c_min"], c_max=M["c_max"], c_max_over_min=M["c_ratio"],
                                c_median_by_kind={k: M["c_median"] for k in r["description"]["c_median_by_kind"]})
        for a in r["alg1"].values():
            a.update(n=M["alg1_n"], m=M["alg1_m"], N=M["alg1_N"], M=M["alg1_M"], b_cand_seq=M["alg1_b"],
                     b_cand_tokens=M["alg1_b"])
        if invalid and r["source"] == "probe" and r["step"] == 2:
            r.update(status="invalid", reason=f"probe: ValueError: the value {M['reason']}")
    write_rows(out / "cbs_composite.jsonl", rows)
    rows = rows_of(out / "metrics.jsonl")
    for r in rows:
        if r["kind"] == "grad":
            for k in ("first_mb_sqsum", "batch_sqsum"):
                r[k] = {g: M["sqsum"] for g in r[k]}
            r["update_norm"] = {g: M["update_norm"] for g in r["update_norm"]}
    write_rows(out / "metrics.jsonl", rows)
    if invalid:
        events = rows_of(out / "cbs_events.jsonl")
        for e in events:
            if e["kind"] == "probe_step" and e["step"] == 2:
                e["status"] = "invalid"
            if e["kind"] == "train_step" and e["step"] == 3:
                e.update(status="error", error=f"OutOfMemoryError: at {M['event_error']}")
            if e["kind"] == "composite_step" and e["source"] == "probe" and e["step"] == 2:
                e["status"] = "invalid"
        write_rows(out / "cbs_events.jsonl", events)
        summary = json.loads((out / "cbs_summary.json").read_text())
        summary["errors"] = [f"composite train step 1: alg1: RuntimeError: {M['errors']}"]
        (out / "cbs_summary.json").write_text(json.dumps(summary, indent=1))
    return out


def run_blind(capsys, out, *args):
    code = BC.main([str(out), "--out", str(out.parent / f"{out.name}_blind.json"), *args])
    printed = capsys.readouterr()
    result = json.loads((out.parent / f"{out.name}_blind.json").read_text())
    return code, result, printed.out + printed.err


def open_texts(out):
    return {name: (out / name).read_text() for name in (BC.OPEN_METRICS, BC.OPEN_EVENTS_FILE, BC.OPEN_SUMMARY_FILE)
            if (out / name).exists()}


BLIND_KEYS = {"sweep_out", "expect_steps", "probe_meta", "inputs", "exit", "reasons", "gate_ok", "points", "counts",
              "planned_points", "missing_points", "expect", "shape_checks", "metrics_rows", "summary_present",
              "summary_finished", "summary_terminated", "probe_stopped_at", "probe_stop", "errors_count",
              "errors_types", "unreadable_lines", "w_frob_rel_diff_max", "gpu_memory_max", "open_files"}
BLIND_POINT = {"kind", "step", "source", "tokens", "m", "block", "status", "row", "reason_kind", "exception_type",
               "seconds", "event_seconds", "sync_seconds", "first_call", "gpu_memory_before", "gpu_memory_after",
               "w_frob_rel_diff_max", "lr_mult", "lr_at_least_floor", "shape"}
OPEN_SUMMARY_FORM = dict(T19.OPEN_SUMMARY, errors=T19.Each(r"[A-Za-z]+", int),
                         **{"terminated?": {"SIGTERM"}})


def test_4_blind_check_shows_no_closed_value(tmp_path, capsys, real):
    out = marked(real, tmp_path / "out")
    code, result, console = run_blind(capsys, out, "--expect-steps", "1,2,3")
    texts = dict(open_texts(out), json=json.dumps(result), console=console)
    assert sorted(texts) == ["cbs_events_open.jsonl", "cbs_summary_open.json", "console", "json", "metrics_open.jsonl"]
    for q, mark in MARKS.items():
        for name, text in texts.items():
            assert digits(mark) not in text, (q, name)
    assert all("no_estimate" not in text for text in texts.values())  # a composite is done, invalid or error
    assert {p["status"] for p in result["points"] if p["kind"] == "cbs_composite"} <= {"done", "invalid", "error"}
    assert code == 1 and result["gate_ok"] is False
    # the allow-lists: the output's fields, the open copies' fields (spec 12-1 revision 2 (b) and sec. 11)
    assert set(result) <= BLIND_KEYS and all(set(p) <= BLIND_POINT for p in result["points"])
    for e in rows_of(out / BC.OPEN_EVENTS_FILE):
        assert T19.misfits(e, T19.OPEN_EVENTS[e["kind"]]) == [], e
    assert T19.misfits(json.loads(texts["cbs_summary_open.json"]), OPEN_SUMMARY_FORM) == []
    assert json.loads(texts["cbs_summary_open.json"])["errors"] == {"RuntimeError": 1}
    grads = [r for r in rows_of(out / BC.OPEN_METRICS) if r["kind"] == "grad"]
    assert grads and all(not set(r) & {"first_mb_sqsum", "batch_sqsum", "update_norm"} for r in grads)
    # what is shown of the invalid and error points: the kind and the exception type only
    bad = {(p["kind"], p["step"], p["source"]): p for p in result["points"] if p["status"] in ("invalid", "error")}
    assert {k: (p["reason_kind"], p["exception_type"]) for k, p in bad.items()} == {
        ("cbs_probe", 2, None): ("probe", "ValueError"), ("cbs_composite", 2, "probe"): ("probe", "ValueError"),
        ("cbs_train", 3, None): ("OutOfMemoryError", "OutOfMemoryError")}
    assert result["errors_types"] == {"RuntimeError": 1} and result["counts"]["cbs_composite"] == {"done": 5,
                                                                                                    "invalid": 1}
    assert all(p["seconds"] is None and p["event_seconds"] is None for p in result["points"]
               if p["kind"] == "cbs_composite")


def flip_sign(out, negative):
    """The main denominator m of every composite row positive or negative, with what follows from it (note, B, K1, the
    closed status and Algorithm 1's statuses and reasons) as the hooks would write them."""
    rows = rows_of(out / "cbs_composite.jsonl")
    for r in rows:
        P_ = r["main"]["variants"]["P"]
        if negative:
            P_.update(m=-0.5, note="signal <= 0: sig - num/B = -0.5", b_ph_seq=None, b_ph_tokens=None, k1_seq=None,
                      k1_tokens=None, k1_stationary_seq=None, k1_stationary_tokens=None)
            r["status"] = "no_estimate"
            for a in r["alg1"].values():
                a.update(status="no_estimate", reasons=["m <= 0 or not finite: -0.5"], m=-0.5)
        else:
            P_.update(m=0.5, note=None, b_ph_seq=2.0, b_ph_tokens=2048.0, k1_seq=1.0, k1_tokens=1024.0,
                      k1_stationary_seq=1.0, k1_stationary_tokens=1024.0)
            r["status"] = "ok"
            for a in r["alg1"].values():
                a.update(status="ok", reasons=[], m=0.5)
    write_rows(out / "cbs_composite.jsonl", rows)


def without_seconds(x):
    if isinstance(x, dict):
        return {k: without_seconds(v) for k, v in x.items() if k not in ("seconds", "event_seconds", "sync_seconds")}
    if isinstance(x, list):
        return [without_seconds(v) for v in x]
    return x


def test_4_the_sign_of_the_denominator_never_shows(tmp_path, capsys, real):
    got = {}
    for name, negative in (("plus", False), ("minus", True)):
        out = copy_out(real, tmp_path / name / "out")
        flip_sign(out, negative)
        code, result, console = run_blind(capsys, out, "--expect-steps", "1,2,3")
        assert code == 0 and result["gate_ok"] is True, result["reasons"]
        text = json.dumps(without_seconds(result), sort_keys=True).replace(str(tmp_path / name), "X")
        got[name] = (text, console.replace(str(tmp_path / name), "X"),
                     {k: v for k, v in open_texts(out).items()})
    assert got["plus"] == got["minus"]


def test_4_the_seconds_shown_are_totals_only(tmp_path, capsys, real):
    """Revision 2, should 3: the probe's, the microbatch record's and u_norm's seconds as their totals (as cbs_events and
    the hooks' summary give them), never the parts of the closed rows (seconds.estimate changes by the strings made
    only when an unweighted composite's m <= 0)."""
    out = copy_out(real, tmp_path / "out")
    want, parts = {}, set()
    for kind in ("cbs_probe", "cbs_train", "cbs_unorm"):
        for r in rows_of(out / f"{kind}.jsonl"):
            sec = r["seconds"]
            if isinstance(sec, dict):
                parts |= set(sec) - {"total"}
            want[(kind, r["step"])] = sec["total"] if isinstance(sec, dict) else sec
    assert {"estimate", "collect"} <= parts  # the closed rows do hold parts
    code, result, console = run_blind(capsys, out, "--expect-steps", "1,2,3")
    assert code == 0
    for p in result["points"]:
        if p["kind"] == "cbs_composite":
            assert p["seconds"] is None
        else:
            assert isinstance(p["seconds"], float) and p["seconds"] == want[(p["kind"], p["step"])], p
    text = json.dumps(result)
    assert not any(f'"{k}":' in text for k in parts), sorted(k for k in parts if f'"{k}":' in text)


def test_4_blind_check_exit_rules(tmp_path, capsys, real, monkeypatch):
    out = copy_out(real, tmp_path / "clean")
    code, result, _ = run_blind(capsys, out, "--expect-steps", "1,2,3")
    assert (code, result["gate_ok"], result["reasons"]) == (0, True, [])
    assert result["shape_checks"] == dict(a=dict(yes=6, no=0), b=dict(yes=6, no=0), c=dict(yes=3, no=0),
                                          d=dict(yes=6, no=0))
    assert all(e["ok"] for e in result["expect"]) and result["summary_finished"] is True

    def broken(name, change, *args):
        o = copy_out(real, tmp_path / name)
        change(o)
        return run_blind(capsys, o, *args)

    def drop_unorm_row(o):
        write_rows(o / "cbs_unorm.jsonl", [r for r in rows_of(o / "cbs_unorm.jsonl") if r["step"] != 2])

    def negative_num(o):
        rows = rows_of(o / "cbs_train.jsonl")
        rows[0]["matrices"][0]["num"] = -1.0
        write_rows(o / "cbs_train.jsonl", rows)

    def no_weights(o):
        rows = rows_of(o / "cbs_composite.jsonl")
        rows[0]["main"]["weights"] = rows[0]["main"]["weights"][:5]
        write_rows(o / "cbs_composite.jsonl", rows)

    def cut_line(o):
        with open(o / "cbs_probe.jsonl", "a") as f:
            f.write('{"kind": "cbs_pro')

    def summary_error(o):
        s = json.loads((o / "cbs_summary.json").read_text())
        s["errors"] = ["print: OSError: x"]
        (o / "cbs_summary.json").write_text(json.dumps(s))

    for name, change, why in (("unorm", drop_unorm_row, "planned points without a row"),
                              ("num", negative_num, "shape checks not passed: a"),
                              ("weights", no_weights, "shape checks not passed: d"),
                              ("cut", cut_line, "unreadable lines"), ("err", summary_error, "errors in the summary"),
                              ("nosum", lambda o: (o / "cbs_summary.json").unlink(), "no summary")):
        code, result, _ = broken(name, change)
        assert code == 1 and result["gate_ok"] is False and any(why in r for r in result["reasons"]), (name, result)
    code, result, _ = broken("unorm2", drop_unorm_row, "--expect-steps", "2")
    assert [e["ok"] for e in result["expect"]] == [False]
    # another form: exit 2
    for name, change in (("ev", lambda o: write_rows(o / "cbs_events.jsonl", rows_of(o / "cbs_events.jsonl")
                                                     + [dict(kind="unorm_step", step=9, status="ok", seconds=1.0,
                                                             c=0.5)])),
                         ("sm", lambda o: (o / "cbs_summary.json").write_text(json.dumps(dict(
                             json.loads((o / "cbs_summary.json").read_text()), estimates=1.0)))),
                         # revision 2, minor 5: metrics.jsonl's rows by an allow-list of their kinds
                         ("mk", lambda o: write_rows(o / "metrics.jsonl", rows_of(o / "metrics.jsonl")
                                                     + [dict(kind="cbs", step=1, c=MARKS["c"])]))):
        code, result, _ = broken(name, change)
        assert code == 2 and result["gate_ok"] is False and not (tmp_path / name / BC.OPEN_METRICS).exists()
    # an unexpected exception: its type only
    monkeypatch.setattr(BC, "collect_points", lambda *a: (_ for _ in ()).throw(ValueError(f"x {MARKS['num']}")))
    code, result, console = broken("exc", lambda o: None)
    assert code == 2 and result["reasons"] == ["unexpected error: ValueError"] and digits(MARKS["num"]) not in console
    # nothing is replaced
    assert BC.main([str(out), "--out", str(tmp_path / "other.json")]) == 2


def test_4_a_run_stopped_by_track3_probe_passes_with_its_probe_meta_only(tmp_path, capsys, real):
    out = copy_out(real, tmp_path / "out")
    s = json.loads((out / "cbs_summary.json").read_text())
    (out / "cbs_summary.json").write_text(json.dumps(dict(s, finished=False)))  # written at exit (SystemExit(0))
    meta = tmp_path / "probe_meta.json"
    meta.write_text(json.dumps(dict(stopped_at=250, stop=250)))
    code, result, _ = run_blind(capsys, out, "--expect-steps", "1,2,3", "--probe-meta", str(meta))
    assert (code, result["gate_ok"], result["probe_stopped_at"]) == (0, True, 250)
    out2 = copy_out(real, tmp_path / "out2")
    (out2 / "cbs_summary.json").write_text(json.dumps(dict(s, finished=False)))
    code, result, _ = run_blind(capsys, out2, "--expect-steps", "1,2,3")
    assert code == 1 and "finished false" in result["reasons"][-1]
    out3 = copy_out(real, tmp_path / "out3")  # terminated by SIGTERM: never a pass
    (out3 / "cbs_summary.json").write_text(json.dumps(dict(s, finished=False, terminated="SIGTERM")))
    code, result, _ = run_blind(capsys, out3, "--expect-steps", "1,2,3", "--probe-meta", str(meta))
    assert code == 1 and result["summary_terminated"] == "SIGTERM"
    meta.write_text(json.dumps(dict(stopped_at=None, stop=250)))
    out4 = copy_out(real, tmp_path / "out4")
    (out4 / "cbs_summary.json").write_text(json.dumps(dict(s, finished=False)))
    code, result, _ = run_blind(capsys, out4, "--expect-steps", "1,2,3", "--probe-meta", str(meta))
    assert code == 1
    # revision 2, minor 1 (todo10.md's revision, item 8): stopped_at and stop both 250, not merely equal
    for stopped_at, stop in ((100, 100), (250, 300)):
        meta.write_text(json.dumps(dict(stopped_at=stopped_at, stop=stop)))
        o = copy_out(real, tmp_path / f"out_{stopped_at}_{stop}")
        (o / "cbs_summary.json").write_text(json.dumps(dict(s, finished=False)))
        code, result, _ = run_blind(capsys, o, "--expect-steps", "1,2,3", "--probe-meta", str(meta))
        assert (code, result["gate_ok"]) == (1, False), (stopped_at, stop)


# ----------------------------------------------------------------------------- 5. the W&B upload (sec. 5.4)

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


def finished_dang(project, capsys, real, job="131"):
    """A complete run 1 whose records are the marked real ones, after blind_check, the check's output and close."""
    path, rec = start_run(project, "dang", job)
    write_train_outputs(rec)
    out = Path(rec["sweep_out"])
    made = marked(real, project.root / f"marked_{job}", invalid=False)
    for name in ("cbs_probe.jsonl", "cbs_train.jsonl", "cbs_unorm.jsonl", "cbs_composite.jsonl", "cbs_events.jsonl",
                 "cbs_summary.json"):
        shutil.copy(made / name, out / name)
    rows = rows_of(out / "metrics.jsonl")
    for r in rows:
        if r["kind"] == "grad":
            r.update(first_mb_sqsum={"g": MARKS["sqsum"]}, batch_sqsum={"g": MARKS["sqsum"]},
                     update_norm={"g": MARKS["update_norm"]})
    write_rows(out / "metrics.jsonl", rows)
    KL.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    blind = Path(rec["work_dir"]) / "blind_check.json"
    code = BC.main([str(out), "--out", str(blind)])
    capsys.readouterr()
    check = Path(rec["work_dir"]) / "check.json"
    check.write_text(json.dumps(dict(verdict="pass")))
    KL.record(project.ledger, rec["run_id"], blind_exit=code, blind_path=str(blind), check_exit=0,
              check_path=str(check))
    KL.close(project.ledger, rec["run_id"])
    return path, rec


def test_5_upload_sends_no_closed_value(project, capsys, real, fake_wandb):
    path, rec = finished_dang(project, capsys, real)
    assert UP.upload(path) == 0
    (run,) = fake_wandb
    assert run.kw["id"] == run.kw["name"] == rec["run_id"] and run.kw["job_type"] == "step5_klsoap_s0"
    assert run.kw["group"] == "exp03-step5-klsoap-s0" and KL.closed_keys(run.kw["config"]) == []
    sent = json.dumps(run.kw["config"]) + json.dumps(run.logged) + json.dumps(run.summary)
    assert all(digits(m) not in sent for m in MARKS.values())
    keys = {k for _, row in run.logged for k in row}
    assert not any("sqsum" in k or "update_norm" in k for k in keys) and "train_loss_batch" in keys
    names = sorted(f.name for f in run.artifacts[0].files)
    assert names == ["0f0f.txt", "blind_check.json", "cbs_events_open.jsonl", "cbs_summary_open.json", "check.json",
                     "hparams.json", "metrics_open.jsonl", "pip_freeze.txt", "summary.json"]
    for f in run.artifacts[0].files:
        assert all(digits(m) not in f.read_text() for m in MARKS.values()), f
    got = TL.read_ledger(path)
    assert run.summary["closed_sha256"] == got["closed_sha256"] and run.summary["status"] == "complete"
    assert got["wandb_status"] == "ok" and UP.upload(path) == 2  # never sent again


def test_5_upload_refuses_closed_fields_and_files(project, capsys, real, fake_wandb):
    path, rec = finished_dang(project, capsys, real, job="141")
    out, work = Path(rec["sweep_out"]), Path(rec["work_dir"])
    for bad in (out / "metrics.jsonl", out / "cbs_events.jsonl", out / "cbs_train.jsonl", out / "cbs_summary.json",
                work / "closed.tgz", work / "closed_recheck.tgz", work / "step000001_min.pt", work / "notes.json",
                out / "metrics_open.jsonl"):
        assert UP.upload(path, attach=[str(bad)]) == 2, bad
    assert fake_wandb == []
    led = TL.read_ledger(path)
    led["hparams"]["note"] = f"x: {MARKS['reason']}"
    TL.write_ledger(path, led)
    assert UP.upload(path) == 1 and fake_wandb == []
    got = TL.read_ledger(path)
    assert got["wandb_status"] == "failed" and "hparams.note" in got["wandb_error"]


NOT_COMPARED = {"run_id", "wandb_run_name", "start_time", "start_epoch", "end_time", "elapsed_s"}


def scrub(x, root):
    """x with root written as <root>, and without run_id, the times and every SHA-256 field (revision 2, must 2)."""
    x = json.loads(json.dumps(x).replace(str(root), "<root>"))

    def go(v):
        if isinstance(v, dict):
            return {k: go(w) for k, w in v.items() if k not in NOT_COMPARED and "sha256" not in k}
        if isinstance(v, list):
            return [go(w) for w in v]
        return v
    return go(x)


def test_5_the_ledger_and_the_config_never_change_with_the_sign_of_m(tmp_path, capsys, real, fake_wandb):
    """Revision 2, must 2: two runs whose closed records differ only by the sign of the composites' main denominator m
    (and what follows from it: note, the None fields, no_estimate, Algorithm 1's reasons, so their size) give the same
    ledger, W&B config, summary and Artifact files, but for run_id, the times and the SHA-256 fields."""
    got = {}
    for name, negative in (("plus", False), ("minus", True)):
        p = new_project(tmp_path / name)
        path, rec = start_run(p, "dang", "151")
        write_train_outputs(rec)
        out, work = Path(rec["sweep_out"]), Path(rec["work_dir"])
        made = copy_out(real, tmp_path / name / "made")
        flip_sign(made, negative)
        for f in ("cbs_probe.jsonl", "cbs_train.jsonl", "cbs_unorm.jsonl", "cbs_composite.jsonl", "cbs_events.jsonl",
                  "cbs_summary.json"):
            shutil.copy(made / f, out / f)
        KL.finish(p.ledger, rec["run_id"], torchrun_exit=0)
        code = BC.main([str(out), "--out", str(work / "blind_check.json")])
        capsys.readouterr()
        (work / "check.json").write_text(json.dumps(dict(verdict="pass")))
        KL.record(p.ledger, rec["run_id"], blind_exit=code, blind_path=str(work / "blind_check.json"), check_exit=0,
                  check_path=str(work / "check.json"))
        KL.close(p.ledger, rec["run_id"])
        assert UP.upload(path) == 0
        run, root = fake_wandb[-1], tmp_path / name
        got[name] = dict(size=(out / "cbs_composite.jsonl").stat().st_size, ledger=scrub(TL.read_ledger(path), root),
                         config=scrub(run.kw["config"], root), summary=scrub(run.summary, root),
                         files=[scrub(f.read_text(), root) for f in sorted(run.artifacts[0].files)])
    assert got["plus"]["size"] != got["minus"]["size"]  # the closed record's size does change with the sign
    for key in ("ledger", "config", "summary", "files"):
        assert got["plus"][key] == got["minus"][key], key


# ----------------------------------------------------------------------------- 6. the check of sec. 7

def copy_output(tmp, setting, B, K, cooldowns=None, saves=(), mode="min", record=True, det_stop=None):
    """SWEEP_OUT of a K-step run of the copy: hparams.json and the lr lines from the copy's own optimizer and
    set_hparams code (cooldowns: one cooldown_frac for every group, a wrong schedule), the eval, grad and save lines
    (det_stop: stopped by track3_probe after that step's lr line), summary.json, cbs_events.jsonl, the Track 3 log with
    the settings line, and a ledger with the table's, the hooks' and the composite's SHA-256."""
    hp = HP.hparams(setting, B)
    out, run = tmp / "sweep", tmp
    optimizers = T19.build(T19.COPY, T19.Tiny72(layers=1), hp)
    kcfg = C.Config(setting, "off", "off", (), "keep", mode)
    T19.copy_hparams_json(out, setting, B, kcfg=kcfg, optimizers=optimizers)
    if cooldowns is not None:
        for o in optimizers:
            for g in o.param_groups:
                g["cooldown_frac"] = cooldowns
    set_hparams = T19.set_hparams_of(T19.COPY, optimizers, K)
    last = det_stop if det_stop is not None else K - 1
    rows = []
    for step in range(last + 1):
        set_hparams(step)
        rows.append(dict(kind="lr", step=step, lr=[[g["lr"] for g in o.param_groups] for o in optimizers]))
    I = S.DEFAULT_EVAL_TOKENS
    stop = det_stop if det_stop is not None else K
    evals = [s for s in sorted(set(S.eval_steps(B, K, I)) | set(saves)) if s <= stop]
    rows += [dict(kind="eval", step=s, tokens=s * B, val_loss=3.5, train_time_s=s / 10) for s in evals]
    if record:
        rows += [dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                      first_mb_sqsum={}, batch_sqsum={}, update_norm={}, train_loss_first_mb=3.5,
                      train_loss_batch=3.5) for s in S.record_steps(B, K, S.DEFAULT_RECORD_TOKENS) if s < stop]
    events = [dict(kind="radius", step=0, when="before step 0", names=[], shapes=[], w_frob=[])]
    for s in saves:
        for full in ((True, False) if mode == "both" else ((mode == "full"),)):
            path = tmp / "ckpt" / f"step{s:06d}{'' if full else '_min'}.pt"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(f"save {s} {full}".encode())
            row = dict(kind="save" if full else "save_min", step=s, path=str(path), bytes=path.stat().st_size,
                       sha256=S.sha256_file(path), seconds=1.0)
            (rows if full else events).append(row)
    write_rows(out / "metrics.jsonl", rows)
    write_rows(out / "cbs_events.jsonl", events)
    (out / "summary.json").write_text(json.dumps(dict(
        finished=det_stop is None, group_names=S.group_names(optimizers),
        config=dict(batch_tokens=B, train_steps=K, eval_tokens=I, record_tokens=S.DEFAULT_RECORD_TOKENS,
                    record=record, save_steps=list(saves)),
        shard_plan=dict(consumed_tokens=K * B))))
    (out / "cbs_summary.json").write_text(json.dumps(dict(probe_seconds_median=90.5, probe_seconds_first=200.0,
                                                          train_seconds_median=12.0)))
    line = "tuned_hparams: " + json.dumps(dict(setting=setting, batch_tokens=B, train_steps=K, **hp._asdict()),
                                          sort_keys=True)
    write_log(run, KL.COPY, evals, K, extra=[line])
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps(dict(setting=setting, work_dir=str(run), probe_stopped_at=det_stop,
                                      code_sha256={rel: S.sha256_file(REPO / rel) for rel in KL.CODE_FILES})))
    return out, ledger


@pytest.mark.parametrize("setting, B, mode, saves", [("dang", B1, "min", (20, 60)), ("rec19", B1, "min", ()),
                                                     ("dang_interp", 262144, "min", ()), ("dang", 2097152, "min", ()),
                                                     ("rec19", B1, "both", (10, 30))])
def test_6_check_passes_the_copys_own_schedule_and_settings(tmp_path, setting, B, mode, saves):
    out, ledger = copy_output(tmp_path, setting, B, 60, saves=saves, mode=mode)
    res = CK.check(out, setting, ledger)
    assert res["verdict"] == "pass", res["reasons"]
    assert res["group_names"] == CK.GROUP_NAMES and res["n_lr_lines"] == 60 and res["hparams_mismatches"] == []
    if saves:
        assert all(x["ok"] for x in res["saves_min"]) and (mode != "both" or all(x["ok"] for x in res["saves"]))


def test_6_check_catches_a_shared_cooldown_the_settings_and_the_saves(tmp_path):
    out, ledger = copy_output(tmp_path / "a", "dang", B1, 60, cooldowns=1.0)  # every group with the matrices' 1.0
    res = CK.check(out, "dang", ledger)
    assert res["verdict"] == "fail" and res["lr_mismatches"] > 0

    def changed(name, edit):
        o, led = copy_output(tmp_path / name, "dang", B1, 60, saves=(20, 60))
        edit(o, led)
        return CK.check(o, "dang", led)

    def hparams(o, **change):
        used = json.loads((o / "hparams.json").read_text())
        for key, value in change.items():
            if key == "row":
                used["row"].update(value)
            else:
                used["groups"][key].update(value)
        (o / "hparams.json").write_text(json.dumps(used))

    def log(o, led):
        path = led.parent / "logs" / "0f0f.txt"
        path.write_bytes(path.read_bytes().replace(b'"matrix_lr": 0.018', b'"matrix_lr": 0.02'))
    for name, edit, why in (
            ("row", lambda o, led: hparams(o, row=dict(shampoo_beta=0.95)), "row"),
            ("group", lambda o, led: hparams(o, klsoaph2_g0=dict(beta2=0.9)), "klsoaph2_g0 beta2"),
            ("aux", lambda o, led: hparams(o, adamw0_g1=dict(cooldown_frac=0.4)), "adamw0_g1 cooldown_frac"),
            ("log", log, "line differs from the table in ['matrix_lr']"),
            ("sha", lambda o, led: led.write_text(json.dumps(dict(json.loads(led.read_text()), code_sha256={}))),
             "composite_sha256"),
            ("save", lambda o, led: (led.parent / "ckpt" / "step000020_min.pt").write_bytes(b"other"), "save_min")):
        res = changed(name, edit)
        assert res["verdict"] == "fail" and any(why in r for r in res["reasons"]), (name, res["reasons"])


def test_6_det_copy_under_the_observation_code(tmp_path):
    out, ledger = copy_output(tmp_path / "ok", "rec19", B1, 3125, saves=(1, 2, 125), mode="both", det_stop=250)
    meta = tmp_path / "probe_meta.json"
    meta.write_text(json.dumps(dict(stopped_at=250, stop=250)))
    res = CK.check(out, "rec19", ledger, det=str(meta))
    assert res["verdict"] == "pass", res["reasons"]
    assert (res["eval_steps"], res["n_lr_lines"], res["consumed_tokens"]) == ([0, 1, 2, 125, 250], 251, 250 * B1)
    assert [x["step"] for x in res["saves"]] == [1, 2, 125] and [x["step"] for x in res["saves_min"]] == [1, 2, 125]
    rows = rows_of(out / "metrics.jsonl")
    write_rows(out / "metrics.jsonl", [r for r in rows if not (r["kind"] == "lr" and r["step"] == 250)])
    res = CK.check(out, "rec19", ledger, det=str(meta))
    assert res["verdict"] == "fail" and any("lr lines" in r for r in res["reasons"])


def test_6_an_unexpected_exception_shows_its_type_only(tmp_path, capsys, monkeypatch):
    """Revision 2, minor 7: never the message (it may hold a value), exit 1."""
    monkeypatch.setattr(CK, "check", lambda *a, **k: (_ for _ in ()).throw(ValueError(f"x {MARKS['num']}")))
    assert CK.main([str(tmp_path), "--setting", "dang", "--ledger", str(tmp_path / "ledger.json")]) == 1
    printed = capsys.readouterr()
    assert "unexpected error: ValueError" in printed.err and digits(MARKS["num"]) not in printed.out + printed.err
    assert json.loads(printed.out) == dict(verdict="fail", reasons=["unexpected error: ValueError"])


def test_6_the_seconds_of_a_step_from_the_console(tmp_path):
    B, K = 131072, 100
    out, ledger = copy_output(tmp_path, "dang", B, K, record=False)
    cfg = json.loads((out / "hparams.json").read_text())
    cfg["klsoaph_config"]["cbs_steps"] = [20, 40, 60, 80]
    (out / "hparams.json").write_text(json.dumps(cfg))
    events = rows_of(out / "cbs_events.jsonl") + [
        dict(kind="probe_step", step=20, gpu_memory_before=dict(allocated=1, max_allocated=5 * 10 ** 9),
             gpu_memory_after=dict(allocated=1, max_allocated=7 * 10 ** 9))]
    write_rows(out / "cbs_events.jsonl", events)
    cbs, evals = (20, 40, 60, 80), S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)

    def seconds(s):  # training step s: slow at a point and after it, slower still at an eval
        return 90.0 if s in cbs else 3.0 if s - 1 in cbs else 50.0 if s in evals else 1.0 + 0.01 * s
    T, lines = 0.0, [f"step:0/{K} val_loss:10.83 train_time:0.000s step_avg:nanms"]
    for s in range(K):
        T += seconds(s)
        lines.append(f"step:{s + 1}/{K} train_time:{T:.3f}s step_avg:{1000 * T / (s + 1):.2f}ms")
    console = tmp_path / "console.txt"
    console.write_text("\n".join(["klsoaph_cbs: probe step 20 m 1 block 0 ok 90.000s"] + lines) + "\n")
    res = CK.check(out, "dang", ledger, timing_console=str(console))
    assert res["verdict"] == "pass", res["reasons"]
    t = res["timing"]
    keep = [s for s in range(K) if s >= 10 and s not in cbs and s - 1 not in cbs and s not in evals]
    want = [round(seconds(s), 3) for s in keep]
    assert t["n_step_lines"] == K and t["n_step_times"] == len(keep)
    assert abs(t["step_seconds_median"] - __import__("statistics").median(want)) < 2e-3
    assert abs(t["step_seconds_p90"] - __import__("statistics").quantiles(want, n=10, method="inclusive")[-1]) < 2e-3
    assert t["steps_left_out"] == sorted(set(range(10)) | set(cbs) | {s + 1 for s in cbs} | {0})
    assert (t["probe_seconds_median"], t["probe_seconds_first"], t["train_seconds_median"],
            t["gpu_memory_max_allocated"]) == (90.5, 200.0, 12.0, 7 * 10 ** 9)


# ----------------------------------------------------------------------------- 7. run 3's comparison (sec. 8)

def obs_save(s, seed=0):
    """An observation save of track3_probe's form: AdamW (3 groups of one parameter) and four KLSOAPH (one matrix
    each) with their states (none at s = 0); the same values for every run of one seed."""
    gen = torch.Generator().manual_seed(seed)

    def t(*shape):
        return torch.randn(*shape, generator=gen)
    adam = []
    for _ in range(3):
        p = t(4)
        st = {} if s == 0 else dict(step=torch.tensor(float(s)), exp_avg=t(4), exp_avg_sq=t(4).abs())
        adam.append(dict(config=dict(lr=0.3), params=[p], shapes=[[4]], dtypes=["torch.float32"], state=[st]))
    kls = []
    for _ in range(4):
        p = t(3, 2)
        st = {} if s == 0 else dict(step=s, GG=[t(3, 3), t(2, 2)], Q=[t(3, 3), t(2, 2)], eigen_sqrt_inv=[t(3), t(2)],
                                    exp_avg=t(3, 2), exp_avg_sq=t(3, 2).abs(), shampoo_beta=0.9)
        kls.append(dict(cls="KLSOAPH", groups=[dict(config=dict(lr=0.018, beta1=0.95), params=[p], shapes=[[3, 2]],
                                                    dtypes=["torch.float32"], state=[st])]))
    return dict(s=s, optimizers=[dict(cls="AdamW", groups=adam)] + kls)


def bump(kind, rel):
    """Every item of a kind moved by rel x its largest absolute value at its first element: d = rel."""
    def change(save):
        for oi, opt in enumerate(save["optimizers"]):
            for g in opt["groups"]:
                for pi in range(len(g["params"])):
                    targets = [("p", g["params"], pi)] if kind == "parameter" else []
                    for key, v in g["state"][pi].items():
                        if DC.kind_of(opt["cls"], key) == kind:
                            if isinstance(v, list):
                                targets += [("l", v, j) for j in range(len(v))]
                            elif isinstance(v, torch.Tensor):
                                targets.append(("s", g["state"][pi], key))
                    for _, holder, k in targets:
                        x = holder[k].clone()
                        x.view(-1)[0] += rel * float(x.abs().max())
                        holder[k] = x
    return change


def make_job(tmp, changes=None, vals=None, missing=None, stopped=None, records_ok=True):
    """A det job directory of four runs: observation saves (changes {role: {s: [change]}}), logs with the val losses
    (vals {role: {step: text}}), probe_meta.json, det-copy's sweep and copy saves. Returns the job directory."""
    job = tmp / "job"
    changes, vals, missing, stopped = changes or {}, vals or {}, missing or {}, stopped or {}
    for role in DC.ROLES:
        run = job / role
        probe = run / "probe"
        probe.mkdir(parents=True)
        for s in DC.PROBE_STEPS:
            if s in missing.get(role, ()):
                continue
            save = obs_save(s)
            for change in changes.get(role, {}).get(s, ()):
                change(save)
            torch.save(save, probe / f"s{s:06d}.pt")
        (probe / "probe_meta.json").write_text(json.dumps(dict(stopped_at=stopped.get(role, 250), stop=250)))
        v = {0: "10.82500", 125: "4.50000", 250: "4.10000", **vals.get(role, {})}
        lines = [f"step:{s}/3125 val_loss:{v[s]} train_time:{s / 10:.3f}s step_avg:1.00ms" for s in (0, 125, 250)]
        code = KL.COPY if role == "det-copy" else KL.ORIG
        if role == "det-copy":
            lines.insert(0, "sweep_config: " + json.dumps(dict(config=dict(record=True, save_steps=[1, 2, 125]))))
            rows = [dict(kind="eval", step=0), dict(kind="lr", step=0), dict(kind="grad", step=0)]
            for s in (1, 2, 125):
                path = run / "ckpt" / f"step{s:06d}.pt"
                path.parent.mkdir(exist_ok=True)
                torch.save(dict(step=s, model={}, optimizers=[]), path)
                torch.save(dict(step=s, model={}, matrices=[]), run / "ckpt" / f"step{s:06d}_min.pt")
                if records_ok:
                    rows.append(dict(kind="save", step=s, path=str(path)))
            (run / "sweep").mkdir()
            write_rows(run / "sweep" / "metrics.jsonl", rows)
        (run / "logs").mkdir()
        head = b"\n" + b"=" * 100 + b"\nRunning PyTorch fake\n"
        (run / "logs" / "0f0f.txt").write_bytes((REPO / code).read_bytes() + head
                                                 + "".join(x + "\n" for x in lines).encode())
    return job


def compared(tmp, capsys=None, **kw):
    job = make_job(tmp, **kw)
    first = DC.first_stage(job)
    (job / DC.FIRST).write_text(json.dumps(first))
    return DC.final_stage(job)


DC_OUTPUT_KEYS = {"stage", "job_dir", "verdict", "mode", "undetermined_kind", "why", "own_vs_obs",
                  "own_vs_obs_steps", "compare_orig1_copy", "compare_orig1_orig2", "compare_orig1_orig3", "usable",
                  "D", "thresholds", "val_loss_units"}
DC_COMPARE_KEYS = {"path", "exit", "verdict", "differing_total", "first_difference_s", "config_s0_same",
                   "val_common_steps", "val_differing_steps", "records_ok"}
DC_WHERE_KEYS = {"optimizer", "group", "param", "key", "index", "shape", "missing", "structure"}
EVERY_S = {s: [] for s in DC.PROBE_STEPS}


def test_7_bitwise_pass_and_the_outputs_allow_list(tmp_path):
    res = compared(tmp_path)
    assert (res["verdict"], res["mode"], res["undetermined_kind"]) == ("pass", "bitwise", None)
    assert set(res) <= DC_OUTPUT_KEYS and set(json.loads((tmp_path / "job" / DC.FIRST).read_text())) <= DC_OUTPUT_KEYS
    for key in ("compare_orig1_copy", "compare_orig1_orig2", "compare_orig1_orig3"):
        assert set(res[key]) == DC_COMPARE_KEYS
    for per in res["D"].values():
        for d in per.values():
            assert set(d) == {"all", "by_kind", "where"} and set(d["by_kind"]) == set(DC.KINDS)
            assert set(d["where"]) <= DC_WHERE_KEYS
    assert res["own_vs_obs"] == "fail"  # the made-up saves are not #19's: reported, never in the verdict
    text = json.dumps(res)
    assert "max_abs_diff" not in text and "values" not in text


def test_7_the_copy_differs_while_19_repeats_itself(tmp_path):
    res = compared(tmp_path, changes={"det-copy": {10: [bump("exp_avg", 1e-6)]}})
    assert (res["verdict"], res["mode"]) == ("fail", "bitwise")


def test_7_tolerance_inside_and_outside_the_spread_of_19(tmp_path):
    spread = {s: [bump(k, 1e-3) for k in DC.KINDS if k != "klsoaph_other"] for s in DC.PROBE_STEPS if s}
    half = {s: [bump(k, 5e-4) for k in DC.KINDS if k != "klsoaph_other"] for s in DC.PROBE_STEPS if s}
    res = compared(tmp_path / "in", changes={"det-orig2": spread, "det-copy": half})
    assert (res["verdict"], res["mode"]) == ("pass", "tolerance"), res["why"]
    assert res["thresholds"]["10"]["exp_avg"] == pytest.approx(2e-3, rel=1e-3)  # float32 rounding
    over = {s: [bump(k, 3e-3) for k in DC.KINDS if k != "klsoaph_other"] for s in DC.PROBE_STEPS if s}
    res = compared(tmp_path / "out", changes={"det-orig2": spread, "det-copy": over})
    assert (res["verdict"], res["mode"]) == ("fail", "tolerance")


def test_7_s0_shapes_keys_nan_and_numbers(tmp_path):
    spread = {s: [bump("parameter", 1e-4)] for s in DC.PROBE_STEPS if s}  # the originals differ after s = 0 only

    def reshape(save):
        save["optimizers"][1]["groups"][0]["params"][0] = torch.zeros(2, 3)

    def drop_key(save):
        save["optimizers"][2]["groups"][0]["state"][0].pop("exp_avg")

    def nan(save):
        save["optimizers"][3]["groups"][0]["state"][0]["exp_avg_sq"][0, 0] = float("nan")

    def number(save):
        save["optimizers"][4]["groups"][0]["state"][0]["step"] += 1
    for name, change, s in (("s0", bump("parameter", 1e-6), 0), ("shape", reshape, 3), ("key", drop_key, 3),
                            ("nan", nan, 3), ("number", number, 3)):
        res = compared(tmp_path / name, changes={"det-orig2": spread, "det-copy": {s: [change]}})
        assert (res["verdict"], res["mode"]) == ("fail", "tolerance"), (name, res["why"])
    res = compared(tmp_path / "number2", changes={"det-orig2": spread, "det-copy": {3: [number]}})
    assert res["D"]["det-copy"]["3"]["by_kind"]["klsoaph_other"] == "inf"


def test_7_undetermined_incomplete_and_value(tmp_path):
    spread = {s: [bump("parameter", 1e-4)] for s in DC.PROBE_STEPS if s}
    copy_ = {s: [bump("exp_avg", 1e-5)] for s in DC.PROBE_STEPS if s}  # not bitwise: rule 3 decides
    for name, kw in (("orig1", dict(missing={"det-orig1": (250,)})),
                     ("orig3", dict(changes={"det-orig2": spread, "det-copy": copy_}, missing={"det-orig3": (125,)})),
                     ("stop", dict(changes={"det-orig2": spread, "det-copy": copy_}, stopped={"det-orig2": 200}))):
        res = compared(tmp_path / name, **kw)
        assert (res["verdict"], res["undetermined_kind"]) == ("undetermined", "incomplete"), (name, res["why"])

    def nan(save):
        save["optimizers"][3]["groups"][0]["state"][0]["exp_avg"][0, 0] = float("nan")
    res = compared(tmp_path / "nan", changes={"det-orig2": {**spread, 10: [nan]}, "det-copy": copy_})
    assert (res["verdict"], res["undetermined_kind"]) == ("undetermined", "value")
    res = compared(tmp_path / "ceiling", changes={"det-orig2": {**spread, 50: [bump("Q_GG_eigen_sqrt_inv", 0.06)]},
                                                  "det-copy": copy_})
    assert (res["verdict"], res["undetermined_kind"]) == ("undetermined", "value")
    assert res["thresholds"]["50"]["Q_GG_eigen_sqrt_inv"] == pytest.approx(0.12, rel=1e-3)


def test_7_a_det_copy_without_its_saves_fails_and_is_never_undetermined(tmp_path):
    """Revision 2, should 8 (2), as implemented: det-copy failed by its own exception leaves saves missing, d = infinity,
    so run 3 fails; only a job whose comparison never ran (the time limit, scancel, a node failure) is incomplete
    (test_2_det_without_any_comparison_counts_as_incomplete)."""
    res = compared(tmp_path / "bitwise", missing={"det-copy": (125, 250)})
    assert (res["verdict"], res["mode"], res["undetermined_kind"]) == ("fail", "bitwise", None)
    spread = {s: [bump("parameter", 1e-4)] for s in DC.PROBE_STEPS if s}
    res = compared(tmp_path / "tolerance", changes={"det-orig2": spread}, missing={"det-copy": (125, 250)})
    assert (res["verdict"], res["mode"], res["undetermined_kind"]) == ("fail", "tolerance", None)
    assert res["D"]["det-copy"]["250"]["all"] == "inf"


def test_7_each_kind_has_its_own_threshold(tmp_path):
    """Q of the originals differs by 0.04 (threshold 0.08, under the ceiling); the copy's parameters differ where the
    originals' do not: a fail per kind (a pass if the kinds were pooled, the rule of R5 before Q2)."""
    q = {s: [bump("Q_GG_eigen_sqrt_inv", 0.04)] for s in DC.PROBE_STEPS if s}
    res = compared(tmp_path, changes={"det-orig2": q, "det-copy": {s: [bump("parameter", 1e-6)] for s in q}})
    assert (res["verdict"], res["mode"]) == ("fail", "tolerance")
    pooled = all(res["D"]["det-copy"][str(s)]["all"] <= max(v for v in res["thresholds"][str(s)].values())
                 for s in q)
    assert pooled


def test_7_the_val_losses_in_units_of_1e5():
    first = dict(compare_orig1_copy=dict(verdict="fail", val_common_steps=[0, 125, 250], config_s0_same=True,
                                         records_ok=True))
    cmp_ = dict(verdict="fail")
    use = {r: (True, []) for r in ("det-orig1", "det-orig2", "det-orig3")}
    zero = dict(all=0.0, by_kind={k: 0.0 for k in DC.KINDS}, where=None)
    tiny = dict(all=1e-6, by_kind={k: 1e-6 for k in DC.KINDS}, where=None)
    diffs = {"det-copy": {s: zero for s in DC.PROBE_STEPS}, "det-orig2": {s: tiny for s in DC.PROBE_STEPS},
             "det-orig3": {s: zero for s in DC.PROBE_STEPS}}

    def judged(copy_v, o2_v):
        vals = {"det-orig1": {0: 1082500, 125: 450000, 250: 410000}, "det-copy": {0: 1082500, 125: 450000, 250: copy_v},
                "det-orig2": {0: 1082500, 125: 450000, 250: o2_v}, "det-orig3": {0: 1082500, 125: 450000, 250: 410000}}
        return DC.judge(first, cmp_, cmp_, use, diffs, vals)[0]
    assert DC.val_units.__doc__ and DC.VAL.match("3.28001")
    assert judged(410001, 410000) == "pass"  # 3.28000 and 3.28001: the last digit, the floor of 1
    assert judged(410002, 410000) == "fail"
    assert judged(410002, 410001) == "pass" and judged(410003, 410001) == "fail"  # 2 x 1 = 2


def test_7_relative_difference_definition():
    b = torch.tensor([0.0, 2.0, -4.0])
    assert DC.d_item(b.clone(), b) == 0.0
    assert DC.d_item(b + torch.tensor([0.0, 0.0, 0.4]), b) == pytest.approx(0.1)
    assert DC.d_item(torch.tensor([0.0, 1e-3]), torch.zeros(2)) == pytest.approx(1e-3)  # max|b| = 0: max|a - b|
    assert DC.d_item(torch.tensor([float("nan")]), torch.tensor([float("nan")])) == 0.0  # the same bits
    assert DC.d_item(torch.tensor([float("nan")]), torch.tensor([1.0])) == math.inf
    assert DC.d_item(torch.zeros(2, dtype=torch.float64), torch.zeros(2)) == math.inf
    assert DC.d_item(torch.zeros(3), torch.zeros(2)) == math.inf
    assert DC.d_item(5, 5) == 0.0 and DC.d_item(5, 6) == math.inf and DC.d_item(0.9, 0.9) == 0.0


def tiny_model_for_sorting():
    """A model whose KLSOAPH groups hold matrices of different shapes, so that KLSOAPH's sort (#19 line 275) is not the
    model's order."""
    from torch import nn

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.proj = nn.Linear(4, 8), nn.Linear(4, 4), nn.Linear(8, 8), nn.Linear(4, 4)

    class Mlp(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.fc, self.proj = nn.Linear(4, a), nn.Linear(b, 4)

    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.attn, self.mlp, self.gains = Attn(), Mlp(a, b), nn.Parameter(torch.ones(4))

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(5, 4)
            self.blocks = nn.ModuleList([Block(2, 6), Block(6, 2)])
            self.proj = nn.Linear(4, 5)
    return M()


def test_7_the_names_in_19s_optimizer_order():
    model = tiny_model_for_sorting()
    optimizers = R.build_optimizers(model, R.optimizer_parts(), HP.hparams("rec19", B1))
    name = {id(p): n for n, p in model.named_parameters()}
    built = [[[name[id(p)] for p in g["params"]] for g in o.param_groups] for o in optimizers]
    assert DC.optimizer_names(model) == built
    assert built[1][0] != sorted(built[1][0], key=lambda n: list(dict(model.named_parameters())).index(n))
    meta = DC.optimizer_names(DC.orig_model_meta())
    assert [[len(g) for g in o] for o in meta] == [[1, 1, len(meta[0][2])], [36], [12], [12], [12]]
    assert meta[0][:2] == [["embed.weight"], ["proj.weight"]]


def test_7_own_vs_obs_on_the_real_run(real):
    names = DC.optimizer_names(real.model)
    for s in STEPS_CPU:
        full = torch.load(real.save_dir / f"step{s:06d}.pt", weights_only=True)
        small = torch.load(real.save_dir / f"step{s:06d}_min.pt", weights_only=True)
        n, bad = DC.own_step(full, small, real.snaps[s], names)
        assert bad == [] and n > 100
    obs = copy.deepcopy(real.snaps[3])
    p = obs["optimizers"][3]["groups"][0]["params"][0]
    p.view(-1).view(torch.int32)[0] ^= 1  # one bit
    assert DC.own_step(full, small, obs, names)[1][0]["place"].startswith("optimizer 3 group 0 parameter 0")
    small2 = copy.deepcopy(small)
    small2["matrices"][5]["Q"][1] = small2["matrices"][5]["Q"][1].clone()
    small2["matrices"][5]["Q"][1].view(-1)[0] += 1e-7
    bad = DC.own_step(full, small2, real.snaps[3], names)[1]
    assert [b["place"] for b in bad] == [f"the smallest save's Q of {small2['matrices'][5]['name']}"]


# ----------------------------------------------------------------------------- 8. the connection (sec. 9)

RECHECK_KEYS = {"exit", "verdict", "verdict_if_compared", "stop", "stop_kind", "points", "summary",
                "recomputed_without_estimates", "parent", "inputs", "backend", "closed_recheck", "recompute_seconds",
                "max_memory_allocated_bytes", "torch", "gpu", "hostname", "total_seconds"}
RECHECK_POINT = {"classes", "class1_max", "class2_max", "unclassified", "kind", "step", "source",
                 "recomputed_has_estimates", "exact_items"}
RECHECK_ITEMS = {"batch_sha256", "batch_sqsum_class1", "batch_sqsum_bitwise", "min_full_same", "min_estimates_same"}


def real_rows(real):
    return {kind: rows_of(real.out / f"{kind}.jsonl") for kind in ("cbs_probe", "cbs_train", "cbs_unorm",
                                                                   "cbs_composite")}


def test_8a_every_path_of_the_hooks_rows_is_in_the_table(real):
    rows = real_rows(real)
    extra = []
    c = copy.deepcopy(rows["cbs_composite"][0])  # an Algorithm 1 update that raised (spec 12-1 revision 2 (c))
    c.update(status="error", alg1=None, error="alg1: RuntimeError: boom")
    extra.append(c)
    c = copy.deepcopy(rows["cbs_composite"][1])  # an invalid composite: no main
    for k in ("main", "variants", "description"):
        c.pop(k)
    c.update(status="invalid", reason="unorm: p_norm or u_norm not finite")
    extra.append(c)
    seen = set()
    for row in [r for rs in rows.values() for r in rs] + extra:
        res, hidden = R.compare_rows(row, row)
        assert res["unclassified"] == [] and all(res["classes"].values()), (row["kind"], res, hidden)
        seen |= {R.normalise(p) for p in R.flatten(row)}
    for path in ("main.weights[]", "variants.unweighted.weights[]", "radial[].sig", "seconds", "seconds.total",
                 "description.c_median_by_kind.attn.q", "error", "alg1", "matrices[].c", "first_call"):
        assert path in seen, path


def pair(real, kind="cbs_composite", i=0):
    row = real_rows(real)[kind][i]
    return copy.deepcopy(row), copy.deepcopy(row)


def test_8b_the_classes_and_the_near_zero_exception(real):
    new, old = pair(real, "cbs_train")
    new["matrices"][0]["num"] *= 1 + 5e-5
    res, _ = R.compare_rows(new, old)
    assert all(res["classes"].values()) and res["class1_max"] == pytest.approx(5e-5, rel=1e-3)
    new["matrices"][0]["num"] = old["matrices"][0]["num"] * (1 + 2e-4)
    assert R.compare_rows(new, old)[0]["classes"] == dict(exact=True, class1=False, class2=True)
    new, old = pair(real, "cbs_probe")
    v = old["estimates"]["variants"]["I"]
    scale = v["sig"] + v["num"] / old["estimates"]["B_seq"]
    new["estimates"]["variants"]["I"]["m"] = v["m"] + 5e-5 * scale
    res, _ = R.compare_rows(new, old)
    assert res["classes"]["class2"] and res["class2_max"] == pytest.approx(5e-5, rel=1e-3)
    new["estimates"]["variants"]["I"]["m"] = v["m"] + 2e-4 * scale
    assert R.compare_rows(new, old)[0]["classes"]["class2"] is False
    new, old = pair(real, "cbs_probe")
    new["radial"][3]["ip_g"] = old["radial"][3]["ip_g"] + 2e-4 * math.sqrt(old["matrices"][3]["sig_E"])
    assert R.compare_rows(new, old)[0]["classes"]["class2"] is False
    # the sign of main P's m within 1e-4 (sig + num/B) of 0 changes: what it decides is excused
    new, old = pair(real)
    P_ = old["main"]["variants"]["P"]
    scale = P_["sig"] + P_["num"] / old["main"]["B_seq"]
    P_.update(m=3e-5 * scale, note=None, b_ph_seq=1.0, k1_seq=1.0)
    old["status"] = "ok"
    for a in old["alg1"].values():
        a.update(status="ok", reasons=[])
    Q = new["main"]["variants"]["P"]
    Q.update(m=-3e-5 * scale, note="signal <= 0: sig - num/B = -1", b_ph_seq=None, k1_seq=None)
    new["status"] = "no_estimate"
    for a in new["alg1"].values():
        a.update(status="no_estimate", reasons=["m <= 0 or not finite: -1 (signal <= 0)"])
    res, hidden = R.compare_rows(new, old)
    assert all(res["classes"].values())
    assert "status" in hidden["excused"] and "main.variants.P.note" in hidden["excused"]
    assert "excused" not in res and "class3" not in res
    # the same differences away from 0 are not excused
    P_["m"], Q["m"] = 0.5 * scale, 0.5 * scale
    res, hidden = R.compare_rows(new, old)
    assert res["classes"]["exact"] is False and "status" in hidden["wrong"]
    # a null pattern, an unclassified path, an invalid status
    new, old = pair(real, "cbs_probe")
    new["estimates"]["variants"]["E"]["note"] = "signal <= 0: x"
    assert R.compare_rows(new, old)[0]["classes"]["exact"] is False
    new, old = pair(real, "cbs_unorm")
    new["foo"] = 1.0
    res, _ = R.compare_rows(new, old)
    assert res["unclassified"] == ["foo"] and R.verdict_of([dict(res, kind="cbs_unorm", exact_items={})])[0] == "fail"
    new, old = pair(real, "cbs_unorm")
    new["status"] = "invalid"
    assert R.compare_rows(new, old)[0]["classes"]["exact"] is False


def test_8c_the_open_output_holds_no_value(tmp_path, real):
    made = marked(real, tmp_path / "m", invalid=False)
    points = []
    for kind in ("cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite"):
        for new, old in zip(rows_of(made / f"{kind}.jsonl"), rows_of(real.out / f"{kind}.jsonl")):
            res, hidden = R.compare_rows(new, old)
            points.append(dict(res, kind=kind, step=old["step"], source=old.get("source"),
                               recomputed_has_estimates=True if kind in ("cbs_probe", "cbs_train") else None,
                               exact_items=dict(min_full_same=True, min_estimates_same=True)
                               if kind == "cbs_probe" else {}))
    result = R.finish_result({}, points)
    text = json.dumps(result)
    assert result["verdict"] == "fail" and set(result) <= RECHECK_KEYS
    assert all(set(p) <= RECHECK_POINT and set(p.get("exact_items", {})) <= RECHECK_ITEMS for p in result["points"])
    assert all(digits(m) not in text for m in MARKS.values())
    assert set(result["summary"]) == set(KL.RECHECK_SUMMARY) and "excused" not in text and "class3" not in text


def recheck_real(real, tmp, monkeypatch, change_small=None):
    """The recheck of the real CPU run, by recompute and compare_all (the parts of run(), without the GPU)."""
    monkeypatch.setattr(R, "SQSUM_STEP", 3)  # a record step of the CPU run, as 125 is of det-copy
    model = T19.Tiny72()
    parts = R.optimizer_parts()
    optimizers = R.build_optimizers(model, parts, HP.hparams("rec19", B1))
    closed = tmp / "closed"
    closed.mkdir()
    hooks = R.RecheckHooks(real.kcfg, model, optimizers, T19.B_TINY, K_CPU, S.eval_steps(T19.B_TINY, K_CPU, T19.I),
                           set(STEPS_CPU), real.plan, real.res, out=closed, save_dir=None,
                           print0=lambda s, console=False, log=True: None, load_shard=T19.load_shard_of_copy(),
                           seq_len=T19.SEQ_LEN, probe_seqs=T19.PROBE_SEQS, probe_mb_seq=T19.PROBE_MB,
                           train_mb_seq=T19.MB_SEQ)
    saves = {s: torch.load(real.save_dir / f"step{s:06d}.pt", weights_only=True) for s in STEPS_CPU}
    smalls = {s: torch.load(real.save_dir / f"step{s:06d}_min.pt", weights_only=True) for s in STEPS_CPU}
    if change_small:
        change_small(smalls)
    extra = R.recompute(hooks, optimizers, parts, saves, smalls, DC.optimizer_names(model), T19.load_shard_of_copy(),
                        real.plan, B=T19.B_TINY, device=torch.device("cpu"), steps=STEPS_CPU, seq_len=T19.SEQ_LEN,
                        train_mb=T19.MB_SEQ)
    hooks.finish()
    old, sha, sq = R.records(real.out, rows_of(real.out / "cbs_events.jsonl"), steps=STEPS_CPU, sqsum_step=3)
    new = R.new_rows(hooks)
    new_sha = {e["step"]: e.get("sha256") for e in hooks.kept_events if e.get("kind") == "train_batch"}
    points, hidden = R.compare_all(new, old, new_sha, sha, sq, extra, steps=STEPS_CPU)
    return SimpleNamespace(model=model, extra=extra, new=new, old=old, points=points, hidden=hidden,
                           result=R.finish_result({}, points))


def test_8e_f_the_recheck_reproduces_the_copys_records_bit_for_bit(tmp_path, real, monkeypatch):
    got = recheck_real(real, tmp_path, monkeypatch)
    assert got.result["verdict"] == "pass" and got.result["exit"] == 0, got.points
    assert got.result["summary"] == dict(exact=True, class1=True, class2=True, class1_max=0.0, class2_max=0.0,
                                         n_unclassified=0, min_full_same=True, points=15)
    for key, old in got.old.items():  # every value the same, the seconds and first_call apart
        assert {k: v for k, v in got.new[key].items() if k not in ("seconds", "first_call")} == \
            {k: v for k, v in old.items() if k not in ("seconds", "first_call")}, key
    for s in STEPS_CPU:  # (e): u_norm and c_l as spec 12-1 test 11's update's own norm
        assert got.new[("cbs_unorm", s, None)]["matrices"] == got.old[("cbs_unorm", s, None)]["matrices"]
        assert got.extra[s]["min_full"]["same"] and got.extra[s]["min_estimates"] is True
    grad3 = next(r for r in rows_of(real.out / "metrics.jsonl") if r["kind"] == "grad" and r["step"] == 3)
    assert got.extra[3]["sqsum"] == grad3["batch_sqsum"]  # the Recorder's own sums, bit for bit
    train3 = next(p for p in got.points if p["kind"] == "cbs_train" and p["step"] == 3)
    assert train3["exact_items"] == dict(batch_sha256=True, batch_sqsum_class1=True, batch_sqsum_bitwise=True)
    # (f): zero_grad between the points: no ProbeError at the second and third probe, every p.grad None at the end
    assert all(p.grad is None for p in got.model.parameters())


def test_8d_the_smallest_set_against_the_whole_state(tmp_path, real, monkeypatch):
    def change(smalls):
        x = smalls[2]["matrices"][7]["exp_avg_sq"].clone()
        x.view(-1)[0] *= 1.5
        smalls[2]["matrices"][7]["exp_avg_sq"] = x
    got = recheck_real(real, tmp_path, monkeypatch, change)
    assert got.extra[2]["min_full"]["same"] is False and got.extra[2]["min_estimates"] is False
    assert got.extra[1]["min_full"]["same"] and got.extra[3]["min_full"]["same"]
    probe2 = next(p for p in got.points if p["kind"] == "cbs_probe" and p["step"] == 2)
    assert probe2["classes"]["exact"] is False and got.result["verdict"] == "fail"
    assert got.result["summary"]["min_full_same"] is False


def test_8g_a_stop_reaches_the_ledger_and_the_verdict(project, capsys):
    ids = det_job(project, "201")
    path, rec = start_run(project, "recheck", "202")
    assert rec["precheck_ok"] is True
    # det-copy's own_vs_obs turned fail after the recheck's start: the recheck's input check stops it
    p = project.ledger / f"{ids['det-copy']}.json"
    led = json.loads(p.read_text())
    led["own_vs_obs"] = "fail"
    p.write_text(json.dumps(led))
    out = Path(rec["results_dir"])
    assert R.main(["--ledger", str(p), "--out", str(out)]) == 2
    got = json.loads((out / "recheck.json").read_text())
    assert (got["exit"], got["stop_kind"], got["verdict"]) == (2, "own_vs_obs", None)
    assert KL.finish(project.ledger, rec["run_id"], recheck_exit=2)[1] == "stopped"
    assert TL.read_ledger(path)["recheck_stop_kind"] == "own_vs_obs"
    led["own_vs_obs"] = "pass"
    p.write_text(json.dumps(led))
    v = V.verdicts(project.ledger)
    assert (v["connection"]["verdict"], v["connection"]["stop_kind"]) == ("no verdict", "own_vs_obs")
    assert v["run3"]["verdict"] == "pass" and v["uses"]["stage2"].startswith("つながりが止まった（own_vs_obs）")
    # a recomputed row without estimates: exit 2, recomputed_invalid, through the ledger
    path, rec = start_run(project, "recheck", "203", retry_of="202")
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    point = dict(classes=dict(exact=False, class1=True, class2=True), class1_max=0.0, class2_max=0.0, unclassified=[],
                 kind="cbs_probe", step=1, source=None, recomputed_has_estimates=False,
                 exact_items=dict(min_full_same=True, min_estimates_same=None))
    result = R.finish_result({}, [point])
    (res / "recheck.json").write_text(json.dumps(result))
    assert (result["exit"], result["stop_kind"]) == (2, "recomputed_invalid")
    KL.finish(project.ledger, rec["run_id"], recheck_exit=2)
    assert TL.read_ledger(path)["recheck_stop_kind"] == "recomputed_invalid"
    assert V.verdicts(project.ledger)["uses"]["stage2"].startswith("つながりが止まった（recomputed_invalid）")


def test_8_the_text_taken_from_the_copy_and_from_track3_gns_probe():
    R.check_gpt_text()  # #19's model code is in track3_gns_probe.py
    parts = R.optimizer_parts()  # the copy's optimizer functions are #19's
    assert callable(parts["klsoap_direction"]) and parts["KLSOAPH"].__name__ == "KLSOAPH"
    load = R.function_of(R.COPY, "_load_data_shard", "def distributed_data_generator")
    assert load.__name__ == "_load_data_shard"


# ----------------------------------------------------------------------------- 9. the verdicts (sec. 10)

def finished(p, role, job, final=3.2791234567, batch=None, check_exit=0, blind=None, check=None):
    path, rec = start_run(p, role, job, batch)
    write_train_outputs(rec, final=final)
    KL.finish(p.ledger, rec["run_id"], torchrun_exit=0)
    out, work = Path(rec["sweep_out"]), Path(rec["work_dir"])
    write_rows(out / "metrics_open.jsonl", [r for r in rows_of(out / "metrics.jsonl") if r["kind"] == "eval"])
    (work / "blind_check.json").write_text(json.dumps(blind or dict(exit=0, gate_ok=True, points=[], errors_types={},
                                                                    gpu_memory_max=10 ** 9)))
    (work / "check.json").write_text(json.dumps(check or dict(verdict="pass")))
    KL.record(p.ledger, rec["run_id"], check_exit=check_exit, blind_path=str(work / "blind_check.json"),
              check_path=str(work / "check.json"))
    return path, rec


def recheck_done(p, job, verdict="pass"):
    path, rec = start_run(p, "recheck", job)
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    (res / "closed_recheck.tgz").write_bytes(b"x")
    (res / "recheck.json").write_text(json.dumps(dict(
        verdict=verdict, summary=dict(exact=True, class1=verdict == "pass", class2=True, class1_max=0.0,
                                      class2_max=0.0, n_unclassified=0, min_full_same=True, points=15),
        closed_recheck=dict(path=str(res / "closed_recheck.tgz"), sha256="ab"))))
    KL.finish(p.ledger, rec["run_id"], recheck_exit=0 if verdict == "pass" else 1)
    return path


@pytest.mark.parametrize("role, value, ok", [
    ("dang", 3.2707 + 0.0056568, True), ("dang", 3.2707 + 0.0056569, False), ("dang", 3.2707 - 0.0056568, True),
    ("dang", 3.2707 - 0.0056569, False), ("rec19", 3.2780033 + 0.0043204, True), ("rec19", 3.2780033 + 0.0043205,
                                                                                  False),
    ("rec19", 3.2780033 - 0.0043204, True), ("rec19", 3.2780033 - 0.0043205, False)])
def test_9_runs_1_and_2_on_both_sides_of_the_boundary(project, role, value, ok):
    finished(project, role, "301", final=value)
    v = V.verdicts(project.ledger)
    r = v["run1" if role == "dang" else "run2"]
    assert r["verdict"] == ("pass" if ok else "fail") and r["value"] == value
    assert (r["statement"] == V.STATEMENT) == ok and (r["next"] is None) == ok
    if role == "dang":
        assert r["diff_alt"] == pytest.approx(value - 3.26964) and r["statistic_n2_12"] > r["statistic"]


def test_9_the_rule_is_decided_exactly():
    edge = float(Fraction("3.2707") + Fraction(4, 1000) * Fraction(2) ** 0.5)  # not a fraction: just above or below
    assert V.loss_rule(3.2707, V.DANG["ref"], 1)["passes"]
    assert not V.loss_rule(3.2707 + 0.006, V.DANG["ref"], 1)["passes"]
    assert V.loss_rule(edge, V.DANG["ref"], 1)["passes"] == (
        (Fraction(edge) - Fraction("3.2707")) ** 2 < Fraction(4, 1000) ** 2 * 2)


def test_9_run_1_needs_the_settings_check(project):
    finished(project, "dang", "311", final=3.2707, check_exit=1)
    r = V.verdicts(project.ledger)["run1"]
    assert r["verdict"] == "fail" and "settings" in r["why"]


TIMING_CHECK = dict(verdict="pass", timing=dict(step_seconds_median=0.6, step_seconds_p90=0.7,
                                                probe_seconds_median=90.0, probe_seconds_first=200.0,
                                                train_seconds_median=10.0, gpu_memory_max_allocated=10 ** 9))


def timing_job(p, job, blinds=None):
    """Run 4's four batches finished, each with its blind_check output (blinds {batch: output}) and check."""
    for b in KL.TIMING_BATCHES:
        finished(p, "timing", job, batch=b, blind=(blinds or {}).get(b), check=TIMING_CHECK)


def test_9_run_3_the_connection_and_the_uses(project):
    finished(project, "dang", "321", final=3.2707)
    finished(project, "rec19", "322", final=3.2780033)
    det_job(project, "323")
    recheck_done(project, "324")
    timing_job(project, "325")
    v = V.verdicts(project.ledger)
    assert [v[k]["verdict"] for k in ("run1", "run2", "run3", "connection")] == ["pass"] * 4
    assert v["uses"] == dict(run1_training_usable=True, run1_saves_usable=True, in_training_records_usable=True,
                             in_training_records_note=None, stage2="段階2の前提を満たす")
    assert v["run3"]["parts"] == dict(comparison=True, blind_check=True, check=True)
    assert (v["memory"]["mark"], v["memory"]["unread"]) == (V.NO_MARK, [])
    assert (v["connection"]["parent_job_id"], v["connection"]["run3_job_id"],
            v["connection"]["parent_is_run3_job"]) == ("323", "323", True)


@pytest.mark.parametrize("kw, verdict, stage2", [
    (dict(verdict="fail", mode="bitwise"), "fail", "段階2に進まない"),
    (dict(verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig3"), "undetermined",
     "run 3が判定できない"),
    (dict(verdict="undetermined", mode="tolerance", kind="value"), "undetermined", "run 3が判定できない"),
    (dict(gate=False), "fail", "段階2に進まない")])
def test_9_run_3_fail_undetermined_and_its_next_step(project, kw, verdict, stage2):
    finished(project, "dang", "331", final=3.2707)
    det_job(project, "332", **kw)
    v = V.verdicts(project.ledger)
    assert v["run3"]["verdict"] == verdict and v["uses"]["stage2"].startswith(stage2)
    if verdict == "undetermined":
        assert v["run3"]["next"] == V.NEXT[kw["kind"]]
    assert v["uses"]["run1_training_usable"] is False


def test_9_earlier_det_jobs_and_a_failed_connection(project):
    det_job(project, "341", verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig2")
    det_job(project, "342", retry_of="341")
    recheck_done(project, "343", verdict="fail")
    v = V.verdicts(project.ledger)
    assert v["run3"]["verdict"] == "pass" and v["run3"]["job_id"] == "342"
    assert [(e["job_id"], e["verdict"], e["undetermined_kind"]) for e in v["run3"]["earlier"]] == [
        ("341", "undetermined", "incomplete")]
    assert v["connection"]["verdict"] == "fail" and v["uses"]["stage2"].startswith("段階2に進まない")
    assert v["uses"]["run1_saves_usable"] is False


def test_9_memory_and_out_of_memory_flags(project):
    oom = dict(exit=1, gate_ok=False, points=[dict(exception_type="OutOfMemoryError")], errors_types={},
               gpu_memory_max=10 ** 9)
    finished(project, "dang", "351", final=3.2707, blind=oom)
    det_job(project, "352")
    recheck_done(project, "353")
    v = V.verdicts(project.ledger)  # no timing job yet: a mark seen is a mark all the same
    assert v["memory"]["flagged"] and v["memory"]["mark"] == V.MARK and v["memory"]["out_of_memory"] == ["dang"]
    assert v["uses"]["in_training_records_usable"] is False and v["memory"]["next"] == V.NEXT["memory"]
    over = dict(exit=0, gate_ok=True, points=[], errors_types={}, gpu_memory_max=72 * 10 ** 9 + 1)
    timing = dict(verdict="pass", timing=dict(TIMING_CHECK["timing"], gpu_memory_max_allocated=72 * 10 ** 9 + 1))
    for b in KL.TIMING_BATCHES:
        finished(project, "timing", "354", batch=b, blind=over if b == 2097152 else None, check=timing)
    v = V.verdicts(project.ledger)
    assert v["memory"]["above_72e9_bytes"] == ["timing B2097152"]
    r4 = v["run4"]
    assert [b["batch_tokens"] for b in r4["batches"]] == list(KL.TIMING_BATCHES)
    assert r4["stage2_quarter_cap"]["seconds"] == pytest.approx(13000 * 0.6 * 1.3 + 900)
    assert r4["batches"][1]["setting"] == "dang_interp"


def set_det_verdict(p, job, verdict, kind=None):
    """The comparison's verdict of a finished det job, rewritten in its four ledgers (a made-up outcome)."""
    for role in KL.DET_ROLES:
        path = p.ledger / f"{KL.run_id(role, job)}.json"
        rec = json.loads(path.read_text())
        rec.update(compare_verdict=verdict, compare_undetermined_kind=kind)
        path.write_text(json.dumps(rec, indent=2))


@pytest.mark.parametrize("verdict, kind, records", [("fail", None, False), ("undetermined", "incomplete", V.PENDING),
                                                    ("undetermined", "value", V.PENDING)])
def test_9_the_in_training_records_need_run_3_passed(project, verdict, kind, records):
    """Revision 2, must 1 (todo10.md "run 1の段階2での役割"): run 3 and the connection passed, no memory mark and run
    1's gate_ok; a run 3 that failed with a connection that passed never makes the records usable."""
    finished(project, "dang", "361", final=3.2707)
    finished(project, "rec19", "362", final=3.2780033)
    det_job(project, "363")
    recheck_done(project, "364")  # its parent passed when it ran
    timing_job(project, "365")
    assert V.verdicts(project.ledger)["uses"]["in_training_records_usable"] is True
    set_det_verdict(project, "363", verdict, kind)
    v = V.verdicts(project.ledger)
    assert (v["run3"]["verdict"], v["connection"]["verdict"], v["memory"]["mark"]) == (verdict, "pass", V.NO_MARK)
    assert v["uses"]["in_training_records_usable"] == records and v["uses"]["in_training_records_usable"] is not True


def test_9_the_memory_mark_is_unknown_until_every_output_is_read(project, tmp_path):
    """Revision 2, should 2 (todo10.md's revision, item 5): run 1's blind_check output or its gpu_memory_max, or one of
    run 4's four batches, unread or missing: the mark is unknown and the in-training records wait."""
    finished(project, "dang", "371", final=3.2707)
    finished(project, "rec19", "372", final=3.2780033)
    det_job(project, "373")
    recheck_done(project, "374")
    v = V.verdicts(project.ledger)  # no timing job
    assert (v["memory"]["mark"], v["memory"]["flagged"]) == (V.UNKNOWN, False)
    assert v["memory"]["unread"] == [f"timing B{b} (no ledger)" for b in KL.TIMING_BATCHES]
    assert v["uses"]["in_training_records_usable"] == V.PENDING and "不明" in v["uses"]["in_training_records_note"]
    assert v["memory"]["next"] == V.NEXT["memory_unknown"]
    exit2 = dict(exit=2, gate_ok=False, reasons=["metrics.jsonl is missing"])
    timing_job(project, "375", blinds={262144: exit2})
    v = V.verdicts(project.ledger)
    assert (v["memory"]["mark"], v["memory"]["unread"]) == (V.UNKNOWN, ["timing B262144"])
    dang = TL.read_ledger(project.ledger / f"{KL.run_id('dang', '371')}.json")
    for blind in (None, dict(exit=0, gate_ok=True, points=[], errors_types={}, gpu_memory_max=None)):
        path = Path(dang["blind_path"])
        if blind is None:
            path.unlink()
        else:
            path.write_text(json.dumps(blind))
        assert "dang" in V.verdicts(project.ledger)["memory"]["unread"]
    assert V.main(["--ledger-dir", str(project.ledger), "--out", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text())["uses"]["in_training_records_usable"] == V.PENDING


def test_9_an_invalid_det_job_is_listed_and_never_judged(project):
    """Revision 2, should 1: the verdict reads the det jobs marked invalid too, lists them, and never judges one."""
    ids = det_job(project, "381", verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig2")
    det_job(project, "382", retry_of="381")
    for rid in ids.values():
        KL.invalidate(project.ledger, rid, "marked by hand")
    v = V.verdicts(project.ledger)
    assert v["run3"]["job_id"] == "382" and v["run3"]["verdict"] == "pass"
    assert [(e["job_id"], e["verdict"], e["invalid"]) for e in v["run3"]["earlier"]] == [
        ("381", "undetermined", True)]
    later = det_job(project, "383", diagnostic=True, retry_of="382")  # diagnostic: never the verdict's job
    assert later and V.verdicts(project.ledger)["run3"]["job_id"] == "382"
    for role in KL.DET_ROLES:
        KL.invalidate(project.ledger, KL.run_id(role, "382"), "marked by hand")
    r3 = V.verdicts(project.ledger)["run3"]
    assert (r3["verdict"], r3["invalid"], r3["comparison_verdict"]) == ("no verdict", True, "pass")
    assert "marked invalid" in r3["why"]
    assert "detのledgerはinvalidにしない" in V.NEXT["det"] and "run 1・2（dang・rec19）" in V.NEXT["det"]


def test_9_the_second_incomplete_det_job_is_not_run_again_and_the_recheck_parent(project):
    """Revision 2, minor 2: after rule 3b's one more det job, a second incomplete says "no more"; the recheck's parent
    job is shown beside run 3's."""
    det_job(project, "391", verdict="undetermined", mode="tolerance", kind="incomplete", fail_role="det-orig2")
    v = V.verdicts(project.ledger)
    assert v["run3"]["next"] == V.NEXT["incomplete"]
    det_job(project, "392", verdict="undetermined", mode=None, kind="incomplete", retry_of="391")
    v = V.verdicts(project.ledger)
    assert v["run3"]["next"] == V.NEXT["incomplete_again"] and "さらに走らせ直さない" in v["run3"]["next"]
    set_det_verdict(project, "392", "pass")
    path = recheck_done(project, "393")
    rec = json.loads(path.read_text())
    rec["parent"]["job_id"] = "391"  # a recheck of another det job than run 3's
    path.write_text(json.dumps(rec, indent=2))
    c = V.verdicts(project.ledger)["connection"]
    assert (c["parent_job_id"], c["run3_job_id"], c["parent_is_run3_job"]) == ("391", "392", False)


def test_9_no_verdict_without_the_runs_and_the_paths_of_the_mac(project, tmp_path, capsys):
    out = tmp_path / "v.json"
    assert V.main(["--ledger-dir", str(project.ledger), "--out", str(out)]) == 1
    got = json.loads(out.read_text())
    assert [got[k]["verdict"] for k in ("run1", "run2", "run3", "connection")] == ["no verdict"] * 4
    assert got["uses"]["stage2"].startswith("判定待ち") and V.main(["--ledger-dir", str(project.ledger), "--out",
                                                                   str(out)]) == 2
    assert V.relocate("/ocean/x/runs/exp03/job_j1/dang/sweep/m.jsonl", "/mac/runs") == Path(
        "/mac/runs/job_j1/dang/sweep/m.jsonl")


def test_9_a_det_job_still_running_has_no_verdict(project):
    start_run(project, "det-orig1", "361")
    r3 = V.verdicts(project.ledger)["run3"]
    assert (r3["verdict"], r3["why"]) == ("no verdict", "a ledger of the det job is still running")


# ----------------------------------------------------------------------------- 10. the job and submit scripts (sec. 12)

SCRIPTS = ["todo10_s0_train.sbatch", "todo10_s0_det.sbatch", "todo10_s0_recheck.sbatch", "todo10_s0_timing.sbatch",
           "todo10_submit.sh"]
# df -Pk: FAKE_LOCAL_KB free for $LOCAL and FAKE_DF_KB for any other path when set, the real df otherwise
FAKE_DF = """#!/bin/sh
for a in "$@"; do last=$a; done
if [ -n "$FAKE_LOCAL_KB" ] && [ -n "$LOCAL" ] && [ "$last" = "$LOCAL" ]; then
    printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\nfake 1 1 %s 1%% /\\n' "$FAKE_LOCAL_KB"
    exit 0
fi
if [ -n "$FAKE_DF_KB" ]; then
    printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\nfake 1 1 %s 1%% /\\n' "$FAKE_DF_KB"
    exit 0
fi
exec /bin/df "$@"
"""
JOB = "4321"
# a todo10.md of more than 64 KB with the stage-0 heading near its start: grep -q stops there, and a git show piped into
# it would fail with SIGPIPE under pipefail
TODO10 = "# TODO10\n\n## 段階0：基準の再現とpilot\n\n" + "a line of the section that follows the heading\n" * 2000


class Tree:
    """$HOME/soap-cbs-klsoap as a git repository of its own (scripts/, third_party/modded_nanogpt, the five scripts and
    a todo10.md), a $PROJECT, a node-local disk and a bin/ of stand-ins (squeue, sacct, sbatch, df, nvidia-smi; python
    passes the scripts to the real one)."""

    def __init__(self, tmp, todo10=TODO10):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-klsoap", tmp / "bin", tmp / "project"
        self.local = tmp / "local"
        self.local.mkdir(parents=True)
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=ignore)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt",
                        ignore=ignore)
        (self.repo / "experiments" / "exp03_track3_baseline" / "todo").mkdir(parents=True)
        for name in SCRIPTS:
            shutil.copy(EXP / name, self.repo / "experiments" / "exp03_track3_baseline" / name)
        if todo10 is not None:
            (self.repo / "experiments" / "exp03_track3_baseline" / "todo" / "todo10.md").write_text(todo10)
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
            ("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF", "FAKE_", "SWEEP_", "PROBE_", "KLSOAPH_", "KL_SOAP_SEED",
             "CUBLAS_", "TODO10_", "DIAGNOSTIC", "LOCAL"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "calls.txt"),
                   LOCAL=str(self.local), FAKE_LOCAL_KB="200000000", FAKE_DF_KB="100000000")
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


def ledger_words(line):
    """The words of a "DRY_RUN: ledger...:" line: the command the job runs for the ledger's start."""
    return shlex.split(line.split(":", 2)[2])


def arg(words, name):
    return words[words.index(name) + 1]


@pytest.mark.parametrize("name", SCRIPTS)
def test_10_bash_syntax_the_tree_check_and_the_unset_lists(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert 'WANT=$(cd "$HOME/soap-cbs-klsoap" 2> /dev/null && pwd -P || true)' in text
    assert "TOP=$(git rev-parse --show-toplevel)" in text and "\u2014" not in text
    if name.endswith(".sbatch"):
        lines = text.splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
            assert line in lines, line
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)
        # revision 2, should 6: the unset list (WANDB_* kept)
        unset = ["for v in $(compgen -e); do",
                 '    case "$v" in',
                 "        SWEEP_* | PROBE_* | KLSOAPH_* | KL_SOAP_SEED | NVIDIA_TF32_OVERRIDE | TORCH_* | TORCHINDUCTOR_* "
                 "| TRITON_* \\",
                 '            | PYTORCH_* | PYTHONPATH) unset "$v" ;;',
                 "    esac",
                 "done"]
        i = lines.index(unset[0])
        assert lines[i:i + len(unset)] == unset and "WANDB_" not in "".join(lines[i:i + len(unset)])
        want = "unset CUBLAS_WORKSPACE_CONFIG" if name in ("todo10_s0_train.sbatch", "todo10_s0_timing.sbatch") \
            else "export CUBLAS_WORKSPACE_CONFIG=:4096:8"
        assert want in lines
        # revision 2, should 5: SIGTERM, then SIGKILL 120 s later if it still runs, and the ledger told
        target = '"$pid"' if name == "todo10_s0_recheck.sbatch" else '-P "$pid" || kill -KILL "$pid"'
        assert any(x.startswith("        ( sleep 120 > /dev/null") for x in lines)
        assert any(x.strip().endswith(target) and "KILL" in x for x in lines)
        assert '        local pid=$PID mark=$RUN/sigkill_sent' in lines and "FINISH+=(--sigkill)" in text
        if name != "todo10_s0_recheck.sbatch":
            assert '        pkill -TERM -P "$PID" || kill -TERM "$PID" 2> /dev/null || true' in lines
        assert 'kill "$KILLER" 2> /dev/null || true' in text


def test_10_submit_s0_dry_run(tree):
    sacct = ("100|exp03-todo10-s0-dang|00:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1\n"
             "101|exp03-todo9-s2-sweep-mu0-B524288-K3250|09:00:00|gres/gpu:h100-80=1")
    queue = "88 exp03-todo9-s2-sweep-mu1-B262144-K6500 RUNNING 1:00:00 5:00:00"
    res = tree.run("todo10_submit.sh", "s0", FAKE_SACCT=sacct, FAKE_QUEUE=queue)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display of the report (pytest -s)
    d = "experiments/exp03_track3_baseline"
    want = [f"DRY_RUN: sbatch --job-name=exp03-todo10-s0-dang --time=05:00:00 --export=ALL,TODO10_ROLE=dang,CAP_H=5,"
            f"RETRY_OF=,TODO10_DIAGNOSTIC= {d}/todo10_s0_train.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo10-s0-rec19 --time=04:00:00 --export=ALL,TODO10_ROLE=rec19,CAP_H=4,"
            f"RETRY_OF=,TODO10_DIAGNOSTIC= {d}/todo10_s0_train.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo10-s0-det --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF=,"
            f"TODO10_DIAGNOSTIC= {d}/todo10_s0_det.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo10-s0-timing --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF=,"
            f"TODO10_DIAGNOSTIC= {d}/todo10_s0_timing.sbatch",
            f"DRY_RUN: sbatch --job-name=exp03-todo10-s0-recheck --time=01:00:00 --dependency=afterany:<det jobid> "
            f"--export=ALL,CAP_H=1,RETRY_OF=,TODO10_DIAGNOSTIC= {d}/todo10_s0_recheck.sbatch"]
    assert dry(res.stdout, "DRY_RUN: sbatch") == want
    assert "afterok" not in res.stdout and tree.calls() == []
    assert ("cost: spent 1.00 SU (sacct, JobName exp03-todo10-s0-*) + queued caps 0.00 SU + these jobs 32 SU = "
            "33.00 SU (limit 40)") in res.stdout
    assert "HEAD's todo10.md has the stage-0 section" in res.stdout
    assert "these jobs' saves 42500000000 + stream K's queued jobs' saves 0" in res.stdout
    assert "  exp03-todo9-s2-sweep-mu1-B262144-K6500 RUNNING 5:00:00" in res.stdout
    assert "stream M's queued caps: 10.00 SU" in res.stdout
    assert "REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4" \
        in res.stdout
    assert "the parent is not checked here (--no-parent): the recheck's job checks it after det" in res.stdout


def test_10_submit_s0_submits_recheck_after_det(tree):
    res = tree.run("todo10_submit.sh", "s0", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = tree.calls()
    assert [c.split()[0] for c in calls] == [f"--job-name=exp03-todo10-s0-{u}" for u in
                                             ("dang", "rec19", "det", "timing", "recheck")]
    assert "--dependency=afterany:9003" in calls[4] and "--dependency" not in " ".join(calls[:4])
    res = tree.run("todo10_submit.sh", "s0", dry=False, stdin="no\n")
    assert res.returncode == 1 and len(tree.calls()) == 5


def test_10_submit_refuses(tree):
    res = tree.run("todo10_submit.sh", "s0", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-klsoap" in res.stderr
    spent = "1|exp03-todo10-s0-det|04:00:00|gres/gpu:h100-80=1"
    res = tree.run("todo10_submit.sh", "s0", FAKE_SACCT=spent)  # 8 SU spent + 32 = 40: allowed
    assert res.returncode == 0 and "= 40.00 SU (limit 40)" in res.stdout
    res = tree.run("todo10_submit.sh", "s0", FAKE_SACCT=spent + "\n2|exp03-todo10-s0-dang|00:01:00|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "40.03 SU is above the stage-0 limit of 40 SU" in res.stderr
    res = tree.run("todo10_submit.sh", "s0", FAKE_QUEUE="9 exp03-todo10-s0-det PENDING 0:00 3:00:00")
    assert res.returncode == 1 and "a job exp03-todo10-s0-det is in the queue" in res.stderr
    res = tree.run("todo10_submit.sh", "s0", FAKE_DF_KB="41503906")  # 42,499,999,744 bytes: not more than 42.5 GB
    assert res.returncode == 1 and "not more free space under" in res.stderr
    res = tree.run("todo10_submit.sh", "recheck", FAKE_DF_KB="1",  # a queued dang's and det's saves count
                   FAKE_QUEUE="7 exp03-todo10-s0-dang RUNNING 0:10 5:00:00\n8 exp03-todo10-s0-det PENDING 0:00 3:00:00")
    assert res.returncode == 1 and "stream K's queued jobs' saves 42500000000" in res.stdout, res.stderr
    for args in (("retry",), ("retry", "x"), ("x",), (), ("s0", "1")):
        res = tree.run("todo10_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args
    res = tree.run("todo10_submit.sh", "s0", DIAGNOSTIC="1")
    assert res.returncode == 1 and "DIAGNOSTIC=1 goes only with retry" in res.stderr


def test_10_a_todo10_over_64_kb_is_read_whole_and_one_without_the_section_stops(tmp_path):
    assert len(TODO10.encode()) > 64 * 1024
    ok = Tree(tmp_path / "ok")
    res = ok.run("todo10_submit.sh", "s0")
    assert res.returncode == 0 and "HEAD's todo10.md has the stage-0 section" in res.stdout, res.stderr
    for name, text in (("none", None), ("other", "# TODO10\n\n## 段階2：推定量の検証\n" + "x\n" * 40000)):
        t = Tree(tmp_path / name, todo10=text)
        res = t.run("todo10_submit.sh", "s0")
        assert res.returncode == 1 and "has no stage-0 section" in res.stderr, name
    t = Tree(tmp_path / "nologs")
    shutil.rmtree(t.repo / "logs")
    res = t.run("todo10_submit.sh", "s0")
    assert res.returncode == 1 and "logs/ is missing" in res.stderr


def tree_project(tree, monkeypatch):
    """The tree's $PROJECT as the ledger tests' project (shard headers, manifest), W&B tags noted."""
    data = tree.project / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T19.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(header(n))
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: [])
    return SimpleNamespace(root=tree.project, data=data, ledger=tree.ledger, tags=[], local=tree.local,
                           manifest=tree.project / "data" / "track3" / "manifest_103.json")


def test_10_submit_recheck_and_retries(tree, monkeypatch):
    res = tree.run("todo10_submit.sh", "recheck", FAKE_QUEUE="77 exp03-todo10-s0-det RUNNING 0:10 3:00:00")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo10-s0-recheck --time=01:00:00 --dependency=afterany:77 "
        "--export=ALL,CAP_H=1,RETRY_OF=,TODO10_DIAGNOSTIC= experiments/exp03_track3_baseline/todo10_s0_recheck.sbatch"]
    res = tree.run("todo10_submit.sh", "recheck")  # no det queued: its precheck runs here and finds no parent
    assert res.returncode == 1 and "no det-copy ledger" in res.stderr
    p = tree_project(tree, monkeypatch)
    path, rec = start_run(p, "dang", "55")
    write_train_outputs(rec, steps=[0, 125])
    KL.finish(p.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)
    res = tree.run("todo10_submit.sh", "retry", "55")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo10-s0-dang --time=05:00:00 --export=ALL,TODO10_ROLE=dang,CAP_H=5,"
        "RETRY_OF=55,TODO10_DIAGNOSTIC= experiments/exp03_track3_baseline/todo10_s0_train.sbatch"]
    assert "retry of job 55 (dang=stopped)" in res.stdout and "never because of its values" in res.stdout
    det_job(p, "66")
    res = tree.run("todo10_submit.sh", "retry", "66")
    assert res.returncode == 1 and "rule 3b" in res.stderr
    res = tree.run("todo10_submit.sh", "retry", "66", DIAGNOSTIC="1")
    assert res.returncode == 0, res.stderr
    assert dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo10-s0-det --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF=66,"
        "TODO10_DIAGNOSTIC=1 experiments/exp03_track3_baseline/todo10_s0_det.sbatch"]
    res = tree.run("todo10_submit.sh", "retry", "67")
    assert res.returncode == 1 and "no stage-0 ledger of job 67" in res.stderr


def test_10_train_sbatch_dry_run(tree):
    res = tree.run("todo10_s0_train.sbatch", TODO10_ROLE="dang", CAP_H="5", FAKE_LIMIT="5:00:00",
                   SWEEP_EVAL_TOKENS="1", KLSOAPH_PROBE="off", KL_SOAP_SEED="9", PROBE_SEED="9",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo10-s0-dang_j{JOB}"
    rid = KL.run_id("dang", JOB)
    (line,) = dry(res.stdout, "DRY_RUN: run dang:")
    head, env, words = env_words(line)
    assert head == f"DRY_RUN: run dang: cd {work}/dang"
    assert env == dict(KL.role_env("dang"), SWEEP_SAVE_DIR=f"{tree.project}/checkpoints/{rid}",
                       TORCHINDUCTOR_CACHE_DIR=f"{work}/dang/inductor_cache",
                       TRITON_CACHE_DIR=f"{work}/dang/triton_cache")
    assert env["KL_SOAP_SEED"] == "1" and words[-1] == f"{tree.repo}/scripts/track3_sweep19_tuned.py"
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and not work.exists()
    (ledger,) = dry(res.stdout, "DRY_RUN: ledger:")
    lw = shlex.split(ledger.split(":", 1)[1])
    assert [lw[i + 1] for i, w in enumerate(lw) if w == "--env"] == [f"{k}={v}" for k, v in env.items()]
    for prefix, part in (("DRY_RUN: check (sec. 7):", "track3_klsoap_check.py"),
                         ("DRY_RUN: blind_check (sec. 5.1):", "track3_klsoap_blind_check.py"),
                         ("DRY_RUN: close (sec. 5.2):", "close"), ("DRY_RUN: W&B (sec. 5.4):", "upload_track3_klsoap")):
        (x,) = dry(res.stdout, prefix)
        assert part in x
    res = tree.run("todo10_s0_train.sbatch", TODO10_ROLE="rec19", CAP_H="4", FAKE_LIMIT="4:00:00")
    assert res.returncode == 0, res.stderr
    env = env_words(dry(res.stdout, "DRY_RUN: run rec19:")[0])[1]
    assert "SWEEP_SAVE_STEPS" not in env and env["KL_SOAP_SEED"] == "7" and env["SWEEP_TRAIN_STEPS"] == "3125"
    for kw, err in ((dict(CAP_H="4"), "spec 12-2 sec. 6 gives 5"), (dict(FAKE_LIMIT="4:00:00"), "time limit is"),
                    (dict(TODO10_ROLE="det"), "TODO10_ROLE must be dang or rec19"),
                    (dict(HOME=str(tree.home / "x")), "not $HOME/soap-cbs-klsoap"),
                    (dict(FAKE_DF_KB="19531250"), "the 8 saves need more than 20000000000")):
        args = dict(TODO10_ROLE="dang", CAP_H="5", FAKE_LIMIT="5:00:00")
        args.update(kw)
        r = tree.run("todo10_s0_train.sbatch", **args)
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)


def test_10_det_sbatch_dry_run_and_the_local_disk(tree):
    res = tree.run("todo10_s0_det.sbatch", CAP_H="3", FAKE_LIMIT="3:00:00", KLSOAPH_PROBE="grid", KL_SOAP_SEED="3")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo10-s0-det_j{JOB}"
    local = tree.local / f"exp03-todo10-s0-det_j{JOB}"
    assert "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=:4096:8" in res.stdout
    lines = {r: dry(res.stdout, f"DRY_RUN: run {r}:")[0] for r in KL.DET_ROLES}
    assert [x.split(":")[1].strip().split()[1] for x in dry(res.stdout, "DRY_RUN: run det-")] == [
        "det-orig1", "det-copy", "det-orig2", "det-orig3"]
    for role, line in lines.items():
        env = env_words(line)[1]
        paths = dict(PROBE_OUT=f"{local}/{role}/probe", TORCHINDUCTOR_CACHE_DIR=f"{work}/{role}/inductor_cache",
                     TRITON_CACHE_DIR=f"{work}/{role}/triton_cache")
        if role == "det-copy":
            paths.update(PROBE_TARGET=f"{tree.repo}/scripts/track3_sweep19_tuned.py",
                         SWEEP_SAVE_DIR=f"{work}/det-copy/ckpt")
        else:
            paths["PROBE_TARGET"] = f"{tree.repo}/third_party/modded_nanogpt/track3_19_klsoap_h.py"
        assert env == dict(KL.role_env(role), **paths), role
        assert env_words(line)[2][-1] == f"{tree.repo}/scripts/track3_probe.py"
    (first,) = dry(res.stdout, "DRY_RUN: compare first")
    assert first.endswith(f"track3_klsoap_det_compare.py {work} --first --out {work}/det_compare_first.json")
    (final,) = dry(res.stdout, "DRY_RUN: compare (sec. 8):")
    assert f"--out {work}/det_compare.json --ledger-dir {tree.ledger} --job-id {JOB}" in final
    (blind,) = dry(res.stdout, "DRY_RUN: blind_check (sec. 5.1):")
    assert shlex.split(blind.split(":", 1)[1])[-4:] == ["--expect-steps", "1,2,125", "--probe-meta",
                                                        f"{local}/det-copy/probe/probe_meta.json"]
    (check,) = dry(res.stdout, "DRY_RUN: check (sec. 7):")
    assert "--setting rec19" in check and f"--det {local}/det-copy/probe/probe_meta.json" in check
    for kw, err in ((dict(LOCAL=""), "not a directory"), (dict(LOCAL=str(tree.tmp / "nowhere")), "not a directory"),
                    (dict(FAKE_LOCAL_KB="136718750"), "more than 140000000000 needed"),
                    (dict(FAKE_DF_KB="21972656"), "det-copy's saves need more than 22500000000"),
                    (dict(CAP_H="2", FAKE_LIMIT="2:00:00"), "spec 12-2 sec. 6 gives 3 for det")):
        r = tree.run("todo10_s0_det.sbatch", **dict(dict(CAP_H="3", FAKE_LIMIT="3:00:00"), **kw))
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)
    assert not list(tree.ledger.glob("*.json")) and not work.exists() and not local.exists()


def test_10_recheck_and_timing_sbatch_dry_runs(tree):
    res = tree.run("todo10_s0_recheck.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    (run,) = dry(res.stdout, "DRY_RUN: run recheck (if the precheck passes):")
    assert "track3_klsoap_recheck.py --ledger" in run and "precheck failed: the ledger is written" in res.stdout
    assert "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=:4096:8" in res.stdout
    res = tree.run("todo10_s0_timing.sbatch", CAP_H="3", FAKE_LIMIT="3:00:00", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo10-s0-timing_j{JOB}"
    runs = dry(res.stdout, "DRY_RUN: run B")
    assert len(runs) == 4 and "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout
    for b, line in zip(KL.TIMING_BATCHES, runs):
        head, env, words = env_words(line.replace(f" (console through tee into {work}/timing_B{b}/console.txt)", ""))
        assert head == f"DRY_RUN: run B{b}: cd {work}/timing_B{b}"
        assert env == dict(KL.role_env("timing", b), TORCHINDUCTOR_CACHE_DIR=f"{work}/timing_B{b}/inductor_cache",
                           TRITON_CACHE_DIR=f"{work}/timing_B{b}/triton_cache")
        (check,) = dry(res.stdout, f"DRY_RUN: check B{b} (sec. 7):")
        assert f"--timing {work}/timing_B{b}/console.txt" in check and f"--setting {KL.TIMING_SETTING[b]}" in check


def test_10_the_jobs_own_settings_start_every_role(tree, monkeypatch):
    """Each role's start, run as the job prints it under DRY_RUN (its --env items are the variables the job exports)."""
    p = tree_project(tree, monkeypatch)
    lines = {}
    for script, kw in (("todo10_s0_train.sbatch", dict(TODO10_ROLE="dang", CAP_H="5", FAKE_LIMIT="5:00:00")),
                       ("todo10_s0_train.sbatch", dict(TODO10_ROLE="rec19", CAP_H="4", FAKE_LIMIT="4:00:00")),
                       ("todo10_s0_det.sbatch", dict(CAP_H="3", FAKE_LIMIT="3:00:00")),
                       ("todo10_s0_timing.sbatch", dict(CAP_H="3", FAKE_LIMIT="3:00:00")),
                       ("todo10_s0_recheck.sbatch", dict(CAP_H="1", FAKE_LIMIT="1:00:00"))):
        res = tree.run(script, **kw)
        assert res.returncode == 0, res.stderr
        for line in dry(res.stdout, "DRY_RUN: ledger"):
            words = ledger_words(line)
            b = words[words.index("--batch") + 1] if "--batch" in words else None
            lines[(arg(words, "--role"), b)] = words
    assert sorted(lines) == sorted((r, None if b is None else str(b)) for r, b in ALL_RUNS)

    def start(role, b=None):
        words = lines[(role, b)]
        run = Path(arg(words, "--work-dir"))
        (run / "data").mkdir(parents=True, exist_ok=True)
        if not (run / "data" / "fineweb10B").exists():
            (run / "data" / "fineweb10B").symlink_to(p.data)
        Path(arg(words, "--pip-freeze")).write_text("torch==2.14.0\n")
        extra = {"CUBLAS_WORKSPACE_CONFIG": KL.CUBLAS} if KL.ROLE_TABLE[role]["mode"] == "det" else {}
        extra["WANDB_MODE"] = "offline"  # kept by the jobs and recorded (revision 2, should 6)
        res = subprocess.run(words, capture_output=True, text=True, env=tree.env(False, extra), cwd=tree.repo)
        assert res.returncode == 0, (role, b, res.stdout, res.stderr)
        got = TL.read_ledger(tree.ledger / f"{KL.run_id(role, JOB, None if b is None else int(b))}.json")
        assert got["env_wandb_mode"] == "offline"
        return got

    for role in ("dang", "rec19"):
        rec = start(role)
        assert rec["status"] == "running" and rec["env"] == dict(
            w.split("=", 1) for i, w in enumerate(lines[(role, None)]) if lines[(role, None)][i - 1] == "--env")
    for b in KL.TIMING_BATCHES:
        assert start("timing", str(b))["setting"] == KL.TIMING_SETTING[b]
    for role in KL.DET_ROLES:
        rec = start(role)
        assert rec["probe_out"].startswith(str(tree.local)) and rec["local_free_bytes"] == 200000000 * 1024
        write_det_outputs(rec)
        assert KL.finish(tree.ledger, rec["run_id"], torchrun_exit=0)[1] == "complete"
    cmp_ = tree.tmp / "det_compare.json"
    cmp_.write_text(json.dumps(dict(verdict="pass", mode="bitwise", undetermined_kind=None, own_vs_obs="pass")))
    for role in KL.DET_ROLES:
        KL.record(tree.ledger, KL.run_id(role, JOB), compare_path=str(cmp_))
    KL.record(tree.ledger, KL.run_id("det-copy", JOB), blind_exit=0, blind_gate_ok=True,
              blind_expect_steps=[1, 2, 125])
    rec = start("recheck")
    assert rec["precheck_ok"] is True and rec["parent"]["run_id"] == KL.run_id("det-copy", JOB)


# The det job run whole on stand-ins (revision 2, should 5-7, minor 3 and 4). torchrun leaves what track3_probe.py would
# of a role (FAKE_DET fail:<role>: exit 1 and nothing written; usr1:<role>: the log's first line and one save, then USR1
# to the job and a wait for its SIGTERM) and notes its role, its environment and the mode of the job's directory on
# $LOCAL; python answers for det_compare (FAKE_FIRST_EXIT for --first), blind_check, check and the upload, sends USR1
# while the ledger of FAKE_USR1_AT_START starts, and passes the ledger to the real one; du -sb sums the files.
FAKE_DET_TORCHRUN = """#!REALPY
import json, os, signal, stat, sys, time
from pathlib import Path
role = Path.cwd().name
out = Path(os.environ["PROBE_OUT"])
with open(Path(os.environ["PROJECT"]) / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(role=role, env=dict(os.environ),
                            local_mode=stat.S_IMODE(os.stat(out.parent.parent).st_mode))) + "\\n")
action, _, at = os.environ.get("FAKE_DET", "").partition(":")
if action == "fail" and role == at:
    sys.exit(1)
target = Path(os.environ["PROBE_TARGET"])
Path("logs").mkdir()
log = open("logs/0f0f.txt", "wb")
log.write(target.read_bytes() + b"\\n" + b"=" * 100 + b"\\nRunning PyTorch fake\\n"
          + b"step:0/3125 val_loss:10.82500 train_time:0.000s step_avg:1.00ms\\n")
log.flush()
out.mkdir()
(out / "s000000.pt").write_bytes(b"x" * 1000)
if action == "usr1" and role == at:
    os.kill(os.getppid(), signal.SIGUSR1)
    time.sleep(60)
    sys.exit(0)
for s in (1, 2, 3, 10, 50, 125, 250):
    (out / f"s{s:06d}.pt").write_bytes(b"x" * 1000)
(out / "probe_meta.json").write_text(json.dumps(dict(stopped_at=250, stop=250, seed=1, target_sha256="t", backend={})))
for s in (125, 250):
    log.write(f"step:{s}/3125 val_loss:4.00000 train_time:{s / 10:.3f}s step_avg:1.00ms\\n".encode())
log.close()
if role == "det-copy":
    Path("sweep").mkdir()
    Path("sweep/metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=0, tokens=0, val_loss=10.825,
                                                          train_time_s=0.0)) + "\\n")
gpu = Path("gpu_memory.csv")
for _ in range(100):
    if gpu.exists() and gpu.stat().st_size:
        break
    time.sleep(0.05)
""".replace("REALPY", sys.executable)
FAKE_DET_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
esac
out=
prev=
for a in "$@"; do
    [ "$prev" = --out ] && out=$a
    prev=$a
done
case "$1" in
    *track3_klsoap_det_compare.py)
        case " $* " in *" --first "*) echo '{"stage": "first"}' > "$out"; exit ${FAKE_FIRST_EXIT:-0} ;; esac
        echo '{"verdict": "pass", "mode": "bitwise", "undetermined_kind": null, "own_vs_obs": "pass"}' > "$out"
        exit 0 ;;
    *track3_klsoap_blind_check.py) echo '{"exit": 0, "gate_ok": true, "expect_steps": [1, 2, 125]}' > "$out"; exit 0 ;;
    *track3_klsoap_check.py) echo '{"verdict": "pass"}'; exit 0 ;;
    *upload_track3_klsoap_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0 ;;
    *track3_klsoap_ledger.py)
        if [ -n "$FAKE_USR1_AT_START" ]; then
            case " $* " in *" start --role $FAKE_USR1_AT_START "*) kill -USR1 "$PPID" ;; esac
        fi ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_DU = """#!REALPY
import os, sys
if sys.argv[1] != "-sb":
    sys.exit("du: only -sb here")
path = sys.argv[-1]
print(f"{sum(os.lstat(os.path.join(r, n)).st_size for r, _, files in os.walk(path) for n in files)}\\t{path}")
""".replace("REALPY", sys.executable)
# what the job must not pass on (should 6), with one value each, none of them a name the job sets itself; WANDB_MODE
# is kept
DROPPED = dict(NVIDIA_TF32_OVERRIDE="0", TORCH_LOGS="+dynamo", TORCHINDUCTOR_MAX_AUTOTUNE="1",
               TRITON_PRINT_AUTOTUNING="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/nowhere",
               SWEEP_EVAL_TOKENS="1", KLSOAPH_EXTRA="1", PROBE_EXTRA="1")


def det_tree(tree, monkeypatch):
    """The tree with the det job's stand-ins and another job's directory on the shared $LOCAL."""
    p = tree_project(tree, monkeypatch)
    envbin = tree.project / "envs" / "soap" / "bin"
    for path, body in ((envbin / "python", FAKE_DET_PYTHON), (envbin / "torchrun", FAKE_DET_TORCHRUN),
                       (tree.bin / "du", FAKE_DU)):
        path.write_text(body)
        path.chmod(0o755)
    other = tree.local / "exp03-todo10-s0-det_j1"
    other.mkdir()
    (other / "s000000.pt").write_bytes(b"another job's")
    return p, other


@pytest.mark.parametrize("end, extra, code, made, ran", [
    ("complete", {}, 0, KL.DET_ROLES, KL.DET_ROLES),
    ("det-orig1 failed", dict(FAKE_DET="fail:det-orig1"), 1, KL.DET_ROLES[:1], KL.DET_ROLES[:1]),
    ("--first failed", dict(FAKE_FIRST_EXIT="2"), 1, KL.DET_ROLES[:2], KL.DET_ROLES[:2]),
    ("the time limit", dict(FAKE_DET="usr1:det-copy"), 1, KL.DET_ROLES[:2], KL.DET_ROLES[:2]),
    ("USR1 while a ledger starts", dict(FAKE_USR1_AT_START="det-copy"), 1, KL.DET_ROLES[:2], KL.DET_ROLES[:1])])
def test_10_the_det_job_deletes_its_own_directory_on_local_however_it_ends(tree, monkeypatch, end, extra, code, made,
                                                                          ran):
    """Revision 2, should 7: the job's own directory on $LOCAL (made readable by no one else) is deleted at the job's
    end, however it ends, and nothing else on $LOCAL; its size and the deletion go to every role's ledger. With it:
    should 6 (what reaches torchrun), minor 3 (USR1 while a ledger starts: not started) and minor 4 (gpu_memory.csv
    per role)."""
    p, other = det_tree(tree, monkeypatch)
    res = tree.run("todo10_s0_det.sbatch", dry=False, CAP_H="3", FAKE_LIMIT="3:00:00", WANDB_MODE="offline",
                   **DROPPED, **extra)
    assert res.returncode == code, (end, res.stdout[-3000:], res.stderr[-3000:])
    mine = tree.local / f"exp03-todo10-s0-det_j{JOB}"
    assert not mine.exists() and tree.local.is_dir() and (other / "s000000.pt").read_bytes() == b"another job's"
    assert f"$LOCAL: {mine} (" in res.stdout and "deleted: yes" in res.stdout
    calls = [json.loads(x) for x in (tree.project / "torchrun_calls.txt").read_text().splitlines()]
    assert [c["role"] for c in calls] == list(ran)
    for c in calls:
        assert c["local_mode"] == 0o700  # no one else reads the job's directory on $LOCAL
        assert not set(c["env"]) & set(DROPPED) and c["env"]["WANDB_MODE"] == "offline"
        assert {k for k in c["env"] if k.startswith(("TORCHINDUCTOR_", "TRITON_"))} == {"TORCHINDUCTOR_CACHE_DIR",
                                                                                      "TRITON_CACHE_DIR"}
    work = tree.project / "runs" / "exp03" / f"exp03-todo10-s0-det_j{JOB}"
    for role in made:
        got = TL.read_ledger(tree.ledger / f"{KL.run_id(role, JOB)}.json")
        assert got["status"] != "running" and got["local_deleted"] is True, (role, got["status"])
        assert isinstance(got["local_bytes_before_delete"], int) and got["env_wandb_mode"] == "offline"
        if role in ran:
            assert (work / role / "gpu_memory.csv").read_text().startswith("t, 1024, 81559, 0")
            assert got["gpu_memory_used_max_mib"] == 40123
    if end == "complete":  # the whole directory, measured once: four roles' 8 saves and probe_meta.json
        meta = len(json.dumps(dict(stopped_at=250, stop=250, seed=1, target_sha256="t", backend={})))
        assert {TL.read_ledger(tree.ledger / f"{KL.run_id(r, JOB)}.json")["local_bytes_before_delete"]
                for r in made} == {4 * (8 * 1000 + meta)}
    if end == "the time limit":
        got = TL.read_ledger(tree.ledger / f"{KL.run_id('det-copy', JOB)}.json")
        assert (got["status"], got["stopped_cap"], got["sigkill_after_sigterm"]) == ("stopped", True, False)
    if end == "USR1 while a ledger starts":
        got = TL.read_ledger(tree.ledger / f"{KL.run_id('det-copy', JOB)}.json")
        assert (got["status"], got["not_started"]) == ("stopped", True) and got["status_note"] == KL.NOT_STARTED


def cleanup_function():
    """The text of the det job's cleanup_local (from its line to the first line that is only '}')."""
    lines = (EXP / "todo10_s0_det.sbatch").read_text().splitlines()
    i = lines.index("cleanup_local() {")
    return "\n".join(lines[i:lines.index("}", i) + 1])


@pytest.mark.parametrize("case", ["empty", "root", "$LOCAL itself", "no job id", "another job", "a link", "own"])
def test_10_the_cleanup_deletes_nothing_but_the_jobs_own_directory(tmp_path, case):
    """Revision 2, should 7: rm runs only when $LOCAL is set and not /, the path is exactly
    $LOCAL/exp03-todo10-s0-det_j$SLURM_JOB_ID (a job id of digits) and a directory, not a link; the job's exit code
    stays as it was."""
    local, stubs, log = tmp_path / "local", tmp_path / "bin", tmp_path / "calls.txt"
    own = local / f"exp03-todo10-s0-det_j{JOB}"
    for d in (own, local / "exp03-todo10-s0-det_j1", stubs, tmp_path / "elsewhere"):
        d.mkdir(parents=True)
        (d / "f").write_bytes(b"0123456789")
    for name, body in (("rm", f'#!/bin/sh\necho "rm $*" >> "{log}"\nexec /bin/rm "$@"\n'), ("du", FAKE_DU)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    local_dir, local_job, job = str(local), str(own), JOB
    if case == "empty":
        local_dir, local_job = "", f"/exp03-todo10-s0-det_j{JOB}"
    elif case == "root":
        local_dir, local_job = "/", f"//exp03-todo10-s0-det_j{JOB}"
    elif case == "$LOCAL itself":
        local_job = str(local)
    elif case == "no job id":
        job = ""
    elif case == "another job":
        local_job = str(local / "exp03-todo10-s0-det_j1")
    elif case == "a link":
        shutil.rmtree(own)
        own.symlink_to(tmp_path / "elsewhere")
    script = "\n".join(["set -euo pipefail", f'led() {{ echo "led $*" >> {shlex.quote(str(log))}; }}',
                        'rid() { echo "rid-$1"; }', "MADE=(det-orig1 det-copy)", "LEDGER_DIR=/ledger",
                        f"LOCAL_DIR={shlex.quote(local_dir)}", f"LOCAL_JOB={shlex.quote(local_job)}",
                        cleanup_function(), "trap cleanup_local EXIT", "exit 3"])
    env = dict(os.environ, PATH=f"{stubs}:{os.environ['PATH']}", SLURM_JOB_ID=job)
    res = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)
    assert res.returncode == 3, res.stderr
    calls = log.read_text().splitlines()
    rms = [c for c in calls if c.startswith("rm ")]
    records = [c for c in calls if c.startswith("led record")]
    assert local.is_dir() and (local / "exp03-todo10-s0-det_j1" / "f").exists()
    assert (tmp_path / "elsewhere" / "f").exists()
    if case == "own":
        assert rms == [f"rm -rf -- {own}"] and not own.exists()
        assert records == [f"led record --run-id rid-{r} --ledger-dir /ledger --local-bytes 10 --local-deleted yes"
                           for r in ("det-orig1", "det-copy")]
    else:
        assert rms == [] and "nothing is deleted" in res.stderr
        assert records == [f"led record --run-id rid-{r} --ledger-dir /ledger --local-deleted no"
                           for r in ("det-orig1", "det-copy")]
        assert (own / "f").exists()


# ----------------------------------------------------------------------------- 11. SIGTERM (sec. 11)

CHILD = r'''
import os, signal, sys, time
repo, mode, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo + "/scripts")
sys.path.insert(0, repo + "/tests")
from pathlib import Path
import torch
import test_sweep19 as T19
tmp = Path(tmp)
if mode == "exit_handler":  # a handler before the hooks that ends the process normally
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
hooks = None
if mode != "no_hooks":
    torch.manual_seed(0)
    model = T19.Tiny72()
    hooks = T19.hooks_for(tmp, model, T19.build(T19.COPY, model, T19.row_of("dang", T19.B1)), T19.config(), T19.B1,
                          10)
if mode == "system_exit":  # det-copy under track3_probe.py: SystemExit(0) at PROBE_STOP, the summary written at exit
    raise SystemExit(0)
if mode == "fork":
    pid = os.fork()
    if pid == 0:
        # said by the grandchild itself: a signal that comes before Python has finished the fork is cleared by it
        print(f"grandchild {os.getpid()}", flush=True)
        time.sleep(120)
        os._exit(3)
    _, status = os.waitpid(pid, 0)
    print(f"grandchild signal {os.WTERMSIG(status) if os.WIFSIGNALED(status) else None}", flush=True)
    print(f"summary {(tmp / 'out' / 'cbs_summary.json').exists()}", flush=True)
if mode == "mid_write":  # SIGTERM inside a write to cbs_events.jsonl
    real = hooks.events.file

    class Cut:
        def write(self, text):
            real.write(text[:10])
            os.kill(os.getpid(), signal.SIGTERM)
            real.write(text[10:])

        def flush(self):
            real.flush()

        def close(self):
            real.close()
    hooks.events.file = Cut()
    hooks._event(dict(kind="radius", step=1, when="x", names=[], shapes=[], w_frob=[]))
    print("not ended", flush=True)
if mode == "second_inside_summary":  # a second SIGTERM while the first one's summary is being written
    import json
    real_dumps = json.dumps

    def dumps(obj, *a, **k):
        if isinstance(obj, dict) and obj.get("terminated") == "SIGTERM":
            os.kill(os.getpid(), signal.SIGTERM)
        return real_dumps(obj, *a, **k)
    json.dumps = dumps
print("ready", flush=True)
time.sleep(120)
'''


def child(tmp, mode):
    """The child as a file of its own: the hooks hash sys.argv[0] (the copy that runs) when they are built."""
    tmp.mkdir(parents=True, exist_ok=True)
    script = tmp / "child.py"
    script.write_text(CHILD)
    return subprocess.Popen([sys.executable, "-B", str(script), str(REPO), mode, str(tmp)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def line_of(proc):
    line = proc.stdout.readline()
    assert line, proc.stderr.read()
    return line.strip()


def summary_of(tmp):
    return json.loads((tmp / "out" / "cbs_summary.json").read_text())


def test_11_sigterm_writes_the_summary_and_ends_the_process_as_without_the_hooks(tmp_path):
    codes = {}
    for mode in ("no_hooks", "hooks"):
        proc = child(tmp_path / mode, mode)
        assert line_of(proc) == "ready"
        proc.send_signal(signal.SIGTERM)
        codes[mode] = proc.wait(timeout=60)
    assert codes == {"no_hooks": -15, "hooks": -15}
    s = summary_of(tmp_path / "hooks")
    assert (s["finished"], s["terminated"]) == (False, "SIGTERM")
    assert BC.misfits(s, BC.SUMMARY_FORM) == []  # terminated is in blind_check's allow-list


def test_11_atexit_does_not_write_the_summary_again(tmp_path):
    proc = child(tmp_path, "exit_handler")
    assert line_of(proc) == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 0  # the previous handler ended it with sys.exit(0): atexit ran
    assert summary_of(tmp_path)["terminated"] == "SIGTERM"  # not rewritten at exit


def test_11_a_forked_child_writes_nothing(tmp_path):
    proc = child(tmp_path, "fork")
    grandchild = int(line_of(proc).split()[1])
    os.kill(grandchild, signal.SIGTERM)
    assert line_of(proc) == "grandchild signal 15"
    assert line_of(proc) == "summary False"
    assert line_of(proc) == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == -15 and summary_of(tmp_path)["terminated"] == "SIGTERM"


def test_11_sigterm_inside_a_write_of_the_records(tmp_path, capsys):
    proc = child(tmp_path, "mid_write")
    assert proc.wait(timeout=60) == -15 and "not ended" not in proc.stdout.read()
    assert summary_of(tmp_path)["terminated"] == "SIGTERM"
    out = tmp_path / "out"
    (out / "metrics.jsonl").write_text("")
    code, result, _ = run_blind(capsys, out)
    assert code == 1 and result["unreadable_lines"]["cbs_events.jsonl"] == 1  # the line it cut
    assert result["summary_terminated"] == "SIGTERM"


def test_11_a_second_call_and_another_pid_write_nothing(tmp_path, monkeypatch):
    prev = signal.getsignal(signal.SIGTERM)
    torch.manual_seed(0)
    model = T19.Tiny72()
    hooks = T19.hooks_for(tmp_path / "a", model, T19.build(T19.COPY, model, T19.row_of("dang", B1)), T19.config(), B1,
                          10)
    other = T19.hooks_for(tmp_path / "b", model, T19.build(T19.COPY, model, T19.row_of("dang", B1)), T19.config(), B1,
                          10)
    kills, handlers = [], []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(signal, "signal", lambda sig, h: handlers.append((sig, h)))
    path = tmp_path / "a" / "out" / "cbs_summary.json"
    hooks._on_sigterm(signal.SIGTERM, None)
    assert json.loads(path.read_text())["terminated"] == "SIGTERM" and hooks.terminated
    path.unlink()
    hooks._on_sigterm(signal.SIGTERM, None)  # (1) a second call: nothing written
    assert not path.exists()
    other._term_pid = os.getpid() + 1  # (0) as in a forked child
    other._on_sigterm(signal.SIGTERM, None)
    assert not (tmp_path / "b" / "out" / "cbs_summary.json").exists()
    assert kills == [(os.getpid(), signal.SIGTERM)] * 3  # (3) always sent again, the previous handler back first
    assert handlers == [(signal.SIGTERM, hooks._term_prev), (signal.SIGTERM, hooks._term_prev),
                        (signal.SIGTERM, other._term_prev)]
    hooks._at_exit()  # atexit after SIGTERM: nothing rewritten
    assert not path.exists()
    monkeypatch.undo()
    signal.signal(signal.SIGTERM, prev)


def test_11_a_second_sigterm_inside_the_summary_leaves_no_half_summary(tmp_path, capsys):
    """Revision 2, should 4: the summary goes through a temporary file and os.replace, so a second SIGTERM in the middle
    of its write leaves no cbs_summary.json at all (blind_check: no summary), never half of one."""
    proc = child(tmp_path, "second_inside_summary")
    assert line_of(proc) == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == -15
    out = tmp_path / "out"
    assert not (out / "cbs_summary.json").exists() and (out / ".cbs_summary.json.tmp").exists()
    (out / "metrics.jsonl").write_text("")
    code, result, _ = run_blind(capsys, out)
    assert code == 1 and result["summary_present"] is False


def test_11_after_finish_sigterm_writes_nothing_and_the_summary_is_replaced_whole(tmp_path, monkeypatch):
    """Revision 2, should 4: the final summary is written to .cbs_summary.json.tmp and put in place by os.replace, and a
    SIGTERM after finish() (before its handler goes back) leaves that summary as it is."""
    prev = signal.getsignal(signal.SIGTERM)
    torch.manual_seed(0)
    model = T19.Tiny72()
    hooks = T19.hooks_for(tmp_path, model, T19.build(T19.COPY, model, T19.row_of("dang", B1)), T19.config(), B1, 10)
    opened, replaced = [], []
    real_open, real_replace = open, os.replace
    monkeypatch.setattr(C, "open", lambda p, *a, **k: opened.append((Path(p).name, a)) or real_open(p, *a, **k),
                        raising=False)
    monkeypatch.setattr(os, "replace", lambda a, b: replaced.append((Path(a).name, Path(b).name)) or real_replace(a, b))
    monkeypatch.setattr(hooks, "_restore_sigterm", lambda: None)  # as if SIGTERM came before the handler went back
    hooks.finish()
    assert opened == [(".cbs_summary.json.tmp", ("w",))]
    assert replaced == [(".cbs_summary.json.tmp", "cbs_summary.json")]
    kills = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(signal, "signal", lambda sig, h: None)
    hooks._on_sigterm(signal.SIGTERM, None)
    s = summary_of(tmp_path)
    assert s["finished"] is True and "terminated" not in s and not hooks.terminated
    assert kills == [(os.getpid(), signal.SIGTERM)]  # sent again all the same
    monkeypatch.undo()
    signal.signal(signal.SIGTERM, prev)


def test_11_no_handler_outside_the_main_thread_is_recorded_and_the_training_goes_on(tmp_path):
    """Revision 2, minor 8: hooks built outside the main thread cannot install the handler; the error is recorded (by
    its type in the open summary) and nothing else changes."""
    prev = signal.getsignal(signal.SIGTERM)
    got = {}

    def build():
        torch.manual_seed(0)
        model = T19.Tiny72()
        got["hooks"] = T19.hooks_for(tmp_path, model, T19.build(T19.COPY, model, T19.row_of("dang", B1)), T19.config(),
                                     B1, 10)
    t = threading.Thread(target=build)
    t.start()
    t.join()
    hooks = got["hooks"]
    assert signal.getsignal(signal.SIGTERM) == prev and hooks._term_prev is None
    assert [e.split(":")[0] for e in hooks.errors] == ["SIGTERM handler not installed"]
    hooks.finish()
    s = summary_of(tmp_path)
    assert s["finished"] is True and BC.error_types(s["errors"]) == {"ValueError": 1}
    assert signal.getsignal(signal.SIGTERM) == prev


def test_11_the_handler_goes_back_after_finish(tmp_path):
    prev = signal.getsignal(signal.SIGTERM)
    torch.manual_seed(0)
    model = T19.Tiny72()
    hooks = T19.hooks_for(tmp_path, model, T19.build(T19.COPY, model, T19.row_of("dang", B1)), T19.config(), B1, 10)
    assert signal.getsignal(signal.SIGTERM) == hooks._on_sigterm
    hooks.finish()
    assert signal.getsignal(signal.SIGTERM) == prev and summary_of(tmp_path)["finished"] is True


def test_11_det_copys_end_passes_with_its_probe_meta_only(tmp_path, capsys):
    proc = child(tmp_path, "system_exit")
    assert proc.wait(timeout=60) == 0
    s = summary_of(tmp_path)
    assert s["finished"] is False and "terminated" not in s
    out = tmp_path / "out"
    (out / "metrics.jsonl").write_text("")
    meta = tmp_path / "probe_meta.json"
    meta.write_text(json.dumps(dict(stopped_at=250, stop=250)))
    code, result, _ = run_blind(capsys, out, "--probe-meta", str(meta))
    assert (code, result["gate_ok"]) == (0, True)
    for name in (BC.OPEN_METRICS, BC.OPEN_EVENTS_FILE, BC.OPEN_SUMMARY_FILE):
        (out / name).unlink()
    (out.parent / "out_blind.json").unlink()
    code, result, _ = run_blind(capsys, out)
    assert (code, result["gate_ok"]) == (1, False)


# ----------------------------------------------------------------------------- 12. the files that must not change

SHA_SPEC = {  # spec 12-2 sec. 1.1-1.3 (main 9047457)
    "scripts/track3_sweep19_tuned.py": "33cd02e5b1256fa114151a49c9359656732f3475c3a66b6ad6f8257ad6053f72",
    "scripts/track3_klsoap_composite.py": "0348a005978db2f1c86ae15b0465df0452945c481f7f4ade25991786dc0e30cb",
    "scripts/track3_klsoap_hparams.py": "faf7532600a69e51cdf4cb8768a16cd49cbcb21510ae86c1bc04029945659842",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py":
        "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_probe.py": "a7559b4830dc07681fda9c1e93ae5dd12c482820637a9ca6e8e08a661f319ca0",
    "scripts/track3_probe_compare.py": "cfe97c4b249abd1d7c668888663e082ca0312602c2bf834816156739429c50b4",
}
RELIED_ON = ["scripts/track3_sweep_common.py", "scripts/track3_cbs_estimators.py", "scripts/track3_cbs_probe.py",
             "scripts/track3_probe.py", "scripts/track3_probe_compare.py", "scripts/track3_ledger.py",
             "scripts/track3_sweep_ledger.py", "scripts/track3_sweep19_tuned.py", "scripts/track3_klsoap_hparams.py",
             "scripts/track3_klsoap_composite.py", "scripts/track3_gns_probe.py"]
GIT = ["git", "--no-optional-locks", "-C", str(REPO)]


def test_12_the_sha256_of_spec_12_2_sec_1():
    assert {rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest() for rel in SHA_SPEC} == SHA_SPEC


def check_relied_on(repo, base):
    """Spec 12-2 revision 3, 1 (candidate B): the files stream K relies on and every file third_party/ tracked at the
    base are the base's, and the only untracked file under third_party/ is kl_opt.py. Stream M's files are not looked
    at, so its later stages may add or change theirs."""
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    files = subprocess.run(git + ["ls-tree", "-r", "--name-only", base, "--", *RELIED_ON, "third_party"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    assert set(RELIED_ON) <= set(files) and any(rel.startswith("third_party/") for rel in files), files
    assert subprocess.run(git + ["diff", "--quiet", base, "--", *files]).returncode == 0
    untracked = subprocess.run(git + ["ls-files", "--others", "--exclude-standard", "--", "third_party"],
                               capture_output=True, text=True, check=True).stdout
    assert untracked.strip() in ("", "third_party/kl_opt.py")


def test_12_the_files_stream_k_relies_on_are_those_of_917183f():
    """Read only: git diff against the commit the branch stood on (spec 12-2 revision 2, 0-1)."""
    check_relied_on(REPO, "917183f")


MADE_UP_THIRD = ["third_party/soap.py", "third_party/modded_nanogpt/track3_19_klsoap_h.py"]
MADE_UP_M = ["scripts/track3_sweep37_tuned.py", "scripts/track3_muonh_ledger.py", "tests/test_todo9_s2.py"]


@pytest.mark.parametrize("case, ok", [
    pytest.param("now", True, id="now"),
    pytest.param("stream-m", True, id="stream-ms-files-new-changed-and-committed"),
    *[pytest.param(f"byte:{rel}", False, id=f"one-byte-of-{rel}") for rel in RELIED_ON + MADE_UP_THIRD],
    pytest.param("committed", False, id="one-byte-of-a-relied-on-file-committed-after-the-base"),
    pytest.param("untracked", False, id="another-untracked-file-under-third_party")])
def test_12_the_relied_on_check_on_made_up_repositories(case, ok, tmp_path):
    repo = tmp_path / "repo"
    for rel in RELIED_ON + MADE_UP_THIRD + MADE_UP_M:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"# {rel}\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "base"], check=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    (repo / "third_party" / "kl_opt.py").write_text("# fetched by script\n")

    def one_byte(rel):
        data = bytearray((repo / rel).read_bytes())
        data[0] ^= 1
        (repo / rel).write_bytes(bytes(data))
    if case == "stream-m":
        with open(repo / MADE_UP_M[1], "a") as f:
            f.write("# stage 3\n")
        subprocess.run(git + ["commit", "-q", "-am", "stream M stage 3"], check=True)
        one_byte(MADE_UP_M[0])
        one_byte(MADE_UP_M[2])
        for rel in ("scripts/track3_muonh_s3.py", "tests/test_todo9_s3.py", "specs/exp03/11-4a_muonh_s3.md",
                    "experiments/exp03_track3_baseline/todo9_s3_train.sbatch"):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text("# new\n")
    elif case.startswith("byte:"):
        one_byte(case[len("byte:"):])
    elif case == "committed":
        one_byte(RELIED_ON[0])
        subprocess.run(git + ["commit", "-q", "-am", "changed"], check=True)
    elif case == "untracked":
        (repo / "third_party" / "modded_nanogpt" / "track3_99_new.py").write_text("# new\n")
    if ok:
        check_relied_on(repo, base)
    else:
        with pytest.raises(AssertionError):
            check_relied_on(repo, base)


def changed_lines(rel, commit):
    import difflib
    old = subprocess.run(GIT + ["show", f"{commit}:{rel}"], capture_output=True, text=True, check=True).stdout
    old, new = old.splitlines(), (REPO / rel).read_text().splitlines()
    removed, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += old[i1:i2]
        if tag in ("replace", "insert"):
            added += new[j1:j2]
    return removed, added, new


def test_12_the_hooks_change_only_by_sec_11():
    """Sec. 11 and its revision 2, should 4: outside the block of sec. 11, _write_summary writes through it
    (_replace_summary, in the block)."""
    removed, added, new = changed_lines("scripts/track3_sweep19_cbs.py", "9047457")
    assert removed == ["at exit). The log and the console get the status, the point, the block and the seconds only. "
                       "A composite point shows", "        self.finished = False",
                       "        with open(self.out / SUMMARY_FILE, \"w\") as f:",
                       "            f.write(json.dumps(self.summary(finished), indent=1) + \"\\n\")",
                       "        if self.finished:"]
    start = new.index("    # ------------------------------------------------------------------ the time limit (spec "
                      "12-2 sec. 11, K-e)")
    allowed = set(new[start - 1:]) | {
        "at exit, or at SIGTERM with terminated \"SIGTERM\": spec 12-2 sec. 11). The log and the console get the "
        "status, the", "point, the block and the seconds only. A composite point shows", "import signal",
        "        self.finished = self.terminated = False", "        self._install_sigterm()",
        "        self._restore_sigterm()", "        if self.finished or self.terminated:",
        "        self._replace_summary(self.summary(finished))"}
    assert all(line in allowed for line in added), [x for x in added if x not in allowed]


def sec_14_lines():
    """Spec 12-2 sec. 14, read by its heading only: the lines it adds to sec. 5 and sec. 10 of CLAUDE.md."""
    import re
    text = (REPO / "specs" / "exp03" / "12-2_klsoap_stage0.md").read_text()
    sec14 = text.split("\n## 14.", 1)[1].split("\n## 15.", 1)[0]
    quotes = re.findall(r"「(.*?)」", sec14)
    (line5,) = [q for q in quotes if q.startswith("Exception for stream K")]
    (line10,) = [q for q in quotes if q.startswith("- A fifth working tree")]
    return line5, line10


CONFIGURATION = "configuration gets its own name"
SEC6, SEC10 = "## 6. Files and folders", "## 10. Environment"
FOURTH = "- A fourth working tree on Bridges-2, `~/soap-cbs-muonh`"


def check_claude_md(new, line5, line10):
    """Spec 12-2 revision 4 (candidate B): only stream K's two lines and the landmark lines that place them are looked
    at, so any other line may be changed, removed or added by anyone. (a') the landmarks are there once each and in
    order; (b) stream K's two lines are there once each; (c) sec. 5's line is the paragraph right after the
    "configuration gets its own name" line, before sec. 6; sec. 10's line comes right after the fourth working tree's
    item (that line and the lines after it that start with white space, whatever their text), before the end of
    sec. 10, and no line starting with white space follows it (stream K's item is one line, so such a line means it
    was put inside another item). The number of the fourth item's lines is not looked at. Whatever else follows stream
    K's lines is not looked at."""
    # The headings are whole lines; the other two landmarks are known by their start.
    at = {mark: [k for k, x in enumerate(new) if (x == mark if mark.startswith("## ") else x.startswith(mark))]
          for mark in (CONFIGURATION, SEC6, SEC10, FOURTH)}
    assert all(len(ks) == 1 for ks in at.values()), f"landmarks: {at}"
    (c,), (six,), (ten,), (f,) = at.values()
    assert c < six < ten < f, f"landmark order: {c}, {six}, {ten}, {f}"
    for line in (line5, line10):
        head = line.split(")")[0]  # also catches a second, altered copy of the line
        assert new.count(line) == 1 and sum(x.startswith(head) for x in new) == 1, f"count: {head}"
    i, j = new.index(line5), new.index(line10)
    assert new[i - 1] == "" and i - 2 == c and i < six, f"sec 5: line {i}, configuration {c}, sec 6 {six}"
    item_end = next((k for k in range(f + 1, len(new)) if not new[k][:1].isspace()), len(new))
    end10 = next((k for k in range(ten + 1, len(new)) if new[k].startswith("## ")), len(new))  # no "## 11." yet
    assert j == item_end and j < end10, f"sec 10: line {j}, end of the fourth item {item_end}, end of sec 10 {end10}"
    assert j + 1 == len(new) or not new[j + 1][:1].isspace(), f"sec 10: line {j + 1} continues sec 10's line"


def test_12_claude_md_has_the_landmarks_and_the_two_lines_of_sec_14_in_place():
    check_claude_md((REPO / "CLAUDE.md").read_text().splitlines(), *sec_14_lines())


def made_up_claude_md(case, line5, line10):
    """The current CLAUDE.md changed as case says (in memory only). Sec. 10 is changed before sec. 5, so i stays where
    line5 is."""
    lines = (REPO / "CLAUDE.md").read_text().splitlines()
    i, j = lines.index(line5), lines.index(line10)
    s2 = [k for k, x in enumerate(lines) if x.startswith("Stream M's stage 2 (decided 2026-10-29, spec 11-3b) ")][0]
    wb = [k for k, x in enumerate(lines) if x.startswith("W&B: entity ")][0]
    (c,) = [k for k, x in enumerate(lines) if x.startswith(CONFIGURATION)]
    (f,) = [k for k, x in enumerate(lines) if x.startswith(FOURTH)]
    six = lines.index(SEC6)
    other5 = "Exception for stream X (made up, spec 99-1): the W&B group is `exp03-step5-x`."
    other10 = "- A sixth working tree on Bridges-2, `~/soap-cbs-x` (pull only), made up."
    if case == "others-after":
        lines.insert(j + 1, other10)
        lines[i + 1:i + 1] = ["", other5]
    elif case == "stream-m-stage-3":
        lines.insert(s2 + 1, "Stream M's stage 3 (made up, spec 11-4a) has the W&B group `exp03-step5-muonh-s3`.")
    elif case == "a-line-gone":
        del lines[wb]
    elif case == "two-lines-swapped":
        lines[wb], lines[wb + 1] = lines[wb + 1], lines[wb]
    elif case == "a-line-rewritten":
        lines[wb] = "W&B: made up."
    elif case == "fourth-item-continuation-rewritten":
        assert lines[f + 1].startswith("  ")
        lines[f + 1] = "  jobs, made up."
    elif case == "fourth-item-one-line":
        lines[f:j] = [FOURTH + " (pull only), made up in one line."]
    elif case == "k10-last-line":
        del lines[j + 1:]
    elif case == "configuration-gone":
        del lines[c]
    elif case == "sec-6-gone":
        del lines[six]
    elif case == "sec-6-twice":
        lines.append(SEC6)
    elif case == "fourth-gone":
        del lines[f]
    elif case == "k5-twice":
        lines[i + 1:i + 1] = ["", line5]
    elif case == "k10-twice":
        lines.insert(j + 1, line10)
    elif case == "k5-altered-copy":
        altered = line5.replace("Later stages", "Stage 2")
        assert altered != line5
        lines[i + 1:i + 1] = ["", altered]
    elif case == "k5-gone":
        del lines[i - 1:i + 1]
    elif case == "k10-gone":
        del lines[j]
    elif case == "k5-after-sec-6":
        lines = lines[:i - 1] + lines[i + 1:six + 2] + [line5, ""] + lines[six + 2:]
    elif case == "k5-joined-to-the-wb-paragraph":
        del lines[i - 1]
    elif case == "k5-behind-another-paragraph":
        lines[i - 1:i - 1] = ["", other5]
    elif case == "k10-inside-the-fourth-item":
        del lines[j]
        lines.insert(j - 2, line10)
    elif case == "k10-behind-another-item":
        lines.insert(j, other10)
    else:
        assert case == "now", case
    return lines


@pytest.mark.parametrize("case, fails_at", [
    pytest.param("now", None, id="now"),
    pytest.param("others-after", None, id="other-streams-after-k-at-the-end-of-sec-5-and-in-sec-10"),
    pytest.param("stream-m-stage-3", None, id="stream-m-stage-3-right-after-11-3b"),
    pytest.param("a-line-gone", None, id="a-line-not-a-landmark-gone"),
    pytest.param("two-lines-swapped", None, id="two-lines-not-landmarks-swapped"),
    pytest.param("a-line-rewritten", None, id="a-line-not-a-landmark-rewritten"),
    pytest.param("fourth-item-continuation-rewritten", None, id="a-continuation-line-of-the-fourth-item-rewritten"),
    pytest.param("fourth-item-one-line", None, id="the-fourth-item-in-one-line"),
    pytest.param("k10-last-line", None, id="sec-10s-line-the-last-line-of-the-file"),
    pytest.param("configuration-gone", "landmarks", id="the-configuration-line-gone"),
    pytest.param("sec-6-gone", "landmarks", id="sec-6s-heading-gone"),
    pytest.param("sec-6-twice", "landmarks", id="sec-6s-heading-twice"),
    pytest.param("fourth-gone", "landmarks", id="the-fourth-working-trees-line-gone"),
    pytest.param("k5-twice", "count", id="sec-5s-line-twice"),
    pytest.param("k10-twice", "count", id="sec-10s-line-twice"),
    pytest.param("k5-altered-copy", "count", id="sec-5s-line-and-an-altered-copy"),
    pytest.param("k5-gone", "count", id="sec-5s-line-gone"),
    pytest.param("k10-gone", "count", id="sec-10s-line-gone"),
    pytest.param("k5-after-sec-6", "sec 5", id="sec-5s-line-moved-after-sec-6s-heading"),
    pytest.param("k5-joined-to-the-wb-paragraph", "sec 5", id="sec-5s-line-without-the-blank-line-before"),
    pytest.param("k5-behind-another-paragraph", "sec 5", id="sec-5s-line-behind-another-streams-paragraph"),
    pytest.param("k10-inside-the-fourth-item", "sec 10", id="sec-10s-line-inside-the-fourth-working-trees-item"),
    pytest.param("k10-behind-another-item", "sec 10", id="sec-10s-line-behind-another-streams-item")])
def test_12_the_claude_md_check_on_made_up_files(case, fails_at):
    """Revision 4: a failing case must fail at the check it is about."""
    line5, line10 = sec_14_lines()
    new = made_up_claude_md(case, line5, line10)
    assert (new == (REPO / "CLAUDE.md").read_text().splitlines()) == (case == "now")
    if fails_at is None:
        check_claude_md(new, line5, line10)
    else:
        with pytest.raises(AssertionError, match=f"^{fails_at}:"):
            check_claude_md(new, line5, line10)


def test_12_test_sweep19_changes_by_one_word_only():
    removed, added, _ = changed_lines("tests/test_sweep19.py", "917183f")
    assert removed == ['        "track3_sweep_common", "track3_klsoap_composite"}']
    assert added == ['        "track3_sweep_common", "track3_klsoap_composite", "signal"}']


@pytest.mark.parametrize("module", ["track3_klsoap_ledger", "track3_klsoap_blind_check", "track3_klsoap_check",
                                    "track3_klsoap_s0_verdict", "upload_track3_klsoap_wandb"])
def test_12_login_node_parts_use_the_standard_library_only(module):
    code = f"import sys; sys.path.insert(0, 'scripts'); import {module}; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True,
                         check=True).stdout
    assert out.strip() == "False"
