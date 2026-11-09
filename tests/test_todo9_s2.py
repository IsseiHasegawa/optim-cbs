"""Spec 11-3b sec. 9 (exp03 stream M stage 2): the table's STAGE2 rows, the copy built with them, the stage-2 ledger
(names, sec. 4's settings, the plan's list, closed fields, precheck, cap-h, run 1, status, upload-deferred), the plan
of the runs (the LR, the commit marks read from origin/main only, the K rule, the batches outside 1/4x-4x, A7, the
display) on made-up ledgers, the check of sec. 7 on made-up outputs of the copy, the job and submit scripts (DRY_RUN;
whole jobs with stand-ins for torchrun, squeue, sacct, sbatch, nvidia-smi, date and python), the copy of stream W's
sec. 5 and the files that may change. CPU only, no GPU, no network (git's origin is a bare repository in a temporary
directory), no W&B.

Marker values: the final val losses of the runs whose losses are read only after commit 3, and every value put into a
closed record, carry the digits MARK, and no output that people see before commit 3 may hold them."""
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import test_todo9_s0 as T9  # noqa: E402
import test_todo9_time as T9T  # noqa: E402
import track3_ledger as L  # noqa: E402
import track3_muonh_check as MC  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s2_check as SC2  # noqa: E402
import track3_muonh_s2_ledger as S2  # noqa: E402
import track3_muonh_s2_plan as PL  # noqa: E402
import track3_muonh_time_ledger as TL  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_check as SCK  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

B1, K1 = 524288, 3250
QUARTER, HALF, TWO, FOUR = 131072, 262144, 1048576, 2097152
EIGHTH, EIGHT, SIXTEEN = 65536, 4194304, 8388608
MARK = T9.MARK
BASE = "150ece2"
CLOCK_Q = "timestamp,clocks.sm,temperature.gpu,power.draw"
RUN1_L = 3.2773721234


def no_mark(*texts):
    return all(MARK not in t for t in texts)


@pytest.fixture(autouse=True)
def no_real_origin(monkeypatch):
    """git of this repository is never run by these tests (no network): only their temporary repositories."""
    real = S2.git

    def guarded(repo, *args):
        assert Path(repo).resolve() != REPO.resolve(), f"git {' '.join(args)} on the real repository"
        return real(repo, *args)
    monkeypatch.setattr(S2, "git", guarded)


def marked(i=0):
    """A final val loss above 3.28 that carries MARK: 3.32101 2i."""
    return float(f"3.{MARK}{i}")


# ----------------------------------------------------------------------------- 1. the table (sec. 3)

def s2_row(level, mult, batch):
    """Sec. 3's formula, written apart from the module."""
    base = {EIGHTH: (HP.TABLE["dang"][QUARTER], math.sqrt(0.5), 26000),
            EIGHT: (HP.TABLE["dang"][FOUR], math.sqrt(2.0), 407),
            SIXTEEN: (HP.TABLE["dang"][FOUR], 2.0, 204)}
    if batch in base:
        row, factor, ref = base[batch]
    else:
        row = HP.INTERP["dang_interp"][HALF] if batch == HALF else HP.TABLE["dang"][batch]
        factor, ref = 1.0, row.ref_steps
    mults = {"0500": 0.5, "0707": math.sqrt(0.5), "1000": 1.0, "1414": math.sqrt(2.0), "2000": 2.0}
    levels = {"0929": 0.929, "0950": 0.95, "0975": 0.975}
    return row._replace(muon_lr=row.muon_lr * factor * mults[mult], muon_mu=levels[level], ref_steps=ref,
                        ref_val_loss=None, ref_val_loss_alt=None)


def test_1_table_and_interp_rows_are_unchanged():
    assert {(s, b): tuple(r) for s, rows in HP.TABLE.items() for b, r in rows.items()} == T37.EXPECTED
    assert {(s, b): tuple(r) for s, rows in HP.INTERP.items() for b, r in rows.items()} == {
        ("dang_interp", HALF): T9T.INTERP_ROW}


def test_1_every_stage2_row_is_sec_3s_formula():
    batches = (EIGHTH, QUARTER, HALF, B1, TWO, FOUR, EIGHT, SIXTEEN)
    n = 0
    for level in ("0929", "0950", "0975"):
        for mult in ("0500", "0707", "1000", "1414", "2000"):
            setting = f"s2_mu{level}_x{mult}"
            want = [b for b in batches if not ((level, mult) == ("0950", "1000") and b in S2.INSIDE)]
            assert list(HP.STAGE2[setting]) == want
            for b in want:
                row, ref = HP.STAGE2[setting][b], s2_row(level, mult, b)
                assert row == ref and tuple(row) == tuple(ref) and type(row.muon_lr) is float
                assert HP.hparams(setting, b) is row
                old = HP.INTERP["dang_interp"][HALF] if b == HALF else HP.TABLE["dang"][
                    {EIGHTH: QUARTER, EIGHT: FOUR, SIXTEEN: FOUR}.get(b, b)]
                same = ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar", "adam_beta1", "adam_beta2", "adam_eps",
                        "adam_wd", "aux_cooldown_frac", "matrix_cooldown_frac")
                assert all(getattr(row, k) == getattr(old, k) for k in same)
                assert row.ref_val_loss is None and row.ref_val_loss_alt is None
                n += 1
    assert n == 115 and len(HP.STAGE2) == 15
    assert list(HP.STAGE2["s2_mu0950_x1000"]) == [EIGHTH, EIGHT, SIXTEEN]
    assert [HP.STAGE2["s2_mu0929_x1000"][b].ref_steps for b in batches] == [
        26000, 13000, 6500, 3250, 1625, 813, 407, 204]
    assert all(HP.STAGE2["s2_mu0929_x1000"][b].ref_steps == -(-1_703_936_000 // b) for b in (EIGHTH, EIGHT, SIXTEEN))
    assert not set(HP.STAGE2) & (set(HP.TABLE) | set(HP.INTERP))
    assert HP.STAGE2["s2_mu0975_x2000"][SIXTEEN].muon_lr == 0.036 * 2.0 * 2.0
    assert HP.STAGE2["s2_mu0950_x0707"][B1].muon_lr == 0.018 * 1.0 * math.sqrt(0.5)


def test_1_hparams_reads_the_three_tables_in_order():
    assert HP.hparams("dang", B1) is HP.TABLE["dang"][B1]
    assert HP.hparams("dang_interp", HALF) is HP.INTERP["dang_interp"][HALF]
    assert HP.hparams("s2_mu0929_x0707", B1) is HP.STAGE2["s2_mu0929_x0707"][B1]
    for s, b in [("s2_mu0950_x1000", B1), ("s2_mu0950_x1000", HALF), ("s2_mu0929_x0707", 32768), ("muon", B1),
                 ("s2_mu0930_x1000", B1), ("s2_mu0929_x1001", B1)]:
        with pytest.raises(SystemExit, match="not in the table"):
            HP.hparams(s, b)
    with pytest.raises(SystemExit, match=r"\(dang, rec37, dang_interp\) or STAGE2 \(s2_mu<level>_x<mult>, 15 "):
        HP.hparams("muon", B1)


# ----------------------------------------------------------------------------- 2. the copy with the STAGE2 rows

ROWS_BUILT = [("s2_mu0929_x0707", B1), ("s2_mu0950_x1414", B1), ("s2_mu0975_x1000", B1), ("s2_mu0975_x2000", QUARTER),
              ("s2_mu0929_x1414", HALF), ("s2_mu0950_x1000", EIGHTH), ("s2_mu0950_x1000", EIGHT),
              ("s2_mu0975_x0500", SIXTEEN)]


@pytest.mark.parametrize("setting, B", ROWS_BUILT)
def test_2_the_copy_builds_the_stage2_rows(tmp_path, setting, B):
    row = HP.hparams(setting, B)
    adam, muonh = T37.build(T37.COPY, T37.Tiny(), row)
    assert [g["lr"] for g in adam.param_groups] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    for g in adam.param_groups:
        assert (g["betas"], g["eps"], g["weight_decay"], g["cooldown_frac"]) == (
            (row.adam_beta1, row.adam_beta2), row.adam_eps, row.adam_wd, row.aux_cooldown_frac)
    assert [(g["lr"], g["mu"], g["cooldown_frac"]) for g in muonh.param_groups] == [
        (row.muon_lr, row.muon_mu, row.matrix_cooldown_frac)]
    K = 120
    set_hparams = T37.set_hparams_of(T37.COPY, [adam, muonh], K)
    for step in (0, 71, 72, 73, 119):
        set_hparams(step)
        for g in adam.param_groups + muonh.param_groups:
            progress = step / K
            eta = 1.0 if progress < 1 - g["cooldown_frac"] else (1 - progress) / g["cooldown_frac"]
            assert g["lr"] == g["initial_lr"] * eta
    lines = []
    ns = dict(dist=T37.FAKE_DIST, cfg=SimpleNamespace(batch_tokens=B, out=str(tmp_path)),
              ccfg=C.Config(setting, "off", "off", "off", (), "keep"), hp=row, track3_muonh_hparams=HP, sweep=S,
              cbs=C, optimizers=[adam, muonh], os=os, json=json, print0=lines.append)
    exec(T37.between(T37.COPY, "    if dist.get_rank() == 0:\n        groups", "    save_steps = sweep.save_steps"), ns)
    used = json.loads((tmp_path / "hparams.json").read_text())
    assert used["setting"] == setting and used["row"] == row._asdict() and used["row"]["ref_val_loss"] is None
    assert used["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_muonh_hparams.py")
    assert C.load_config({"MUONH_SETTING": setting, "MUONH_NS": "grid"}).setting == setting


# ----------------------------------------------------------------------------- 3. the ledger (sec. 5)

CODE = S2.code_files()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """$PROJECT: 103 shard headers (the real token counts), the manifest and an empty ledger directory; W&B tags
    noted."""
    root = tmp_path / "project"
    data = root / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T37.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(T9.header(n))
    manifest = root / "data" / "track3" / "manifest_103.json"
    manifest.write_text('{"files": []}\n')
    ledger = root / "ledger" / "runs"
    ledger.mkdir(parents=True)
    tags = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: tags.extend(ids) or [])
    return SimpleNamespace(root=root, data=data, manifest=manifest, ledger=ledger, tags=tags, tmp=tmp_path)


def blind_output(path, invalid=0, n=23):
    """A blind_check output of a base-level LR run: n probe points at an LR multiplier of at least 0.1 (invalid of them
    invalid) and two below it."""
    pts = [dict(kind="cbs_probe", step=125 * (i + 1), status="invalid" if i < invalid else "ok",
                lr_at_least_floor=True) for i in range(n)]
    pts += [dict(kind="cbs_probe", step=3125, status="invalid", lr_at_least_floor=False),
            dict(kind="cbs_train", step=125, status="invalid", lr_at_least_floor=True)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(points=pts, gate_ok=invalid == 0)))
    return str(path)


def make_run1(p, **over):
    """Run 1's stage-0 ledger as it is (job 49993242), its table's SHA-256 the old one (sec. 1)."""
    rec = dict(run_id=S2.RUN1, job_id="49993242", experiment="exp03", todo="todo9", stage="s0", role_name="dang",
               status="complete", check_exit=0, hparams_match=True, final_val_loss_full=RUN1_L,
               final_val_loss=round(RUN1_L, 5), setting="dang",
               hparams=dict(setting="dang", batch_tokens=B1, row=HP.hparams("dang", B1)._asdict()),
               code_sha256={**{k: CODE[k] for k in S2.RUN1_SAME}, ML.TABLE_FILE: "b050e4a8" + "0" * 56},
               blind_path=blind_output(p.root / "run1" / "blind_check.json"))
    rec.update(over)
    (p.ledger / f"{S2.RUN1}.json").write_text(json.dumps(rec))
    return rec


def s2_dir(p, role, level, mult, batch, K, job, rerun_of=None):
    name = S2.job_name(role, level, mult, batch, K, rerun_of)
    work = p.root / "runs" / "exp03" / f"{name}_j{job}"
    run = work / role
    (run / "data").mkdir(parents=True, exist_ok=True)
    if not (run / "data" / "fineweb10B").exists():
        (run / "data" / "fineweb10B").symlink_to(p.data)
    (work / "pip_freeze.txt").write_text("torch==2.14.0\n")
    return run, work / "pip_freeze.txt"


def s2_env(p, spec, batch, K, run, rid):
    env = dict(S2.expected_env(spec, batch, K), TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"),
               TRITON_CACHE_DIR=str(run / "triton_cache"))
    if spec["saves"]:
        env["SWEEP_SAVE_DIR"] = str(p.root / "checkpoints" / rid)
    return env


def plan_file(tmp, entries, name="plan.json", **more):
    path = tmp / name
    path.write_text(json.dumps(dict(submit=entries, **more)))
    return path, S.sha256_file(path)


def entry(role, level, mult, batch, K, defer=True, repro_of=None, setting=None):
    return dict(role=role, level=level, mult=mult, b=PL.b_text(batch), batch_tokens=batch, train_steps=K,
                setting=setting or S2.setting_for(level, mult, batch), cap_h=S2.cap_hours(role, level, batch, K),
                wandb_deferred=defer, repro_of=repro_of)


def start_s2(p, role, level, mult, batch, K, job, plan=None, defer=False, rerun_of=None, env=None, cap_h=None,
             clock=CLOCK_Q, **kw):
    run, pip = s2_dir(p, role, level, mult, batch, K, job, rerun_of)
    plan_path, sha = plan if plan else (None, None)
    spec = S2.run_spec(p.ledger, role, level, mult, batch, K, plan_path, rerun_of)
    rid = S2.run_id(role, level, spec["mult"], batch, K, job)
    rec = S2.start_record(p.ledger, role, level, mult, batch, K, job, "c0ffee", "NVIDIA H100 80GB HBM3",
                          cap_h or S2.cap_hours(role, level, batch, K, bool(rerun_of)), p.manifest,
                          {"torch": "2.14.0+cu130"}, pip, run, "node1",
                          env=env if env is not None else s2_env(p, spec, batch, K, run, rid), plan=plan_path,
                          plan_sha256=sha, rerun_of=rerun_of, defer_wandb=defer, gpu_clock_query=clock,
                          project=p.root, **kw)
    return S2.start(p.ledger, rec), rec


def write_outputs(rec, final=3.2791234567, last=None, groups=None):
    """What the copy writes: its Track 3 log, summary.json and hparams.json (the outputs finish reads)."""
    run, out, B, K = Path(rec["work_dir"]), Path(rec["sweep_out"]), rec["batch_tokens"], rec["train_steps"]
    steps = S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    if last is not None:
        steps = [s for s in steps if s <= last]
    T9.write_log(run, rec["code_file"], steps, total=K, final=final)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        finished=last is None, final_val_loss=final if last is None else None,
        shard_plan=dict(consumed_tokens=K * B, discarded_tokens=1000))))
    (out / "hparams.json").write_text(json.dumps(dict(
        setting=rec["setting"], batch_tokens=B, row=HP.hparams(rec["setting"], B)._asdict(), groups=groups or {},
        muonh_config=rec["muonh_config"], table_sha256="t", cbs_sha256="c")))
    (out / "metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=0, tokens=0, val_loss=10.8)) + "\n")
    (run / "gpu_memory.csv").write_text("t, 1024, 81559, 0\nt, 40123, 81559, 97\n")


def finish_s2(p, rec, final=3.2791234567, check="pass", **kw):
    write_outputs(rec, final=final)
    _, status = S2.finish(p.ledger, rec["run_id"], torchrun_exit=0, **kw)
    path = Path(rec["work_dir"]) / "s2_check.json"
    path.write_text(json.dumps(dict(verdict=check)))
    S2.record(p.ledger, rec["run_id"], check_exit=0 if check == "pass" else 1, check_path=str(path))
    return status


def test_3_run_ids_job_names_and_their_lengths():
    assert S2.run_id("lr", "0929", "0707", B1, K1, "50012345") == \
        "exp03-step5-muonh-s2_lr_mu0929_x0707_B524288_K3250_j50012345"
    assert S2.run_id("sweep", "0950", None, QUARTER, 13000, "7") == \
        "exp03-step5-muonh-s2_sweep_mu0950_B131072_K13000_j7"
    assert S2.run_id("repro", "0950", "1000", HALF, 5000, "7") == "exp03-step5-muonh-s2_repro_mu0950_B262144_K5000_j7"
    assert S2.job_name("lr", "0975", "1414", B1, K1) == "exp03-todo9-s2-lr-mu0975-x1414-B524288-K3250"
    assert S2.job_name("sweep", "0929", "0707", SIXTEEN, 204) == "exp03-todo9-s2-sweep-mu0929-B8388608-K204"
    assert S2.job_name("lr", "0950", "1000", B1, K1, rerun_of=S2.RUN1) == "exp03-todo9-s2-rerun1"
    assert S2.job_name("lr", "0950", "0707", B1, K1, rerun_of="x") == "exp03-todo9-s2-lr-mu0950-x0707-B524288-K3250"
    longest = [S2.run_id("lr", "0975", "2000", B1, K1, "999999999"),
               S2.run_id("sweep", "0975", None, EIGHTH, 144875, "999999999"),
               S2.run_id("repro", "0929", None, SIXTEEN, 1025, "999999999")]
    assert all(len(r) <= 64 for r in longest) and max(map(len, longest)) == 61
    for rid in longest:
        assert S2.parse_run_id(rid) is not None
        assert not ML.RUN_ID.match(rid) and not TL.RUN_ID.match(rid)
    for bad in [("lr", "0950", "0800", B1, K1), ("sweep", "0951", None, B1, 10), ("lr", "0950", "0707", 32768, K1),
                ("repro", "0929", None, B1, 0), ("timing", "0929", None, B1, 10)]:
        with pytest.raises(L.LedgerError):
            S2.run_id(*bad, "1")
    lrs = {S2.job_name("lr", "0929", m, B1, K1) for m in S2.LR_MULTS}
    a7s = {S2.job_name("repro", "0950", "1000", HALF, k) for k in (5000, 8000)}
    assert len(lrs) == 3 and len(a7s) == 2


def test_3_the_globs_and_patterns_of_stage_0_and_the_time_job_never_meet_stage_2(project):
    make_run1(project)
    _, rec = start_s2(project, "lr", "0929", "0707", B1, K1, "11")
    finish_s2(project, rec)
    TL_rec = dict(run_id=TL.run_id(B1, "12"), experiment="exp03", todo="todo9", stage="time", role_name="timing")
    (project.ledger / f"{TL_rec['run_id']}.json").write_text(json.dumps(TL_rec))
    assert [r["run_id"] for r in S2.load_all(project.ledger)] == [rec["run_id"]]
    assert [r["run_id"] for r in ML.load_all(project.ledger)] == [S2.RUN1] and TL.load_all(project.ledger) == [TL_rec]
    assert not any(project.ledger.glob(f"{ML.GROUP_S0}_*_j11.json"))
    with pytest.raises(L.LedgerError, match="not a stage-2 run_id"):
        S2.ledger_path(project.ledger, S2.RUN1)


def test_3_start_writes_the_fields_of_sec_5(project):
    path, rec = start_s2(project, "lr", "0950", "0707", B1, K1, "21")
    got = L.read_ledger(path)
    assert (got["role"], got["role_name"], got["method"], got["setting"], got["wandb_group"]) == (
        "step5_muonh_s2_lr", "lr", "muonh_s2", "s2_mu0950_x0707", "exp03-step5-muonh-s2")
    assert (got["experiment"], got["todo"], got["stage"], got["level"], got["level_name"]) == (
        "exp03", "todo9", "s2", 0.95, "0950")
    assert got["lr_mult"] == dict(name="0707", value=math.sqrt(0.5))
    assert (got["horizon_ot"], got["seed_role"], got["seed"], got["batch_tokens"], got["train_steps"]) == (
        "sweep_K3250", "dev", "torch_default", B1, K1)
    assert got["save_steps"] == HP.save_steps(K1) and got["save_dir"] == str(project.root / "checkpoints" /
                                                                             rec["run_id"])
    assert got["muonh_config"] == dict(setting="s2_mu0950_x0707", probe="grid", train_cbs="grid", ns="off",
                                       cbs_steps=[], determinism="keep")
    assert got["sweep_config"]["record"] is True and got["sweep_config"]["eval_tokens"] == 65536000
    assert sorted(got["code_sha256"]) == sorted(S2.CODE_FILES_S2)
    assert "scripts/track3_muonh_check.py" in got["code_sha256"]  # revision 1 item 5: s2_check imports it
    assert sorted(got["recorded_sha256"]) == sorted(S2.RECORDED_FILES_S2)
    assert (got["plan_path"], got["plan_sha256"], got["repro_of"], got["rerun_of"], got["retry_of"]) == (None,) * 5
    assert got["wandb_deferred"] is False and got["gpu_extra_fields"] == dict(
        added=False, clock_query=CLOCK_Q, extra_fields=[], tried=[])
    assert got["hard_gpu_hour_cap"] == 3 and got["estimated_gpu_hours"] == round(
        float(S2.run_seconds("lr", "0950", B1, K1)) / 3600, 3)
    assert got["job_name"] == "exp03-todo9-s2-lr-mu0950-x0707-B524288-K3250"
    assert len(got["reserved_shards"]) == 8 and got["status"] == "running" and got["diverged"] is None
    _, rec = start_s2(project, "lr", "0929", "1000", B1, K1, "22", clock=CLOCK_Q + ",power.limit,"
                      "clocks_throttle_reasons.active", gpu_tried=["clocks_event_reasons.active:not accepted",
                                                                  "clocks_throttle_reasons.active:ok"])
    assert rec["muonh_config"]["ns"] == "grid" and rec["muonh_config"]["probe"] == "off"
    assert rec["gpu_extra_fields"]["added"] is True and rec["gpu_extra_fields"]["extra_fields"] == [
        "power.limit", "clocks_throttle_reasons.active"]


def test_3_start_refuses_what_is_not_sec_4(project):
    p = project
    for args, msg in [(("lr", "0950", "1000", B1, K1), "is run 1"),
                      (("lr", "0929", "0707", B1, 3000), "an lr run is B 524288, K 3250"),
                      (("lr", "0929", "0707", QUARTER, K1), "an lr run is B 524288"),
                      (("sweep", "0929", "0707", QUARTER, 13000), "needs --plan")]:
        with pytest.raises(L.LedgerError, match=msg):
            start_s2(p, *args, "31")
    run, _ = s2_dir(p, "lr", "0929", "0707", B1, K1, "32")
    spec = S2.run_spec(p.ledger, "lr", "0929", "0707", B1, K1)
    rid = S2.run_id("lr", "0929", "0707", B1, K1, "32")
    good = s2_env(p, spec, B1, K1, run, rid)
    for change in [dict(MUONH_PROBE="grid", MUONH_TRAIN_CBS="grid", MUONH_NS="off"), dict(SWEEP_RECORD="0"),
                   dict(MUONH_CBS_DETERMINISM="strict"), dict(MUONH_SETTING="s2_mu0929_x1000"),
                   dict(SWEEP_SAVE_DIR=str(p.root / "elsewhere" / rid)), dict(SWEEP_EVAL_TOKENS="65536")]:
        with pytest.raises(L.LedgerError):
            start_s2(p, "lr", "0929", "0707", B1, K1, "32", env=dict(good, **change))
    with pytest.raises(L.LedgerError, match="time limit"):
        start_s2(p, "lr", "0929", "0707", B1, K1, "32", cap_h=3)
    with pytest.raises(L.LedgerError, match="an lr run at 1x is sent to W&B"):
        start_s2(p, "lr", "0929", "0707", B1, K1, "32", defer=True)
    with pytest.raises(L.LedgerError, match="does not start with"):
        start_s2(p, "lr", "0929", "0707", B1, K1, "32", clock="timestamp,clocks.sm")
    assert list(p.ledger.iterdir()) == []


def test_3_sweep_and_repro_start_only_from_the_plans_list(project):
    p = project
    plan = plan_file(p.tmp, [entry("sweep", "0950", "1000", QUARTER, 13000),
                             entry("repro", "0950", "1000", HALF, 6500, repro_of=S2.RUN1.replace("s0", "s0"))])
    path, rec = start_s2(p, "sweep", "0950", None, QUARTER, 13000, "41", plan=plan, defer=True)
    got = L.read_ledger(path)
    assert (got["setting"], got["method"], got["lr_mult"]["name"], got["plan_path"], got["plan_sha256"]) == (
        "dang", "muonh_dang_tuned", "1000", str(plan[0]), plan[1])
    assert got["muonh_config"] == dict(setting="dang", probe="off", train_cbs="off", ns="off", cbs_steps=[],
                                       determinism="keep")
    assert got["save_steps"] is None and got["wandb_deferred"] is True
    _, rec = start_s2(p, "repro", "0950", None, HALF, 6500, "42", plan=plan, defer=True)
    assert (rec["setting"], rec["method"], rec["seed_role"], rec["repro_of"]) == (
        "dang_interp", "muonh_dang_interp", "repro", S2.RUN1)
    for args, msg in [(("sweep", "0950", None, QUARTER, 12000), "0 entries"),
                      (("sweep", "0929", None, QUARTER, 13000), "0 entries"),
                      (("repro", "0950", None, QUARTER, 13000), "0 entries")]:
        with pytest.raises(L.LedgerError, match=msg):
            start_s2(p, *args, "43", plan=plan, defer=True)
    with pytest.raises(L.LedgerError, match="the plan defers W&B"):
        start_s2(p, "sweep", "0950", None, QUARTER, 13000, "44", plan=plan, defer=False)
    with pytest.raises(L.LedgerError, match="SHA-256"):
        start_s2(p, "sweep", "0950", None, QUARTER, 13000, "45", plan=(plan[0], "0" * 64), defer=True)
    bad = plan_file(p.tmp, [entry("sweep", "0950", "1000", QUARTER, 13000, setting="s2_mu0950_x1000")], "bad.json")
    with pytest.raises(L.LedgerError, match="is dang"):
        start_s2(p, "sweep", "0950", None, QUARTER, 13000, "46", plan=bad, defer=True)


def test_3_a_closed_key_is_never_written(project):
    _, rec = start_s2(project, "lr", "0929", "0707", B1, K1, "51")
    write_outputs(rec, groups={"muonh_g0": {"note": f"x {MARK}"}})
    with pytest.raises(L.LedgerError, match="closed fields"):
        S2.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    assert L.read_ledger(project.ledger / f"{rec['run_id']}.json")["status"] == "running"
    with pytest.raises(L.LedgerError, match="closed fields"):
        ML.write(project.ledger / "x.json", dict(rec, hparams=dict(estimates=1.0)))


def test_3_finish_statuses_hparams_match_diverged_and_not_started(project):
    p = project
    path, rec = start_s2(p, "lr", "0929", "0707", B1, K1, "61")
    assert finish_s2(p, rec) == "complete"
    got = L.read_ledger(path)
    assert (got["hparams_match"], got["diverged"], got["consumed_tokens"], got["final_val_loss_full"]) == (
        True, False, K1 * B1, 3.2791234567)
    path, rec = start_s2(p, "lr", "0929", "1000", B1, K1, "62")
    assert finish_s2(p, rec, final=float("nan")) == "failed"
    got = L.read_ledger(path)
    assert (got["status_detail"], got["diverged"]) == ("diverged", True)
    path, rec = start_s2(p, "lr", "0929", "1414", B1, K1, "63")
    write_outputs(rec, last=1625)
    assert S2.finish(p.ledger, rec["run_id"], torchrun_exit=143, stopped_cap=True)[1] == "stopped"
    assert L.read_ledger(path)["diverged"] is False
    path, rec = start_s2(p, "lr", "0975", "1414", B1, K1, "64")
    assert S2.finish(p.ledger, rec["run_id"], not_started=True)[1] == "stopped"
    got = L.read_ledger(path)
    assert (got["status_detail"], got["status_note"], got["torchrun_exit_code"]) == ("not_started", S2.NOT_STARTED,
                                                                                      None)
    path, rec = start_s2(p, "lr", "0975", "0707", B1, K1, "65")
    (Path(rec["work_dir"]) / "console.txt").write_text("")
    with pytest.raises(L.LedgerError, match="the copy was started"):
        S2.finish(p.ledger, rec["run_id"], not_started=True)
    with pytest.raises(L.LedgerError, match="--torchrun-exit is required"):
        S2.finish(p.ledger, rec["run_id"])
    assert S2.finish(p.ledger, rec["run_id"], by_hand=True)[1] == "stopped"
    write_outputs(start_s2(p, "lr", "0975", "1000", B1, K1, "66")[1])
    other = HP.hparams("s2_mu0975_x1414", B1)._asdict()
    out = Path(L.read_ledger(p.ledger / f"{S2.run_id('lr', '0975', '1000', B1, K1, '66')}.json")["sweep_out"])
    used = json.loads((out / "hparams.json").read_text())
    (out / "hparams.json").write_text(json.dumps(dict(used, row=other)))
    S2.finish(p.ledger, S2.run_id("lr", "0975", "1000", B1, K1, "66"), torchrun_exit=0)
    assert L.read_ledger(p.ledger / f"{S2.run_id('lr', '0975', '1000', B1, K1, '66')}.json")["hparams_match"] is False


def test_3_precheck(project, monkeypatch):
    p = project
    args = ("lr", "0929", "0707", B1, K1)
    assert S2.precheck(p.ledger, *args)[-1].startswith("no complete, running, failed or stopped")
    _, rec = start_s2(p, *args, "71")
    with pytest.raises(L.LedgerError, match="is running"):
        S2.precheck(p.ledger, *args)
    write_outputs(rec, last=125)
    S2.finish(p.ledger, rec["run_id"], torchrun_exit=1)
    with pytest.raises(L.LedgerError, match="retry 71"):
        S2.precheck(p.ledger, *args)
    with pytest.raises(L.LedgerError, match="retries the latest"):
        S2.precheck(p.ledger, *args, retry_of="70")
    assert S2.precheck(p.ledger, *args, retry_of="71")[-1].startswith("retry of job 71")
    _, rec = start_s2(p, *args, "72", retry_of="71")
    assert rec["retry_of"] == S2.run_id(*args, "71") and rec["retry_of_job"] == "71"
    finish_s2(p, rec)
    with pytest.raises(L.LedgerError, match="is complete in job 72"):
        S2.precheck(p.ledger, *args)
    # a diverged run is never retried (decision 46-9)
    args = ("lr", "0975", "1414", B1, K1)
    _, rec = start_s2(p, *args, "73")
    finish_s2(p, rec, final=float("inf"))
    for retry in (None, "73"):
        with pytest.raises(L.LedgerError, match="diverged"):
            S2.precheck(p.ledger, *args, retry_of=retry)
    # an invalid ledger is not counted; another code is refused
    S2.invalidate(p.ledger, S2.run_id(*args, "73"), "test")
    assert S2.precheck(p.ledger, *args)[-1].startswith("no complete")
    monkeypatch.setattr(S2, "code_files", lambda: dict(CODE, **{ML.COPY: "0" * 64}))
    with pytest.raises(L.LedgerError, match="the code differs"):
        S2.precheck(p.ledger, *args)
    monkeypatch.setattr(S2, "code_files", lambda: dict(CODE, **{"scripts/track3_muonh_check.py": "0" * 64}))
    with pytest.raises(L.LedgerError, match=r"the code differs .*track3_muonh_check\.py"):
        S2.precheck(p.ledger, *args)  # revision 1 item 5
    # a rerun is counted apart from its run
    monkeypatch.undo()
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: [])
    make_run1(p, blind_path=blind_output(p.root / "b.json", invalid=3))
    assert S2.precheck(p.ledger, "lr", "0950", "1000", B1, K1, rerun_of=S2.RUN1)[-1].startswith("no complete")


def test_3_reruns(project):
    p = project
    make_run1(p, blind_path=blind_output(p.root / "b1.json", invalid=3))
    path, rec = start_s2(p, "lr", "0950", "1000", B1, K1, "81", rerun_of=S2.RUN1)
    got = L.read_ledger(path)
    assert (got["setting"], got["rerun_of"], got["save_steps"], got["job_name"], got["hard_gpu_hour_cap"]) == (
        "dang", S2.RUN1, None, "exp03-todo9-s2-rerun1", 3)
    assert got["muonh_config"]["probe"] == "grid" and got["muonh_config"]["train_cbs"] == "grid"
    assert got["rerun_reason"].startswith(f"3 of 23 probe points of {S2.RUN1}")
    with pytest.raises(L.LedgerError, match="running"):
        start_s2(p, "lr", "0950", "1000", B1, K1, "82", rerun_of=S2.RUN1)
    make_run1(p, blind_path=blind_output(p.root / "b2.json", invalid=2))
    finish_s2(p, rec)
    with pytest.raises(L.LedgerError, match="not more than 2"):
        start_s2(p, "lr", "0950", "1000", B1, K1, "83", rerun_of=S2.RUN1)
    _, lr = start_s2(p, "lr", "0950", "1414", B1, K1, "84")
    finish_s2(p, lr)
    S2.record(p.ledger, lr["run_id"], blind_path=blind_output(p.root / "b3.json", invalid=5))
    _, rec = start_s2(p, "lr", "0950", "1414", B1, K1, "85", rerun_of=lr["run_id"])
    assert (rec["setting"], rec["save_steps"], rec["job_name"]) == (
        "s2_mu0950_x1414", None, "exp03-todo9-s2-lr-mu0950-x1414-B524288-K3250")
    for mult, of, msg in [("0707", lr["run_id"], "is level 0950 x1414"), ("1000", "nothing", "neither run 1"),
                          ("1000", S2.run_id("lr", "0929", "1000", B1, K1, "9"), "neither run 1")]:
        with pytest.raises(L.LedgerError, match=msg):
            start_s2(p, "lr", "0950", mult, B1, K1, "86", rerun_of=of)


def cap_by_hand(role, level, batch, K, rerun=False):
    t = {QUARTER: Fraction("0.297"), HALF: Fraction("0.561"), B1: Fraction("1.096"), TWO: Fraction("2.159"),
         FOUR: Fraction("4.274")}
    t[EIGHTH] = t[QUARTER] ** 2 / t[HALF]
    t[EIGHT] = t[FOUR] ** 2 / t[TWO]
    t[SIXTEEN] = t[EIGHT] ** 2 / t[FOUR]
    T = K * t[batch] + 410 * Fraction(K * batch, 1_703_936_000)
    if role == "lr":
        T += 25 * (Fraction("57.5") + Fraction("20.4")) if level == "0950" else 25 * 10
        T += 0 if rerun else 8 * 4
    return math.ceil((Fraction(13, 10) * T + 900) / 3600)


def test_3_cap_h_is_the_formula_of_sec_8(capsys):
    for batch in S2.BATCHES:
        for K in (25, 204, 407, 813, 1625, 3250, 6500, 13000, 26000, 36175, 72375, 144875):
            for role, level in (("sweep", "0929"), ("repro", "0950")):
                assert S2.cap_hours(role, level, batch, K) == cap_by_hand(role, level, batch, K)
    for level in S2.LEVELS:
        for rerun in (False, True):
            assert S2.cap_hours("lr", level, B1, K1, rerun) == cap_by_hand("lr", level, B1, K1, rerun)
    # the reference of sec. 9 item 3: the base lr 3 h, the other lr 2 h, a first run 2 h, K_max 9 h and 4x 8 h
    assert (S2.cap_hours("lr", "0950", B1, K1), S2.cap_hours("lr", "0929", B1, K1)) == (3, 2)
    assert [S2.cap_hours("sweep", "0950", b, k) for b, k in ((QUARTER, 13000), (HALF, 6500), (TWO, 1625),
                                                            (FOUR, 813))] == [2, 2, 2, 2]
    assert [S2.cap_hours("sweep", "0950", b, k) for b, k in ((QUARTER, 72375), (HALF, 36175), (B1, 18050),
                                                            (TWO, 9025), (FOUR, 4450))] == [9, 9, 9, 9, 8]
    assert float(S2.T_STEP[EIGHTH]) == pytest.approx(0.157, abs=5e-4)
    assert float(S2.T_STEP[EIGHT]) == pytest.approx(8.461, abs=5e-4)
    assert float(S2.T_STEP[SIXTEEN]) == pytest.approx(16.75, abs=5e-3)
    assert S2.main(["cap-h", "--role", "lr", "--level", "0950", "--batch", str(B1), "--K", str(K1)]) == 0
    assert capsys.readouterr().out == "3\n"


def test_3_record_close_latest_add_note_and_invalidate(project, capsys):
    p = project
    _, rec = start_s2(p, "lr", "0929", "0707", B1, K1, "91")
    with pytest.raises(L.LedgerError, match="still running"):
        S2.record(p.ledger, rec["run_id"], check_exit=0)
    finish_s2(p, rec)
    with pytest.raises(L.LedgerError, match="written already"):
        S2.record(p.ledger, rec["run_id"], check_exit=1)
    out = Path(rec["sweep_out"])
    (out / "metrics.jsonl").write_text(json.dumps(dict(kind="grad", step=0, first_mb_sqsum={"g": float(f"1.{MARK}")}))
                                       + "\n")
    got = S2.close(p.ledger, rec["run_id"])
    assert Path(got["closed_path"]).name == "closed.tgz" and (out / "metrics.jsonl").exists()
    assert S2.latest(p.ledger, "lr", "0929", "0707", B1, K1)["job_id"] == "91"
    assert S2.latest(p.ledger, "lr", "0929", "0707", B1, K1, rerun=True) is None
    assert S2.add_note(p.ledger, rec["run_id"], "a note").endswith("a note")
    S2.invalidate(p.ledger, rec["run_id"], "a reason")
    assert p.tags == [rec["run_id"]] and S2.latest(p.ledger, "lr", "0929", "0707", B1, K1) is None
    capsys.readouterr()
    assert S2.main(["job-info", "--job-id", "91", "--ledger-dir", str(p.ledger)]) == 0
    words = capsys.readouterr().out.split()
    assert words[:9] == [rec["run_id"], "lr", "0929", "0707", str(B1), str(K1), "complete", "invalid", "-"]


def test_3_status_shows_no_val_loss(project, capsys):
    p = project
    plan = plan_file(p.tmp, [entry("sweep", "0950", "1000", QUARTER, 13000)])
    _, rec = start_s2(p, "sweep", "0950", None, QUARTER, 13000, "101", plan=plan, defer=True)
    finish_s2(p, rec, final=marked(1))
    _, rec = start_s2(p, "lr", "0929", "0707", B1, K1, "102")
    finish_s2(p, rec, final=marked(2))
    _, rec = start_s2(p, "lr", "0929", "1000", B1, K1, "103")
    write_outputs(rec, final=float("nan"))
    S2.finish(p.ledger, rec["run_id"], torchrun_exit=1)
    S2.add_note(p.ledger, rec["run_id"], f"a note {MARK}")
    assert S2.main(["status", "--ledger-dir", str(p.ledger)]) == 0
    out = capsys.readouterr().out
    assert no_mark(out) and "val_loss" not in out
    lines = out.splitlines()
    assert lines[0].split() == list(S2.STATUS_COLUMNS) and len(lines) == 5
    assert lines[1].split()[:7] == [S2.run_id("sweep", "0950", None, QUARTER, 13000, "101"), "complete", "101",
                                    "0950", "1000", str(QUARTER), "13000"]
    assert lines[1].split()[-2:] == ["True", "False"] and lines[3].split()[-1] == "True"
    assert set(S2.status_rows(p.ledger)[0]) == set(S2.STATUS_COLUMNS)


def git(*args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def commit_1(text):
    """todo9.md before its first line starting with S2.COMMIT2 (all of it without one): the part commit 1 wrote, with
    the newlines as they are (spec 11-3b revision 2)."""
    lines = text.splitlines(keepends=True)
    return "".join(lines[:next((i for i, x in enumerate(lines) if x.startswith(S2.COMMIT2)), len(lines))])


TODO9_TEXT = commit_1((EXP / "todo" / "todo9.md").read_text())


def origin_repo(tmp, name="repo"):
    """A repository whose origin is a bare repository in tmp (no network); todo9.md is the one of commit 1."""
    bare, repo = tmp / f"{name}_origin.git", tmp / name
    git("init", "-q", "--bare", str(bare))
    git("init", "-q", str(repo))
    path = repo / S2.TODO9
    path.parent.mkdir(parents=True)
    path.write_text(TODO9_TEXT)
    git("-C", str(repo), "add", "-A")
    git("-C", str(repo), "commit", "-q", "-m", "commit 1")
    git("-C", str(repo), "remote", "add", "origin", str(bare))
    git("-C", str(repo), "push", "-q", "origin", "HEAD:main")
    git("-C", str(repo), "fetch", "-q", "origin")
    return repo


def push_heading(repo, heading):
    """A commit on origin/main only, pushed from another clone: the repository's tree and HEAD stay as they are."""
    bare = git("-C", str(repo), "remote", "get-url", "origin")
    clone = Path(str(repo) + f"_clone{len(heading)}_{time.monotonic_ns()}")
    git("clone", "-q", "-b", "main", bare, str(clone))
    path = clone / S2.TODO9
    path.write_text(path.read_text() + f"\n{heading} 中身\n")
    git("-C", str(clone), "commit", "-q", "-am", heading)
    git("-C", str(clone), "push", "-q", "origin", "HEAD:main")


COMMIT2 = "### 段階2 commit 2：段階3に効く守る選択"
COMMIT3 = "### 段階2 commit 3：72行列の合成の重み"


def test_3_upload_deferred_sends_nothing_before_commit_3(project, tmp_path):
    p = project
    repo = origin_repo(tmp_path)
    plan = plan_file(p.tmp, [entry("sweep", "0950", "1000", QUARTER, 13000)])
    _, rec = start_s2(p, "sweep", "0950", None, QUARTER, 13000, "111", plan=plan, defer=True)
    finish_s2(p, rec, final=marked())
    _, lr = start_s2(p, "lr", "0929", "0707", B1, K1, "112")
    finish_s2(p, lr)
    sent = []

    def upload(path, attach):
        sent.append((Path(path).name, [Path(a).name for a in attach]))
        led = L.read_ledger(path)
        L.write_ledger(Path(path), dict(led, wandb_status="ok"))
        return 0

    out = S2.upload_deferred(p.ledger, repo=repo, upload=upload)
    assert sent == [] and "nothing is sent" in out[0]
    (repo / S2.TODO9).write_text(TODO9_TEXT + f"\n{COMMIT3} 作業ツリーだけ\n")  # the working tree only
    assert S2.upload_deferred(p.ledger, repo=repo, upload=upload) and sent == []
    push_heading(repo, COMMIT3)
    assert S2.upload_deferred(p.ledger, repo=repo, dry_run=True, upload=upload)[1].startswith("DRY_RUN: would send")
    assert sent == []
    out = S2.upload_deferred(p.ledger, repo=repo, upload=upload)
    assert sent == [(f"{rec['run_id']}.json", ["s2_check.json"])] and out[-1].endswith("sent")
    got = L.read_ledger(p.ledger / f"{rec['run_id']}.json")
    assert got["wandb_deferred"] is False and got["wandb_deferred_sent_at"] and got["wandb_status"] == "ok"
    assert L.read_ledger(p.ledger / f"{lr['run_id']}.json")["wandb_deferred"] is False
    assert S2.upload_deferred(p.ledger, repo=repo, upload=upload)[-1] == "no ledger with wandb_deferred true"


def test_3_marks_come_from_origin_main_after_fetch_only(tmp_path):
    repo = origin_repo(tmp_path)
    head = git("-C", str(repo), "rev-parse", "origin/main")
    assert S2.origin_marks(repo) == dict(origin_main=head, commit2=False, commit3=False)
    (repo / S2.TODO9).write_text(TODO9_TEXT + f"\n{COMMIT2}\n{COMMIT3}\n")
    git("-C", str(repo), "commit", "-q", "-am", "local only")
    assert S2.origin_marks(repo)["commit2"] is False
    push_heading(repo, COMMIT2)
    assert S2.origin_marks(repo, fetch=False)["commit2"] is False  # not fetched yet
    marks = S2.origin_marks(repo)
    assert (marks["commit2"], marks["commit3"]) == (True, False) and marks["origin_main"] != head
    push_heading(repo, "#### 段階2 commit 3：見出しの段が違う")
    push_heading(repo, " ### 段階2 commit 3：行頭でない")
    assert S2.origin_marks(repo)["commit3"] is False
    git("-C", str(repo), "remote", "set-url", "origin", str(tmp_path / "nowhere.git"))
    with pytest.raises(L.LedgerError, match="git fetch origin failed"):
        S2.origin_marks(repo)


# ----------------------------------------------------------------------------- 5. the check of sec. 7

def copy_output(tmp, setting, B, K, saves=(), cooldowns=None, final=None):
    """SWEEP_OUT of a K-step run of the copy: hparams.json and the lr lines from the copy's own optimizer and
    set_hparams code, eval, grad (marker sums) and save lines and summary.json; a ledger of the run."""
    row = HP.hparams(setting, B)
    out = tmp / "sweep"
    out.mkdir(parents=True)
    optimizers = T37.build(T37.COPY, T37.Tiny(), row)
    ns = dict(dist=T37.FAKE_DIST, cfg=SimpleNamespace(batch_tokens=B, out=str(out)),
              ccfg=C.Config(setting, "off", "off", "off", (), "keep"), hp=row, track3_muonh_hparams=HP, sweep=S,
              cbs=C, optimizers=optimizers, os=os, json=json, print0=lambda x: None)
    exec(T37.between(T37.COPY, "    if dist.get_rank() == 0:\n        groups", "    save_steps = sweep.save_steps"), ns)
    if cooldowns is not None:
        for o in optimizers:
            for g in o.param_groups:
                g["cooldown_frac"] = cooldowns
    set_hparams = T37.set_hparams_of(T37.COPY, optimizers, K)
    final = marked(5) if final is None else final
    rows = []
    for s in range(K + 1):
        if s in S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS):
            rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=final if s == K else 4.0,
                             train_time_s=float(s)))
        if s in saves:
            path = tmp / "ckpt" / f"step{s:06d}.pt"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"s")
            rows.append(dict(kind="save", step=s, path=str(path), bytes=1, sha256=S.sha256_file(path), seconds=0.5))
        if s < K:
            set_hparams(s)
            rows.append(dict(kind="lr", step=s, lr=[[g["lr"] for g in o.param_groups] for o in optimizers]))
            if s in S.record_steps(B, K, S.DEFAULT_RECORD_TOKENS):
                rows.append(dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                                 first_mb_sqsum={"g": float(f"2.{MARK}")}, batch_sqsum={"g": float(f"3.{MARK}")},
                                 update_norm={"g": 0.5}, train_loss_first_mb=3.5, train_loss_batch=3.25))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = S.Config(B, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(out), tuple(saves), "x")
    import dataclasses
    (out / "summary.json").write_text(json.dumps(dict(
        finished=True, config=dataclasses.asdict(cfg), group_names=S.group_names(optimizers), final_val_loss=final,
        shard_plan=dict(consumed_tokens=K * B))))
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps(dict(setting=setting, batch_tokens=B, train_steps=K, save_steps=list(saves) or None,
                                      code_sha256={rel: S.sha256_file(REPO / rel)
                                                   for rel in (ML.TABLE_FILE, ML.CBS_FILE)})))
    return out, ledger


@pytest.mark.parametrize("setting, B, K, saves", [("s2_mu0929_x0707", B1, 80, (10, 80)),
                                                  ("s2_mu0950_x1000", EIGHTH, 60, ()),
                                                  ("s2_mu0975_x2000", SIXTEEN, 40, ()), ("dang_interp", HALF, 50, ())])
def test_5_the_check_passes_the_copys_own_records(tmp_path, capsys, setting, B, K, saves):
    out, ledger = copy_output(tmp_path, setting, B, K, saves)
    res = SC2.check(out, ledger)
    assert res["verdict"] == "pass", res["reasons"]
    assert (res["n_lr_lines"], res["grad_steps_match"], res["ledger_mismatches"]) == (K, True, [])
    assert SC2.main([str(out), "--ledger", str(ledger)]) == 0
    printed = capsys.readouterr()
    assert no_mark(printed.out, printed.err, json.dumps(res)) and '"val_loss":' not in printed.out


def test_5_the_check_catches_a_shared_cooldown_the_row_the_saves_and_the_ledger(tmp_path, capsys):
    out, ledger = copy_output(tmp_path / "a", "s2_mu0929_x0707", B1, 80, cooldowns=0.4)
    res = SC2.check(out, ledger)
    assert res["verdict"] == "fail" and res["first_lr_mismatch"]["group"] == "muonh_g0" and no_mark(json.dumps(res))
    out, ledger = copy_output(tmp_path / "b", "s2_mu0929_x0707", B1, 80, saves=(10, 80))
    rec = json.loads(ledger.read_text())
    for change in (dict(setting="s2_mu0929_x1000"), dict(batch_tokens=HALF), dict(train_steps=81),
                   dict(save_steps=[10, 40, 80]), dict(save_steps=None)):
        ledger.write_text(json.dumps(dict(rec, **change)))
        res = SC2.check(out, ledger)
        assert res["verdict"] == "fail" and no_mark(json.dumps(res)), change
    ledger.write_text(json.dumps(rec))
    (tmp_path / "b" / "ckpt" / "step000010.pt").write_bytes(b"other")
    assert "the saves of steps [10] are missing or differ from their lines" in SC2.check(out, ledger)["reasons"]
    out, ledger = copy_output(tmp_path / "c", "s2_mu0950_x1000", EIGHTH, 60, final=float("nan"))
    res = SC2.check(out, ledger)
    assert res["verdict"] == "fail" and res["val_loss_all_finite"] is False
    assert SC2.main([str(out), "--ledger", str(tmp_path / "missing.json")]) == 1
    assert "the ledger cannot be read" in capsys.readouterr().out


# ----------------------------------------------------------------------------- 4. the plan (sec. 6)

def fake_s2(p, role, level, mult, batch, K, job, L=3.29, status="complete", diverged=False, check="pass",
            invalid=False, **over):
    """A stage-2 ledger with the fields the plan reads (status, s2_check, hparams_match, the final val loss)."""
    rid = S2.run_id(role, level, mult, batch, K, job)
    work = p.root / "fake" / rid
    work.mkdir(parents=True, exist_ok=True)
    (work / "s2_check.json").write_text(json.dumps(dict(verdict=check)))
    rec = dict(run_id=rid, job_id=str(job), experiment="exp03", todo="todo9", stage="s2", role_name=role,
               level_name=level, level=S2.LEVELS[level], lr_mult=dict(name=mult, value=S2.MULTS[mult]),
               batch_tokens=batch, train_steps=K, setting=S2.setting_for(level, mult, batch), status=status,
               diverged=diverged, check_exit=0 if check == "pass" else 1, check_path=str(work / "s2_check.json"),
               hparams_match=True, final_val_loss_full=None if diverged else L,
               final_val_loss=None if diverged or L is None else round(L, 5), rerun_of=None, repro_of=None,
               code_sha256=CODE, manifest_sha256="m", pip_freeze_sha256="f")
    if invalid:
        rec["invalid"] = True
    rec.update(over)
    (p.ledger / f"{rid}.json").write_text(json.dumps(rec))
    return rec


def lr_runs(p, level, losses, job=200):
    """The 1x LR runs of a level: {mult: L, "diverged" or "running"}."""
    for i, (mult, L) in enumerate(losses.items()):
        if L == "diverged":
            fake_s2(p, "lr", level, mult, B1, K1, job + i, status="failed", diverged=True)
        elif L == "running":
            fake_s2(p, "lr", level, mult, B1, K1, job + i, status="running", L=None)
        else:
            fake_s2(p, "lr", level, mult, B1, K1, job + i, L=L)


@pytest.fixture
def setup(project, tmp_path):
    make_run1(project)
    return project, origin_repo(tmp_path)


def scenario(p, name):
    """Another ledger directory of the same $PROJECT, with run 1."""
    q = SimpleNamespace(**vars(p))
    q.ledger = p.root / name
    q.ledger.mkdir()
    make_run1(q)
    return q


def plan_of(p, repo, queue=None):
    return PL.evaluate(p.ledger, p.data, queue, repo=repo)


def level_of(plan, level):
    return next(x for x in plan["levels"] if x["level"] == level)


def rows_of(plan, level):
    return {r["batch_tokens"]: r for r in level_of(plan, level)["batches"] or []}


SELECTED = dict(base={"0707": 3.2800, "1414": 3.2790}, l0929={"0707": 3.2860, "1000": 3.2830, "1414": 3.2850},
                l0975={"0707": 3.2895, "1000": 3.2880, "1414": 3.2899})


def select_all(p):
    """LR runs that select x1 at every level (the base level's x1 is run 1)."""
    lr_runs(p, "0950", SELECTED["base"], job=300)
    lr_runs(p, "0929", SELECTED["l0929"], job=310)
    lr_runs(p, "0975", SELECTED["l0975"], job=320)


def test_4_the_lr_is_the_smallest_and_decision_31(setup):
    p, repo = setup
    plan = plan_of(p, repo)
    assert [level_of(plan, lv)["lr"]["state"] for lv in ("0929", "0950", "0975")] == ["wait"] * 3
    assert level_of(plan, "0950")["lr"]["candidates"][2] == dict(mult="1000", state="point", L=RUN1_L,
                                                                 run_id=S2.RUN1, job="49993242")
    lr_runs(p, "0950", {"0707": 3.2800, "1414": 3.2790})
    lr_runs(p, "0929", {"0707": 3.2750, "1000": 3.2800, "1414": 3.2900}, job=210)  # an edge, 0.005 below x1
    lr_runs(p, "0975", {"0707": 3.2790, "1000": 3.2805, "1414": 3.2850}, job=220)  # an edge, 0.0015 below x1
    plan = plan_of(p, repo)
    lr = level_of(plan, "0950")["lr"]
    assert (lr["state"], lr["selected"], lr["selected_run_id"], lr["selected_L"]) == ("selected", "1000", S2.RUN1,
                                                                                      RUN1_L)
    assert lr["delta_L_lr"] == 3.2790 - RUN1_L and lr["delta_ln_kstar"] == (3.2790 - RUN1_L) / 0.151338259857905
    lr = level_of(plan, "0929")["lr"]
    assert (lr["state"], lr["selected"], lr["outer"]) == ("expand", None, "0500")
    lr = level_of(plan, "0975")["lr"]
    assert (lr["state"], lr["selected"], lr["outer"]) == ("edge_flag", "0707", None) and "not widened" in lr["note"]
    assert plan["submit"] == []  # no commit 2 yet
    fake_s2(p, "lr", "0929", "0500", B1, K1, 230, status="running", L=None)
    assert level_of(plan_of(p, repo), "0929")["lr"]["state"] == "expand"
    fake_s2(p, "lr", "0929", "0500", B1, K1, 230, L=3.2760)
    lr = level_of(plan_of(p, repo), "0929")["lr"]
    assert (lr["state"], lr["selected"]) == ("selected", "0707") and lr["delta_L_lr"] == 3.2760 - 3.2750
    fake_s2(p, "lr", "0929", "0500", B1, K1, 231, L=3.2700, retry_of_job="230")  # the latest job replaces it
    lr = level_of(plan_of(p, repo), "0929")["lr"]
    assert (lr["state"], lr["selected"], lr["outer"]) == ("selected", "0500", "0500")
    assert "not widened again" in lr["note"]
    q = scenario(p, "tie")  # decision 50-1: the same loss to every digit picks the multiplier nearer x1
    lr_runs(q, "0929", {"0707": 3.2830, "1000": 3.2830, "1414": 3.2850})
    lr = level_of(plan_of(q, repo), "0929")["lr"]
    assert (lr["state"], lr["selected"], lr["delta_L_lr"]) == ("selected", "1000", 0.0)


def test_4_diverged_lrs_are_never_selected(setup):
    p, repo = setup
    q = scenario(p, "a")
    lr_runs(q, "0929", {"0707": 3.2850, "1000": 3.2830, "1414": "diverged"})
    lr_runs(q, "0975", {"0707": "diverged", "1000": "diverged", "1414": "diverged"}, job=210)
    lr_runs(q, "0950", {"0707": 3.2700, "1414": "diverged"}, job=220)
    plan = plan_of(q, repo)
    assert (level_of(plan, "0929")["lr"]["state"], level_of(plan, "0929")["lr"]["selected"]) == ("selected", "1000")
    assert level_of(plan, "0975")["lr"]["state"] == "all_diverged" and level_of(plan, "0975")["batches"] is None
    assert level_of(plan, "0950")["lr"]["state"] == "expand"  # 0.0074 below run 1
    # decision 47: x1/sqrt2 the smallest with x1 diverged widens once to x1/2; x sqrt2 the smallest stops and asks
    q = scenario(p, "b")
    lr_runs(q, "0929", {"0707": 3.2850, "1000": "diverged", "1414": 3.2860})
    lr_runs(q, "0975", {"0707": 3.2870, "1000": "diverged", "1414": 3.2860}, job=210)
    plan = plan_of(q, repo)
    lr = level_of(plan, "0929")["lr"]
    assert (lr["state"], lr["outer"], lr["selected"]) == ("expand", "0500", None)
    assert "x1 diverged (+inf, decision 47)" in lr["note"]
    lr = level_of(plan, "0975")["lr"]
    assert (lr["state"], lr["outer"]) == ("ask", None) and "decision 47" in lr["note"]
    fake_s2(q, "lr", "0929", "0500", B1, K1, 230, L=3.2900)
    lr = level_of(plan_of(q, repo), "0929")["lr"]
    assert (lr["state"], lr["selected"]) == ("selected", "0707") and "not widened again" in lr["note"]
    fake_s2(q, "lr", "0929", "0500", B1, K1, 231, status="failed", diverged=True)
    lr = level_of(plan_of(q, repo), "0929")["lr"]
    assert (lr["state"], lr["selected"], lr["delta_L_lr"]) == ("selected", "0707", 3.2860 - 3.2850)
    q = scenario(p, "c")
    lr_runs(q, "0929", {"0707": 3.2850, "1000": 3.2830, "1414": "running"})
    lr = level_of(plan_of(q, repo), "0929")["lr"]
    assert lr["state"] == "wait" and "is running" in lr["note"]
    queue = q.root / "queue.txt"
    queue.write_text("9 exp03-todo9-s2-lr-mu0975-x0707-B524288-K3250 PENDING 0:00 2:00:00\n")
    lr = level_of(plan_of(q, repo, queue), "0975")["lr"]
    assert lr["state"] == "wait" and "in the queue" in lr["note"]
    q = scenario(p, "d")
    lr_runs(q, "0929", {"0707": 3.2850, "1000": 3.2830, "1414": 3.2840}, job=200)
    fake_s2(q, "lr", "0929", "1414", B1, K1, 205, check="fail", L=3.2000)  # the latest, not a point: a stop condition
    lr = level_of(plan_of(q, repo), "0929")["lr"]
    assert lr["state"] == "wait" and "s2_check says fail" in lr["note"]


def test_4_run_1_counts_only_as_it_is(setup):
    p, repo = setup
    assert PL.run1_point(p.ledger, [])["L"] == RUN1_L
    make_run1(p, code_sha256={**{k: CODE[k] for k in S2.RUN1_SAME}, ML.TABLE_FILE: "f" * 64})  # the table only
    assert PL.run1_point(p.ledger, [])["run_id"] == S2.RUN1
    row = HP.hparams("dang", B1)._asdict()
    for change, msg in [(dict(hparams=dict(row=dict(row, adam_beta2=0.98))), "row is not"),
                        (dict(hparams=dict(row=dict(row, ref_val_loss=3.2773))), "row is not"),
                        (dict(code_sha256={**{k: CODE[k] for k in S2.RUN1_SAME}, ML.COPY: "0" * 64}), "SHA-256"),
                        (dict(status="failed"), "not complete"), (dict(check_exit=1), "check_exit"),
                        (dict(invalid=True), "invalid"), (dict(hparams_match=False), "hparams_match"),
                        (dict(final_val_loss=3.27745), "within 5e-6")]:
        make_run1(p, **change)
        with pytest.raises(PL.PlanError, match=msg):
            plan_of(p, repo)
    make_run1(p)
    fake_s2(p, "lr", "0929", "0707", B1, K1, 9, code_sha256=dict(CODE, **{ML.CBS_FILE: "0" * 64}))
    with pytest.raises(PL.PlanError, match="SHA-256 of"):
        plan_of(p, repo)  # run 1 against the stage-2 ledgers, whose Hooks differ
    q = scenario(p, "a")
    fake_s2(q, "lr", "0929", "0707", B1, K1, 9, manifest_sha256="other")
    fake_s2(q, "lr", "0929", "1000", B1, K1, 10)
    with pytest.raises(PL.PlanError, match="differ in manifest_sha256"):
        plan_of(q, repo)


GATED = ("final_val_loss_full", "final_val_loss")


class Guarded(dict):
    """A ledger whose final val loss may not be read (sec. 6: before commit 3). Revision 1 item 8: get and [] of the
    closed fields fail, and so does every way that would hand over all the values (items, values, dict(), {**},
    update, json.dumps, copy.copy, copy.deepcopy, .copy(), pickle, repr, str, ==) while a closed field is in it. Not
    caught: dict's own methods called on it (dict.get(rec, k), dict.items(rec), dict.__getitem__), which no subclass
    can see; iterating it gives its keys only."""

    def _fail(self, what):
        raise AssertionError(f"{dict.get(self, 'run_id')}: {what} read before commit 3")

    def _whole(self, what):
        if any(k in GATED for k in dict.keys(self)):
            self._fail(what)

    def __getitem__(self, k):
        if k in GATED:
            self._fail(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        if k in GATED:
            self._fail(k)
        return super().get(k, default)

    def __iter__(self):  # not dict's own: dict(), {**} and update() then go through keys() and __getitem__
        return super().__iter__()

    def items(self):
        self._whole("items()")
        return super().items()

    def values(self):
        self._whole("values()")
        return super().values()

    def copy(self):
        self._whole("copy()")
        return super().copy()

    def __reduce_ex__(self, protocol):  # copy.copy, copy.deepcopy, pickle
        self._whole("a copy")
        return super().__reduce_ex__(protocol)

    def __repr__(self):
        self._whole("repr()")
        return super().__repr__()

    __str__ = __repr__

    def __eq__(self, other):
        self._whole("==")
        return super().__eq__(other)

    __hash__ = None


def guard(monkeypatch, only=None):
    """Guarded ledgers of the runs whose losses are read only after commit 3, or of the run_ids in only."""
    load = S2.load_all

    def guarded(ledger_dir):
        def closed(r):
            return r["run_id"] in only if only is not None else (r["role_name"] in ("sweep", "repro")
                                                                 or r["batch_tokens"] != B1)
        return [Guarded(r) if closed(r) else r for r in load(ledger_dir)]
    monkeypatch.setattr(S2, "load_all", guarded)


def test_4_rev1_the_guard_fails_on_every_way_to_the_closed_fields():
    import copy
    import pickle
    g = Guarded(run_id="x", status="complete", final_val_loss_full=marked(), final_val_loss=round(marked(), 5))
    for name, read in [("get", lambda: g.get("final_val_loss_full")), ("[]", lambda: g["final_val_loss"]),
                       ("items", g.items), ("values", g.values), ("dict()", lambda: dict(g)), ("{**}", lambda: {**g}),
                       ("update", lambda: {}.update(g)), ("json.dumps", lambda: json.dumps(g)),
                       ("copy.copy", lambda: copy.copy(g)), ("copy.deepcopy", lambda: copy.deepcopy(g)),
                       (".copy()", g.copy), ("pickle", lambda: pickle.dumps(g)), ("repr", lambda: repr(g)),
                       ("str", lambda: str(g)), ("f-string", lambda: f"{g}"), ("==", lambda: g == {})]:
        with pytest.raises(AssertionError, match="read before commit 3"):
            read()
    assert (g.get("status"), g["run_id"], "final_val_loss" in g, len(g)) == ("complete", "x", True, 4)
    open_ = Guarded(run_id="y", status="complete")  # no closed field: every way works
    assert dict(open_) == {**open_} == json.loads(json.dumps(open_)) == {"run_id": "y", "status": "complete"}


def test_4_before_commit_3_no_gated_loss_is_read(setup, monkeypatch, capsys):
    p, repo = setup
    select_all(p)
    for i, b in enumerate((QUARTER, HALF, TWO, FOUR)):
        fake_s2(p, "sweep", "0950", "1000", b, HP.hparams(S2.setting_for("0950", "1000", b), b).ref_steps, 400 + i,
                L=marked(i))
    fake_s2(p, "sweep", "0950", "1000", B1, 3000, 410, L=marked(7))
    fake_s2(p, "repro", "0950", "1000", HALF, 6500, 411, L=marked(8))
    guard(monkeypatch)
    with pytest.raises(AssertionError, match="read before commit 3"):  # the guard works
        S2.valid(p.ledger)[-1].get("final_val_loss_full")
    for heading in (None, COMMIT2):
        if heading:
            push_heading(repo, heading)
        plan = plan_of(p, repo)
        assert no_mark(json.dumps(plan), "\n".join(PL.lines(plan)))
        rows = rows_of(plan, "0950")
        if heading is None:
            assert {r["state"] for r in rows.values()} == {"wait_commit2"} and plan["submit"] == []
        else:
            assert {b: r["state"] for b, r in rows.items()} == {b: "wait_commit3" for b in S2.INSIDE}
            assert rows[QUARTER]["runs"] == [dict(run_id=S2.run_id("sweep", "0950", None, QUARTER, 13000, 400),
                                                  job="400", K=13000, status="complete")]
            assert rows[QUARTER]["points"] is None and plan["display"] is None
    out = Path(p.root / "plan.json")
    marks = S2.origin_marks
    monkeypatch.setattr(S2, "origin_marks", lambda repo_=None, fetch=True: marks(repo, fetch))
    assert PL.main(["--ledger-dir", str(p.ledger), "--data-dir", str(p.data), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert no_mark(printed, out.read_text()) and "0950 1/4x B 131072: wait_commit3" in printed
    assert PL.main(["--ledger-dir", str(p.ledger), "--data-dir", str(p.data), "--out", str(out)]) == 1  # kept


def test_4_after_commit_2_the_first_runs_and_1xs_second(setup, monkeypatch):
    p, repo = setup
    select_all(p)
    (repo / S2.TODO9).write_text(TODO9_TEXT + f"\n{COMMIT2}\n")  # the working tree only: no effect
    plan = plan_of(p, repo)
    assert plan["commit2"] is False and plan["submit"] == []
    push_heading(repo, COMMIT2)
    called = []
    decide = TP.decide

    def watched(batch, points, kmax, beta1):
        assert points, f"decide() was called for B {batch} without a point"
        called.append((batch, [dict(x) for x in points]))
        return decide(batch, points, kmax, beta1)
    monkeypatch.setattr(TP, "decide", watched)
    plan = plan_of(p, repo)
    assert plan["commit2"] is True and plan["commit3"] is False
    for level, sel in (("0950", "1000"), ("0929", "1000"), ("0975", "1000")):
        rows = rows_of(plan, level)
        assert [(b, rows[b]["state"], rows[b]["next_k"]) for b in (QUARTER, HALF, TWO, FOUR)] == [
            (QUARTER, "next", 13000), (HALF, "next", 6500), (TWO, "next", 1625), (FOUR, "next", 813)]
        L = RUN1_L if level == "0950" else SELECTED["l" + level]["1000"]
        k, raw, _ = TP.next_k(K1, L, TP.TARGET + TP.MARGIN if L <= TP.TARGET else TP.TARGET - TP.MARGIN,
                              TP.BETA1_TODO8, 18050, [K1])
        assert (rows[B1]["state"], rows[B1]["next_k"], rows[B1]["beta"], rows[B1]["k_ref"]) == (
            "next", k, TP.BETA1_TODO8, K1) and k != TP.K_FIRST_1X
        assert rows[B1]["points"] == [dict(K=K1, L=L, run_id=S2.RUN1 if level == "0950" else
                                           S2.run_id("lr", level, "1000", B1, K1, 311 if level == "0929" else 321))]
    assert [b for b, _ in called] == [B1, B1, B1] and all(pts[0]["new"] for _, pts in called)
    assert len(plan["submit"]) == 15 and {e["role"] for e in plan["submit"]} == {"sweep"}
    e = next(e for e in plan["submit"] if (e["level"], e["batch_tokens"]) == ("0950", HALF))
    assert (e["setting"], e["mult"], e["train_steps"], e["cap_h"], e["wandb_deferred"], e["first"]) == (
        "dang_interp", "1000", 6500, 2, True, True)
    e = next(e for e in plan["submit"] if (e["level"], e["batch_tokens"]) == ("0929", FOUR))
    assert e["setting"] == "s2_mu0929_x1000"


def test_4_k_max_from_the_first_95_shards(setup, tmp_path):
    p, repo = setup
    plan = plan_of(p, repo)
    assert plan["constants"]["k_max"] == {str(b): k for b, k in zip(
        S2.BATCHES, (144875, 72375, 36175, 18050, 9025, 4450, 2175, 1025))}
    big = tmp_path / "big"
    big.mkdir()
    for k, n in enumerate(T37.REAL_COUNTS, 1):  # the reserved shards 96-103 hold ten times as much
        (big / f"fineweb_train_{k:06d}.bin").write_bytes(T9.header(n * (10 if k > 95 else 1)))
    assert PL.evaluate(p.ledger, big, repo=repo)["constants"]["k_max"] == plan["constants"]["k_max"]
    (big / "fineweb_train_000103.bin").unlink()
    with pytest.raises(PL.PlanError, match="102 train shards"):
        PL.evaluate(p.ledger, big, repo=repo)


def test_4_after_commit_3_the_k_rule_is_todo8s(setup):
    p, repo = setup
    select_all(p)
    push_heading(repo, COMMIT2)
    push_heading(repo, COMMIT3)
    fake_s2(p, "sweep", "0950", "1000", QUARTER, 13000, 500, L=3.2950)
    fake_s2(p, "sweep", "0950", "1000", TWO, 1625, 501, L=3.2950)
    fake_s2(p, "sweep", "0950", "1000", TWO, 2100, 502, L=3.2700)
    fake_s2(p, "sweep", "0929", "1000", FOUR, 813, 503, L=3.2950, status="failed", diverged=True)
    fake_s2(p, "sweep", "0975", "1000", FOUR, 813, 504, L=3.2950, status="stopped")
    plan = plan_of(p, repo)
    rows = rows_of(plan, "0950")
    beta1 = TP.beta_one8()
    want = TP.decide(QUARTER, [dict(K=13000, L=3.2950, run_id="x", new=True)], 72375, beta1)
    assert (rows[QUARTER]["state"], rows[QUARTER]["next_k"]) == ("next", want["next_k"]) and want["next_k"] == 14825
    want = TP.decide(TWO, [dict(K=1625, L=3.2950, run_id="a", new=True), dict(K=2100, L=3.2700, run_id="b", new=True)],
                     9025, beta1)
    assert rows[TWO]["state"] == want["state"] == "identified" and rows[TWO]["fit"] == want["fit"]
    assert [p_["job"] for p_ in rows[TWO]["points"]] == ["501", "502"]
    assert rows_of(plan, "0929")[FOUR]["state"] == "diverged"
    assert rows_of(plan, "0975")[FOUR]["state"] == "wait" and "retry 504" in rows_of(plan, "0975")[FOUR]["reason"]
    assert [x["job"] for x in level_of(plan, "0950")["points"]] == sorted(
        (x["job"] for x in level_of(plan, "0950")["points"]), key=int)
    fake_s2(p, "sweep", "0950", "1000", HALF, 6500, 505, L=3.2950, check="fail")
    assert rows_of(plan_of(p, repo), "0950")[HALF]["state"] == "wait"


def k_stars(r, k1):
    """K* of 1/4x .. 4x from K*(1) and the four ratios r of the pairs (1/4, 1/2), (1/2, 1), (1, 2), (2, 4)."""
    half = k1 / r[1]
    two = k1 * r[2]
    return {QUARTER: half / r[0], HALF: half, B1: k1, TWO: two, FOUR: two * r[3]}


BETA = -0.15
K1_STAR = K1 / math.exp((RUN1_L - TARGET_) / BETA) if (TARGET_ := 3.28) else None


def bracket(p, level, mult, batch, kstar, job):
    """Two runs on L = 3.28 + beta ln(K / K*), one above 3.28 and one below (1x: one above run 1, the LR point)."""
    ks = (round(kstar * 0.8), round(kstar * 1.25)) if batch != B1 else (2500,)
    for i, K in enumerate(ks):
        fake_s2(p, "sweep", level, mult, batch, K, job + i, L=3.28 + BETA * math.log(K / kstar))


def bracketed(p, repo, r, extra=()):
    lr_runs(p, "0950", SELECTED["base"], job=300)
    for i, (b, k) in enumerate(k_stars(r, K1_STAR).items()):
        bracket(p, "0950", "1000", b, k, 600 + 10 * i)
    for i, (b, k) in enumerate(extra):
        bracket(p, "0950", "1000", b, k, 700 + 10 * i)
    for heading in (COMMIT2, COMMIT3):
        push_heading(repo, heading)
    return plan_of(p, repo)


def fake_row(state, kstar=None, k_max=1000):
    return dict(state=state, fit=dict(kstar=kstar) if kstar else None, k_max=k_max)


def test_4_pairs_and_the_batches_outside():
    rows = {QUARTER: fake_row("identified", 1000), HALF: fake_row("identified", 500), B1: fake_row("identified", 250),
            TWO: fake_row("identified", 125), FOUR: fake_row("identified", 62.5)}
    assert [PL.pair(rows, lo, hi)["state"] for lo, hi in PL.PAIRS] == ["not_exceeds"] * 4
    assert PL.extras(rows) == {EIGHTH: ("not_added", "the first pair (1/4x) does not exceed"),
                               EIGHT: ("add", "no pair inside exceeds: b* above 4x is expected")}
    first = {**rows, HALF: fake_row("identified", 700)}
    assert PL.pair(first, QUARTER, HALF)["state"] == "exceeds"
    assert PL.extras(first)[EIGHTH][0] == "add" and PL.extras(first)[EIGHT][0] == "not_added"
    undecided = {**first, TWO: fake_row("unidentified")}
    assert PL.extras(undecided) == {EIGHTH: ("not_added", "an undecided pair inside 1/4x-4x"),
                                    EIGHT: ("not_added", "an undecided pair inside 1/4x-4x")}
    open_ = {**rows, TWO: fake_row("next")}
    assert PL.extras(open_) == {EIGHTH: ("not_added", "the first pair (1/4x) does not exceed"),
                                EIGHT: ("not_decided", "a pair inside is not final yet")}
    # the bounds of stream W 5.3-1
    assert PL.pair({1: fake_row("identified", 100), 2: fake_row("censored_above", k_max=70)}, 1, 2)["state"] == \
        "exceeds"
    assert PL.pair({1: fake_row("identified", 100), 2: fake_row("censored_above", k_max=50)}, 1, 2)["state"] == \
        "undecided"
    assert PL.pair({1: fake_row("censored_above", k_max=100), 2: fake_row("identified", 50)}, 1, 2)["state"] == \
        "not_exceeds"
    assert PL.pair({1: fake_row("censored_above", k_max=100), 2: fake_row("identified", 70)}, 1, 2)["state"] == \
        "undecided"
    for state in ("unfittable", "censored_below", "diverged", "unidentified"):  # decision 50-2, either side
        assert PL.pair({1: fake_row(state), 2: fake_row("identified", 50)}, 1, 2)["state"] == "undecided", state
        assert PL.pair({1: fake_row("identified", 100), 2: fake_row(state)}, 1, 2)["state"] == "undecided", state
        assert PL.pair({1: fake_row("censored_above", k_max=100), 2: fake_row(state)}, 1, 2)["state"] == "undecided"
    for state in ("next", "wait", "cannot_plan", "wait_commit3"):
        assert PL.pair({1: fake_row(state), 2: fake_row("identified", 50)}, 1, 2)["state"] == "open"


def test_4_8x_then_16x_when_no_pair_exceeds(setup):
    p, repo = setup
    plan = bracketed(p, repo, (0.5, 0.5, 0.5, 0.5))
    lv = level_of(plan, "0950")
    assert [x["state"] for x in lv["pairs"]] == ["not_exceeds"] * 4 + ["open"]  # (4x, 8x): 8x has no run yet
    assert {x["batch_tokens"]: x["decision"] for x in lv["extras"]} == {
        EIGHTH: "not_added", EIGHT: "add", SIXTEEN: "not_decided"}
    e = next(e for e in plan["submit"] if e["batch_tokens"] == EIGHT)
    assert (e["train_steps"], e["setting"], e["level"], e["first"]) == (407, "s2_mu0950_x1000", "0950", True)
    assert lv["a7"]["state"] == "not_decided"
    four = k_stars((0.5, 0.5, 0.5, 0.5), K1_STAR)[FOUR]
    bracket(p, "0950", "1000", EIGHT, four * 0.5, 800)
    plan = plan_of(p, repo)
    lv = level_of(plan, "0950")
    assert {x["batch_tokens"]: x["decision"] for x in lv["extras"]}[SIXTEEN] == "add"
    assert next(e for e in plan["submit"] if e["batch_tokens"] == SIXTEEN)["train_steps"] == 204
    bracket(p, "0950", "1000", SIXTEEN, four * 0.25, 810)
    lv = level_of(plan_of(p, repo), "0950")
    assert lv["a7"]["kind"] == "above" and lv["a7"]["batches"] == [TWO, FOUR]


def test_4_1_8x_when_the_first_pair_exceeds_and_none_when_undecided(setup):
    p, repo = setup
    q = scenario(p, "a")
    plan = bracketed(q, repo, (0.7, 0.5, 0.5, 0.5))
    assert {x["batch_tokens"]: x["decision"] for x in level_of(plan, "0950")["extras"]} == {
        EIGHTH: "add", EIGHT: "not_added", SIXTEEN: "not_added"}
    assert next(e for e in plan["submit"] if e["batch_tokens"] == EIGHTH)["train_steps"] == 26000
    quarter = k_stars((0.7, 0.5, 0.5, 0.5), K1_STAR)[QUARTER]
    bracket(q, "0950", "1000", EIGHTH, quarter / 0.7, 900)  # (1/8x, 1/4x) exceeds too: b* below 1/8x
    lv = level_of(plan_of(q, repo), "0950")
    assert (lv["a7"]["kind"], lv["a7"]["batches"]) == ("below", [QUARTER, HALF])
    q = scenario(p, "b")
    k = k_stars((0.5, 0.5, 0.5, 0.5), K1_STAR)
    lr_runs(q, "0950", SELECTED["base"], job=300)
    for i, b in enumerate((QUARTER, HALF, B1, FOUR)):
        bracket(q, "0950", "1000", b, k[b], 600 + 10 * i)
    for K, job in ((1625, 650), (2000, 651), (2500, 652), (3000, 653)):  # four runs above 3.28 only: unidentified
        fake_s2(q, "sweep", "0950", "1000", TWO, K, job, L=3.40)
    fake_s2(q, "sweep", "0950", "1000", TWO, 9025, 654, L=3.39)
    push_heading(repo, COMMIT2)
    push_heading(repo, COMMIT3)
    lv = level_of(plan_of(q, repo), "0950")
    assert rows_of(plan_of(q, repo), "0950")[TWO]["state"] == "censored_above"
    assert {x["batch_tokens"]: x["decision"] for x in lv["extras"]} == {
        EIGHTH: "not_added", EIGHT: "not_added", SIXTEEN: "not_added"}


def test_4_a7_picks_and_repro_is_no_point(setup):
    p, repo = setup
    pts = [dict(L=3.2850, job="9", K=1), dict(L=3.2850, job="7", K=2), dict(L=3.2900, job="1", K=3),
           dict(L=3.2790, job="8", K=4), dict(L=3.2700, job="2", K=5), dict(L=3.2800, job="6", K=6)]
    got = PL.nearest(pts)
    assert (got["above"]["job"], got["at_or_below"]["job"]) == ("7", "6")
    assert PL.nearest([dict(L=3.30, job="1", K=1)])["at_or_below"] is None
    plan = bracketed(p, repo, (0.5, 0.5, 0.7, 0.5))
    lv = level_of(plan, "0950")
    assert (lv["a7"]["kind"], lv["a7"]["pair"], lv["a7"]["batches"]) == ("crossing", "1", [HALF, B1])
    picks = lv["a7"]["picks"]
    assert [(x["batch_tokens"], x["side"], x["state"]) for x in picks] == [
        (HALF, "above", "next"), (HALF, "at_or_below", "next"), (B1, "above", "next"), (B1, "at_or_below", "next")]
    assert picks[3]["run_id"] == S2.RUN1 and picks[3]["setting"] == "dang" and picks[3]["K"] == K1
    repro = [e for e in plan["submit"] if e["role"] == "repro"]
    assert [(e["batch_tokens"], e["train_steps"], e["repro_of"]) for e in repro] == [
        (x["batch_tokens"], x["K"], x["run_id"]) for x in picks]
    assert all(e["setting"] == ("dang_interp" if e["batch_tokens"] == HALF else "dang") for e in repro)
    fake_s2(p, "repro", "0950", "1000", B1, K1, 990, L=3.2779, repro_of=S2.RUN1)
    queue = p.root / "queue.txt"
    queue.write_text(f"9 exp03-todo9-s2-repro-mu0950-B{HALF}-K{picks[0]['K']} PENDING 0:00 2:00:00\n")
    plan = plan_of(p, repo, queue)
    lv = level_of(plan, "0950")
    assert [x["state"] for x in lv["a7"]["picks"]] == ["wait", "next", "next", "complete"]
    assert [e["batch_tokens"] for e in plan["submit"] if e["role"] == "repro"] == [HALF, B1]
    assert lv["repro_points"] == [dict(run_id=S2.run_id("repro", "0950", None, B1, K1, 990), job="990", K=K1,
                                       batch_tokens=B1, repro_of=S2.RUN1, status="complete", L=3.2779,
                                       main_point=False)]
    assert all(x["run_id"] != lv["repro_points"][0]["run_id"] for x in lv["points"])
    assert [x["job"] for x in lv["points"]] == sorted((x["job"] for x in lv["points"]), key=int)
    undecided = {QUARTER: fake_row("identified", 1000), HALF: fake_row("unidentified"),
                 B1: fake_row("identified", 250), TWO: fake_row("identified", 200), FOUR: fake_row("identified", 100)}
    assert PL.crossing(undecided, set()) == dict(kind="undecided", pair="1/4", batches=[QUARTER, HALF])


def test_4_rev1_edge_flag_is_the_selected_lr(setup):
    """Decision 48 (revision 1 item 3): edge_flag's multiplier plans the first runs and is the rerun's run."""
    p, repo = setup
    lr_runs(p, "0950", {"0707": RUN1_L - 0.001, "1414": 3.2790}, job=300)
    edge = S2.run_id("lr", "0950", "0707", B1, K1, 300)
    rec = L.read_ledger(p.ledger / f"{edge}.json")  # the rerun reads the run's blind_check output from its ledger
    rec["blind_path"] = blind_output(p.root / "edge" / "blind_check.json", invalid=3)
    (p.ledger / f"{edge}.json").write_text(json.dumps(rec))
    push_heading(repo, COMMIT2)
    plan = plan_of(p, repo)
    lr = level_of(plan, "0950")["lr"]
    assert (lr["state"], lr["selected"], lr["selected_run_id"]) == ("edge_flag", "0707", edge)
    rows = rows_of(plan, "0950")
    assert [(rows[b]["state"], rows[b]["next_k"], rows[b]["setting"]) for b in (QUARTER, HALF, TWO, FOUR)] == [
        ("next", 13000, "s2_mu0950_x0707"), ("next", 6500, "s2_mu0950_x0707"), ("next", 1625, "s2_mu0950_x0707"),
        ("next", 813, "s2_mu0950_x0707")]
    assert rows[B1]["points"][0]["run_id"] == edge
    mult, lines = S2.rerun_check(plan, p.ledger, edge)
    assert mult == "0707" and "3 of 23 probe points" in lines[0]
    with pytest.raises(L.LedgerError, match="is not the selected LR run"):
        S2.rerun_check(plan, p.ledger, S2.RUN1)
    _, rerun = start_s2(p, "lr", "0950", "0707", B1, K1, "390", rerun_of=edge)
    assert (rerun["setting"], rerun["rerun_of"], rerun["save_steps"]) == ("s2_mu0950_x0707", edge, None)


def test_4_rev1_only_the_selected_rows_runs_are_points(setup, monkeypatch):
    """Revision 1 item 7: a sweep run of another setting of the level is counted, never read (before or after commit
    3), and no point."""
    p, repo = setup
    select_all(p)
    other = [fake_s2(p, "sweep", "0950", "0707", QUARTER, 13000, 500, L=marked(1))["run_id"],
             fake_s2(p, "sweep", "0950", "1414", B1, 3000, 501, L=marked(2))["run_id"]]
    fake_s2(p, "sweep", "0950", "1000", TWO, 1625, 502, L=3.2950)
    push_heading(repo, COMMIT2)
    load = S2.load_all
    for heading in (None, COMMIT3):
        if heading:
            push_heading(repo, heading)
            monkeypatch.setattr(S2, "load_all", load)
            guard(monkeypatch, only=other)  # after commit 3 the other settings' runs only
        else:
            guard(monkeypatch)
        plan = plan_of(p, repo)
        rows = rows_of(plan, "0950")
        assert [(rows[b]["n_runs"], rows[b]["n_other_setting_runs"]) for b in (QUARTER, B1, TWO)] == [
            (0, 1), (0, 1), (1, 0)]
        assert (rows[QUARTER]["state"], rows[QUARTER]["next_k"]) == ("next", 13000)
        assert rows[QUARTER]["runs"] == [] and no_mark(json.dumps(plan), "\n".join(PL.lines(plan)))
        assert "(+1 of another setting)" in "\n".join(PL.lines(plan))
    assert [x["run_id"] for x in rows[B1]["points"]] == [S2.RUN1] and rows[B1]["state"] == "next"
    assert rows[TWO]["state"] == "next" and rows[TWO]["points"][0]["L"] == 3.2950


def test_4_the_display_comes_after_commit_3_only(setup):
    p, repo = setup
    lr_runs(p, "0950", SELECTED["base"], job=300)
    fake_s2(p, "sweep", "0950", "1000", QUARTER, 13000, 500, L=3.2650)
    fake_s2(p, "sweep", "0950", "1000", HALF, 6500, 501, L=3.2700)
    fake_s2(p, "sweep", "0950", "1000", FOUR, 813, 502, L=3.3800)
    push_heading(repo, COMMIT2)
    assert plan_of(p, repo)["display"] is None
    push_heading(repo, COMMIT3)
    d = plan_of(p, repo)["display"]
    assert [(x["b"], x["K"], x["L"], x["dang"], x["verdict"]) for x in d["repro_check"]] == [
        ("1/4", 13000, 3.2650, 3.2629, "pass"), ("4", 813, 3.3800, 3.3715, "fail")]
    assert d["repro_check"][0]["abs_diff_over_sqrt2"] == abs(3.2650 - 3.2629) / math.sqrt(2)
    assert d["decision39"] == dict(L=3.2700, dang_128k=3.2629, dang_512k=3.2772, between=True)
    q = scenario(p, "a")
    plan = bracketed(q, repo, (0.5, 0.7, 0.5, 0.5))
    rob = next(x for x in plan["display"]["robustness"] if x["level"] == "0950")
    assert rob["kstar_1_over_quarter"] == pytest.approx(0.35) and rob["above_036"] is False
    assert rob["a_pair_exceeds"] is True and rob["mark"] is True
    first = {x["b"]: x for x in plan["display"]["first_length"]}
    assert first["1"]["kstar_over_first"] == pytest.approx(K1_STAR / K1) and first["1"]["mark"] is False


# ----------------------------------------------------------------------------- 6. the job and submit scripts (sec. 8)

S2_SCRIPTS = ["todo9_s2_run.sbatch", "todo9_s2_submit.sh"]
JOB = T9.JOB
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    *upload_track3_muonh_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
# The samplers' queries (-l) write lines with the query's number of fields and wait; the job's checks ask once without
# -l: the memory and clock queries (FAKE_SMI_MEMORY, FAKE_SMI_CLOCK), then the clock query with power.limit and a
# reason field (FAKE_SMI_EXTRA; FAKE_SMI_NO_EVENT=1: clocks_event_reasons.active is not a valid field).
FAKE_NVIDIA_SMI = """#!/bin/sh
case " $* " in
    *power.limit*" -l "*) printf 't, 1980, 45, 310.25, 700.00, 0x0000000000000004\\n'; exec sleep 600 ;;
    *clocks.sm*" -l "*) printf 't, 1980, 45, 310.25\\n'; exec sleep 600 ;;
    *memory.used*" -l "*) printf 't, 1024, 81559, 0\\nt, 40123, 81559, 97\\n'; exec sleep 600 ;;
    *clocks_event_reasons*)
        if [ -n "$FAKE_SMI_NO_EVENT" ]; then
            echo 'Field "clocks_event_reasons.active" is not a valid field to query.'; exit 2
        fi
        printf '%s\\n' "${FAKE_SMI_EXTRA:-2026/10/29 10:00:00.000, 1980, 45, 310.25, 700.00, 0x0000000000000004}" ;;
    *clocks_throttle_reasons*)
        printf '%s\\n' "${FAKE_SMI_EXTRA:-2026/10/29 10:00:00.000, 1980, 45, 310.25, 700.00, 0x0000000000000001}" ;;
    *clocks.sm*) printf '%s\\n' "${FAKE_SMI_CLOCK:-2026/10/29 10:00:00.000, 1980, 45, 310.25}" ;;
    *memory.used*) printf '%s\\n' "${FAKE_SMI_MEMORY:-2026/10/29 10:00:00.000, 1024, 81559, 0}" ;;
    *) echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15' ;;
esac
"""
FAKE_DATE = """#!/bin/sh
if [ -n "$FAKE_NOW" ]; then
    echo "$FAKE_NOW"
    exit 0
fi
exec /bin/date "$@"
"""
# torchrun --standalone --nproc_per_node=1 <copy>: what a run of the copy writes in its directory (the lr lines of #37's
# schedule with each group's cooldown, the grad lines with marker sums, the evals, the saves), its console (a marker
# line and the eval lines) and a line on stderr. FAKE_HANG=1 waits on a child after its first line, until a signal;
# FAKE_FAIL=1 ends with exit 1 before any eval.
FAKE_TORCHRUN = r'''#!REALPY
import json, os, subprocess, sys, time
from pathlib import Path
for name in ("gpu_memory.csv", "gpu_clock.csv"):
    for _ in range(100):
        if Path(name).exists() and Path(name).stat().st_size:
            break
        time.sleep(0.05)
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "MUONH_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\n")
script = Path(args[2])
sys.path.insert(0, str(script.parent))
import track3_muonh_check as MC
import track3_muonh_hparams as HP
import track3_sweep_check as SC
B, K = int(os.environ["SWEEP_BATCH_TOKENS"]), int(os.environ["SWEEP_TRAIN_STEPS"])
setting = os.environ["MUONH_SETTING"]
row = HP.hparams(setting, B)
final = float(os.environ.get("FAKE_FINAL", "3.3210123"))
I, R = 65536000, 13107200
saves = [int(x) for x in os.environ["SWEEP_SAVE_STEPS"].split(",")] if os.environ.get("SWEEP_SAVE_STEPS") else []
out = Path("sweep")
out.mkdir()
Path("logs").mkdir()
log = open("logs/0f0f.txt", "wb")
log.write(script.read_bytes() + b"\n" + ("=" * 100 + "\nRunning PyTorch fake\n" + "=" * 100 + "\n").encode())
print("console marker MARK", flush=True)
print("W1029 a warning on stderr", file=sys.stderr, flush=True)
if os.environ.get("FAKE_HANG") == "1":
    print("hang", flush=True)
    subprocess.Popen(["sleep", "600"]).wait()
    sys.exit(1)
if os.environ.get("FAKE_FAIL") == "1":  # a node failure before the first eval: the log has no line
    sys.exit(1)
initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar], [row.muon_lr]]
cool = [[row.aux_cooldown_frac] * 3, [row.matrix_cooldown_frac]]
evals, recs, rows = set(SC.eval_steps(B, K, I)), set(MC.record_steps(B, K, R)), []
for s in range(K + 1):
    if s in evals:
        v = final if s == K else 4.0
        line = f"step:{s}/{K} val_loss:{v:.5f} train_time:{s / 10:.3f}s step_avg:1.00ms"
        log.write((line + "\n").encode())
        print(line)
        rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=v, train_time_s=s / 10))
    if s in saves:
        path = Path(os.environ["SWEEP_SAVE_DIR"]) / f"step{s:06d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"save")
        rows.append(dict(kind="save", step=s, path=str(path), bytes=4, sha256=SC.sha256_file(path), seconds=0.1))
    if s < K:
        rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(v, s, K, c) for v, c in zip(g, cg)]
                                                for g, cg in zip(initial, cool)]))
        if s in recs:
            rows.append(dict(kind="grad", step=s, tokens=s * B, batch_tokens=B, first_mb_tokens=65536,
                             first_mb_sqsum={"g": float("2.MARK")}, batch_sqsum={"g": float("3.MARK")},
                             update_norm={"g": 0.5}, train_loss_first_mb=3.5, train_loss_batch=3.25))
log.close()
(out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
sha = lambda name: SC.sha256_file(script.parent / name)
(out / "hparams.json").write_text(json.dumps(dict(
    setting=setting, batch_tokens=B, row=row._asdict(), groups=MC.expected_groups(row),
    table_sha256=sha("track3_muonh_hparams.py"), cbs_sha256=sha("track3_sweep37_cbs.py"))))
(out / "summary.json").write_text(json.dumps(dict(
    finished=True, final_val_loss=final, group_names=MC.GROUP_NAMES, config=dict(
        batch_tokens=B, train_steps=K, eval_tokens=I, record_tokens=R, record=True, save_steps=saves),
    shard_plan=dict(consumed_tokens=K * B, discarded_tokens=1000))))
(out / "cbs_events.jsonl").write_text(json.dumps(dict(kind="radius", step=0, w_frob=[1.0] * 72)) + "\n")
(out / "cbs_summary.json").write_text(json.dumps(dict(finished=True, points={}, errors=[])))
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
'''.replace("REALPY", sys.executable).replace("MARK", MARK)


class S2Tree(T9.Tree):
    """test_todo9_s0's tree with stage 2's scripts, todo9.md (commit 1), TODO7's table (blind_check reads it), an
    origin that is a bare repository beside it, and stand-ins for torchrun, nvidia-smi, date and python (W&B uploads
    are noted, never sent)."""

    def __init__(self, tmp):
        super().__init__(tmp)
        d = self.repo / "experiments" / "exp03_track3_baseline"
        for name in S2_SCRIPTS:
            shutil.copy(EXP / name, d / name)
        (d / "results").mkdir()
        shutil.copy(EXP / "results" / "todo7_points.csv", d / "results" / "todo7_points.csv")
        (d / "todo").mkdir()
        (d / "todo" / "todo9.md").write_text(TODO9_TEXT)
        self.bare = tmp / "origin.git"
        git("-C", str(self.repo), "add", "-A")
        git("-C", str(self.repo), "commit", "-q", "-m", "stage 2")
        git("init", "-q", "--bare", str(self.bare))
        git("-C", str(self.repo), "remote", "add", "origin", str(self.bare))
        git("-C", str(self.repo), "push", "-q", "origin", "HEAD:main")
        envbin = self.project / "envs" / "soap" / "bin"
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI), (self.bin / "date", FAKE_DATE)):
            path.write_text(body)
            path.chmod(0o755)

    def origin_main(self):
        return git("--git-dir", str(self.bare), "rev-parse", "main")

    def push_heading(self, heading):
        push_heading(self.repo, heading)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def tree(tmp_path):
    return S2Tree(tmp_path)


def tree_project(tree, monkeypatch):
    p = T9.tree_project(tree, monkeypatch)
    make_run1(p)
    return p


NOW = "202610291500"
LR_JOB = "exp03-todo9-s2-lr-mu0950-x0707-B524288-K3250"
RUN_LR = dict(TODO9_S2_ROLE="lr", TODO9_S2_LEVEL="0950", TODO9_S2_MULT="0707", TODO9_S2_BATCH=str(B1),
              TODO9_S2_K=str(K1), CAP_H="3", FAKE_LIMIT="3:00:00", SLURM_JOB_NAME=LR_JOB, FAKE_DF_KB="100000000")
SWEEP_JOB = "exp03-todo9-s2-sweep-mu0950-B2097152-K813"


def run_sweep(tree, defer=True, name="sweep_plan.json"):
    """The settings of a sweep job at 4x (K 813, the base level's x1: dang) from a plan's submit list."""
    path = tree.project / name
    path.write_text(json.dumps(dict(submit=[entry("sweep", "0950", "1000", FOUR, 813, defer=defer)])))
    return dict(TODO9_S2_ROLE="sweep", TODO9_S2_LEVEL="0950", TODO9_S2_BATCH=str(FOUR), TODO9_S2_K="813",
                TODO9_S2_PLAN=str(path), TODO9_S2_PLAN_SHA256=S.sha256_file(path),
                TODO9_S2_DEFER_WANDB="1" if defer else "", CAP_H="2", FAKE_LIMIT="2:00:00", SLURM_JOB_NAME=SWEEP_JOB)


@pytest.mark.parametrize("name", S2_SCRIPTS)
def test_6_bash_syntax_and_the_tree_check(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert 'WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)' in text
    assert "TOP=$(git rev-parse --show-toplevel)" in text
    if name.endswith(".sbatch"):
        lines = text.splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out", "unset CUBLAS_WORKSPACE_CONFIG",
                     '    case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac']:
            assert line in lines, line
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)


def test_6_the_copy_is_started_as_spec_11_3a_revision_1():
    code = (EXP / "todo9_s2_run.sbatch").read_text().splitlines()
    i = code.index('(cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") > "$RUN/console.txt" 2> "$RUN/stderr.txt" &')
    assert code[i + 1] == "PID=$!" and code[i + 3] == '[ "$STOPPED" = 0 ] || send_term'
    assert not any("2>&1 &" in x or "| tee" in x for x in code)
    assert '"${START[@]}"' in code and code[code.index('"${START[@]}"') + 1] == \
        '[ "$STOPPED" = 0 ] || not_started  # USR1 during the start'
    send = code.index("send_term() {  # spec 11-3a revision 1 item 2: torchrun's children (the worker), or torchrun "
                      "itself while it has none")
    assert code[send + 3:send + 7] == ['    elif pkill -TERM -P "$PID"; then',
                                       '        echo "USR1: SIGTERM sent to the children of torchrun ($PID)"',
                                       "    else", '        echo "USR1: torchrun ($PID) has no child; SIGTERM sent to '
                                                   'torchrun"']


def test_6_sbatch_dry_run(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_s2_run.sbatch", **dict(RUN_LR, SLURM_JOB_NAME=None))
    assert res.returncode == 0, res.stdout + res.stderr
    out = res.stdout
    assert "DRY_RUN: nvidia-smi is not asked; the job asks --query-gpu=timestamp,memory.used,memory.total," \
           "utilization.gpu and --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw once each" in out
    start = T9.dry(out, "DRY_RUN: ledger:")[0]
    for words in ("start --role lr --level 0950 --batch 524288 --K 3250", "--mult 0707", "--defer-wandb ''",
                  "--gpu-clock-query \\<decided\\ at\\ the\\ job\\'s\\ start\\>", "--env MUONH_PROBE=grid",
                  "--env MUONH_TRAIN_CBS=grid", "--env MUONH_NS=off", "--env SWEEP_RECORD=1",
                  f"--env SWEEP_SAVE_DIR={tree.project}/checkpoints/{S2.run_id('lr', '0950', '0707', B1, K1, JOB)}"):
        assert words in start, words
    head, env, words = T9.env_words(T9.dry(out, "DRY_RUN: run lr:")[0])
    run = f"{tree.project}/runs/exp03/{LR_JOB}_j{JOB}/lr"
    assert head.split("cd ")[1] == run
    assert T9.dry(out, "DRY_RUN: run lr:")[0].endswith(f" > {run}/console.txt 2> {run}/stderr.txt &")
    assert {k: env[k] for k in ("SWEEP_BATCH_TOKENS", "SWEEP_TRAIN_STEPS", "SWEEP_RECORD", "MUONH_SETTING",
                                "MUONH_PROBE", "MUONH_TRAIN_CBS", "MUONH_NS", "MUONH_CBS_DETERMINISM",
                                "SWEEP_SAVE_STEPS")} == dict(
        SWEEP_BATCH_TOKENS=str(B1), SWEEP_TRAIN_STEPS=str(K1), SWEEP_RECORD="1", MUONH_SETTING="s2_mu0950_x0707",
        MUONH_PROBE="grid", MUONH_TRAIN_CBS="grid", MUONH_NS="off", MUONH_CBS_DETERMINISM="keep",
        SWEEP_SAVE_STEPS=",".join(map(str, HP.save_steps(K1))))
    assert "DRY_RUN: console: " in out and "copied into this log after torchrun" in out
    assert "scripts/upload_track3_muonh_wandb.py" in T9.dry(out, "DRY_RUN: W&B:")[0]
    assert "-l 30" in T9.dry(out, "DRY_RUN: gpu:")[0] and "-l 1 >" in T9.dry(out, "DRY_RUN: gpu:")[0]
    assert not any(tree.ledger.glob(f"{S2.GROUP}_*")) and not (tree.project / "runs").exists()
    res = tree.run("todo9_s2_run.sbatch", **dict(run_sweep(tree), SLURM_JOB_NAME=None))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "DRY_RUN: console: not copied into this log (TODO9_S2_DEFER_WANDB=1" in res.stdout
    assert "DRY_RUN: W&B: deferred" in res.stdout and "--defer-wandb 1" in T9.dry(res.stdout, "DRY_RUN: ledger:")[0]
    _, env, _ = T9.env_words(T9.dry(res.stdout, "DRY_RUN: run sweep:")[0])
    assert (env["MUONH_SETTING"], env["MUONH_PROBE"], env["MUONH_NS"], "SWEEP_SAVE_STEPS" in env) == (
        "dang", "off", "off", False)


def test_6_sbatch_refusals(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    for change, msg in [(dict(SLURM_JOB_NAME="exp03-todo9-s2-other"), "the job name is"),
                        (dict(SLURM_JOB_NAME=None), "the job name is ''"),
                        (dict(CAP_H="2", FAKE_LIMIT="2:00:00"), "spec 11-3b sec. 8 gives 3"),
                        (dict(TODO9_S2_MULT=""), "TODO9_S2_MULT is required"),
                        (dict(FAKE_SMI_CLOCK="2026/10/29 10:00:00.000, 1980, 45, [N/A]"), "did not give 4 fields"),
                        (dict(FAKE_SMI_MEMORY="No devices were found"), "did not give 4 fields"),
                        (dict(FAKE_DF_KB="1000"), "the 8 saves need more than")]:
        res = tree.run("todo9_s2_run.sbatch", dry=False, **dict(RUN_LR, **change))
        assert res.returncode == 1 and msg in res.stderr, (change, res.stdout + res.stderr)
        assert not (tree.project / "runs").exists() and not any(tree.ledger.glob(f"{S2.GROUP}_*"))
    res = tree.run("todo9_s2_run.sbatch", dry=False, **RUN_LR, PATH=T9T.path_without(tree, "pkill"))
    assert res.returncode == 1 and "pkill is not found" in res.stderr
    res = tree.run("todo9_s2_run.sbatch", dry=False, **dict(run_sweep(tree), TODO9_S2_PLAN_SHA256="0" * 64))
    assert res.returncode == 1 and "SHA-256" in res.stderr and not any(tree.ledger.glob(f"{S2.GROUP}_*"))


def ledger_of(tree, rid):
    return L.read_ledger(tree.ledger / f"{rid}.json")


def test_6_a_whole_lr_job(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_s2_run.sbatch", dry=False, **RUN_LR)
    assert res.returncode == 0, res.stdout + res.stderr
    rid = S2.run_id("lr", "0950", "0707", B1, K1, JOB)
    got = ledger_of(tree, rid)
    assert (got["status"], got["check_exit"], got["blind_exit"], got["hparams_match"], got["tree_clean_at_end"]) == (
        "complete", 0, 0, True, True)
    assert got["closed_sha256"] and got["wandb_deferred"] is False and len(got["saves"]) == 8
    assert got["gpu_extra_fields"] == dict(added=True, clock_query=CLOCK_Q + ",power.limit,clocks_event_reasons.active",
                                           extra_fields=["power.limit", "clocks_event_reasons.active"],
                                           tried=["clocks_event_reasons.active:ok"])
    run = tree.project / "runs" / "exp03" / f"{LR_JOB}_j{JOB}" / "lr"
    assert (run / "gpu_clock.csv").read_text().splitlines()[0].count(",") == 5
    assert (run / "gpu_memory.csv").read_text().splitlines()[0].count(",") == 3
    out = res.stdout.splitlines()
    i = out.index(f"----- {run}/console.txt")
    assert out[i + 1] == f"console marker {MARK}" and out[out.index(f"----- {run}/stderr.txt") + 1] == \
        "W1029 a warning on stderr"
    assert tree.lines("upload_calls.txt") == [f"upload scripts/upload_track3_muonh_wandb.py {tree.ledger}/{rid}.json "
                                              f"--attach {run}/s2_check.json"]
    call = json.loads(tree.lines("torchrun_calls.txt")[0])
    assert call["env"]["MUONH_SETTING"] == "s2_mu0950_x0707" and call["env"]["SWEEP_SAVE_DIR"].endswith(rid)


def test_6_a_deferred_sweep_job_shows_no_loss(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_s2_run.sbatch", dry=False, **run_sweep(tree), FAKE_SMI_NO_EVENT="1")
    assert res.returncode == 0, res.stdout + res.stderr
    assert no_mark(res.stdout, res.stderr) and "val_loss" not in res.stdout + res.stderr
    assert "(not opened until commit 3)" in res.stdout and "W&B: deferred until commit 3" in res.stdout
    assert tree.lines("upload_calls.txt") == []
    rid = S2.run_id("sweep", "0950", None, FOUR, 813, JOB)
    got = ledger_of(tree, rid)
    assert (got["status"], got["check_exit"], got["wandb_deferred"], got["setting"], got["save_steps"]) == (
        "complete", 0, True, "dang", None)
    assert got["gpu_extra_fields"]["tried"] == ["clocks_event_reasons.active:not accepted",
                                                "clocks_throttle_reasons.active:ok"]
    assert got["gpu_extra_fields"]["extra_fields"] == ["power.limit", "clocks_throttle_reasons.active"]
    run = tree.project / "runs" / "exp03" / f"{SWEEP_JOB}_j{JOB}" / "sweep"
    assert MARK in (run / "console.txt").read_text()  # kept in the run directory for after commit 3


def test_6_extra_gpu_fields_that_cannot_be_read_do_not_stop_the_job(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    for i, extra in enumerate(("2026/10/29 10:00:00.000, 1980, 45, 310.25, [N/A], 0x0000000000000004",
                               "2026/10/29 10:00:00.000, 1980, 45, 310.25, 700.00, Active")):
        env = dict(run_sweep(tree, defer=False, name=f"p{i}.json"), FAKE_SMI_EXTRA=extra, SLURM_JOB_ID=f"77{i}")
        res = tree.run("todo9_s2_run.sbatch", dry=False, **env)
        assert res.returncode == 0, res.stdout + res.stderr
        got = ledger_of(tree, S2.run_id("sweep", "0950", None, FOUR, 813, f"77{i}"))
        assert got["gpu_extra_fields"] == dict(added=False, clock_query=CLOCK_Q, extra_fields=[],
                                               tried=["clocks_event_reasons.active:not numbers and 0x"])
        S2.invalidate(tree.ledger, got["run_id"], "test: the next job runs the same B and K")


def test_6_usr1_stops_the_copy(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    env = tree.env(False, dict(run_sweep(tree), FAKE_HANG="1"))
    console = tree.project / "runs" / "exp03" / f"{SWEEP_JOB}_j{JOB}" / "sweep" / "console.txt"
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo9_s2_run.sbatch"], cwd=tree.repo,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.monotonic()
    while not (console.exists() and "hang" in console.read_text()):
        assert proc.poll() is None and time.monotonic() - t0 < 60, "the job did not get there"
        time.sleep(0.05)
    proc.send_signal(signal.SIGUSR1)
    out, err = proc.communicate(timeout=120)
    code = proc.returncode
    assert code == 1 and "USR1: SIGTERM sent to the children of torchrun" in out
    got = ledger_of(tree, S2.run_id("sweep", "0950", None, FOUR, 813, JOB))
    assert (got["status"], got["stopped_cap"]) == ("stopped", True)


def submit(tree, *args, dry=True, stdin="", **extra):
    env = dict(FAKE_NOW=NOW, FAKE_DF_KB="100000000")
    env.update(extra)
    return tree.run("todo9_s2_submit.sh", *args, dry=dry, stdin=stdin, **env)


def test_6_submit_lr_dry_run_and_its_refusals(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    res = submit(tree, "lr", "0950", "0707")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "HEAD's todo9.md has the stage-2 section (commit 1)" in res.stdout
    assert f"origin/main {tree.origin_main()}: commit 2 heading no, commit 3 heading no" in res.stdout
    assert f"DRY_RUN: sbatch --job-name={LR_JOB} --time=03:00:00 --export=ALL,TODO9_S2_ROLE=lr,TODO9_S2_LEVEL=0950," \
           "TODO9_S2_MULT=0707,TODO9_S2_BATCH=524288,TODO9_S2_K=3250,TODO9_S2_PLAN=,TODO9_S2_PLAN_SHA256=," \
           "TODO9_S2_DEFER_WANDB=,CAP_H=3,RETRY_OF=,TODO9_S2_RERUN_OF= " \
           "experiments/exp03_track3_baseline/todo9_s2_run.sbatch" in res.stdout.splitlines()
    assert "cost of stage 2: spent 0.00 SU (sacct, JobName exp03-todo9-s2-* but exp03-todo9-s2-rerun1) + queued " \
           "caps 0.00 SU + these jobs 6 SU = 6.00 SU (limit 300)" in res.stdout
    assert "date: 202610291500 America/New_York, before 2026-11-07 23:59 (decision 35)" in res.stdout
    assert "(1 now + 0 lr job(s) in the queue, 12 GB each)" in res.stdout and "CLAUDE.md 4.4 item 3" in res.stdout
    assert tree.calls() == []
    for args, msg in [(("lr", "0950", "1000"), "is run 1"), (("lr", "0951", "0707"), "the level is"),
                      (("lr", "0929", "0800"), "the multiplier is"),
                      (("lr", "0929", "0500"), "the plan says wait (outer -) for level 0929, not expand")]:
        res = submit(tree, *args)
        assert res.returncode == 1 and msg in res.stderr, (args, res.stderr)
    res = submit(tree, "lr", "0950", "0707", FAKE_NOW="202611080000")
    assert res.returncode == 1 and "after the last submission of stage 2" in res.stderr
    assert submit(tree, "lr", "0950", "0707", FAKE_NOW="202611072359").returncode == 0
    res = submit(tree, "lr", "0950", "0707", FAKE_DF_KB="11000000")
    assert res.returncode == 1 and "1 job(s) with saves now and 0 lr job(s) in the queue need more than" in res.stderr
    queue = f"11 exp03-todo9-s2-lr-mu0929-x0707-B524288-K3250 RUNNING 1:00 2:00:00\n12 {LR_JOB} PENDING 0:00 3:00:00"
    res = submit(tree, "lr", "0950", "0707", FAKE_QUEUE=queue)
    assert res.returncode == 1 and f"a job {LR_JOB} is in the queue" in res.stderr
    res = submit(tree, "lr", "0950", "1414", FAKE_QUEUE=queue, FAKE_DF_KB="35000000")
    assert res.returncode == 1 and "need more than 36000000000" in res.stderr
    sacct = "\n".join(["1|exp03-todo9-s2-lr-mu0929-x0707-B524288-K3250|146:00:00|billing=1,gres/gpu:h100-80=1",
                       "2|exp03-todo9-s2-rerun1|50:00:00|gres/gpu:h100-80=1",
                       "3|exp03-todo9-s0-dang|3:00:00|gres/gpu:h100-80=1"])
    res = submit(tree, "lr", "0950", "0707", FAKE_SACCT=sacct, FAKE_QUEUE=queue.splitlines()[0])
    assert res.returncode == 1 and "spent 292.00 SU (sacct, JobName exp03-todo9-s2-* but exp03-todo9-s2-rerun1) + " \
        "queued caps 4.00 SU + these jobs 6 SU = 302.00 SU" in res.stdout
    assert "above the stage-2 limit of 300 SU" in res.stderr
    lr_runs(p, "0929", {"0707": 3.2750, "1000": 3.2800, "1414": 3.2900})
    git("-C", str(tree.repo), "status", "--porcelain")
    res = submit(tree, "lr", "0929", "0500")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "TODO9_S2_LEVEL=0929,TODO9_S2_MULT=0500" in T9.dry(res.stdout, "DRY_RUN: sbatch")[0]
    assert not (tree.project / "runs" / "exp03" / "todo9_s2_plans").exists()  # DRY_RUN keeps no plan
    res = submit(tree, "lr", "0929", "2000")
    assert res.returncode == 1 and "not expand to x2000" in res.stderr
    # decision 47 (revision 1 item 2): x1 diverged, x1/sqrt2 the smallest: lr 0975 0500 passes; x sqrt2: it asks
    lr_runs(p, "0975", {"0707": 3.2850, "1000": "diverged", "1414": 3.2860}, job=260)
    res = submit(tree, "lr", "0975", "0500")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "TODO9_S2_LEVEL=0975,TODO9_S2_MULT=0500" in T9.dry(res.stdout, "DRY_RUN: sbatch")[0]
    assert submit(tree, "lr", "0975", "2000").returncode == 1
    fake_s2(p, "lr", "0975", "1414", B1, K1, 265, L=3.2800)  # now x sqrt2 is the smallest: ask, nothing passes
    for mult in ("0500", "2000"):
        res = submit(tree, "lr", "0975", mult)
        assert res.returncode == 1 and "the plan says ask" in res.stderr


def test_6_submit_refuses_without_commit_1_or_origin(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    todo = tree.repo / "experiments" / "exp03_track3_baseline" / "todo" / "todo9.md"
    todo.write_text(TODO9_TEXT.split("## 段階2：推定量の検証")[0])
    git("-C", str(tree.repo), "commit", "-q", "-am", "no stage 2")
    res = submit(tree, "lr", "0950", "0707")
    assert res.returncode == 1 and "HEAD's todo9.md has no stage-2 section" in res.stderr
    git("-C", str(tree.repo), "reset", "-q", "--hard", "HEAD~1")
    git("-C", str(tree.repo), "remote", "set-url", "origin", str(tree.tmp / "nowhere.git"))
    res = submit(tree, "lr", "0950", "0707")
    assert res.returncode == 1 and "git fetch origin failed; nothing is submitted" in res.stderr
    res = tree.run("todo9_s2_submit.sh", "lr", "0950", "0707", HOME=str(tree.tmp))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muonh" in res.stderr


@pytest.mark.parametrize("pad", [0, 1 << 20])
def test_6_submit_finds_the_stage_2_section_of_a_large_todo9_md(tree, monkeypatch, pad):
    # revision 3: grep -q stops at the first match, so git show piped into it failed under pipefail (SIGPIPE) once
    # todo9.md outgrew the pipe with the section near its front (origin/main's after commit 2). Whether the unpadded
    # file trips it depends on grep and the pipe (Bridges-2's did, the Mac's BSD grep did not); 1 MiB more always does.
    tree_project(tree, monkeypatch)
    text = (EXP / "todo" / "todo9.md").read_text() + "-\n" * (pad // 2)
    body = text.encode()
    assert body.index("\n## 段階2：推定量の検証".encode()) < 1 << 16 < len(body) - pad
    (tree.repo / S2.TODO9).write_text(text)
    git("-C", str(tree.repo), "commit", "-q", "-am", "origin/main's todo9.md")
    res = submit(tree, "lr", "0950", "0707")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "HEAD's todo9.md has the stage-2 section (commit 1)" in res.stdout


def test_6_submit_refuses_without_todo9_md_in_head(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    git("-C", str(tree.repo), "rm", "-q", S2.TODO9)
    git("-C", str(tree.repo), "commit", "-q", "-m", "no todo9.md")
    res = submit(tree, "lr", "0950", "0707")
    assert res.returncode == 1 and "HEAD's todo9.md has no stage-2 section" in res.stderr


def tree_plan(tree, entries, name="plan.json", origin=None, inputs=None, levels=()):
    path = tree.project / "plans" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(origin_main=origin or tree.origin_main(),
                                    inputs=inputs or S2.inputs_digest(tree.ledger), submit=entries,
                                    levels=list(levels))))
    return path


def test_6_submit_plan(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    entries = [entry("sweep", "0950", "1000", QUARTER, 13000), entry("sweep", "0929", "0707", B1, 4000)]
    res = submit(tree, "plan", str(tree_plan(tree, entries)))
    assert res.returncode == 1 and "### 段階2 commit 2：" in res.stderr and "after commit 2" in res.stderr
    tree.push_heading(COMMIT2)
    res = submit(tree, "plan", str(tree_plan(tree, entries, "p2.json")))
    assert res.returncode == 0, res.stdout + res.stderr
    cmds = T9.dry(res.stdout, "DRY_RUN: sbatch")
    plan = tree.project / "plans" / "p2.json"
    assert cmds == [
        f"DRY_RUN: sbatch --job-name=exp03-todo9-s2-sweep-mu0950-B131072-K13000 --time=02:00:00 --export=ALL,"
        f"TODO9_S2_ROLE=sweep,TODO9_S2_LEVEL=0950,TODO9_S2_MULT=,TODO9_S2_BATCH=131072,TODO9_S2_K=13000,"
        f"TODO9_S2_PLAN={plan.resolve()},TODO9_S2_PLAN_SHA256={S.sha256_file(plan)},TODO9_S2_DEFER_WANDB=1,CAP_H=2,"
        f"RETRY_OF=,TODO9_S2_RERUN_OF= experiments/exp03_track3_baseline/todo9_s2_run.sbatch",
        f"DRY_RUN: sbatch --job-name=exp03-todo9-s2-sweep-mu0929-B524288-K4000 --time=03:00:00 --export=ALL,"
        f"TODO9_S2_ROLE=sweep,TODO9_S2_LEVEL=0929,TODO9_S2_MULT=,TODO9_S2_BATCH=524288,TODO9_S2_K=4000,"
        f"TODO9_S2_PLAN={plan.resolve()},TODO9_S2_PLAN_SHA256={S.sha256_file(plan)},TODO9_S2_DEFER_WANDB=1,CAP_H=3,"
        f"RETRY_OF=,TODO9_S2_RERUN_OF= experiments/exp03_track3_baseline/todo9_s2_run.sbatch"]
    assert "W&B deferred until commit 3 and no console in its log" in res.stdout
    fake_s2(p, "lr", "0929", "0707", B1, K1, 55)  # a ledger after the plan
    res = submit(tree, "plan", str(plan))
    assert res.returncode == 1 and "changed after the plan was made" in res.stderr
    tree.push_heading(COMMIT3)
    res = submit(tree, "plan", str(tree_plan(tree, entries, "p3.json", origin="0" * 40)))
    assert res.returncode == 1 and "make the plan again" in res.stderr
    res = submit(tree, "plan", str(tree_plan(tree, entries, "p4.json")))
    assert res.returncode == 0 and all(",TODO9_S2_DEFER_WANDB=," in c for c in T9.dry(res.stdout, "DRY_RUN: sbatch"))
    res = submit(tree, "plan", str(tree_plan(tree, [], "p5.json")))
    assert res.returncode == 0 and "the plan has no run to submit" in res.stdout
    res = submit(tree, "plan", str(tree_plan(tree, entries, "p6.json")), dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stdout + res.stderr
    assert len(tree.calls()) == 2 and tree.calls()[0].startswith("--job-name=exp03-todo9-s2-sweep-mu0950-B131072")


def test_6_submit_rerun_counts_run_1s_with_stage_0(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    lr_runs(p, "0950", SELECTED["base"], job=300)
    res = submit(tree, "rerun", S2.RUN1)
    assert res.returncode == 1 and "not more than 2" in res.stderr
    make_run1(p, blind_path=blind_output(p.root / "b.json", invalid=3))
    res = submit(tree, "rerun", S2.RUN1, FAKE_SACCT="1|exp03-todo9-s0-dang|7:00:00|gres/gpu:h100-80=1")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "rerun of exp03-step5-muonh-s0_dang_B524288_K3250_j49993242: 3 of 23 probe points" in res.stdout
    assert T9.dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-s2-rerun1 --time=03:00:00 --export=ALL,TODO9_S2_ROLE=lr,"
        "TODO9_S2_LEVEL=0950,TODO9_S2_MULT=1000,TODO9_S2_BATCH=524288,TODO9_S2_K=3250,TODO9_S2_PLAN=,"
        f"TODO9_S2_PLAN_SHA256=,TODO9_S2_DEFER_WANDB=,CAP_H=3,RETRY_OF=,TODO9_S2_RERUN_OF={S2.RUN1} "
        "experiments/exp03_track3_baseline/todo9_s2_run.sbatch"]
    assert "these jobs 0 SU = 0.00 SU (limit 300)" in res.stdout
    assert "spent 14.00 SU (exp03-todo9-s0-* and exp03-todo9-s2-rerun1) + queued caps 0.00 SU + this job 6 SU = " \
           "20.00 SU (limit 20" in res.stdout and "free under" not in res.stdout
    res = submit(tree, "rerun", S2.RUN1, FAKE_SACCT="1|exp03-todo9-s0-dang|7:30:00|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "above stage 0's limit of 20 SU" in res.stderr
    res = submit(tree, "rerun", S2.run_id("lr", "0950", "0707", B1, K1, 300))
    assert res.returncode == 1 and "is not the selected LR run" in res.stderr


def test_6_submit_retry(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    fake_s2(p, "sweep", "0950", "1000", QUARTER, 13000, 77, status="failed", plan_path="/p.json",
            plan_sha256="a" * 64, wandb_deferred=True)
    fake_s2(p, "sweep", "0950", "1000", HALF, 6500, 78, status="failed", diverged=True)
    fake_s2(p, "lr", "0929", "0707", B1, K1, 79, status="stopped", wandb_deferred=False)
    res = submit(tree, "retry", "78")
    assert res.returncode == 1 and "diverged (a NaN or Inf val loss); it is not retried" in res.stderr
    tree.push_heading(COMMIT2)
    tree.push_heading(COMMIT3)
    res = submit(tree, "retry", "77")  # after commit 3: the job's deferral, not origin/main's (revision 1 item 1)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "with its plan and its W&B deferral (wandb_deferred true; revision 1 item 1)" in res.stdout
    assert T9.dry(res.stdout, "DRY_RUN: sbatch")[0].endswith(
        f"TODO9_S2_PLAN=/p.json,TODO9_S2_PLAN_SHA256={'a' * 64},TODO9_S2_DEFER_WANDB=1,CAP_H=2,RETRY_OF=77,"
        "TODO9_S2_RERUN_OF= experiments/exp03_track3_baseline/todo9_s2_run.sbatch")
    res = submit(tree, "retry", "79")
    assert res.returncode == 0 and ",TODO9_S2_DEFER_WANDB=,CAP_H=2,RETRY_OF=79," in T9.dry(res.stdout,
                                                                                         "DRY_RUN: sbatch")[0]
    assert submit(tree, "retry", "80").returncode == 1


def export_env(call):
    """The job's environment from the sbatch call the submit made: its name, time limit and --export."""
    words = call.split()
    name = next(w.split("=", 1)[1] for w in words if w.startswith("--job-name="))
    hours = next(w.split("=", 1)[1] for w in words if w.startswith("--time="))
    exported = next(w.split("=", 1)[1] for w in words if w.startswith("--export="))
    env = dict(x.split("=", 1) for x in exported.split(",")[1:])
    return dict(env, SLURM_JOB_NAME=name, FAKE_LIMIT=hours.lstrip("0") or "0:00:00")


def test_6_rev1_a_run_of_before_commit_3_retried_after_it(tree, monkeypatch):
    """Revision 1 item 1 (must): a sweep run submitted before commit 3 that failed is retried after commit 3; the
    submit passes, the job gets TODO9_S2_DEFER_WANDB=1 and the ledger's start passes."""
    p = tree_project(tree, monkeypatch)
    select = {"0707": 3.2800, "1414": 3.2790}
    lr_runs(p, "0950", select, job=300)
    tree.push_heading(COMMIT2)
    plan = tree.project / "plans" / "p.json"
    plan.parent.mkdir()
    res = subprocess.run([str(tree.project / "envs" / "soap" / "bin" / "python"), "scripts/track3_muonh_s2_plan.py",
                          "--ledger-dir", str(tree.ledger), "--data-dir", str(p.data), "--out", str(plan)],
                         cwd=tree.repo, env=tree.env(False, {}), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    res = submit(tree, "plan", str(plan), dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stdout + res.stderr
    first = next(c for c in tree.calls() if "TODO9_S2_BATCH=2097152," in c)
    env = export_env(first)
    assert env["TODO9_S2_DEFER_WANDB"] == "1" and env["TODO9_S2_K"] == "813"
    res = tree.run("todo9_s2_run.sbatch", dry=False, **env, SLURM_JOB_ID="5001", FAKE_FAIL="1")
    assert res.returncode == 1, res.stdout + res.stderr
    failed = ledger_of(tree, S2.run_id("sweep", "0950", None, FOUR, 813, "5001"))
    assert (failed["status"], failed["wandb_deferred"], failed["diverged"]) == ("failed", True, False)
    tree.push_heading(COMMIT3)
    fake_s2(p, "lr", "0929", "0707", B1, K1, 400)  # the ledgers have changed since the plan: retry does not mind
    res = submit(tree, "retry", "5001", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stdout + res.stderr
    env = export_env(tree.calls()[-1])
    assert (env["TODO9_S2_DEFER_WANDB"], env["RETRY_OF"], env["TODO9_S2_PLAN"]) == ("1", "5001", str(plan.resolve()))
    res = tree.run("todo9_s2_run.sbatch", dry=False, **env, SLURM_JOB_ID="5002")
    assert res.returncode == 0, res.stdout + res.stderr
    got = ledger_of(tree, S2.run_id("sweep", "0950", None, FOUR, 813, "5002"))
    assert (got["status"], got["retry_of_job"], got["wandb_deferred"], got["plan_sha256"]) == (
        "complete", "5001", True, S.sha256_file(plan))
    assert no_mark(res.stdout, res.stderr) and tree.lines("upload_calls.txt") == []


def test_6_rev1_the_plan_must_be_under_project(tree, monkeypatch, tmp_path):
    tree_project(tree, monkeypatch)
    tree.push_heading(COMMIT2)
    entries = [entry("sweep", "0950", "1000", QUARTER, 13000)]
    inside = tree_plan(tree, entries)
    outside = tree.tmp / "outside" / "plan.json"
    outside.parent.mkdir()
    shutil.copy(inside, outside)
    res = submit(tree, "plan", str(outside))
    assert res.returncode == 1 and "is not under $PROJECT" in res.stderr and tree.calls() == []
    link = tree.project / "plans_link"
    link.symlink_to(outside.parent)  # under $PROJECT by its name only: pwd -P resolves it
    res = submit(tree, "plan", str(link / "plan.json"))
    assert res.returncode == 1 and f"the plan {outside.resolve()} is not under $PROJECT" in res.stderr
    assert submit(tree, "plan", str(inside)).returncode == 0


def test_6_submit_upload_deferred(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = submit(tree, "upload-deferred")
    assert res.returncode == 0 and "nothing is sent (decision 46-6)" in res.stdout
    res = submit(tree, "upload-deferred", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.lines("upload_calls.txt") == []


# ----------------------------------------------------------------------------- 7. the copy of stream W's sec. 5

def test_7_the_copy_of_stream_ws_sec_5_is_byte_for_byte():
    readme = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:paper/paper_parts/v3/README_JA.md"],
                            capture_output=True, check=True).stdout
    assert hashlib.sha256(readme).hexdigest() == "3cecbcef1048d6c57864558d058a4e9235351a90e09154a40d4a78ec6d498a83"
    lines = readme.splitlines(keepends=True)
    start = next(i for i, x in enumerate(lines) if x.startswith(b"## 5."))
    end = next(i for i, x in enumerate(lines) if x.startswith(b"## 6.") and i > start)
    assert (EXP / "todo" / "todo9_s2_streamW_sec5.md").read_bytes() == b"".join(lines[start:end])


def check_commit_headings(text):
    """todo9.md's commit headings (spec 11-3b revision 4): commit 1's part has the stage-2 heading and neither commit
    heading; at most one of each, commit 3's only after commit 2's; no other heading of a commit inside either section
    (decision 49)."""
    whole, part = text.splitlines(), commit_1(text).splitlines()
    assert [sum(x.startswith("## 段階2：推定量の検証") for x in t) for t in (whole, part)] == [1, 1]
    assert not any(x.startswith((S2.COMMIT2, S2.COMMIT3)) for x in part)
    c2 = [i for i, x in enumerate(whole) if x.startswith(S2.COMMIT2)]
    c3 = [i for i, x in enumerate(whole) if x.startswith(S2.COMMIT3)]
    assert len(c2) <= 1 and len(c3) <= 1
    assert not c3 or (c2 and c2[0] < c3[0])  # commit 3 is added only after commit 2
    if c2:  # commit 2's section ends at commit 3's heading, or at the end
        assert not any(x.startswith("### 段階2 commit") for x in whole[c2[0] + 1:(c3 + [len(whole)])[0]])
    if c3:
        assert not any(x.startswith("### 段階2 commit") for x in whole[c3[0] + 1:])


def test_7_commit_1_has_no_heading_of_commit_2_or_3():
    check_commit_headings((EXP / "todo" / "todo9.md").read_text())
    assert S2.COMMIT2 == "### 段階2 commit 2：" and S2.COMMIT3 == "### 段階2 commit 3："


MADE_UP_1 = "## 段階0\n- 中身\n\n## 段階2：推定量の検証（RQ1・RQ2）\n- 中身\n"
MADE_UP_2 = f"\n{S2.COMMIT2}守る選択\n- 中身\n"
MADE_UP_3 = f"\n{S2.COMMIT3}合成の重み\n- 中身\n"


@pytest.mark.parametrize("text, ok", [
    pytest.param(MADE_UP_1, True, id="a-neither"),
    pytest.param(MADE_UP_1 + MADE_UP_2, True, id="b-commit-2-only"),
    pytest.param(MADE_UP_1 + MADE_UP_2 + MADE_UP_3, True, id="c-commit-3-after-commit-2"),
    pytest.param(MADE_UP_1 + MADE_UP_3 + MADE_UP_2, False, id="d-commit-3-before-commit-2"),
    pytest.param(MADE_UP_1 + MADE_UP_2 + MADE_UP_3 + MADE_UP_3, False, id="e-two-commit-3"),
    pytest.param(MADE_UP_1 + MADE_UP_2 + "\n### 段階2 commit 2の補足\n" + MADE_UP_3, False, id="f-another-in-commit-2"),
    pytest.param(MADE_UP_1 + MADE_UP_3, False, id="g-commit-3-only"),
    pytest.param(MADE_UP_1 + MADE_UP_2 + MADE_UP_3 + "\n### 段階2 commit 4：\n", False, id="h-another-in-commit-3")])
def test_7_the_commit_headings_on_made_up_todo9_md(text, ok):
    if ok:
        check_commit_headings(text)
    else:
        with pytest.raises(AssertionError):
            check_commit_headings(text)


# ----------------------------------------------------------------------------- 8. the files that may change

def at_base(rel):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:{rel}"], capture_output=True,
                          check=True).stdout.decode()


S2_HEAD = "Stream M's stage 2 (decided 2026-10-29, spec 11-3b) "
S2_PARTS = ("`exp03-step5-muonh-s2`",
            "`exp03-step5-muonh-s2_lr_mu<level>_x<mult>_B<batch tokens>_K<steps>_j<jobid>`",
            "`exp03-step5-muonh-s2_<sweep|repro>_mu<level>_B<batch tokens>_K<steps>_j<jobid>`",
            "`step5_muonh_s2_<lr|sweep|repro>`", "`muonh_s2`",
            "the `STAGE2` rows of spec 11-3b, not Dang et al.'s",
            "`exp03-todo9-s2-<role>-mu<level>[-x<mult>]-B<batch tokens>-K<steps>`", "`exp03-todo9-s2-rerun1`")


def check_claude_md(old, new):
    """Spec 11-3b revision 5 and spec 11-4a revision 3: other streams may add lines to CLAUDE.md and change lines
    already there, so old (the base's lines) is not looked at; 11-3b's line is there once, right after 11-3a's."""
    at = [i for i, line in enumerate(new) if all(part in line for part in S2_PARTS)]
    assert len(at) == 1 and "\u2014" not in new[at[0]], at
    assert new[at[0] - 1].startswith("Stream M's time job (decided 2026-10-28, spec 11-3a)")


def test_8_claude_md_keeps_its_lines_and_has_the_line_of_sec_5():
    check_claude_md(at_base("CLAUDE.md").splitlines(), (REPO / "CLAUDE.md").read_text().splitlines())


def made_up_claude_md(case):
    """The current CLAUDE.md changed as case (a)-(k) says."""
    lines = (REPO / "CLAUDE.md").read_text().splitlines()
    s2 = [i for i, line in enumerate(lines) if line.startswith(S2_HEAD)][0]
    end5 = lines.index("## 6. Files and folders") - 1  # the blank line that ends sec. 5
    wb = [i for i, line in enumerate(lines) if line.startswith("W&B: entity ")][0]
    m = [i for i, line in enumerate(lines) if line.startswith("Exception for stream M (MuonH, todo9")][0]
    t = [i for i, line in enumerate(lines)
         if line.startswith("Stream M's time job (decided 2026-10-28, spec 11-3a)")][0]
    if case == "b":
        other5 = "Exception for stream K (made up, spec 12-2): the W&B group is `exp03-step5-klsoap`."
        other10 = "- A fifth working tree on Bridges-2, `~/soap-cbs-klsoap`, made up."
        lines = lines[:end5] + [other5] + lines[end5:] + [other10]
    elif case == "c":
        del lines[wb]
    elif case == "d":
        lines[wb], lines[wb + 1] = lines[wb + 1], lines[wb]
    elif case == "e":
        lines = lines[:s2] + lines[s2 + 1:end5] + [lines[s2]] + lines[end5:]
    elif case == "f":
        lines = lines[:end5] + [lines[s2]] + lines[end5:]
    elif case == "g":
        assert lines[s2].count(S2_PARTS[-1]) == 1
        lines[s2] = lines[s2].replace(S2_PARTS[-1], "")
    elif case == "h":
        lines.insert(s2 + 1, "Stream M's stage 3 (made up, spec 11-4a) has the W&B group `exp03-step5-muonh-s3`.")
    elif case == "i":
        assert lines[3].startswith("Paper target:")
        lines[3] = "Paper target: a made-up venue with a made-up deadline."
    elif case == "j":
        assert lines[m].count(" named ") == 1
        lines[m] = lines[m].replace(" named ", " called ")
    elif case == "k":
        del lines[t]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("case, ok_s2, ok_time", [
    pytest.param("a", True, True, id="a-now"),
    pytest.param("b", True, True, id="b-other-streams-at-the-end-of-sec-5-and-10"),
    pytest.param("c", True, True, id="c-a-line-of-the-base-gone"),
    pytest.param("d", True, True, id="d-two-lines-of-the-base-swapped"),
    pytest.param("e", False, False, id="e-11-3b-moved-to-the-end-of-sec-5"),
    pytest.param("f", False, False, id="f-11-3b-twice"),
    pytest.param("g", False, True, id="g-a-part-of-11-3b-gone"),  # test_todo9_time sees only 11-3b's head
    pytest.param("h", True, True, id="h-stage-3-right-after-11-3b"),
    pytest.param("i", True, True, id="i-line-4-changed"),
    pytest.param("j", True, False, id="j-a-word-of-the-line-before-11-3a-changed"),
    pytest.param("k", False, False, id="k-11-3a-gone")])
def test_8_the_claude_md_checks_on_made_up_files(case, ok_s2, ok_time, monkeypatch, tmp_path):
    """Both checks of CLAUDE.md, this file's and test_todo9_time's (run as it is, on a made-up CLAUDE.md in
    tmp_path)."""
    text = made_up_claude_md(case)
    assert (text == (REPO / "CLAUDE.md").read_text()) == (case == "a")
    (tmp_path / "CLAUDE.md").write_text(text)
    base = T9T.at_base("CLAUDE.md")
    monkeypatch.setattr(T9T, "at_base", lambda rel: base)
    monkeypatch.setattr(T9T, "REPO", tmp_path)
    for check, ok in ((lambda: check_claude_md(at_base("CLAUDE.md").splitlines(), text.splitlines()), ok_s2),
                      (T9T.test_8_claude_md_only_gains_one_line, ok_time)):
        if ok:
            check()
        else:
            with pytest.raises(AssertionError):
                check()


@pytest.mark.parametrize("rel", ["experiments/exp03_track3_baseline/todo/todo9.md", "notebook/2026-10-29.md"])
def test_8_todo9_md_and_the_notebook_only_gain_their_end(rel):
    old, new = at_base(rel), (REPO / rel).read_text()
    assert new.startswith(old) and len(new) > len(old)


KEPT = ["scripts/track3_sweep37_tuned.py", "scripts/track3_sweep37_cbs.py", "scripts/track3_cbs_probe.py",
        "scripts/track3_cbs_estimators.py", "scripts/track3_sweep_common.py",
        "third_party/modded_nanogpt/track3_37_muonh.py", "scripts/track3_sweep_plan.py",
        "scripts/track3_muonh_check.py", "scripts/track3_muonh_ledger.py", "scripts/track3_muonh_blind_check.py",
        "scripts/track3_muonh_recheck.py", "scripts/track3_muonh_s0_verdict.py", "scripts/upload_track3_muonh_wandb.py",
        "scripts/track3_muonh_time.py", "scripts/track3_muonh_time_ledger.py", "scripts/track3_ledger.py",
        "scripts/track3_sweep_ledger.py"] + [f"experiments/exp03_track3_baseline/{name}" for name in (
            "todo9_s0_train.sbatch", "todo9_s0_det.sbatch", "todo9_s0_recheck.sbatch", "todo9_submit.sh",
            "todo9_time.sbatch", "todo9_time_submit.sh")] + ["tests/test_sweep37.py"]


@pytest.mark.parametrize("rel", KEPT)
def test_8_the_files_of_sec_2_are_main_150ece2s(rel):
    assert (REPO / rel).read_text() == at_base(rel)


def test_8_the_two_tests_change_only_where_sec_0_says():
    old, new = at_base("tests/test_todo9_s0.py").splitlines(), (REPO / "tests" / "test_todo9_s0.py").read_text(
        ).splitlines()
    differ = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
    assert len(old) == len(new) and len(differ) == 2 and new[differ[1]].startswith(
        '    "scripts/track3_muonh_hparams.py": "') and "spec 11-3b changed the table" in new[differ[0]]
    assert new[differ[1]] == f'    "scripts/track3_muonh_hparams.py": "{S.sha256_file(REPO / ML.TABLE_FILE)}",'
    old, new = at_base("tests/test_todo9_time.py"), (REPO / "tests" / "test_todo9_time.py").read_text()
    head = "def test_8_claude_md_only_gains_one_line():"
    a, b = old.index(head), new.index(head)
    end = "\n\n\ndef test_8_todo9_md_only_gains_its_end():"
    assert old[:a] == new[:b] and old[old.index(end):] == new[new.index(end):]


def test_8_login_node_parts_use_the_standard_library_only():
    for module in ("track3_muonh_s2_ledger", "track3_muonh_s2_check", "track3_muonh_hparams"):
        code = f"import sys; sys.path.insert(0, 'scripts'); import {module}; print(sorted(m for m in sys.modules " \
               f"if m.split('.')[0] in ('torch', 'numpy')))"
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "[]", module
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_muonh_s2_plan; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
