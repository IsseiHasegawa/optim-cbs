"""Spec 14-6 sec. 14 (exp03 TODO12 stages 3-2 and 3-3): scripts/track3_cmp_t12s33_plan.py, P1-P9. The helpers here
(the synthetic select output, the synthetic 3-3 ledgers made by the real train_start_record through patched()) are
used by the other tests of spec 14-6 too. CPU only, no network, no clock: every time is given."""
import datetime
import hashlib
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402
import track3_cmp_ledger_t12s33 as LW  # noqa: E402
import track3_cmp_s31 as S  # noqa: E402
import track3_cmp_s31_anvil as A  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402
from track3_ledger import write_ledger  # noqa: E402

EST = datetime.timezone(datetime.timedelta(hours=-5))
C40 = "c" * 40
GPU = "NVIDIA H100 80GB HBM3"
VERSIONS = dict(cuda="13.0", cudnn=92400, nccl="2.30.7", python="3.12.14", torch="2.14.0+cu130", triton="3.8.0")
# Markers of values that no output may show (a K written as K<steps>, losses)
LOSS_MARKERS = ("3.26813", "3.29191", "3.27717", "3.28404")


# ----------------------------------------------------------------------------- the synthetic select output

def marks_of_the_record():
    """The 24 marks of 3-1 as recorded: inside, the 16 conditions at the centre, the 8 of case C at their point A."""
    edge = {c: p for c, p, _ in A.EXPECTED}
    return {c: dict(mark="inside", m=float(S.mults(c.method)[edge.get(c, "c")]), selected=edge.get(c, "c"), reason=None)
            for c in S.CONDITIONS}


def l0_of(c):
    """A synthetic final loss of 3-1's chosen point of the condition (text with 5 decimals), around 3.28."""
    k = S.CONDITIONS.index(c)
    return f"{3.27 + 0.001 * (k % 21):.5f}"


def select_output(l0=None, e4=(), four_needed=(), cluster_needed=()):
    """A select output shaped as track3_cmp_s31_anvil.select writes it (complete): conditions with K and
    downstream_loss, the lr table of the frozen lr_table, e4 and four."""
    l0 = l0 or {}
    ev = types.SimpleNamespace(marks=marks_of_the_record(), pairs=("w", "h"), stopped={})
    entries, withheld = S.lr_table(ev, set(e4))
    for e in entries:
        e["case_c"] = bool({c.name for c in A.CASE_C} & set(e["sources"]))
        e["needs_cluster_check"] = bool(set(cluster_needed) & set(e["sources"]))
    conds = [dict(condition=c.name, pair=c.pair, method=c.method, batch=c.batch, beta=c.beta, K=S.K_S31[c.batch],
                  centre=S.center(c.method, c.batch), mark="inside", downstream_loss=dict(
                      value=l0.get((c.method, c.beta, c.batch), l0_of(c)), cluster="bridges2", job_id="1"))
             for c in S.CONDITIONS]
    four = [dict(name=f"{k}_{m}", state="usable", check_needed=f"{k}_{m}" in four_needed)
            for k in ("rec", "dref") for m in ("muonw", "muonh")]
    return dict(spec="14-5 sec. 7-9", complete=True, conditions=conds, four=four,
                lr_table=dict(partial=False, entries=entries, withheld=withheld),
                e4=dict(dang_check_needed=[dict(pair=p, batch=b) for p, b in e4], checks=[]))


def select_bytes(**kw):
    return (json.dumps(select_output(**kw), indent=1) + "\n").encode()


def lr_table_of(sel_bytes, waiting=()):
    """The lr table as the tool writes it, with check_status waiting for the points named."""
    import track3_cmp_t12s33 as T
    saved = PL.SELECT_SHA256
    PL.SELECT_SHA256 = hashlib.sha256(sel_bytes).hexdigest()
    try:
        t = T.lr_table(sel_bytes, "2026-11-16T09:00:00-05:00")
    finally:
        PL.SELECT_SHA256 = saved
    for e in t["entries"]:
        if f"{e['method']}_{e['beta']}_{e['batch']}" in waiting:
            e["check_status"] = "waiting"
    return t


S_TABLE = {"131072": 0.30, "262144": 0.55, "524288": 1.11, "1048576": 2.2, "2097152": 4.4}


def sb_table():
    return dict(spec="14-6 sec. 13", s=dict(S_TABLE))


# ----------------------------------------------------------------------------- the synthetic 3-3 ledgers

@pytest.fixture
def frozen_files(monkeypatch):
    """The JSON files of sec. 13 are not in the repository before they are brought from Anvil: code_sha256_t12s33 is
    made of the frozen files there are. The replica's ledgers are an empty directory."""
    monkeypatch.setattr(LW, "FROZEN", tuple(f for f in LW.FROZEN if (REPO / f).exists()))
    monkeypatch.setattr(LA, "REPLICA_LEDGER", Path("/nonexistent-replica/ledger/runs"))


def env_of(kind, label, resume_n, serial, pt_name, purpose, plan_log="/p/t12s33_plan/x.jsonl", line=1, job="23000001"):
    return dict(SLURM_CLUSTER_NAME="anvil", SLURM_JOB_ID=job, T12S33_KIND=kind, T12S33_JOB_LABEL=label,
                T12S33_RESUME_N=str(resume_n), T12_RUN_SERIAL=f"{serial:03d}", T12S33_POINT=pt_name,
                T12S33_PURPOSE=purpose, T12S33_LR_TABLE_COMMIT=C40, T12S33_LR_TABLE_SHA256="a" * 64,
                T12S33_SB_TABLE_SHA256="b" * 64, T12S33_PLAN_LOG=plan_log, T12S33_PLAN_LINE=str(line))


def val_line(K, total, v):
    return f"step:{K}/{total} val_loss:{v} train_time:{K}.000s step_avg:1.00ms"


def make_rec(project, pt, K, seed, job="23000001", serial=1, purpose="first", kind="job", label=None, resume_n=0,
             test=None, lr="1.0", saves=None, retry_of_job=None, outcome="complete", L="3.27800",
             end="2026-11-20T00:00:00-05:00", job_name=None, env_over=None, **over):
    """A 3-3 ledger made by the real train_start_record through patched(), then the end of the outcome written as the
    run would leave it: complete, diverged (NaN at step K), failed (a node failure: running, no step K), stopped (the
    limit), d4 (step K, run_check_ok false), tree (complete, tree changed), or None (no ledger)."""
    project = Path(project)
    label = label or ("check" if kind == "job" and False else PL.label_of(pt) if kind == "job" else "check")
    job_name = job_name or (f"t12s33-{label}" + (f"r{resume_n}" if resume_n else "") if kind == "job"
                            else "t12s33-check")
    test = test or (pt.test if kind == "job" else "chk")
    sub = "t12s33" if kind == "job" else "t12s33_check"
    parent = project / "runs" / "exp03" / sub / f"{job_name}_j{job}_r{serial:03d}"
    work = parent / f"{job_name}_j{job}" / "run"
    ledger_dir = project / "ledger" / LW.LEDGER_SUB[kind]
    if outcome is None:
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "copy.out").write_text("refused before training\n")
        return None
    work.mkdir(parents=True, exist_ok=True)
    side = project / "side"
    side.mkdir(parents=True, exist_ok=True)
    (side / "manifest_103.json").write_text("{}\n")
    (side / "pip_freeze.txt").write_text("torch==2.14.0\n")
    saves = PL.saves_of(pt, "F", K) if saves is None and purpose == "first" else (saves or ())
    tid = CL.train_id(3, test, pt.method, "dang", seed, pt.batch, K, 1, pt.mu, lr,
                      ",".join(map(str, saves)) or None)
    environ = env_of(kind, label, resume_n, serial, pt.name, purpose if kind == "job" else "check", job=job)
    environ.update({k: v for k, v in (env_over or {}).items() if k.startswith("T12S33_")})  # the driver's, if given
    with LW.patched():
        rec = CL.train_start_record(tid, job, job_name, C40, C40, GPU, 2880 if kind == "job" else 60,
                                    side / "manifest_103.json", VERSIONS, side / "pip_freeze.txt", work, "a001",
                                    project, ledger_dir, retry_of_job=retry_of_job, tree_clean=True, environ=environ)
    rec.update(manifest_sha256=PL.MANIFEST_SHA256, pip_freeze_sha256=PL.ANVIL["pip_freeze_sha256"])
    logs = work / "logs"
    logs.mkdir()
    lines = [val_line(0, K, "10.83000")]
    copy_out = ["the copy's output"]
    done = dict(end_time=end, elapsed_s=100.0, torchrun_exit_code=0, stopped_cap=False, diverged=False,
                tree_changed=False, code_in_log_matches=True, matrix_rows=K, final_step=K, run_check_ok=True,
                status="complete", final_val_loss_text=L, final_val_loss=float(L), gpu_memory_used_max_mib=60000,
                step_seconds=1.0)
    if outcome == "complete":
        rec.update(done)
        lines.append(val_line(K, K, L))
        copy_out.append(val_line(K, K, L))
    elif outcome == "diverged":
        rec.update(done, status="failed", diverged=True, run_check_ok=False, final_val_loss_text="nan",
                   final_val_loss=None)
        lines.append(val_line(K, K, "nan"))
    elif outcome == "failed":
        lines.append(val_line(25, K, "6.00000"))
    elif outcome == "stopped":
        rec.update(done, status="failed", stopped_cap=True, torchrun_exit_code=1, final_step=25,
                   final_val_loss_text=None, final_val_loss=None, run_check_ok=False, matrix_rows=25)
        lines.append(val_line(25, K, "6.00000"))
    elif outcome == "d4":
        rec.update(done, run_check_ok=False)
        lines.append(val_line(K, K, L))
    elif outcome == "tree":
        rec.update(done, tree_changed=True, head_after="d" * 40)
        lines.append(val_line(K, K, L))
    else:
        raise ValueError(outcome)
    (logs / "a.txt").write_text("code\n" + "=" * 100 + "\n" + "\n".join(lines) + "\n")
    (parent / "copy.out").write_text("\n".join(copy_out) + "\n")
    sweep = work / "sweep"
    sweep.mkdir()
    (sweep / "metrics.jsonl").write_text("".join(json.dumps(dict(kind="eval", step=s, val_loss=1.0,
                                                            train_time_s=float(s))) + "\n"
                                                 for s in ([0, K] if outcome in ("complete", "d4", "tree") else [0])))
    for k in ("inductor", "triton"):
        Path(rec["cache_dirs"][k]).mkdir(parents=True)
        (Path(rec["cache_dirs"][k]) / "x").write_text("cache\n")
    (work / "gpu_memory.csv").write_text("t, 500, 81559, 0\n")
    rec.update(over)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    write_ledger(ledger_dir / f"{rec['run_id']}.json", rec, create=True)
    return rec


def planned_of(rec, pt, saves=None):
    return dict(point=pt.name, test=rec["test"], K=rec["train_steps"], seed=rec["seed"],
                saves=list(rec["save_steps"] if saves is None else saves), lr_mult=repr(rec["lr_mult"]))


# ----------------------------------------------------------------------------- P1 (sec. 8-1)

def test_p1_the_six_jobs_and_the_order_of_their_ten_points():
    pts = {label: PL.point_order(label) for label in PL.LABELS}
    assert PL.LABELS == ("w1", "h1", "w2", "h2", "w3", "h3")
    names = {(m, b): f"{m}_{b}" for m in PL.METHODS for b in PL.BETAS}
    want_conds = {"w1": (("muonw", "95"), ("muon1", "95")), "h1": (("muonh", "95"), ("muon2", "95")),
                  "w2": (("muonw", "975"), ("muonw", "929")), "h2": (("muonh", "975"), ("muonh", "929")),
                  "w3": (("muon1", "975"), ("muon1", "929")), "h3": (("muon2", "975"), ("muon2", "929"))}
    # todo12.md 749: 1x A then B, 1/4x B then A, 1/2x A then B, 2x B then A, 4x A then B
    order = ((524288, "AB"), (131072, "BA"), (262144, "AB"), (1048576, "BA"), (2097152, "AB"))
    for label, (a, b) in want_conds.items():
        want = [PL.Point(*(a if w == "A" else b), batch) for batch, ab in order for w in ab]
        assert pts[label] == want, label
    every = [p for label in PL.LABELS for p in pts[label]]
    assert len(every) == 60 and len(set(every)) == 60 and len(names) == 12
    assert {p.pair for p in pts["w1"] + pts["w2"] + pts["w3"]} == {"w"}
    assert {p.pair for p in pts["h1"] + pts["h2"] + pts["h3"]} == {"h"}


# ----------------------------------------------------------------------------- P2 (sec. 8-3, 8-4)

def k1_by_hand(K0, L0_text, kmax):
    L0 = float(L0_text)
    aim = 3.28 - 0.005 if L0 > 3.28 else 3.28 + 0.005
    raw = K0 * math.exp((L0 - aim) / 0.151338259857905)
    k = min(max(raw, K0 / 2), 2 * K0, kmax)
    q = k / 25
    f = math.floor(q)
    return max(25, 25 * (f + (1 if q - f > 0.5 else 0)))


def test_p2_the_base_beta_at_1x_is_3250_and_the_points_of_3_1_follow_the_formula():
    sel = select_output()
    s31 = 0
    for pt in PL.all_points():
        K, info = PL.first_k(pt, sel, PL.KMAX[pt.batch])
        assert K % 25 == 0 and 25 <= K <= PL.KMAX[pt.batch]
        if pt.base_1x:
            assert K == 3250
        elif (pt.method, pt.beta, pt.batch) in PL.S31_CONDITIONS:
            s31 += 1
            c = S.Cond(pt.method, pt.batch, pt.beta)
            K0 = S.K_S31[pt.batch]
            assert info["K0"] == K0 and K == k1_by_hand(K0, l0_of(c), PL.KMAX[pt.batch])
            assert K0 / 2 <= K <= 2 * K0
        else:
            assert K == {131072: 13000, 262144: 6500, 1048576: 1625, 2097152: 1275}[pt.batch]
    assert s31 == 20


@pytest.mark.parametrize("text,aim", [("3.28000", 3.285), ("3.28001", 3.275), ("3.27999", 3.285)])
def test_p2_the_border_of_l0(text, aim):
    pt = PL.Point("muonw", "95", 131072)
    sel = select_output(l0={("muonw", "95", 131072): text})
    K, info = PL.first_k(pt, sel, PL.KMAX[131072])
    assert info["l_aim"] == pytest.approx(aim, abs=1e-12)
    assert K == k1_by_hand(13000, text, PL.KMAX[131072])


def test_p2_the_doubling_the_halving_and_k_max():
    pt = PL.Point("muonh", "95", 2097152)
    hi = select_output(l0={("muonh", "95", 2097152): "3.50000"})  # far above: x2 at most
    lo = select_output(l0={("muonh", "95", 2097152): "3.10000"})  # far below: /2 at least
    assert PL.first_k(pt, hi, PL.KMAX[2097152])[0] == 2550
    assert PL.first_k(pt, lo, PL.KMAX[2097152])[0] == 625  # 637.5 is halfway: round25 takes the smaller one
    assert PL.first_k(pt, hi, 2000)[0] == 2000  # K_max cuts it


@pytest.mark.parametrize("n", [0, 2])
def test_p2_no_row_or_two_rows_stop(n):
    sel = select_output()
    pt = PL.Point("muonw", "975", 524288)
    row = next(r for r in sel["conditions"] if (r["method"], r["beta"], r["batch"]) == tuple(pt))
    sel["conditions"] = [r for r in sel["conditions"] if r is not row] + [row] * n
    with pytest.raises(PL.PlanError, match=f"has {n} conditions"):
        PL.first_k(pt, sel, PL.KMAX[524288])


def test_p2_k_max_of_the_shards(tmp_path):
    import struct
    data = tmp_path / "fineweb10B"
    data.mkdir()
    for k, n in enumerate([100_000_000] * 102 + [55_324_043], start=1):  # the real FineWeb 10B train shards
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(struct.pack("<3i", 20240520, 1, n) + b"\0" * (1024 - 12))
    assert PL.kmax_table(data) == {131072: 78125, 262144: 39050, 524288: 19475, 1048576: 9725, 2097152: 4800}
    (data / "fineweb_train_000104.bin").write_bytes(struct.pack("<3i", 20240520, 1, 300_000_000) + b"\0" * (1024 - 12))
    with pytest.raises(PL.PlanError, match="todo12.md 719"):
        PL.kmax_table(data)


# ----------------------------------------------------------------------------- P3 (sec. 8-5)

def test_p3_the_next_k_of_todo8s_plans():
    # results/todo8_plans/plan_20261026T212942Z_...json: 2x, one point (1625, 3.309805393218994) -> 2050; 1x (3250,
    # 3.27679443359375) -> 3075; plan_20261027T040249Z_49909771.json: 4x (813, 3.3660225868225098) -> 1475
    for batch, K, L, want in ((1048576, 1625, 3.309805393218994, 2050), (524288, 3250, 3.27679443359375, 3075),
                              (2097152, 813, 3.3660225868225098, 1475)):
        out = PL.k_rule(batch, [dict(K=K, L=L, new=True)], PL.KMAX[batch])
        assert out["state"] == "next" and out["next_k"] == want
    two = [dict(K=1625, L=3.309805393218994, new=True), dict(K=2050, L=3.2720940113067627, new=True)]
    assert PL.k_rule(1048576, two, PL.KMAX[1048576])["state"] == "identified"
    with pytest.raises(PL.PlanError):
        PL.k_rule(524288, [], 19475)


def test_p3_the_states_that_end_a_point():
    kmax = PL.KMAX[524288]
    above = [dict(K=k, L=3.3 + i * 1e-4, new=True) for i, k in enumerate((3250, 6500, 13000, 19475))]
    assert PL.k_rule(524288, above, kmax)["state"] == "censored_above"
    flat = [dict(K=3250, L=3.27, new=True), dict(K=6500, L=3.29, new=True)]
    assert PL.k_rule(524288, flat, kmax)["state"] == "unfittable"


def test_p3_the_points_of_the_k_rule_leave_out_3_2_and_what_is_not_counted(tmp_path, frozen_files):
    import track3_cmp_t12s33_driver as D
    pt = PL.Point("muonh", "95", 524288)
    res = [D.Res("F", "first", 3250, 1, "counted", L=3.279), D.Res("S2", "s32", 3250, 2, "counted", L=3.2791),
           D.Res("S3", "s32", 3250, 3, "diverged"), D.Res("S3", "s32", 3250, 11, "counted", L=3.2789)]
    step = D.next_step(pt, res, {1, 2, 3, 11}, 3250, PL.KMAX[524288], False)
    want = PL.k_rule(524288, [dict(K=3250, L=3.279, new=True)], PL.KMAX[524288])
    assert step.kind == "run" and step.slot == "K1" and step.K == want["next_k"] and step.seed == 12


# ----------------------------------------------------------------------------- P4 (sec. 8-6)

def test_p4_the_seeds():
    import track3_cmp_t12s33_driver as D
    pt = PL.Point("muonw", "975", 131072)
    first = D.next_step(pt, [], set(), 13000, PL.KMAX[131072], False)
    assert (first.slot, first.purpose, first.seed) == ("F", "first", 1)
    div = D.next_step(pt, [D.Res("F", "first", 13000, 1, "diverged")], {1}, 13000, PL.KMAX[131072], False)
    assert (div.purpose, div.K, div.seed) == ("div_retry", 13000, 11)
    # the seeds used are those of the ledgers (failed and invalid runs included)
    k = D.next_step(pt, [D.Res("F", "first", 13000, 1, "counted", L=3.2700)], {1, 11, 13}, 13000, PL.KMAX[131072],
                    False)
    assert (k.purpose, k.seed) == ("krule", 12)
    gone = D.next_step(pt, [D.Res("F", "first", 13000, 1, "diverged")], {1, *range(11, 21)}, 13000,
                       PL.KMAX[131072], False)
    assert (gone.kind, gone.state) == ("end", "diverged_out")
    base = PL.Point("muonw", "95", 524288)
    s32 = D.next_step(base, [D.Res("F", "first", 3250, 1, "counted", L=3.27)], {1}, 3250, PL.KMAX[524288], False)
    assert (s32.slot, s32.purpose, s32.K, s32.seed) == ("S2", "s32", 3250, 2)
    rep = D.next_step(base, [D.Res("F", "first", 3250, 1, "counted", L=3.27), D.Res("S2", "s32", 3250, 2, "diverged")],
                      {1, 2}, 3250, PL.KMAX[524288], False)
    assert (rep.slot, rep.purpose, rep.K, rep.seed) == ("S2", "s32", 3250, 11)
    assert PL.next_seed({11, 12}) == 13 and PL.next_seed(set(range(11, 21))) is None


def test_p4_a_seed_shift_is_recorded():
    import track3_cmp_t12s33_driver as D
    d = D.Driver(environ={})
    d.ctx = dict(label="w2")
    a, b = PL.Point("muonw", "975", 524288), PL.Point("muonw", "929", 524288)
    d.results = {a: [D.Res("F", "first", 3250, 1, "counted"), D.Res("K1", "krule", 3000, 11, "diverged"),
                     D.Res("K1", "div_retry", 3000, 12, "counted")]}
    assert d.seed_shift(b, D.Step("run", "K1", "krule", 3100, 11)) is False  # A's first K1 run also had 11
    d.results[b] = [D.Res("F", "first", 3250, 1, "counted"), D.Res("K1", "krule", 3100, 11, "counted")]
    assert d.seed_shift(b, D.Step("run", "K2", "krule", 3100, 12)) is None  # A has no K2 run yet
    d.results[a].append(D.Res("K2", "krule", 3300, 13, "counted"))
    assert d.seed_shift(b, D.Step("run", "K2", "krule", 3100, 12)) is True


# ----------------------------------------------------------------------------- P5 (sec. 8-7)

def test_p5_the_saves():
    assert PL.save_steps(3250) == (407, 813, 1219, 1625, 2032, 2438, 2844, 3250)
    assert PL.save_steps(3000) == tuple(math.ceil(3000 * j / 8) for j in range(1, 9))
    for pt in PL.all_points():
        for slot in ("F", "S2", "S3", "K1", "K2"):
            got = PL.saves_of(pt, slot, 3250)
            want = (pt.batch == 524288 and (slot == "F" or (slot in ("S2", "S3") and pt.method == "muonh"
                                                            and pt.beta == "95")))
            assert bool(got) == want, (pt, slot)


# ----------------------------------------------------------------------------- P6 (sec. 8-8)

def test_p6_a_complete_run_counts_and_each_item_fails_by_its_name(tmp_path, frozen_files):
    pt = PL.Point("muon2", "975", 1048576)
    project = tmp_path / "project"
    rec = make_rec(project, pt, 1625, 1, lr="0.7071067811865476", L=LOSS_MARKERS[0])
    led = project / "ledger" / "runs_t12s33"
    plan = planned_of(rec, pt)
    assert set(rec["code_sha256"]) > set(CL.TRAIN_CODE_SHA256_S3) and len(rec["code_sha256"]) == 10
    assert PL.counted(rec, plan, led) == (True, [])
    for field, value, name in (
            ("status", "failed", "status"), ("run_check_ok", False, "run_check_ok"),
            ("code_in_log_matches", None, "code_in_log_matches"), ("matrix_rows", 1624, "matrix_rows"),
            ("tree_changed", True, "tree_changed"), ("diverged", True, "diverged"), ("cluster", "bridges2", "cluster"),
            ("pip_freeze_sha256", "0" * 64, "pip_freeze_sha256"), ("torch_version", "2.14.0", "torch_version"),
            ("cuda_version", "12.8", "cuda_version"), ("triton_version", "3.7.0", "triton_version"),
            ("gpu_model", "NVIDIA GH200", "gpu_model"), ("manifest_sha256", "0" * 64, "manifest_sha256"),
            ("software", dict(VERSIONS, cudnn="92400"), "software.cudnn"),
            ("software", dict(VERSIONS, nccl="2.30.6"), "software.nccl"), ("invalid", True, "invalid"),
            ("record_matrix", False, "record_matrix"), ("setting", "rec", "setting"), ("stage", 2, "stage"),
            ("end_time", "2026-11-26T00:00:00-05:00", "end_time"), ("end_time", None, "end_time")):
        ok, names = PL.counted(dict(rec, **{field: value}), plan, led)
        assert not ok and name in names, (field, names)
        assert not any(m in " ".join(names) for m in LOSS_MARKERS)
    ok, names = PL.counted(dict(rec, end_time="2026-11-25T23:59:00-05:00"), plan, led)
    assert ok  # the cutoff itself counts
    one = dict(rec["code_sha256"])
    one["scripts/track3_cmp_hparams.py"] = "0" * 64
    assert PL.counted(dict(rec, code_sha256=one), plan, led)[1] == ["code_sha256.scripts/track3_cmp_hparams.py"]
    for k, v, name in (("K", 1650, "train_steps"), ("seed", 11, "seed"), ("saves", [813], "save_steps"),
                       ("test", "q929", "test"), ("lr_mult", "1.0", "lr_mult")):
        assert name in PL.counted(rec, dict(plan, **{k: v}), led)[1]
    other = dict(plan, point=PL.Point("muon2", "929", 1048576).name)
    assert "mu" in PL.counted(rec, other, led)[1]
    nan_log = Path(rec["work_dir"]) / "logs" / "a.txt"
    nan_log.write_text(nan_log.read_text() + val_line(1700, 1625, "inf") + "\n")
    assert PL.counted(rec, plan, led)[1] == ["log_nonfinite"]
    assert "ledger_dir" in PL.counted(rec, plan, tmp_path / "elsewhere")[1]


# ----------------------------------------------------------------------------- P7 (sec. 8-9)

def test_p7_the_time_rule():
    s = {int(k): v for k, v in S_TABLE.items()}
    t0 = datetime.datetime(2026, 11, 20, 0, tzinfo=EST).timestamp()
    K, b = 3250, 524288
    need = K * s[b] * 0.9987 * 1.2
    limit = t0 + 47.5 * 3600
    assert PL.fits(K, b, limit - need, t0, s) and not PL.fits(K, b, limit - need + 1, t0, s)
    cut = PL.CUTOFF.timestamp()
    t0_late = cut - 10 * 3600
    assert PL.fits(K, b, cut - need, t0_late, s) and not PL.fits(K, b, cut - need + 1, t0_late, s)
    assert PL.CUTOFF == datetime.datetime(2026, 11, 25, 23, 59, tzinfo=EST)


# ----------------------------------------------------------------------------- P8 (sec. 8-10)

def test_p8_the_stops_of_a_pair(tmp_path, frozen_files):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    ok = make_rec(project, PL.Point("muon1", "95", 524288), 3250, 1, job="1")
    assert PL.group_stops(led, "w", set()) == []
    d4 = make_rec(project, PL.Point("muon1", "975", 131072), 13000, 1, job="2", outcome="d4", lr="0.7071067811865476")
    stops = PL.group_stops(led, "w", set())
    assert [(s["run_id"], s["kind"]) for s in stops] == [(d4["run_id"], "D4")]
    assert PL.group_stops(led, "h", set()) == []
    assert PL.group_stops(led, "w", {d4["run_id"]}) == []  # an unstop record releases it
    # an invalid mark does not
    path = led / f"{d4['run_id']}.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), invalid=True)))
    assert [s["kind"] for s in PL.group_stops(led, "w", set())] == ["D4"]
    del ok


@pytest.mark.parametrize("method,beta,stops", [("muonw", "95", True), ("muonh", "95", True), ("muon1", "95", False),
                                               ("muonw", "975", False), ("muon2", "95", False)])
def test_p8_u9s_exception(tmp_path, frozen_files, method, beta, stops):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    pt = PL.Point(method, beta, 524288)
    rec = make_rec(project, pt, 3250, 2, purpose="s32", outcome="diverged")  # a run of 3-2
    assert [s["kind"] for s in PL.group_stops(led, pt.pair, set())] == (["U9"] if stops else [])
    path = led / f"{rec['run_id']}.json"
    # whatever tree_changed says; with the tree changed the diverged run is D4's form too
    path.write_text(json.dumps(dict(json.loads(path.read_text()), tree_changed=True)))
    assert sorted(s["kind"] for s in PL.group_stops(led, pt.pair, set())) == (["D4", "U9"] if stops else ["D4"])
    # a NaN in the log of a run whose ledger does not say diverged (still running)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), diverged=None, status="running",
                                    tree_changed=None, run_check_ok=None)))
    assert [s["kind"] for s in PL.group_stops(led, pt.pair, set())] == (["U9"] if stops else [])


def test_p8_a_run_whose_log_cannot_be_read_stops(tmp_path, frozen_files):
    import shutil
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    rec = make_rec(project, PL.Point("muonh", "95", 131072), 13000, 1)
    shutil.rmtree(rec["work_dir"])
    assert [s["kind"] for s in PL.group_stops(led, "h", set())] == ["unreadable"]


# ----------------------------------------------------------------------------- P9 (sec. 3)

def test_p9_the_longest_run_id_and_the_test_names():
    longest = []
    for pt in PL.all_points():
        for K in (PL.KMAX[pt.batch], 78125):
            rid = CL.train_run_id(3, pt.test, pt.method, pt.batch, K, 20, "123456789")
            longest.append(len(rid))
    assert max(longest) <= 64
    assert len(CL.train_run_id(3, "q975", "muonh", 2097152, 4800, 20, "12345678")) == 62
    for t in ("q95", "q975", "q929", "chk"):
        assert not CL.is_s31_test(t) and not CL.S31_TEST.fullmatch(t) and t != LA.REC_TEST


def test_p9_the_lr_table_is_checked_against_the_select_copy(monkeypatch):
    sb = select_bytes()
    sel = json.loads(sb)
    table = lr_table_of(sb)
    monkeypatch.setattr(PL, "SELECT_SHA256", hashlib.sha256(sb).hexdigest())
    rows = PL.check_lr_table(table, sel)
    assert len(rows) == 60 and all(r["check_status"] == "not_needed" for r in rows.values())
    bad = json.loads(json.dumps(table))
    bad["entries"][0]["m"] = "1"  # the same number, another text
    with pytest.raises(PL.PlanError, match="not the select copy's m"):
        PL.check_lr_table(bad, sel)
    bad = json.loads(json.dumps(table))
    bad["entries"][0]["check_status"] = "maybe"
    with pytest.raises(PL.PlanError, match="check_status"):
        PL.check_lr_table(bad, sel)
    with pytest.raises(PL.PlanError, match="select_sha256"):
        PL.check_lr_table(dict(table, select_sha256="0" * 64), sel)
    with pytest.raises(PL.PlanError, match="60 rows"):
        PL.check_lr_table(dict(table, entries=table["entries"][:59]), sel)


def test_the_first_submissions_commit(tmp_path, frozen_files):
    h1, h2 = "1" * 40, "2" * 40
    text = "\n".join([f"301|t12s33-check|{h1} t12s33 check|2026-11-17T10:00:00",
                      f"305|t12s33-h1|{h2} t12s33 h1|2026-11-18T00:00:02",
                      f"304|t12s33-w1|{h2} t12s33 w1|2026-11-18T00:00:01",
                      f"309|t12s33-w1r1|{h1} t12s33 w1|2026-11-21T00:00:00", "310|exp03-x|a b c|2026-11-17T00:00:00"])
    assert PL.first_commit_of(text) == (304, h2)  # the earliest production job; the check job is left out
    assert PL.first_commit_of("") is None and PL.check_first_commit(None, tmp_path) is None
    with pytest.raises(PL.PlanError, match="comment"):
        PL.first_commit_of(f"304|t12s33-w1|{h2} t12s33 h1|2026-11-18T00:00:01")
    project = tmp_path / "project"
    rec = make_rec(project, PL.Point("muonw", "95", 524288), 3250, 1, job="304")
    led = project / "ledger" / "runs_t12s33"
    with pytest.raises(PL.PlanError, match="submit_commit"):
        PL.check_first_commit((304, h2), led)  # the ledger's submit_commit is C40
    assert PL.check_first_commit((304, rec["submit_commit"]), led) == rec["submit_commit"]


# ----------------------------------------------------------------------------- spec 14-6 revision 2 (sec. 20-2)

def test_20_2_k8_a_ledger_being_written_is_read_again_once(tmp_path, frozen_files):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    make_rec(project, PL.Point("muon1", "95", 524288), 3250, 1, job="1")
    part = led / "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250_s1_j2.json"
    part.write_text('{"run_id": "exp03-step6')  # another job is writing it
    slept = []

    def done_writing(s):
        slept.append(s)
        part.unlink()
        make_rec(project, PL.Point("muonw", "95", 524288), 3250, 1, job="2")
    assert PL.group_stops.__defaults__ is None  # the reading again is in ledgers()
    assert len(PL.ledgers(led, sleep=done_writing)) == 2 and slept == [5]
    part.write_text('{"run_id": "exp03-step6')
    import track3_cmp_t12s33_plan as PL2
    real = PL2.ledgers
    try:
        PL2.ledgers = lambda d, sleep=None: real(d, sleep=lambda s: slept.append(s))
        stops = PL.group_stops(led, "w", set())
    finally:
        PL2.ledgers = real
    assert [s["kind"] for s in stops] == ["unreadable_ledger"] and slept == [5, 5]


def test_20_2_k12_count_runs_and_pair_stopped(tmp_path, frozen_files):
    project = tmp_path / "project"
    led, plan = project / "ledger" / "runs_t12s33", project / "ledger" / "t12s33_plan"
    assert PL.count_runs(led) == 0 and PL.pair_stopped(led, plan, "w") is False
    make_rec(project, PL.Point("muon1", "95", 524288), 3250, 1, job="1")
    d4 = make_rec(project, PL.Point("muon1", "95", 131072), 13000, 1, job="2", outcome="d4")
    assert PL.count_runs(led) == 2 and PL.pair_stopped(led, plan, "w") and not PL.pair_stopped(led, plan, "h")
    plan.mkdir(parents=True)
    (plan / "unstop.jsonl").write_text(json.dumps(dict(run_id=d4["run_id"], kind="D4")) + "\n")
    assert PL.pair_stopped(led, plan, "w") is False


def test_20_1_2_the_kinds_of_unstop(tmp_path, frozen_files):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    pt = PL.Point("muon2", "95", 524288)
    for outcome, over, want in (("d4", {}, "D4"), ("tree", {}, "tree_changed"),
                                ("complete", dict(pip_freeze_sha256="0" * 64), "other"), ("complete", {}, None),
                                ("failed", {}, None)):
        rec = make_rec(project / outcome / str(want), pt, 3250, 1, outcome=outcome, **over)
        d = project / outcome / str(want) / "ledger" / "runs_t12s33"
        assert PL.stop_kind(rec, planned_of(rec, pt), d, set()) == want, (outcome, want)
    rec = make_rec(project / "u9", PL.Point("muonh", "95", 524288), 3250, 1, outcome="diverged")
    assert PL.stop_kind(rec, planned_of(rec, PL.Point("muonh", "95", 524288)),
                        project / "u9" / "ledger" / "runs_t12s33", set()) == "U9"
    import shutil
    rec = make_rec(project / "logs", pt, 3250, 1)
    shutil.rmtree(Path(rec["work_dir"]) / "logs")
    (Path(rec["work_dir"]) / "logs").write_text("not a directory")
    assert PL.stop_kind(rec, planned_of(rec, pt), project / "logs" / "ledger" / "runs_t12s33", set()) == "unreadable"
    del led


def test_20_2_k7_frozen_check_shows_the_type_of_an_os_error_only(monkeypatch, capsys):
    rid = "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250_s1_j1"

    def boom(repo, first):
        raise FileNotFoundError(f"/anvil/projects/x/runs/{rid}/x")
    monkeypatch.setattr(PL, "frozen_problems", boom)
    assert PL.main(["frozen-check", "--no-first"]) == 1
    cap = capsys.readouterr()
    assert cap.err == "ERROR: FileNotFoundError\n" and rid not in cap.out + cap.err


def test_20_1_2_no_held_state_and_the_purposes():
    assert "held" not in PL.FINAL_STATES and "stop_retry" in PL.PURPOSES and PL.PURPOSES[-1] == "check"


# ----------------------------------------------------------------------------- spec 14-6 revision 3 (sec. 21-2)

def test_21_k6_the_first_jobs_ledgers_are_read_again_once(tmp_path, frozen_files):
    project = tmp_path / "project"
    rec = make_rec(project, PL.Point("muonw", "95", 524288), 3250, 1, job="304")
    led = project / "ledger" / "runs_t12s33"
    part = led / "exp03-step6-muoncmp-s3_q95_muon1_B524288_K3250_s1_j304.json"
    part.write_text('{"run_id": "exp03-step6')  # the job is writing it
    slept = []

    def done_writing(s):
        slept.append(s)
        part.unlink()
        make_rec(project, PL.Point("muon1", "95", 524288), 3250, 1, job="304", serial=2)
    head = rec["submit_commit"]
    assert PL.check_first_commit((304, head), led, sleep=done_writing) == head and slept == [5]
    part.write_text('{"run_id": "exp03-step6')
    with pytest.raises(ValueError):
        PL.check_first_commit((304, head), led, sleep=slept.append)
    assert slept == [5, 5]


def test_21_k6_frozen_check_exits_2_with_the_type_only(tmp_path, monkeypatch, frozen_files, capsys):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    led.mkdir(parents=True)
    rid = "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250_s1_j304"
    (led / f"{rid}.json").write_text('{"run_id": "' + rid)
    monkeypatch.setenv("PROJECT", str(project))
    monkeypatch.setattr(PL, "REREAD_S", 0)
    monkeypatch.setattr(PL, "sacct_jobs_text", lambda: f"304|t12s33-w1|{'2' * 40} t12s33 w1|2026-11-18T00:00:01\n")
    monkeypatch.setattr(PL, "frozen_problems", lambda repo, first: pytest.fail("not reached"))
    assert PL.main(["frozen-check"]) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == "ERROR: JSONDecodeError\n"


# ----------------------------------------------------------------------------- spec 14-6 revision 5 (sec. 23)

@pytest.fixture
def sec0(tmp_path, monkeypatch, frozen_files):
    """A git repository with the files of sec. 0 in three commits: old, then mid with other files of sec. 0, then HEAD
    with the same files of sec. 0 as mid (another file changed); the 27 files and the 4 files compared with old (they
    are not there, so unchanged). $PROJECT is an empty directory, and subprocess.run fails on sacct."""
    repo, project = tmp_path / "repo", tmp_path / "project"
    repo.mkdir()
    project.mkdir()
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(g + ["init", "-q"], check=True)

    def commit(sec0_text, other_text):
        for f in PL.FROZEN:
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            (repo / f).write_text(f"{f} {sec0_text}\n")
        (repo / "other.txt").write_text(other_text + "\n")
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-q", "-m", sec0_text + other_text], check=True)
        return subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    old, mid, head = commit("v0", "a"), commit("v1", "a"), commit("v1", "b")
    monkeypatch.setattr(PL, "REPO", repo)
    monkeypatch.setattr(PL, "SWITCH_BASE", old)
    monkeypatch.setattr(PL, "FROZEN4_BASE", old)
    monkeypatch.setenv("PROJECT", str(project))
    real_run = subprocess.run

    def run(cmd, *a, **kw):
        if list(cmd)[:1] == ["sacct"]:
            pytest.fail("frozen-check called sacct")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    return types.SimpleNamespace(old=old, mid=mid, head=head, project=project,
                                 led=project / "ledger" / "runs_t12s33")


def put(sec0, commit, job="23000001", pt=PL.Point("muonw", "95", 524288)):
    """A run ledger of 3-3 submitted at commit."""
    return make_rec(sec0.project, pt, 3250, 1, job=job, commit=commit, submit_commit=commit)


def frozen_check(capsys, *args):
    code = PL.main(["frozen-check", *args])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def sec0_lines(out):
    return [x for x in out.splitlines() if "spec 14-6 sec. 0" in x]


def unchanged(c):
    return f"the files of spec 14-6 sec. 0: unchanged since {c} (a commit of the runs so far)"


def test_23_no_ledger_no_run_yet(sec0, capsys):
    for led in ("absent", "empty"):
        if led == "empty":
            sec0.led.mkdir(parents=True)
        code, out, err = frozen_check(capsys)
        assert code == 0 and err == ""
        assert out.splitlines() == [f"the 27 files of revision 7 (7): unchanged since {sec0.old}",
                                    f"the 4 frozen files of stage 3-1: unchanged since {sec0.old}",
                                    "the files of spec 14-6 sec. 0: no run yet, not compared"]


def test_23_a_ledger_at_head(sec0, capsys):
    rec = put(sec0, sec0.head)
    code, out, err = frozen_check(capsys)
    assert code == 0 and err == "" and sec0_lines(out) == [unchanged(sec0.head)]
    assert rec["run_id"] not in out and str(sec0.project) not in out


@pytest.mark.parametrize("which,exit_git", [("old", 1), ("absent", 128)])
def test_23_a_ledger_whose_files_of_sec_0_differ(sec0, capsys, which, exit_git):
    c = sec0.old if which == "old" else "c" * 40  # absent: a commit this repository does not have
    rec = put(sec0, c)
    code, out, err = frozen_check(capsys)
    assert code == 1 and sec0_lines(out) == []
    assert err == f"ERROR: the files of spec 14-6 sec. 0 changed since {c} (git diff exit {exit_git})\n"
    assert rec["run_id"] not in out + err and str(sec0.project) not in out + err


def test_23_the_commits_of_several_ledgers(sec0, capsys):
    put(sec0, sec0.head, job="1")
    put(sec0, sec0.mid, job="2")
    put(sec0, sec0.head, job="3")
    code, out, err = frozen_check(capsys)
    assert code == 0 and err == ""
    assert sec0_lines(out) == [unchanged(c) for c in sorted({sec0.mid, sec0.head})]  # each commit once, in text order
    put(sec0, sec0.old, job="4")
    code, out, err = frozen_check(capsys)
    assert code == 1 and sec0_lines(out) == [unchanged(c) for c in sorted({sec0.mid, sec0.head})]
    assert err == f"ERROR: the files of spec 14-6 sec. 0 changed since {sec0.old} (git diff exit 1)\n"


@pytest.mark.parametrize("value", ["missing", None, 40, "short", "long", "upper", "g" * 40])
def test_23_a_ledger_without_a_submit_commit_of_40_hexadecimal_digits(sec0, capsys, value):
    put(sec0, sec0.head, job="1")
    rec = put(sec0, sec0.head, job="2")
    path = sec0.led / f"{rec['run_id']}.json"
    data = json.loads(path.read_text())
    given = dict(short=sec0.head[:39], long=sec0.head + "0", upper=sec0.head.upper()).get(value, value)
    if value == "missing":
        del data["submit_commit"]
    else:
        data["submit_commit"] = given
    path.write_text(json.dumps(data))
    code, out, err = frozen_check(capsys)
    assert code == 1 and out == ""
    assert err == "ERROR: a run ledger of 3-3 has no submit_commit of 40 hexadecimal digits (spec 14-6 sec. 23)\n"
    assert rec["run_id"] not in err and str(sec0.project) not in err
    assert not (isinstance(given, str) and given in err)


def test_23_a_ledger_being_written_is_read_again_once(sec0, capsys, monkeypatch):
    put(sec0, sec0.head, job="1")
    part = sec0.led / "exp03-step6-muoncmp-s3_q95_muon1_B524288_K3250_s1_j2.json"
    part.write_text('{"run_id": "exp03-step6')  # a running job is writing it
    slept = []
    real = PL.submit_commits
    assert real.__defaults__ == (time.sleep,) and PL.REREAD_S == 5

    def done_writing(s):
        slept.append(s)
        part.unlink()
        put(sec0, sec0.mid, job="2", pt=PL.Point("muon1", "95", 524288))
    monkeypatch.setattr(PL, "submit_commits", lambda d: real(d, sleep=done_writing))
    code, out, err = frozen_check(capsys)
    assert code == 0 and err == "" and slept == [5]
    assert sec0_lines(out) == [unchanged(c) for c in sorted({sec0.mid, sec0.head})]


def test_23_a_ledger_still_not_json_exits_2_with_the_type_only(sec0, capsys, monkeypatch):
    put(sec0, sec0.head, job="1")
    rid = "exp03-step6-muoncmp-s3_q95_muon1_B524288_K3250_s1_j2"
    (sec0.led / f"{rid}.json").write_text('{"run_id": "' + rid)
    slept = []
    real = PL.submit_commits
    monkeypatch.setattr(PL, "submit_commits", lambda d: real(d, sleep=slept.append))
    code, out, err = frozen_check(capsys)
    assert code == 2 and out == "" and err == "ERROR: JSONDecodeError\n" and slept == [5]


@pytest.mark.parametrize("project", [None, ""])
def test_23_no_project_exits_1(sec0, capsys, monkeypatch, project):
    put(sec0, sec0.head)
    if project is None:
        monkeypatch.delenv("PROJECT")
    else:
        monkeypatch.setenv("PROJECT", project)
    code, out, err = frozen_check(capsys)
    assert code == 1 and out == ""
    assert err == "ERROR: PROJECT is not set; the run ledgers of 3-3 cannot be read (spec 14-6 sec. 23)\n"


def test_23_sacct_is_not_read(sec0, capsys):
    with pytest.raises(pytest.fail.Exception):  # the stand-in of the fixture catches a call of sacct
        PL.sacct_jobs_text()
    put(sec0, sec0.head)
    code, out, err = frozen_check(capsys)
    assert code == 0 and sec0_lines(out) == [unchanged(sec0.head)]


def test_23_first_and_no_first_do_not_read_the_ledgers(sec0, capsys):
    put(sec0, sec0.old)  # the ledgers alone would fail the check
    code, out, err = frozen_check(capsys, "--no-first")
    assert code == 0 and err == "" and sec0_lines(out) == [
        "the files of spec 14-6 sec. 0: no submission yet, not compared"]
    code, out, err = frozen_check(capsys, "--first", sec0.mid)
    assert code == 0 and err == "" and sec0_lines(out) == [
        f"the files of spec 14-6 sec. 0: unchanged since the first submission's commit {sec0.mid}"]
    code, out, err = frozen_check(capsys, "--first", sec0.old)
    assert code == 1 and err == ("ERROR: the files of spec 14-6 sec. 0 changed since the first submission's commit "
                                 f"{sec0.old} (git diff exit 1)\n")
