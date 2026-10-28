"""Spec 13-3 sec. 10 (exp03 TODO11, the 4.2 check): the layout of the probes and the reference in one backward, the
checks against TODO7 and of the val loss, the analysis (r_real, the B ratio built as the synthetic model, the verdict
at its edges, the absolute-bias width, the registered predictions read unchanged, the output directory), the ledger,
the job and submit scripts (DRY_RUN, stand-ins for squeue, sacct, sbatch, nvidia-smi and python), the W&B upload, and
the SHA-256 of the files that must not change. CPU only, no network, no GPU. Helpers shared with TODO3, TODO7 and TODO8
come from their test files."""
import copy
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_todo3_sweep as T3  # noqa: E402
import test_todo7_gns as T7  # noqa: E402
import track3_cbs_check42 as C  # noqa: E402
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_check42_analysis as A  # noqa: E402
import track3_check42_ledger as L  # noqa: E402
import track3_gns_ledger as GL  # noqa: E402
import track3_gns_probe as G  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import upload_track3_check42_wandb as UW  # noqa: E402

F64 = torch.float64
TOL = 1e-12
SMALL = dict(mb_seq=2, probes=4, probe_groups=4, ref_k=2)  # 16 microbatches of 2; the reference R = 8, b = 4
PRED = EXP / "todo" / "todo11" / "check42_predictions.json"


def rel(a, b):
    return abs(a - b) / abs(b)


def mat_close(a, b, tol=TOL):
    return float((a - b).abs().max()) <= tol * max(float(b.abs().max()), 1e-300)


def tiny(seed=0):
    model = T7.tiny_model(seed).double()  # GPT(97, 1, 128): 6 Muon matrices
    names, params = G.muon_matrices(model)
    return model, names, params


def region(n_seq=32, seq_len=16, seed=1):
    gen = torch.Generator().manual_seed(seed)
    buf = torch.randint(0, 97, (n_seq * seq_len + 1,), generator=gen)
    return buf[:-1].to(torch.int32).view(n_seq, seq_len), buf[1:].view(n_seq, seq_len)


def microbatch_grads(model, params, inputs, targets, mb):
    return [[g.detach().to(F64) for g in torch.autograd.grad(model(inputs[i:i + mb], targets[i:i + mb]), params)]
            for i in range(0, inputs.shape[0], mb)]


def sums_equal(a, b, tol=TOL):
    for key in ("shift", "S_row", "S_col", "sum_a", "sum_b", "Y"):
        for x, y in zip(getattr(a, key), getattr(b, key)):
            if (x is None) != (y is None) or (x is not None and not mat_close(x, y, tol)):
                return False
    return a.count == b.count and (a.R, a.b) == (b.R, b.b)


# ----------------------------------------------------------------------------- 1. the layout of one backward

def test_layout_of_the_probes_and_the_reference():
    model, names, params = tiny()
    x, y = region()
    mb = microbatch_grads(model, params, x, y, 2)  # 16 summed-loss gradients of 2 sequences
    kept = {}

    def keep(q, sums):
        kept[q] = copy.deepcopy(sums)
    timer = E.Timer()
    probes, ref = C.accumulate(model, params, names, x, y, 5, timer, layout=SMALL, keep=keep)
    assert all(p.grad is None for p in model.parameters())
    assert [p["q"] for p in probes] == [0, 1, 2, 3] and probes[1]["microbatches"] == [4, 7]
    assert timer.seconds["forward_backward"] > 0 and timer.seconds["copy_accumulate"] > 0
    shapes = [tuple(p.shape) for p in params]
    for q in range(4):  # probe q: its own 4 microbatches, each a group of b = 2
        want = P.MuonHSums2.from_groups([[g / 2 for g in mb[j]] for j in range(4 * q, 4 * q + 4)], 2)
        assert sums_equal(kept[q], want), q
        assert (kept[q].R, kept[q].b) == (4, 2)
        direct = P.composite2(P.matrix_values2(want, params, names=names), 4, 2, C.BETA, 5)
        assert rel(probes[q]["N"], direct["N"]) < TOL and rel(probes[q]["muonh"]["d0t0"]["D"],
                                                              direct["muonh"]["d0t0"]["D"]) < TOL
    # the reference: 2 microbatches summed, over b = 4, R = 8
    groups = [[(a + c) / 4 for a, c in zip(mb[2 * k], mb[2 * k + 1])] for k in range(8)]
    ref_sums = P.MuonHSums2.from_groups(groups, 4)
    want = P.composite2(P.matrix_values2(ref_sums, params, names=names), 8, 4, C.BETA, 5)
    for key in ("N", "N_s1"):
        assert rel(ref[key], want[key]) < TOL
    for form in P.FORMS:
        assert rel(ref["muonh"][form]["D"], want["muonh"][form]["D"]) < TOL
    assert (ref["R"], ref["b"]) == (8, 4) and len(ref["matrices"]) == len(shapes)
    # its halves are probes 0-1 and 2-3: the sum of a half's groups is the mean of its two probes' sums
    for l in range(len(shapes)):
        for half, qs in (("sum_a", (0, 1)), ("sum_b", (2, 3))):
            pr = sum(kept[q].sum_a[l] + kept[q].sum_b[l] for q in qs) / 2
            assert mat_close(getattr(ref_sums, half)[l], pr)


def test_dropping_the_probes_leaves_the_reference_as_it_is():
    model, names, params = tiny(seed=2)
    x, y = region(seed=3)
    held = []
    _, ref_kept = C.accumulate(model, params, names, x, y, 3, E.Timer(), layout=SMALL,
                               keep=lambda q, s: held.append(s))
    _, ref_dropped = C.accumulate(model, params, names, x, y, 3, E.Timer(), layout=SMALL)
    # the reference alone, from spec 13-2 feed_many with no probe at all
    alone = P.MuonHSums2([tuple(p.shape) for p in params], 8, 4)
    P.feed_many([(alone, 2)], P.probe_grads(model, params, x, y, 2), 2)
    want = P.composite2(P.matrix_values2(alone, params, names=names), 8, 4, C.BETA, 3)
    for r in (ref_kept, ref_dropped):
        assert r["N"] == want["N"] and r["s1"]["d0"]["D"] == want["s1"]["d0"]["D"]
        assert [m["rho_row"] for m in r["matrices"]] == [m["rho_row"] for m in want["matrices"]]
    assert len(held) == 4


def test_the_layout_of_the_job_is_spec_13_3():
    assert C.LAYOUT == dict(mb_seq=8, probes=8, probe_groups=1024, ref_k=8)
    n_mb = C.LAYOUT["probes"] * C.LAYOUT["probe_groups"]
    assert n_mb * C.LAYOUT["mb_seq"] == 65_536 == G.N_MB * G.MBS  # TODO7's region
    assert n_mb // C.LAYOUT["ref_k"] == 1024 and C.LAYOUT["ref_k"] * C.LAYOUT["mb_seq"] == 64 == G.MBS


def test_the_region_size_is_checked():
    model, names, params = tiny()
    x, y = region(n_seq=30)
    with pytest.raises(ValueError, match="probes of"):
        C.accumulate(model, params, names, x, y, 1, E.Timer(), layout=SMALL)


def test_a_nan_stops_with_every_p_grad_none():
    model, names, params = tiny()
    with torch.no_grad():
        model.proj.weight[0, 0] = math.nan
    x, y = region()
    with pytest.raises(P.ProbeError, match="the loss of microbatch 0"):
        C.accumulate(model, params, names, x, y, 1, E.Timer(), layout=SMALL)
    assert all(p.grad is None for p in model.parameters())


def test_an_invalid_covariance_stops(monkeypatch):
    model, names, params = tiny()
    x, y = region()
    real = P.composite2

    def bad(*a, **kw):
        est = real(*a, **kw)
        est.update(invalid=True, invalid_reason="eigenvalue ratio below -1e-10: blocks.0.attn.q.weight")
        return est
    monkeypatch.setattr(P, "composite2", bad)
    with pytest.raises(C.Check42Stop, match="probe 0: eigenvalue ratio below"):
        C.accumulate(model, params, names, x, y, 1, E.Timer(), layout=SMALL)
    assert all(p.grad is None for p in model.parameters())


# ----------------------------------------------------------------------------- 2. TODO7's record, 3. the val loss

def fake_ref(values):
    return dict(N_s1=values["num_s1_seq"], s1=dict(d0=dict(D=values["den_s1"]), di=dict(D=values["d_low"])),
                simple=dict(tr_sigma=values["tr_sigma"], grad_sq=values["grad_sq"]))


@pytest.mark.parametrize("key", ["num_s1_seq", "den_s1", "d_low", "tr_sigma", "grad_sq"])
def test_todo7_check_at_one_percent(key):
    want = L.POINTS[0]["todo7"]
    rec = C.todo7_check(fake_ref(want), want)
    assert rec["rel_diff"] == {k: 0.0 for k in want} and rec["limit"] == 0.01
    for factor, stops in ((1.0099, False), (0.9901, False), (1.0101, True), (0.9899, True)):
        got = dict(want, **{key: want[key] * factor})
        if stops:
            with pytest.raises(C.Check42Stop, match=key) as e:
                C.todo7_check(fake_ref(got), want)
            assert set(e.value.details["rel_diff"]) == set(want)  # all five are recorded
        else:
            assert rel(C.todo7_check(fake_ref(got), want)["rel_diff"][key], abs(factor - 1)) < 1e-9


def test_val_loss_check_at_5e_4():
    v7 = L.POINTS[1]["todo7_val_loss"]
    assert C.check_val(v7 + 4.99e-4, v7)["diff"] == pytest.approx(4.99e-4)
    assert C.check_val(v7 - 4.99e-4, v7)["limit"] == 5e-4
    for v in (v7 + 5.01e-4, v7 - 5.01e-4, math.nan, math.inf):
        with pytest.raises(C.Check42Stop, match="val loss"):
            C.check_val(v, v7)


def test_the_environment_of_the_measurement(tmp_path):
    assert C.load_env(dict(CHECK42_OUT=str(tmp_path / "o")))["out"] == tmp_path / "o"
    for env, message in ((dict(CHECK42_OUT=str(tmp_path / "o"), CHECK42_X="1"), "unknown variables"),
                         (dict(), "CHECK42_OUT is required"), (dict(CHECK42_OUT=str(tmp_path)), "exists")):
        with pytest.raises(SystemExit, match=message):
            C.load_env(env)


def test_the_data_region_must_be_todo7s(monkeypatch):
    rec = dict(sha256="0" * 64, file="f")
    monkeypatch.setattr(G, "train_region", lambda load: (torch.zeros(1024 * 2 + 1, dtype=torch.int32)[:-1],
                                                         torch.zeros(2048, dtype=torch.int32), rec))
    with pytest.raises(C.Check42Stop, match="TODO7's is 8a9cde7b"):
        C.data_region("cpu")
    rec["sha256"] = L.DATA_SHA256
    x, y, got = C.data_region("cpu")
    assert x.shape == (2, 1024) and x.dtype == torch.int32 and y.dtype == torch.int64 and got is rec


def save_payload(model, step):
    return dict(step=step, model=model.state_dict(), optimizers=[], data_position={}, config={}, batch_tokens=1,
                train_steps=1, code_sha256=G.CODE_SHA256["track3_sweep36_tuned.py"],
                common_sha256=G.CODE_SHA256["track3_sweep_common.py"], torch="2.14.0", saved_at="t")


def test_one_point_end_to_end_on_cpu(tmp_path, monkeypatch):
    """measure() on a tiny model and region: the save read through TODO7's load_point, the val loss, the 4 probes and
    the reference of SMALL, TODO7's check (given the reference's own values) and the JSON written strictly."""
    model, names, params = tiny(seed=4)
    x, y = region(seed=5)
    vx, vy = region(n_seq=64, seq_len=16, seed=6)
    monkeypatch.setattr(C, "LAYOUT", SMALL)
    path = tmp_path / "step002844.pt"
    torch.save(save_payload(model, 2844), path)
    sha = SL.sha256_file(path)
    pt = dict(L.POINTS[0], save_sha256=sha)
    led = tmp_path / "project" / "ledger" / "runs"
    led.mkdir(parents=True)
    (led / f"{pt['parent_run_id']}.json").write_text(json.dumps(dict(
        run_id=pt["parent_run_id"], job_id=pt["parent_job_id"], batch_tokens=pt["batch_tokens"],
        train_steps=pt["train_steps"], saves=[dict(step=2844, path=str(path), sha256=sha)])))
    monkeypatch.setenv("PROJECT", str(tmp_path / "project"))
    pt["todo7_val_loss"] = G.val_loss(model, vx, vy)
    model.train()
    _, ref = C.accumulate(model, params, names, x, y, 2845, E.Timer(), layout=SMALL)
    pt["todo7"] = dict(num_s1_seq=ref["N_s1"], den_s1=ref["s1"]["d0"]["D"], d_low=ref["s1"]["di"]["D"],
                       tr_sigma=ref["simple"]["tr_sigma"], grad_sq=ref["simple"]["grad_sq"])
    out = C.measure(pt, model, (x, y), (vx, vy), dict(todo="todo11"), first_call=True)
    assert (out["point"], out["step"], out["j"], out["K"], out["first_call"]) == ("P1", 2844, 7, 2845, True)
    assert len(out["probes"]) == 4 and out["reference"]["R"] == 8 and out["val_loss_check"]["diff"] == 0.0
    assert out["todo7_check"]["rel_diff"] == {k: 0.0 for k in pt["todo7"]}
    assert set(out["seconds"]) == {"load", "val_loss", "forward_backward", "copy_accumulate", "decomposition_probes",
                                   "decomposition_reference", "estimate_probes", "estimate_reference",
                                   "gradients_and_estimates", "total"}
    assert len(out["seconds"]["decomposition_probes"]) == 4 and out["max_memory_allocated_bytes"] is None
    json.dumps(out, allow_nan=False)
    with pytest.raises(G.ProbeStop, match="SHA-256"):  # a save line that is not spec 13-3 sec. 1's
        C.measure(dict(pt, save_sha256="0" * 64), model, (x, y), (vx, vy), {}, first_call=False)


# ----------------------------------------------------------------------------- 4. the analysis

def est(N, N_s1, cD0, cDi, D0, Di, up=None, lo=None, radial=(0.1, 0.2)):
    return dict(N=N, N_s1=N_s1, muonh=dict(d0t0=dict(D=cD0), dit0=dict(D=cDi), up=dict(D=up or cD0 * 0.9),
                                           lo=dict(D=lo or cDi * 0.8)),
                s1=dict(d0=dict(D=D0), di=dict(D=Di)), radial=dict(up_over_d0=radial[0], lo_over_di=radial[1]))


def fake_point(pt, probes, ref):
    return dict(point=pt["name"], label=pt["label"], parent_run_id=pt["parent_run_id"], step=pt["step"], j=pt["j"],
                save_sha256=pt["save_sha256"], val_loss=pt["todo7_val_loss"], probes=probes, reference=ref,
                todo7_check=dict(rel_diff=dict(num_s1_seq=1e-3, den_s1=2e-3)), seconds=dict(total=600.0),
                max_memory_allocated_bytes=12345)


def probes_for(r_num, r_den, n=8, spread=0.0):
    """8 probes against a reference of 1s: mean N = r_num, mean sum c D0 = r_den (with a symmetric spread)."""
    out = []
    for q in range(n):
        s = spread * (1 if q % 2 else -1)
        out.append(est(r_num * (1 + s), 2 * r_num, r_den * (1 + s), 0.9, 2 * r_den, 1.8))
    return out


REF = est(1.0, 2.0, 1.0, 0.8, 2.0, 1.5)


def test_r_real_is_the_ratio_of_the_means():
    probes = [est(1.0, 2.0, 1.0, 0.9, 2.0, 1.8), est(3.0, 2.0, 2.0, 0.9, 2.0, 1.8)]
    r, b = A.ratios(probes, REF)
    assert r["N"] == 2.0 and r["cD0"] == 1.5 and r["cDi"] == pytest.approx(0.9 / 0.8)
    assert b["core_D0"] == pytest.approx((2.0 / 1.0) ** 2 / (1.5 / 1.0) ** 2)
    per_probe = sum((p["N"] / 1.0) ** 2 / (p["muonh"]["d0t0"]["D"] / 1.0) ** 2 for p in probes) / 2
    assert abs(b["core_D0"] - per_probe) > 0.1  # not the mean of the per-probe ratios
    assert b["s1_D0"] == pytest.approx((2.0 / 2.0) ** 2 / (2.0 / 2.0) ** 2)
    assert b["core_Di"] == pytest.approx(4.0 / (0.9 / 0.8) ** 2)
    assert A.ratio_of_means([est(1, 1, 1, -1, 1, 1)], REF, "cDi") is None  # a denominator below 0: no ratio


def test_the_verdict_at_its_edges():
    lo, hi = 0.3575, 0.4963
    for v, want in ((lo, True), (hi, True), (math.nextafter(lo, 0), False), (math.nextafter(hi, 1), False),
                    (None, False)):
        assert A.inside(v, [lo, hi]) is want


def run_analysis(tmp_path, values, predictions=PRED, **kw):
    d = tmp_path / "points"
    d.mkdir(exist_ok=True)
    for pt, (rn, rd) in zip(L.POINTS, values):
        (d / f"point_step{pt['step']:06d}.json").write_text(json.dumps(fake_point(pt, probes_for(rn, rd), REF)))
    return A.analyse(d, predictions, **kw)


def predicted(label, orient="random", w="c", key="r_B_D0"):
    return json.loads(PRED.read_text())[label][orient][w][key]


def test_both_points_must_be_inside_for_a_pass(tmp_path):
    r1, r2 = predicted(L.POINTS[0]["label"]), predicted(L.POINTS[1]["label"])
    inside_both = [(1.0, 1 / math.sqrt(r1)), (1.0, 1 / math.sqrt(r2))]  # r_real(B_core, D0) = the prediction
    s = run_analysis(tmp_path, inside_both)
    assert s["primary"]["passed"] is True and s["primary"]["inside"] == {"P1": True, "P2": True}
    assert s["points"]["P1"]["primary"]["value"] == pytest.approx(r1)
    one_out = [inside_both[0], (1.0, 1 / math.sqrt(1.2 * r2))]  # P2 at 0.83 x its prediction: below 0.85
    s = run_analysis(tmp_path, one_out)
    assert s["primary"]["passed"] is False and s["primary"]["inside"] == {"P1": True, "P2": False}
    # the secondary range is recorded and reaches to 1.18 x the aligned orientation's prediction
    ra = predicted(L.POINTS[0]["label"], "aligned")
    s = run_analysis(tmp_path, [(1.0, 1 / math.sqrt(1.1 * ra)), inside_both[1]])
    assert s["points"]["P1"]["primary"]["inside"] is False and s["points"]["P1"]["secondary"]["inside"] is True
    assert s["secondary"]["inside"]["P1"] is True and "not a verdict" in s["secondary"]["note"]


def test_the_ranges_come_from_the_registered_file(tmp_path):
    pred = json.loads(PRED.read_text())
    s = run_analysis(tmp_path, [(1.0, 1.0), (1.0, 1.0)])
    for pt in L.POINTS:
        a = s["points"][pt["name"]]
        assert a["primary"]["range"] == pred[pt["label"]]["primary_range"]
        assert a["secondary"]["range"] == pred[pt["label"]]["secondary_range"]
    assert s["points"]["P1"]["primary"]["range"] == pytest.approx([0.3575, 0.4963], abs=5e-5)
    assert s["points"]["P2"]["primary"]["range"] == pytest.approx([0.7494, 1.0403], abs=5e-5)


def test_the_predictions_are_read_unchanged_and_checked(tmp_path):
    before = hashlib.sha256(PRED.read_bytes()).hexdigest()
    s = run_analysis(tmp_path, [(1.0, 1.0), (1.0, 1.0)])
    assert hashlib.sha256(PRED.read_bytes()).hexdigest() == before == s["predictions"]["sha256"]
    pred = json.loads(PRED.read_text())
    for change in (lambda p: p["1x j=7 (step 2844)"]["real_seen"].update(val_loss=3.3),
                   lambda p: p["4x j=1 (step 102)"]["real_seen"]["s1_totals"].update(d_low=1.0),
                   lambda p: p["1x j=7 (step 2844)"].update(primary_range=[0.35, 0.5]),
                   lambda p: p["4x j=1 (step 102)"].update(secondary_range=[0.7, 1.2])):
        bad = copy.deepcopy(pred)
        change(bad)
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            A.load_predictions(path)


def test_the_recorded_items(tmp_path):
    s = run_analysis(tmp_path, [(1.0, 1.5), (1.0, 1.1)])
    a = s["points"]["P1"]
    rec = a["recorded"]
    assert rec["numerator"]["r_N"] == pytest.approx(1.0) and rec["numerator"]["predicted"] == 1.0
    assert rec["d0"]["r_cD0"] == pytest.approx(1.5)
    assert rec["d0"]["predicted"] == dict(random=predicted("1x j=7 (step 2844)", key="r_D0"),
                                          aligned=predicted("1x j=7 (step 2844)", "aligned", key="r_D0"))
    # the width of the absolute bias: the same weights in each row, never mixed (spec 13-3 revision 1)
    main = a["r_real_b"]["core_D0"]
    assert rec["abs_bias"]["main"]["range"] == pytest.approx([main * (0.8 / 1.0) ** 2, main])
    assert rec["abs_bias"]["main"]["predicted"]["random"] == predicted("1x j=7 (step 2844)", key="abs_bias_B_D0")
    s1 = a["r_real_b"]["s1_D0"]
    assert rec["abs_bias"]["s1"]["range"] == pytest.approx([s1 * (1.5 / 2.0) ** 2, s1])
    assert rec["abs_bias"]["s1"]["predicted"] is None and "no S1 numerator bias" in rec["abs_bias"]["s1"][
        "predicted_note"]
    assert rec["abs_bias"]["s1"]["predicted_D0_8192_over_G"]["random"] == predicted(
        "1x j=7 (step 2844)", w="s1", key="D0_8192_over_G")
    assert rec["ref_d0_over_di_sq"]["value"] == pytest.approx((1.0 / 0.8) ** 2)
    assert rec["width_8192"]["value"] == pytest.approx((1.5 / 0.9) ** 2)
    assert rec["cv_probes"]["cv_cD0"] == 0.0 and rec["cv_probes"]["flag"] is False
    assert rec["extrapolation_s1"]["predicted"]["r_D0"] == pytest.approx(1.4723260137913938)
    assert rec["s1"]["predicted"]["random"] == pytest.approx(0.4192802866135621)


def test_the_coefficient_of_variation_flag(tmp_path):
    d = tmp_path / "points"
    d.mkdir()
    for pt, spread in zip(L.POINTS, (0.004, 0.006)):
        (d / f"point_step{pt['step']:06d}.json").write_text(
            json.dumps(fake_point(pt, probes_for(1.0, 1.2, spread=spread), REF)))
    s = A.analyse(d)
    cv1, cv2 = (s["points"][p]["recorded"]["cv_probes"] for p in ("P1", "P2"))
    # 8 values 1.2 (1 -+ s): the sample standard deviation (n - 1) over the mean
    assert cv1["cv_cD0"] == pytest.approx(0.004 * math.sqrt(8 / 7)) and cv1["flag"] is False
    assert cv2["cv_cD0"] == pytest.approx(0.006 * math.sqrt(8 / 7)) and cv2["flag"] is True and s["cv_flag"]


def test_the_output_directory_and_the_ledger_gate(tmp_path):
    run_analysis(tmp_path, [(1.0, 1.0), (1.0, 1.0)])
    out = tmp_path / "work" / "analysis"
    assert A.main(["--points", str(tmp_path / "points"), "--out-dir", str(out)]) == 0
    s = json.loads((out / "check42_summary.json").read_text())
    rows = (out / "check42_points.csv").read_text().splitlines()
    assert s["todo"] == "todo11" and rows[0].split(",") == list(A.CSV_COLUMNS) and len(rows) == 3
    assert A.OUT_DIR == REPO / "experiments" / "exp03_track3_baseline" / "results"  # the default (the Mac)
    led = tmp_path / "ledger.json"
    for status, invalid, code in (("complete", None, 0), ("stopped", None, 1), ("complete", True, 1)):
        rec = dict(run_id="exp03-step5-check42_muonw_j1", job_id="1", status=status)
        if invalid:
            rec["invalid"] = True
        led.write_text(json.dumps(rec))
        assert A.main(["--points", str(tmp_path / "points"), "--out-dir", str(out), "--ledger", str(led)]) == code


def test_the_points_are_checked_to_be_the_registered_ones(tmp_path):
    d = tmp_path / "points"
    d.mkdir()
    for pt in L.POINTS:
        p = fake_point(pt, probes_for(1.0, 1.0), REF)
        if pt["name"] == "P2":
            p["save_sha256"] = "0" * 64
        (d / f"point_step{pt['step']:06d}.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="not P2"):
        A.analyse(d)


# ----------------------------------------------------------------------------- 5. the ledger and the scripts

@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    """invalidate tags the W&B runs; no network in the tests."""
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, tag="invalid": [])


def with_saves(monkeypatch, parents):
    """POINTS with the SHA-256 of the stand-in saves (the real ones are spec 13-3 sec. 1's)."""
    pts = []
    for pt in L.POINTS:
        line = [s for s in parents[pt["batch_tokens"]]["saves"] if s["step"] == pt["step"]][0]
        pts.append(dict(pt, save_sha256=line["sha256"]))
    monkeypatch.setattr(L, "POINTS", tuple(pts))
    return pts


def start(led, root, job, **kw):
    return L.start_record(led, job, T3.COMMIT, "NVIDIA H100 80GB HBM3", 1, T7.manifest_of(root), {"torch": "2.14.0"},
                          root / "pip_freeze.txt", root / "runs" / f"exp03-check42_j{job}", "host", **kw)


def test_ledger_names_fields_and_checks(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    parents = T7.todo8_parents(led, tmp_path)
    with pytest.raises(SL.LedgerError, match="spec 13-3 sec. 1 says 906c3496"):  # the stand-in saves are not real
        L.precheck(led, T7.manifest_of(tmp_path))
    with_saves(monkeypatch, parents)
    rec = start(led, tmp_path, "99999999")
    assert rec["run_id"] == "exp03-step5-check42_muonw_j99999999" and len(rec["run_id"]) <= 64
    assert L.RUN_ID.match(rec["run_id"]) and len(L.run_id("9" * 37)) == 64
    with pytest.raises(SL.LedgerError, match="at most 64"):
        L.run_id("9" * 38)
    assert all(rec[k] not in (None, "") for k in TL.REQUIRED_AT_START)
    assert (rec["experiment"], rec["role"], rec["method"], rec["wandb_group"], rec["todo"], rec["seed_role"],
            rec["global_sequences"], rec["tokens_per_update"], rec["hard_gpu_hour_cap"]) == (
        "exp03", "step5_check", "muonw_dang_tuned", "exp03-step5-check42", "todo11", "probe", 65536, 67108864, 1)
    assert rec["data_manifest_hash"] == parents[524288]["data_manifest_hash"] == parents[2097152]["data_manifest_hash"]
    assert rec["steps"] == [2844, 102] and [p["job_id"] for p in rec["parents"]] == ["49883652", "49883655"]
    assert rec["parent_checkpoint"] == [str(Path(parents[524288]["save_dir"]) / "step002844.pt"),
                                        str(Path(parents[2097152]["save_dir"]) / "step000102.pt")]
    assert set(rec["code_sha256"]) == {L.MEASURE, L.LEDGER, L.ANALYSIS, *L.CODE_SHA256}
    assert rec["results_dir"].endswith("/check42") and rec["analysis_dir"].endswith("/analysis")
    with pytest.raises(SL.LedgerError, match="the time limit is 1 h"):
        L.start_record(led, "1", T3.COMMIT, "g", 2, T7.manifest_of(tmp_path), {}, tmp_path / "pip_freeze.txt",
                       tmp_path / "w", "h")


@pytest.mark.parametrize("batch, change, message", [
    (524288, dict(status="failed"), "status 'failed', not complete"), (2097152, dict(is_round1=False), "is_round1"),
    (2097152, dict(hparams_match=False), "hparams_match False"), (524288, dict(invalid=True), "marked invalid"),
    (2097152, dict(manifest_sha256="0" * 64), "manifest")])
def test_precheck_refuses_parents_that_are_not_ready(tmp_path, monkeypatch, batch, change, message):
    led = tmp_path / "ledger"
    parents = T7.todo8_parents(led, tmp_path, {batch: change})
    with_saves(monkeypatch, parents)
    with pytest.raises(SL.LedgerError, match=message):
        L.precheck(led, T7.manifest_of(tmp_path))


def test_precheck_checks_the_saves_and_the_files(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    parents = T7.todo8_parents(led, tmp_path)
    with_saves(monkeypatch, parents)
    assert L.precheck(led, T7.manifest_of(tmp_path))[1][-1] == "no valid check42 ledger"
    f = Path(parents[2097152]["save_dir"]) / "step000102.pt"
    f.write_bytes(b"changed")
    with pytest.raises(SL.LedgerError, match="step000102.pt: its SHA-256 differs"):
        L.precheck(led, T7.manifest_of(tmp_path))
    f.unlink()
    with pytest.raises(SL.LedgerError, match="step000102.pt is missing"):
        L.precheck(led, T7.manifest_of(tmp_path))


def test_precheck_refuses_changed_files(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    with_saves(monkeypatch, T7.todo8_parents(led, tmp_path))
    monkeypatch.setitem(L.CODE_SHA256, "scripts/track3_cbs_probe.py", "0" * 64)
    with pytest.raises(SL.LedgerError, match="track3_cbs_probe.py"):
        L.precheck(led, T7.manifest_of(tmp_path))


def finished(led, root, job, points, stopped=None, exit_code=0, stopped_cap=False, **kw):
    rec = start(led, root, job, **kw)
    path = SL.start(led, rec)
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    for p in points:
        (res / f"point_step{p['step']:06d}.json").write_text(json.dumps(p))
    if stopped:
        (res / "stopped.json").write_text(json.dumps(dict(reason=stopped)))
    L.finish(path, exit_code, stopped_cap)
    return path


def two_points():
    return [dict(point=pt["name"], step=pt["step"], j=pt["j"], val_loss=pt["todo7_val_loss"],
                 todo7_check=dict(rel_diff=dict(den_s1=0.002)), seconds=dict(total=500.0),
                 max_memory_allocated_bytes=1 << 34, data_region=dict(sha256=L.DATA_SHA256)) for pt in L.POINTS]


def test_finish_statuses_and_the_retry_rule(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    with_saves(monkeypatch, T7.todo8_parents(led, tmp_path))
    path = finished(led, tmp_path, "10", two_points())
    rec = TL.read_ledger(path)
    assert rec["status"] == "complete" and [p["point"] for p in rec["points"]] == ["P1", "P2"]
    assert rec["data_region"]["sha256"] == L.DATA_SHA256 and len(rec["artifact_paths"]) == 2
    with pytest.raises(SL.LedgerError, match="valid check42 ledgers exist"):
        L.precheck(led, T7.manifest_of(tmp_path))
    with pytest.raises(SL.LedgerError, match="complete"):
        L.precheck(led, T7.manifest_of(tmp_path), retry_of_job="10")
    cases = (("11", dict(points=two_points()[:1], stopped="NaN at P2", exit_code=2), "stopped", False),
             ("12", dict(points=two_points()[:1], stopped_cap=True), "timeout", True),
             ("13", dict(points=two_points()[:1], exit_code=1), "failed", True),
             ("14", dict(points=two_points(), exit_code=1), "failed", True))
    for job, kw, status, retry in cases:
        for r in L.valid(led):
            L.invalidate(led, r["job_id"], "the next case")
        rec = TL.read_ledger(finished(led, tmp_path, job, **kw))
        assert rec["status"] == status, (job, rec["status_note"])
        if retry:
            assert L.precheck(led, T7.manifest_of(tmp_path), retry_of_job=job)[1][-1].startswith(
                f"retry of exp03-step5-check42_muonw_j{job}")
        else:
            with pytest.raises(SL.LedgerError, match="never a stopped or complete one"):
                L.precheck(led, T7.manifest_of(tmp_path), retry_of_job=job)
    assert "stop condition: NaN at P2" in TL.read_ledger(led / "exp03-step5-check42_muonw_j11.json")["status_note"]
    with pytest.raises(SL.LedgerError, match="not the latest valid"):
        L.precheck(led, T7.manifest_of(tmp_path), retry_of_job="13")
    rec = start(led, tmp_path, "15", retry_of_job="14")
    assert rec["retry_of"] == "exp03-step5-check42_muonw_j14" and rec["retry_of_job"] == "14"


def test_note_and_invalidate(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    with_saves(monkeypatch, T7.todo8_parents(led, tmp_path))
    running = SL.start(led, start(led, tmp_path, "30"))
    with pytest.raises(SL.LedgerError, match="still running"):
        L.add_note(running, "x")
    L.invalidate(led, "30", "a test")
    path = finished(led, tmp_path, "31", two_points())
    assert L.add_note(path, "the working tree was not clean at the end of the job: ?? x") == (
        "the working tree was not clean at the end of the job: ?? x")
    rec = TL.read_ledger(path)
    assert rec["status"] == "complete" and "not clean" in rec["status_note"]
    calls = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, tag="invalid": calls.append((ids, tag)) or [])
    paths, _ = L.invalidate(led, "31", "a test")
    assert TL.read_ledger(paths[0])["invalid"] is True and calls == [(["exp03-step5-check42_muonw_j31"], "invalid")]
    assert L.valid(led) == []
    with pytest.raises(SL.LedgerError, match="already marked"):
        L.invalidate(led, "31", "again")
    assert TL.read_ledger(led / f"{SL.run_id8(524288, 3250, '49883652')}.json").get("invalid") is None


# --- the job and submit scripts (DRY_RUN)

SCRIPTS = ["check42.sbatch", "check42_submit.sh"]
COPIED = ["track3_check42_ledger.py", "track3_cbs_check42.py", "track3_check42_analysis.py",
          "upload_track3_check42_wandb.py", "track3_gns_ledger.py", "track3_gns_probe.py", "track3_cbs_estimators.py",
          "track3_cbs_probe.py", "track3_sweep_ledger.py", "track3_ledger.py", "track3_log.py",
          "track3_tuned_hparams.py", "track3_sweep36_tuned.py", "track3_sweep_common.py", "track3_sweep_check.py"]


class Tree:
    """$HOME/soap-cbs-probe as a git repository with the check42 files, a $PROJECT with TODO8 parents and stand-ins.
    The copy of track3_check42_ledger.py carries the SHA-256 of the stand-in saves in place of spec 13-3 sec. 1's."""

    def __init__(self, tmp):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-probe", tmp / "bin", tmp / "project"
        for rel_path in ([f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]
                         + ["experiments/exp03_track3_baseline/todo/todo11/check42_predictions.json"]):
            (self.repo / rel_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel_path, self.repo / rel_path)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
        self.bin.mkdir()
        for path, body in ((envbin / "python", T3.FAKE_PYTHON), (envbin / "torchrun", "#!/bin/sh\nexit 0\n"),
                           (self.bin / "nvidia-smi", T3.FAKE_NVIDIA_SMI), (self.bin / "squeue", T3.FAKE_SQUEUE),
                           (self.bin / "sbatch", T3.FAKE_SBATCH), (self.bin / "sacct", T3.FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"
        self.parents = T7.todo8_parents(self.ledger, self.project / "inputs")
        shutil.copy(self.project / "data" / "track3" / "manifest_103.json", self.project / "inputs")
        led = self.repo / "scripts" / "track3_check42_ledger.py"
        text = led.read_text()
        for pt in L.POINTS:
            line = [s for s in self.parents[pt["batch_tokens"]]["saves"] if s["step"] == pt["step"]][0]
            assert text.count(pt["save_sha256"]) == 1
            text = text.replace(pt["save_sha256"], line["sha256"])
        led.write_text(text)
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "CHECK42_", "CUBLAS_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID="4321", PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}",
                   CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def finished(self, job, monkeypatch, **kw):
        with_saves(monkeypatch, self.parents)
        return finished(self.ledger, self.project / "inputs", job, **kw)


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "check42.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in text, line
    assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in text)


def test_submit_run_dry_run(tree):
    sacct = "100|exp03-check42|00:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1"
    res = tree.run("check42_submit.sh", "run", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display of the report (pytest -s)
    want = ("DRY_RUN: sbatch --job-name=exp03-check42 --time=01:00:00 --export=ALL,CAP_H=1,RETRY_OF= "
            "experiments/exp03_track3_baseline/check42.sbatch")
    assert want in res.stdout.splitlines()
    assert "cost: spent 1.00 SU (sacct, JobName exp03-check42) + queued caps 0.00 SU + this job 2 SU = 3.00 SU" \
        in res.stdout
    assert "no valid check42 ledger" in res.stdout and "P2: parent exp03-step4-todo8_muonw_B2097152_K813_j49883655" \
        in res.stdout
    assert not (tree.tmp / "sbatch_calls.txt").exists()


def test_sbatch_dry_run(tree):
    res = tree.run("check42.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00", CHECK42_OUT="/x", GNS_STEPS="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / "exp03-check42_j4321"
    (line,) = T3.dry_lines(res.stdout, "DRY_RUN: run check42:")
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)
    env = dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--"))
    assert head == f"DRY_RUN: run check42: cd {work}"
    assert env == dict(CHECK42_OUT=f"{work}/check42", TORCHINDUCTOR_CACHE_DIR=f"{work}/inductor_cache",
                       TRITON_CACHE_DIR=f"{work}/triton_cache")
    assert words[-1] == f"{tree.repo}/scripts/track3_cbs_check42.py" and words[-3:-1] == ["--standalone",
                                                                                       "--nproc_per_node=1"]
    (analysis,) = T3.dry_lines(res.stdout, "DRY_RUN: analysis (if complete):")
    aw = shlex.split(analysis.split(":", 2)[2])
    assert aw[aw.index("--out-dir") + 1] == f"{work}/analysis" and aw[aw.index("--points") + 1] == f"{work}/check42"
    assert not str(aw[aw.index("--out-dir") + 1]).startswith(str(tree.repo))  # nothing into the working tree
    (ledger,) = T3.dry_lines(res.stdout, "DRY_RUN: ledger:")
    lw = shlex.split(ledger.split(":", 1)[1])
    assert lw[lw.index("--cap-h") + 1] == "1" and lw[lw.index("--job-id") + 1] == "4321"
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and not work.exists()
    assert "git status --porcelain must still be empty" in res.stdout
    for kw, err in ((dict(CAP_H="2"), "spec 13-3 sec. 6 gives 1"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
                    (dict(RETRY_OF="x"), "RETRY_OF must be")):
        args = dict(CAP_H="1", FAKE_LIMIT="1:00:00")
        args.update(kw)
        r = tree.run("check42.sbatch", **args)
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)


def test_sbatch_refuses_a_dirty_tree(tree):
    (tree.repo / "scripts" / "track3_cbs_check42.py").write_text("changed\n")
    res = tree.run("check42.sbatch", CAP_H="1", FAKE_LIMIT="1:00:00")
    assert res.returncode == 1 and "working tree is not clean" in res.stderr


def test_submit_refuses_outside_the_probe_tree_and_above_4_su(tree):
    res = tree.run("check42_submit.sh", "run", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-probe" in res.stderr
    spent = "1|exp03-check42|01:00:00|gres/gpu:h100-80=1"  # 2 SU
    res = tree.run("check42_submit.sh", "run", FAKE_SACCT=spent)
    assert res.returncode == 0 and "= 4.00 SU (limit 4)" in res.stdout  # at the limit: allowed
    res = tree.run("check42_submit.sh", "run", FAKE_SACCT=spent + "\n2|exp03-check42|00:01:00|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "4.03 SU is above the check42 limit of 4 SU" in res.stderr
    res = tree.run("check42_submit.sh", "run", FAKE_SACCT="3|exp03-todo7-B524288|05:00:00|gres/gpu:h100-80=1")
    assert res.returncode == 0 and "spent 0.00 SU" in res.stdout  # only the check42 jobs count
    res = tree.run("check42_submit.sh", "run", FAKE_QUEUE="9 exp03-check42 PENDING 0:00 1:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    for args in (("retry",), ("retry", "x"), ("x",), (), ("run", "1")):
        res = tree.run("check42_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args


def test_submit_retry(tree, monkeypatch):
    tree.finished("40", monkeypatch, points=two_points()[:1], stopped_cap=True)
    res = tree.run("check42_submit.sh", "retry", "40")
    assert res.returncode == 0, res.stderr
    assert ("DRY_RUN: sbatch --job-name=exp03-check42 --time=01:00:00 --export=ALL,CAP_H=1,RETRY_OF=40 "
            "experiments/exp03_track3_baseline/check42.sbatch") in res.stdout.splitlines()
    assert "never because of its values" in res.stdout
    res = tree.run("check42_submit.sh", "retry", "41")
    assert res.returncode == 1 and "no check42 ledger of job 41" in res.stderr
    L.invalidate(tree.ledger, "40", "the next case")
    tree.finished("42", monkeypatch, points=two_points()[:1], stopped="NaN at P2", exit_code=2)
    res = tree.run("check42_submit.sh", "retry", "42")
    assert res.returncode == 1 and "never a stopped or complete one" in res.stdout + res.stderr


# ----------------------------------------------------------------------------- W&B

def test_wandb_upload_of_a_check42_job(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    with_saves(monkeypatch, T7.todo8_parents(led, tmp_path))
    path = finished(led, tmp_path, "7", two_points())
    rec = TL.read_ledger(path)
    out = Path(rec["analysis_dir"])
    out.mkdir(parents=True)
    a = dict(r_real=dict(N=0.99, cD0=1.5), primary=dict(value=0.43, range=[0.3575, 0.4963], inside=True),
             secondary=dict(inside=True), recorded=dict(cv_probes=dict(cv_cD0=2e-4)))
    (out / UW.SUMMARY).write_text(json.dumps(dict(points=dict(P1=a), primary=dict(passed=False))))
    fake = T7.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert UW.upload(path) == 0
    kw = fake.calls[0]
    rid = "exp03-step5-check42_muonw_j7"
    assert (kw["id"], kw["name"], kw["group"], kw["job_type"]) == (rid, rid, "exp03-step5-check42", "step5_check")
    s = fake.run.summary
    assert s["P1/r_b_core_D0"] == 0.43 and s["P1/primary_inside"] is True and s["P2/r_b_core_D0"] is None
    assert s["primary_passed"] is False and s["status"] == "complete" and s["P1/todo7_max_rel_diff"] == 0.002
    (_, logged), = fake.run.logged
    assert [r[0] for r in logged["points"].data] == ["P1", "P2"]
    assert any(f.endswith(UW.SUMMARY) for f in fake.run.artifacts[0].files)
    assert TL.read_ledger(path)["wandb_status"] == "ok" and UW.upload(path) == 2


# ----------------------------------------------------------------------------- 6. the files that do not change

SHA = {
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
    "scripts/track3_gns_probe.py": "bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py": "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "third_party/modded_nanogpt/track3_12_muonw.py": "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "tests/test_cbs_estimators.py": "4856028f5c843e0bf39081bea8164ee3fdac2440741fc6ff41ead06eebb2dc85",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "tests/test_cbs_probe.py": "0b1b9ee5454776312fdf216b4250b968c66c920eb07314be11e11edd0fe19bf0",
    "scripts/track3_gns_ledger.py": "a404f5da3d0c97f9ee5c6d7667683110fa389abb2f1547cbb59bf2c2fbb10e90",
    "scripts/upload_track3_gns_wandb.py": "85294aee58f6f04d46bbd9b52bbe69b4d51735870896e378af1519e889dac2a2",
    "experiments/exp03_track3_baseline/todo7_probe.sbatch":
        "9b4a9bacd3bfc740d8655f77a2639f8190be132376330825ff45e1f477d839e2",
    "experiments/exp03_track3_baseline/todo7_submit.sh":
        "28f49df798c9154c6df58b0cdf46106a61bf2c348266bd6610f1f8ecba98c989",
}


@pytest.mark.parametrize("path", sorted(SHA))
def test_sha256_unchanged(path):
    assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == SHA[path]


def test_the_ledger_has_the_values_of_sec_1():
    assert dict(L.CODE_SHA256) == {k: SHA[k] for k in L.CODE_SHA256}
    assert set(L.CODE_SHA256) == {"scripts/track3_sweep36_tuned.py", "scripts/track3_sweep_common.py",
                                  "scripts/track3_tuned_hparams.py", "scripts/track3_gns_probe.py",
                                  "scripts/track3_cbs_estimators.py", "scripts/track3_cbs_probe.py"}
    assert {f"scripts/{k}": v for k, v in G.CODE_SHA256.items()} == {k: SHA[k] for k in GL.TRAINING_SHA256}
    assert [(p["name"], p["parent_job_id"], p["step"], p["j"]) for p in L.POINTS] == [
        ("P1", "49883652", 2844, 7), ("P2", "49883655", 102, 1)]
    assert L.DATA_SHA256 == "8a9cde7b995c987730849f964d0abf98841e43cf6371ee2b859bb80574020259"


def test_the_measurement_imports_todo7s_probe_and_copies_nothing():
    src = (REPO / "scripts" / "track3_cbs_check42.py").read_text()
    assert "import track3_gns_probe as G" in src and "import track3_cbs_probe as P" in src
    for copied in ("begin copy", "def _load_data_shard", "def distributed_data_generator", "class GPT",
                   "class CausalSelfAttention", "def train_region", "def load_point", "def val_loss",
                   "def muon_matrices"):
        assert copied not in src, copied
    for used in ("G.train_region", "G.load_point", "G.parent_ledger", "G.check_code", "G.val_loss",
                 "G.muon_matrices", "G.GPT", "G.distributed_data_generator", "G.VAL_PATTERN", "G.VAL_TOKENS",
                 "P.probe_grads", "P.MuonHSums2", "P.matrix_values2", "P.composite2"):
        assert used in src, used
    assert "torch" not in "".join(x for x in (REPO / "scripts" / "track3_check42_analysis.py").read_text()
                                  .splitlines(keepends=True) if x.startswith(("import ", "from ")))
