"""Spec 9-1 sec. 7, T8 (and the analysis half of T5): synthetic curves for every outcome class and their precedence, the
B90 bracket, the split-sample product against the plain square, c-hat from E_sel only, and the refusal of an input whose
validity checks failed (experiments/exp02_probe/probe_9a_analysis.py)."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_9a_helpers as H  # noqa: E402

AN = H.AN
GRID = [16, 256, 4096]


def arrays(d, n=8, n_c=3, peak=1, noise=0.0, seed=0):
    """(sel, held): A over C with its maximum at index `peak`; the means are exactly d x shape (the noise is centred),
    so the held-out mean at the peak is d and the spread sets the standard errors."""
    rng = np.random.default_rng(seed)
    shape = np.array([0.5 if k != peak else 1.0 for k in range(n_c)])

    def make():
        z = rng.standard_normal((n, n_c))
        return d * shape + noise * (z - z.mean(axis=0))
    return make(), make()


def synthetic(ds, d_inf=1.0, d_half=0.95, noise=1e-3, n=8, seed=0):
    sel, held = {}, {}
    for k, (b, d) in enumerate(zip(GRID, ds)):
        sel[b], held[b] = arrays(d, n, noise=noise, seed=seed + k)
    return sel, held, arrays(d_inf, 4, noise=noise, seed=seed + 10), arrays(d_half, 4, noise=noise, seed=seed + 11)


def classify(ds, d_inf=1.0, d_half=0.95, noise=1e-3, delta=None, s_max=None, n=8, seed=0):
    sel, held, ref, half = synthetic(ds, d_inf, d_half, noise, n, seed)
    return AN.curve(GRID, sel, held, ref, half, 16_384, delta, s_max, n_boot=300)


# ----------------------------------------------------------------------------- outcome classes and precedence

@pytest.mark.parametrize("ds, kw, want", [
    ([0.3, 0.6, 0.95], {}, "crossing"),
    ([0.95, 0.97, 1.0], {}, "all_above"),
    ([0.2, 0.5, 0.8], {}, "all_below"),
    ([0.3, 0.95, 0.5], {}, "non_monotone"),
    ([0.92, 0.89, 0.91], dict(noise=0.05), "above_then_below"),
    ([0.3, 0.6, 0.95], dict(d_inf=-0.1), "dinf_not_positive"),
    ([0.3, 0.6, 0.95], dict(d_inf=0.01, noise=0.2), "zero_signal"),
    ([0.3, 0.6, 0.95], dict(d_half=0.5, delta=0.1, s_max=0.5), "reference_unstable"),
    ([0.3, 0.6, 0.95], dict(d_half=0.97, delta=0.1, s_max=0.5), "crossing"),
])
def test_t8_every_class_from_synthetic_curves(ds, kw, want):
    cur = classify(ds, **kw)
    assert cur["outcome"] == want, (cur["outcome"], cur["R"], cur["se_R_diff"])


def test_t8_precedence():
    o = lambda d_inf=1.0, se_inf=0.01, d=(0.3, 0.6, 0.95), se=(0.01,) * 3, r=(0.3, 0.6, 0.95), sd=(0.01, 0.01), \
        stable=True: AN.outcome(GRID, list(d), list(se), d_inf, se_inf, list(r), list(sd), stable)
    assert o() == "crossing"
    assert o(d_inf=0.0, se_inf=1.0, stable=False) == "dinf_not_positive"  # before zero_signal and reference_unstable
    assert o(se_inf=0.6, stable=False) == "zero_signal"  # before reference_unstable
    assert o(d=(0.01,) * 3, se=(0.01,) * 3) == "zero_signal"  # D <= 2 SE at every grid B
    assert o(d=(0.01, 0.6, 0.01), se=(0.01,) * 3) == "crossing"  # not at every B
    assert o(stable=False, r=(0.3, 0.95, 0.5)) == "reference_unstable"  # before non_monotone
    assert o(r=(0.3, 0.95, 0.5)) == "non_monotone"  # before crossing
    assert o(r=(0.95, 0.85, 0.99), sd=(0.1, 0.1)) == "above_then_below"  # the drop is not significant
    assert o(r=(0.95, 0.85, 0.99), sd=(0.01, 0.01)) == "non_monotone"
    assert o(r=(0.3, float("nan"), 0.95)) == "other"
    assert o(stable=None) == "crossing"  # not judged: never reference_unstable


def test_t8_non_monotone_curve_keeps_its_first_crossing_bracket():
    cur = classify([0.3, 0.95, 0.5])
    assert cur["outcome"] == "non_monotone" and cur["B90_bracket"] == [16, 256]


def test_t8_bracket_is_never_interpolated():
    assert AN.b90_bracket(GRID, [0.5, 0.95, 0.99]) == [16, 256]
    assert AN.b90_bracket(GRID, [0.5, 0.89, 0.9]) == [256, 4096]
    assert AN.b90_bracket(GRID, [0.91, 0.95, 0.99]) == [None, 16]
    assert AN.b90_bracket(GRID, [0.1, 0.2, 0.3]) is None
    cur = classify([0.3, 0.6, 0.95])
    assert cur["B90_bracket"] == [256, 4096] and all(x in GRID + [None] for x in cur["B90_bracket"])


def test_t8_reference_and_residual_noise():
    d_inf, b_n, b = 1.0, 100.0, 1000
    d_ref, d_half = d_inf / (1 + b_n / b), d_inf / (1 + 2 * b_n / b)
    out = AN.residual_noise(d_ref, d_half, b)
    assert math.isclose(out["B_n"], b_n) and math.isclose(out["D_inf_extrapolated"], d_inf)
    assert AN.residual_noise(1.0, 1.0, b) is None and AN.residual_noise(1.0, 0.4, b) is None
    assert AN.reference_stable(1.0, 0.1, 0.95, None, None) is None
    assert AN.reference_stable(1.0, 0.1, 0.95, 0.1, 0.2) is True
    assert AN.reference_stable(1.0, 0.3, 0.95, 0.1, 0.2) is False
    assert AN.reference_stable(1.0, 0.1, 0.8, 0.1, 0.2) is False
    cur = classify([0.3, 0.6, 0.95])
    assert cur["reference_stable"].startswith("not judged") and cur["finite_reference"] == dict(B_ref=16_384)


# ----------------------------------------------------------------------------- the split-sample product

def test_t8_split_product_is_unbiased_where_the_plain_square_is_not():
    """g^T u_i = m + noise: the split product of two independent halves averages to m^2; the plain [mean]_+^2 has an
    upward bias of about var / n."""
    rng = np.random.default_rng(5)
    m, sd, n, reps = 0.2, 1.0, 16, 4000
    split, plain = [], []
    for _ in range(reps):
        g1u, g2u = m + sd * rng.standard_normal(n), m + sd * rng.standard_normal(n)
        idx = np.arange(n)
        q = AN.quadratic(idx, g1u, g2u, np.ones(n), 1.0)
        split.append(q["split_product"])
        plain.append(q["plain_square"])
    se = np.std(split) / math.sqrt(reps)
    assert abs(np.mean(split) - m ** 2) < 3 * se
    assert np.mean(plain) - m ** 2 > 10 * np.std(plain) / math.sqrt(reps)


def test_t8_halves_are_the_even_and_odd_probe_indices():
    idx = np.array([8, 9, 10, 11])
    g1u, g2u = np.array([1.0, 100.0, 3.0, 100.0]), np.array([-50.0, 2.0, -50.0, 4.0])
    q = AN.quadratic(idx, g1u, g2u, np.array([1.0, 1.0, 1.0, 1.0]), 0.5)
    assert q["split_product"] == 2.0 * 3.0  # mean of g1u over 8, 10 times mean of g2u over 9, 11
    assert q["D_q"] == 6.0 / 2 and q["e"] == 1.0
    assert AN.quadratic(idx, g1u, g2u, np.array([1.0, -1.0, -1.0, 0.5]), 0.5)["D_q"] == "curvature not positive"


def test_v4_below_the_noise_floor():
    held = np.array([[1e-6, 0.01, -3e-6], [3e-6, 0.03, -1e-6]])  # means 2e-6, 0.02, -2e-6
    assert AN.below_floor(held, [0.25, 1.0, 4.0], 1.5e-6) == [0.25, 4.0]
    assert AN.below_floor(held, [0.25, 1.0, 4.0], 0.5e-6) == []
    assert AN.below_floor(held, [0.25, 1.0, 4.0], 0.02) == [0.25, 1.0, 4.0]


def test_t8_agreement_range():
    q = dict(eta0=0.1, a=1.0, e=4.0)
    cs = [0.25, 1.0, 4.0]
    pred = [AN.predicted(q, c) for c in cs]
    held = np.array([[pred[0], pred[1], pred[2] + 1.0]] * 4) + np.array([[1e-4], [-1e-4], [2e-4], [-2e-4]])
    assert AN.agreement(q, cs, held) == [0.25, 1.0]


# ----------------------------------------------------------------------------- c-hat and the bootstrap

def test_t5_c_hat_depends_on_e_sel_only():
    sel, held = arrays(1.0, peak=1)
    base = AN.d_act(sel, held)
    held2 = held.copy()
    held2[:, 2] += 10.0  # the held-out values at another c
    assert AN.d_act(sel, held2)["c_index"] == base["c_index"] == 1
    sel2 = sel.copy()
    sel2[:, 2] += 10.0
    assert AN.d_act(sel2, held)["c_index"] == 2
    assert base["c_at_edge"] is False and AN.d_act(sel2, held)["c_at_edge"] is True


def test_t8_bootstrap_chooses_c_hat_again_in_each_resample():
    """Two c nearly tied on E_sel, far apart on E_eval: choosing c-hat again in each resample widens the SE."""
    rng = np.random.default_rng(2)
    n = 8
    sel = {b: np.column_stack([1.0 + 0.3 * rng.standard_normal(n), 1.0 + 0.3 * rng.standard_normal(n),
                               np.zeros(n)]) for b in GRID}
    held = {b: np.column_stack([np.full(n, 0.2), np.full(n, 0.9), np.zeros(n)]) + 1e-3 * rng.standard_normal((n, 3))
            for b in GRID}
    ref, half = arrays(1.0, 4, noise=1e-3, seed=3), arrays(0.95, 4, noise=1e-3, seed=4)
    cur = AN.curve(GRID, sel, held, ref, half, 16_384, n_boot=400)
    fixed = []
    rng2 = np.random.default_rng(0)
    for _ in range(400):
        pick = lambda a: a[rng2.integers(0, len(a), len(a))]
        d_inf = AN.d_act(pick(ref[0]), pick(ref[1]))["D"]
        fixed.append(pick(held[16])[:, AN.choose_c(sel[16])[0]].mean() / d_inf)
    assert cur["se_R"][0] > 5 * np.std(fixed, ddof=1)
    assert cur["n_boot"] == 400 and cur["boot_seed"] == AN.BOOT_SEED


def test_t8_bootstrap_is_reproducible():
    a, b = classify([0.3, 0.6, 0.95], noise=0.05), classify([0.3, 0.6, 0.95], noise=0.05)
    assert a["se_R"] == b["se_R"] and a["se_R_diff"] == b["se_R_diff"]


# ----------------------------------------------------------------------------- the input and its refusal

def row(role, **kw):
    return dict(run_id="r", u=10, role=role, **kw)


def write_copy(root, rows, det_rows=None, p1="complete", p2="complete", log="", p1_log="", t2_log=""):
    (root / "rows").mkdir(parents=True)
    (root / "slurm").mkdir()
    (root / "t2").mkdir()
    (root / "rows" / "full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p2_cks = []
    if det_rows is not None:
        (root / "rows" / "det.jsonl").write_text("".join(json.dumps(r) + "\n" for r in det_rows))
        p2_cks = [dict(run_id="det")]
    (root / "process1.json").write_text(json.dumps(dict(status=p1, checkpoints=[dict(run_id="full")])))
    (root / "process2.json").write_text(json.dumps(dict(status=p2, checkpoints=p2_cks)))
    (root / "slurm" / "job.out").write_text(log)
    (root / "process1.log").write_text(p1_log)
    (root / "t2" / "t2u350.log").write_text(t2_log)
    return root


GOOD = [row("v1", differences=[], non_finite=[]),
        row("sel", B=8, i=0, sample_ids=[["probes", 241664, 8]], v2=[], E=["E_sel", ["E_sel", 0, 16]]),
        row("held", B=8, i=1, sample_ids=[["probes", 241672, 8]], v2=[], E=["E_eval", ["E_eval", 8192, 16]]),
        row("checkpoint", status="complete")]
DET = [row("v1", differences=[], non_finite=[]), row("t2", t2_equal=True, v2=[]),
       row("repeat", repeat_of="t2", bitwise=True, rel_diff=0.0, v2=[]),
       row("baseline", index=1, L=dict(E_sel=dict(bf16=dict(loss=1.0)))),
       row("baseline", index=2, L=dict(E_sel=dict(bf16=dict(loss=1.0)))), row("checkpoint", status="complete")]


def edit(rows, k, **kw):
    rows = copy.deepcopy(rows)
    rows[k].update(kw)
    return rows


HIT_LINE = "W1022 x torch/_dynamo/convert_frame.py:2008] [1/8] torch._dynamo hit config.recompile_limit (8)\n"


@pytest.mark.parametrize("change, message, not_read", [
    (dict(rows=edit(GOOD, 0, differences=["optimizer.state.0.exp_avg: values differ"])), "V1", ["full"]),
    (dict(rows=edit(GOOD, 2, v2=["x"])), "V2", ["full"]),
    (dict(rows=edit(GOOD, 2, sample_ids=[["probes", 241660, 8]])), "V7", ["full"]),
    (dict(rows=edit(GOOD, 3, status="failed", failure_reason="V2")), "checkpoint failed", ["full"]),
    (dict(det_rows=edit(DET, 1, t2_equal=False)), "GPU T2", ["det"]),
    (dict(det_rows=edit(DET, 2, bitwise=False)), "V3", ["det"]),
    (dict(det_rows=edit(DET, 4, L=dict(E_sel=dict(bf16=dict(loss=1.5))))), "V4", ["det"]),
    # the cap stopped the process during a later checkpoint: its rows have no checkpoint row; the earlier one is read
    (dict(det_rows=DET[:-1], p2="stopped_cap"), "incomplete", ["det"]),
    (dict(p1_log="checkpoint full /x.pt u 10: run full\n" + HIT_LINE), "in process1.log during this checkpoint",
     ["full"]),
    (dict(t2_log=HIT_LINE), "in the GPU T2 log t2u350.log", ["det"]),
    (dict(log=HIT_LINE), "no process or GPU T2 log holds", ["det", "full"]),
])
def test_analysis_reads_each_checkpoint_on_its_own(tmp_path, capsys, change, message, not_read):
    """Spec 9-1 sec. 5 and 14 S3 B: a checkpoint whose checks failed is listed with its reasons, the others are read;
    the output is written and the exit is 3."""
    kw = dict(rows=GOOD, det_rows=DET)
    kw.update(change)
    copy_dir = write_copy(tmp_path / "copy", kw.pop("rows"), **kw)
    out = tmp_path / "out.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10"]) == 3
    err = capsys.readouterr().err
    assert "NOT READ" in err and message in err, err
    res = json.loads(out.read_text())
    assert sorted(res["not_read"]) == not_read and all(message in " ".join(res["not_read"][r]) for r in not_read)
    read = {"det", "full"} - set(not_read)
    assert {r for r, v in res["checkpoints"].items() if "analysis" in v} == read


def test_analysis_hit_lines_are_counted_once_although_the_job_log_repeats_them(tmp_path):
    """The job log holds the process logs again (tee): a line seen in both goes against its checkpoint only."""
    log = "checkpoint full /x.pt u 10: run full\n" + HIT_LINE
    copy_dir = write_copy(tmp_path / "copy", GOOD, DET, p1_log=log, log=log)
    out = tmp_path / "out.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10"]) == 3
    res = json.loads(out.read_text())
    assert sorted(res["not_read"]) == ["full"] and res["job_failures"] == {}


CS = ["0.5", "1", "2"]


def a_values(d):
    return dict(whole=dict(fp32={c: dict(A=d * f, loss=4.0, means=[4.0] * 4) for c, f in zip(CS, (0.5, 1.0, 0.5))}))


def full_rows(ref_value=1.0, uhu=None):
    """Rows of one full checkpoint as probe_9a.py writes them: grid 8 and 16 (micro-batch m_B 4 and 8), two selection
    and two held-out probes each, references at 32 and 16, an evaluation micro-batch of 8 (4 means of E = 32)."""
    rows = [row("v1", differences=[], non_finite=[], deterministic=False)]
    base = dict(role="baseline", L=dict(E_sel=dict(fp32=dict(loss=4.0, means=[4.0] * 4)),
                                        E_eval=dict(fp32=dict(loss=4.0, means=[4.0] * 4))))
    rows.append(row(index=1, sample_ids=[], **base))
    for b, d in ((8, 0.5), (16, 0.8)):
        for i in range(4):
            r = row("sel" if i < 2 else "held", B=b, i=i, micro=min(b, 8) // 2, eval_micro=8, sample_ids=[
                ["probes", 241664 + 64 * b + 8 * i, b]], v2=[], non_finite=[], fired=False, refresh=False, eta0=0.01,
                A=a_values(d + 0.01 * i), times=dict(load_s=0.1, gradient_s=0.2, step_s=0.01, eval_s=dict(fp32=0.64)),
                inner=dict(g1u=1.0 + i, g2u=1.0 - i))
            if i >= 2:
                r["uHu"] = dict(value=uhu[i - 2] if uhu else 2.0, kind="hessian_hvp_fp32_math", peak_gb=None,
                                H=["H", 40960, 4], hvp_error=None)
                r["times"]["curvature_s"] = 0.5
            rows.append(r)
    for b in (32, 16):
        for k in range(4):
            v = ref_value
            rows.append(row("ref_sel" if k < 2 else "ref_held", B=b, i=k, micro=8, eval_micro=8, sample_ids=[
                ["ref", 45056 + 16384 * k + (0 if b == 32 else 131072), b]], v2=[], fired=False, eta0=0.01,
                non_finite=[] if math.isfinite(v) else ["A.whole.fp32.1.A"], A=a_values(v + 0.01 * k),
                times=dict(load_s=0.1, gradient_s=0.2, step_s=0.01, eval_s=dict(fp32=0.64))))
    rows.append(row(index=2, sample_ids=[], **base))
    rows.append(row("checkpoint", status="complete"))
    return rows


def test_s4_evaluation_seconds_per_sequence_use_the_evaluation_micro_batch():
    """0.64 s for 3 c x 4 micro-batch means x 8 sequences = 96 sequences, at m_B 4 or 8 alike."""
    out = AN.analyse_checkpoint(full_rows(), n_boot=10)
    assert out["times"]["eval_s_per_sequence/fp32"] == pytest.approx(0.64 / 96)


def test_v5_a_non_finite_reference_stops_the_curves_with_its_reason():
    out = AN.analyse_checkpoint(full_rows(ref_value=float("nan")), n_boot=10)
    assert out["curves"] == {} and out["curves_not_computed"] == "V5: a non-finite reference batch at B = [16, 32]"
    assert 32 in out["flagged"]["non_finite"] and "R_q" not in out
    good = AN.analyse_checkpoint(full_rows(), n_boot=10)
    assert "curves_not_computed" not in good and set(good["curves"]) == {"whole/fp32"}


def test_s1_curvature_missing_or_from_the_fallback_is_kept_apart():
    rows = full_rows(uhu=[2.0, None])
    for r in rows:
        if r["role"] == "held" and r["i"] == 2:
            r["uHu"].update(kind="hessian_fd", hvp_error="RuntimeError('no double backward')")
    q = AN.analyse_checkpoint(rows, n_boot=10)["quadratic"]
    assert "8" not in q and "16" not in q  # one probe with a value is too few for the split product
    rows = full_rows()
    rows[5]["uHu"].update(kind="hessian_fd", hvp_error="RuntimeError('no double backward')")
    q = AN.analyse_checkpoint(rows, n_boot=10)["quadratic"]["8"]
    assert q["curvature_kinds"] == ["hessian_fd", "hessian_hvp_fp32_math"] and q["hvp_errors"] == 1
    assert q["curvature_missing"] == 0


def test_analysis_reads_a_clean_input_and_v3_v4_are_records_in_the_run_mode(tmp_path):
    rows = GOOD + [row("repeat", repeat_of="8", bitwise=False, rel_diff=1e-6, v2=[])]
    copy_dir = write_copy(tmp_path / "copy", rows, DET)
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "out.json"), "--n-boot", "10"]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert set(out["checkpoints"]) == {"full", "det"} and out["checkpoints"]["det"]["deterministic"] is True
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "x.json"), "--delta", "0.1"]) == 1
