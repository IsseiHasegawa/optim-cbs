"""Spec 9-1 sec. 7, T8 (and the analysis half of T5): synthetic curves for every outcome class and their precedence, the
B90 bracket, the split-sample product against the plain square, c-hat from E_sel only, and the refusal of an input whose
validity checks failed (experiments/exp02_probe/probe_9a_analysis.py)."""
import copy
import json
import math
import statistics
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


def summary(p, status, run_ids, not_run=(), reason=None):
    """processN.json as probe_9a.py writes it (the fields the analysis reads)."""
    return dict(process=int(p), status=status, failure_reason=reason, deterministic=p == "2", checkpoints=[
        dict(path=f"/x/{r}.pt", kind="full", run_id=r, status="complete") for r in run_ids], not_run=list(not_run))


def write_copy(root, rows, det_rows=None, p1="complete", p2="complete", log="", p1_log="", t2_log="", not_run1=(),
               reason1=None, more2=()):
    """rows or det_rows None: no rows file; p1 or p2 None: no processN.json; more2: run ids process 2 also lists."""
    (root / "rows").mkdir(parents=True)
    (root / "slurm").mkdir()
    (root / "t2").mkdir()
    if rows is not None:
        (root / "rows" / "full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if det_rows is not None:
        (root / "rows" / "det.jsonl").write_text("".join(json.dumps(r) + "\n" for r in det_rows))
    if p1 is not None:
        (root / "process1.json").write_text(json.dumps(summary("1", p1, ["full"] if rows is not None else [],
                                                               not_run1, reason1)))
    if p2 is not None:
        (root / "process2.json").write_text(json.dumps(summary(
            "2", p2, (["det"] if det_rows is not None else []) + list(more2))))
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


CLOSING = "V8: 0 'torch._dynamo hit config' line(s) in the logs of this job's processes"


@pytest.mark.parametrize("log, code", [
    (f"job 4243\n{CLOSING}\n", 0),
    (f"{CLOSING.replace('V8: 0', 'V8: 12')}\n", 0),
    # only a line of exactly that form is left out
    (f"{CLOSING}.\n", 3),
    (f" {CLOSING}\n", 3),
    (f"{CLOSING.replace('V8: 0', 'V8: n')}\n", 3),
    (f"{CLOSING}\n{HIT_LINE}", 3),
])
def test_m1_the_sbatch_closing_line_is_not_a_hit(tmp_path, log, code):
    """Spec 9-1 sec. 15 M1 (the real sbatch's job log: tests/test_probe_9a_jobs.py)."""
    copy_dir = write_copy(tmp_path / "copy", GOOD, DET, log=log)
    out = tmp_path / "out.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10"]) == code
    res = json.loads(out.read_text())
    assert sorted(res["not_read"]) == ([] if code == 0 else ["det", "full"])
    if code:
        assert res["job_failures"] == {str(copy_dir): [
            "V8: 1 'torch._dynamo hit config' line(s) in the job log that no process or GPU T2 log holds"]}


CAP = "the job's cap of 3.0 GPU-h reached (3.010 h since the job's start)"


@pytest.mark.parametrize("change, not_read, missing, read", [
    # (a) process 1 refused at its start: no process1.json, no rows
    (dict(rows=None, p1=None), {}, ["process1.json is missing: the process did not start or did not end"], ["det"]),
    # (b) the cap stopped process 1 in its first checkpoint; the timing checkpoint never started
    (dict(rows=edit(GOOD, 3, status="stopped_cap", failure_reason=CAP), p1="stopped_cap", reason1=CAP,
          not_run1=["/x/timing.pt"]),
     {"full": [f"checkpoint stopped_cap: {CAP}"], "/x/timing.pt (process 1, COPY)": [
         f"never started: in not_run of process1.json (the process ended stopped_cap: {CAP})"]}, [], ["det"]),
    # a checkpoint that a summary lists without its rows in the copy
    (dict(more2=["det2"]), {"det2": [
        "no rows file: process2.json lists it (status complete) but rows/det2.jsonl is not in the copy"]}, [],
     ["det", "full"]),
])
def test_s_a_missing_summaries_and_checkpoints_are_reported_on_their_own(tmp_path, capsys, change, not_read, missing,
                                                                         read):
    """Spec 9-1 sec. 15 S-a: reported with the reason, exit 3, and the other checkpoints are read."""
    kw = dict(rows=GOOD, det_rows=DET)
    kw.update(change)
    copy_dir = write_copy(tmp_path / "copy", kw.pop("rows"), **kw)
    out = tmp_path / "out.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10"]) == 3
    res = json.loads(out.read_text())
    want = {k.replace("COPY", str(copy_dir)): v for k, v in not_read.items()}
    assert res["not_read"] == want and res["job_failures"] == {}
    assert res["missing_processes"] == ({str(copy_dir): missing} if missing else {})
    assert {r for r, v in res["checkpoints"].items() if "analysis" in v} == set(read)
    err = capsys.readouterr().err
    assert "NOT READ" in err and all(x in err for x in missing + [r for v in want.values() for r in v]), err


CS = ["0.5", "1", "2"]


def a_values(d):
    return dict(whole=dict(fp32={c: dict(A=d * f, loss=4.0, means=[4.0] * 4) for c, f in zip(CS, (0.5, 1.0, 0.5))}))


def full_rows(ref_value=1.0, uhu=None, n=4, ref_kind=None):
    """Rows of one full checkpoint as probe_9a.py writes them: grid 8 and 16 (micro-batch m_B 4 and 8), two selection
    and n - 2 held-out probes each, references at 32 and 16, an evaluation micro-batch of 8 (4 means of E = 32).
    ref_kind: the held-out references at 32 carry u^T H u = 2 of this kind and inner products (D_q = 0.25)."""
    rows = [row("v1", differences=[], non_finite=[], deterministic=False)]
    base = dict(role="baseline", L=dict(E_sel=dict(fp32=dict(loss=4.0, means=[4.0] * 4)),
                                        E_eval=dict(fp32=dict(loss=4.0, means=[4.0] * 4))))
    rows.append(row(index=1, sample_ids=[], **base))
    for b, d in ((8, 0.5), (16, 0.8)):
        for i in range(n):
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
            if ref_kind and b == 32 and k >= 2:
                rows[-1].update(uHu=dict(value=2.0, kind=ref_kind, peak_gb=None, H=["H", 40960, 4], hvp_error=None),
                                inner=dict(g1u=1.0, g2u=1.0))
                rows[-1]["times"]["curvature_s"] = 0.5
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


HVP, FD = "hessian_hvp_fp32_math", "hessian_fd"


def test_s1_curvature_missing_or_from_the_fallback_is_kept_apart():
    """Spec 9-1 sec. 14 S1 and 15 S-b: a probe without a value is left out; with HVP and finite-difference values at
    one B, e_B and D_q are given per kind and no value mixes the kinds."""
    rows = full_rows(uhu=[2.0, None])
    for r in rows:
        if r["role"] == "held" and r["i"] == 2:
            r["uHu"].update(kind=FD, hvp_error="RuntimeError('no double backward')")
    q = AN.analyse_checkpoint(rows, n_boot=10)["quadratic"]
    assert "8" not in q and "16" not in q  # one probe with a value is too few for the split product
    # B = 8: the HVP for probes 2 and 3 (u^T H u 2), the fallback for 4 and 5 (6); B = 16: the HVP for all four
    rows = full_rows(uhu=[2.0, 2.0, 6.0, 6.0], n=6, ref_kind=HVP)
    for r in rows:
        if r["role"] == "held" and r["B"] == 8 and r["i"] >= 4:
            r["uHu"].update(kind=FD, hvp_error="RuntimeError('no double backward')")
    out = AN.analyse_checkpoint(rows, n_boot=10)
    q = out["quadratic"]["8"]
    assert q["D_q"] == f"not defined: mixed curvature kinds {[FD, HVP]}" and q["curvature_kinds"] == [FD, HVP]
    assert not {"e", "split_product", "a", "agreement_c/fp32"} & set(q)
    held = [r for r in rows if r["role"] == "held" and r["B"] == 8]
    for kind, sub, e in ((HVP, held[:2], 2.0), (FD, held[2:], 6.0)):
        want = AN.quadratic([r["i"] for r in sub], [r["inner"]["g1u"] for r in sub],
                            [r["inner"]["g2u"] for r in sub], [r["uHu"]["value"] for r in sub], 0.01)
        assert {k: q["by_kind"][kind][k] for k in want} == want and want["e"] == e
    assert q["hvp_errors"] == 2 and q["curvature_missing"] == 0
    assert out["quadratic"]["16"]["e"] == 4.0 and "by_kind" not in out["quadratic"]["16"]
    assert out["R_q"]["8"] == (f"not defined: curvature kinds {[FD, HVP]} at B = 8, {[HVP]} at B_ref = 32 (one kind "
                               "for both is needed)")
    assert isinstance(out["R_q"]["16"], float)
    for r in held:  # one fallback probe alone at B = 8
        r["uHu"].update(kind=FD if r["i"] == 5 else HVP)
    q = AN.analyse_checkpoint(rows, n_boot=10)["quadratic"]["8"]
    assert q["by_kind"][FD] == "not defined: 1 probe of this kind" and q["by_kind"][HVP]["e"] == pytest.approx(10 / 3)


def test_s_b_r_q_needs_one_curvature_kind_at_b_and_at_b_ref():
    """Spec 9-1 sec. 15 S-b: R_q = D_q(B) / D_q(B_ref) only if both come from the same single kind."""
    same = AN.analyse_checkpoint(full_rows(ref_kind=HVP), n_boot=10)
    assert same["quadratic"]["32"]["D_q"] == 0.25 and set(same["R_q"]) == {"8", "16"}
    assert all(same["R_q"][b] == same["quadratic"][b]["D_q"] / 0.25 for b in ("8", "16"))
    other = AN.analyse_checkpoint(full_rows(ref_kind=FD), n_boot=10)
    assert other["quadratic"]["32"]["curvature_kinds"] == [FD] and other["quadratic"]["32"]["D_q"] == 0.25
    for b in ("8", "16"):
        assert other["R_q"][b] == (f"not defined: curvature kinds {[HVP]} at B = {b}, {[FD]} at B_ref = 32 (one kind "
                                   "for both is needed)")


def test_analysis_reads_a_clean_input_and_v3_v4_are_records_in_the_run_mode(tmp_path):
    rows = GOOD + [row("repeat", repeat_of="8", bitwise=False, rel_diff=1e-6, v2=[])]
    copy_dir = write_copy(tmp_path / "copy", rows, DET)
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "out.json"), "--n-boot", "10"]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert set(out["checkpoints"]) == {"full", "det"} and out["checkpoints"]["det"]["deterministic"] is True
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "x.json"), "--delta", "0.1"]) == 1


# ----------------------------------------------------------------------------- spec 9-1 sec. 16 J1 and J4

C3 = ["0.25", "1", "4"]
BASE_MEANS = dict(fp32=[4.0, 4.1, 3.9, 4.0], bf16=[4.001, 4.101, 3.901, 4.001])  # L_E(w) per micro-batch of 8
BASE_BIG = [4.2, 4.0, 4.1, 3.9]  # L_E_big(w) per micro-batch of 8, fp32 only


def entry(base, x):
    """A(c) of one target and precision from A per micro-batch x: the micro-batch means of L_E at w + c delta."""
    means = [float(bm - v) for bm, v in zip(base, x)]
    return dict(A=float(np.mean(x)), loss=float(np.mean(means)), means=means)


def costs_rows(sign=1.0, seed=1):
    """One full checkpoint, both precisions: grid 16 and 256 (2 selection, 3 held-out probes), references at 512 and
    256 (2 + 2), E = 4 micro-batches of 8. A per micro-batch is drawn around sign x 0.5 sqrt(c) (so c-hat is the
    largest c); bf16 = fp32 + one offset per probe and c; the baselines are timed (J1). The held-out probes at 256 also
    carry wd_off (A minus about 0.02) and the 8,192-sequence term (fp32 at c = 4, 4 micro-batches of 8 here, around
    sign x 1), drawn from their own stream; the second baseline's losses are 0.0004 higher (the noise floor)."""
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 100)
    base_l = {e: {p: dict(loss=float(np.mean(m)), means=m) for p, m in BASE_MEANS.items()} for e in ("E_sel", "E_eval")}
    base_l["E_big"] = dict(fp32=dict(loss=float(np.mean(BASE_BIG)), means=BASE_BIG))
    timed = dict(times=dict(eval_s=dict(E_sel=dict(fp32=0.64, bf16=0.16), E_eval=dict(fp32=0.96, bf16=0.32))),
                 n_seq=dict(E_sel=32, E_eval=32))
    rows = [row("v1", differences=[], non_finite=[], deterministic=False),
            row("baseline", index=1, sample_ids=[], L=base_l, **copy.deepcopy(timed))]

    def probe(role, b, i, span):
        a, more = dict(whole={}), {}
        for c in C3:
            per_m = rng.normal(sign * 0.5 * float(c) ** 0.5, 0.05, 4)
            for p, x in (("fp32", per_m), ("bf16", per_m + rng.normal(0.001, 0.002))):
                a["whole"].setdefault(p, {})[c] = entry(BASE_MEANS[p], x)
        if role == "held" and b == 256:
            off = {c: extra.normal(0.02, 0.005) for c in C3}
            more["wd_off"] = dict(whole={p: {c: entry(BASE_MEANS[p], np.subtract(BASE_MEANS[p], d[c]["means"]) - off[c])
                                             for c in C3} for p, d in a["whole"].items()})
            more["E_big"] = ["E_big", 0, 32]
            more["A_big"] = dict(whole=dict(fp32={"4": entry(BASE_BIG, extra.normal(sign, 0.05, 4))}))
        return row(role, B=b, i=i, micro=4, eval_micro=8, sample_ids=[span], v2=[], non_finite=[], fired=False,
                   refresh=False, eta0=0.01, A=a, times=dict(load_s=0.1, gradient_s=0.2, step_s=0.01,
                                                              eval_s=dict(fp32=0.6, bf16=0.1)), **more)
    for b in (16, 256):
        for i in range(5):
            rows.append(probe("sel" if i < 2 else "held", b, i, ["probes", 241664 + 64 * b + b * i, b]))
    for b in (512, 256):
        for k in range(4):
            rows.append(probe("ref_sel" if k < 2 else "ref_held", b, k,
                              ["ref", 45056 + 16384 * k + (0 if b == 512 else 131072), b]))
    second = copy.deepcopy(base_l)
    for d in second.values():
        for x in d.values():
            x["loss"] += 0.0004
    rows.append(row("baseline", index=2, sample_ids=[], L=second,
                    **dict(timed, times=dict(eval_s=dict(E_sel=dict(fp32=0.32, bf16=0.08),
                                                         E_eval=dict(fp32=0.32, bf16=0.08))))))
    rows.append(row("checkpoint", status="complete"))
    return rows


def held_a(rows, role, b, prec, c):
    return [r["A"]["whole"][prec][c]["A"] for r in rows if r["role"] == role and r["B"] == b]


def hand_d_inf(rows, prec):
    """D-infinity by hand: c-hat from the mean over the selection references at 512, then the held-out mean there."""
    sel = [statistics.mean(held_a(rows, "ref_sel", 512, prec, c)) for c in C3]
    return statistics.mean(held_a(rows, "ref_held", 512, prec, C3[sel.index(max(sel))]))


def test_j1_baseline_seconds_per_sequence_per_index_and_precision():
    """Spec 9-1 sec. 16 J1: time / sequences over the E of each index and precision, apart from the probes'."""
    t = AN.times(costs_rows())
    per = t["baseline_eval_s_per_sequence"]
    assert per == {"1": dict(bf16=pytest.approx(0.48 / 64), fp32=pytest.approx(1.6 / 64)),
                   "2": dict(bf16=pytest.approx(0.16 / 64), fp32=pytest.approx(0.64 / 64))}
    assert t["baseline_eval_s_per_sequence_by_E"]["1"]["E_eval"] == dict(bf16=0.01, fp32=0.03)
    # the probes' value: 0.6 s for 3 c x 4 micro-batch means x 8 sequences
    assert t["eval_s_per_sequence/fp32"] == pytest.approx(0.6 / 96)


def test_j4_costs_only_writes_no_forbidden_field(tmp_path, capsys):
    """Spec 9-1 sec. 16 J4: no key of the forbidden quantities anywhere in the output, the fields of the rules are
    there, "costs_only": true; with --figures it is refused."""
    copy_dir = write_copy(tmp_path / "copy", costs_rows(), DET)
    out = tmp_path / "out.json"
    assert AN.main([str(copy_dir), "--out", str(out), "--n-boot", "10", "--costs-only"]) == 0
    res = json.loads(out.read_text())
    assert res["costs_only"] is True and H.forbidden_in(res) == []
    full = res["checkpoints"]["full"]["costs"]
    assert {"times", "v3", "noise_floor", "flagged", "variance", "se_over_E", "bf16_minus_fp32", "reference_rel_se",
            "c_hat_at_end", "curvature", "d_infinity"} <= set(full)
    assert set(full["se_over_E"]["whole/fp32"]) == {"16", "256", "ref_512", "ref_256"}
    assert full["c_hat_at_end"] == {f"whole/{p}": dict(low=0, high=4, cells=4) for p in ("fp32", "bf16")}
    assert "times" in res["checkpoints"]["det"]["costs"] and H.forbidden_on_screen(capsys.readouterr()) == []
    assert res["baseline_eval_s_per_sequence"][str(copy_dir)]["default"]["2"]["fp32"] == dict(
        median=pytest.approx(0.01), n_checkpoints=1)
    # the same input without --costs-only does hold them (the search finds what it looks for)
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "all.json"), "--n-boot", "10"]) == 0
    assert {"curves", "D", "R", "outcome"} <= set(H.forbidden_in(json.loads((tmp_path / "all.json").read_text())))
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "x.json"), "--costs-only", "--figures",
                    str(tmp_path / "fig")]) == 1
    assert "--costs-only writes no figures" in capsys.readouterr().err and not (tmp_path / "x.json").exists()


def paired(base, rows, key, prec, c):
    """The median over the probes of the standard error over E of each probe's A (by hand)."""
    return statistics.median(statistics.stdev(bm - x for bm, x in zip(base, r[key]["whole"][prec][c]["means"]))
                             / math.sqrt(len(base)) for r in rows)


def test_j4_rule_values_against_a_hand_calculation():
    """README rules 1 and 2 (spec 9-1 sec. 16 J4 and 17 K1): the standard error over E of the probe-averaged A,
    bf16 - fp32 over the held-out probes, the variance components, native - wd_off and the 8,192-sequence term, from the
    synthetic micro-batch means by hand, divided by D-infinity; each cell holds the divided values and counts only."""
    rows = costs_rows()
    out = AN.analyse_checkpoint(rows, n_boot=10, costs_only=True)
    for prec in ("fp32", "bf16"):
        d_inf = hand_d_inf(rows, prec)
        for name, role, b in (("16", "held", 16), ("256", "held", 256), ("ref_512", "ref_held", 512),
                              ("ref_256", "ref_held", 256)):
            held = [r for r in rows if r["role"] == role and r["B"] == b]
            for c in C3:
                per_m = [statistics.mean(BASE_MEANS[prec][m] - r["A"]["whole"][prec][c]["means"][m] for r in held)
                         for m in range(4)]
                se = statistics.stdev(per_m) / 2
                assert out["se_over_E"][f"whole/{prec}"][name][c] == dict(
                    n_probes=len(held), n_micro=4, se_over_dinf=pytest.approx(se / d_inf, rel=1e-12))
    d_fp32 = hand_d_inf(rows, "fp32")
    for name, role, b in (("256", "held", 256), ("ref_256", "ref_held", 256)):
        for c in C3:
            x = [bf - fp for bf, fp in zip(held_a(rows, role, b, "bf16", c), held_a(rows, role, b, "fp32", c))]
            want = dict(mean=statistics.mean(x), sd=statistics.stdev(x), se=statistics.stdev(x) / math.sqrt(len(x)))
            assert out["bf16_minus_fp32"]["whole"][name][c] == dict(n=(3 if role == "held" else 2), **{
                f"{k}_over_dinf": pytest.approx(v / d_fp32, rel=1e-9, abs=1e-15) for k, v in want.items()})
    held16 = [r for r in rows if r["role"] == "held" and r["B"] == 16]
    sd = statistics.stdev(held_a(rows, "held", 16, "fp32", "1"))
    assert out["variance"]["whole/fp32"]["16"]["1"] == dict(
        sd_between_probes_over_dinf=pytest.approx(sd / d_fp32), se_at_64_over_dinf=pytest.approx(sd / 8 / d_fp32),
        se_at_128_over_dinf=pytest.approx(sd / math.sqrt(128) / d_fp32),
        paired_se_over_E_median_over_dinf=pytest.approx(paired(BASE_MEANS["fp32"], held16, "A", "fp32", "1") / d_fp32))
    held256 = [r for r in rows if r["role"] == "held" and r["B"] == 256]
    for prec in ("fp32", "bf16"):  # by D-infinity of the whole model and the same precision
        want = [statistics.mean(r["A"]["whole"][prec][c]["A"] - r["wd_off"]["whole"][prec][c]["A"] for r in held256)
                / hand_d_inf(rows, prec) for c in C3]
        assert out["native_minus_wd_off"][prec] == dict(n=3, mean_over_dinf=pytest.approx(want, rel=1e-9))
    per_m = [statistics.mean(BASE_BIG[m] - r["A_big"]["whole"]["fp32"]["4"]["means"][m] for r in held256)
             for m in range(4)]
    assert out["big_E"] == dict(B=256, c="4", precision="fp32", n=32, n_probes=3, n_micro=4,
                                se_over_E_over_dinf=pytest.approx(statistics.stdev(per_m) / 2 / d_fp32, rel=1e-12),
                                paired_se_over_E_median_over_dinf=pytest.approx(
                                    paired(BASE_BIG, held256, "A_big", "fp32", "4") / d_fp32, rel=1e-12))
    top = C3[-1]  # c-hat at the references (A grows with c)
    ref = held_a(rows, "ref_held", 512, "fp32", top)
    assert out["reference_rel_se"]["whole/fp32"]["B_ref"] == pytest.approx(
        statistics.stdev(ref) / math.sqrt(2) / statistics.mean(ref))
    assert out["noise_floor"]["E_eval"]["fp32"] == pytest.approx(0.0004)  # V4 in units of loss


# ----------------------------------------------------------------------------- spec 9-1 sec. 17 K1

def internal_d_inf(rows):
    """D-infinity per target and precision as the analysis computes it (the curves without --costs-only)."""
    return {key: cur["D_ref"]["D"] for key, cur in AN.analyse_checkpoint(rows, n_boot=10)["curves"].items()}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_k1_no_value_or_ratio_of_two_values_of_the_costs_only_output_is_d_infinity(tmp_path, seed):
    """Spec 9-1 sec. 17 K1: over every numeric leaf of the --costs-only output (both checkpoints, the counts, times
    and the noise floor included), no ratio a / b or b / a of two leaves, and no leaf, lies within 1e-9 of D-infinity of
    a target and precision as the analysis computes it; the output without --costs-only does give it."""
    rows = costs_rows(seed=seed)
    d_inf = internal_d_inf(rows)
    assert set(d_inf) == {"whole/fp32", "whole/bf16"} and all(d > 0 for d in d_inf.values())
    assert d_inf["whole/fp32"] == pytest.approx(hand_d_inf(rows, "fp32"), rel=1e-12)
    copy_dir = write_copy(tmp_path / "copy", rows, DET)
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "costs.json"), "--n-boot", "10", "--costs-only"]) == 0
    res = json.loads((tmp_path / "costs.json").read_text())
    assert {"variance", "se_over_E", "bf16_minus_fp32", "native_minus_wd_off", "big_E", "noise_floor",
            "reference_rel_se"} <= set(res["checkpoints"]["full"]["costs"])
    assert len(H.numbers(res)) > 200 and H.giving(H.numbers(res), d_inf.values()) == []
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "all.json"), "--n-boot", "10"]) == 0
    assert H.giving(H.numbers(json.loads((tmp_path / "all.json").read_text())), d_inf.values())
    # the search itself: a leaf, a / b and b / a of the same two leaves; zeros left out
    assert H.giving([0.5], [0.5]) and H.giving([0.35, 0.7], [2.0]) and H.giving([0.35, 0.7], [0.5])
    assert H.giving([0.0, 0.7], [0.0]) == [] and H.numbers(dict(a=[1, True, None, "x"], b=dict(c=2.5))) == [1.0, 2.5]


def test_k1_the_costs_only_cells_hold_the_divided_values_only(tmp_path):
    """Spec 9-1 sec. 17 K1: every cell in units of loss holds <name>_over_dinf next to its counts only; none of the
    plain names (probe_9a_helpers.UNDIVIDED) is anywhere in the output, and the output without --costs-only has them."""
    copy_dir = write_copy(tmp_path / "copy", costs_rows(), DET)
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "costs.json"), "--n-boot", "10", "--costs-only"]) == 0
    res = json.loads((tmp_path / "costs.json").read_text())
    assert H.undivided_in(res) == [] and H.forbidden_in(res) == []
    full = res["checkpoints"]["full"]["costs"]
    over = lambda *names: {f"{n}_over_dinf" for n in names}
    shapes = lambda d: {frozenset(cell) for size in d.values() for cell in size.values()}
    for key in ("whole/fp32", "whole/bf16"):
        assert shapes(full["variance"][key]) == {frozenset(over(
            "sd_between_probes", "se_at_64", "se_at_128", "paired_se_over_E_median"))}
        assert shapes(full["se_over_E"][key]) == {frozenset({"n_probes", "n_micro"} | over("se"))}
    assert shapes(full["bf16_minus_fp32"]["whole"]) == {frozenset({"n"} | over("mean", "se", "sd"))}
    assert {p: set(d) for p, d in full["native_minus_wd_off"].items()} == {
        p: {"n"} | over("mean") for p in ("fp32", "bf16")}
    assert set(full["big_E"]) == {"B", "c", "precision", "n", "n_probes", "n_micro"} | over(
        "se_over_E", "paired_se_over_E_median")
    assert AN.main([str(copy_dir), "--out", str(tmp_path / "all.json"), "--n-boot", "10"]) == 0
    found = {path.rsplit(".", 1)[-1] for path in H.undivided_in(json.loads((tmp_path / "all.json").read_text()))}
    assert found == H.UNDIVIDED - {"se_over_E", "bf16_minus_fp32_all_probes"}
    # the section se_over_E holds cells; a plain value under that name is found
    assert H.undivided_in(dict(costs=dict(se_over_E={}, big_E=dict(se_over_E=0.1)))) == ["costs.big_E.se_over_E"]


def test_k1_d_infinity_not_positive_gives_the_reason_only():
    """Spec 9-1 sec. 17 K1: where D-infinity is not positive, every divided value of that target and precision is the
    reason (bf16 - fp32 by fp32's), and no number in units of loss is written next to it, only the counts."""
    rows = costs_rows(sign=-1.0)
    d_inf = internal_d_inf(rows)
    assert all(d < 0 for d in d_inf.values())
    out = AN.analyse_checkpoint(rows, n_boot=10, costs_only=True)
    reason = lambda key: f"not defined: D-infinity of {key} is not positive"
    assert out["d_infinity"] == {key: reason(key) for key in d_inf}
    cells = [(key, cell) for key in d_inf for part in ("variance", "se_over_E") for size in out[part][key].values()
             for cell in size.values()]
    cells += [("whole/fp32", cell) for size in out["bf16_minus_fp32"]["whole"].values() for cell in size.values()]
    cells += [(f"whole/{p}", cell) for p, cell in out["native_minus_wd_off"].items()] + [("whole/fp32", out["big_E"])]
    counts = {"n", "n_probes", "n_micro", "B", "c", "precision"}
    assert len(cells) == 2 * (6 + 12) + 12 + 2 + 1  # per precision: variance 2 B x 3 c, se_over_E 4 sizes x 3 c
    for key, cell in cells:
        rest = {k: v for k, v in cell.items() if k not in counts}
        assert rest and rest == {k: reason(key) for k in rest if k.endswith("_over_dinf")}
    assert H.giving(H.numbers(out), d_inf.values()) == []


# ----------------------------------------------------------------------------- spec 9-1 sec. 18.1: --costs-only --scan

C7 = ["0.015625", "0.03125", "0.0625", "0.125", "0.25", "0.5", "1"]
BASE4 = [4.0, 4.1, 3.9, 4.0]  # L_E(w) per micro-batch of 8 on E_sel and E_eval
BIG8 = [4.2, 4.0, 4.1, 3.9, 4.05, 3.95, 4.0, 4.1]  # on E_big
C_STAR = {8: 0.1, 16: 0.4, 64: 0.03, 32: 2.0}  # the maximum of A(c) per B (32: beyond C, so A peaks at its end)


def quad(c, c_star, a_star=0.5):
    return a_star * (2 * c / c_star - (c / c_star) ** 2)


def scan_rows(seed=1, v3=0.01, swap=False):
    """One scan checkpoint, whole model, fp32: grid 8 and 16 (3 selection, 4 held-out probes), references at 64 and 32
    (2 + 2), E_sel and E_eval of 4 micro-batches of 8; A_{i,m}(c) = quad(c, C_STAR[B]) + a probe effect per c + a
    micro-batch effect; the held-out probes at 16 also on E_big (8 micro-batches) at c = 1/16; repeats differing by
    v3; swap: the grid B labels 8 and 16 exchanged."""
    rng = np.random.default_rng(seed)
    base_l = dict(E_sel=dict(fp32=dict(loss=float(np.mean(BASE4)), means=BASE4)),
                  E_eval=dict(fp32=dict(loss=float(np.mean(BASE4)), means=BASE4)),
                  E_big=dict(fp32=dict(loss=float(np.mean(BIG8)), means=BIG8)))
    timed = dict(n_seq=dict(E_sel=32, E_eval=32, E_big=64),
                 times=dict(eval_s=dict(E_sel=dict(fp32=0.06), E_eval=dict(fp32=0.06), E_big=dict(fp32=0.12))))
    label = (lambda b: {8: 16, 16: 8}.get(b, b)) if swap else (lambda b: b)
    rows = [row("v1", differences=[], non_finite=[], deterministic=False),
            row("baseline", index=1, sample_ids=[], L=base_l, **timed)]

    def probe(role, b, i, span, big=False):
        eff = rng.normal(0, 0.01, len(C7))
        a = dict(whole=dict(fp32={c: entry(BASE4, [quad(float(c), C_STAR[b]) + eff[k] + rng.normal(0, 0.005)
                                                   for _ in range(4)]) for k, c in enumerate(C7)}))
        more = {}
        if big:
            more = dict(E_big=["E_big", 0, 64], A_big=dict(whole=dict(fp32={"0.0625": entry(
                BIG8, [quad(0.0625, C_STAR[b]) + eff[2] + rng.normal(0, 0.005) for _ in range(8)])})))
        return row(role, B=label(b), i=i, micro=4, eval_micro=8, sample_ids=[list(span)], v2=[], non_finite=[],
                   fired=False, refresh=False, A=a, times=dict(load_s=0.1, gradient_s=0.2, step_s=0.01,
                                                               eval_s=dict(fp32=0.6)), **more)
    for b in (8, 16):
        for i in range(7):
            rows.append(probe("sel" if i < 3 else "held", b, i, H.C.probe_span(b, i), big=b == 16 and i >= 3))
        rows.append(row("repeat", B=label(b), i=0, repeat_of=str(label(b)), bitwise=False, rel_diff=v3, v2=[],
                        sample_ids=[list(H.C.probe_span(b, 0))]))
    for b in (64, 32):
        for k in range(4):
            rows.append(probe("ref_sel" if k < 2 else "ref_held", b, k, H.C.ref_span(k, 64, b == 32)))
    rows.append(row("baseline", index=2, sample_ids=[], L=copy.deepcopy(base_l), **copy.deepcopy(timed)))
    rows.append(row("checkpoint", status="complete", checks=dict(
        v3={str(label(b)): dict(bitwise=False, rel_diff=v3) for b in (8, 16)}, v4=dict(E_eval=dict(fp32=0.0)),
        fired={}, non_finite={})))
    return rows


def scan_copy(root, rows, name="full"):
    """A copy of the scan: process1.json and the rows of one checkpoint (no process 2)."""
    (root / "rows").mkdir(parents=True)
    (root / "slurm").mkdir()
    (root / "rows" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "process1.json").write_text(json.dumps(summary("1", "complete", [name])))
    return root


def hand_scan(rows, n_boot=AN.RC4_BOOT):
    """The cells of one checkpoint by hand (statistics and plain loops), and the big-E ratio."""
    cv = [float(c) for c in C7]
    of = lambda role, b: [r for r in rows if r["role"] == role and r["B"] == b]
    a = lambda r, c: r["A"]["whole"]["fp32"][c]["A"]
    pick = lambda sel: max(range(7), key=lambda k: (statistics.mean(a(r, C7[k]) for r in sel), -k))
    k_ref = pick(of("ref_sel", 64))
    d_inf = statistics.mean(a(r, C7[k_ref]) for r in of("ref_held", 64))
    cells = []
    for kind, b, sel, held in [("grid", b, of("sel", b), of("held", b)) for b in (8, 16)] + [
            ("reference", b, of("ref_sel", b), of("ref_held", b)) for b in (64, 32)]:
        k = pick(sel)
        per = lambda c: [statistics.mean(BASE4[m] - r["A"]["whole"]["fp32"][c]["means"][m] for r in held)
                         for m in range(4)]
        sd = [statistics.stdev(a(r, c) for r in held) for c in C7]
        se_e = [statistics.stdev(per(c)) / 2 for c in C7]
        abar = [statistics.mean(per(c)) for c in C7]
        j = max(range(7), key=lambda x: (abar[x], -x))
        fit = None
        if 0 < j < 6:
            c3, a3 = cv[j - 1:j + 2], abar[j - 1:j + 2]
            s11 = sum(c * c for c in c3)
            s12 = sum(-c ** 3 / 2 for c in c3)
            s22 = sum(c ** 4 / 4 for c in c3)
            t1, t2 = sum(c * y for c, y in zip(c3, a3)), sum(-c * c / 2 * y for c, y in zip(c3, a3))
            det = s11 * s22 - s12 * s12
            alpha, beta = (s22 * t1 - s12 * t2) / det, (s11 * t2 - s12 * t1) / det
            if beta > 0 and c3[0] <= alpha / beta <= c3[2]:
                fit = dict(a_star=alpha ** 2 / (2 * beta), loss=1 - abar[k] / (alpha ** 2 / (2 * beta)))
                if kind == "grid":
                    kk = (8, -6, 1)
                    m_ = np.array([[[BASE4[m] - r["A"]["whole"]["fp32"][C7[x]]["means"][m] for x in range(j - 1, j + 2)]
                                    for m in range(4)] for r in held])
                    rng = np.random.default_rng(AN.RC4_SEED)
                    boots = []
                    for _ in range(n_boot):
                        ii, mm = rng.integers(0, len(held), len(held)), rng.integers(0, 4, 4)
                        mean3 = m_[np.ix_(ii, mm)].mean(axis=(0, 1))
                        boots.append(sum(w * v for w, v in zip(kk, mean3)))
                    fit["z"] = sum(w * v for w, v in zip(kk, a3)) / statistics.stdev(boots)
        cells.append(dict(kind=kind, k=k, c_hat=cv[k], sd=sd, se_e=se_e, fit=fit, abar=abar))
    big = [r for r in of("held", 16)]
    se_big = statistics.stdev([statistics.mean(BIG8[m] - r["A_big"]["whole"]["fp32"]["0.0625"]["means"][m]
                                               for r in big) for m in range(8)]) / math.sqrt(8)
    se_small = statistics.stdev([statistics.mean(BASE4[m] - r["A"]["whole"]["fp32"]["0.0625"]["means"][m]
                                                 for r in big) for m in range(4)]) / 2
    return dict(cells=cells, d_inf=d_inf, ratio=se_big / (se_small * math.sqrt(32 / 64)))


def test_scan_pooled_values_and_readings_against_a_hand_calculation(tmp_path):
    """Spec 9-1 sec. 18.1 (i)-(v) and the readings R-C1 to R-C4'' over two copies (one checkpoint each), from the
    synthetic micro-batch means by hand: c-hat range, the maxima at c-hat over D-infinity, the big-E ratio, the R-C3
    counts, the R-C4'' fits, |z| > 2 and the largest loss_sel."""
    copies = [scan_copy(tmp_path / f"c{s}", scan_rows(seed=s)) for s in (1, 2)]
    out = tmp_path / "scan.json"
    assert AN.main([*map(str, copies), "--out", str(out), "--costs-only", "--scan"]) == 0
    pooled = json.loads(out.read_text())["scan_pooled"]
    hand = [hand_scan(scan_rows(seed=s)) for s in (1, 2)]
    cells = [dict(c, d_inf=h["d_inf"]) for h in hand for c in h["cells"]]
    grid = [c for c in cells if c["kind"] == "grid"]
    hats = [c["c_hat"] for c in cells]
    assert pooled["n_checkpoints_read"] == 2 and pooled["n_cells"] == dict(grid_B=4, reference=4)
    assert pooled["cells_excluded"] == dict(n=0, reasons=[])
    assert pooled["c_hat_range"] == dict(min=min(hats), max=max(hats), n_at_lowest=hats.count(1 / 64),
                                         n_at_highest=hats.count(1.0))
    assert pooled["c_hat_range"]["n_at_highest"] == 2  # the reference size 32, whose A peaks beyond C
    assert pooled["at_c_hat"] == dict(
        max_se_at_64_over_dinf=pytest.approx(max(c["sd"][c["k"]] / 8 / c["d_inf"] for c in grid), rel=1e-12),
        max_se_at_128_over_dinf=pytest.approx(max(c["sd"][c["k"]] / math.sqrt(128) / c["d_inf"] for c in grid),
                                              rel=1e-12),
        max_se_over_E_1024_over_dinf=pytest.approx(max(c["se_e"][c["k"]] / c["d_inf"] for c in cells), rel=1e-12))
    assert pooled["big_E"] == dict(max_measured_over_projected=pytest.approx(max(h["ratio"] for h in hand), rel=1e-12),
                                   n_checkpoints=2)
    off = [c for c in cells if c["k"] != 4]
    assert pooled["r_c3"] == dict(
        n_c_hat_quarter=len(cells) - len(off), n_c_hat_not_quarter=len(off),
        n_se_at_64_cells=sum(c["kind"] == "grid" for c in off),
        se_at_64_at_most_quarter=sum(c["sd"][c["k"]] <= c["sd"][4] for c in off if c["kind"] == "grid"),
        n_se_over_E_cells=len(off), se_over_E_at_most_quarter=sum(c["se_e"][c["k"]] <= c["se_e"][4] for c in off))
    fitted = [c for c in cells if c["fit"]]
    rc4 = pooled["r_c4"]
    assert rc4["grid_B"] == dict(n_fit=sum(bool(c["fit"]) for c in grid), n_no_fit=sum(not c["fit"] for c in grid))
    assert rc4["reference"]["n_fit"] + rc4["reference"]["n_no_fit"] == 4 and rc4["no_fit_reasons"]["edge"] >= 2
    assert rc4["n_fitted_grid_B"] == sum(bool(c["fit"]) for c in grid) == 4
    assert rc4["n_abs_z_above_2"] == sum(abs(c["fit"]["z"]) > 2 for c in grid if c["fit"])
    assert rc4["max_loss_sel"] == pytest.approx(max(c["fit"]["loss"] for c in fitted), rel=1e-9)
    assert (rc4["n_boot"], rc4["boot_seed"]) == (2000, 20261023)
    r = pooled["readings"]
    low, high = min(hats) / 4, max(hats) * 4 * 16  # c-hat at the upper end: two factors of 4 further up
    assert r["R_C1"]["low"] == low and r["R_C1"]["high"] == high and r["R_C1"]["powers_of_2"][0] == low
    assert r["R_C1"]["powers_of_2"][-1] == high and all(y == 2 * x for x, y in zip(r["R_C1"]["powers_of_2"],
                                                                                   r["R_C1"]["powers_of_2"][1:]))
    assert r["R_C1"]["not_located"] == ["c-hat at the highest c of C (1) in 2 cell(s)"]
    at = pooled["at_c_hat"]
    factor = max(1.0, pooled["big_E"]["max_measured_over_projected"])
    proj = {n: at["max_se_over_E_1024_over_dinf"] * math.sqrt(1024 / n) * (factor if n > 1024 else 1)
            for n in (1024, 2048, 4096, 8192)}
    size = next((n for n in proj if proj[n] <= 0.0289), None)
    assert r["R_C2"]["rule_2"] == dict(E=size or 8192, projected={str(n): pytest.approx(v) for n, v in proj.items()},
                                       shortfall=None if size else pytest.approx(proj[8192]))
    want3 = (dict(probes=64, shortfall=None) if at["max_se_at_64_over_dinf"] <= 0.0289 else dict(
        probes=128, shortfall=None if at["max_se_at_128_over_dinf"] <= 0.0289 else at["max_se_at_128_over_dinf"]))
    assert r["R_C2"]["rule_3"] == want3
    c3 = pooled["r_c3"]
    assert r["R_C3"] == ("supported" if c3["se_at_64_at_most_quarter"] == c3["n_se_at_64_cells"] and
                         c3["se_over_E_at_most_quarter"] == c3["n_se_over_E_cells"] else "not supported")
    n_fit = rc4["grid_B"]["n_fit"] + rc4["reference"]["n_fit"]
    assert r["R_C4"] == dict(result="supported" if n_fit >= 0.8 * 8 and rc4["n_abs_z_above_2"] <= 0.4
                             else "not supported", fit_fraction=n_fit / 8, z_fraction=rc4["n_abs_z_above_2"] / 4)


def test_scan_rc4_cell_contrast_branches_and_bootstrap():
    """R-C4'' of one cell: k proportional to (8, -6, 1) on a factor-2 grid; "fit not available" at an end of C, with
    beta <= 0 and with c* outside the two neighbours; z from a bootstrap over probes and micro-batches drawn
    independently (a new generator with seed 20261023 per cell), the same in two calls; no z in a reference cell."""
    k = AN.residual_contrast([0.0625, 0.125, 0.25])
    assert list(k / k[2]) == [8.0, -6.0, 1.0]
    cv = [float(c) for c in C7]
    flat = lambda ab: np.tile(np.asarray(ab, dtype=float), (2, 2, 1))
    assert AN.rc4_cell(flat([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), cv, 3, True) == dict(fit=False, reason="edge")
    assert AN.rc4_cell(flat([0.7, 0.2, 0.1, 0, 0, 0, 0]), cv, 3, True) == dict(fit=False, reason="edge")
    assert AN.rc4_cell(flat([0, 0, -0.5, 0.01, 0.0, -1, -1]), cv, 3, True)["reason"] == "beta_not_positive"
    assert AN.rc4_cell(flat([0, 0, 0.01, 0.3, 0.2999, 0, 0]), cv, 3, True)["reason"] == "c_star_outside"
    rows = scan_rows(seed=3)
    held = [r for r in rows if r["role"] == "held" and r["B"] == 8]
    m = AN.micro_matrix(held, BASE4, C7)
    assert m.shape == (4, 4, 7)
    one, two = AN.rc4_cell(m, cv, 3, True), AN.rc4_cell(m, cv, 3, True)
    hand = next(c for c in hand_scan(rows)["cells"] if c["kind"] == "grid")
    assert one == two and one["fit"] and one["z"] == pytest.approx(hand["fit"]["z"], rel=1e-9)
    assert one["a_star"] == pytest.approx(hand["fit"]["a_star"], rel=1e-9)
    assert AN.rc4_cell(m, cv, 3, False)["z"] is None
    # loss_sel takes A at the c chosen on E_sel, which need not be the maximum of the held-out mean
    abar = m.mean(axis=(0, 1))
    for k_sel in (0, 6):
        assert AN.rc4_cell(m, cv, k_sel, False)["loss_sel"] == pytest.approx(1 - abar[k_sel] / one["a_star"], rel=1e-12)
    # resampling the probes only would give another standard error
    rng = np.random.default_rng(AN.RC4_SEED)
    j = int(np.argmax(m.mean(axis=(0, 1))))
    sub, kk = m[:, :, j - 1:j + 2], AN.residual_contrast(cv[j - 1:j + 2])
    probes_only = np.std([kk @ sub[rng.integers(0, 4, 4)].mean(axis=(0, 1)) for _ in range(2000)], ddof=1)
    assert abs(kk @ sub.mean(axis=(0, 1)) / probes_only - one["z"]) > 1e-6


def test_scan_writes_no_value_per_b_c_or_checkpoint(tmp_path, capsys):
    """Spec 9-1 sec. 18.1-18.2: the exact keys; per checkpoint only times, checks and V3; no numeric leaf of the output
    is a per-cell value (c-hat aside, the grid values) other than the pooled maxima, which are one cell's value by
    definition; no leaf or ratio of two leaves is D-infinity (sec. 17); none of the J4 / K1 names."""
    rows = [scan_rows(seed=s) for s in (1, 2)]
    copies = [scan_copy(tmp_path / f"c{s}", r) for s, r in zip((1, 2), rows)]
    out = tmp_path / "scan.json"
    capsys.readouterr()
    assert AN.main([*map(str, copies), "--out", str(out), "--costs-only", "--scan"]) == 0
    res = json.loads(out.read_text())
    assert set(res) == {"inputs", "costs_only", "scan", "checkpoints", "not_read", "processes", "missing_processes",
                        "job_failures", "baseline_eval_s_per_sequence", "scan_pooled", "nonfinite_fields"}
    assert set(res["checkpoints"]) == {"full"} or len(res["checkpoints"]) == 1  # both copies name it "full"
    for ck in res["checkpoints"].values():
        assert set(ck) == {"copy", "deterministic", "times", "checks"} and set(ck["checks"]) == {"v3", "v4", "fired",
                                                                                                  "non_finite"}
    pooled = res["scan_pooled"]
    assert set(pooled) == {"n_checkpoints_read", "n_cells", "cells_excluded", "c_hat_range", "at_c_hat", "big_E",
                           "r_c3", "r_c4", "readings"}
    assert set(pooled["r_c4"]) == {"grid_B", "reference", "no_fit_reasons", "n_fitted_grid_B", "n_abs_z_above_2",
                                   "max_loss_sel", "n_boot", "boot_seed"}
    assert set(pooled["readings"]) == {"sigma_part", "R_C1", "R_C2", "R_C3", "R_C4"}
    parts = ("n_cells", "cells_excluded", "c_hat_range", "at_c_hat", "big_E", "r_c3")
    assert {k: set(pooled[k]) for k in parts} == dict(
        n_cells={"grid_B", "reference"}, cells_excluded={"n", "reasons"},
        c_hat_range={"min", "max", "n_at_lowest", "n_at_highest"},
        at_c_hat={"max_se_at_64_over_dinf", "max_se_at_128_over_dinf", "max_se_over_E_1024_over_dinf"},
        big_E={"max_measured_over_projected", "n_checkpoints"},
        r_c3={"n_c_hat_quarter", "n_c_hat_not_quarter", "n_se_at_64_cells", "se_at_64_at_most_quarter",
              "n_se_over_E_cells", "se_over_E_at_most_quarter"})
    assert all(not isinstance(v, (dict, list)) for k in ("c_hat_range", "at_c_hat", "big_E", "r_c3")
               for v in pooled[k].values())
    leaves = H.numbers(res)
    internal = [AN.scan_cells(r) for r in rows]
    per_cell = []
    for ck in internal:
        per_cell.append(ck["d_inf"])
        for c in ck["cells"]:
            per_cell += [*c["sd"], *c["se_e"], *(c["sd"] / 8 / ck["d_inf"]), *(c["se_e"] / ck["d_inf"]),
                         *(c["sd"] / math.sqrt(128) / ck["d_inf"])]
            per_cell += [v for k, v in c["rc4"].items() if k in ("alpha", "beta", "c_star", "a_star", "loss_sel", "z")
                         and v is not None]
        per_cell.append(ck["big_ratio"])
    allowed = [pooled["at_c_hat"][k] for k in pooled["at_c_hat"]] + [pooled["r_c4"]["max_loss_sel"],
                                                                     pooled["big_E"]["max_measured_over_projected"]]
    close = lambda x, y: abs(x - y) <= 1e-12 * max(abs(x), abs(y))
    leaked = [x for x in per_cell if any(close(x, y) for y in leaves) and not any(close(x, y) for y in allowed)]
    assert leaked == []
    assert H.giving(leaves, [ck["d_inf"] for ck in internal]) == [] and H.forbidden_in(res) == []
    printed = capsys.readouterr()
    assert not any(f"{x:.6g}" in printed.out + printed.err for x in per_cell if abs(x) > 1e-3)


def test_scan_pooled_is_the_same_when_cells_change_places(tmp_path):
    """The pooled block does not depend on which grid B or which copy a cell belongs to (nothing per B or per
    checkpoint is in it): the B labels 8 and 16 exchanged and the copies in the other order give the same block."""
    blocks = []
    for case, swap, order in (("a", False, (1, 2)), ("b", True, (2, 1))):
        copies = [scan_copy(tmp_path / case / f"c{s}", scan_rows(seed=s, swap=swap)) for s in order]
        out = tmp_path / f"{case}.json"
        assert AN.main([*map(str, copies), "--out", str(out), "--costs-only", "--scan"]) == 0
        blocks.append(json.loads(out.read_text())["scan_pooled"])
    assert blocks[0] == blocks[1]


def test_scan_v3_tolerance_process1_only_and_refusals(tmp_path, capsys):
    """V3 within 0.242 (README rule 7) is read, above it the checkpoint is not; a copy of process 1 only is complete;
    without process1.json it is reported; --scan needs --costs-only and writes no figures."""
    ok = scan_copy(tmp_path / "ok", scan_rows(v3=0.242))
    bad = scan_copy(tmp_path / "bad", scan_rows(v3=0.25), name="bad")
    out = tmp_path / "o.json"
    assert AN.main([str(ok), "--out", str(out), "--costs-only", "--scan"]) == 0
    assert json.loads(out.read_text())["missing_processes"] == {}
    assert AN.main([str(ok), str(bad), "--out", str(out), "--costs-only", "--scan"]) == 3
    res = json.loads(out.read_text())
    assert res["not_read"] == {"bad": [f"V3: the repeat of {b} differs by 0.25 > 0.242 (README rule 7)"
                                       for b in ("8", "16")]}
    assert res["scan_pooled"]["n_checkpoints_read"] == 1 and "times" in res["checkpoints"]["bad"]
    (ok / "process1.json").unlink()
    assert AN.main([str(ok), "--out", str(out), "--costs-only", "--scan"]) == 3
    assert list(json.loads(out.read_text())["missing_processes"].values()) == [
        ["process1.json is missing: the process did not start or did not end"]]
    capsys.readouterr()
    assert AN.main([str(bad), "--out", str(tmp_path / "x.json"), "--scan"]) == 1
    assert "--scan goes with --costs-only" in capsys.readouterr().err
    assert AN.main([str(bad), "--out", str(tmp_path / "x.json"), "--scan", "--costs-only", "--figures", "f"]) == 1
    capsys.readouterr()
    for extra in (["--scan"], ["--costs-only"], ["--figures", "f"]):
        assert AN.main([str(bad), "--out", str(tmp_path / "x.json"), "--det", *extra]) == 1
        assert "--det is used alone" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


# ----------------------------------------------------------------------------- spec 9-1 sec. 19: --det

def test_det_rho_labels_at_their_bounds():
    """R-D2': rho = median D-against-N / median N spread; <= 1.2 within, < 2 undetermined, >= 2 systematic; b / s =
    sqrt(2 rho^2 - 1), not defined below 1 / sqrt(2); a zero N spread gives identical or systematic (rho infinite)."""
    s = [1e-4] * 4
    lab = lambda rho: AN.rho_label([rho * 1e-4] * 8, s)
    assert lab(1.2)["label"] == "within the default spread" and lab(1.2)["b_over_s"] == pytest.approx(math.sqrt(1.88))
    assert lab(1.2 * (1 + 1e-9))["label"] == "undetermined" and lab(1.99)["label"] == "undetermined"
    assert lab(2.0)["label"] == "systematic difference" and lab(0.6)["b_over_s"] == "not defined"
    assert lab(1.6)["b_over_s"] == pytest.approx(math.sqrt(2 * 2.56 - 1))
    x = AN.rho_label([1.0, 2.0, 3.0, 10.0], [1.0, 1.0, 2.0, 4.0])
    assert (x["rho"], x["median_D_vs_N"], x["max_D_vs_N"], x["median_N_spread"], x["max_N_spread"],
            x["n_D_vs_N"], x["n_N_spread"]) == (2.5 / 1.5, 2.5, 10.0, 1.5, 4.0, 4, 4)
    assert AN.rho_label([0.0] * 8, [0.0] * 4)["label"] == "identical"
    z = AN.rho_label([0.0] * 3 + [1e-9] * 5, [0.0] * 4)
    assert z["label"] == "systematic difference" and z["rho"] == "infinite"


def det_rows(process, spread, vs, bitwise=True, v4=0.0, bad=()):
    """Rows of one checkpoint of process D or N: B 16 and 256, probes 0-3 twice; spread[B]: the repeat differences;
    vs[key]: D-against-N of N's two computations ([x1, x2] or "no D: ..."); bad: probes with a non-finite value."""
    d = process == "D"
    rows = [row("v1", differences=[], non_finite=[], deterministic=d, method="m")]
    for b in (16, 256):
        for i in range(4):
            key = f"{b}/{i}"
            times = dict(load_s=0.1, gradient_s=0.4 if d else 0.2, step_s=0.01)
            rows.append(row("probe", B=b, i=i, computation=1, non_finite=["delta"] if key in bad else [],
                            times=times, sample_ids=[list(H.C.probe_span(b, i))]))
            rep = row("repeat", B=b, i=i, computation=2, repeat_of=key, bitwise=bitwise or b == 16,
                      rel_diff=spread[b], rel_diff_parts=dict(whole=spread[b], qkv=2 * spread[b]), non_finite=[],
                      times=times, sample_ids=[list(H.C.probe_span(b, i))])
            if not d:
                v = vs[key]
                rep["vs_D"] = v if isinstance(v, str) else [dict(whole=x, qkv=2 * x) for x in v]
            rows.append(rep)
    for index, ev in ((1, 9.0), (2, 0.5 if d else 0.25)):
        rows.append(row("baseline", index=index, sample_ids=[["E_sel", 0, 256]], n_seq=dict(E_sel=256),
                        L=dict(E_sel={p: dict(loss=4.0 + (v4 if index == 2 else 0.0), means=[4.0]) for p in
                                      ("bf16", "fp32")}),
                        times=dict(eval_s=dict(E_sel=dict(bf16=ev, fp32=2 * ev)))))
    rows.append(row("checkpoint", status="complete"))
    return rows


def test_det_labels_summary_no_d_non_finite_times_and_r_d1():
    """--det on synthetic rows: per B the label from rho (B 16 within, B 256 systematic), the summary the most severe;
    a probe whose D file was missing is "no D" with N's reason and its pairs are left out; a non-finite probe leaves
    the medians; the time ratios D / N (gradient 2x; evaluation from the second L_E(w): 2x); R-D1."""
    vs = {f"16/{i}": [1.0e-4, 1.0e-4] for i in range(4)}
    vs.update({f"256/{i}": [3.0e-3, 3.0e-3] for i in range(4)})
    vs["256/3"] = "no D: u10_B256_i3.pt or its .sha256 is not in /d"
    read = {("m", 10): dict(D=det_rows("D", {16: 0.0, 256: 0.0}, None, bitwise=False, v4=1e-7),
                            N=det_rows("N", {16: 1e-4, 256: 1e-3}, vs, bad=("16/0",)), no_D=None),
            ("m", 20): dict(D=None, N=det_rows("N", {16: 1e-4, 256: 1e-3}, vs), no_D="no D: D not read (V8: x)")}
    res = AN.det_analysis(read)
    u10 = res["methods"]["m"]["u10"]
    assert u10["R_D2"]["16"]["whole"]["label"] == "within the default spread" and u10["R_D2"]["16"]["whole"][
        "n_D_vs_N"] == 6 and u10["R_D2"]["16"]["whole"]["n_N_spread"] == 3
    assert u10["R_D2"]["256"]["qkv"]["rho"] == pytest.approx(3.0) and u10["R_D2"]["256"]["whole"]["n_D_vs_N"] == 6
    assert u10["summary_label"] == "systematic difference" and u10["no_D"] == {"256/3": vs["256/3"]}
    assert u10["D"]["v3"]["not_bitwise"] == ["256/0", "256/1", "256/2", "256/3"]
    assert u10["D"]["v4"] == dict(bf16=pytest.approx(1e-7), fp32=pytest.approx(1e-7))
    assert u10["times"]["16"]["gradient_s"] == dict(D=0.4, N=0.2, ratio=2.0)
    assert u10["times"]["eval_s_per_sequence"]["fp32"] == dict(D=1.0 / 256, N=0.5 / 256, ratio=2.0)
    u20 = res["methods"]["m"]["u20"]
    assert u20["D"] == "no D: D not read (V8: x)" and u20["summary_label"] == "no D"
    assert set(u20["no_D"]) == {f"{b}/{i}" for b in (16, 256) for i in range(4)}
    assert res["R_D1"] == dict(result="does not repeat", failing=[
        "m u10: V3 not bitwise at ['256/0', '256/1', '256/2', '256/3']; V4 not 0 in ['bf16', 'fp32']"],
        not_determined=["m u20: no D: D not read (V8: x)"])
    vs30 = {f"16/{i}": [1.5e-4, 1.5e-4] for i in range(4)}
    vs30.update({f"256/{i}": [2.5e-3, 2.5e-3] for i in range(4)})
    mixed = AN.det_analysis({("m", 30): dict(D=det_rows("D", {16: 0.0, 256: 0.0}, None),
                                             N=det_rows("N", {16: 1e-4, 256: 1e-3}, vs30), no_D=None)})
    block = mixed["methods"]["m"]["u30"]
    assert block["R_D2"]["16"]["whole"]["label"] == "undetermined" and block["summary_label"] == "systematic difference"
    good = {("m", 10): dict(D=det_rows("D", {16: 0.0, 256: 0.0}, None), N=read[("m", 10)]["N"], no_D=None)}
    assert AN.det_analysis(good)["R_D1"] == dict(result="repeats", failing=[], not_determined=[])


def test_scan_readings_at_their_ends():
    """R-C1 to R-C4'' from given pooled values: c-hat at the lowest c (two factors of 4 further down, recorded); rule 2
    with the big-E factor and with a shortfall at 8,192; rule 3 at 64, at 128, and 128 with the shortfall; R-C3 not
    applicable; R-C4'' at its bounds (80% of the cells fitted, 10% of the fitted grid-B cells with |z| > 2)."""
    cv = [float(c) for c in C7]

    def pool(lo=1 / 64, hi=0.25, n_lo=1, n_hi=0, se_e=0.02, ratio=1.1, se64=0.02, se128=0.01, off=0, fit=(8, 2),
             z=(10, 1)):
        return dict(c_hat_range=dict(min=lo, max=hi, n_at_lowest=n_lo, n_at_highest=n_hi),
                    at_c_hat=dict(max_se_at_64_over_dinf=se64, max_se_at_128_over_dinf=se128,
                                  max_se_over_E_1024_over_dinf=se_e),
                    big_E=dict(max_measured_over_projected=ratio, n_checkpoints=8),
                    n_cells=dict(grid_B=10, reference=0),
                    r_c3=dict(n_c_hat_not_quarter=off, se_at_64_at_most_quarter=0, n_se_at_64_cells=0,
                              se_over_E_at_most_quarter=0, n_se_over_E_cells=0),
                    r_c4=dict(grid_B=dict(n_fit=fit[0]), reference=dict(n_fit=fit[1] - 2), n_fitted_grid_B=z[0],
                              n_abs_z_above_2=z[1]))
    r = AN.scan_readings(pool(), cv)
    assert r["R_C1"] == dict(low=1 / 64 / 4 / 16, high=1.0, powers_of_2=[2.0 ** -k for k in range(12, -1, -1)],
                             not_located=["c-hat at the lowest c of C (0.015625) in 1 cell(s)"])
    # 1,024 is measured: the big-E factor multiplies the projections to 2,048-8,192 only (README R-C2)
    proj = {n: 0.02 * math.sqrt(1024 / n) * (1.1 if n > 1024 else 1) for n in (1024, 2048, 4096, 8192)}
    assert r["R_C2"]["rule_2"] == dict(E=1024, projected=pytest.approx(proj), shortfall=None)
    r = AN.scan_readings(pool(se_e=0.0285, ratio=1.1), cv)  # 0.0285 x 1.1 would be above sigma_part
    assert r["R_C2"]["rule_2"]["E"] == 1024 and r["R_C2"]["rule_2"]["projected"][1024] == 0.0285
    assert r["R_C2"]["rule_2"]["projected"][2048] == pytest.approx(0.0285 / math.sqrt(2) * 1.1)
    r = AN.scan_readings(pool(), cv)
    r = AN.scan_readings(pool(se_e=0.03, ratio=0.9), cv)  # the factor is at least 1
    assert r["R_C2"]["rule_2"]["E"] == 2048 and r["R_C2"]["rule_2"]["projected"][2048] == pytest.approx(
        0.03 / math.sqrt(2))
    r = AN.scan_readings(pool(se_e=0.1, se64=0.05, se128=0.04), cv)
    assert r["R_C2"]["rule_2"] == dict(E=8192, projected=pytest.approx({n: 0.1 * math.sqrt(1024 / n) * (
                                           1.1 if n > 1024 else 1) for n in (1024, 2048, 4096, 8192)}),
                                       shortfall=pytest.approx(0.1 / math.sqrt(8) * 1.1))
    assert r["R_C2"]["rule_3"] == dict(probes=128, shortfall=0.04)
    assert AN.scan_readings(pool(se64=0.0289), cv)["R_C2"]["rule_3"] == dict(probes=64, shortfall=None)
    assert AN.scan_readings(pool(se64=0.03, se128=0.0289), cv)["R_C2"]["rule_3"] == dict(probes=128, shortfall=None)
    assert r["R_C3"] == "not applicable"
    assert AN.scan_readings(pool(fit=(8, 2), z=(10, 1)), cv)["R_C4"] == dict(result="supported", fit_fraction=0.8,
                                                                           z_fraction=0.1)
    assert AN.scan_readings(pool(fit=(7, 2), z=(10, 1)), cv)["R_C4"]["result"] == "not supported"
    assert AN.scan_readings(pool(fit=(8, 2), z=(10, 2)), cv)["R_C4"]["result"] == "not supported"
    r = AN.scan_readings(pool(lo=0.0625, hi=1.0, n_lo=0, n_hi=3), cv)
    assert (r["R_C1"]["low"], r["R_C1"]["high"]) == (0.0625 / 4, 64.0) and r["R_C1"]["not_located"] == [
        "c-hat at the highest c of C (1) in 3 cell(s)"]


def test_scan_pool_counts_on_given_cells():
    """R-C3 counts (the value at c-hat at most the value at c = 1/4, for se_at_64 in grid-B cells and for the standard
    error over E in all cells; c-hat = 1/4 counted apart) and the exclusion of cells without a positive D-infinity, on
    cells given by hand."""
    def cell(kind, k, sd_k, sd_q, se_k, se_q, d_inf=1.0):
        sd, se = np.full(7, 9.0), np.full(7, 9.0)
        sd[k], sd[4], se[k], se[4] = sd_k, sd_q, se_k, se_q
        return dict(kind=kind, B=8, c_hat=float(C7[k]), k=k, quarter=4, sd=sd, se_e=se, d_inf=d_inf,
                    rc4=dict(fit=False, reason="edge"))
    cells = [cell("grid", 2, 1.0, 2.0, 1.0, 2.0), cell("grid", 3, 3.0, 2.0, 1.0, 2.0),
             cell("grid", 5, 1.0, 2.0, 3.0, 2.0),
             cell("reference", 1, 9.0, 9.0, 1.0, 2.0), cell("grid", 4, 1.0, 1.0, 1.0, 1.0),
             cell("grid", 2, 0.5, 2.0, 0.5, 2.0, d_inf="D-infinity not positive")]
    pool = AN.scan_pool([dict(cells=cells, cv=[float(c) for c in C7], d_inf=1.0, big_ratio=None)])
    assert pool["r_c3"] == dict(n_c_hat_quarter=1, n_c_hat_not_quarter=5, n_se_at_64_cells=4,
                                se_at_64_at_most_quarter=3, n_se_over_E_cells=5, se_over_E_at_most_quarter=4)
    assert pool["cells_excluded"] == dict(n=1, reasons=[
        "left out of the ratios to D-infinity only (D-infinity not positive): 1 cell(s)"])
    assert pool["at_c_hat"]["max_se_at_64_over_dinf"] == 3.0 / 8 and pool["big_E"] == dict(
        max_measured_over_projected=None, n_checkpoints=0)


def test_scan_a_non_finite_reference_batch_leaves_out_the_reference_cells(tmp_path):
    """Spec 9-1 sec. 18.1 Validity (review 2026-10-23 11:32 EDT, S4): a V5 reference batch leaves out the reference
    cells of its checkpoint as a flagged B is left out (c-hat range, maxima, R-C3, R-C4''), with the reason in
    cells_excluded; its grid cells stay in every count, out of the ratios to D-infinity only; the other copy is as it
    was."""
    clean, bad = scan_rows(seed=1), scan_rows(seed=2)
    next(r for r in bad if r["role"] == "ref_held" and r["B"] == 64)["non_finite"] = ["delta"]
    copies = [scan_copy(tmp_path / "c1", clean), scan_copy(tmp_path / "c2", bad)]
    out = tmp_path / "scan.json"
    assert AN.main([*map(str, copies), "--out", str(out), "--costs-only", "--scan"]) == 0
    pooled = json.loads(out.read_text())["scan_pooled"]
    cells = [dict(c, d_inf=h["d_inf"]) for h in [hand_scan(clean)] for c in h["cells"]]
    grid2 = [c for c in hand_scan(bad)["cells"] if c["kind"] == "grid"]
    every = cells + grid2
    hats = [c["c_hat"] for c in every]
    assert pooled["n_cells"] == dict(grid_B=4, reference=2)
    assert pooled["cells_excluded"] == dict(n=4, reasons=[
        "left out (V5: a non-finite reference batch): 2 cell(s)",
        "left out of the ratios to D-infinity only (V5: a non-finite reference batch): 2 cell(s)"])
    assert pooled["c_hat_range"] == dict(min=min(hats), max=max(hats), n_at_lowest=hats.count(1 / 64),
                                         n_at_highest=hats.count(1.0))
    assert pooled["at_c_hat"]["max_se_over_E_1024_over_dinf"] == pytest.approx(
        max(c["se_e"][c["k"]] / c["d_inf"] for c in cells), rel=1e-12)
    assert pooled["r_c3"]["n_c_hat_not_quarter"] == sum(c["k"] != 4 for c in every) == 6
    rc4 = pooled["r_c4"]
    assert rc4["reference"]["n_fit"] + rc4["reference"]["n_no_fit"] == 2 and rc4["n_fitted_grid_B"] == 4
    internal = AN.scan_cells(bad)
    assert [c["kind"] for c in internal["cells"]] == ["grid", "grid"]
    assert internal["excluded"] == [("V5: a non-finite reference batch", 2)]
    flagged = scan_rows(seed=2)
    for r in flagged:
        if r["role"] == "held" and r["B"] == 8 and r["i"] == 3:
            r["non_finite"] = ["delta"]
    assert AN.scan_cells(flagged)["excluded"] == [("V5: a non-finite probe value at its B", 1)]
