"""Tests for spec 1-6 (specs/exp01/1-6_p1b_stage0_state.md sec. 4): experiments/exp01_pilot/p1b_stage0_state.py.

CPU only, synthetic tensors, no real P1 checkpoint. T5 trains a tiny model a few steps with SOAP and KL-SOAP (r1 and
r2) through train.py, so that the optimizer states have the real layout.
"""
import csv
import importlib.util
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torch._dynamo

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_module(REPO / "experiments" / "exp01_pilot" / "p1b_stage0_state.py", "p1b_stage0_state")
T = S.PC.T  # the train module the script maps names with (the preflight_passes fixture patches it)
HAS_KL = (REPO / "third_party" / "kl_opt.py").exists()
J2 = 22222222
SEQ_LEN = 16
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]


def orthogonal(n, seed=0):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q


# ----------------------------------------------------------------------------- T1: O1 basis overlap

def test_t1_basis_overlap():
    n = 6
    q = orthogonal(n)
    same = S.basis_overlap(q, q.clone())
    assert same["n"] == n and same["min"] == pytest.approx(1, abs=1e-12) and same["frac_below"] == 0
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    signs = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    shuffled = S.basis_overlap(q, q[:, perm] * signs)
    assert shuffled["min"] == pytest.approx(1, abs=1e-12) and shuffled["frac_below"] == 0
    c = math.cos(math.pi / 4)
    rot = torch.eye(n, dtype=torch.float64)
    rot[:2, :2] = torch.tensor([[c, -c], [c, c]], dtype=torch.float64)  # 45 degrees within the span of columns 0, 1
    turned = S.basis_overlap(q, q @ rot)
    assert turned["min"] == pytest.approx(c, abs=1e-12) and turned["frac_below"] == 2 / n
    assert turned["mean"] == pytest.approx((2 * c + n - 2) / n, abs=1e-12)


# ----------------------------------------------------------------------------- T2: O2 eigenvalue spacing

def test_t2_eigen_spacing():
    lam = [4.0, 1e-14, 2.0, 1.0, 1.0005]
    gg = torch.diag(torch.tensor(lam, dtype=torch.float64))
    gg[0, 1], gg[1, 0] = 0.3, -0.3  # an antisymmetric part, removed by the symmetrisation
    out = S.eigen_spacing(gg)
    asc = sorted(lam)
    gaps = [(b - a) / abs(b) for a, b in zip(asc, asc[1:])]
    assert out["n"] == 5 and out["n_gaps"] == 4
    assert out["min_gap"] == pytest.approx(min(gaps), rel=1e-9) and out["min_gap"] == pytest.approx(0.0005 / 1.0005)
    assert out["median_gap"] == pytest.approx(float(np.median(gaps)), rel=1e-9)
    assert out["frac_gap_below"] == 1 / 4  # only 1 -> 1.0005
    assert out["frac_tiny"] == 1 / 5 and out["n_positive"] == 5  # 1e-14 <= 1e-12 * 4
    assert out["cond_positive"] == pytest.approx(4 / 1e-14, rel=1e-6)


# ----------------------------------------------------------------------------- T3: O3 second moment, update ratio

def test_t3_update_ratio():
    eps = 1e-8
    # 1e-12 lies between eps^2 and eps: below eps but not below eps^2.
    m = torch.tensor([1.0, -2.0, 0.5, 1e-9, 0.0, 1e-6], dtype=torch.float64)
    v = torch.tensor([1.0, 4.0, 0.25, 1e-17, 1e-20, 1e-12], dtype=torch.float64)
    out = S.update_ratio(m, v, eps)
    r = np.array([1 / (1 + eps), 2 / (2 + eps), 0.5 / (0.5 + eps), 1e-9 / (math.sqrt(1e-17) + eps), 0.0,
                  1e-6 / (1e-6 + eps)])
    assert out["n"] == 6 and out["eps"] == eps and out["frac_v_below_eps2"] == 2 / 6
    assert out["max"] == pytest.approx(r.max(), rel=1e-12) and out["median"] == pytest.approx(np.median(r), rel=1e-12)
    assert out["p99"] == pytest.approx(np.percentile(r, 99), rel=1e-12)
    assert out["p99_9"] == pytest.approx(np.percentile(r, 99.9), rel=1e-12)


# ----------------------------------------------------------------------------- T4: O4 weight difference

def test_t4_weight_diff_equals_per_tensor_diff():
    a = torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float64)
    b = a + 2.0 ** -6
    d, _ = S.per_tensor_diff([("model.w", a)], [("model.w", b)])
    assert S.weight_diff("w", a, b, {("soap", "model.w"): d}, "soap") == d == 2.0 ** -6 / 4
    with pytest.raises(S.DataError, match="Figure 4 CSV"):
        S.weight_diff("w", a, b, {("soap", "model.w"): d * (1 + 1e-12)}, "soap")
    with pytest.raises(S.DataError, match="Figure 4 CSV None"):
        S.weight_diff("w", a, b, {}, "soap")


# ----------------------------------------------------------------------------- T5: every parameter, figures

def write_tokens(path, n_tokens, seed=0):
    np.random.default_rng(seed).integers(0, 32, n_tokens, dtype=np.uint16).tofile(path)


@pytest.fixture
def inputs(tmp_path, monkeypatch, preflight_passes):
    """r1 and r2 of soap and klsoap, trained 3 steps on tiny data, under the run ids of a synthetic J2."""
    monkeypatch.setattr(torch._dynamo.config, "disable", True)  # kl_opt.py's @torch.compile cannot build here
    data = tmp_path / "data"
    data.mkdir()
    write_tokens(data / "train.bin", 200 * SEQ_LEN + 1)
    write_tokens(data / "dev.bin", 20 * SEQ_LEN + 1, seed=1)
    (data / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    root = tmp_path / "in"
    rows = []
    for method in S.METHODS:
        for tag, seed in (("r1", "7"), ("r2", "8")):  # different seeds, so that r1 and r2 differ
            T.train(T.parse_args([
                "--experiment", "exp01", "--wandb-group", "exp01-t", "--role", "test", "--seed", seed,
                "--seed-role", "test", "--horizon-ot", "0", "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1",
                "--global-batch", "4", "--micro-batch", "4", "--optimizer", method, "--lr", "1e-3",
                "--eval-seqs", "4", "--data-dir", str(data), "--ledger-dir", str(root / "ledger"),
                "--ckpt-dir", str(root / "ckpt"), "--run-id", S.PC.run_id(method, tag, J2), "--max-steps", "3",
                "--save-final", "--no-wandb", *TINY_MODEL]))
        models = {t: torch.load(root / "ckpt" / S.PC.run_id(method, t, J2) / "final.pt", map_location="cpu",
                                weights_only=False)["model"] for t in S.RUNS}
        for i, (k, a) in enumerate(models["r1"].items()):
            d, _ = S.per_tensor_diff([("model." + k, a)], [("model." + k, models["r2"][k])])
            rows.append([method, i, "model." + k, S.PF.tensor_group(k), d])
    fig4 = tmp_path / "fig4.csv"
    with open(fig4, "w", newline="") as f:
        csv.writer(f).writerows([["method", "index", "tensor", "group", "rel_diff"], *rows])
    return root, fig4


@pytest.mark.skipif(not HAS_KL, reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")
def test_t5_every_parameter_and_figures(inputs, tmp_path):
    root, fig4 = inputs
    out_json, out_dir = tmp_path / "state.json", tmp_path / "figures"
    assert S.main(["--in-dir", str(root), "--j2-job", str(J2), "--fig4-csv", str(fig4), "--out-json", str(out_json),
                   "--out-dir", str(out_dir)]) == 0
    res = json.loads(out_json.read_text())
    for method in S.METHODS:
        ckpt = torch.load(root / "ckpt" / S.PC.run_id(method, "r1", J2) / "final.pt", map_location="cpu",
                          weights_only=False)
        names = [n for n, _ in S.optimizer_param_names(ckpt["args"])]
        params = res["methods"][method]["parameters"]
        assert [p["name"] for p in params] == names  # none dropped, optimizer index order
        assert all(p["o3"] and set(p["o3"]) == {"r1", "r2"} for p in params)
        assert all(s["o1"] and set(s["o2"]) == {"r1", "r2"} for p in params for s in p["sides"])
        # The sides with a basis, read from the raw state (global index i is the i-th name).
        sides = {names[i]: [j for j, q in enumerate(st["Q"]) if len(q)]
                 for i, st in sorted(ckpt["optimizer"]["state"].items())}
        assert {p["name"]: [s["side"] for s in p["sides"]] for p in params} == sides
        rows = [r for r in res["o4_table"] if r["method"] == method]
        assert {r["parameter"] for r in rows} == set(names)
        assert len(rows) == sum(max(len(s), 1) for s in sides.values())
    assert {p["part"] for p in res["methods"]["klsoap"]["parameters"]} == {"klsoap", "soap"}
    assert {p["part"] for p in res["methods"]["soap"]["parameters"]} == {"soap"}

    for name in S.FIGURES:
        assert (out_dir / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert (out_dir / f"{name}.csv").stat().st_size > 0
    meta = dict(j2=J2, commit=res["commit"], step=res["step"])
    for name, (fig, header, rows) in S.make_figures(res["methods"], meta).items():
        assert fig.get_suptitle().split("\n")[0].strip()
        assert fig.get_suptitle().endswith("P1b stage 0, descriptive, not a criterion; state after 3 steps"), name
        for ax in fig.axes:
            assert ax.get_title().strip() and ax.get_xlabel().strip() and ax.get_ylabel().strip(), name
        sources = [t.get_text() for t in fig.texts if t.get_text().startswith("exp01 P1, ")]
        assert sources == [sources[0]] and sources[0].startswith(f"exp01 P1, J2 job {J2}, commit {res['commit'][:7]}, ")
        assert S.PF.text_problems(fig) == [], name
        plt.close(fig)
