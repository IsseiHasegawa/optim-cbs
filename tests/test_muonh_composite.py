"""Spec 11-4a sec. 8 item 8 (exp03 stream M stage 3): the R_l-weighted composite of scripts/track3_muonh_composite.py by
hand on two and three matrices, D <= 0, an invalid matrix, the radius check on #37's init ratios and with names swapped,
and s1_d0 taken from the row as it is. Standard library only, no torch."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_muonh_composite as COMP  # noqa: E402


def mat(nu, D0, ip_A, ip_B, wn, invalid=False, **more):
    return dict(nu=nu, D0=D0, ip_A=ip_A, ip_B=ip_B, wn=wn, invalid=invalid, **more)


def test_two_matrices_by_hand():
    mats = [mat(2.0, 5.0, 3.0, 12.0, 0.5), mat(1.0, 4.0, -1.0, 2.0, 0.25)]  # the second has ip_A ip_B < 0
    R = [1.5, 3.0]
    est = COMP.composite_R(mats, R, kappa_w=0.2)
    # N = 1.5 * 2 + 3 * 1 = 6; D = 1.5 (5 - sqrt(36) 0.5) + 3 (4 - 0) = 3 + 12 = 15
    assert est["N"] == 6.0 and est["D"] == 15.0
    assert est["n"] == 0.2 * 36.0 and est["m"] == 225.0 and est["note"] is None and est["invalid"] is False


def test_three_matrices_by_hand():
    mats = [mat(1.0, 2.0, 1.0, 1.0, 1.0), mat(0.5, 1.0, 4.0, 1.0, 0.5), mat(2.0, 3.0, 0.0, 9.0, 2.0)]
    R = [1.0, 2.0, 0.5]
    est = COMP.composite_R(mats, R, kappa_w=1.0)
    N = 1.0 * 1.0 + 2.0 * 0.5 + 0.5 * 2.0
    D = 1.0 * (2.0 - 1.0 * 1.0) + 2.0 * (1.0 - 2.0 * 0.5) + 0.5 * (3.0 - 0.0)
    assert (est["N"], est["D"], est["n"], est["m"]) == (N, D, N ** 2, D ** 2)


def test_the_order_of_operations_is_composite2s():
    """The up end of track3_cbs_probe.composite2 with c_l replaced by R_l: R (D0 - sqrt(max(ip_A ip_B, 0)) wn)."""
    mats = [mat(0.1 * i + 0.3, 1.7 + i, 0.31 * i, 0.27 + i, 0.9 / (i + 1)) for i in range(72)]
    R = [0.5 + 0.01 * i for i in range(72)]
    want = 0
    for x, r in zip(mats, R):
        want = want + r * (x["D0"] - math.sqrt(max(x["ip_A"] * x["ip_B"], 0.0)) * x["wn"])
    assert COMP.composite_R(mats, R, 1.0)["D"] == want


@pytest.mark.parametrize("D0", [0.5, 1.0, float("nan")])
def test_no_signal_gives_m_none(D0):
    est = COMP.composite_R([mat(1.0, D0, 1.0, 1.0, 1.0)], [1.0], kappa_w=2.0)  # D = D0 - 1
    assert est["m"] is None and est["note"].startswith(f"{COMP.SIGNAL_NOTE}: D = ") and est["n"] == 2.0


def test_invalid_matrix_and_length():
    est = COMP.composite_R([mat(1.0, 3.0, 0.0, 0.0, 1.0), mat(1.0, 3.0, 0.0, 0.0, 1.0, invalid=True)], [1.0, 1.0], 1.0)
    assert est["invalid"] is True and est["m"] == 36.0
    with pytest.raises(ValueError, match="2 matrices, 1 radii"):
        COMP.composite_R([mat(1, 1, 1, 1, 1)] * 2, [1.0], 1.0)


def names37():
    return [f"blocks.{b}.{k}.weight" for b in range(12) for k in ("attn.q", "attn.k", "attn.v", "attn.proj", "mlp.fc",
                                                                   "mlp.proj")]


def radii37(q=0.7):
    return [q * COMP.RATIOS[COMP.kind_of(n)[1]] for n in names37()]


def test_radius_check_passes_37s_init_ratios_within_one_percent():
    names, R = names37(), radii37()
    assert COMP.radius_check(names, R) == (True, 0)
    R[3] *= 1.0099  # blocks.0.attn.proj inside 1%
    assert COMP.radius_check(names, R) == (True, 0)
    R[3] = 0.7 * 1.25 * 1.0101
    assert COMP.radius_check(names, R) == (False, 1)


def test_radius_check_fails_with_names_swapped():
    names, R = names37(), radii37()
    names[0], names[4] = names[4], names[0]  # blocks.0 attn.q <-> mlp.fc
    ok, off = COMP.radius_check(names, R)
    assert not ok and off == 5  # every other matrix of block 0 against the wrong attn.q
    names = names37()
    names[7], names[13] = names[13], names[7]  # the attn.k of blocks 1 and 2 (same ratio): not caught by radii
    assert COMP.radius_check(names, R) == (True, 0)


def test_radius_check_counts_odd_names_and_lengths():
    names, R = names37(), radii37()
    assert COMP.radius_check(names[:-1], R) == (False, 72)
    names[5] = "blocks.0.mlp.proj.bias"
    assert COMP.radius_check(names, R) == (False, 1)
    names = names37()
    names[1] = names[2]  # attn.v twice in block 0
    assert COMP.radius_check(names, R)[0] is False


def test_alg1_terms_R_uses_the_rows_kappa_and_step_0_radii():
    row = dict(matrices=[mat(2.0, 5.0, 3.0, 12.0, 0.5)], kappa=dict(kappa_w=0.25, kappa_stationary=0.1),
               alg1_terms=dict(s1_d0=dict(n=11.0, m=7.0, note=None), muonh_up=dict(n=1.0, m=2.0, note=None)))
    assert COMP.alg1_terms_R(row, [2.0]) == {"muonh_up": (0.25 * 16.0, 16.0, None)}  # N = 4, D = 2 (5 - 3) = 4
    assert COMP.alg1_terms_R(row, None, w_first=[1.0]) == {"muonh_up": (0.25 * 4.0, 4.0, None)}
    with pytest.raises(ValueError, match="no radius"):
        COMP.alg1_terms_R(row, None)


def test_s1_d0_is_the_rows_alg1_terms():
    row = dict(alg1_terms=dict(s1_d0=dict(n=11.5, m=None, note="signal <= 0: D_S1 = -1.0")))
    assert COMP.s1_d0_terms(row) == (11.5, None, "signal <= 0: D_S1 = -1.0")


def test_standard_library_only():
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_muonh_composite; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
