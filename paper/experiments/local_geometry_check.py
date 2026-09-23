"""Reproducible CPU checks for the revised CBS research direction.

These are idealized quadratic experiments, not Muon/SOAP training results.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 experiments/local_geometry_check.py
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def polar(x):
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    return u @ vh


def improvement_ratio(g, updates, noiseless_update):
    """max_eta E[eta <G,U> - eta^2 ||U||^2/2] / D_infty."""
    mean = updates.mean(axis=0)
    alignment = np.sum(g * mean)
    energy = np.square(updates).sum(axis=(-1, -2)).mean()
    ref_alignment = np.sum(g * noiseless_update)
    ref_energy = np.square(noiseless_update).sum()
    return float(max(alignment, 0.0) ** 2 / energy /
                 (ref_alignment ** 2 / ref_energy))


def reversal(seed, samples, batches):
    rng = np.random.default_rng(seed)
    # Common random numbers across batch sizes and the two geometries.
    averaged_noise = np.cumsum(rng.uniform(-0.8, 0.8, (samples, max(batches))), axis=1)
    symmetric = np.array([[0.0, 1.0], [1.0, 0.0]])
    skew = np.array([[0.0, -1.0], [1.0, 0.0]])
    records = []
    for case, theta, mode in [('symmetric', 0.1, symmetric), ('skew', np.pi / 4, skew)]:
        g = rotation(theta)
        for batch in batches:
            x = averaged_noise[:, batch - 1] / batch
            noisy = g + x[:, None, None] * (g @ mode)
            for method, transform in [('sign', np.sign), ('spectral', polar)]:
                updates = transform(noisy)
                ratio = improvement_ratio(g, updates, transform(g))
                records.append(dict(seed=seed, case=case, method=method, batch=batch, ratio=ratio))
    return records


def spectral_coefficient(seed, samples):
    rng = np.random.default_rng(seed)
    singular = np.array([4.0, 1.0, 0.5])
    g = np.diag(singular)
    variance = 64.0 * np.square(singular).sum() / 2.0
    noise = rng.normal(0.0, np.sqrt(variance), samples)
    rows = []
    for pair_name, i, j in [('weak_pair', 1, 2), ('strong_pair', 0, 1)]:
        pair_sum = singular[i] + singular[j]
        untouched_sum = singular.sum() - pair_sum
        c_full = 4 * variance / (pair_sum * singular.sum())
        c_variance = 8 * variance / (3 * pair_sum ** 2)
        for batch in [4096, 16384, 65536, 262144]:
            # Direct SVD check; independent quadrature does not use this code path.
            noisy = np.broadcast_to(g, (samples, 3, 3)).copy()
            noisy[:, i, j] += noise / np.sqrt(batch)
            noisy[:, j, i] -= noise / np.sqrt(batch)
            ratio = improvement_ratio(g, polar(noisy), np.eye(3))
            def integrand(z):
                cosine = pair_sum / np.sqrt(pair_sum ** 2 + 4 * variance * z * z / batch)
                return cosine * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
            mean_cosine = quad(integrand, -12, 12, epsabs=1e-12)[0]
            exact_ratio = ((untouched_sum + pair_sum * mean_cosine) / singular.sum()) ** 2
            rows.append(dict(seed=seed, pair=pair_name, batch=batch, ratio=ratio,
                             quadrature_ratio=exact_ratio, scaled_deficit=batch * (1 - ratio),
                             quadrature_scaled_deficit=batch * (1 - exact_ratio),
                             coefficient_full=c_full, coefficient_variance_only=c_variance))
    return rows


def fixed_preconditioner_control():
    # Same gradient, Hessian, covariance trace, and raw GNS in both cases.
    g = np.array([1.0, 1.0])
    p = np.diag([4.0, 1.0])
    records = []
    for name, diagonal in [('noise_on_amplified_axis', [4.0, 0.04]),
                           ('noise_on_suppressed_axis', [0.04, 4.0])]:
        covariance = np.diag(diagonal)
        raw = np.trace(covariance) / np.dot(g, g)
        transformed = np.trace(p @ covariance @ p.T) / np.dot(p @ g, p @ g)
        records.append(dict(case=name, raw_gns=float(raw), transformed_gns=float(transformed),
                            continuous_b90_sgd=float(9 * raw),
                            continuous_b90_preconditioned=float(9 * transformed),
                            b90_ratio=float(transformed / raw)))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=65536)
    parser.add_argument('--output', type=Path, default=Path('experiments/results/local_geometry.json'))
    args = parser.parse_args()
    start = time.time()
    seeds = [17, 29, 43, 71]
    batches = list(range(1, 17)) + [24, 32]
    rows = []
    coefficient_rows = []
    for seed in seeds:
        rows.extend(reversal(seed, args.samples, batches))
        coefficient_rows.extend(spectral_coefficient(seed, args.samples))
        print(f'completed seed {seed}', flush=True)
    summary = []
    for case in ['symmetric', 'skew']:
        for method in ['sign', 'spectral']:
            for batch in batches:
                values = [r['ratio'] for r in rows if r['case'] == case and
                          r['method'] == method and r['batch'] == batch]
                summary.append(dict(case=case, method=method, batch=batch,
                                    ratio_mean=float(np.mean(values)),
                                    ratio_seed_sd=float(np.std(values, ddof=1))))
    a, theta = 0.8, 0.1
    expected_sign_a = ((np.cos(theta) + np.sin(theta) * np.tan(theta) / a) /
                       (np.cos(theta) + np.sin(theta))) ** 2
    expected_spec_b = (np.arcsinh(a) / a) ** 2
    # Checks distinguish actual SVD/update measurements from theoretical predictions.
    for case, method, exact in [('symmetric', 'sign', expected_sign_a),
                                ('symmetric', 'spectral', 1.0),
                                ('skew', 'sign', 1.0), ('skew', 'spectral', expected_spec_b)]:
        measured = next(r['ratio_mean'] for r in summary if r['case'] == case and
                        r['method'] == method and r['batch'] == 1)
        if abs(measured - exact) > 0.005:
            raise AssertionError((case, method, measured, exact))
    if max(abs(r['ratio'] - r['quadrature_ratio']) for r in coefficient_rows) > 0.003:
        raise AssertionError('SVD Monte Carlo disagrees with independent quadrature')
    output = dict(scope='Idealized local quadratic controls; no neural-network training.',
                  seeds=seeds, samples_per_seed=args.samples,
                  python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=time.time() - start,
                  exact_b1=dict(symmetric_sign=expected_sign_a, symmetric_spectral=1.0,
                                skew_sign=1.0, skew_spectral=expected_spec_b),
                  reversal=rows, reversal_summary=summary,
                  spectral_coefficient=coefficient_rows,
                  fixed_preconditioner=fixed_preconditioner_control())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'elapsed_seconds': output['elapsed_seconds'],
                      'exact_b1': output['exact_b1'], 'controls': output['fixed_preconditioner']}, indent=2))


if __name__ == '__main__':
    main()
