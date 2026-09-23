"""Finite-step Hyperball checks on an exactly scale-invariant sphere loss.

SOAP uses its current-m/current-v update with a fixed identity basis and a
specified population calibration state. This is a restricted SOAP branch,
not the full learned-basis optimizer. All cases are retained in the output.
"""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom


def polar(matrices):
    u, _, vh = np.linalg.svd(matrices.reshape(-1, 2, 2), full_matrices=False)
    return (u @ vh).reshape(-1, 4)


def loss_evaluator(target, updates, normalize=False, weights=None):
    # w=e_0, radius=1; loss=-<target,w>/||w|| is exactly scale invariant.
    norm2 = np.square(updates).sum(axis=1)
    radial = updates[:, 0]
    alignment = np.sum(updates * target[None, :], axis=1)
    if not np.all(np.isfinite(updates)):
        raise ValueError('nonfinite update')
    if normalize:
        norms = np.sqrt(norm2)
        if np.any(norms == 0):
            raise ValueError('undefined zero update normalization')
        radial = radial / norms
        alignment = alignment / norms
        norm2 = np.ones_like(norm2)
    initial = target[0]
    if weights is None:
        weights = np.full(len(updates), 1 / len(updates))
    weights = np.asarray(weights)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('invalid probability weights')

    def value(log_eta):
        eta = np.exp(log_eta)
        squared_radius = 1 - 2 * eta * radial + eta * eta * norm2
        return float(np.sum(weights * (initial - eta * alignment) /
                            np.sqrt(np.maximum(squared_radius, 1e-30))) - initial)

    return value


def progress(target, updates, normalize=False, weights=None):
    value = loss_evaluator(target, updates, normalize, weights)

    grid = np.linspace(-14, 12, 45)
    values = np.array([value(x) for x in grid])
    best = int(values.argmax())
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    fit = minimize_scalar(lambda x: -value(x), bounds=(lo, hi), method='bounded',
                          options={'xatol': 1e-8})
    use_fit = -float(fit.fun) >= float(values[best])
    improvement = max(0.0, -float(fit.fun), float(values[best]))
    return improvement, float(np.exp(fit.x if use_fit else grid[best])), best in (0, len(grid) - 1)


def soap_update(gradients, mean, second, beta1, beta2=0.999, epsilon=1e-8):
    m = beta1 * mean + (1 - beta1) * gradients
    v = beta2 * second + (1 - beta2) * np.square(gradients)
    return m / (np.sqrt(v) + epsilon)


def scenario(name, samples, batches, seed):
    rng = np.random.default_rng(seed)
    theta = 0.3
    if name == 'amplitude':
        direction = np.array([0.0, 1.0, 1.0, 1.0]) / np.sqrt(3)
        mean = np.sin(theta) * direction
        second = 28.0 * np.square(mean)  # E[(1+Unif[-9,9])^2]
        running = np.zeros(samples)
        gradients = {}
        previous = 0
        for batch in batches:
            # True iid averages; bounded allocations even at B=1024.
            remaining = batch - previous
            while remaining:
                chunk = min(remaining, 64)
                running += rng.uniform(-9, 9, (samples, chunk)).sum(axis=1)
                remaining -= chunk
            gradients[batch] = (1 + running[:, None] / batch) * mean
            previous = batch
    elif name in ['confidence', 'confidence_zero_m']:
        probability = 0.1
        good = np.array([0.0, 100.0, 1.0, 0.1])
        ordinary = np.array([0.0, 0.1, 1.0, 0.1])
        mean_raw = probability * good + (1 - probability) * ordinary
        scale = np.sin(theta) / np.linalg.norm(mean_raw)
        good, ordinary = good * scale, ordinary * scale
        mean = probability * good + (1 - probability) * ordinary
        second = probability * good ** 2 + (1 - probability) * ordinary ** 2
        gradients = {}
        for batch in batches:
            fraction = rng.binomial(batch, probability, samples)[:, None] / batch
            gradients[batch] = fraction * good + (1 - fraction) * ordinary
    else:
        raise ValueError(name)
    target = np.zeros(4)
    target[0] = np.cos(theta)
    target[1:] = -mean[1:]  # grad L at e_0 is precisely mean.
    assert np.isclose(np.linalg.norm(target), 1)
    return mean, second, target, gradients


def main():
    start = time.time()
    samples = 8192
    seeds = [19, 41, 67]
    batches = [1, 2, 4, 8, 16, 32, 64, 256, 1024]
    rows, states = [], []
    for case in ['amplitude', 'confidence', 'confidence_zero_m']:
        for beta1 in [0.0, 0.9]:
            for seed in seeds:
                mean, second, target, gradients = scenario(case, samples, batches, seed)
                incoming_m = np.zeros_like(mean) if case == 'confidence_zero_m' else mean
                states.append(dict(case=case, beta1=beta1, seed=seed, mean=mean.tolist(),
                                   incoming_m=incoming_m.tolist(), incoming_v=second.tolist(),
                                   target=target.tolist(), beta2=0.999, epsilon=1e-8))
                def maps(x):
                    momentum = beta1 * incoming_m + (1 - beta1) * x
                    return dict(soap=soap_update(x, incoming_m, second, beta1),
                                sign=np.sign(x), spectral=polar(x),
                                signum=np.sign(momentum), momentum_spectral=polar(momentum))
                reference = maps(mean[None, :])
                anchors = {name: progress(target, update)[0] for name, update in reference.items()}
                for batch in batches:
                    outputs = maps(gradients[batch])
                    for method, update in outputs.items():
                        for wrap in [False, True]:
                            d, eta, boundary = progress(target, update, normalize=wrap)
                            # Deterministic normalization is a scalar LR change;
                            # sphere retraction is loss neutral for this objective.
                            anchor_h = progress(target, reference[method], normalize=wrap)[0]
                            if abs(anchor_h - anchors[method]) > 1e-9:
                                raise AssertionError('noiseless base/wrapper anchors disagree')
                            rows.append(dict(case=case, beta1=beta1, seed=seed, batch=batch,
                                             method=method + ('_h' if wrap else ''),
                                             improvement=d, anchor=anchors[method],
                                             ratio=d / anchors[method], eta=eta,
                                             optimizer_grid_boundary=boundary))
                print(f'completed {case} beta1={beta1} seed={seed}', flush=True)
    summary = []
    for case in ['amplitude', 'confidence', 'confidence_zero_m']:
        for beta1 in [0.0, 0.9]:
            for method in sorted({r['method'] for r in rows}):
                curve = []
                for batch in batches:
                    cells = [r for r in rows if r['case'] == case and r['beta1'] == beta1
                             and r['method'] == method and r['batch'] == batch]
                    curve.append(dict(batch=batch, ratio=float(np.mean([r['ratio'] for r in cells])),
                                      seed_sd=float(np.std([r['ratio'] for r in cells], ddof=1)),
                                      improvement=float(np.mean([r['improvement'] for r in cells]))))
                anchor = next(r['anchor'] for r in rows if r['case'] == case and r['beta1'] == beta1
                              and r['method'] == method)
                summary.append(dict(case=case, beta1=beta1, method=method, anchor=anchor,
                                    first_sampled_b90=next((c['batch'] for c in curve if c['ratio'] >= .9), None),
                                    curve=curve))
    # Constant-norm sign and polar controls: equal full finite-step loss curves.
    null_errors = []
    for row in rows:
        if row['method'] in ['sign', 'spectral', 'signum', 'momentum_spectral']:
            partner = next(r for r in rows if all(r[k] == row[k] for k in ['case', 'beta1', 'seed', 'batch'])
                           and r['method'] == row['method'] + '_h')
            null_errors.append(abs(row['improvement'] - partner['improvement']))
    if max(null_errors) > 1e-8:
        raise AssertionError(('constant norm null failed', max(null_errors)))
    # Exact finite-support expectations remove LR selection and threshold MC
    # uncertainty in the confidence examples. Optimization in eta is numerical.
    oracle = []
    for case in ['confidence', 'confidence_zero_m']:
        mean, second, target, _ = scenario(case, 1, [1], 0)
        scale = np.sin(0.3) / np.linalg.norm([10.09, 1, .1])
        good = scale * np.array([0., 100., 1., .1])
        ordinary = scale * np.array([0., .1, 1., .1])
        incoming_m = np.zeros_like(mean) if case == 'confidence_zero_m' else mean
        for beta1 in [0., .9]:
            reference = soap_update(mean[None, :], incoming_m, second, beta1)
            anchor = progress(target, reference)[0]
            for batch in sorted(set(batches + list(range(1, 33)))):
                fractions = np.arange(batch + 1)[:, None] / batch
                x = fractions * good + (1 - fractions) * ordinary
                probabilities = binom.pmf(np.arange(batch + 1), batch, .1)
                updates = soap_update(x, incoming_m, second, beta1)
                for wrap in [False, True]:
                    d, eta, boundary = progress(target, updates, wrap, probabilities)
                    oracle.append(dict(case=case, beta1=beta1, batch=batch,
                                       method='soap_h' if wrap else 'soap',
                                       ratio=d / anchor, improvement=d, anchor=anchor,
                                       eta=eta, optimizer_grid_boundary=boundary))
    # A common LR is selected from independent training draws, then evaluated
    # on three held-out seeds. No per-history or per-test-seed LR selection.
    validation = []
    validation_batches = [1, 2, 4, 8, 16]
    mean, second, target, training = scenario('amplitude', 65536, validation_batches, 7919)
    anchor = progress(target, soap_update(mean[None, :], mean, second, .9))[0]
    heldout = {seed: scenario('amplitude', 32768, validation_batches, seed)[3]
               for seed in [101, 211, 307]}
    for batch in validation_batches:
        train_updates = soap_update(training[batch], mean, second, .9)
        for wrap in [False, True]:
            _, eta, boundary = progress(target, train_updates, wrap)
            test_ratios = []
            for seed, values in heldout.items():
                update = soap_update(values[batch], mean, second, .9)
                d = loss_evaluator(target, update, wrap)(np.log(eta))
                test_ratios.append(d / anchor)
            validation.append(dict(case='amplitude', beta1=.9, batch=batch,
                                   method='soap_h' if wrap else 'soap', eta=eta,
                                   test_seeds=list(heldout), ratios=test_ratios,
                                   ratio=float(np.mean(test_ratios)),
                                   seed_sd=float(np.std(test_ratios, ddof=1)),
                                   train_samples=65536, test_samples_per_seed=32768,
                                   optimizer_grid_boundary=boundary))
    result = dict(scope='True finite-step scale-invariant loss; fixed-basis finite-state SOAP branch. '
                        'Not a full learned-basis SOAP or a training-trajectory experiment.',
                  seeds=seeds, samples=samples, batches=batches, elapsed_seconds=time.time() - start,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=platform.python_version(), numpy=np.__version__,
                  maximum_null_improvement_error=max(null_errors), states=states,
                  rows=rows, summary=summary, confidence_oracle=oracle,
                  amplitude_heldout=validation)
    path = Path('experiments/results/hyperball_state_probe.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'path': str(path), 'elapsed_seconds': result['elapsed_seconds'],
                      'maximum_null_error': max(null_errors),
                      'soap_results': [{k: s[k] for k in ['case', 'beta1', 'method', 'anchor', 'first_sampled_b90']}
                                       for s in summary if s['method'] in ['soap', 'soap_h']]}, indent=2))


if __name__ == '__main__':
    main()
