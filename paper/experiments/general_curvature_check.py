"""Finite-support check of joint moment histories under non-diagonal curvature.

This is a fixed-basis moment-recurrence calculation, not learned-basis SOAP
training. Every possible history of K=3 binomial batch means is included.
There is no Monte Carlo sampling and no fitted coefficient.
"""

import hashlib
import json
import math
import platform
import time
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

import numpy as np


MEAN = (1.0, 0.4)
NOISE = (0.3, 0.2)
BETAS = (0.9, 0.98)
HISTORY = 3
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)


def history_weights(beta, length=HISTORY, dtype=np.float64):
    beta = dtype(str(beta))
    powers = np.arange(length)
    return (1 - beta) * beta ** powers / (1 - beta ** length)


def coefficients(curvature):
    mu = np.array(MEAN)
    noise = np.array(NOISE)
    first = history_weights(BETAS[0])
    second = history_weights(BETAS[1])
    kappa1 = float(np.sum(first ** 2))
    kappa2 = float(np.sum(second ** 2))
    kappa12 = float(np.sum(first * second))
    variance_factor = kappa1 + kappa2 - 2 * kappa12
    mean_factor = -1 + 3 * kappa2 - 2 * kappa12
    signal = np.sign(mu)
    relative_noise = noise / np.abs(mu)
    r = relative_noise ** 2
    energy = float(signal @ curvature @ signal)
    alignment = float(mu @ signal)
    normalized_covariance = np.outer(relative_noise, relative_noise)
    variance_term = variance_factor * float(
        np.trace(curvature @ normalized_covariance)) / energy
    bias_term = mean_factor * (float(signal @ curvature @ (signal * r)) /
                               energy - float(np.abs(mu) @ r) / alignment)
    return {
        "kappa1_K": kappa1, "kappa2_K": kappa2,
        "kappa12_K": kappa12, "C_K": variance_factor,
        "M_K": mean_factor, "variance_term": variance_term,
        "mean_shift_term": bias_term, "c_K": variance_term + bias_term,
        "D_infinity": alignment ** 2 / (2 * energy),
        "curvature_eigenvalues": np.linalg.eigvalsh(curvature).tolist(),
    }


def integrate_updates(batch, dtype):
    """Sum the full Cartesian support in bounded-memory, row-sized chunks."""
    mu = np.array([str(x) for x in MEAN], dtype=dtype)
    noise = np.array([str(x) for x in NOISE], dtype=dtype)
    first = history_weights(BETAS[0], dtype=dtype)
    second = history_weights(BETAS[1], dtype=dtype)
    # Integer binomial coefficients avoid an approximate Gaussian noise law.
    probabilities = np.array([str(math.comb(batch, k))
                              for k in range(batch + 1)], dtype=dtype)
    probabilities /= dtype(2) ** batch
    batch_noise = 2 * np.arange(batch + 1, dtype=dtype) / batch - 1
    gradients = mu[None, :] + batch_noise[:, None] * noise[None, :]
    squares = gradients ** 2
    pair_weights = probabilities[:, None] * probabilities[None, :]
    mean_update = np.zeros(2, dtype=dtype)
    second_update = np.zeros((2, 2), dtype=dtype)
    total_mass = dtype(0)
    for index, probability in enumerate(probabilities):
        m = (first[0] * gradients[index] +
             first[1] * gradients[:, None, :] +
             first[2] * gradients[None, :, :])
        v = (second[0] * squares[index] +
             second[1] * squares[:, None, :] +
             second[2] * squares[None, :, :])
        updates = m / np.sqrt(v)
        weights = probability * pair_weights
        total_mass += np.sum(weights, dtype=dtype)
        for i in range(2):
            mean_update[i] += np.sum(weights * updates[:, :, i], dtype=dtype)
            for j in range(2):
                second_update[i, j] += np.sum(
                    weights * updates[:, :, i] * updates[:, :, j], dtype=dtype)
    # Do not renormalize: normalization error remains observable in the audit.
    return {
        "mean_update": mean_update,
        "second_update": second_update,
        "total_mass": total_mass,
        "batch_noise_mean": np.sum(probabilities * batch_noise, dtype=dtype),
        "batch_noise_variance": np.sum(probabilities * batch_noise ** 2,
                                       dtype=dtype),
    }


def progress(moments, curvature, dtype):
    mu = np.array([str(x) for x in MEAN], dtype=dtype)
    h = np.array(curvature, dtype=dtype)
    alignment = np.sum(mu * moments["mean_update"], dtype=dtype)
    energy = np.sum(h * moments["second_update"], dtype=dtype)
    reference = np.sum(np.abs(mu), dtype=dtype) ** 2 / (
        2 * np.sum(h, dtype=dtype))
    improvement = alignment ** 2 / (2 * energy)
    return improvement, improvement / reference


def decimal_reference(batch, cases):
    """Independent high-precision scalar summation for selected full supports."""
    with localcontext() as context:
        context.prec = 60
        d = Decimal
        mu = [d(str(x)) for x in MEAN]
        noise = [d(str(x)) for x in NOISE]
        weights = []
        for beta in BETAS:
            beta = d(str(beta))
            weights.append([(1-beta) * beta ** k / (1-beta ** HISTORY)
                            for k in range(HISTORY)])
        probabilities = [d(math.comb(batch, k)) / d(2) ** batch
                         for k in range(batch + 1)]
        gradients = [[mu[i] + (d(2*k)/batch-1)*noise[i] for i in range(2)]
                     for k in range(batch + 1)]
        means = [d(0), d(0)]
        outer = [[d(0), d(0)], [d(0), d(0)]]
        for indices in product(range(batch + 1), repeat=HISTORY):
            probability = math.prod(probabilities[k] for k in indices)
            update = []
            for i in range(2):
                m = sum(weights[0][t] * gradients[k][i]
                        for t, k in enumerate(indices))
                v = sum(weights[1][t] * gradients[k][i] ** 2
                        for t, k in enumerate(indices))
                update.append(m / v.sqrt())
            for i in range(2):
                means[i] += probability * update[i]
                for j in range(2):
                    outer[i][j] += probability * update[i] * update[j]
        results = {}
        for name, curvature in cases.items():
            h = [[d(str(value)) for value in row] for row in curvature]
            alignment = sum(mu[i]*means[i] for i in range(2))
            energy = sum(h[i][j]*outer[i][j]
                         for i in range(2) for j in range(2))
            reference = sum(mu) ** 2 / (2 * sum(sum(row) for row in h))
            value = alignment ** 2 / (2 * energy)
            results[name] = {"D": str(value), "R": str(value/reference)}
        return results


def main():
    started = time.perf_counter()
    cases = {
        "positive_cross_curvature": np.array([[2.0, 0.7], [0.7, 1.0]]),
        "negative_cross_curvature": np.array([[2.0, -0.7], [-0.7, 1.0]]),
    }
    predictions = {name: coefficients(h) for name, h in cases.items()}
    rows = []
    audit = []
    for batch in BATCHES:
        double = integrate_updates(batch, np.float64)
        extended = integrate_updates(batch, np.longdouble)
        audit.append({
            "batch": batch, "support_size": (batch + 1) ** HISTORY,
            "mass_error_float64": abs(float(double["total_mass"]) - 1),
            "mass_error_longdouble": float(abs(extended["total_mass"] - 1)),
            "noise_mean_float64": float(double["batch_noise_mean"]),
            "noise_variance_error_float64": abs(
                float(double["batch_noise_variance"]) - 1 / batch),
            "mean_update_dtype_discrepancy": float(np.max(np.abs(
                double["mean_update"] - extended["mean_update"]))),
            "second_update_dtype_discrepancy": float(np.max(np.abs(
                double["second_update"] - extended["second_update"]))),
        })
        for name, curvature in cases.items():
            value, ratio = progress(extended, curvature, np.longdouble)
            value_double, ratio_double = progress(double, curvature, np.float64)
            row = {
                "case": name, "batch": batch,
                "D": float(value), "D_infinity": predictions[name]["D_infinity"],
                "R": float(ratio), "B_times_one_minus_R": float(batch * (1-ratio)),
                "predicted_c_K": predictions[name]["c_K"],
                "first_order_R": 1 - predictions[name]["c_K"] / batch,
                "D_dtype_discrepancy": float(abs(value - value_double)),
                "R_dtype_discrepancy": float(abs(ratio - ratio_double)),
                "mean_update": [float(x) for x in extended["mean_update"]],
                "second_update": [[float(x) for x in a]
                                  for a in extended["second_update"]],
            }
            assert all(math.isfinite(row[k]) for k in
                       ("D", "D_infinity", "R", "B_times_one_minus_R"))
            rows.append(row)
    max_difference = max(row["R_dtype_discrepancy"] for row in rows)
    assert max_difference < 1e-12, max_difference
    assert all(row["mass_error_float64"] < 1e-12 for row in audit)
    assert predictions["positive_cross_curvature"]["c_K"] < 0
    assert predictions["negative_cross_curvature"]["c_K"] > 0
    decimal_audit = []
    for batch in (1, 4, 16):
        reference = decimal_reference(batch, cases)
        for name in cases:
            row = next(row for row in rows if row["batch"] == batch and
                       row["case"] == name)
            discrepancy = abs(Decimal.from_float(row["R"]) -
                              Decimal(reference[name]["R"]))
            assert discrepancy < Decimal("1e-12"), discrepancy
            decimal_audit.append({
                "batch": batch, "case": name,
                "decimal_precision": 60, "R_decimal": reference[name]["R"],
                "absolute_R_discrepancy": str(discrepancy),
            })
    for name in cases:
        last = next(row for row in rows if row["case"] == name and
                    row["batch"] == BATCHES[-1])
        assert abs(last["B_times_one_minus_R"] - last["predicted_c_K"]) < 0.0001
    result = {
        "purpose": "fixed-basis finite-history general-curvature check",
        "mean": MEAN, "sample_noise_vector": NOISE,
        "noise_law": "independent Rademacher per sample and history step",
        "covariance": np.outer(NOISE, NOISE).tolist(),
        "beta1": BETAS[0], "beta2": BETAS[1], "history_updates": HISTORY,
        "initial_moments": "zero, with normalized finite-history EMA weights",
        "epsilon": 0, "basis": "fixed identity",
        "batch_sizes": BATCHES, "seed": None,
        "expectation_method": "full finite binomial support; no support truncation",
        "uncertainty": {
            "monte_carlo_error": 0,
            "quadrature_or_support_truncation_error": 0,
            "max_observed_R_dtype_discrepancy": max_difference,
            "arithmetic_error_note": "dtype agreement is an observed check, not a rigorous error bound",
            "float64_mantissa_bits": np.finfo(np.float64).nmant,
            "longdouble_mantissa_bits": np.finfo(np.longdouble).nmant,
            "longdouble_is_wider": bool(np.finfo(np.longdouble).nmant >
                                         np.finfo(np.float64).nmant),
            "independent_arithmetic_check": "60-digit Decimal scalar sum at B=1,4,16",
        },
        "predictions": predictions, "rows": rows, "numerical_audit": audit,
        "decimal_audit": decimal_audit,
        "elapsed_cpu_wall_seconds": time.perf_counter() - started,
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "platform": platform.platform()},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = Path(__file__).resolve().parent / "results" / "general_curvature.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(path), "predictions": predictions,
                      "max_dtype_R_difference": max_difference,
                      "elapsed_seconds": result["elapsed_cpu_wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
