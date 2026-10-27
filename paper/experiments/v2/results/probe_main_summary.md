Checkpoint: loss init 2.917 → ckpt 2.248, train acc 0.325; runtime 390s; config n_batches=48, K=20, n_eta=14, device=mps

| GNS | value |
|---|---|
| l2 | 130.3 |
| l2_H | 36.2 |
| l1 | 325.1 |
| S1 | 1291.4 |
| Q1 | 2870.1 |
| S1_muonh | 2176.3 |
| S1 with block scales c_l = sqrt(max(1,m/n)) (W1: 2, W2: 1, W3: 1) | 1380.0 |

Bound-based B90 for Muon with the c_l-weighted composite: 33039.8 (vs 30918.6 with c_l = 1).

κ (finite-history, K=20): EMA β=.9 0.0672; Nesterov β=.95 0.0630 (stationary 0.0304); EMA β1=.9 0.0672

Regime split (|μ_i| / (σ_i/√B) > 3): raw_B64: 0.0% coords, 0.0% of ℓ1 mass; raw_B4096: 44.8% coords, 79.5% of ℓ1 mass; rotated_B64: 0.0% coords, 0.0% of ℓ1 mass; rotated_B4096: 1.4% coords, 30.3% of ℓ1 mass

Hessian: gᵀHg=1.161, sᵀHs=3.093e+04, pᵀHp=9.425, qᵀHq=587.3, tr(HΣ)≈42.02±2.2

| optimizer | Δ*(∞) | B90 measured (held-out η) | 95% CI | bound-based B90 (matching GNS, κ-scaled; SGD: exact law with HVP H) | bound, Gaussian factor (SGD: exact law, H=I) | exact Gaussian erf B90 (SOAP: rotated-Signum heuristic, denominator ignored) | erf, stateless (κ=1) | measured/erf | measured/bound |
|---|---|---|---|---|---|---|---|---|---|
| sgd | 0.1334 | 507.3 (interp) | 444.0–653.8 | 325.6 | 1172.3 | — | — | — | 1.558 |
| sign | 0.1881 | 468.7 (interp) | 367.0–605.8 | 123461.1 | 78597.8 | 1968.9 | — | 0.24 | 0.004 |
| signum | 0.1881 | 28.1 (interp) | 22.3–40.8 | 8296.6 | 5281.8 | 132.3 | — | 0.21 | 0.003 |
| muon0 | 0.3364 | 2472.0 (interp) | 2193.6–2768.5 | 490394.8 | — | — | — | — | 0.005 |
| muon | 0.3364 | 127.2 (interp) | 114.0–152.5 | 30918.6 | — | — | — | — | 0.004 |
| muonh | 0.3644 | 121.2 (interp) | 108.3–147.6 | 52105.0 | — | — | — | — | 0.002 |
| soap_fixedQ | 0.4069 | 368.9 (interp) | 348.4–391.9 | 73240.3 | 46626.2 | 1360.7 | 20248.4 | 0.27 | 0.005 |
| soap_learnedQ | 0.4069 | none (non-monotone; plateau ≈0.75, 0.760 at B=16384) | — | 73240.3 | 46626.2 | 1360.7 | 20248.4 | — | — |

Notes: the SOAP 'erf' entries treat SOAP as rotated Signum (κ_{β1} applied to the rotated per-coordinate variance; the second-moment denominator is ignored) and are a heuristic, not a theorem-level prediction; the 'erf, stateless' column is the rotated-sign (κ=1) crossover for the stateless limit, which is also the reference direction. Neither the frozen-denominator law nor the joint-moment law was evaluated in the probe. For the batch-estimated-basis SOAP the measured B90 is undefined: the curve is non-monotone relative to the population-basis reference (its own B→∞ limit achieves only 0.33 of that reference).

R_eval(B) per optimizer:
| optimizer | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | 0.044 | 0.067 | 0.170 | 0.166 | 0.339 | 0.414 | 0.683 | 0.696 | 0.822 | 0.901 | 0.951 | 0.963 | 0.953 | 0.967 | 0.972 |
| sign | 0.025 | 0.097 | 0.187 | 0.204 | 0.326 | 0.457 | 0.649 | 0.711 | 0.851 | 0.907 | 0.954 | 0.957 | 0.968 | 0.966 | 0.974 |
| signum | 0.309 | 0.443 | 0.626 | 0.756 | 0.849 | 0.912 | 0.958 | 0.971 | 0.970 | 0.964 | 0.976 | 0.971 | 0.972 | 0.970 | 0.972 |
| muon0 | 0.023 | 0.044 | 0.107 | 0.110 | 0.187 | 0.259 | 0.375 | 0.452 | 0.599 | 0.717 | 0.815 | 0.882 | 0.947 | 0.959 | 0.976 |
| muon | 0.177 | 0.271 | 0.390 | 0.491 | 0.597 | 0.726 | 0.823 | 0.901 | 0.940 | 0.956 | 0.976 | 0.979 | 0.984 | 0.983 | 0.986 |
| muonh | 0.165 | 0.250 | 0.373 | 0.486 | 0.583 | 0.712 | 0.822 | 0.907 | 0.941 | 0.961 | 0.981 | 0.986 | 0.992 | 0.991 | 0.994 |
| soap_fixedQ | 0.101 | 0.167 | 0.299 | 0.410 | 0.541 | 0.649 | 0.726 | 0.841 | 0.870 | 0.927 | 0.982 | 0.997 | 0.999 | 1.009 | 1.015 |
| soap_learnedQ | 0.115 | 0.192 | 0.298 | 0.398 | 0.513 | 0.626 | 0.732 | 0.804 | 0.825 | 0.793 | 0.775 | 0.731 | 0.750 | 0.749 | 0.760 |
