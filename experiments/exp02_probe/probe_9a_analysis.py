"""exp02 probe 9A analysis on the Mac (spec 9-1 sec. 2 and 4.6): D_act, D^M_act, D_q, D-infinity, R(B), local B90,
outcome classes, standard errors, the agreement range of the quadratic model, the variance components and times of
sec. 6, figures.

  python probe_9a_analysis.py <copy> [<copy> ...] --out <json> [--figures <dir>] [--delta D --s-max S]

A copy is a directory laid out as probe_9a_runs.py files lists it (rows/, ledger/, process1.json, process2.json, the
process logs, t2/, slurm/). Each checkpoint is judged on its own (spec 9-1 sec. 5 and 14 S3 B): it is read if its rows
end with a complete checkpoint row and none of its checks failed (V1, V2, GPU T2, V7, V8 in the lines of its section of
a process log, and in deterministic mode V3 bitwise and V4 = 0); the others are listed in not_read with every reason,
also when the cap stopped a later checkpoint only. A 'torch._dynamo hit config' line in a GPU T2 log goes against every
deterministic checkpoint; one in the job log that no process or GPU T2 log holds goes against every checkpoint (the
sbatch's own closing line "V8: <n> 'torch._dynamo hit config' line(s) ..." is not a hit). A checkpoint that a process
summary names (checkpoints, not_run) without a rows file is in not_read too ("no rows file", "never started"), and a
missing process1.json or process2.json is reported under missing_processes; neither keeps the other checkpoints from
being read (spec 9-1 sec. 15 S-a). A non-finite probe (V5) flags its B, whose D is then not computed; a non-finite
reference batch stops the curves of that checkpoint, with the reason; clipping (V6) and the c below twice the noise
floor (V4) are flagged. e_B and D_q of one B come from one curvature kind: with mixed kinds they are given per kind
(by_kind), and R_q needs the same single kind at B and at B_ref (sec. 15 S-b). The reference stability rule needs
delta and s_max, which the pre-registration fixes; without them it is not judged and reference_unstable is not
assigned. The output is written in every case; exit 0 if every checkpoint was read and both process summaries are
there, 3 otherwise. numpy only (matplotlib for --figures).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

B90 = 0.9
N_BOOT, BOOT_SEED = 2000, 20261022
HIT = "torch._dynamo hit config"
START = re.compile(r"^checkpoint \S+ .* u \d+: run (\S+)$")  # probe_9a.py's line at the start of a checkpoint
# probe_9a.sbatch's own closing line holds HIT too; it reports the hits, it is not one (spec 9-1 sec. 15 M1)
SBATCH_V8 = re.compile(r"V8: \d+ 'torch\._dynamo hit config' line\(s\) in the logs of this job's processes")
SE_PROBES = (64, 128)  # protocol sec. 9A: 64 independent probes per B, 128 if the paired differences are coarse


# ----------------------------------------------------------------------------- estimators (spec 9-1 sec. 2)

def choose_c(sel):
    """Index of c-hat: the argmax over C (ascending) of the mean over the selection probes, and whether it is an end
    of C (c_at_edge). sel: array (n_sel, n_c), from E_sel only."""
    means = np.asarray(sel, dtype=float).mean(axis=0)
    k = int(np.argmax(means))
    return k, k in (0, len(means) - 1)


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else math.nan)


def d_act(sel, held):
    """D_act at one B: c-hat from the selection probes, then the mean over the held-out probes of A_i(c-hat)."""
    k, edge = choose_c(sel)
    d, se = mean_se(np.asarray(held, dtype=float)[:, k])
    return dict(c_index=k, c_at_edge=edge, D=d, se=se, n_sel=len(sel), n_held=len(held))


def residual_noise(d_ref, d_half, b_ref):
    """B_n and the extrapolated D-infinity of D(B) = D_inf / (1 + B_n / B) from D(B_ref) and D(B_ref / 2), defined
    only if 1 < D(B_ref) / D(B_ref / 2) < 2 (a diagnostic, never used as D-infinity)."""
    if not (d_half > 0 and 1 < d_ref / d_half < 2):
        return None
    b_n = b_ref * (d_half - d_ref) / (d_ref - 2 * d_half)
    return dict(B_n=b_n, D_inf_extrapolated=d_ref * (1 + b_n / b_ref))


def reference_stable(d_ref, se_ref, d_half, delta, s_max):
    """|D(B_ref) - D(B_ref / 2)| <= delta D(B_ref) and SE(D(B_ref)) <= s_max D(B_ref); None if not judged."""
    if delta is None or s_max is None:
        return None
    return bool(abs(d_ref - d_half) <= delta * d_ref and se_ref <= s_max * d_ref)


def b90_bracket(grid, r):
    """[previous grid B, B] of the first grid B with R >= 0.9 (None for the lower end at the smallest B); never an
    interpolated value. None if no B reaches 0.9."""
    for k, (b, x) in enumerate(zip(grid, r)):
        if x >= B90:
            return [grid[k - 1] if k else None, b]
    return None


def outcome(grid, d, se, d_inf, se_inf, r, se_diff, stable):
    """The first class that applies (spec 9-1 sec. 2): dinf_not_positive, zero_signal, reference_unstable,
    non_monotone, all_above, all_below, crossing, above_then_below, other. se_diff[k]: the SE of R(B_k+1) - R(B_k)."""
    if not d_inf > 0:
        return "dinf_not_positive"
    if d_inf <= 2 * se_inf or all(x <= 2 * s for x, s in zip(d, se)):
        return "zero_signal"
    if stable is False:
        return "reference_unstable"
    if any(r[k + 1] < r[k] - 2 * se_diff[k] for k in range(len(r) - 1)):
        return "non_monotone"
    if not all(math.isfinite(x) for x in r) or not r:
        return "other"
    above = [x >= B90 for x in r]
    if all(above):
        return "all_above"
    if not any(above):
        return "all_below"
    if not above[0]:
        return "crossing"
    if above[0] and not all(above):
        return "above_then_below"
    return "other"


def split_product(g1u_half1, g2u_half2):
    """The unbiased estimate of (g^T E u)^2 (protocol sec. 12.1, split-sample): (mean over probe half 1 of g_G1^T u)
    x (mean over half 2 of g_G2^T u)."""
    return float(np.mean(g1u_half1) * np.mean(g2u_half2))


def plain_square(gu):
    """[mean g^T u]_+^2, recorded next to the split product."""
    return max(float(np.mean(gu)), 0.0) ** 2


def quadratic(index, g1u, g2u, uhu, eta0):
    """The quadratic-model quantities of one B from its held-out probes (index: the probe indices; even ones form half
    1, odd ones half 2). D_q is "curvature not positive" when e_B <= 0, never replaced."""
    index, g1u, g2u, uhu = map(np.asarray, (index, g1u, g2u, uhu))
    h1, h2 = index % 2 == 0, index % 2 == 1
    split = split_product(g1u[h1], g2u[h2]) if h1.any() and h2.any() else math.nan
    gu = (g1u + g2u) / 2  # g on all of G (G1 and G2 have the same size)
    e = float(np.mean(uhu))
    out = dict(split_product=split, plain_square=plain_square(gu), e=e, a=float(np.mean(gu)), eta0=eta0,
               uhu_negative=int((uhu <= 0).sum()))
    out["D_q"] = max(split, 0.0) / (2 * e) if e > 0 else "curvature not positive"
    return out


def below_floor(held, cs, floor):
    """V4: the c of C whose |mean A over the held-out probes| is below twice the evaluation noise floor."""
    return [c for k, c in enumerate(cs) if abs(float(np.mean(np.asarray(held)[:, k]))) < 2 * floor]


def predicted(q, c):
    """c eta0 a - c^2 eta0^2 e / 2."""
    return c * q["eta0"] * q["a"] - c ** 2 * q["eta0"] ** 2 * q["e"] / 2


def agreement(q, cs, held):
    """The c of C where the predicted progress lies within two standard errors of the mean A over the held-out probes."""
    out = []
    for k, c in enumerate(cs):
        m, se = mean_se(np.asarray(held)[:, k])
        if abs(predicted(q, c) - m) <= 2 * se:
            out.append(c)
    return out


def curve(grid, sel, held, ref, half, b_ref, delta=None, s_max=None, n_boot=N_BOOT, seed=BOOT_SEED):
    """D_act per grid B, D-infinity at B_ref and B_ref / 2, R(B), local B90, the outcome class, and bootstrap SEs that
    resample the selection and held-out probes of every B and the reference batches together, choosing c-hat again in
    each resample. sel[b], held[b], ref = (sel, held), half = (sel, held): arrays (n, n_c)."""
    ds = [d_act(sel[b], held[b]) for b in grid]
    d_ref, d_half = d_act(*ref), d_act(*half)
    d_inf = d_ref["D"]
    r = [x["D"] / d_inf if d_inf else math.nan for x in ds]
    rng = np.random.default_rng(seed)
    boot_r, boot_ratio = [], []
    for _ in range(n_boot):
        def pick(a):
            a = np.asarray(a, dtype=float)
            return a[rng.integers(0, len(a), len(a))]
        di = d_act(pick(ref[0]), pick(ref[1]))["D"]
        dh = d_act(pick(half[0]), pick(half[1]))["D"]
        boot_r.append([d_act(pick(sel[b]), pick(held[b]))["D"] / di if di else math.nan for b in grid])
        boot_ratio.append(di / dh if dh else math.nan)
    boot_r = np.asarray(boot_r)
    se_r = [float(np.nanstd(boot_r[:, k], ddof=1)) for k in range(len(grid))]
    se_diff = [float(np.nanstd(boot_r[:, k + 1] - boot_r[:, k], ddof=1)) for k in range(len(grid) - 1)]
    stable = reference_stable(d_inf, d_ref["se"], d_half["D"], delta, s_max)
    cls = outcome(grid, [x["D"] for x in ds], [x["se"] for x in ds], d_inf, d_ref["se"], r, se_diff, stable)
    return dict(grid=list(grid), D=ds, D_ref=d_ref, D_half=d_half, finite_reference=dict(B_ref=b_ref),
                ratio_ref_half=d_inf / d_half["D"] if d_half["D"] else math.nan,
                se_ratio_ref_half=float(np.nanstd(boot_ratio, ddof=1)), residual_noise=residual_noise(
                    d_inf, d_half["D"], b_ref) or "not defined", reference_stable=stable if stable is not None
                else "not judged (delta and s_max are fixed in the pre-registration)", R=r, se_R=se_r,
                se_R_diff=se_diff, B90_bracket=b90_bracket(grid, r), outcome=cls, n_boot=n_boot, boot_seed=seed)


# ----------------------------------------------------------------------------- input

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def deterministic_of(rows):
    """From the V1 row (probe_9a.py records the run's mode there), else from a GPU T2 row."""
    for r in rows:
        if r["role"] == "v1" and "deterministic" in r:
            return bool(r["deterministic"])
    return any(r["role"] == "t2" for r in rows)


def checkpoint_failures(rows, deterministic):
    """The failed checks of one checkpoint's rows (V1, V2, GPU T2, V7, and V3 / V4 in deterministic mode), and rows
    that stop before the checkpoint's end."""
    bad = [] if any(r["role"] == "checkpoint" for r in rows) else [
        "incomplete: no checkpoint row (the process stopped during this checkpoint)"]
    for r in rows:
        if r["role"] == "v1" and (r["differences"] or r["non_finite"]):
            bad.append(f"V1: {(r['differences'] + r['non_finite'])[:3]}")
        if r.get("v2"):
            bad.append(f"V2 at {r['role']} B {r.get('B')} i {r.get('i')}")
        if r["role"] == "t2" and not r["t2_equal"]:
            bad.append("GPU T2: the weights differ from train.py's final.pt")
        if r["role"] == "checkpoint" and r["status"] != "complete":
            bad.append(f"checkpoint {r['status']}: {r.get('failure_reason')}")
        if deterministic and r["role"] == "repeat" and not r["bitwise"]:
            bad.append(f"V3: repeat of {r['repeat_of']} not bitwise equal in deterministic mode")
    if deterministic:
        base = [r for r in rows if r["role"] == "baseline"]
        if len(base) == 2 and base[0]["L"] != base[1]["L"]:
            bad.append("V4: L_E(w) differs between its two evaluations in deterministic mode")
    spans = []
    for r in rows:
        if r["role"] in ("sel", "held", "ref_sel", "ref_held"):
            spans += [(r["role"], tuple(s)) for s in r["sample_ids"]]
            if "E" in r:
                spans.append(("E_eval" if r["E"][0] == "E_eval" else "E_sel", tuple(r["E"][1])))
        if r["role"] == "G":
            spans += [(s[0], tuple(s)) for s in r["sample_ids"]]
        if r["role"] in ("held", "ref_held") and "uHu" in r:
            spans.append(("H", tuple(r["uHu"]["H"])))
    spans = sorted(set(spans))
    for i, (ra, a) in enumerate(spans):
        for rb, b in spans[i + 1:]:
            if ra != rb and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]:
                bad.append(f"V7: {ra} {list(a)} overlaps {rb} {list(b)}")
    return bad


def hit_sections(text):
    """{run_id or None: number of hit lines}: each line counts for the checkpoint whose start line came last (None:
    before any)."""
    out, current = {}, None
    for line in text.splitlines():
        m = START.match(line.strip())
        if m:
            current = m.group(1)
        elif HIT in line:
            out[current] = out.get(current, 0) + 1
    return out


def read_copy(path):
    """({run_id: dict(rows, deterministic, failures)}, process summaries, failures that concern every checkpoint, the
    checkpoints a process summary names without rows in the copy [dict(process, run_id, path, deterministic, reason)],
    the missing process summaries). A missing summary or checkpoint is reported on its own and is no reason against
    the checkpoints whose rows are there (spec 9-1 sec. 15 S-a)."""
    path = Path(path)
    procs, missing = {}, []
    for p in ("1", "2"):
        f = path / f"process{p}.json"
        if f.is_file():
            procs[p] = json.loads(f.read_text())
        else:
            missing.append(f"process{p}.json is missing: the process did not start or did not end")
    checkpoints = {}
    for f in sorted((path / "rows").glob("*.jsonl")):
        rows = read_jsonl(f)
        det = deterministic_of(rows)
        checkpoints[f.stem] = dict(rows=rows, deterministic=det, failures=checkpoint_failures(rows, det))
    absent = []
    for p, s in procs.items():
        det = bool(s.get("deterministic", p == "2"))
        for e in s.get("checkpoints") or []:
            if e["run_id"] not in checkpoints:
                absent.append(dict(process=int(p), run_id=e["run_id"], path=e.get("path"), deterministic=det, reason=(
                    f"no rows file: process{p}.json lists it (status {e.get('status')}) but rows/{e['run_id']}.jsonl "
                    "is not in the copy")))
        for ck in s.get("not_run") or []:
            absent.append(dict(process=int(p), run_id=None, path=ck, deterministic=det, reason=(
                f"never started: in not_run of process{p}.json (the process ended {s.get('status')}: "
                f"{s.get('failure_reason')})")))
    job, attributed = [], 0
    for f in sorted(path.glob("process*.log")):
        det = f.stem == "process2"
        for rid, n in hit_sections(f.read_text(errors="replace")).items():
            attributed += n
            hit = [rid] if rid in checkpoints else [r for r, ck in checkpoints.items() if ck["deterministic"] is det]
            for r in hit:
                checkpoints[r]["failures"].append(f"V8: {n} '{HIT}' line(s) in {f.name} during this checkpoint")
    for f in sorted(path.glob("t2/t2u*.log")) + sorted(path.glob("t2u*.log")):
        n = sum(HIT in line for line in f.read_text(errors="replace").splitlines())
        attributed += n
        if n:
            for ck in checkpoints.values():
                if ck["deterministic"]:
                    ck["failures"].append(f"V8: {n} '{HIT}' line(s) in the GPU T2 log {f.name}")
    in_job = sum(HIT in line and not SBATCH_V8.fullmatch(line) for f in sorted((path / "slurm").glob("*.out"))
                 for line in f.read_text(errors="replace").splitlines())
    if in_job > attributed:
        job.append(f"V8: {in_job - attributed} '{HIT}' line(s) in the job log that no process or GPU T2 log holds")
    if not checkpoints:
        job.append("no rows")
    return checkpoints, procs, job, absent, missing


# ----------------------------------------------------------------------------- one checkpoint

def a_matrix(rows, target, prec, cs, key="A"):
    return np.array([[r[key][target][prec][c]["A"] for c in cs] for r in rows])


def paired_se(r, base_means, target, prec, c, key="A"):
    """SE of A_i(c) over the micro-batches of E (E is fixed per checkpoint; reported separately)."""
    d = np.asarray(base_means) - np.asarray(r[key][target][prec][c]["means"])
    return float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else math.nan


def analyse_checkpoint(rows, delta=None, s_max=None, n_boot=N_BOOT):
    """Everything sec. 6 asks of one full checkpoint."""
    probes = [r for r in rows if r["role"] in ("sel", "held") and "A" in r]
    refs = [r for r in rows if r["role"] in ("ref_sel", "ref_held")]
    base = [r for r in rows if r["role"] == "baseline"]
    common = dict(v3={r["repeat_of"]: dict(bitwise=r["bitwise"], rel_diff=r["rel_diff"]) for r in rows
                      if r["role"] == "repeat"}, times=times(rows))
    trial = [r for r in rows if r["role"] == "hvp_trial"]
    if trial:  # spec 9-1 sec. 14 S1, recorded only
        common["hvp_trial"] = {k: trial[0].get(k) for k in ("ok", "error", "value", "seconds", "peak_gb", "kind")}
    if len(base) == 2:
        common["noise_floor"] = {e: {p: abs(base[0]["L"][e][p]["loss"] - base[1]["L"][e][p]["loss"]) for p in d}
                                 for e, d in base[0]["L"].items()}
    if not probes:  # process 2 and the timing checkpoint evaluate no probe
        return common
    first = probes[0]
    targets = list(first["A"])
    precs = list(first["A"][targets[0]])
    cs = sorted(first["A"][targets[0]][precs[0]], key=float)
    cv = [float(c) for c in cs]
    grid = sorted({r["B"] for r in probes})
    flagged = dict(non_finite=sorted({r["B"] for r in probes + refs if r.get("non_finite")}),
                   clipping_fired=sorted({r["B"] for r in probes + refs if r.get("fired")}))
    out = dict(grid=grid, c=cv, targets=targets, precisions=precs, flagged=flagged, curves={}, quadratic={},
               variance={}, below_noise_floor={}, **{"noise_floor": {}, **common})
    ok = [b for b in grid if b not in flagged["non_finite"]]
    by = lambda role, b: [r for r in probes if r["role"] == role and r["B"] == b]
    b_ref = max((r["B"] for r in refs), default=None)
    bad_ref = sorted({r["B"] for r in refs if r.get("non_finite")})
    if bad_ref:  # V5: D-infinity would be NaN; say so instead
        out["curves_not_computed"] = f"V5: a non-finite reference batch at B = {bad_ref}"
        b_ref = None
    for t in targets:
        for p in precs:
            key = f"{t}/{p}"
            sel = {b: a_matrix(by("sel", b), t, p, cs) for b in ok}
            held = {b: a_matrix(by("held", b), t, p, cs) for b in ok}
            if b_ref is not None and ok:
                rs = lambda role, b: [r for r in refs if r["role"] == role and r["B"] == b]
                ref = (a_matrix(rs("ref_sel", b_ref), t, p, cs), a_matrix(rs("ref_held", b_ref), t, p, cs))
                half = (a_matrix(rs("ref_sel", b_ref // 2), t, p, cs), a_matrix(rs("ref_held", b_ref // 2), t, p, cs))
                cur = curve(ok, sel, held, ref, half, b_ref, delta, s_max, n_boot)
                for d in cur["D"] + [cur["D_ref"], cur["D_half"]]:
                    d["c_hat"] = cv[d["c_index"]]
                out["curves"][key] = cur
            floor = out["noise_floor"].get("E_eval", {}).get(p)
            if floor is not None:
                out["below_noise_floor"][key] = {str(b): x for b in ok if (x := below_floor(held[b], cv, floor))}
            var = {}
            for b in ok:
                h = held[b]
                sd = h.std(axis=0, ddof=1) if len(h) > 1 else np.full(len(cs), math.nan)
                base_means = base[0]["L"]["E_eval"][p]["means"] if base else None
                pse = [float(np.median([paired_se(r, base_means, t, p, c) for r in by("held", b)]))
                       for c in cs] if base_means else None
                var[str(b)] = dict(sd_between_probes=sd.tolist(),
                                   **{f"se_at_{n}": (sd / math.sqrt(n)).tolist() for n in SE_PROBES},
                                   paired_se_over_E_median=pse)
            out["variance"][key] = var

    def model(group):
        """The quadratic-model quantities and their agreement range, from probes of one curvature kind."""
        q = quadratic([r["i"] for r in group], [r["inner"]["g1u"] for r in group], [r["inner"]["g2u"] for r in group],
                      [r["uHu"]["value"] for r in group], group[0]["eta0"])
        for p in precs:
            q[f"agreement_c/{p}"] = agreement(q, cv, a_matrix(group, "whole", p, cs))
        return q
    # the quadratic model: whole model, held-out probes with inner products and u^T H u
    for b in ok + ([b_ref] if b_ref else []):
        role = "held" if b in ok else "ref_held"
        with_uhu = [r for r in (probes if role == "held" else refs) if r["role"] == role and r["B"] == b
                    and "uHu" in r and "inner" in r]
        rs = [r for r in with_uhu if r["uHu"].get("value") is not None]
        if len(rs) < 2:
            continue
        kinds = sorted({r["uHu"]["kind"] for r in rs})
        if len(kinds) == 1:
            q = model(rs)
        else:  # e_B and D_q from one curvature method only (spec 9-1 sec. 4.3 and 15 S-b); never averaged across kinds
            q = dict(D_q=f"not defined: mixed curvature kinds {kinds}", by_kind={})
            for k in kinds:
                sub = [r for r in rs if r["uHu"]["kind"] == k]
                q["by_kind"][k] = model(sub) if len(sub) >= 2 else "not defined: 1 probe of this kind"
        q["curvature_kinds"] = kinds
        q["hvp_errors"] = sum(1 for r in with_uhu if r["uHu"].get("hvp_error"))
        q["curvature_missing"] = len(with_uhu) - len(rs)
        out["quadratic"][str(b)] = q
    if b_ref and str(b_ref) in out["quadratic"]:
        q_ref = out["quadratic"][str(b_ref)]
        dq_ref = q_ref["D_q"]
        out["R_q"] = {}
        for b in ok:
            if str(b) not in out["quadratic"]:
                continue
            q = out["quadratic"][str(b)]
            if len(q["curvature_kinds"]) > 1 or q["curvature_kinds"] != q_ref["curvature_kinds"]:
                r_q = (f"not defined: curvature kinds {q['curvature_kinds']} at B = {b}, {q_ref['curvature_kinds']} "
                       f"at B_ref = {b_ref} (one kind for both is needed)")
            elif isinstance(dq_ref, float) and dq_ref > 0 and isinstance(q["D_q"], float):
                r_q = q["D_q"] / dq_ref
            else:
                r_q = "not defined"
            out["R_q"][str(b)] = r_q
    # bf16 against fp32 on the same probes and E; wd_off against native; the 8,192-sequence term
    if {"bf16", "fp32"} <= set(precs):
        diff = np.array([[r["A"]["whole"]["bf16"][c]["A"] - r["A"]["whole"]["fp32"][c]["A"] for c in cs]
                         for r in probes])
        out["bf16_minus_fp32"] = dict(mean=diff.mean(axis=0).tolist(), sd=diff.std(axis=0, ddof=1).tolist())
    wd = [r for r in probes if "wd_off" in r]
    if wd:
        out["native_minus_wd_off"] = {p: dict(
            mean=np.array([[r["A"]["whole"][p][c]["A"] - r["wd_off"]["whole"][p][c]["A"] for c in cs]
                           for r in wd]).mean(axis=0).tolist(), n=len(wd)) for p in precs}
    big = [r for r in probes if "A_big" in r]
    if big:
        (prec, d), = big[0]["A_big"]["whole"].items()
        (c, _), = d.items()
        a_big = [r["A_big"]["whole"][prec][c]["A"] for r in big]
        a_small = [r["A"]["whole"][prec][c]["A"] for r in big] if prec in precs else None
        out["big_E"] = dict(B=big[0]["B"], c=float(c), precision=prec, n=big[0]["E_big"][2], mean_se=mean_se(a_big),
                            paired_se_over_E_median=float(np.median([paired_se(
                                r, base[0]["L"]["E_big"][prec]["means"], "whole", prec, c, "A_big") for r in big])),
                            small_E_mean_se=mean_se(a_small) if a_small else None)
    return out


def times(rows):
    """Medians of the measured parts (seconds): load, gradient and step per role and B, the step by refresh, the
    evaluation per evaluated sequence, the curvature per probe with its peak memory, the warm-ups (compile)."""
    out = {}
    med = lambda xs: float(np.median(xs)) if xs else None
    steps = [r for r in rows if r["role"] in ("sel", "held", "ref_sel", "ref_held", "repeat", "timing", "t2")]
    steps = [r for r in steps if "B" in r and "step_s" in r.get("times", {})]
    for b in sorted({r["B"] for r in steps}):
        rs = [r for r in steps if r["B"] == b]
        out[f"B{b}"] = {k: med([r["times"][k] for r in rs]) for k in ("load_s", "gradient_s", "step_s")}
    for flag in (True, False):
        xs = [r["times"]["step_s"] for r in steps if r.get("refresh") is flag]
        if xs:
            out[f"step_s/refresh_{flag}"] = med(xs)
    ev = [r for r in steps if "eval_s" in r.get("times", {})]
    for p in sorted({p for r in ev for p in r["times"]["eval_s"]}):
        per = []
        for r in ev:
            # the evaluation's micro-batch (the run's), not the gradient's m_B (spec 9-1 sec. 14 S4)
            n = sum(len(t[p][c]["means"]) for t in r["A"].values() if p in t for c in t[p]) * r["eval_micro"]
            per.append(r["times"]["eval_s"][p] / n if n else math.nan)
        out[f"eval_s_per_sequence/{p}"] = med(per)
    cur = [r for r in steps if "uHu" in r]
    if cur:
        out["curvature_s"] = med([r["times"]["curvature_s"] for r in cur])
        out["curvature_peak_gb"] = max((r["uHu"].get("peak_gb") or 0) for r in cur) or None
    out["warmup"] = [dict(shape=r.get("shape"), precision=r.get("precision"), **r["times"]) for r in rows
                     if r["role"] == "warmup"]
    return out


# ----------------------------------------------------------------------------- figures

def figures(result, out_dir, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for rid, ck in result["checkpoints"].items():
        a = ck.get("analysis")
        if not a or not a.get("curves"):
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for key, cur in a["curves"].items():
            ax.errorbar(cur["grid"], cur["R"], yerr=cur["se_R"], marker="o", capsize=3, label=key)
        ax.axhline(B90, color="grey", lw=0.8, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("current-gradient batch B (sequences)")
        ax.set_ylabel("R(B) = D_act(B) / D_act(B_ref)  (ratio)")
        ax.set_title(f"R(B), {rid}", fontsize=8)
        ax.legend(fontsize=6)
        fig.text(0.01, 0.01, f"source: {source}; bootstrap SE ({N_BOOT}, seed {BOOT_SEED})", fontsize=5)
        path = out_dir / f"R_{rid}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(str(path))
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("copies", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--figures", default=None)
    p.add_argument("--delta", type=float, default=None)
    p.add_argument("--s-max", type=float, default=None)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args(argv)
    if (a.delta is None) != (a.s_max is None):
        print("ERROR: --delta and --s-max go together", file=sys.stderr)
        return 1
    result = dict(inputs=a.copies, delta=a.delta, s_max=a.s_max, checkpoints={}, not_read={}, processes={},
                  missing_processes={}, job_failures={})
    for copy in a.copies:
        checkpoints, procs, job, absent, missing_procs = read_copy(copy)
        result["processes"][copy] = {p: dict(status=v.get("status"), failure_reason=v.get("failure_reason"),
                                             not_run=v.get("not_run") or []) for p, v in procs.items()}
        if missing_procs:
            result["missing_processes"][copy] = missing_procs
        if job:
            result["job_failures"][copy] = job
        for rid, ck in checkpoints.items():
            reasons = job + ck["failures"]
            result["checkpoints"][rid] = dict(copy=copy, deterministic=ck["deterministic"],
                                              summary=[r for r in ck["rows"] if r["role"] == "checkpoint"])
            if reasons:
                result["not_read"][rid] = reasons
            else:
                result["checkpoints"][rid]["analysis"] = analyse_checkpoint(ck["rows"], a.delta, a.s_max, a.n_boot)
        for ck in absent:
            # a checkpoint that never started has no run_id in the summary, only its path
            key = ck["run_id"] or f"{ck['path']} (process {ck['process']}, {copy})"
            result["checkpoints"][key] = dict(copy=copy, deterministic=ck["deterministic"], process=ck["process"],
                                              path=ck["path"], summary=[])
            result["not_read"][key] = [ck["reason"]]
    missing = [c for c, j in result["job_failures"].items() if "no rows" in j]
    if result["not_read"] or missing or result["missing_processes"]:
        print("NOT READ (failed checks or no rows; these are not read):\n  " + "\n  ".join(
            [f"{rid}: {'; '.join(r)}" for rid, r in result["not_read"].items()] + [f"{c}: no rows" for c in missing]
            + [f"{c}: {m}" for c, ms in result["missing_processes"].items() for m in ms]), file=sys.stderr)
    if a.figures:
        result["figures"] = figures(result, a.figures, ", ".join(a.copies))
    found = []

    def clean(obj, path=""):
        if isinstance(obj, float) and not math.isfinite(obj):
            found.append(path)
            return None
        if isinstance(obj, dict):
            return {k: clean(v, f"{path}.{k}") for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v, f"{path}.{i}") for i, v in enumerate(obj)]
        return obj
    out = clean(result)
    out["nonfinite_fields"] = found
    Path(a.out).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f"wrote {a.out} ({len(result['checkpoints']) - len(result['not_read'])} of {len(result['checkpoints'])} "
          "checkpoints read)")
    return 3 if result["not_read"] or missing or result["missing_processes"] else 0


if __name__ == "__main__":
    sys.exit(main())
