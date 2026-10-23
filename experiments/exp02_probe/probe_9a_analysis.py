"""exp02 probe 9A analysis on the Mac (spec 9-1 sec. 2 and 4.6): D_act, D^M_act, D_q, D-infinity, R(B), local B90,
outcome classes, standard errors, the agreement range of the quadratic model, the variance components and times of
sec. 6, figures.

  python probe_9a_analysis.py <copy> [<copy> ...] --out <json> [--figures <dir>] [--delta D --s-max S]
  python probe_9a_analysis.py <copy> [<copy> ...] --out <json> --costs-only
  python probe_9a_analysis.py <copy> [<copy> ...] --out <json> --costs-only --scan   (the c-hat scan, sec. 18.1)
  python probe_9a_analysis.py <copy> [<copy> ...] --out <json> --det                 (the deterministic-probe check)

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
assigned. The baseline evaluations L_E(w) give the seconds per sequence per index and precision, apart from the probes'
evaluations, and per process mode over the read checkpoints (sec. 16 J1). --costs-only (sec. 16 J4, the README
reading rule; no figures): per checkpoint only "costs" (costs()), with "costs_only": true; the curves are computed
inside but none of D_act, D^M_act, R(B), local B90, the outcome classes, the reference difference, D_q, R_q and the
agreement ranges is written or printed, and every quantity in units of loss except the noise floor is written only
divided by D-infinity of its target and precision, never next to its plain value, so that D-infinity cannot be
computed from the output (sec. 17 K1). The output is written in every case; exit 0 if every checkpoint was read and
both process summaries are there, 3 otherwise. numpy only (matplotlib for --figures).

--costs-only --scan (spec 9-1 sec. 18.1, 18.2): copies of process 1 only; a checkpoint whose repeats differ by more
than the V3 tolerance 0.242 (README rule 7) is not read. Per checkpoint only its times, checks and V3 differences; over
all copies, read checkpoints and cells (grid B and the two reference sizes; whole model, fp32) only the pooled values
(i)-(v) of sec. 18.1 and the readings R-C1 to R-C4'' computed from them: no value per B, per c or per checkpoint.
--det (sec. 19): copies of processes D and N; a V3 or V4 failure in D is an outcome (R-D1), not a reason against the
checkpoint. Per method and checkpoint: D's V3 and V4, R-D2' per B and target, the time ratios D / N per part (the
evaluation from the second L_E(w)); a probe without D's Delta is "no D" with the reason (a D checkpoint that is not read
gives "no D: D not read").
"""
import argparse
import collections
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
V3_TOLERANCE = 0.242  # README rule 7: 10 x Muon's largest default-mode V3 difference in the cost job (spec 9-1 sec. 18)
SIGMA_PART = 0.0289  # README error budget (spec 9-1 sec. 18.1)
RC4_BOOT, RC4_SEED = 2000, 20261023  # spec 9-1 sec. 18.1 (v); a new generator per cell
E_SIZES = (1024, 2048, 4096, 8192)  # README rule 2 as revised (spec 9-1 sec. 18)
DET_NAME = re.compile(r"_u(\d+)_([DN])_(j|local)")  # the run name of process D or N (spec 9-1 sec. 19)
STEP = re.compile(r"step_(\d+)\.pt$")  # a checkpoint path: its update
SEVERITY = ("identical", "within the default spread", "undetermined", "systematic difference")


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


def checkpoint_failures(rows, deterministic, v3_tolerance=None, v3v4_outcome=False):
    """The failed checks of one checkpoint's rows (V1, V2, GPU T2, V7, and V3 / V4 in deterministic mode unless they are
    an outcome, as in process D, sec. 19), the V3 tolerance where it is given (the scan, README rule 7), and rows that
    stop before the checkpoint's end."""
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
        if deterministic and not v3v4_outcome and r["role"] == "repeat" and not r["bitwise"]:
            bad.append(f"V3: repeat of {r['repeat_of']} not bitwise equal in deterministic mode")
        if v3_tolerance is not None and r["role"] == "repeat" and not r["rel_diff"] <= v3_tolerance:
            bad.append(f"V3: the repeat of {r['repeat_of']} differs by {r['rel_diff']:.4g} > {v3_tolerance} "
                       "(README rule 7)")
    if deterministic and not v3v4_outcome:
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
        if r["role"] == "probe":  # processes D and N: the probes and the E of their L_E(w)
            spans += [("probe", tuple(s)) for s in r["sample_ids"]]
    if any(r["role"] == "probe" for r in rows):
        spans += [(s[0], tuple(s)) for r in rows if r["role"] == "baseline" for s in r["sample_ids"]]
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


def read_copy(path, expected=("1", "2"), v3_tolerance=None, v3v4_outcome=False):
    """({run_id: dict(rows, deterministic, failures)}, process summaries, failures that concern every checkpoint, the
    checkpoints a process summary names without rows in the copy [dict(process, run_id, path, deterministic, reason)],
    the missing process summaries). A missing summary or checkpoint is reported on its own and is no reason against
    the checkpoints whose rows are there (spec 9-1 sec. 15 S-a). expected: the processes of the job (1 and 2; 1 for
    the scan; D and N for the deterministic-probe check)."""
    path = Path(path)
    procs, missing = {}, []
    for p in expected:
        f = path / f"process{p}.json"
        if f.is_file():
            procs[p] = json.loads(f.read_text())
        else:
            missing.append(f"process{p}.json is missing: the process did not start or did not end")
    checkpoints = {}
    for f in sorted((path / "rows").glob("*.jsonl")):
        rows = read_jsonl(f)
        det = deterministic_of(rows)
        checkpoints[f.stem] = dict(rows=rows, deterministic=det, failures=checkpoint_failures(
            rows, det, v3_tolerance, v3v4_outcome))
    absent = []
    for p, s in procs.items():
        det = bool(s.get("deterministic", p in ("2", "D")))
        pid = int(p) if p.isdigit() else p  # processes 1 and 2 as numbers, D and N as letters
        for e in s.get("checkpoints") or []:
            if e["run_id"] not in checkpoints:
                absent.append(dict(process=pid, run_id=e["run_id"], path=e.get("path"), deterministic=det, reason=(
                    f"no rows file: process{p}.json lists it (status {e.get('status')}) but rows/{e['run_id']}.jsonl "
                    "is not in the copy")))
        for ck in s.get("not_run") or []:
            absent.append(dict(process=pid, run_id=None, path=ck, deterministic=det, reason=(
                f"never started: in not_run of process{p}.json (the process ended {s.get('status')}: "
                f"{s.get('failure_reason')})")))
    job, attributed = [], 0
    for f in sorted(path.glob("process*.log")):
        det = f.stem in ("process2", "processD")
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


def analyse_checkpoint(rows, delta=None, s_max=None, n_boot=N_BOOT, costs_only=False):
    """Everything sec. 6 asks of one full checkpoint; with costs_only, only what costs() lets through (sec. 16 J4)."""
    probes = [r for r in rows if r["role"] in ("sel", "held") and "A" in r]
    refs = [r for r in rows if r["role"] in ("ref_sel", "ref_held")]
    base = [r for r in rows if r["role"] == "baseline"]
    common = dict(v3={r["repeat_of"]: dict(bitwise=r["bitwise"], rel_diff=r["rel_diff"]) for r in rows
                      if r["role"] == "repeat"}, times=times(rows))
    trials = sorted((r for r in rows if r["role"] == "hvp_trial"), key=lambda r: r.get("trial", 1))
    if trials:  # spec 9-1 sec. 14 S1 and 16 J2, recorded only
        common["hvp_trials"] = [{k: r.get(k) for k in ("trial", "ok", "error", "value", "seconds", "peak_gb", "kind")}
                                for r in trials]
    if len(base) == 2:
        common["noise_floor"] = {e: {p: abs(base[0]["L"][e][p]["loss"] - base[1]["L"][e][p]["loss"]) for p in d}
                                 for e, d in base[0]["L"].items()}
    if not probes:  # process 2 and the timing checkpoint evaluate no probe
        return costs(common) if costs_only else common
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
    return costs(out, probes, refs, base, cs, b_ref) if costs_only else out


def d_infinity(out, key):
    """D-infinity of one target and precision, or why a value cannot be divided by it."""
    if "curves_not_computed" in out:
        return f"not defined: no D-infinity ({out['curves_not_computed']})"
    if key not in out["curves"]:
        return f"not defined: no D-infinity of {key} (no reference batches)"
    d = out["curves"][key]["D_ref"]["D"]
    return d if d > 0 else f"not defined: D-infinity of {key} is not positive"


def scaled(d_inf, **values):
    """Each value divided by D-infinity as <name>_over_dinf, a list per element, and only that: a plain value next to
    its divided one would give D-infinity (spec 9-1 sec. 17 K1). The reason instead when D-infinity is not positive."""
    div = lambda v: None if v is None else [div(x) for x in v] if isinstance(v, list) else v / d_inf
    return {f"{k}_over_dinf": d_inf if isinstance(d_inf, str) else div(v) for k, v in values.items()}


def se_over_e(rows, base_l, e, target, prec, c, key="A"):
    """(standard error over E of the probe-averaged A, number of micro-batches): each probe's A per micro-batch of E
    (the micro-batch means of L_E(w) at the first baseline minus those at w + c delta, as A itself), averaged over the
    probes, then the standard deviation over the micro-batches / sqrt(their number) (README rule 2)."""
    a = np.array([np.asarray(base_l[e][prec]["means"]) - np.asarray(r[key][target][prec][c]["means"]) for r in rows])
    m = a.mean(axis=0)
    return (float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else math.nan), len(m)


def costs(out, probes=(), refs=(), base=(), cs=(), b_ref=None):
    """The --costs-only output of one checkpoint (spec 9-1 sec. 16 J4, the README reading rule), built from scratch so
    that nothing else passes: the times, the checks, the variance components and the inputs of the README rules 1-8.
    A quantity in units of loss is written only divided by D-infinity of the same target and precision (bf16 - fp32 by
    the fp32 one, native - wd_off by the whole model's), so that no pair of values gives D-infinity (sec. 17 K1); the
    noise floor (V4) stays in units of loss. Left out: D_act, D^M_act, R(B), local B90, the outcome classes, the
    reference difference, D_q, R_q, the agreement ranges, u^T H u, every mean of A (below_noise_floor and the
    8,192-sequence means included) and bf16 - fp32 over all probes."""
    res = {k: out[k] for k in ("v3", "times", "noise_floor") if k in out}
    if "hvp_trials" in out:  # their costs and failures, not u^T H u
        res["hvp_trials"] = [{k: v for k, v in t.items() if k != "value"} for t in out["hvp_trials"]]
    if "grid" not in out:  # process 2 and the timing checkpoint
        return res
    targets, precs = out["targets"], out["precisions"]
    ok = [b for b in out["grid"] if b not in out["flagged"]["non_finite"]]
    res.update(grid=out["grid"], c=out["c"], targets=targets, precisions=precs, flagged=out["flagged"])
    if "curves_not_computed" in out:
        res["curves_not_computed"] = out["curves_not_computed"]
    dinf = {f"{t}/{p}": d_infinity(out, f"{t}/{p}") for t in targets for p in precs}
    res["d_infinity"] = {k: "positive" if not isinstance(v, str) else v for k, v in dinf.items()}
    rows_of = lambda role, b: [r for r in (probes if role in ("sel", "held") else refs) if r["role"] == role
                               and r["B"] == b]
    sizes = [(str(b), b, "") for b in ok] + ([(f"ref_{n}", n, "ref_") for n in (b_ref, b_ref // 2)] if b_ref else [])
    res["variance"] = {key: {b: {c: scaled(dinf[key], sd_between_probes=v["sd_between_probes"][k],
                                           se_at_64=v["se_at_64"][k], se_at_128=v["se_at_128"][k],
                                           paired_se_over_E_median=v["paired_se_over_E_median"][k]
                                           if v["paired_se_over_E_median"] else None)
                                 for k, c in enumerate(cs)} for b, v in var.items()}
                       for key, var in out["variance"].items()}
    if base:
        base_l = base[0]["L"]
        res["se_over_E"] = {}
        for t in targets:
            for p in precs:
                cells = res["se_over_E"][f"{t}/{p}"] = {}
                for name, b, ref in sizes:
                    held = rows_of(ref + "held", b)
                    cells[name] = {}
                    for c in cs:
                        se, n_micro = se_over_e(held, base_l, "E_eval", t, p, c)
                        cells[name][c] = dict(n_probes=len(held), n_micro=n_micro, **scaled(dinf[f"{t}/{p}"], se=se))
        big = [r for r in probes if "A_big" in r]
        if big:
            (prec, d), = big[0]["A_big"]["whole"].items()
            (c, _), = d.items()
            se, n_micro = se_over_e(big, base_l, "E_big", "whole", prec, c, "A_big")
            pse = out["big_E"]["paired_se_over_E_median"]
            res["big_E"] = dict(B=big[0]["B"], c=c, precision=prec, n=big[0]["E_big"][2], n_probes=len(big),
                                n_micro=n_micro,
                                **scaled(dinf[f"whole/{prec}"], se_over_E=se, paired_se_over_E_median=pse))
    if {"bf16", "fp32"} <= set(precs):  # README rule 1: per B and reference size, held-out probes
        res["bf16_minus_fp32"] = {}
        for t in targets:
            cells = res["bf16_minus_fp32"][t] = {}
            for name, b, ref in sizes:
                held = rows_of(ref + "held", b)
                cells[name] = {}
                for c in cs:
                    x = np.array([r["A"][t]["bf16"][c]["A"] - r["A"][t]["fp32"][c]["A"] for r in held])
                    sd = float(x.std(ddof=1)) if len(x) > 1 else math.nan
                    cells[name][c] = dict(n=len(x), **scaled(dinf[f"{t}/fp32"], mean=float(x.mean()),
                                                             se=sd / math.sqrt(len(x)), sd=sd))
    if "native_minus_wd_off" in out:  # whole model only; the means per c in the order of "c"
        res["native_minus_wd_off"] = {p: dict(n=d["n"], **scaled(dinf[f"whole/{p}"], mean=d["mean"]))
                                      for p, d in out["native_minus_wd_off"].items()}
    res["reference_rel_se"] = {key: {name: d["se"] / d["D"] if d["D"] > 0 else f"not defined: D at {name} is not "
                                     "positive" for name, d in (("B_ref", cur["D_ref"]), ("B_ref/2", cur["D_half"]))}
                               for key, cur in out["curves"].items()}
    res["c_hat_at_end"] = {}  # README rule 6: per target and precision, over the grid B and the reference sizes
    for t in targets:
        for p in precs:
            ks = [choose_c(a_matrix(rows_of(ref + "sel", b), t, p, cs))[0] for _, b, ref in sizes
                  if rows_of(ref + "sel", b)]
            res["c_hat_at_end"][f"{t}/{p}"] = dict(low=sum(k == 0 for k in ks), high=sum(k == len(cs) - 1 for k in ks),
                                                   cells=len(ks))
    res["curvature"] = {}
    for r in list(probes) + list(refs):
        if "uHu" in r:
            name = str(r["B"]) if r["role"] == "held" else f"ref_{r['B']}"
            cell = res["curvature"].setdefault(name, dict(n=0, with_value=0, hvp_errors=0, fd_errors=0, kinds=[]))
            cell["n"] += 1
            cell["with_value"] += r["uHu"].get("value") is not None
            cell["hvp_errors"] += bool(r["uHu"].get("hvp_error"))
            cell["fd_errors"] += bool(r["uHu"].get("fd_error"))
            if r["uHu"].get("kind") and r["uHu"]["kind"] not in cell["kinds"]:
                cell["kinds"] = sorted(cell["kinds"] + [r["uHu"]["kind"]])
    return res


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
    base = [r for r in rows if r["role"] == "baseline" and "eval_s" in r.get("times", {})]
    if base:  # the baseline evaluations L_E(w), kept apart from the probes' (spec 9-1 sec. 16 J1)
        per, by_e = {}, {}
        for r in base:
            secs, n = r["times"]["eval_s"], r["n_seq"]
            by_e[str(r["index"])] = {e: {p: x / n[e] for p, x in d.items()} for e, d in secs.items()}
            per[str(r["index"])] = {p: sum(d[p] for d in secs.values() if p in d)
                                    / sum(n[e] for e, d in secs.items() if p in d)
                                    for p in sorted({p for d in secs.values() for p in d})}
        out["baseline_eval_s_per_sequence"] = per
        out["baseline_eval_s_per_sequence_by_E"] = by_e
    cur = [r for r in steps if "uHu" in r]
    if cur:
        out["curvature_s"] = med([r["times"]["curvature_s"] for r in cur])
        out["curvature_peak_gb"] = max((r["uHu"].get("peak_gb") or 0) for r in cur) or None
    out["warmup"] = [dict(shape=r.get("shape"), precision=r.get("precision"), **r["times"]) for r in rows
                     if r["role"] == "warmup"]
    return out


# ----------------------------------------------------------------------------- the c-hat scan (spec 9-1 sec. 18.1)

def micro_matrix(rows, base_means, cs, key="A", target="whole", prec="fp32"):
    """A_{i,m}(c): the micro-batch mean of the first baseline L_E(w) minus that of probe i at w + c delta, as an array
    (probes, micro-batches, c) (the inputs of se_over_e)."""
    return np.array([[np.asarray(base_means) - np.asarray(r[key][target][prec][c]["means"]) for c in cs]
                     for r in rows]).transpose(0, 2, 1)


def residual_contrast(c3):
    """k orthogonal to the columns c and c^2 at three grid values: proportional to (8, -6, 1) for c, 2c, 4c."""
    c3 = np.asarray(c3, dtype=float)
    return np.cross(c3, c3 ** 2)


def rc4_cell(m, cv, k_sel, grid_cell, n_boot=RC4_BOOT, seed=RC4_SEED):
    """R-C4'' of one cell (spec 9-1 sec. 18.1 (v)): A(c) = alpha c - beta c^2 / 2 fitted by least squares to the mean
    over the held-out probes and E at the grid maximum and its two neighbours; "fit not available" (reason) at an end
    of C, with beta <= 0 or with c* = alpha / beta outside the two neighbours. In grid-B cells z = k.A / SE(k.A), the
    SE over n_boot resamples that draw the probes and the micro-batches independently with replacement (a new
    generator with seed per cell; the three points and k stay as chosen on the data). loss_sel = 1 - A(c_sel) / A*."""
    abar = m.mean(axis=(0, 1))
    j = int(np.argmax(abar))
    if j in (0, len(cv) - 1):
        return dict(fit=False, reason="edge")
    c3, a3 = np.asarray(cv[j - 1:j + 2], dtype=float), abar[j - 1:j + 2]
    (alpha, beta), *_ = np.linalg.lstsq(np.column_stack([c3, -c3 ** 2 / 2]), a3, rcond=None)
    if not beta > 0:
        return dict(fit=False, reason="beta_not_positive")
    if not c3[0] <= alpha / beta <= c3[2]:
        return dict(fit=False, reason="c_star_outside")
    a_star = alpha ** 2 / (2 * beta)
    out = dict(fit=True, alpha=float(alpha), beta=float(beta), c_star=float(alpha / beta), a_star=float(a_star),
               loss_sel=float(1 - abar[k_sel] / a_star), z=None)
    if grid_cell:
        k = residual_contrast(c3)
        sub = m[:, :, j - 1:j + 2]
        n_i, n_m = sub.shape[:2]
        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot)
        for t in range(n_boot):
            ii, mm = rng.integers(0, n_i, n_i), rng.integers(0, n_m, n_m)
            boots[t] = k @ sub[np.ix_(ii, mm)].mean(axis=(0, 1))
        se = float(boots.std(ddof=1))
        out["z"] = float(k @ a3 / se) if se > 0 else math.nan
    return out


def scan_cells(rows, n_boot=RC4_BOOT):
    """The cells of one checkpoint of the scan (whole model, fp32): per grid B (V5-flagged B left out) and reference
    size, c-hat from the selection probes and, at every c, the between-probe SD and the standard error over E of the
    probe-averaged A on E_eval; R-C4''; D-infinity (the held-out mean at the c-hat of the B_ref selection batches) or
    why it is not there; the measured / projected standard error over E at the 8,192-sequence term. Internal: only
    scan_pool's pooled values leave the analysis."""
    probes = [r for r in rows if r["role"] in ("sel", "held") and "A" in r]
    refs = [r for r in rows if r["role"] in ("ref_sel", "ref_held")]
    base = [r for r in rows if r["role"] == "baseline"]
    cs = sorted(probes[0]["A"]["whole"]["fp32"], key=float)
    cv = [float(c) for c in cs]
    flagged = {r["B"] for r in probes + refs if r.get("non_finite")}
    of = lambda group, role, b: [r for r in group if r["role"] == role and r["B"] == b]
    b_ref = max((r["B"] for r in refs), default=None)
    grid_b = sorted({r["B"] for r in probes})
    sizes = [("grid", b, of(probes, "sel", b), of(probes, "held", b)) for b in grid_b if b not in flagged]
    excluded = [("V5: a non-finite probe value at its B", sum(b in flagged for b in grid_b))]
    ref_bad = any(r["B"] in flagged for r in refs)
    if b_ref and ref_bad:  # V5: the reference cells are left out as a flagged B is (spec 9-1 sec. 18.1 Validity)
        excluded.append(("V5: a non-finite reference batch", 2))
    elif b_ref:
        sizes += [("reference", n, of(refs, "ref_sel", n), of(refs, "ref_held", n)) for n in (b_ref, b_ref // 2)]
    if b_ref is None:
        d_inf = "no reference batches"
    elif ref_bad:
        d_inf = "V5: a non-finite reference batch"
    else:
        d = d_act(a_matrix(of(refs, "ref_sel", b_ref), "whole", "fp32", cs),
                  a_matrix(of(refs, "ref_held", b_ref), "whole", "fp32", cs))["D"]
        d_inf = d if d > 0 else "D-infinity not positive"
    base_l = base[0]["L"]
    cells = []
    for kind, b, sel, held in sizes:
        if not sel or not held:
            continue
        k, _ = choose_c(a_matrix(sel, "whole", "fp32", cs))
        m = micro_matrix(held, base_l["E_eval"]["fp32"]["means"], cs)
        per_m = m.mean(axis=0)  # (micro-batches, c)
        se_e = per_m.std(axis=0, ddof=1) / math.sqrt(per_m.shape[0])
        sd = a_matrix(held, "whole", "fp32", cs).std(axis=0, ddof=1)
        q = cv.index(0.25) if 0.25 in cv else None
        cells.append(dict(kind=kind, B=b, c_hat=cv[k], k=k, quarter=q, sd=sd, se_e=se_e, d_inf=d_inf,
                          rc4=rc4_cell(m, cv, k, kind == "grid", n_boot)))
    big = [r for r in probes if "A_big" in r]
    ratio = None
    if big:
        (prec, d), = big[0]["A_big"]["whole"].items()
        (c, _), = d.items()
        se_big, _ = se_over_e(big, base_l, "E_big", "whole", prec, c, "A_big")
        held = of(probes, "held", big[0]["B"])
        se_small, _ = se_over_e(held, base_l, "E_eval", "whole", prec, c)
        n_seq = base[0]["n_seq"]
        ratio = se_big / (se_small * math.sqrt(n_seq["E_eval"] / n_seq["E_big"]))
    return dict(cells=cells, cv=cv, d_inf=d_inf, big_ratio=ratio, excluded=[(r, n) for r, n in excluded if n])


def scan_pool(per_checkpoint):
    """Spec 9-1 sec. 18.1 (i)-(v) over every cell of every read checkpoint, and the readings R-C1 to R-C4'' computed
    from these pooled values alone (the README "c-hat scan: setup")."""
    cells = [c for ck in per_checkpoint for c in ck["cells"]]
    cv = per_checkpoint[0]["cv"]
    with_dinf = [c for c in cells if not isinstance(c["d_inf"], str)]
    grid = [c for c in cells if c["kind"] == "grid"]
    ref = [c for c in cells if c["kind"] == "reference"]
    mx = lambda xs: float(max(xs)) if xs else None
    left = collections.Counter()
    for ck in per_checkpoint:
        for reason, n in ck.get("excluded", []):
            left[f"left out ({reason})"] += n
    for c in cells:
        if isinstance(c["d_inf"], str):
            left[f"left out of the ratios to D-infinity only ({c['d_inf']})"] += 1
    out = dict(n_checkpoints_read=len(per_checkpoint), n_cells=dict(grid_B=len(grid), reference=len(ref)),
               cells_excluded=dict(n=sum(left.values()),
                                   reasons=[f"{k}: {v} cell(s)" for k, v in sorted(left.items())]))
    hats = [c["c_hat"] for c in cells]
    out["c_hat_range"] = dict(min=float(min(hats)) if hats else None, max=mx(hats),
                        n_at_lowest=sum(x == cv[0] for x in hats), n_at_highest=sum(x == cv[-1] for x in hats))
    out["at_c_hat"] = dict(
        max_se_at_64_over_dinf=mx([c["sd"][c["k"]] / 8 / c["d_inf"] for c in with_dinf if c["kind"] == "grid"]),
        max_se_at_128_over_dinf=mx([c["sd"][c["k"]] / math.sqrt(128) / c["d_inf"] for c in with_dinf
                                    if c["kind"] == "grid"]),
        max_se_over_E_1024_over_dinf=mx([c["se_e"][c["k"]] / c["d_inf"] for c in with_dinf]))
    ratios = [ck["big_ratio"] for ck in per_checkpoint if ck["big_ratio"] is not None]
    out["big_E"] = dict(max_measured_over_projected=mx(ratios), n_checkpoints=len(ratios))
    off = [c for c in cells if c["quarter"] is not None and c["k"] != c["quarter"]]
    out["r_c3"] = dict(n_c_hat_quarter=sum(c["quarter"] is not None and c["k"] == c["quarter"] for c in cells),
                       n_c_hat_not_quarter=len(off),
                       n_se_at_64_cells=sum(c["kind"] == "grid" for c in off),
                       se_at_64_at_most_quarter=sum(bool(c["sd"][c["k"]] <= c["sd"][c["quarter"]]) for c in off
                                                    if c["kind"] == "grid"),
                       n_se_over_E_cells=len(off),
                       se_over_E_at_most_quarter=sum(bool(c["se_e"][c["k"]] <= c["se_e"][c["quarter"]]) for c in off))
    fits = lambda group: sum(c["rc4"]["fit"] for c in group)
    fitted_grid = [c for c in grid if c["rc4"]["fit"]]
    reasons = [c["rc4"]["reason"] for c in cells if not c["rc4"]["fit"]]
    out["r_c4"] = dict(grid_B=dict(n_fit=fits(grid), n_no_fit=len(grid) - fits(grid)),
                       reference=dict(n_fit=fits(ref), n_no_fit=len(ref) - fits(ref)),
                       no_fit_reasons={k: reasons.count(k) for k in ("edge", "beta_not_positive", "c_star_outside")},
                       n_fitted_grid_B=len(fitted_grid),
                       n_abs_z_above_2=sum(c["rc4"]["z"] is not None and abs(c["rc4"]["z"]) > 2 for c in fitted_grid),
                       max_loss_sel=mx([c["rc4"]["loss_sel"] for c in cells if c["rc4"]["fit"]]),
                       n_boot=RC4_BOOT, boot_seed=RC4_SEED)
    out["readings"] = scan_readings(out, cv)
    return out


def scan_readings(pool, cv):
    """R-C1 to R-C4'' (README "c-hat scan: setup", fixed before the job) from the pooled values only."""
    sigma = SIGMA_PART
    lo, hi = pool["c_hat_range"]["min"], pool["c_hat_range"]["max"]
    not_located = []
    low, high = lo / 4, hi * 4
    if pool["c_hat_range"]["n_at_lowest"]:  # two factors of 4 further down, and recorded
        low /= 16
        not_located.append(f"c-hat at the lowest c of C ({cv[0]:g}) in {pool['c_hat_range']['n_at_lowest']} cell(s)")
    if pool["c_hat_range"]["n_at_highest"]:
        high *= 16
        not_located.append(f"c-hat at the highest c of C ({cv[-1]:g}) in {pool['c_hat_range']['n_at_highest']} cell(s)")
    values = [low * 2 ** k for k in range(int(round(math.log2(high / low))) + 1)]
    r_c1 = dict(low=low, high=high, powers_of_2=values, not_located=not_located or None)
    at = pool["at_c_hat"]
    factor = max(1.0, pool["big_E"]["max_measured_over_projected"] or 1.0)
    # 1,024 is measured; the factor multiplies the 1/sqrt(|E|) projections only (README R-C2)
    proj = {n: at["max_se_over_E_1024_over_dinf"] * math.sqrt(1024 / n) * (factor if n > 1024 else 1.0)
            for n in E_SIZES} if at["max_se_over_E_1024_over_dinf"] is not None else None
    if proj is None:
        rule2 = "not defined: no cell with a positive D-infinity"
    else:
        size = next((n for n in E_SIZES if proj[n] <= sigma), None)
        rule2 = dict(E=size or E_SIZES[-1], projected=proj, shortfall=None if size else proj[E_SIZES[-1]])
    if at["max_se_at_64_over_dinf"] is None:
        rule3 = "not defined: no grid-B cell with a positive D-infinity"
    elif at["max_se_at_64_over_dinf"] <= sigma:
        rule3 = dict(probes=64, shortfall=None)
    else:
        rule3 = dict(probes=128, shortfall=None if at["max_se_at_128_over_dinf"] <= sigma
                     else at["max_se_at_128_over_dinf"])
    c3 = pool["r_c3"]
    if not c3["n_c_hat_not_quarter"]:
        r_c3 = "not applicable"
    else:
        r_c3 = "supported" if (c3["se_at_64_at_most_quarter"] == c3["n_se_at_64_cells"]
                               and c3["se_over_E_at_most_quarter"] == c3["n_se_over_E_cells"]) else "not supported"
    c4 = pool["r_c4"]
    n_cells = sum(pool["n_cells"].values())
    n_fit = c4["grid_B"]["n_fit"] + c4["reference"]["n_fit"]
    ok = n_cells and n_fit >= 0.8 * n_cells and c4["n_fitted_grid_B"] and \
        c4["n_abs_z_above_2"] <= 0.1 * c4["n_fitted_grid_B"]
    return dict(sigma_part=sigma, R_C1=r_c1, R_C2=dict(rule_2=rule2, rule_3=rule3), R_C3=r_c3,
                R_C4=dict(result="supported" if ok else "not supported", fit_fraction=n_fit / n_cells if n_cells
                          else None, z_fraction=c4["n_abs_z_above_2"] / c4["n_fitted_grid_B"]
                          if c4["n_fitted_grid_B"] else None))


def scan_checks(rows):
    """The checks of one scan checkpoint as the process recorded them (V3, V4, clipping, non-finite probes)."""
    last = next((r for r in rows if r["role"] == "checkpoint"), None)
    checks = (last or {}).get("checks") or {}
    return {k: checks[k] for k in ("v3", "v4", "fired", "non_finite") if k in checks}


# ----------------------------------------------------------------------------- the deterministic-probe check (sec. 19)

def rho_label(d_vs_n, spread):
    """R-D2' of one B and target: rho = median D-against-N / median N repeat difference, b / s = sqrt(2 rho^2 - 1), the
    label (rho <= 1.2 within the default spread, < 2 undetermined, else systematic difference; a zero N spread gives
    identical or systematic difference)."""
    md, ms = float(np.median(d_vs_n)), float(np.median(spread))
    out = dict(median_D_vs_N=md, max_D_vs_N=float(np.max(d_vs_n)), n_D_vs_N=len(d_vs_n), median_N_spread=ms,
               max_N_spread=float(np.max(spread)), n_N_spread=len(spread))
    if ms == 0:
        same = md == 0
        return dict(out, rho="not defined: zero N spread" if same else "infinite", b_over_s="not defined",
                    label="identical" if same else "systematic difference")
    rho = md / ms
    b_s = math.sqrt(2 * rho ** 2 - 1) if rho >= 1 / math.sqrt(2) else "not defined"
    label = ("within the default spread" if rho <= 1.2 else "undetermined" if rho < 2 else "systematic difference")
    return dict(out, rho=rho, b_over_s=b_s, label=label)


def det_times(d_rows, n_rows):
    """Medians of D and of N per B and part (both computations of every probe) and their ratio D / N; the evaluation
    per sequence from the second L_E(w) of each (spec 9-1 sec. 19)."""
    out = {}
    pick = lambda rows: [r for r in rows if r["role"] in ("probe", "repeat")]
    for b in sorted({r["B"] for r in pick(n_rows)}):
        part = {}
        for k in ("load_s", "gradient_s", "step_s", "gradient_plus_step_s"):
            get = (lambda r: r["times"]["gradient_s"] + r["times"]["step_s"]) if k == "gradient_plus_step_s" else (
                lambda r, k=k: r["times"][k])
            med = {m: float(np.median([get(r) for r in pick(rows) if r["B"] == b])) if rows else None
                   for m, rows in (("D", d_rows), ("N", n_rows))}
            part[k] = dict(med, ratio=med["D"] / med["N"] if med["D"] is not None and med["N"] else None)
        out[str(b)] = part
    ev = {}
    second = {m: next((r for r in rows if r["role"] == "baseline" and r["index"] == 2), None)
              for m, rows in (("D", d_rows), ("N", n_rows))}
    for p in ("bf16", "fp32"):
        per = {m: (r["times"]["eval_s"]["E_sel"][p] / r["n_seq"]["E_sel"] if r else None) for m, r in second.items()}
        ev[p] = dict(per, ratio=per["D"] / per["N"] if per["D"] is not None and per["N"] else None)
    out["eval_s_per_sequence"] = ev
    return out


def det_checkpoint(d, n, no_d_reason):
    """One method and checkpoint: D (rows or why there is none), N (rows or None), R-D2' per B and target."""
    out = {}
    targets = None
    if d is not None:
        reps = [r for r in d if r["role"] == "repeat"]
        base = [r for r in d if r["role"] == "baseline"]
        targets = list(reps[0]["rel_diff_parts"]) if reps else ["whole"]
        out["D"] = dict(run_id=d[0]["run_id"], status=next((r["status"] for r in d if r["role"] == "checkpoint"), None),
                        v3=dict(all_bitwise=all(r["bitwise"] for r in reps),
                                not_bitwise=[r["repeat_of"] for r in reps if not r["bitwise"]],
                                max_rel_diff={t: max(r["rel_diff_parts"][t] for r in reps) for t in targets} if reps
                                else None),
                        v4={p: abs(base[0]["L"]["E_sel"][p]["loss"] - base[1]["L"]["E_sel"][p]["loss"])
                            for p in ("bf16", "fp32")} if len(base) == 2 else None,
                        non_finite=sorted({f"{r['B']}/{r['i']}" for r in d if r.get("non_finite")}))
    else:
        out["D"] = no_d_reason
    if n is None:
        out.update(N="not read", R_D2=None, summary_label=None, no_D=None, times=None)
        return out
    reps = [r for r in n if r["role"] == "repeat"]
    bad = {f"{r['B']}/{r['i']}" for r in n + (d or []) if r.get("non_finite")}
    out["N"] = dict(run_id=n[0]["run_id"], status=next((r["status"] for r in n if r["role"] == "checkpoint"), None),
                    non_finite=sorted({f"{r['B']}/{r['i']}" for r in n if r.get("non_finite")}))
    no_d = {}
    r_d2 = {}
    targets = list(reps[0]["rel_diff_parts"]) if reps else (targets or ["whole"])
    for b in sorted({r["B"] for r in reps}):
        rs = [r for r in reps if r["B"] == b and r["repeat_of"] not in bad]
        cell = {}
        for t in targets:
            vs = [x[t] for r in rs if d is not None and isinstance(r["vs_D"], list) for x in r["vs_D"]]
            spread = [r["rel_diff_parts"][t] for r in rs]
            cell[t] = rho_label(vs, spread) if vs and spread else "no D"
        r_d2[str(b)] = cell
        for r in reps:
            if r["B"] == b and (d is None or not isinstance(r["vs_D"], list)):
                no_d[r["repeat_of"]] = no_d_reason if d is None else r["vs_D"]
    labels = [c["label"] for cell in r_d2.values() for c in cell.values() if isinstance(c, dict)]
    out.update(R_D2=r_d2, summary_label=max(labels, key=SEVERITY.index) if labels else "no D", no_D=no_d,
               times=det_times(d or [], n))
    return out


def det_analysis(read):
    """read: {(method, u): dict(D=rows or None, N=rows or None, no_D=reason)}. R-D1 over every method and checkpoint
    and the per-checkpoint blocks."""
    methods, failing, undetermined = {}, [], []
    for (method, u), x in sorted(read.items()):
        block = det_checkpoint(x["D"], x["N"], x["no_D"])
        methods.setdefault(method, {})[f"u{u}"] = block
        if x["D"] is None:
            undetermined.append(f"{method} u{u}: {x['no_D']}")
        else:
            v3, v4 = block["D"]["v3"], block["D"]["v4"] or {}
            why = ([f"V3 not bitwise at {v3['not_bitwise']}"] if not v3["all_bitwise"] else []) + (
                [f"V4 not 0 in {[p for p, v in v4.items() if v != 0]}"] if any(v != 0 for v in v4.values()) else [])
            if why:
                failing.append(f"{method} u{u}: {'; '.join(why)}")
    result = "does not repeat" if failing else "not determined" if undetermined else "repeats"
    return dict(R_D1=dict(result=result, failing=failing, not_determined=undetermined), methods=methods)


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
    p.add_argument("--costs-only", action="store_true",
                   help="only the costs, checks and variance components (spec 9-1 sec. 16 J4, the README reading rule)")
    p.add_argument("--scan", action="store_true", help="with --costs-only: the c-hat scan's pooled values (sec. 18.1)")
    p.add_argument("--det", action="store_true", help="alone: the deterministic-probe check (spec 9-1 sec. 19)")
    a = p.parse_args(argv)
    if (a.delta is None) != (a.s_max is None):
        print("ERROR: --delta and --s-max go together", file=sys.stderr)
        return 1
    if a.det and (a.scan or a.figures or a.costs_only):
        print("ERROR: --det is used alone (not with --scan, --figures or --costs-only)", file=sys.stderr)
        return 1
    if a.costs_only and a.figures:
        print("ERROR: --costs-only writes no figures (the figures show R(B))", file=sys.stderr)
        return 1
    if a.scan and not a.costs_only:
        print("ERROR: --scan goes with --costs-only (spec 9-1 sec. 18.1)", file=sys.stderr)
        return 1
    if a.det:
        return main_det(a)
    result = dict(inputs=a.copies, costs_only=a.costs_only, delta=a.delta, s_max=a.s_max, checkpoints={},
                  not_read={}, processes={}, missing_processes={}, job_failures={}, baseline_eval_s_per_sequence={})
    if a.scan:
        result = dict(inputs=a.copies, costs_only=True, scan=True, checkpoints={}, not_read={}, processes={},
                      missing_processes={}, job_failures={}, baseline_eval_s_per_sequence={})
        pooled = []
    field = "costs" if a.costs_only else "analysis"
    for copy in a.copies:
        checkpoints, procs, job, absent, missing_procs = read_copy(
            copy, ("1",) if a.scan else ("1", "2"), V3_TOLERANCE if a.scan else None)
        result["processes"][copy] = {p: dict(status=v.get("status"), failure_reason=v.get("failure_reason"),
                                             not_run=v.get("not_run") or []) for p, v in procs.items()}
        if missing_procs:
            result["missing_processes"][copy] = missing_procs
        if job:
            result["job_failures"][copy] = job
        for rid, ck in checkpoints.items():
            reasons = job + ck["failures"]
            if a.scan:  # per checkpoint only its times, checks and V3 differences (spec 9-1 sec. 18.2)
                result["checkpoints"][rid] = dict(copy=copy, deterministic=ck["deterministic"],
                                                  times=times(ck["rows"]), checks=scan_checks(ck["rows"]))
                if reasons:
                    result["not_read"][rid] = reasons
                else:
                    pooled.append(scan_cells(ck["rows"]))
                continue
            result["checkpoints"][rid] = dict(copy=copy, deterministic=ck["deterministic"],
                                              summary=[r for r in ck["rows"] if r["role"] == "checkpoint"])
            if reasons:
                result["not_read"][rid] = reasons
            else:
                result["checkpoints"][rid][field] = analyse_checkpoint(ck["rows"], a.delta, a.s_max, a.n_boot,
                                                                       a.costs_only)
        for ck in absent:
            # a checkpoint that never started has no run_id in the summary, only its path
            key = ck["run_id"] or f"{ck['path']} (process {ck['process']}, {copy})"
            result["checkpoints"][key] = dict(copy=copy, deterministic=ck["deterministic"], process=ck["process"],
                                              path=ck["path"], **({} if a.scan else dict(summary=[])))
            result["not_read"][key] = [ck["reason"]]
        # the baseline evaluations per process mode (spec 9-1 sec. 16 J1; the README E9 ratio 2), over read checkpoints
        modes = {}
        for rid, ck in result["checkpoints"].items():
            if ck["copy"] != copy or rid in result["not_read"]:
                continue
            mode = "deterministic" if ck["deterministic"] else "default"
            ck_times = ck.get("times", {}) if a.scan else ck.get(field, {}).get("times", {})
            for index, d in ck_times.get("baseline_eval_s_per_sequence", {}).items():
                for prec, x in d.items():
                    modes.setdefault(mode, {}).setdefault(index, {}).setdefault(prec, []).append(x)
        result["baseline_eval_s_per_sequence"][copy] = {
            mode: {i: {p: dict(median=float(np.median(xs)), n_checkpoints=len(xs)) for p, xs in d.items()}
                   for i, d in sorted(v.items())} for mode, v in sorted(modes.items())}
    missing = [c for c, j in result["job_failures"].items() if "no rows" in j]
    if result["not_read"] or missing or result["missing_processes"]:
        print("NOT READ (failed checks or no rows; these are not read):\n  " + "\n  ".join(
            [f"{rid}: {'; '.join(r)}" for rid, r in result["not_read"].items()] + [f"{c}: no rows" for c in missing]
            + [f"{c}: {m}" for c, ms in result["missing_processes"].items() for m in ms]), file=sys.stderr)
    if a.figures:
        result["figures"] = figures(result, a.figures, ", ".join(a.copies))
    if a.scan:
        result["scan_pooled"] = scan_pool(pooled) if pooled else "not defined: no checkpoint was read"
    return write_result(result, a.out, 3 if result["not_read"] or missing or result["missing_processes"] else 0)


def write_result(result, out_path, code):
    """The result as strict JSON (a non-finite number becomes null and its path is listed), and the line on screen."""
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
    Path(out_path).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f"wrote {out_path} ({len(result['checkpoints']) - len(result['not_read'])} of {len(result['checkpoints'])} "
          "checkpoints read)")
    return code


def main_det(a):
    """--det (spec 9-1 sec. 19): the copies of processes D and N, R-D1 and R-D2' per method and checkpoint."""
    result = dict(inputs=a.copies, det=True, checkpoints={}, not_read={}, processes={}, missing_processes={},
                  job_failures={})
    read, absent_d = {}, {}
    for copy in a.copies:
        checkpoints, procs, job, absent, missing_procs = read_copy(copy, ("D", "N"), None, v3v4_outcome=True)
        result["processes"][copy] = {p: dict(status=v.get("status"), failure_reason=v.get("failure_reason"),
                                             not_run=v.get("not_run") or []) for p, v in procs.items()}
        if missing_procs:
            result["missing_processes"][copy] = missing_procs
        if job:
            result["job_failures"][copy] = job
        for rid, ck in checkpoints.items():
            m = DET_NAME.search(rid)
            reasons = job + ck["failures"] + ([] if m else [f"{rid}: not the run name of process D or N"])
            result["checkpoints"][rid] = dict(copy=copy, deterministic=ck["deterministic"],
                                              process=m.group(2) if m else None)
            if not m:
                result["not_read"][rid] = reasons
                continue
            x = read.setdefault((ck["rows"][0]["method"], int(m.group(1))), dict(D=None, N=None, no_D=None, copy=copy))
            if reasons:
                result["not_read"][rid] = reasons
                if m.group(2) == "D":
                    x["no_D"] = f"no D: D not read ({'; '.join(reasons)})"
            else:
                x[m.group(2)] = ck["rows"]
        for ck in absent:
            key = ck["run_id"] or f"{ck['path']} (process {ck['process']}, {copy})"
            result["checkpoints"][key] = dict(copy=copy, deterministic=ck["deterministic"], process=ck["process"],
                                              path=ck["path"])
            result["not_read"][key] = [ck["reason"]]
            if ck["process"] == "D":  # the reason goes with N's rows of the same update
                u = STEP.search(ck["path"] or "") or DET_NAME.search(ck["run_id"] or "")
                if u:
                    absent_d[(copy, int(u.group(1)))] = f"no D: {ck['reason']}"
        for (method, u), x in read.items():
            if x["copy"] == copy and x["D"] is None and x["no_D"] is None and (copy, u) in absent_d:
                x["no_D"] = absent_d[(copy, u)]
    for x in read.values():
        if x["D"] is None and x["no_D"] is None:
            x["no_D"] = "no D: process D has no rows of this checkpoint"
    result.update(det_analysis(read))
    if result["not_read"] or result["missing_processes"]:
        print("NOT READ (failed checks or no rows; these are not read):\n  " + "\n  ".join(
            [f"{rid}: {'; '.join(r)}" for rid, r in result["not_read"].items()]
            + [f"{c}: {m}" for c, ms in result["missing_processes"].items() for m in ms]), file=sys.stderr)
    bad = (result["not_read"] or result["missing_processes"]
           or any("no rows" in j for j in result["job_failures"].values()))
    return write_result(result, a.out, 3 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
