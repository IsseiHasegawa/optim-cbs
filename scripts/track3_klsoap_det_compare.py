"""exp03 stream K stage 0, run 3 (spec 12-2 sec. 8, todo/todo10.md stage 0, "run 3の規則" 1-5 with 3a and 3b, stream K
decision 6-3 and revision R5, K-a, K-b): the comparison of the det job's four runs, inside the job (the observation
saves are on the node's local disk and go with it).

    python scripts/track3_klsoap_det_compare.py <det job dir> --first --out <det job dir>/det_compare_first.json
    python scripts/track3_klsoap_det_compare.py <det job dir> --out <det job dir>/det_compare.json \
        [--ledger-dir <dir> --job-id <job>]

<det job dir>/<role>/ for det-orig1, det-copy, det-orig2 and det-orig3 hold logs/*.txt and probe (a symbolic link to
the observation saves s%06d.pt on $LOCAL); det-copy also sweep/ and ckpt/ (the copy's saves step%06d.pt and
step%06d_min.pt at s = 1, 2 and 125).
--first, right after det-copy and before det-orig2 (S8: the results are on Ocean before a time limit can cut the job):
  scripts/track3_probe_compare.py, unchanged, on (det-orig1, det-copy) with --check-records into
  <det job dir>/compare_orig1_copy.json; and own_vs_obs (sec. 8.2 item 5): every parameter and every state (KLSOAPH's
  and the auxiliary AdamW's) of the copy's save step%06d.pt equal to the observation save s%06d.pt of det-copy bit for
  bit, matched by the parameter names in #19's optimizer order (KLSOAPH's params sorted by size, #19 line 275, shapes
  checked); and the smallest save's weights, Q, exp_avg_sq and step (eps and beta1 ==) equal to the whole state's.
The rest, after det-orig3: track3_probe_compare.py on (det-orig1, det-orig2) and (det-orig1, det-orig3) into
  compare_orig1_orig2.json and compare_orig1_orig3.json; at each s the relative difference D_s of each run against
  det-orig1 (sec. 8.3: d = max|a - b| / max|b| in float64, max|a - b| when max|b| = 0, infinity for another shape,
  dtype or key, a number not ==, or a NaN or Inf not bitwise equal; D_s the largest d over every item, and D_s,tau
  over the items of one kind tau); the val losses at s = 0, 125 and 250 as the logs' 5-digit strings in units of
  1e-5; and the verdict of sec. 8.4:
    det-orig1 not usable (complete, the 8 saves, probe_meta.json stopped_at 250): undetermined, incomplete;
    1. (det-orig1, det-copy) passes with --check-records and the val losses compared at exactly 0, 125 and 250: pass,
       bitwise;
    2. otherwise, if (det-orig1, det-orig2) and (det-orig1, det-orig3) both pass: fail, bitwise;
    3. otherwise tolerance: det-orig2 or det-orig3 not usable: undetermined, incomplete; a D_s of det-orig2 or
       det-orig3 not finite, or a threshold 2 max(D_s,tau(orig2), D_s,tau(orig3)) above 0.1: undetermined, value;
       else pass when at every s and kind D_s,tau(copy) <= the threshold, the group settings at s = 0 are the same, the
       records and saves are in the window (--check-records) and at s = 0, 125 and 250
       |v_copy - v_orig1| <= max(2 max(|v_orig2 - v_orig1|, |v_orig3 - v_orig1|), 1); fail otherwise.
  own_vs_obs is reported and never enters the verdict (sec. 8.4 item 7).
The kinds tau: parameter, exp_avg, exp_avg_sq, Q_GG_eigen_sqrt_inv (KLSOAPH's), adamw_state (the auxiliary AdamW's) and
klsoaph_other (KLSOAPH's numbers step and shampoo_beta, and any other key; see the report of spec 12-2).
The outputs hold, by an allow-list, the verdicts (why: the reasons, under a name that is not a closed field of the
ledger), D_s and D_s,tau with the place of the largest item (optimizer, group, parameter, shape, key), the thresholds
and the val losses; never a tensor value or max|b|.
Exit 0: the output was written (pass, fail or undetermined; own_vs_obs pass or fail); 2: an input is missing or has
another form, an output exists, or track3_probe_compare.py ended with 2 or more.
"""
import argparse
import json
import math
import re
import sys
import textwrap
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_probe_compare as PC  # noqa: E402

REPO = HERE.parent
ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_19_klsoap_h.py"
ROLES = ("det-orig1", "det-copy", "det-orig2", "det-orig3")
PROBE_STEPS, PROBE_STOP = (0, 1, 2, 3, 10, 50, 125, 250), 250  # track3_probe.py's defaults
OWN_STEPS = (1, 2, 125)  # det-copy's SWEEP_SAVE_STEPS
VAL_STEPS = (0, 125, 250)
THRESHOLD_FACTOR = 2  # stream K revision R5: two pairs of the original only
CEILING = 0.1  # sec. 8.4 item 5 (P1, Q2)
KINDS = ("parameter", "exp_avg", "exp_avg_sq", "Q_GG_eigen_sqrt_inv", "adamw_state", "klsoaph_other")
FIRST = "det_compare_first.json"
CMP = dict(orig1_copy="compare_orig1_copy.json", orig1_orig2="compare_orig1_orig2.json",
           orig1_orig3="compare_orig1_orig3.json")
VAL = re.compile(r"^([0-9]+)\.([0-9]{5})$")
INF = float("inf")


class Stop(Exception):
    """An input is missing or has another form (exit 2)."""


# ----------------------------------------------------------------------------- the names in #19's optimizer order

def orig_model_meta():
    """#19's GPT (its lines 59-156, taken as text) built on the meta device: names and shapes, no memory."""
    text = ORIG.read_text()
    start = text.index("class RMSNorm")
    end = text.index("########################################\n#              Optimizer")
    ns = dict(torch=torch, Tensor=Tensor, nn=nn, F=F)
    exec(compile(textwrap.dedent(text[start:end]), str(ORIG), "exec"), ns)
    with torch.device("meta"):
        return ns["GPT"](vocab_size=50304, num_layers=12, model_dim=768)


def optimizer_names(model):
    """[[names of each param group] per optimizer] in #19's order (its lines 392-404 build them; the copy's D7 keeps
    them): AdamW's embedding, head and every parameter with ndim < 2, then the four KLSOAPH of qkv, mlp.fc, attn.proj
    and mlp.proj, each list sorted by torch.Size descending as KLSOAPH does (#19 line 275; a stable sort)."""
    named = list(model.named_parameters())
    block = [(n, p) for n, p in named if n.startswith("blocks.") and p.ndim >= 2]

    def kl(*suffixes):
        chosen = [(n, p) for n, p in block if n.endswith(suffixes)]
        return [[n for n, _ in sorted(chosen, key=lambda x: x[1].size(), reverse=True)]]
    return [[["embed.weight"], ["proj.weight"], [n for n, p in named if p.ndim < 2]],
            kl(".attn.q.weight", ".attn.k.weight", ".attn.v.weight"), kl(".mlp.fc.weight"), kl(".attn.proj.weight"),
            kl(".mlp.proj.weight")]


# ----------------------------------------------------------------------------- items and their differences (sec. 8.3)

def kind_of(cls, key):
    if key is None:
        return "parameter"
    if cls == "AdamW":
        return "adamw_state"
    if key in ("exp_avg", "exp_avg_sq"):
        return key
    if key in ("Q", "GG", "eigen_sqrt_inv"):
        return "Q_GG_eigen_sqrt_inv"
    return "klsoaph_other"


def items(save):
    """{place: (kind, value)} of an observation save: every parameter, and every state entry, a list (Q, GG,
    eigen_sqrt_inv) element by element. place = (optimizer, group, parameter, key or None, index or None)."""
    out = {}
    for oi, opt in enumerate(save["optimizers"]):
        for gi, g in enumerate(opt["groups"]):
            for pi, p in enumerate(g["params"]):
                out[(oi, gi, pi, None, None)] = ("parameter", p)
                for key, v in g["state"][pi].items():
                    kind = kind_of(opt["cls"], key)
                    if isinstance(v, (list, tuple)):
                        for j, x in enumerate(v):
                            out[(oi, gi, pi, key, j)] = (kind, x)
                    else:
                        out[(oi, gi, pi, key, None)] = (kind, v)
    return out


def same_bytes(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def d_item(a, b):
    """d of one item, a of the run compared, b of det-orig1 (sec. 8.3)."""
    if isinstance(a, Tensor) or isinstance(b, Tensor):
        if not (isinstance(a, Tensor) and isinstance(b, Tensor)) or a.shape != b.shape or a.dtype != b.dtype:
            return INF
        if same_bytes(a, b):
            return 0.0
        a64, b64 = a.detach().to(torch.float64), b.detach().to(torch.float64)
        if not (bool(torch.isfinite(a64).all()) and bool(torch.isfinite(b64).all())):
            return INF
        diff = float((a64 - b64).abs().max()) if a64.numel() else 0.0
        top = float(b64.abs().max()) if b64.numel() else 0.0
        return diff / top if top != 0 else diff
    return 0.0 if a == b else INF


def save_difference(sa, sb):
    """D_s, D_s,tau and the place of the largest item, of save sa against det-orig1's sb."""
    if sa is None:
        return dict(all=INF, by_kind={k: INF for k in KINDS}, where=dict(missing="the save is missing"))
    ia, ib = items(sa), items(sb)
    shape_a = [[(o["cls"], len(g["params"])) for g in o["groups"]] for o in sa["optimizers"]]
    shape_b = [[(o["cls"], len(g["params"])) for g in o["groups"]] for o in sb["optimizers"]]
    if shape_a != shape_b:
        return dict(all=INF, by_kind={k: INF for k in KINDS}, where=dict(structure="the optimizers differ"))
    by = {k: 0.0 for k in KINDS}
    top, where = 0.0, None
    for place in sorted(set(ia) | set(ib), key=lambda x: tuple("" if v is None else str(v) for v in x)):
        if place not in ia or place not in ib:
            kind, d = (ia.get(place) or ib.get(place))[0], INF
            value = (ia.get(place) or ib.get(place))[1]
        else:
            kind, d = ia[place][0], d_item(ia[place][1], ib[place][1])
            value = ib[place][1]
        by[kind] = max(by[kind], d)
        if where is None or d > top:
            top = d
            oi, gi, pi, key, j = place
            where = dict(optimizer=oi, group=gi, param=pi, key=key, index=j,
                         shape=list(value.shape) if isinstance(value, Tensor) else None)
    return dict(all=max(by.values()), by_kind=by, where=where)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True) if Path(path).is_file() else None


def differences(job, others=("det-copy", "det-orig2", "det-orig3")):
    """{role: {s: save_difference}} against det-orig1 at each s of PROBE_STEPS (det-orig1's save read once per s)."""
    out = {r: {} for r in others}
    for s in PROBE_STEPS:
        base = load(Path(job) / "det-orig1" / "probe" / f"s{s:06d}.pt")
        for r in others:
            if base is None:
                out[r][s] = dict(all=INF, by_kind={k: INF for k in KINDS}, where=dict(missing="det-orig1's save"))
                continue
            other = load(Path(job) / r / "probe" / f"s{s:06d}.pt")
            out[r][s] = save_difference(other, base)
            del other
        del base
    return out


# ----------------------------------------------------------------------------- own_vs_obs (sec. 8.2 item 5)

def same_value(a, b):
    if isinstance(a, Tensor) or isinstance(b, Tensor):
        return isinstance(a, Tensor) and isinstance(b, Tensor) and same_bytes(a, b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(same_value(x, y) for x, y in zip(a, b)))
    return a == b


def full_places(full, names):
    """{name: (optimizer, group, the whole state's index)} of a whole save (Recorder.save's optimizers' state_dict) by
    #19's optimizer order."""
    where = {}
    for oi, groups in enumerate(names):
        if oi >= len(full["optimizers"]):
            break
        sd = full["optimizers"][oi]
        for gi, want in enumerate(groups):
            if gi >= len(sd["param_groups"]):
                break
            for name, idx in zip(want, sd["param_groups"][gi]["params"]):
                where[name] = (oi, gi, idx)
    return where


def min_vs_full(full, small, names):
    """(items compared, [mismatch places]): the smallest set's weights, Q, exp_avg_sq and step bit for bit (numbers ==,
    eps and beta1 against the group) against the whole state of the same s (stream K decision 5-2)."""
    bad, n = [], 0
    if sorted(small["model"]) != sorted(full["model"]):
        bad.append(dict(place="the smallest save's model keys"))
    for key in sorted(set(small["model"]) & set(full["model"])):
        n += 1
        if not same_bytes(small["model"][key], full["model"][key]):
            bad.append(dict(place=f"the smallest save's weight {key}"))
    where = full_places(full, names)
    for m in small["matrices"]:
        if m["name"] not in where:
            bad.append(dict(place=f"the smallest save's matrix {m['name']} is not KLSOAPH's"))
            continue
        oi, gi, idx = where[m["name"]]
        st, g = full["optimizers"][oi]["state"].get(idx, {}), full["optimizers"][oi]["param_groups"][gi]
        n += 3
        checks = (("Q", same_value(m["Q"], st.get("Q"))),
                  ("exp_avg_sq", same_value(m["exp_avg_sq"], st.get("exp_avg_sq"))),
                  ("step", m["step"] == st.get("step")), ("eps", m["eps"] == g.get("eps")),
                  ("beta1", m["beta1"] == g.get("beta1")))
        bad += [dict(place=f"the smallest save's {key} of {m['name']}") for key, ok in checks if not ok]
    return n, bad


def own_step(full, small, obs, names):
    """(tensors compared, [mismatches as places]) of one s: the copy's whole state against the observation save, and
    the smallest set against the whole state."""
    bad, n = [], 0
    opts = obs.get("optimizers") or []
    if [len(o["groups"]) for o in opts] != [len(g) for g in names] or len(full["optimizers"]) != len(opts):
        return 0, [dict(place="the optimizers or their groups differ from #19's")]
    for oi, (o, groups) in enumerate(zip(opts, names)):
        sd = full["optimizers"][oi]
        for gi, (g, want) in enumerate(zip(o["groups"], groups)):
            ids = sd["param_groups"][gi]["params"]
            if len(g["params"]) != len(want) or len(ids) != len(want):
                bad.append(dict(place=f"optimizer {oi} group {gi}: {len(g['params'])} parameters, {len(want)} "
                                      "expected"))
                continue
            for pi, name in enumerate(want):
                p = full["model"].get(name)
                if p is None or list(p.shape) != g["shapes"][pi]:
                    bad.append(dict(place=f"optimizer {oi} group {gi} parameter {pi} ({name}): shape"))
                    continue
                n += 1
                if not same_bytes(p, g["params"][pi]):
                    bad.append(dict(place=f"optimizer {oi} group {gi} parameter {pi} ({name})"))
                st_obs, st_full = g["state"][pi], sd["state"].get(ids[pi], {})
                if sorted(st_obs) != sorted(st_full):
                    bad.append(dict(place=f"optimizer {oi} group {gi} parameter {pi} ({name}): state keys"))
                    continue
                for key in sorted(st_obs):
                    n += 1
                    if not same_value(st_full[key], st_obs[key]):
                        bad.append(dict(place=f"optimizer {oi} group {gi} parameter {pi} ({name}): state {key}"))
    if small is None:
        return n, bad + [dict(place="the smallest save is missing")]
    more, wrong = min_vs_full(full, small, names)
    return n + more, bad + wrong


def own_vs_obs(copy_dir, names, steps=OWN_STEPS):
    copy_dir = Path(copy_dir)
    per = []
    for s in steps:
        full = load(copy_dir / "ckpt" / f"step{s:06d}.pt")
        small = load(copy_dir / "ckpt" / f"step{s:06d}_min.pt")
        obs = load(copy_dir / "probe" / f"s{s:06d}.pt")
        if full is None or obs is None:
            per.append(dict(s=s, tensors=0, ok=False, mismatches=1,
                            first=dict(place="the copy's save or the observation save is missing")))
            continue
        if full.get("step") != s or obs.get("s") != s or (small is not None and small.get("step") != s):
            per.append(dict(s=s, tensors=0, ok=False, mismatches=1, first=dict(place="the saves' step")))
            continue
        n, bad = own_step(full, small, obs, names)
        per.append(dict(s=s, tensors=n, ok=not bad, mismatches=len(bad), first=bad[0] if bad else None))
        del full, small, obs
    return ("pass" if per and all(p["ok"] for p in per) else "fail"), per


# ----------------------------------------------------------------------------- usable runs and val losses

def val_units(run_dir):
    """{step: val loss in units of 1e-5} of the run's one Track 3 log (the 5-digit strings), or {} and the problem."""
    strings, _, problem = PC.val_strings(run_dir)
    out = {}
    for s, text in strings.items():
        m = VAL.match(text)
        if m:
            out[s] = int(m[1]) * 100000 + int(m[2])
    return out, problem


def usable(run_dir, ledger=None):
    """(usable, why): sec. 8.4 item 4: complete (its ledger, when one is given), the 8 observation saves, probe_meta's
    stopped_at 250 and the val losses of 0, 125 and 250 in its log."""
    probe = Path(run_dir) / "probe"
    why = []
    saved = sorted(int(p.name[1:7]) for p in probe.glob("s[0-9][0-9][0-9][0-9][0-9][0-9].pt")) if probe.is_dir() else []
    if saved != list(PROBE_STEPS):
        why.append(f"saves {saved}")
    try:
        stopped = json.loads((probe / "probe_meta.json").read_text()).get("stopped_at")
    except (OSError, ValueError):
        stopped = None
    if stopped != PROBE_STOP:
        why.append(f"probe_meta.json stopped_at {stopped}")
    vals, problem = val_units(run_dir)
    if problem or any(s not in vals for s in VAL_STEPS):
        why.append("the log has no val loss at 0, 125 and 250")
    if ledger is not None and ledger.get("status") != "complete":
        why.append(f"ledger status {ledger.get('status')}")
    return not why, why


# ----------------------------------------------------------------------------- the stages

def run_compare(job, a, b, name, records):
    out = Path(job) / name
    args = [str(Path(job) / a), str(Path(job) / b), "--out", str(out)] + (["--check-records"] if records else [])
    code = PC.main(args)
    if code >= 2:
        raise Stop(f"track3_probe_compare.py {a} {b} ended with {code}")
    return code, json.loads(out.read_text())


def compare_summary(code, out):
    """The open parts of a track3_probe_compare.py output."""
    first = out.get("first_difference") or {}
    val = out.get("val_loss") or {}
    rec = out.get("records_b")
    return dict(exit=code, verdict=out.get("verdict"), differing_total=out.get("differing_total"),
                first_difference_s=first.get("s"), config_s0_same=out.get("config_s0_differences") == [],
                val_common_steps=val.get("common_steps"), val_differing_steps=val.get("differing_steps"),
                records_ok=None if rec is None else rec.get("ok") is True)


def first_stage(job):
    job = Path(job)
    if not all((job / r).is_dir() for r in ("det-orig1", "det-copy")):
        raise Stop("det-orig1 or det-copy has no run directory")
    code, out = run_compare(job, "det-orig1", "det-copy", CMP["orig1_copy"], True)
    verdict, per = own_vs_obs(job / "det-copy", optimizer_names(orig_model_meta()))
    return dict(stage="first", job_dir=str(job), compare_orig1_copy=dict(path=str(job / CMP["orig1_copy"]),
                                                                         **compare_summary(code, out)),
                own_vs_obs=verdict, own_vs_obs_steps=per)


def number(x):
    """A difference for JSON: infinity is written as the text "inf"."""
    return "inf" if x == INF else x


def judge(first, cmp2, cmp3, use, diffs, vals):
    """The verdict of sec. 8.4 from the parts (each a summary or a value, never a tensor): first the --first output,
    cmp2 and cmp3 the summaries of (det-orig1, det-orig2) and (det-orig1, det-orig3), use {role: (usable, why)},
    diffs {role: {s: save_difference}}, vals {role: {step: units}}. Returns (verdict, mode, undetermined kind, reasons,
    thresholds)."""
    c1 = first["compare_orig1_copy"]
    if not use["det-orig1"][0]:
        return "undetermined", None, "incomplete", [f"det-orig1 is not usable: {'; '.join(use['det-orig1'][1])}"], {}
    if c1["verdict"] == "pass" and c1["val_common_steps"] == list(VAL_STEPS):
        return "pass", "bitwise", None, ["the copy equals det-orig1 bit for bit"], {}
    if cmp2["verdict"] == "pass" and cmp3["verdict"] == "pass":
        return "fail", "bitwise", None, ["#19 repeats bit for bit and the copy differs"], {}
    unusable = [r for r in ("det-orig2", "det-orig3") if not use[r][0]]
    if unusable:
        return "undetermined", "tolerance", "incomplete", [
            f"{r} is not usable: {'; '.join(use[r][1])}" for r in unusable], {}
    thresholds, reasons = {}, []
    for s in PROBE_STEPS:
        o2, o3 = diffs["det-orig2"][s], diffs["det-orig3"][s]
        if not (math.isfinite(o2["all"]) and math.isfinite(o3["all"])):
            reasons.append(f"D_s of the originals is not finite at s = {s}")
        thresholds[s] = {k: THRESHOLD_FACTOR * max(o2["by_kind"][k], o3["by_kind"][k]) for k in KINDS}
    if reasons:
        return "undetermined", "tolerance", "value", reasons, thresholds
    over = [(s, k) for s in PROBE_STEPS for k in KINDS if thresholds[s][k] > CEILING]
    if over:
        return "undetermined", "tolerance", "value", [
            f"the threshold of {k} at s = {s} is above {CEILING}" for s, k in over], thresholds
    for s in PROBE_STEPS:
        for k in KINDS:
            if not diffs["det-copy"][s]["by_kind"][k] <= thresholds[s][k]:
                reasons.append(f"D_s,tau of the copy above the threshold at s = {s} for {k}")
    if not c1["config_s0_same"]:
        reasons.append("the group settings at s = 0 differ")
    if c1["records_ok"] is not True:
        reasons.append("the copy's records and saves are not in the window (--check-records)")
    o1 = vals["det-orig1"]
    for s in VAL_STEPS:
        v = [vals[r].get(s) for r in ("det-copy", "det-orig2", "det-orig3")]
        if v[0] is None:
            reasons.append(f"the copy has no val loss at {s}")
            continue
        allowed = max(THRESHOLD_FACTOR * max(abs(v[1] - o1[s]), abs(v[2] - o1[s])), 1)
        if abs(v[0] - o1[s]) > allowed:
            reasons.append(f"the copy's val loss at {s} is {abs(v[0] - o1[s])} x 1e-5 from det-orig1's, at most "
                           f"{allowed} allowed")
    if reasons:
        return "fail", "tolerance", None, reasons, thresholds
    return "pass", "tolerance", None, ["within the spread of #19 against itself"], thresholds


def final_stage(job, ledgers=None):
    job = Path(job)
    try:
        first = json.loads((job / FIRST).read_text())
    except (OSError, ValueError) as e:
        raise Stop(f"{FIRST} cannot be read ({type(e).__name__}): the first stage did not end") from None
    # A role that never started has no directory: no saves, no log, so it is not usable (sec. 8.4 item 4).
    code2, out2 = run_compare(job, "det-orig1", "det-orig2", CMP["orig1_orig2"], False)
    code3, out3 = run_compare(job, "det-orig1", "det-orig3", CMP["orig1_orig3"], False)
    cmp2, cmp3 = compare_summary(code2, out2), compare_summary(code3, out3)
    use = {r: usable(job / r, None if ledgers is None else ledgers.get(r, {})) for r in ("det-orig1", "det-orig2",
                                                                                          "det-orig3")}
    vals = {r: val_units(job / r)[0] for r in ROLES}
    diffs = differences(job)
    verdict, mode, kind, reasons, thresholds = judge(first, cmp2, cmp3, use, diffs, vals)
    return dict(
        stage="final", job_dir=str(job), verdict=verdict, mode=mode, undetermined_kind=kind, why=reasons,
        own_vs_obs=first.get("own_vs_obs"), compare_orig1_copy=first["compare_orig1_copy"],
        compare_orig1_orig2=dict(path=str(job / CMP["orig1_orig2"]), **cmp2),
        compare_orig1_orig3=dict(path=str(job / CMP["orig1_orig3"]), **cmp3),
        usable={r: dict(usable=u, why=w) for r, (u, w) in use.items()},
        D={r: {str(s): dict(all=number(d["all"]), by_kind={k: number(v) for k, v in d["by_kind"].items()},
                            where=d["where"]) for s, d in per.items()} for r, per in diffs.items()},
        thresholds={str(s): {k: number(v) for k, v in t.items()} for s, t in thresholds.items()},
        val_loss_units={r: {str(s): v for s, v in vals[r].items() if s in VAL_STEPS} for r in ROLES})


def ledgers_of(ledger_dir, job):
    """{role: ledger} of the det job (track3_klsoap_ledger's file names)."""
    import track3_klsoap_ledger as KL
    out = {}
    for r in ROLES:
        path = Path(ledger_dir) / f"{KL.run_id(r, job)}.json"
        if path.is_file():
            out[r] = json.loads(path.read_text())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--ledger-dir")
    ap.add_argument("--job-id")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not replaced", file=sys.stderr)
        return 2
    if args.first and out.name != FIRST:
        print(f"ERROR: the first stage writes {FIRST} (the rest reads it there), not {out.name}", file=sys.stderr)
        return 2
    try:
        if args.first:
            result = first_stage(args.job_dir)
        else:
            if bool(args.ledger_dir) != bool(args.job_id):
                raise Stop("--ledger-dir and --job-id go together")
            result = final_stage(args.job_dir, ledgers_of(args.ledger_dir, args.job_id) if args.ledger_dir else None)
    except Stop as e:
        print(f"det_compare: STOP: {e}", file=sys.stderr)
        return 2
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1, allow_nan=False) + "\n")
    if args.first:
        c = result["compare_orig1_copy"]
        print(f"det_compare first: (det-orig1, det-copy) {c['verdict']}, own_vs_obs {result['own_vs_obs']} -> {out}")
    else:
        print(f"det_compare: {result['verdict']}" + (f" ({result['mode']})" if result["mode"] else "")
              + (f", undetermined {result['undetermined_kind']}" if result["undetermined_kind"] else "")
              + f"; own_vs_obs {result['own_vs_obs']}; {'; '.join(result['why'])} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
