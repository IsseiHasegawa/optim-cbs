"""exp03 stream K stage 0, the connection (spec 12-2 sec. 9, stream K decisions 6 and 5-2, K-c, todo/todo10.md stage 0
"つながりの比べ方"): det-copy's in-training records at s = 1, 2 and 125 computed again from its saves along the same
path, and compared by the table of todo10.md.

    cd <work dir with data/fineweb10B> && CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        python scripts/track3_klsoap_recheck.py --ledger <det-copy's ledger> --out <new dir>

Inputs, found through det-copy's ledger: the copy's saves ckpt/step%06d.pt (their SHA-256 against the ledger's save
lines) and step%06d_min.pt (against the save_min rows of cbs_events.jsonl), cbs_probe.jsonl, cbs_train.jsonl,
cbs_unorm.jsonl, cbs_composite.jsonl, cbs_events.jsonl and metrics.jsonl; the det comparison's own_vs_obs must be pass
(sec. 8.4 item 7).
The environment is det-copy's: CUBLAS_WORKSPACE_CONFIG=:4096:8, torch.use_deterministic_algorithms(True,
warn_only=False), KLSOAPH_CBS_DETERMINISM as det-copy's ledger gives it, and track3_sweep_common.backend_settings()
equal to det-copy's. The model is track3_gns_probe.GPT (#19 lines 59-156 are in that file as the same text; checked
here), model.compile(dynamic=False), model.train(). The optimizers are the copy's (its optimizer functions and KLSOAPH
taken from the copy as text, and the text from _symmetrize to KLSOAPH checked equal to #19's; its "create the
optimizer(s)" lines with det-copy's table row), with each save's state loaded; the hooks are track3_sweep19_cbs.Hooks
themselves, with det-copy's KLSOAPH_* settings, so that every row is made by the code and in the order of training.
For s = 1, 2 and 125 in order (one Hooks, so one Alg1Tracker per source kept across the three points, as in training):
  1. the whole save into the model and the optimizers; every p.grad None;
  2. the smallest set against the whole state, bit for bit (stream K decision 5-2);
  3. the probe: Hooks.before_step(s) (probe_data, KLSums, probe_grads, feed, klsoap_estimates, radial_terms); each
     microbatch's gradients also go into a KLSums of the smallest set's states, whose klsoap_estimates and
     radial_terms must be == the whole state's; zero_grad;
  4. the training batch at data_position(plan, s) by the copy's loader rule, Hooks.begin_microbatches (its SHA-256
     against det-copy's train_batch row), the 64-sequence microbatches with Hooks.after_microbatch after each backward,
     at s = 125 the squared gradient norm of each group as the Recorder takes it (against metrics.jsonl's batch_sqsum),
     and Hooks.before_opt_step;
  5. u_norm as spec 12-1 test 11: per matrix, klsoap_direction on a deep copy of its state with p.grad and the group's
     beta1, beta2 and eps, p_norm = param.norm() and u_norm = update.norm() given to UNORM as scale_invariant_update_
     gives them (#19 line 476's all_reduce is a SUM at world size 1, so p.grad is the training's);
  6. Hooks.after_opt_step(s): cbs_unorm, cbs_train and the two composites with their Algorithm 1 updates; zero_grad.
The comparison is the table of todo10.md (sec. 9.4, FIELDS below): exact items, class 1 (relative 1e-4), class 2
(|difference| <= 1e-4 x the scale of the in-training row) and class 3 (recorded only); the near-zero exception excuses
what a variant's m decides when |m| <= 1e-4 (sig + num / B) in either row; a path outside the table is unclassified
(a fail). recheck.json gives per point and kind only the pass or fail of each class, the largest normalised difference
of classes 1 and 2 and the unclassified paths, and per s whether the smallest set equals the whole state, never a
value; the rows computed again, the excused counts and class 3's differences go to <out>/closed/ and
<out>/closed_recheck.tgz (S4), whose SHA-256 recheck.json gives.
Exit 0: pass; 1: fail; 2: an input is missing or has another form, a SHA-256 differs, own_vs_obs is not pass, the
environment differs (stop_kind input, own_vs_obs or environment), or a recomputed probe or microbatch row has no
estimates (stop_kind recomputed_invalid).
"""
import argparse
import contextlib
import copy
import json
import math
import os
import re
import socket
import sys
import tarfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_klsoap_composite as KC  # noqa: E402
import track3_klsoap_det_compare as DC  # noqa: E402
import track3_klsoap_hparams as HP  # noqa: E402
import track3_sweep19_cbs as C  # noqa: E402
import track3_sweep_common as sweep  # noqa: E402

REPO = HERE.parent
COPY = REPO / "scripts" / "track3_sweep19_tuned.py"
ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_19_klsoap_h.py"
GNS = REPO / "scripts" / "track3_gns_probe.py"
CUBLAS = ":4096:8"
STEPS = (1, 2, 125)  # det-copy's KLSOAPH_CBS_STEPS: points m = 1, 2, 3
SQSUM_STEP = 125  # a record step of the Recorder (a multiple of 25); 1 and 2 are not
TOL = 1e-4
EXACT, C1, C2, C3, NOT = "exact", "class1", "class2", "class3", "not_compared"
VARIANTS = ("P", "I", "E")
SOURCES = ("main", "variants.r_over_u2", "variants.unweighted")  # <src> of the table
HOLDERS = ("estimates",) + SOURCES  # the dicts with R, b, B_seq, ... and variants
KEYS = E.KLSOAP_KEYS
OPT_BANNER = "########################################\n#              Optimizer"
SETUP_BANNER = "########################################\n#                Setup"
FILES = (C.PROBE_FILE, C.TRAIN_FILE, C.UNORM_FILE, C.COMPOSITE_FILE)


class Stop(Exception):
    """The recheck cannot compute or compare (exit 2). kind: input, own_vs_obs or environment."""

    def __init__(self, reason, kind="input"):
        super().__init__(reason)
        self.kind = kind


# ----------------------------------------------------------------------------- the table (sec. 9.4)

def _table():
    """{normalised path: (class, how, scale)}: list indices of matrices, radial and the weights are written []."""
    rules = {}

    def add(paths, cls, how=None, scale=None):
        for p in paths:
            rules[p] = (cls, how, scale)

    add(["kind", "source", "step", "tokens", "m", "block.index", "block.shard", "block.pos", "block.tokens",
         "block.sha256", "R", "b", "mb_seq", "k", "B_probe_seq", "B_probe_tokens", "B_seq", "B_tokens", "lr_mult",
         "beta1", "K", "state_step", "status"], EXACT)
    add(["block.file"], EXACT, "name")  # the file name: the path holds each job's working directory
    add(["reason", "error"], EXACT, "kind")  # null or not (there or not) and the text before the first ':'
    for h in HOLDERS:
        add([f"{h}.{k}" for k in ("R", "b", "B_seq", "B_tokens", "beta1", "K", "kappa_1", "kappa_1_stationary",
                                  "invalid")], EXACT)
        add([f"{h}.invalid_reason"], EXACT, "kind")
        for v in VARIANTS:
            add([f"{h}.variants.{v}.note"], EXACT, "null")
            add([f"{h}.variants.{v}.num", f"{h}.variants.{v}.sig"], C1)
            add([f"{h}.variants.{v}.m"], C2, scale=("m", h, v))
            add([f"{h}.variants.{v}.{x}_{u}" for x in ("b_ph", "k1", "k1_stationary") for u in ("seq", "tokens")], C3)
    add([f"matrices[].{k}" for k in ("name", "shape", "transposed", "step", "eps", "beta1")], EXACT)
    add([f"matrices[].{k}" for k in ("num", "sig", "num_I", "sig_I", "num_E", "sig_E", "p_norm", "u_norm", "c")], C1)
    add(["main.weights[]", "variants.r_over_u2.weights[]"], C1)
    add(["variants.unweighted.weights[]"], EXACT)  # all 1.0
    add(["radial[].sig"], C1)
    add(["radial[].ip_g"], C2, scale=("sqrt", "sig_E"))
    add(["radial[].ip_pg"], C2, scale=("sqrt", "sig_I"))
    add(["radial[].ratio"], C3)
    add(["description.n"], EXACT)
    add([f"description.{k}" for k in ("c_min", "c_max", "c_max_over_min")], C1)
    add([f"alg1.{k}.status" for k in KEYS], EXACT)
    add([f"alg1.{k}.reasons" for k in KEYS], EXACT, "kinds")
    # a holder of the items above that is null instead (alg1 of a composite whose update raised, block of a probe
    # without data): null or not, as the items it would hold
    add(["alg1", "block"], EXACT, "null")
    add([f"alg1.{k}.{x}" for k in KEYS for x in ("n", "m", "N", "M", "b_cand_seq", "b_cand_tokens")], C3)
    return rules


FIELDS = _table()
PREFIXES = (("description.c_median_by_kind.", C1), ("alg1_terms.", C3), ("seconds.", NOT), ("determinism.", NOT))
NOT_COMPARED = ("seconds", "first_call", "determinism")
LISTS = ("matrices", "radial", "main.weights", "variants.r_over_u2.weights", "variants.unweighted.weights")
MISSING = object()


def classify(norm):
    """(class, how, scale) of a normalised path; None if the table has none (an unclassified path)."""
    if norm in FIELDS:
        return FIELDS[norm]
    if norm in NOT_COMPARED:
        return (NOT, None, None)
    for prefix, cls in PREFIXES:
        if norm.startswith(prefix):
            return (cls, None, None)
    return None


def flatten(obj, prefix=""):
    """{path: leaf}: dicts are followed; the lists of LISTS by index; any other list is a leaf."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list) and prefix in LISTS:
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def normalise(path):
    return re.sub(r"\[\d+\]", "[]", path)


def kind_of(text):
    """The text before the first ':'; a value that is not a string is never shown, only its type."""
    if text is None:
        return None
    if not isinstance(text, str):
        return f"<{type(text).__name__}>"
    return text.split(":", 1)[0]


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _get(row, path):
    v = row
    for k in path.split("."):
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def exact_same(how, a, b):
    if a is MISSING or b is MISSING:
        return False  # there in one row only (both missing never comes here)
    if how == "null":
        return (a is None) == (b is None)
    if how == "kind":
        return (a is None) == (b is None) and kind_of(a) == kind_of(b)
    if how == "kinds":
        return isinstance(a, list) and isinstance(b, list) and [kind_of(x) for x in a] == [kind_of(x) for x in b]
    if how == "name":
        return isinstance(a, str) and isinstance(b, str) and Path(a).name == Path(b).name
    if number(a) and number(b):
        return a == b
    return type(a) is type(b) and a == b


def rel_diff(a, b):
    if b == 0:
        return 0.0 if a == 0 else math.inf
    return abs(a - b) / abs(b)


def m_scale(old, holder, v):
    """sig + num / B of the in-training row's variant (B = that dict's B_seq), or None."""
    num, sig = _get(old, f"{holder}.variants.{v}.num"), _get(old, f"{holder}.variants.{v}.sig")
    B = _get(old, f"{holder}.B_seq")
    if not (number(num) and number(sig) and number(B) and B > 0):
        return None
    return sig + num / B


def scale_of(spec, old, path):
    """The class-2 scale of a path from the in-training row (sec. 9.4)."""
    if spec[0] == "m":
        return m_scale(old, spec[1], spec[2])
    l = int(re.search(r"radial\[(\d+)\]", path)[1])
    mats = old.get("matrices")
    x = mats[l].get(spec[1]) if isinstance(mats, list) and l < len(mats) and isinstance(mats[l], dict) else None
    return math.sqrt(x) if number(x) and x >= 0 else None


def near_zero(new, old):
    """{(holder, variant)} whose m is within 1e-4 x (sig + num / B) of 0 in either row (sec. 9.4's exception)."""
    out = set()
    for h in HOLDERS:
        for v in VARIANTS:
            s = m_scale(old, h, v)
            if s is None or not s > 0:
                continue
            for row in (new, old):
                m = _get(row, f"{h}.variants.{v}.m")
                if number(m) and abs(m) <= TOL * s:
                    out.add((h, v))
    return out


def excused_paths(near):
    """The paths whose difference near-zero m excuses: the variant's note; for main's P, which Algorithm 1 and the
    composite's status read, also the statuses and the kinds of the reasons."""
    out = set()
    for h, v in near:
        out.add(f"{h}.variants.{v}.note")
        if (h, v) == ("main", "P"):
            out.update({"status"} | {f"alg1.{k}.status" for k in KEYS} | {f"alg1.{k}.reasons" for k in KEYS})
    return out


def compare_rows(new, old):
    """One recomputed row against the in-training row by the table. Returns the open part (classes, the largest
    normalised differences of classes 1 and 2, unclassified paths) and the closed part (the fields that differ, the
    excused paths, class 3's relative differences)."""
    fn, fo = flatten(new), flatten(old)
    may = excused_paths(near_zero(new, old))
    unclassified, excused, wrong, c3 = set(), set(), set(), {}
    ok = {EXACT: True, C1: True, C2: True}
    top = {C1: None, C2: None}
    for path in sorted(set(fn) | set(fo)):
        norm = normalise(path)
        rule = classify(norm)
        if rule is None:
            unclassified.add(norm)
            continue
        cls, how, scale = rule
        if cls == NOT:
            continue
        a, b = fn.get(path, MISSING), fo.get(path, MISSING)
        if cls == EXACT:
            if not exact_same(how, a, b):
                status_pair = norm != "status" or {a, b} <= {"ok", "no_estimate"}
                if norm in may and status_pair:
                    excused.add(norm)
                else:
                    ok[EXACT] = False
                    wrong.add(norm)
            continue
        if a is MISSING or b is MISSING or a is None or b is None:
            if not (a is None and b is None):
                if cls == C3:
                    c3[norm] = "null differs"
                else:
                    ok[cls] = False
                    wrong.add(norm)
            continue
        if not (number(a) and number(b)):
            if cls != C3:
                ok[cls] = False
                wrong.add(norm)
            continue
        if cls in (C1, C3):
            d = rel_diff(a, b)
        else:
            s = scale_of(scale, old, path)
            d = abs(a - b) / s if s is not None and s > 0 else (0.0 if a == b else math.inf)
        if cls == C3:
            prev = c3.get(norm)
            c3[norm] = d if not isinstance(prev, float) or d > prev else prev
            continue
        top[cls] = d if top[cls] is None or d > top[cls] else top[cls]
        if not d <= TOL:
            ok[cls] = False
            wrong.add(norm)
    return dict(classes=dict(exact=ok[EXACT], class1=ok[C1], class2=ok[C2]), class1_max=top[C1], class2_max=top[C2],
                unclassified=sorted(unclassified)), dict(wrong=sorted(wrong), excused=sorted(excused),
                                                         class3={k: (v if isinstance(v, str) else (
                                                             "inf" if v == math.inf else v)) for k, v in c3.items()})


# ----------------------------------------------------------------------------- the code taken as text

def function_of(path, name, end, **names):
    """A function of a file taken as its text, from 'def name(' up to `end`, run in a namespace of names."""
    text = Path(path).read_text()
    i = text.index(f"def {name}(")
    ns = dict(torch=torch, Tensor=torch.Tensor, Path=Path, **names)
    exec(compile(text[i:text.index(end, i)], str(path), "exec"), ns)
    return ns[name]


def between(path, start, end):
    text = Path(path).read_text()
    i = text.index(start)
    return text[i:text.index(end, i)]


def optimizer_parts():
    """The copy's optimizer functions and KLSOAPH (its D3 scale_invariant_update_ included), after checking that the
    text from _symmetrize to KLSOAPH's end is #19's."""
    if between(COPY, "def _symmetrize", SETUP_BANNER) != between(ORIG, "def _symmetrize", SETUP_BANNER):
        raise Stop("the copy's optimizer functions are not #19's text")
    ns = dict(torch=torch, Tensor=torch.Tensor, dist=torch.distributed, cbs=C)
    exec(compile(between(COPY, "@torch.no_grad()\ndef scale_invariant_update_", SETUP_BANNER), str(COPY), "exec"), ns)
    return ns


def check_gpt_text():
    """#19's lines 59-156 (RMSNorm .. GPT) are in track3_gns_probe.py as the same text (spec 12-2 sec. 9.1)."""
    block = between(ORIG, "class RMSNorm", OPT_BANNER).rstrip("\n#").rstrip()
    if block not in GNS.read_text():
        raise Stop("track3_gns_probe.py does not hold #19's model code")


def build_optimizers(model, parts, row):
    """The copy's optimizers from its "create the optimizer(s)" lines (initial_lr and cooldown_frac included)."""
    ns = dict(model=model, AdamW=torch.optim.AdamW, KLSOAPH=parts["KLSOAPH"], hp=row)
    exec(textwrap.dedent(between(COPY, "    # create the optimizer(s)", "    def set_hparams(step):")), ns)
    return ns["optimizers"]


# ----------------------------------------------------------------------------- computing the points again

class RecheckHooks(C.Hooks):
    """track3_sweep19_cbs.Hooks that also keeps every row and event it writes."""

    def __init__(self, *args, **kw):
        self.kept, self.kept_events = [], []
        super().__init__(*args, **kw)

    def _write(self, name, row):
        self.kept.append((name, row))
        super()._write(name, row)

    def _event(self, row):
        self.kept_events.append(row)
        super()._event(row)


@contextlib.contextmanager
def probe_teed_into(sums_min):
    """While the hooks' probe runs, each microbatch's gradients from probe_grads also go into sums_min, as feed adds a
    group of k = 1 (each gradient / b): the same gradients, so the smallest set's estimates are of the same data."""
    real = P.probe_grads

    def teed(*args, **kw):
        grads = real(*args, **kw)
        try:
            for g in grads:
                sums_min.add_group([x / sums_min.b for x in g])
                yield g
        finally:
            grads.close()

    P.probe_grads = teed
    try:
        yield
    finally:
        P.probe_grads = real


def train_batch(load_shard, plan, s, B, seq_len, device):
    """The training batch of step s as the copy's loader reads it (its lines 50-63): from data_position(plan, s), the
    next shard's start when pos + B + 1 >= its tokens; inputs int32, targets int64."""
    where = sweep.data_position(plan, s)
    tokens, pos = load_shard(Path(where["file"])), where["pos"]
    if pos + B + 1 >= len(tokens):
        tokens, pos = load_shard(Path(plan["shards"][where["shard"] + 1]["file"])), 0
    buf = tokens[pos:][:B + 1]
    inputs = buf[:-1].to(device=device, dtype=torch.int32, non_blocking=True)
    targets = buf[1:].to(device=device, dtype=torch.int64, non_blocking=True)
    return inputs.view(-1, seq_len), targets.view(-1, seq_len)


def group_sqsums(optimizers):
    """{group: float} by the Recorder's own _sqsum (track3_sweep_common), groups named by group_names."""
    names = sweep.group_names(optimizers)
    groups = [(n, g) for row, o in zip(names, optimizers) for n, g in zip(row, o.param_groups)]
    return {k: float(v) for k, v in sweep.Recorder._sqsum(SimpleNamespace(groups=groups)).items()}


def to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x


def recompute(hooks, optimizers, parts, saves, smalls, names, load_shard, plan, *, B, device, steps=STEPS,
              seq_len=E.SEQ, train_mb=E.MBS):
    """Sec. 9.2 steps 1-6 at each s, in order, by the hooks' own code. saves and smalls: {s: the whole save, the
    smallest save} as torch.load gives them. Returns {s: dict(min_full, min_estimates, sqsum)}; the rows are in
    hooks.kept and hooks.kept_events."""
    model = hooks.model
    out = {}
    for s in steps:
        full, small = saves[s], smalls[s]
        model.load_state_dict(full["model"], strict=True)
        for o, sd in zip(optimizers, full["optimizers"]):
            o.load_state_dict(sd)
        held = [n for n, p in model.named_parameters() if p.grad is not None]
        if held:
            raise Stop(f"p.grad is not None before point s = {s} ({len(held)} parameters)")
        n_min, bad_min = DC.min_vs_full(full, small, names)
        if [m["name"] for m in small["matrices"]] != hooks.names:
            raise Stop(f"the smallest save of s = {s} names its matrices in another order than the hooks")
        min_states = [dict(Q=to_device(m["Q"], device), exp_avg_sq=to_device(m["exp_avg_sq"], device), step=m["step"],
                           eps=m["eps"], beta1=m["beta1"]) for m in small["matrices"]]
        R, b = hooks.probe_seqs // hooks.probe_mb_seq, hooks.probe_mb_seq
        sums_min = E.KLSums(min_states, R, b)
        with probe_teed_into(sums_min):
            hooks.before_step(s)
        model.zero_grad(set_to_none=True)
        pend = hooks.pending.get("probe") or {}
        probe_row = next((r for n, r in reversed(hooks.kept) if n == C.PROBE_FILE and r["step"] == s), None)
        same_est = None
        if pend.get("est") is not None and probe_row is not None and sums_min.count == R:
            est_min = E.klsoap_estimates(sums_min, min_states, names=hooks.names)
            radial_min = KC.radial_terms(sums_min, min_states, hooks.params)
            same_est = est_min == pend["est"] and radial_min == probe_row.get("radial")
        inputs, targets = train_batch(load_shard, plan, s, B, seq_len, device)
        n_mb = len(inputs) // train_mb
        hooks.begin_microbatches(s, n_mb, inputs, targets)
        for i in range(n_mb):
            loss = model(inputs[i * train_mb:(i + 1) * train_mb], targets[i * train_mb:(i + 1) * train_mb])
            loss.backward()
            hooks.after_microbatch(i)
        sq = group_sqsums(optimizers) if s == SQSUM_STEP else None
        hooks.before_opt_step(s)
        with torch.no_grad():
            for p in hooks.params:
                opt, group = hooks.where[p]
                update = parts["klsoap_direction"](copy.deepcopy(opt.state[p]), p.grad, group["beta1"],
                                                   group["beta2"], group["eps"])
                C.UNORM.add(p, p.norm(), update.norm())
        hooks.after_opt_step(s)
        model.zero_grad(set_to_none=True)
        out[s] = dict(min_full=dict(items=n_min, same=not bad_min, first=bad_min[0] if bad_min else None),
                      min_estimates=same_est, sqsum=sq)
    return out


# ----------------------------------------------------------------------------- comparing

def round_trip(row):
    """The row as JSON gives it back (as the in-training rows are read)."""
    return json.loads(json.dumps(row))


def new_rows(hooks):
    """{(kind, step, source): row} of the rows the recheck's hooks wrote."""
    kinds = {C.PROBE_FILE: "cbs_probe", C.TRAIN_FILE: "cbs_train", C.UNORM_FILE: "cbs_unorm",
             C.COMPOSITE_FILE: "cbs_composite"}
    return {(kinds[n], r["step"], r.get("source") if n == C.COMPOSITE_FILE else None): round_trip(r)
            for n, r in hooks.kept}


def compare_all(new, old, new_sha, old_sha, sqsum_ref, extra, steps=STEPS):
    """Per point and kind: compare_rows; the train points with the batch's SHA-256 and, at SQSUM_STEP, batch_sqsum
    (class 1; bitwise equal recorded); per s the smallest set against the whole state (exact items)."""
    points, closed = [], []
    for s in steps:
        for key in (("cbs_probe", s, None), ("cbs_train", s, None), ("cbs_unorm", s, None),
                    ("cbs_composite", s, "probe"), ("cbs_composite", s, "train")):
            kind, _, source = key
            if key not in new:
                res, hidden = dict(classes=dict(exact=False, class1=False, class2=False), class1_max=None,
                                   class2_max=None, unclassified=[]), dict(wrong=["the row was not computed"])
            else:
                res, hidden = compare_rows(new[key], old[key])
            res.update(kind=kind, step=s, source=source,
                       recomputed_has_estimates=(isinstance(new.get(key, {}).get("estimates"), dict)
                                                 if kind in ("cbs_probe", "cbs_train") else None))
            if kind == "cbs_train":
                items = dict(batch_sha256=new_sha.get(s) is not None and new_sha.get(s) == old_sha.get(s))
                res["classes"]["exact"] = res["classes"]["exact"] and items["batch_sha256"]
                if s == SQSUM_STEP:
                    got, ref = extra[s]["sqsum"] or {}, sqsum_ref or {}
                    rel = [rel_diff(got[g], ref[g]) if number(got.get(g)) and number(ref.get(g)) else math.inf
                           for g in sorted(set(got) | set(ref))]
                    worst = max(rel) if rel else math.inf
                    items.update(batch_sqsum_class1=worst <= TOL, batch_sqsum_bitwise=bool(got) and got == ref)
                    res["classes"]["class1"] = res["classes"]["class1"] and items["batch_sqsum_class1"]
                    res["class1_max"] = worst if res["class1_max"] is None else max(res["class1_max"], worst)
                res["exact_items"] = items
            if kind == "cbs_probe":
                items = dict(min_full_same=extra[s]["min_full"]["same"], min_estimates_same=extra[s]["min_estimates"])
                res["exact_items"] = items
                res["classes"]["exact"] = res["classes"]["exact"] and items["min_full_same"] and \
                    items["min_estimates_same"] is True
            points.append(res)
            closed.append(dict(kind=kind, step=s, source=source, **hidden))
    return points, closed


def verdict_of(points):
    """pass iff every point's exact items, class 1 and class 2 pass and no path is unclassified."""
    ok = bool(points) and all(all(p["classes"].values()) and not p["unclassified"] for p in points)
    c1 = [p["class1_max"] for p in points if p["class1_max"] is not None]
    c2 = [p["class2_max"] for p in points if p["class2_max"] is not None]
    summary = dict(exact=all(p["classes"]["exact"] for p in points), class1=all(p["classes"]["class1"] for p in points),
                   class2=all(p["classes"]["class2"] for p in points),
                   class1_max=("inf" if c1 and max(c1) == math.inf else max(c1)) if c1 else None,
                   class2_max=("inf" if c2 and max(c2) == math.inf else max(c2)) if c2 else None,
                   n_unclassified=sum(len(p["unclassified"]) for p in points),
                   min_full_same=all(p["exact_items"]["min_full_same"] and p["exact_items"]["min_estimates_same"]
                                     is True for p in points if p["kind"] == "cbs_probe"),
                   points=len(points))
    return ("pass" if ok else "fail"), summary


def open_numbers(points):
    """The points for recheck.json, infinity written as "inf"."""
    for p in points:
        for k in ("class1_max", "class2_max"):
            if p[k] == math.inf:
                p[k] = "inf"
    return points


def finish_result(result, points):
    """verdict, summary and exit: 0 pass, 1 fail; 2 when a recomputed probe or microbatch row has no estimates (its
    computation did not end)."""
    verdict, summary = verdict_of(points)
    unfinished = [dict(kind=p["kind"], step=p["step"]) for p in points if p["recomputed_has_estimates"] is False]
    result.update(points=open_numbers(points), summary=summary, recomputed_without_estimates=unfinished)
    if unfinished:
        result.update(exit=2, verdict=None, verdict_if_compared=verdict, stop_kind="recomputed_invalid",
                      stop=f"recomputed rows without estimates (their computation did not end): {unfinished}")
    else:
        result.update(exit=0 if verdict == "pass" else 1, verdict=verdict)
    return result


# ----------------------------------------------------------------------------- inputs and the job

def read_jsonl(path):
    try:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise Stop(f"{Path(path).name} cannot be read ({type(e).__name__})") from None


def inputs(ledger_path):
    """The parent's ledger, its saves and records, after the checks of the inputs (Stop on any)."""
    try:
        rec = json.loads(Path(ledger_path).read_text())
    except (OSError, ValueError) as e:
        raise Stop(f"the ledger {ledger_path} cannot be read ({type(e).__name__})") from None
    if rec.get("role_name") != "det-copy" or rec.get("status") != "complete":
        raise Stop(f"{rec.get('run_id')} is {rec.get('role_name')} {rec.get('status')}, a complete det-copy expected")
    if rec.get("own_vs_obs") != "pass":
        raise Stop(f"the det comparison's own_vs_obs is {rec.get('own_vs_obs')!r}, not pass (sec. 8.4 item 7)",
                   kind="own_vs_obs")
    cfg = rec.get("klsoaph_config") or {}
    if tuple(cfg.get("cbs_steps") or ()) != STEPS:
        raise Stop(f"det-copy's KLSOAPH_CBS_STEPS are {cfg.get('cbs_steps')}, {list(STEPS)} expected")
    sweep_out = Path(rec["sweep_out"])
    events = read_jsonl(sweep_out / "cbs_events.jsonl")
    full_lines = {x.get("step"): x for x in rec.get("saves") or []}
    min_lines = {e.get("step"): e for e in events if e.get("kind") == "save_min"}
    files = {}
    for s in STEPS:
        pair = []
        for lines, what in ((full_lines, "the ledger's save line"), (min_lines, "the save_min row")):
            line = lines.get(s)
            if line is None:
                raise Stop(f"{what} of step {s} is missing")
            path = Path(line["path"])
            if not path.is_file() or sweep.sha256_file(path) != line.get("sha256"):
                raise Stop(f"{path}: missing or its SHA-256 differs from {what}")
            pair.append(path)
        files[s] = tuple(pair)
    old, train_sha, sqsum_ref = records(sweep_out, events)
    return rec, files, old, train_sha, sqsum_ref


def records(sweep_out, events, steps=STEPS, sqsum_step=SQSUM_STEP):
    """(the in-training rows {(kind, step, source): row}, the training batches' SHA-256 {step: sha256}, batch_sqsum of
    sqsum_step) of det-copy's SWEEP_OUT; Stop if a row is missing or doubled."""
    old = {}
    for kind in ("cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite"):
        for r in read_jsonl(Path(sweep_out) / f"{kind}.jsonl"):
            if r.get("step") in steps:
                key = (kind, r["step"], r.get("source") if kind == "cbs_composite" else None)
                if key in old:
                    raise Stop(f"{kind}.jsonl has two rows of {key[1:]}")
                old[key] = r
    for s in steps:
        for key in (("cbs_probe", s, None), ("cbs_train", s, None), ("cbs_unorm", s, None),
                    ("cbs_composite", s, "probe"), ("cbs_composite", s, "train")):
            if key not in old:
                raise Stop(f"{key[0]}.jsonl has no row of step {s}" + (f" ({key[2]})" if key[2] else ""))
    train_sha = {e["step"]: e.get("sha256") for e in events
                 if e.get("kind") == "train_batch" and e.get("step") in steps}
    grads = [r for r in read_jsonl(Path(sweep_out) / "metrics.jsonl")
             if r.get("kind") == "grad" and r.get("step") == sqsum_step]
    if len(grads) != 1:
        raise Stop(f"metrics.jsonl has {len(grads)} grad rows of step {sqsum_step} (1 expected)")
    return old, train_sha, grads[0].get("batch_sqsum")


def write_json(path, obj):
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=1) + "\n")


def close_rows(out, closed_dir):
    tgz = out / "closed_recheck.tgz"
    with tarfile.open(tgz, "x:gz") as tar:
        for f in sorted(closed_dir.iterdir()):
            tar.add(f, arcname=f"closed/{f.name}")
    return dict(path=str(tgz), sha256=sweep.sha256_file(tgz))


def run(ledger_path, out):
    """The recheck on the GPU; returns the result written to recheck.json."""
    import track3_gns_probe as G  # imported here: the CPU tests use the parts above without it
    rec, files, old, train_sha, sqsum_ref = inputs(ledger_path)
    result = dict(parent=rec["run_id"], inputs={str(p): sweep.sha256_file(p) for pair in files.values() for p in pair})
    have = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if have != CUBLAS:
        raise Stop(f"CUBLAS_WORKSPACE_CONFIG is {have!r}, {CUBLAS} expected (set it before the process starts)",
                   kind="environment")
    torch.use_deterministic_algorithms(True, warn_only=False)
    backend = sweep.backend_settings()
    if backend != rec.get("backend"):
        raise Stop(f"backend_settings() {backend} differ from det-copy's {rec.get('backend')}", kind="environment")
    result["backend"] = backend
    cfg = rec["klsoaph_config"]
    kcfg = C.Config(cfg["setting"], cfg["probe"], cfg["train_cbs"], tuple(cfg["cbs_steps"]), cfg["determinism"],
                    cfg["save"])
    if kcfg.determinism not in C.DETERMINISM:
        raise Stop(f"det-copy's ledger gives KLSOAPH_CBS_DETERMINISM {kcfg.determinism!r}")
    row = HP.Hparams(**rec["hparams_row"])
    B, K = rec["batch_tokens"], rec["train_steps"]
    check_gpt_text()
    parts = optimizer_parts()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    load_shard = function_of(COPY, "_load_data_shard", "def distributed_data_generator")
    try:  # both stop with SystemExit on wrong shards
        plan = sweep.shard_plan(C.TRAIN_PATTERN, B, K)
        res = C.reserved(plan)
    except SystemExit as e:
        raise Stop(f"the shards: {e}") from None
    model = G.GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)
    model.train()
    optimizers = build_optimizers(model, parts, row)
    names = DC.optimizer_names(model)
    closed = out / "closed"
    closed.mkdir()
    hooks = RecheckHooks(kcfg, model, optimizers, B, K, sweep.eval_steps(B, K, sweep.DEFAULT_EVAL_TOKENS),
                         set(STEPS), plan, res, out=closed, save_dir=None,
                         print0=lambda s, console=False, log=True: print(f"recheck: {s}"), load_shard=load_shard)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    extra = {}
    for s in STEPS:  # one point's saves in memory at a time
        full, small = (torch.load(f, map_location="cpu", weights_only=True) for f in files[s])
        if full.get("step") != s or small.get("step") != s:
            raise Stop(f"the saves of s = {s} say steps {full.get('step')} and {small.get('step')}")
        extra.update(recompute(hooks, optimizers, parts, {s: full}, {s: small}, names, load_shard, plan, B=B,
                               device=device, steps=(s,)))
        del full, small
    hooks.finish()
    new = new_rows(hooks)
    new_sha = {e["step"]: e.get("sha256") for e in hooks.kept_events if e.get("kind") == "train_batch"}
    points, hidden = compare_all(new, old, new_sha, train_sha, sqsum_ref, extra)
    with open(closed / "comparison.json", "x") as f:  # the excused paths and class 3's differences stay closed (S4)
        f.write(json.dumps(dict(points=hidden), indent=1) + "\n")
    result["closed_recheck"] = close_rows(out, closed)
    finish_result(result, points)
    result.update(recompute_seconds=time.perf_counter() - t0,
                  max_memory_allocated_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device), hostname=socket.gethostname())
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not reused", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    try:
        result = run(args.ledger, out)
    except (Stop, P.ProbeError) as e:
        write_json(out / "recheck.json", dict(exit=2, stop=f"{type(e).__name__}: {e}",
                                              stop_kind=getattr(e, "kind", "input"), verdict=None))
        print(f"recheck: STOP: {e}", file=sys.stderr)
        return 2
    result["total_seconds"] = time.perf_counter() - t0
    write_json(out / "recheck.json", result)
    s = result["summary"]
    print(f"recheck: {result['verdict']} (exact {s['exact']}, class 1 {s['class1']}, class 2 {s['class2']}, "
          f"unclassified {s['n_unclassified']}, smallest set = whole state {s['min_full_same']})"
          + (f"; STOP: {result['stop']}" if result["exit"] == 2 else "") + f" -> {out / 'recheck.json'}")
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
