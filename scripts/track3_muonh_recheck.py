"""exp03 stream M stage 0, connection 3 (spec 11-2 sec. 8, decision 4, todo/todo9.md stage 0): det-copy's in-training
estimate records at s = 1 and 125 computed again from its saves along the same path, and compared field by field.

    cd <work dir with data/fineweb10B> && CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        python scripts/track3_muonh_recheck.py --ledger <det-copy's ledger> --out <new dir>

Inputs, found through det-copy's ledger: the copy's saves step000001.pt and step000125.pt (their SHA-256 checked against
the ledger's save lines), the observation saves s000001.pt and s000125.pt, and cbs_probe.jsonl, cbs_train.jsonl,
cbs_events.jsonl and metrics.jsonl.
The environment is det-copy's: CUBLAS_WORKSPACE_CONFIG=:4096:8 and torch.use_deterministic_algorithms(True,
warn_only=False), MUONH_CBS_DETERMINISM's switch (track3_sweep37_cbs.cbs_determinism, det-copy's mode) around the same
computations, and track3_sweep_common.backend_settings() equal to det-copy's (probe_meta.json, in its ledger). The model
is track3_gns_probe.GPT (#37's), model.compile(dynamic=False), model.train(); the Newton-Schulz function is #37's
zeropower_via_newtonschulz5 and the shard loader the copy's _load_data_shard, both taken from the files as text and not
compiled (the copy passes them to the hooks so); the blocks are track3_sweep37_cbs.reserved(plan), plan K = 3,250.
Before the computation: MuonH's state index i is matrix i of the copy's list (line 342) sorted by torch.Size descending
(#37 line 224; a stable sort, so equal shapes keep the model's order), so 72 names are matched to it with their shapes;
and the copy's saves (every parameter, MuonH's momentum) must equal the observation saves bit for bit.
Then for s = 1 and 125 in order, with one Alg1Tracker(PROBE_KEYS) for the probe and one for the record, kept across
both points as in training: load the save; every p.grad None; the probe of point m (1, then 2) with the copy's
arguments; zero_grad; the training batch at data_position(plan, s) by the copy's loader rule (the next shard's start
when pos + B + 1 >= its tokens), inputs int32 and targets int64, its SHA-256 against det-copy's train_batch row;
collector_v2 over the 8 microbatches of 64 sequences (each backward, a synchronization, then after_microbatch); at
s = 125 the squared gradient norm of each group against metrics.jsonl's batch_sqsum (equal or not); record_train with
the NS record from p.grad and the saved momentum; zero_grad.
The comparison follows the full-field table of todo9.md stage 0 (spec 11-2 sec. 8 and revision 1 item 2, block.file by
its file name; FIELDS below). recheck.json gives per field the largest normalised difference and pass or fail, per class
pass or fail, the exact items, the unclassified paths, and per point both rows' status and reason kind (revision 1 item
9), never a value; the rows computed again are kept in <out>/closed/ and <out>/closed_recheck.tgz, whose SHA-256
recheck.json gives.
Exit 0: pass; 1: fail; 2: an input is missing or has another form, a check before the computation stopped it
(stop_kind input, environment, or observation: the copy's save differs from the observation save), or a recomputed row
has no estimates, its computation did not end (stop_kind recomputed_invalid; revision 2 item 1).
"""
import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
import tarfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as sweep  # noqa: E402

REPO = HERE.parent
COPY = REPO / "scripts" / "track3_sweep37_tuned.py"
ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_37_muonh.py"
CUBLAS = ":4096:8"
STEPS = (1, 125)  # MUONH_CBS_STEPS of det-copy: point m = 1, 2
SQSUM_STEP = 125  # a record step of the Recorder (a multiple of 25); s = 1 is not
TOL = 1e-4
EXACT, C1, C2, NS_REL, NS_ABS, C3, NOT = "exact", "class1", "class2", "ns_rel", "ns_abs", "class3", "not_compared"
FORMS, S1_FORMS, KEYS = P.FORMS, P.S1_FORMS, P.PROBE_KEYS
GROUP_ORDER = ("adamw_g0", "adamw_g1", "adamw_g2", "muonh_g0")


class Stop(Exception):
    """An input is missing or has another form, or a check before the computation fails (exit 2). kind: input,
    environment or observation (the copy's save differs from the observation save; revision 1 item 10)."""

    def __init__(self, reason, kind="input"):
        super().__init__(reason)
        self.kind = kind


# ----------------------------------------------------------------------------- the full-field table (sec. 8)

def _table():
    """{normalised path: [(class, how)]}: list indices of matrices and ns are written [], as todo9.md's [*]."""
    rules = {}

    def add(paths, cls, how=None, scale=None):
        for p in paths:
            rules.setdefault(p, []).append((cls, how, scale))

    add(["kind", "step", "tokens", "m", "block.index", "block.shard", "block.pos", "block.tokens", "block.sha256",
         "B_probe_seq", "B_probe_tokens", "B_seq", "B_tokens", "R", "b", "mb_seq", "k", "lr_mult", "beta", "K",
         "status"], EXACT)
    add(["reason", "estimates.invalid_reason"], EXACT, "kind")
    # revision 1 item 2: the file name only; the path holds each job's working directory (reserved's Path.cwd())
    add(["block.file"], EXACT, "name")
    add([f"estimates.{k}" for k in ("R", "b", "B_seq", "B_tokens", "beta", "K", "kappa_w", "kappa_stationary",
                                    "invalid")], EXACT)
    add([f"estimates.muonh.{f}.note" for f in FORMS] + [f"estimates.s1.{g}.note" for g in S1_FORMS]
        + ["estimates.simple.corr_note"], EXACT, "null")
    add([f"matrices[].{k}" for k in ("name", "shape", "transposed", "c", "col_method", "invalid")], EXACT)
    add([f"alg1_terms.{k}.note" for k in KEYS] + [f"alg1_terms.{k}.m" for k in KEYS], EXACT, "null")
    add([f"alg1.{k}.status" for k in KEYS], EXACT)
    add([f"alg1.{k}.reasons" for k in KEYS], EXACT, "kinds")
    add(["ns[].name", "ns[].n_nonpositive"], EXACT)
    add(["write_error"], EXACT, "absent")
    add(["estimates.N", "estimates.N_s1", "estimates.muonh.d0t0.D", "estimates.s1.d0.D", "estimates.simple.tr_sigma",
         "estimates.simple.grad_sq"] + [f"matrices[].{k}" for k in ("rho_row", "rho_col", "nu", "tr_row", "tr_col",
                                                                   "D0", "wn", "frob_sq")], C1)
    add(["estimates.muonh.up.D", "estimates.muonh.lo.D", "estimates.muonh.dit0.D", "estimates.radial.up",
         "estimates.radial.lo"] + [f"matrices[].{k}" for k in ("Di", "ip_A", "ip_B", "ip")], C2, scale="muonh")
    add(["estimates.s1.di.D"], C2, scale="s1")
    add(["ns[].ell", "ns[].ell_over_sqrt_r"], NS_REL)
    add(["ns[].s_min", "ns[].s_q001", "ns[].s_q01"], NS_ABS)
    add([f"estimates.muonh.{f}.{k}" for f in FORMS for k in ("b_core_seq", "b_core_tokens", "b_muonh_seq",
                                                            "b_muonh_tokens")]
        + ["estimates.width", "estimates.radial.up_over_d0", "estimates.radial.lo_over_di"]
        + [f"estimates.s1.{g}.{k}" for g in S1_FORMS for k in ("b_s1_seq", "b_s1_tokens")]
        + [f"matrices[].{k}" for k in ("eig_ratio_row", "eig_ratio_col", "tr_rel_diff")]
        + [f"alg1_terms.{k}.{x}" for k in KEYS for x in ("n", "m")]
        + [f"alg1.{k}.{x}" for k in KEYS for x in ("n", "m", "N", "M", "b_cand_seq", "b_cand_tokens")]
        + [f"ns[].{k}" for k in ("a", "b", "note", "ba_sq", "ba_sq_rho_sq", "n_below_1e3", "n_below_2_4e4")], C3)
    return rules


FIELDS = _table()
# the paths of todo9.md written with a *: kappa.*, seconds.*, estimates.simple.b_simple_*
PREFIXES = (("kappa.", EXACT, None, None), ("seconds.", NOT, None, None),
            ("estimates.simple.b_simple_", C3, None, None))
NOT_COMPARED = ("first_call",)
LISTS = ("matrices", "ns")


def classify(norm):
    """The rules of a normalised path; [] if the table has none (an unclassified path)."""
    if norm in FIELDS:
        return FIELDS[norm]
    if norm in NOT_COMPARED:
        return [(NOT, None, None)]
    return [r[1:] for r in PREFIXES if norm.startswith(r[0])]


def flatten(obj, prefix=""):
    """{path: leaf}: dicts are followed; the lists matrices and ns are followed by index; any other list is a leaf."""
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


# ----------------------------------------------------------------------------- comparing one point

MISSING = object()


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def exact_same(how, a, b):
    if a is MISSING or b is MISSING:
        return how == "absent" and a is MISSING and b is MISSING
    if how == "absent":
        return False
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
    if not (number(a) and number(b)):
        return None
    if b == 0:
        return 0.0 if a == 0 else math.inf
    return abs(a - b) / abs(b)


def near_zero(new, old):
    """{alg1 key: (scale name)} of the class-2 denominators that are within TOL x scale of 0 in either record."""
    out = {}
    scales = dict(muonh=_get(old, "estimates.muonh.d0t0.D"), s1=_get(old, "estimates.s1.d0.D"))
    for key, path, scale in [(f"muonh_{f}", f"estimates.muonh.{f}.D", "muonh") for f in ("up", "lo", "dit0")] + [
            ("s1_di", "estimates.s1.di.D", "s1")]:
        s = scales[scale]
        if not (number(s) and s > 0):
            continue
        for row in (new, old):
            d = _get(row, path)
            if number(d) and abs(d) <= TOL * s:
                out[key] = scale
    return out


def excused_paths(key):
    group, form = ("s1", "di") if key == "s1_di" else ("muonh", key.split("_", 1)[1])
    return {f"estimates.{group}.{form}.note", f"alg1_terms.{key}.note", f"alg1_terms.{key}.m", f"alg1.{key}.status",
            f"alg1.{key}.reasons", "status"}


def _get(row, path):
    v = row
    for k in path.split("."):
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def compare_rows(new, old, ns_rank):
    """The comparison of one recomputed row (new) with the in-training row (old) by the full-field table. ns_rank:
    {matrix name: min(rows, columns)}. Only normalised differences, pass or fail and paths are returned."""
    fn, fo = flatten(new), flatten(old)
    scales = dict(muonh=_get(old, "estimates.muonh.d0t0.D"), s1=_get(old, "estimates.s1.d0.D"))
    near = near_zero(new, old)
    may = set().union(*(excused_paths(k) for k in near)) if near else set()
    fields, unclassified, excused = {}, set(), set()
    for path in sorted(set(fn) | set(fo)):
        norm = normalise(path)
        rules = classify(norm)
        if not rules:
            unclassified.add(norm)
            continue
        a, b = fn.get(path, MISSING), fo.get(path, MISSING)
        for cls, how, scale in rules:
            if cls == NOT:
                continue
            f = fields.setdefault(f"{norm}" if len(rules) == 1 else f"{norm} ({cls})",
                                  dict(path=norm, cls=cls, n=0, mismatches=0, max_diff=None, null_mismatches=0,
                                       differences=0))
            f["n"] += 1
            if cls == EXACT:
                if not exact_same(how, a, b):
                    if norm in may:
                        excused.add(norm)
                    else:
                        f["mismatches"] += 1
                continue
            if a is MISSING or b is MISSING or a is None or b is None:
                if not (a is None and b is None):
                    f["null_mismatches"] += 1
                continue
            if cls == C3 and not (number(a) and number(b)):  # a note of class 3: counted when it differs, no value
                f["differences"] += a != b
                continue
            if cls in (C1, NS_REL, C3):
                d = rel_diff(a, b)
            elif cls == C2:
                s = scales[scale]
                d = abs(a - b) / s if number(a) and number(b) and number(s) and s > 0 else None
            else:  # NS_ABS: |a - b| <= TOL / sqrt(r), as |a - b| sqrt(r)
                name = fo.get(path.rsplit(".", 1)[0] + ".name")
                r = ns_rank.get(name)
                d = abs(a - b) * math.sqrt(r) if number(a) and number(b) and r else None
            if d is None:
                f["mismatches"] += 1
                continue
            f["max_diff"] = d if f["max_diff"] is None or not d <= f["max_diff"] else f["max_diff"]
            if cls != C3 and not d <= TOL:
                f["mismatches"] += 1
    for f in fields.values():
        f["ok"] = True if f["cls"] == C3 else (f["mismatches"] == 0 and f["null_mismatches"] == 0)
    classes = {cls: all(f["ok"] for f in fields.values() if f["cls"] in group)
               for cls, group in (("exact", (EXACT,)), ("class1", (C1,)), ("class2", (C2,)),
                                  ("ns_class", (NS_REL, NS_ABS)))}
    return dict(fields=fields, classes=classes, unclassified=sorted(unclassified), excused=sorted(excused),
                near_zero=sorted(near) if excused else [],
                excuse_note=None if not excused else (
                    "class-2 denominators within 1e-4 x the scale of 0 in a record: the null pattern of their "
                    "notes and alg1_terms m, and the statuses and reason kinds they decide, are not counted as "
                    "differences"))


def finish_result(result, points):
    """verdict, summary and exit of recheck.json: 0 pass, 1 fail; 2 when a recomputed row has no estimates, its
    computation did not end (revision 2 item 1, in place of revision 1 item 9: an input or environment failure, kept
    apart from a fail). A recomputed row with estimates is compared as it is, an invalid one too: a status,
    estimates.invalid or matrices[*].invalid that differs is an exact item that fails (exit 1)."""
    verdict, summary = verdict_of(points)
    unfinished = [dict(kind=p["kind"], step=p["step"], reason_kind=p["reason_kind_recomputed"]) for p in points
                  if not p.get("recomputed_has_estimates")]
    result.update(points=points, summary=summary, recomputed_without_estimates=unfinished)
    if unfinished:
        result.update(exit=2, verdict=None, verdict_if_compared=verdict, stop_kind="recomputed_invalid",
                      stop=f"recomputed rows without estimates (their computation did not end): {unfinished}")
    else:
        result.update(exit=0 if verdict == "pass" else 1, verdict=verdict)
    return result


def verdict_of(points):
    """pass iff every point's exact items, class 1, class 2 and NS pass and no path is unclassified."""
    ok = all(all(p["classes"].values()) and not p["unclassified"] for p in points)
    summary = {cls: all(p["classes"][cls] for p in points) for cls in ("exact", "class1", "class2", "ns_class")}
    summary.update(n_unclassified=sum(len(p["unclassified"]) for p in points),
                   n_excused=sum(len(p["excused"]) for p in points), points=len(points))
    return ("pass" if ok and points else "fail"), summary


# ----------------------------------------------------------------------------- MuonH's order and the saves

def matrices(model):
    """The hooks' (names, params): the 72 matrices of the blocks in the model's order (track3_sweep37_cbs.Hooks)."""
    named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    return [n for n, _ in named], [p for _, p in named]


def muonh_order(model):
    """[(name, param)] in MuonH's order: the copy's list (line 342) sorted as #37 line 224 sorts it."""
    named = [(f"blocks.{n}", p) for n, p in model.blocks.named_parameters() if p.ndim == 2]
    return sorted(named, key=lambda x: x[1].size(), reverse=True)


def adamw_names(model):
    """The names of the copy's three AdamW groups (lines 338-340): embedding, head, every parameter with ndim < 2."""
    return [["embed.weight"], ["proj.weight"], [n for n, p in model.named_parameters() if p.ndim < 2]]


def momenta(opt_state, order):
    """{name: momentum} from MuonH's state_dict (the copy's optimizers[1]): state index i is order[i]."""
    groups = opt_state.get("param_groups") or []
    if len(groups) != 1 or list(groups[0].get("params") or []) != list(range(len(order))):
        raise Stop(f"MuonH's state_dict has groups {[len(g.get('params') or []) for g in groups]}, one group of "
                   f"{len(order)} expected", kind="observation")
    out = {}
    for i, (name, p) in enumerate(order):
        st = opt_state["state"].get(i)
        if st is None or "momentum" not in st:
            raise Stop(f"MuonH's state {i} ({name}) has no momentum", kind="observation")
        if tuple(st["momentum"].shape) != tuple(p.shape):
            raise Stop(f"MuonH's state {i}: momentum {tuple(st['momentum'].shape)}, {name} is {tuple(p.shape)}",
                       kind="observation")
        out[name] = st["momentum"]
    return out


def same_bytes(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def check_observation(save, obs, model):
    """The copy's save against the observation save of the same s (track3_probe.snapshot): every parameter of every
    group (AdamW's three, MuonH's in its order) and every MuonH momentum, bit for bit. Returns the number of tensors."""
    order = muonh_order(model)
    names = adamw_names(model) + [[n for n, _ in order]]
    opts = obs.get("optimizers") or []
    if [o.get("cls") for o in opts] != ["AdamW", "MuonH"] or [len(o["groups"]) for o in opts] != [3, 1]:
        raise Stop(f"the observation save holds {[(o.get('cls'), len(o.get('groups') or [])) for o in opts]}, "
                   "AdamW with 3 groups and MuonH with 1 expected", kind="observation")
    groups = opts[0]["groups"] + opts[1]["groups"]
    mom = momenta(save["optimizers"][1], order)
    n = 0
    for gi, (g, want) in enumerate(zip(groups, names)):
        if len(g["params"]) != len(want):
            raise Stop(f"group {gi}: {len(g['params'])} parameters in the observation save, {len(want)} expected",
                       kind="observation")
        for pi, name in enumerate(want):
            if not same_bytes(save["model"][name], g["params"][pi]):
                raise Stop(f"group {gi} parameter {pi} ({name}) differs from the observation save", kind="observation")
            n += 1
    for i, (name, _) in enumerate(order):
        st = opts[1]["groups"][0]["state"][i]
        if "momentum" not in st or not same_bytes(mom[name], st["momentum"]):
            raise Stop(f"MuonH's momentum {i} ({name}) differs from the observation save", kind="observation")
        n += 1
    return n


def load_saves(files, model, inputs):
    """({s: model state}, {s: {name: momentum}}, tensors compared) of the copy's saves after the bit comparison with
    the observation saves of the same s (Stop with kind observation if they differ); inputs gets every file's SHA-256.
    files: {s: (the copy's save, the observation save)}."""
    saves, momentum, n_bits = {}, {}, 0
    for s, (path, obs_path) in files.items():
        inputs[str(path)] = sweep.sha256_file(path)
        inputs[str(obs_path)] = sweep.sha256_file(obs_path)
        save = torch.load(path, map_location="cpu", weights_only=True)
        obs = torch.load(obs_path, map_location="cpu", weights_only=True)
        if save.get("step") != s or obs.get("s") != s:
            raise Stop(f"the saves of s = {s} say step {save.get('step')} and s {obs.get('s')}", kind="observation")
        n_bits += check_observation(save, obs, model)
        saves[s], momentum[s] = save["model"], momenta(save["optimizers"][1], muonh_order(model))
        del obs
    return saves, momentum, n_bits


def function_of(path, name, end, **names):
    """A function of a file taken as its text, from 'def name(' up to `end`, run in a namespace of names."""
    text = Path(path).read_text()
    i = text.index(f"def {name}(")
    ns = dict(torch=torch, Tensor=torch.Tensor, Path=Path, **names)
    exec(compile(text[i:text.index(end, i)], str(path), "exec"), ns)
    return ns[name]


# ----------------------------------------------------------------------------- computing one point again

def train_batch(load_shard, plan, s, B, seq_len, device):
    """The training batch of step s as the copy's loader reads it (lines 57-69): from data_position(plan, s), the next
    shard's start when pos + B + 1 >= its tokens; inputs int32, targets int64; its SHA-256 as the hooks take it (the
    B + 1 tokens as uint16 little-endian)."""
    where = sweep.data_position(plan, s)
    tokens, pos = load_shard(Path(where["file"])), where["pos"]
    if pos + B + 1 >= len(tokens):
        tokens, pos = load_shard(Path(plan["shards"][where["shard"] + 1]["file"])), 0
    buf = tokens[pos:][:B + 1]
    inputs = buf[:-1].to(device=device, dtype=torch.int32, non_blocking=True)
    targets = buf[1:].to(device=device, dtype=torch.int64, non_blocking=True)
    raw = torch.cat([inputs.reshape(-1).to(torch.int64), targets.reshape(-1)[-1:].to(torch.int64)])
    sha = hashlib.sha256(raw.cpu().numpy().astype("<u2").tobytes()).hexdigest()
    return inputs.view(-1, seq_len), targets.view(-1, seq_len), sha


def group_sqsums(model):
    """{group: float} computed as the Recorder computes batch_sqsum (track3_sweep_common._sqsum), groups in the
    copy's order."""
    named = dict(model.named_parameters())
    groups = adamw_names(model) + [[n for n, _ in muonh_order(model)]]
    return {g: float(sum(named[n].grad.detach().float().square().sum() for n in names))
            for g, names in zip(GROUP_ORDER, groups)}


def recompute(model, saves, momentum, load_shard, plan, blocks, ns_fn, *, recorders, B, K, mu, cooldown, det_mode,
              device, seq_len=E.SEQ, probe_seqs=P.PROBE_SEQS, probe_mb=P.PROBE_MB_SEQ, train_mb=E.MBS,
              steps=STEPS):
    """The rows of sec. 8 steps 1-3 at each s, in order: {s: dict(cbs_probe=row, cbs_train=row, batch_sha256,
    sqsum)}. saves: {s: the model state_dict}; momentum: {s: {name: tensor}}. One tracker per kind for all points."""
    names, params = matrices(model)
    trackers = dict(probe=E.Alg1Tracker(P.PROBE_KEYS), train=E.Alg1Tracker(P.PROBE_KEYS))
    out = {}
    for m, s in enumerate(steps, 1):
        t0 = time.perf_counter()
        model.load_state_dict(saves[s], strict=True)
        held = [n for n, p in model.named_parameters() if p.grad is not None]
        if held:
            raise Stop(f"p.grad is not None before point s = {s} ({len(held)} parameters)")
        mom = [momentum[s][n].to(device) for n in names]
        lr = C.lr_mult(s, K, cooldown)
        data = P.probe_data(load_shard, blocks, m, seqs=probe_seqs, seq_len=seq_len)
        ev = {}
        with C.cbs_determinism(det_mode, ev):
            probe = recorders["cbs_probe"].record_probe(
                model, params, names, trackers["probe"], data, step=s, tokens=s * B, m=m, lr_mult=lr, weights=params,
                beta=mu, K=s + 1, mb_seq=probe_mb, k=1)
        model.zero_grad(set_to_none=True)
        inputs, targets, sha = train_batch(load_shard, plan, s, B, seq_len, device)
        n_mb = len(inputs) // train_mb
        collector = P.collector_v2(params, n_mb, k=1, mb_seq=train_mb, names=names)
        for i in range(n_mb):
            loss = model(inputs[i * train_mb:(i + 1) * train_mb], targets[i * train_mb:(i + 1) * train_mb])
            loss.backward()
            if params[0].is_cuda:
                torch.cuda.synchronize()
            collector.after_microbatch(i)
        sq = group_sqsums(model) if s == SQSUM_STEP else None
        sources = [(p.grad, mo) for p, mo in zip(params, mom)]
        with C.cbs_determinism(det_mode, ev):
            train = recorders["cbs_train"].record_train(
                collector, trackers["train"], step=s, tokens=s * B, lr_mult=lr, weights=params, beta=mu, K=s + 1,
                ns_sources=sources, ns_fn=ns_fn)
        model.zero_grad(set_to_none=True)
        out[s] = dict(cbs_probe=probe, cbs_train=train, batch_sha256=sha, sqsum=sq,
                      seconds=time.perf_counter() - t0)
    return out


def compare_all(got, old_rows, train_sha, sqsum_ref, ns_rank):
    """Per point and kind: compare_rows, with the training batch's SHA-256 and, at SQSUM_STEP, batch_sqsum as exact
    items (equal or not)."""
    points = []
    for s, g in got.items():
        for kind in ("cbs_probe", "cbs_train"):
            old = old_rows[(kind, s)]
            res = compare_rows(g[kind], old, ns_rank)
            # revision 1 item 9: both rows' status and reason kind (open under decision 12)
            res.update(kind=kind, step=s, status_training=old.get("status"), status_recomputed=g[kind].get("status"),
                       reason_kind_training=kind_of(old.get("reason")),
                       reason_kind_recomputed=kind_of(g[kind].get("reason")),
                       recomputed_has_estimates=isinstance(g[kind].get("estimates"), dict))
            if kind == "cbs_train":
                items = dict(batch_sha256=g["batch_sha256"] == train_sha.get(s))
                if s == SQSUM_STEP:
                    ref = sqsum_ref or {}
                    per = {k: (g["sqsum"] or {}).get(k) == ref.get(k) and k in ref for k in GROUP_ORDER}
                    items.update(batch_sqsum=all(per.values()), batch_sqsum_groups=per)
                res["exact_items"] = items
                res["classes"]["exact"] = res["classes"]["exact"] and items["batch_sha256"] and items.get(
                    "batch_sqsum", True)
            points.append(res)
    return points


# ----------------------------------------------------------------------------- inputs and the job

def read_jsonl(path):
    try:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise Stop(f"{Path(path).name} cannot be read ({type(e).__name__})") from None


def inputs(ledger_path):
    """The parent's ledger and records, after the checks of the inputs (Stop on any)."""
    try:
        rec = json.loads(Path(ledger_path).read_text())
    except (OSError, ValueError) as e:
        raise Stop(f"the ledger {ledger_path} cannot be read ({type(e).__name__})") from None
    if rec.get("role_name") != "det-copy" or rec.get("status") != "complete":
        raise Stop(f"{rec.get('run_id')} is {rec.get('role_name')} {rec.get('status')}, a complete det-copy expected")
    sweep_out, probe_out = Path(rec["sweep_out"]), Path(rec["probe_out"])
    lines = {x.get("step"): x for x in rec.get("saves") or []}
    files = {}
    for s in STEPS:
        line = lines.get(s)
        if line is None:
            raise Stop(f"the ledger has no save line of step {s}")
        path = Path(line["path"])
        if not path.is_file() or sweep.sha256_file(path) != line.get("sha256"):
            raise Stop(f"{path}: missing or its SHA-256 differs from the ledger's save line")
        obs = probe_out / f"s{s:06d}.pt"
        if not obs.is_file():
            raise Stop(f"{obs} is missing")
        files[s] = (path, obs)
    rows = {}
    for kind in ("cbs_probe", "cbs_train"):
        for r in read_jsonl(sweep_out / f"{kind}.jsonl"):
            if r.get("step") in STEPS:
                if (kind, r["step"]) in rows:
                    raise Stop(f"{kind}.jsonl has two rows of step {r['step']}")
                rows[(kind, r["step"])] = r
    for kind in ("cbs_probe", "cbs_train"):
        for s in STEPS:
            if (kind, s) not in rows:
                raise Stop(f"{kind}.jsonl has no row of step {s}")
    events = read_jsonl(sweep_out / "cbs_events.jsonl")
    train_sha = {e["step"]: e.get("sha256") for e in events
                 if e.get("kind") == "train_batch" and e.get("step") in STEPS}
    grads = [r for r in read_jsonl(sweep_out / "metrics.jsonl")
             if r.get("kind") == "grad" and r.get("step") == SQSUM_STEP]
    if len(grads) != 1:
        raise Stop(f"metrics.jsonl has {len(grads)} grad rows of step {SQSUM_STEP} (1 expected)")
    return rec, files, rows, train_sha, grads[0].get("batch_sqsum")


def write_json(path, obj):
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=1) + "\n")


def close_rows(out, recorders):
    for r in recorders.values():
        r.close()
    tgz = out / "closed_recheck.tgz"
    with tarfile.open(tgz, "x:gz") as tar:
        for r in recorders.values():
            tar.add(r.path, arcname=f"closed/{r.path.name}")
    return dict(path=str(tgz), sha256=sweep.sha256_file(tgz))


def run(ledger_path, out):
    """The recheck on the GPU; returns the result written to recheck.json."""
    import track3_gns_probe as G  # imported here: the CPU tests use the parts above without it
    rec, files, old_rows, train_sha, sqsum_ref = inputs(ledger_path)
    result = dict(parent=rec["run_id"], inputs={})
    have = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if have != CUBLAS:
        raise Stop(f"CUBLAS_WORKSPACE_CONFIG is {have!r}, {CUBLAS} expected (set it before the process starts)",
                   kind="environment")
    torch.use_deterministic_algorithms(True, warn_only=False)
    backend = sweep.backend_settings()
    if backend != rec.get("backend"):
        raise Stop(f"backend_settings() {backend} differ from det-copy's {rec.get('backend')}", kind="environment")
    result["backend"] = backend
    mode = (rec.get("muonh_config") or {}).get("determinism")
    row = rec.get("hparams_row") or {}
    mu, cooldown = row.get("muon_mu"), row.get("matrix_cooldown_frac")
    if mode not in C.DETERMINISM or not number(mu) or not number(cooldown):
        raise Stop(f"det-copy's ledger gives determinism {mode!r}, mu {mu!r}, cooldown {cooldown!r}")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    ns_fn = function_of(ORIG, "zeropower_via_newtonschulz5", "@torch.compile")
    load_shard = function_of(COPY, "_load_data_shard", "def distributed_data_generator")
    try:  # both stop with SystemExit on wrong shards
        plan = sweep.shard_plan(C.TRAIN_PATTERN, rec["batch_tokens"], rec["train_steps"])
        res = C.reserved(plan)
    except SystemExit as e:
        raise Stop(f"the shards: {e}") from None
    model = G.GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)
    model.train()
    saves, momentum, n_bits = load_saves(files, model, result["inputs"])
    result["observation_check"] = dict(tensors_equal=n_bits)
    for kind in ("cbs_probe", "cbs_train", "cbs_events", "metrics"):
        p = Path(rec["sweep_out"]) / f"{kind}.jsonl"
        result["inputs"][str(p)] = sweep.sha256_file(p)
    closed = out / "closed"
    closed.mkdir()
    recorders = {k: P.ProbeRecorder(closed, k) for k in ("cbs_probe", "cbs_train")}
    torch.cuda.reset_peak_memory_stats()
    got = recompute(model, saves, momentum, load_shard, plan, res["blocks"], ns_fn, recorders=recorders,
                    B=rec["batch_tokens"], K=rec["train_steps"], mu=mu, cooldown=cooldown, det_mode=mode, device=device)
    result["closed_recheck"] = close_rows(out, recorders)
    names, params = matrices(model)
    ns_rank = {n: min(p.shape) for n, p in zip(names, params)}
    points = compare_all(got, old_rows, train_sha, sqsum_ref, ns_rank)
    finish_result(result, points)
    result.update(seconds={str(s): g["seconds"] for s, g in got.items()},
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
          f"NS {s['ns_class']}, unclassified {s['n_unclassified']}, excused {s['n_excused']})"
          + (f"; STOP: {result['stop']}" if result["exit"] == 2 else "") + f" -> {out / 'recheck.json'}")
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
