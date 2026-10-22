"""P3-C7 checkpoint comparison (spec 3-9 sec. 3.4, with the implementation-plan review of sec. 9, items 1-3 and Q7;
README "P3-C7 GPU check, with save/resume in the decay: setup", "Criteria"). Runs at the end of jobs 1 and 2 on the
compute node (torch on the CPU) and writes $PROJECT/exp01/P3C7/compare_<job id>.json, never overwritten, with the
commit of this code and $SLURM_JOB_ID (p3c7_check.py ties both to the job log).

  python p3c7_compare.py 1 <job 1 id>
  python p3c7_compare.py 2 <job 2 id> <job 1 id>

Per method, on the final.pt of each run (loaded with torch.load(map_location="cpu", weights_only=False), as train.py
line 1086): the self-test on R0 (job 1's R0 in job 2), then the pairs of p3c7_runs.PAIRS (job 1: R1-R0, R2-R0, R3-R1,
R3-R0; job 2: R4-R1, R4-R0, R5-R0 with job 1's R0 and R1).
- A pair with a missing final.pt is "missing" (train.py writes final.pt also after a divergence, a cap stop or a
  SIGTERM in the final evaluation; the run status is judged by p3c7_check.py from the ledger).
- A pair whose saved arguments (run_id with the job id, run tag, save_every, diag_every, resume) do not match the run
  list is "invalid_arguments" and is not compared (sec. 9 Q7).
- Otherwise every item of the checkpoint except args is compared ("equal" or "different"): model, optimizer (nested,
  by key and index), step, cursor, tokens_seen, the torch and CUDA RNG states (judged); the Python and numpy RNG states
  (recorded only). Rules (sec. 9 Q9 (e), item 2): floating tensors need the same dtype and shape and a maximum absolute
  difference 0, with NaN at the same position in both counted as 0 (the count recorded), NaN against a number a
  difference, +0 / -0 and equal infinities 0; bit identity (the tensors viewed as integers) and the number of positions
  with equal values and different bits are recorded; differences are computed in float64. Integer and bool tensors
  (the RNG states) by exact equality, never by subtraction. Other values by type and exact value (floats with the same
  NaN rule); containers by keys and lengths. Any other type gives no verdict; nothing is skipped.
- Self-test (sec. 9 item 3): R0's final.pt loaded twice; the copies equal; then one copy changed by one unit in the
  last place in one element of a model tensor, then of a nested optimizer-state tensor (Q or GG for SOAP and KL-SOAP,
  exp_avg_sq for AdamW, momentum_buffer for Muon), then by +1 in one byte of the CUDA RNG state (finite elements
  only), each change undone before the next; each must give exactly one differing item at the expected path. The
  items compared per part (model, optimizer, non-tensor values, RNG) are checked against a count made independently
  with torch.utils._pytree.

Exit 0: the JSON is written and the comparison is valid, whatever the pairs say. 3: no verdict (a self-test failed, a
type outside the rules, a GPU checkpoint without a CUDA RNG state, a file that cannot be loaded, an existing output, an
argument error); the JSON is written when possible.
"""
import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.utils._pytree as pytree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3c7_runs as R  # noqa: E402

RECORDED_RNG = ("python", "numpy")  # README: recorded only (they depend on the process)
PARTS = ("model", "optimizer", "non_tensor", "other_tensor", "rng", "rng_recorded")
STATE_KEYS = dict(adamw=("exp_avg_sq",), muon=("momentum_buffer",), soap=("Q", "GG"), klsoap=("Q", "GG"))
INT_VIEW = {torch.float64: torch.int64, torch.float32: torch.int32, torch.bfloat16: torch.int16,
            torch.float16: torch.int16}
# torch.uint16 / 32 / 64 lack comparison kernels on the CPU in some versions; they are not in a train.py checkpoint.
INT_DTYPES = {torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
SCALARS = (bool, int, str, bytes, type(None))
MAX_LISTED = 50


class CompareError(Exception):
    """No verdict (exit 3)."""


def path_text(path):
    return ".".join(str(p) for p in path)


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)  # as train.py line 1086
    except Exception as e:
        raise CompareError(f"{path}: cannot be loaded: {e!r}") from None


# ----------------------------------------------------------------------------- leaves

def float_rule(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


def tensor_diff(x, y, stats):
    """None if x and y are equal under the rules, else what differs; stats collects the NaN and bit counts."""
    if x.layout != torch.strided or y.layout != torch.strided:
        raise CompareError(f"layout {x.layout} / {y.layout} is not covered")
    if x.dtype != y.dtype:
        return dict(kind="dtype", a=str(x.dtype), b=str(y.dtype))
    if x.shape != y.shape:
        return dict(kind="shape", a=list(x.shape), b=list(y.shape))
    if x.is_floating_point():
        view = INT_VIEW.get(x.dtype)
        if view is None:
            raise CompareError(f"dtype {x.dtype} is not covered")
        x, y = x.contiguous().reshape(-1), y.contiguous().reshape(-1)
        xi, yi = x.view(view), y.view(view)
        nx, ny = torch.isnan(x), torch.isnan(y)
        stats["n_both_nan"] += int((nx & ny).sum())
        if torch.equal(xi, yi):
            return None
        same = (x == y) | (nx & ny)
        stats["n_bits_differ_value_equal"] += int((same & (xi != yi)).sum())
        bad = ~same
        n_bad = int(bad.sum())
        if n_bad == 0:
            stats["bit_identical"] = False
            return None
        both_numbers = bad & ~nx & ~ny
        d = (x[both_numbers].double() - y[both_numbers].double()).abs()
        first = int(bad.nonzero()[0])
        return dict(kind="value", n_elements=n_bad, n_nan_mismatch=int((nx ^ ny).sum()),
                    max_abs_diff=float(d.max()) if d.numel() else None,
                    max_abs_diff_repr=repr(float(d.max())) if d.numel() else None, first_index=first,
                    a_value=repr(float(x[first])), b_value=repr(float(y[first])))
    if x.dtype not in INT_DTYPES:
        raise CompareError(f"dtype {x.dtype} is not covered")
    if torch.equal(x, y):
        return None
    x, y = x.contiguous().reshape(-1), y.contiguous().reshape(-1)
    bad = x != y
    first = int(bad.nonzero()[0])
    return dict(kind="value", n_elements=int(bad.sum()), first_index=first, a_value=repr(x[first].item()),
                b_value=repr(y[first].item()))


def array_diff(a, b, stats):
    """numpy arrays (the numpy RNG state): the same rules as tensors."""
    if a.dtype != b.dtype:
        return dict(kind="dtype", a=str(a.dtype), b=str(b.dtype))
    if a.shape != b.shape:
        return dict(kind="shape", a=list(a.shape), b=list(b.shape))
    a, b = a.reshape(-1), b.reshape(-1)
    if a.dtype.kind == "f":
        na, nb = np.isnan(a), np.isnan(b)
        stats["n_both_nan"] += int((na & nb).sum())
        bad = ~((a == b) | (na & nb))
        bits = int((~bad & (a.view(f"u{a.itemsize}") != b.view(f"u{b.itemsize}"))).sum())
        if bits:
            stats["n_bits_differ_value_equal"] += bits
            stats["bit_identical"] = False
    elif a.dtype.kind in "biu":
        bad = a != b
    else:
        raise CompareError(f"numpy dtype {a.dtype} is not covered")
    if not bad.any():
        return None
    first = int(np.flatnonzero(bad)[0])
    return dict(kind="value", n_elements=int(bad.sum()), first_index=first, a_value=repr(a[first].item()),
                b_value=repr(b[first].item()))


def leaf_diff(a, b, stats):
    """a and b have the same type."""
    if isinstance(a, torch.Tensor):
        return tensor_diff(a, b, stats)
    if isinstance(a, np.ndarray):
        return array_diff(a, b, stats)
    if isinstance(a, (float, np.floating)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            stats["n_both_nan"] += 1
        if not float_rule(fa, fb):
            return dict(kind="value", a_value=repr(a), b_value=repr(b))
        if struct.pack("<d", fa) != struct.pack("<d", fb):  # +0 / -0 or another NaN payload
            stats["n_bits_differ_value_equal"] += 1
            stats["bit_identical"] = False
        return None
    if isinstance(a, SCALARS + (np.integer, np.bool_)):
        return None if a == b else dict(kind="value", a_value=repr(a)[:200], b_value=repr(b)[:200])
    raise CompareError(f"type {type(a).__name__} is not covered by the comparison rules")


def validate(x, path):
    """A part without a counterpart (an extra key or element, or the two sides of a type difference) must also hold
    only types the rules cover."""
    if isinstance(x, dict):
        for k, v in x.items():
            validate(v, path + (k,))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            validate(v, path + (i,))
    else:
        try:
            leaf_diff(x, x, dict(n_both_nan=0, n_bits_differ_value_equal=0, bit_identical=True))
        except CompareError as e:
            raise CompareError(f"{path_text(path)}: {e}") from None


# ----------------------------------------------------------------------------- one comparison

class Comparison:
    """The items compared per part, the differing items in walk order (judged and recorded), and the float counts."""

    def __init__(self):
        self.items = dict.fromkeys(PARTS, 0)
        self.differences, self.recorded = [], {k: [] for k in RECORDED_RNG}
        self.stats = dict(n_both_nan=0, n_bits_differ_value_equal=0, bit_identical=True)

    def difference(self, part, path, info):
        entry = dict(path=path_text(path), part=part, **info)
        if part == "rng_recorded":
            self.recorded[path[1]].append(entry)
        else:
            self.differences.append(entry)

    def count(self, part, leaf):
        tensor = isinstance(leaf, torch.Tensor)
        if part in ("model", "optimizer"):
            self.items[part if tensor else "non_tensor"] += 1
        elif part == "other":
            self.items["other_tensor" if tensor else "non_tensor"] += 1
        else:
            self.items[part] += 1

    def walk(self, a, b, path, part):
        if type(a) is not type(b):
            self.count(part, a)
            self.difference(part, path, dict(kind="type", a=type(a).__name__, b=type(b).__name__))
            validate(a, path)
            validate(b, path)
        elif isinstance(a, dict):
            if set(a) != set(b):
                self.difference(part, path, dict(kind="keys", only_a=sorted(map(str, set(a) - set(b))),
                                                 only_b=sorted(map(str, set(b) - set(a)))))
                for x, y in ((a, b), (b, a)):
                    for k in x:
                        if k not in y:
                            validate(x[k], path + (k,))
            for k in a:
                if k in b:
                    self.walk(a[k], b[k], path + (k,), part)
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                self.difference(part, path, dict(kind="length", a=len(a), b=len(b)))
                for i, x in enumerate((a if len(a) > len(b) else b)[min(len(a), len(b)):]):
                    validate(x, path + (min(len(a), len(b)) + i,))
            for i, (x, y) in enumerate(zip(a, b)):
                self.walk(x, y, path + (i,), part)
        else:
            stats = dict(n_both_nan=0, n_bits_differ_value_equal=0, bit_identical=True)
            try:
                info = leaf_diff(a, b, stats)
            except CompareError as e:
                raise CompareError(f"{path_text(path)}: {e}") from None
            self.count(part, a)
            if part != "rng_recorded":
                self.stats["n_both_nan"] += stats["n_both_nan"]
                self.stats["n_bits_differ_value_equal"] += stats["n_bits_differ_value_equal"]
                self.stats["bit_identical"] &= stats["bit_identical"]
            if info is not None:
                self.difference(part, path, info)

    def summary(self):
        d = self.differences
        return dict(equal=not d, n_different=len(d), first_difference=d[0] if d else None, differences=d[:MAX_LISTED],
                    items=dict(self.items), bit_identical=not d and self.stats["bit_identical"],
                    n_both_nan=self.stats["n_both_nan"],
                    n_bits_differ_value_equal=self.stats["n_bits_differ_value_equal"],
                    recorded={f"rng_{k}": dict(equal=not v, n_different=len(v), first_difference=v[0] if v else None)
                              for k, v in self.recorded.items()})


def compare_checkpoints(a, b, require_cuda=True):
    """The comparison of two train.py checkpoints (every top-level item except args)."""
    for ck in (a, b):
        if not isinstance(ck, dict) or not isinstance(ck.get("rng"), dict):
            raise CompareError("not a train.py checkpoint (a dict with an rng dict)")
        if require_cuda and "cuda" not in ck["rng"]:
            raise CompareError("a GPU checkpoint without a CUDA RNG state")
    c = Comparison()
    if set(a) != set(b):
        c.difference("other", (), dict(kind="keys", only_a=sorted(map(str, set(a) - set(b))),
                                       only_b=sorted(map(str, set(b) - set(a)))))
        for x, y in ((a, b), (b, a)):
            for k in x:
                if k not in y and k != "args":
                    validate(x[k], (k,))
    for k in a:
        if k == "args" or k not in b:
            continue
        if k == "rng":
            if set(a[k]) != set(b[k]):
                c.difference("rng", (k,), dict(kind="keys", only_a=sorted(set(a[k]) - set(b[k])),
                                               only_b=sorted(set(b[k]) - set(a[k]))))
                for x, y in ((a[k], b[k]), (b[k], a[k])):
                    for rk in x:
                        if rk not in y:
                            validate(x[rk], (k, rk))
            for rk in a[k]:
                if rk in b[k]:
                    c.walk(a[k][rk], b[k][rk], (k, rk), "rng_recorded" if rk in RECORDED_RNG else "rng")
        else:
            c.walk(a[k], b[k], (k,), k if k in ("model", "optimizer") else "other")
    return c.summary()


def independent_counts(ck):
    """The items per part counted with torch.utils._pytree (another traversal than Comparison.walk)."""
    def flat(x):
        return pytree.tree_flatten(x)[0]

    def tensors(xs):
        return sum(isinstance(x, torch.Tensor) for x in xs)

    model, opt = flat(ck["model"]), flat(ck["optimizer"])
    other = flat([ck[k] for k in ck if k not in ("model", "optimizer", "rng", "args")])
    rng = ck["rng"]
    return dict(model=tensors(model), optimizer=tensors(opt),
                non_tensor=len(model) - tensors(model) + len(opt) - tensors(opt) + len(other) - tensors(other),
                other_tensor=tensors(other), rng=len(flat([rng[k] for k in rng if k not in RECORDED_RNG])),
                rng_recorded=len(flat([rng[k] for k in rng if k in RECORDED_RNG])))


def check_saved_args(ck, want):
    """[mismatches] of the saved arguments against the run list (sec. 9 Q7)."""
    args = ck.get("args") if isinstance(ck, dict) else None
    if not isinstance(args, dict):
        return ["no args dict in the checkpoint"]
    absent = object()
    return [f"{k} (checkpoint {args.get(k, absent)!r}, run list {v!r})".replace(repr(absent), "absent")
            for k, v in want.items() if args.get(k, absent) != v]


# ----------------------------------------------------------------------------- self-test

def first_finite(t):
    """Row-major index of the first finite element of a floating tensor, or None (SOAP's Q is stored column-major,
    so the element is addressed by its multi-index, never through a flat view)."""
    if not (isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel()):
        return None
    idx = torch.isfinite(t).reshape(-1).nonzero()
    return int(idx[0]) if len(idx) else None


def model_target(ck):
    for name, t in ck["model"].items():
        i = first_finite(t)
        if i is not None:
            return ("model", name), t, i
    raise CompareError("self-test: no model tensor with a finite element")


def optimizer_target(ck, method):
    for idx, st in ck["optimizer"]["state"].items():
        for key in STATE_KEYS[method]:
            v = st.get(key)
            found = [((), v)] if isinstance(v, torch.Tensor) else (
                [((j,), x) for j, x in enumerate(v)] if isinstance(v, (list, tuple)) else [])
            for sub, t in found:
                i = first_finite(t)
                if i is not None:
                    return ("optimizer", "state", idx, key) + sub, t, i
    raise CompareError(f"self-test: no {' or '.join(STATE_KEYS[method])} tensor with a finite element")


def rng_target(ck, key):
    v = ck["rng"].get(key)
    t, path = (v[0], ("rng", key, 0)) if isinstance(v, (list, tuple)) and v else (v, ("rng", key))
    if not (isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and t.numel()):
        raise CompareError(f"self-test: rng.{key} is not a uint8 state")
    return path, t, 0


def element(t, i):
    """The multi-index of row-major element i."""
    return tuple(int(x) for x in np.unravel_index(i, tuple(t.shape)))


def change(t, i):
    """Changes element i of t in place (1 ulp, or +1 in a byte); returns (old, new) as 0-d tensors."""
    at = element(t, i)
    old = t[at].clone()
    if t.is_floating_point():
        new = torch.nextafter(old, torch.tensor(math.inf, dtype=t.dtype))
        if not torch.isfinite(new):
            new = torch.nextafter(old, torch.tensor(-math.inf, dtype=t.dtype))
    else:
        new = torch.tensor((int(old) + 1) % 256, dtype=t.dtype)
    t[at] = new
    return old, new


def self_test(a, b, method, require_cuda=True):
    """The self-test on two separately loaded copies a and b of R0's final.pt (b is changed and restored)."""
    base = compare_checkpoints(a, b, require_cuda)
    counts = independent_counts(a)
    out = dict(method=method, unchanged=dict(equal=base["equal"], n_different=base["n_different"],
                                             first_difference=base["first_difference"], items=base["items"],
                                             independent_counts=counts, counts_match=base["items"] == counts),
               changes=[])
    ok = base["equal"] and base["items"] == counts
    for name, (path, t, i) in (("model", model_target(b)), ("optimizer", optimizer_target(b, method)),
                               ("rng", rng_target(b, "cuda" if require_cuda else "torch"))):
        old, new = change(t, i)
        try:
            s = compare_checkpoints(a, b, require_cuda)
        finally:
            t[element(t, i)] = old
        first = s["first_difference"] or {}
        good = (s["n_different"] == 1 and first.get("path") == path_text(path) and first.get("kind") == "value"
                and first.get("n_elements") == 1 and first.get("first_index") == i)
        size = None
        if t.is_floating_point():
            size = abs(float(new.double()) - float(old.double()))
            good = good and size > 0 and first.get("max_abs_diff") == size
        view = INT_VIEW.get(t.dtype, t.dtype)
        restored = bool(torch.equal(t[element(t, i)].reshape(1).view(view), old.reshape(1).view(view)))
        out["changes"].append(dict(part=name, path=path_text(path), index=i, old=repr(old.item()), new=repr(new.item()),
                                   expected_abs_diff=size, n_different=s["n_different"], first_difference=first or None,
                                   found=good, restored=restored))
        ok = ok and good and restored
    out["passed"] = ok
    return out


# ----------------------------------------------------------------------------- job

def method_refs(job, method, job_id, job1_id):
    """{tag: (run, its job id)} of the runs a job's pairs and self-test read."""
    refs = {r["tag"]: (r, job_id) for r in R.runs_of(job) if r["method"] == method}
    if job == 2:
        refs.update({r["tag"]: (r, job1_id) for r in R.runs_of(1) if r["method"] == method
                     and r["tag"] in ("R0", "R1")})
    return refs


def final_pt(project, run, jid):
    return Path(R.ckpt_dir(project)) / R.run_id(run, jid) / "final.pt"


def compare_job(job, job_id, job1_id, project, require_cuda=True, loader=load):
    """The comparison of one job: self-tests and pairs per method; errors (no verdict) collected."""
    out, errors = {}, []
    for m in R.METHODS:
        refs = method_refs(job, m, job_id, job1_id)
        files = {tag: final_pt(project, run, jid) for tag, (run, jid) in refs.items()}
        cache = {}

        def get(tag):
            if tag not in cache:
                cache[tag] = loader(files[tag])
            return cache[tag]

        entry = dict(files={t: str(p) for t, p in files.items()}, self_test=None, pairs=[])
        t0 = time.time()
        try:
            if files["R0"].is_file():
                entry["self_test"] = dict(state="run", **self_test(get("R0"), loader(files["R0"]), m, require_cuda))
                if not entry["self_test"]["passed"]:
                    errors.append(f"{m}: self-test failed")
            else:
                entry["self_test"] = dict(state="not_run", reason=f"{files['R0']} missing", passed=None)
        except CompareError as e:
            entry["self_test"] = dict(state="error", error=str(e), passed=False)
            errors.append(f"{m} self-test: {e}")
        entry["self_test"]["seconds"] = time.time() - t0
        pairs = R.PAIRS[job]
        for k, (x, y) in enumerate(pairs):
            for tag in [t for t in cache if t not in {u for q in pairs[k:] for u in q}]:
                del cache[tag]  # at most the files of the remaining pairs stay loaded
            t0 = time.time()
            pair = dict(pair=f"{x}-{y}", run=x, reference=y, run_ids=[R.run_id(*refs[x]), R.run_id(*refs[y])],
                        files=[str(files[x]), str(files[y])])
            missing = [str(files[t]) for t in (x, y) if not files[t].is_file()]
            try:
                if missing:
                    pair.update(state="missing", missing=missing)
                else:
                    bad = {t: check_saved_args(get(t), R.saved_args(refs[t][0], refs[t][1], job1_id, project))
                           for t in (x, y)}
                    pair["saved_args_mismatch"] = bad
                    if any(bad.values()):
                        pair["state"] = "invalid_arguments"
                    else:
                        pair["comparison"] = compare_checkpoints(get(x), get(y), require_cuda)
                        pair["state"] = "equal" if pair["comparison"]["equal"] else "different"
            except CompareError as e:
                pair.update(state="error", error=str(e))
                errors.append(f"{m} {x}-{y}: {e}")
            pair["seconds"] = time.time() - t0
            entry["pairs"].append(pair)
        cache.clear()
        out[m] = entry
    return dict(methods=out, errors=errors, valid=not errors)


def strict(obj, path, found):
    """Copy of obj with non-finite floats as None, their dotted names in found (as train.py's finite_or_null)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.append(path)
        return None
    if isinstance(obj, dict):
        return {str(k): strict(v, f"{path}.{k}" if path else str(k), found) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict(v, f"{path}.{i}", found) for i, v in enumerate(obj)]
    return obj


def head_commit():
    """The commit of this code, so that p3c7_check.py can tie the JSON to the job log's commit line."""
    res = subprocess.run(["git", "-C", str(R.REPO), "--no-optional-locks", "rev-parse", "HEAD"], capture_output=True,
                         text=True)
    return res.stdout.strip() if res.returncode == 0 and not res.stderr else None


def write_new(path, obj):
    found = []
    clean = strict(obj, "", found)
    clean["nonfinite_fields"] = found
    with open(path, "x") as f:
        f.write(json.dumps(clean, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", type=int, choices=(1, 2))
    p.add_argument("job_id")
    p.add_argument("job1_id", nargs="?")
    p.add_argument("--project", default=os.environ.get("PROJECT"), help="default: $PROJECT")
    p.add_argument("--out", default=None, help="default: $PROJECT/exp01/P3C7/compare_<job id>.json")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 3 if e.code else 0
    try:
        R.check_id(args.job_id, None)
        if (args.job == 2) != (args.job1_id is not None):
            raise R.RunsError("job 2, and only job 2, takes job 1's id")
        if args.job1_id is not None:
            R.check_id(args.job1_id, None)
        if not args.project:
            raise R.RunsError("$PROJECT is not set")
    except R.RunsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    out = Path(args.out or R.compare_json(args.project, args.job_id))
    if out.exists():
        print(f"ERROR: {out} exists; never overwritten", file=sys.stderr)
        return 3
    t0 = time.time()
    res = compare_job(args.job, args.job_id, args.job1_id, args.project)
    doc = dict(script="experiments/exp01_pilot/p3c7_compare.py", spec="specs/exp01/3-9_p3c7_gpu_check.md",
               written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=socket.gethostname().split(".")[0],
               torch=torch.__version__, commit=head_commit(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
               job=args.job, job_id=args.job_id, job1_id=args.job1_id, project=args.project, seconds=time.time() - t0,
               **res)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_new(out, doc)
    for m, e in res["methods"].items():
        print(f"{m}: self-test {e['self_test']['state']} {e['self_test'].get('passed')}; "
              + ", ".join(f"{q['pair']} {q['state']}" for q in e["pairs"]))
    for e in res["errors"]:
        print(f"ERROR: {e}", file=sys.stderr)
    print(f"written: {out}")
    return 0 if res["valid"] else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict
        traceback.print_exc()
        sys.exit(3)
