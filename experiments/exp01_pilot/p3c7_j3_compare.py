"""P3-C7 job 3 (P3C7-C2) checkpoint comparisons C0-C8 (spec 3-18 sec. 2 and 3.4, with the implementation-plan review
of 2026-10-22; README "P3-C7 job 3 (P3C7-C2): where the KL-SOAP resume difference arises: setup", "Validity",
"Criteria and readings"). Runs at the end of job 3 on the compute node (torch on the CPU) and writes
$PROJECT/exp01/P3C7/compare_<job 3 id>.json, never overwritten, with the commit of this code and $SLURM_JOB_ID
(p3c7_j3_check.py ties both to the job log).

  python p3c7_j3_compare.py <job 3 id> <job 1 id>

The rules are those of p3c7_compare, unchanged: every comparison is p3c7_compare.compare_checkpoints. For the full lists
of C2-C7 it is called while p3c7_compare.MAX_LISTED is None, so that its summary's differences[:MAX_LISTED] holds every
differing item; MAX_LISTED is set back afterwards, also after an error. Files are loaded as train.py loads them
(p3c7_compare.load).
- C0 self-test: self_test(load(Y1 final.pt), load(Y1 final.pt), "klsoap", True); "not_run" if Y1's final.pt is missing.
- C1 control: job 1's R3 final.pt against its R1 final.pt. The state, n_different and first difference must equal those
  of the KL-SOAP R3-R1 pair in job 1's compare_<job 1 id>.json.
- C2: Z's final.pt against job 1's R1 step_0000375.pt, with the layout of every tensor of both files (shape, stride,
  storage offset, storage group: the tensors that share one untyped storage) and the tensors whose layout differs
  (judged on shape, stride, storage offset and the tensors it shares its storage with; the storage size is recorded).
- C3: Y0 step_0000375.pt against job 1's R1 step_0000375.pt; C4: Y0 final.pt (376) against Y1 step_0000376.pt; C5: Y3
  step_0000376.pt against Y1 step_0000376.pt; C6: Y3 final.pt against Y1 final.pt; C7: S3 final.pt against S1
  final.pt (full lists); C8: S1 final.pt against job 1's R1 final.pt (the summary as p3c7_compare gives it, a record).
- C5 and C6: each differing tensor gets scale = max_abs_diff / max(|Y1's tensor|), null when the denominator is 0 or
  there is no max_abs_diff (NaN against a number only).
- Saved arguments: every job-3 file against the run list (run_id, run_tag, max_steps, save_every, save_final,
  diag_every, resume); job 1's files with p3c7_runs.saved_args; every file present is checked, also one whose partner
  is missing. A comparison with a mismatch is "invalid_arguments" and is not compared; one with a missing file is
  "missing".

Exit 0: the JSON is written and the comparison is valid, whatever the comparisons say. 3: no verdict (the self-test
failed, the control failed or job 1's comparison cannot be read, a file that cannot be loaded, a type outside the rules,
an existing output, an argument error); the JSON is written when possible.
"""
import argparse
import contextlib
import json
import os
import re
import socket
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3c7_compare as C  # noqa: E402
import p3c7_j3_runs as J  # noqa: E402

R = J.R
STEP = f"step_{R.RESUME_STEP:07d}.pt"
# key: (tag, file) of job 3's runs, then job 1's KL-SOAP runs.
FILES3 = {"Z.final": ("Z", "final.pt"), "Y0.375": ("Y0", STEP), "Y0.final": ("Y0", "final.pt"),
          "Y1.376": ("Y1", "step_0000376.pt"), "Y1.final": ("Y1", "final.pt"), "Y3.376": ("Y3", "step_0000376.pt"),
          "Y3.final": ("Y3", "final.pt"), "S1.final": ("S1", "final.pt"), "S3.final": ("S3", "final.pt")}
FILES1 = {"j1.R1.375": ("R1", STEP), "j1.R1.final": ("R1", "final.pt"), "j1.R3.final": ("R3", "final.pt")}
COMPARISONS = (("C1", "j1.R3.final", "j1.R1.final"), ("C2", "Z.final", "j1.R1.375"), ("C3", "Y0.375", "j1.R1.375"),
               ("C4", "Y0.final", "Y1.376"), ("C5", "Y3.376", "Y1.376"), ("C6", "Y3.final", "Y1.final"),
               ("C7", "S3.final", "S1.final"), ("C8", "S1.final", "j1.R1.final"))
FULL = ("C2", "C3", "C4", "C5", "C6", "C7")
SCALED = ("C5", "C6")
LAYOUT = ("C2",)
LAYOUT_JUDGED = ("shape", "stride", "storage_offset", "shares_storage_with")
MISSING = object()


# ----------------------------------------------------------------------------- full lists

@contextlib.contextmanager
def all_listed():
    """p3c7_compare.MAX_LISTED is None inside (d[:None] is the whole list), and back to its value afterwards."""
    old = C.MAX_LISTED
    C.MAX_LISTED = None
    try:
        yield
    finally:
        C.MAX_LISTED = old


def full_compare(a, b, require_cuda=True):
    """p3c7_compare.compare_checkpoints with every differing item listed."""
    with all_listed():
        return C.compare_checkpoints(a, b, require_cuda)


def resolve(obj, text):
    """The item of a checkpoint at a dotted path of p3c7_compare; model keys hold dots, so the longest key that leads
    to an item wins. MISSING if there is none."""
    def walk(x, rest):
        if not rest:
            return x
        if isinstance(x, dict):
            for k in range(len(rest), 0, -1):
                name = ".".join(rest[:k])
                for key in (name, int(name) if re.fullmatch(r"-?[0-9]+", name) else MISSING):
                    if key is not MISSING and key in x:
                        found = walk(x[key], rest[k:])
                        if found is not MISSING:
                            return found
            return MISSING
        if isinstance(x, (list, tuple)) and re.fullmatch(r"[0-9]+", rest[0]) and int(rest[0]) < len(x):
            return walk(x[int(rest[0])], rest[1:])
        return MISSING
    return walk(obj, text.split(".") if text else [])


def add_scale(summary, ref):
    """C5, C6: scale = max_abs_diff / max(|ref tensor|) for each differing tensor of the full list (ref: Y1's file)."""
    for d in summary["differences"]:
        d["scale"], d["scale_denominator"] = None, None
        if d.get("kind") != "value" or d.get("max_abs_diff") is None:
            continue
        t = resolve(ref, d["path"])
        if not (isinstance(t, torch.Tensor) and t.is_floating_point()):
            continue
        den = float(t.detach().double().abs().max()) if t.numel() else 0.0
        d["scale_denominator"] = den
        d["scale"] = d["max_abs_diff"] / den if den != 0 else None


# ----------------------------------------------------------------------------- layout (C2)

def tensors(obj, path=()):
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from tensors(v, path + (i,))


def layout(ck):
    """(rows, groups): every tensor of a checkpoint with its dtype, shape, stride, storage offset, storage size and
    storage group, and per group the tensors that share that untyped storage (an empty storage shares nothing)."""
    rows, groups, keys = [], [], {}
    for path, t in tensors(ck):
        if t.layout != torch.strided:
            raise C.CompareError(f"{C.path_text(path)}: layout {t.layout} is not covered")
        st = t.untyped_storage()
        group = None
        if st.nbytes():
            key = (st.data_ptr(), st.nbytes())
            if key not in keys:
                keys[key] = len(groups)
                groups.append([])
            group = keys[key]
            groups[group].append(C.path_text(path))
        rows.append(dict(path=C.path_text(path), dtype=str(t.dtype), shape=list(t.shape), stride=list(t.stride()),
                         storage_offset=t.storage_offset(), storage_nbytes=st.nbytes(), storage_group=group))
    if len({r["path"] for r in rows}) != len(rows):
        raise C.CompareError("two tensors with the same path")
    return rows, groups


def layout_record(a, b):
    """The layout of both files of C2 and the tensors whose layout differs."""
    (ra, ga), (rb, gb) = layout(a), layout(b)

    def mates(rows, groups):
        return {r["path"]: sorted(set(groups[r["storage_group"]]) - {r["path"]}) if r["storage_group"] is not None
                else [] for r in rows}

    A, B, ma, mb = {r["path"]: r for r in ra}, {r["path"]: r for r in rb}, mates(ra, ga), mates(rb, gb)
    diff = []
    for p in list(A) + [p for p in B if p not in A]:
        if p not in B or p not in A:
            diff.append(dict(path=p, field="only_a" if p not in B else "only_b"))
            continue
        for f in ("shape", "stride", "storage_offset"):
            if A[p][f] != B[p][f]:
                diff.append(dict(path=p, field=f, a=A[p][f], b=B[p][f]))
        if ma[p] != mb[p]:
            diff.append(dict(path=p, field="shares_storage_with", a=ma[p], b=mb[p]))
    return dict(judged=list(LAYOUT_JUDGED), recorded_only=["dtype", "storage_nbytes"], equal=not diff,
                differences=diff, a=dict(tensors=ra, shared=[g for g in ga if len(g) > 1]),
                b=dict(tensors=rb, shared=[g for g in gb if len(g) > 1]))


# ----------------------------------------------------------------------------- job 3

def job_files(job_id, job1_id, project):
    """{key: (path, saved arguments the file must hold)}."""
    ck = Path(R.ckpt_dir(project))
    out = {}
    for key, (tag, name) in FILES3.items():
        run = J.find(tag)
        out[key] = (ck / J.run_id(run, job_id) / name, J.saved_args(run, job_id, job1_id, project))
    for key, (tag, name) in FILES1.items():
        run = R.find_run(1, J.METHOD, tag)
        out[key] = (ck / R.run_id(run, job1_id) / name, R.saved_args(run, job1_id, None, project))
    return out


def roundtrip(x):
    return json.loads(json.dumps(C.strict(x, "", []), allow_nan=False))


def control(entry, job1_id, project):
    """C1 against job 1's KL-SOAP R3-R1 pair: (record, error or None)."""
    path = Path(R.compare_json(project, job1_id))
    rec = dict(file=str(path), reproduced=False)
    try:
        doc = json.loads(path.read_text())
        pair = next(p for p in doc["methods"][J.METHOD]["pairs"] if p["pair"] == "R3-R1")
        job1 = dict(state=pair["state"], n_different=(pair.get("comparison") or {}).get("n_different"),
                    first_difference=(pair.get("comparison") or {}).get("first_difference"))
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as e:
        return rec, f"C1: job 1's comparison {path} cannot be read: {e!r}"
    s = entry.get("comparison") or {}
    job3 = roundtrip(dict(state=entry["state"], n_different=s.get("n_different"),
                          first_difference=s.get("first_difference")))
    rec.update(job1=job1, job3=job3, reproduced=job1 == job3)
    return rec, None if rec["reproduced"] else f"C1: job 1's R3-R1 comparison is not reproduced: {job1} / {job3}"


def compare_job3(job_id, job1_id, project, require_cuda=True, loader=C.load):
    """C0-C8 of spec 3-18 sec. 2; errors (no verdict) collected."""
    files = job_files(job_id, job1_id, project)
    errors, cache, saved = [], {}, {}

    def get(key):
        if key not in cache:
            cache[key] = loader(files[key][0])
        return cache[key]

    def args_of(key):
        if key not in saved:
            saved[key] = C.check_saved_args(get(key), files[key][1])
        return saved[key]

    t0 = time.time()
    y1 = files["Y1.final"][0]
    try:
        if y1.is_file():
            st = dict(state="run", **C.self_test(get("Y1.final"), loader(y1), J.METHOD, require_cuda))
            if not st["passed"]:
                errors.append("C0: the self-test failed")
        else:
            st = dict(state="not_run", reason=f"{y1} missing", passed=None)
    except C.CompareError as e:
        st = dict(state="error", error=str(e), passed=False)
        errors.append(f"C0 self-test: {e}")
    st["seconds"] = time.time() - t0

    comparisons = {}
    for k, (name, x, y) in enumerate(COMPARISONS):
        needed = {u for _, p, q in COMPARISONS[k:] for u in (p, q)}
        for key in [t for t in cache if t not in needed]:
            del cache[key]  # at most the files of the remaining comparisons stay loaded
        t0 = time.time()
        entry = dict(a=x, b=y, files=[str(files[x][0]), str(files[y][0])],
                     full_list=name in FULL, scaled=name in SCALED)
        missing = [str(files[t][0]) for t in (x, y) if not files[t][0].is_file()]
        try:
            if missing:
                entry.update(state="missing", missing=missing)
            else:
                bad = {t: args_of(t) for t in (x, y)}
                entry["saved_args_mismatch"] = bad
                if any(bad.values()):
                    entry["state"] = "invalid_arguments"
                else:
                    a, b = get(x), get(y)
                    s = full_compare(a, b, require_cuda) if name in FULL else C.compare_checkpoints(a, b, require_cuda)
                    if name in SCALED:
                        add_scale(s, b)
                    entry["comparison"] = s
                    entry["state"] = "equal" if s["equal"] else "different"
                    if name in LAYOUT:
                        entry["layout"] = layout_record(a, b)
        except C.CompareError as e:
            entry.update(state="error", error=str(e))
            errors.append(f"{name}: {e}")
        a = b = None  # so that a file dropped from the cache is freed (each is about 746 MB)
        entry["seconds"] = time.time() - t0
        comparisons[name] = entry
    cache.clear()
    # A file whose partner is missing was not loaded above; every file present is checked (README "Validity").
    for key, (path, want) in files.items():
        if key not in saved and path.is_file():
            try:
                saved[key] = C.check_saved_args(loader(path), want)
            except C.CompareError as e:
                errors.append(f"{key}: {e}")

    ctl, err = control(comparisons["C1"], job1_id, project)
    if err:
        errors.append(err)
    saved_args = {key: dict(file=str(path), want=want, present=path.is_file(), mismatches=saved.get(key))
                  for key, (path, want) in files.items()}
    return dict(self_test=st, control=ctl, comparisons=comparisons, saved_args=saved_args, errors=errors,
                valid=not errors)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job_id")
    p.add_argument("job1_id")
    p.add_argument("--project", default=os.environ.get("PROJECT"), help="default: $PROJECT")
    p.add_argument("--out", default=None, help="default: $PROJECT/exp01/P3C7/compare_<job 3 id>.json")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 3 if e.code else 0
    try:
        R.check_id(args.job_id, None)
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
    res = compare_job3(args.job_id, args.job1_id, args.project)
    doc = dict(script="experiments/exp01_pilot/p3c7_j3_compare.py", spec="specs/exp01/3-18_p3c7_job3.md",
               written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=socket.gethostname().split(".")[0],
               torch=torch.__version__, commit=C.head_commit(), slurm_job_id=os.environ.get("SLURM_JOB_ID"), job=3,
               job_id=args.job_id, job1_id=args.job1_id, project=args.project, seconds=time.time() - t0, **res)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_new(out, doc)
    st = res["self_test"]
    print(f"C0 self-test {st['state']} {st.get('passed')}; C1 control reproduced {res['control']['reproduced']}; "
          + ", ".join(f"{n} {e['state']}" + (f" ({e['comparison']['n_different']})" if e["state"] == "different"
                                             else "") for n, e in res["comparisons"].items()))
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
