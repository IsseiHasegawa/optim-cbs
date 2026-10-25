"""Compare two observation runs of scripts/track3_probe.py (spec 10-2 sec. 8; exp03 TODO2).

    python scripts/track3_probe_compare.py <dirA> <dirB> --out <json> [--check-records]

<dirA> and <dirB> are run directories of todo2_det.sbatch (<check>_<mode>/): the saves probe/s*.pt, exactly one Track 3
log logs/*.txt, and for a run of the new code sweep/metrics.jsonl.
The verdict is pass if and only if: both have the same set of s; at each s the saves hold the same entries (optimizer,
group, parameter, and parameter or state key), every tensor has the same shape and dtype and the same bytes (viewed as
uint8 and compared with torch.equal, so NaNs are compared too), and every number is ==; at s = 0 every group's
settings (every key but params) are equal; and the val loss lines of the steps both logs have are the same 5-decimal
strings. The output JSON gives the verdict, the first s and entry that differ (optimizer, group and parameter index,
shape, largest absolute difference), the number of differing tensors per s and in all, the val loss comparison and the
SHA-256 of every input.
--check-records (spec 10-2 revision 1, R4) also requires, for the verdict pass, that the records and saves of <dirB> ran
inside the window, by the settings of the sweep_config line of its log: <dirB>/sweep/metrics.jsonl has at least one
eval and one lr line, at least one grad line if the records are on (SWEEP_RECORD=1; none is required with 0), and, if
SWEEP_SAVE_STEPS was given, a save line for every one of those steps whose file exists.
Exit 0: pass; 1: fail; 2: the output file exists (nothing is written).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log  # noqa: E402

SAVE = re.compile(r"^s(\d{6})\.pt$")
CONFIG_LINE = "sweep_config: "  # scripts/track3_sweep_common.py config_line
PASS, FAIL = "pass", "fail"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def saves(run_dir):
    """{s: path} of <run_dir>/probe/s*.pt."""
    d = Path(run_dir) / "probe"
    out = {}
    for p in sorted(d.glob("s*.pt")) if d.is_dir() else []:
        m = SAVE.match(p.name)
        if m:
            out[int(m[1])] = p
    return out


def entries(save):
    """[(location, value)] of one save in order: each parameter, then its state entries."""
    out = []
    for oi, opt in enumerate(save["optimizers"]):
        for gi, g in enumerate(opt["groups"]):
            for pi, p in enumerate(g["params"]):
                loc = dict(optimizer=oi, group=gi, param=pi)
                out.append((dict(loc, item="param"), p))
                for key in sorted(g["state"][pi]):
                    out.append((dict(loc, item=f"state.{key}"), g["state"][pi][key]))
    return out


def same_bytes(a, b):
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def max_abs_diff(a, b):
    d = (a.double() - b.double()).abs().max().item() if a.numel() else 0.0
    return d if math.isfinite(d) else repr(d)


def same_value(a, b):
    """(equal, reason) for one entry: tensors by shape, dtype and bytes; anything else by ==."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False, f"tensor and {type(b if isinstance(a, torch.Tensor) else a).__name__}"
        if a.shape != b.shape or a.dtype != b.dtype:
            return False, f"shape/dtype {list(a.shape)} {a.dtype} vs {list(b.shape)} {b.dtype}"
        return same_bytes(a, b), "bytes"
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return False, "value"
        return all(same_value(x, y)[0] for x, y in zip(a, b)), "value"
    return a == b, "value"


def compare_step(sa, sb):
    """(number of tensors, [differences]) of one s."""
    ea, eb = entries(sa), entries(sb)
    n = sum(isinstance(v, torch.Tensor) for _, v in ea)
    diffs = []
    if [loc for loc, _ in ea] != [loc for loc, _ in eb]:
        la, lb = [loc for loc, _ in ea], [loc for loc, _ in eb]
        first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
        diffs.append(dict(location=la[first] if first < len(la) else lb[first], reason=(
            f"the entries differ: {len(la)} vs {len(lb)}, first at entry {first}")))
        return n, diffs
    for (loc, a), (_, b) in zip(ea, eb):
        equal, how = same_value(a, b)
        if not equal:
            d = dict(location=loc, reason=how)
            if isinstance(a, torch.Tensor):
                d["shape"] = list(a.shape)
                d["dtype"] = str(a.dtype)
                if how == "bytes":
                    d["max_abs_diff"] = max_abs_diff(a, b)
            else:
                d["values"] = [repr(a), repr(b)]
            diffs.append(d)
    return n, diffs


def compare_configs(sa, sb):
    """[differences] of the group settings (every key but params)."""
    out = []
    if len(sa["optimizers"]) != len(sb["optimizers"]):
        return [dict(reason=f"{len(sa['optimizers'])} vs {len(sb['optimizers'])} optimizers")]
    for oi, (oa, ob) in enumerate(zip(sa["optimizers"], sb["optimizers"])):
        if len(oa["groups"]) != len(ob["groups"]):
            out.append(dict(optimizer=oi, reason=f"{len(oa['groups'])} vs {len(ob['groups'])} groups"))
            continue
        for gi, (ga, gb) in enumerate(zip(oa["groups"], ob["groups"])):
            ca, cb = ga["config"], gb["config"]
            for key in sorted(set(ca) | set(cb)):
                if key not in ca or key not in cb:
                    out.append(dict(optimizer=oi, group=gi, key=key, reason="missing on one side"))
                    continue
                equal, _ = same_value(ca[key], cb[key])
                if not equal:
                    out.append(dict(optimizer=oi, group=gi, key=key, values=[repr(ca[key]), repr(cb[key])]))
    return out


def val_strings(run_dir):
    """({step: val loss as printed}, log path, problem or None) of the run's one Track 3 log."""
    logs = sorted((Path(run_dir) / "logs").glob("*.txt"))
    if len(logs) != 1:
        return {}, None, f"{len(logs)} Track 3 logs in {Path(run_dir) / 'logs'} (exactly 1 expected)"
    try:
        log = track3_log.read(logs[0])
    except track3_log.LogError as e:
        return {}, logs[0], f"the log cannot be read: {e}"
    if len(log.trials) != 1:
        return {}, logs[0], f"{len(log.trials)} trials in the log (1 expected)"
    lines = logs[0].read_bytes().splitlines()  # numbered as track3_log numbers them
    out = {}
    for p in log.trials[0].points:
        m = track3_log.VAL_LINE.match(lines[p.line - 1].decode("utf-8", errors="replace"))
        if p.step in out:
            return {}, logs[0], f"step {p.step} is logged twice"
        out[p.step] = m[3]
    return out, logs[0], None


def run_config(run_dir):
    """(config of the sweep_config line of the run's one Track 3 log, problem or None): the settings the code loaded."""
    logs = sorted((Path(run_dir) / "logs").glob("*.txt"))
    if len(logs) != 1:
        return None, f"{len(logs)} Track 3 logs in {Path(run_dir) / 'logs'} (exactly 1 expected)"
    found = [line for line in logs[0].read_text(errors="replace").splitlines() if line.startswith(CONFIG_LINE)]
    if len(found) != 1:
        return None, f"{len(found)} sweep_config lines in {logs[0]} (1 expected)"
    try:
        return json.loads(found[0][len(CONFIG_LINE):])["config"], None
    except (ValueError, KeyError) as e:
        return None, f"the sweep_config line of {logs[0]} cannot be read: {type(e).__name__}: {e}"


def check_records(run_dir):
    path = Path(run_dir) / "sweep" / "metrics.jsonl"
    cfg, problem = run_config(run_dir)
    if problem:
        return dict(path=str(path), ok=False, problems=[problem])
    if not path.is_file():
        return dict(path=str(path), ok=False, problems=[f"{path} is missing"])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    counts = {}
    for r in rows:
        counts[r.get("kind")] = counts.get(r.get("kind"), 0) + 1
    # With SWEEP_RECORD=0 the code writes no grad line by design.
    required = ("eval", "lr", "grad") if cfg.get("record") else ("eval", "lr")
    problems = [f"no {k} line" for k in required if counts.get(k, 0) < 1]
    save_steps = list(cfg.get("save_steps") or [])
    rows_of = {r.get("step"): r for r in rows if r.get("kind") == "save"}
    no_line = [s for s in save_steps if s not in rows_of]
    no_file = [s for s in save_steps if s in rows_of and not Path(str(rows_of[s].get("path"))).is_file()]
    if no_line:
        problems.append(f"no save line for steps {no_line}")
    if no_file:
        problems.append(f"the save files of steps {no_file} are missing")
    return dict(path=str(path), counts=counts, record=cfg.get("record"), required=list(required),
                save_steps=save_steps, save_lines_missing=no_line, save_files_missing=no_file, ok=not problems,
                problems=problems)


def compare(dir_a, dir_b, records=False):
    reasons = []
    inputs = {}
    a_saves, b_saves = saves(dir_a), saves(dir_b)
    steps_a, steps_b = sorted(a_saves), sorted(b_saves)
    if not steps_a or not steps_b:
        reasons.append(f"no saves in {'both' if not steps_a and not steps_b else (dir_a if not steps_a else dir_b)}")
    if steps_a != steps_b:
        reasons.append(f"the sets of s differ: {steps_a} vs {steps_b}")
    per_step, first, total, config_s0 = [], None, 0, None
    for s in sorted(set(steps_a) & set(steps_b)):
        for p in (a_saves[s], b_saves[s]):
            inputs[str(p)] = sha256_file(p)
        sa = torch.load(a_saves[s], map_location="cpu", weights_only=True)
        sb = torch.load(b_saves[s], map_location="cpu", weights_only=True)
        n, diffs = compare_step(sa, sb)
        per_step.append(dict(s=s, tensors=n, tensors_b=sum(isinstance(v, torch.Tensor) for _, v in entries(sb)),
                             differing=len(diffs)))
        total += len(diffs)
        if diffs and first is None:
            first = dict(s=s, **diffs[0])
        if s == 0:
            config_s0 = compare_configs(sa, sb)
        del sa, sb
    if first is not None:
        reasons.append(f"{total} entries differ; the first at s={first['s']}")
    if 0 not in a_saves or 0 not in b_saves:
        reasons.append("no save at s=0: the group settings are not compared")
    elif config_s0:
        reasons.append(f"{len(config_s0)} group settings differ at s=0")
    va, log_a, pa = val_strings(dir_a)
    vb, log_b, pb = val_strings(dir_b)
    for p in (log_a, log_b):
        if p is not None:
            inputs[str(p)] = sha256_file(p)
    common = sorted(set(va) & set(vb))
    val = dict(steps_a=sorted(va), steps_b=sorted(vb), common_steps=common,
               a={str(s): va[s] for s in common}, b={str(s): vb[s] for s in common},
               differing_steps=[s for s in common if va[s] != vb[s]])
    for problem in (pa, pb):
        if problem:
            reasons.append(problem)
    if not (pa or pb):
        if not common:
            reasons.append("the logs have no val step in common")
        elif val["differing_steps"]:
            reasons.append(f"val loss lines differ at steps {val['differing_steps']}")
    records_b = None
    if records:
        records_b = check_records(dir_b)
        path = Path(records_b["path"])
        if path.is_file():
            inputs[str(path)] = sha256_file(path)
        if not records_b["ok"]:
            reasons.append(f"the records of {dir_b}: {'; '.join(records_b['problems'])}")
    out = dict(verdict=FAIL if reasons else PASS, reasons=reasons, dir_a=str(dir_a), dir_b=str(dir_b),
               steps_a=steps_a, steps_b=steps_b, per_step=per_step, first_difference=first, differing_total=total,
               config_s0_differences=config_s0, val_loss=val, inputs=inputs)
    if records:
        out["records_b"] = records_b
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-records", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not replaced", file=sys.stderr)
        return 2
    result = compare(args.dir_a, args.dir_b, records=args.check_records)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"{result['verdict']}: {args.dir_a} vs {args.dir_b} -> {out}"
          + (f" ({'; '.join(result['reasons'])})" if result["reasons"] else ""))
    if args.check_records:
        r = result["records_b"]
        print(f"records of {args.dir_b}: {'ok' if r['ok'] else 'NOT ok'} {r.get('counts')} {r['problems']}")
    return 0 if result["verdict"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
