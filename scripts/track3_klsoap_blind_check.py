"""exp03 stream K (spec 12-2 sec. 5.1, todo/todo10.md stage 0, stream K decision 7 and revisions R1-R3, spec 12-1
revision 2): the check of a run's in-training estimate records that never shows their values. Standard library only.

    python scripts/track3_klsoap_blind_check.py <SWEEP_OUT> --out <json> [--expect-steps <s,...>] \
        [--probe-meta <probe_meta.json>]

Reads cbs_events.jsonl, cbs_probe.jsonl, cbs_train.jsonl, cbs_unorm.jsonl and cbs_composite.jsonl (those that are
there), cbs_summary.json (if it is missing, "no summary": the points are counted from cbs_events.jsonl alone) and
metrics.jsonl of <SWEEP_OUT>. Writes --out and, in <SWEEP_OUT>, the open copies (sec. 5.2), each created, never
replaced: metrics_open.jsonl (metrics.jsonl without the grad rows' first_mb_sqsum, batch_sqsum and update_norm; a row
of a kind other than eval, lr, grad and save is another form, exit 2),
cbs_events_open.jsonl (cbs_events.jsonl with the text of error, collector_error and w_frob_error cut to its kind; every
row's fields must be in the allow-list of spec 12-1 revision 2 (b), or exit 2) and cbs_summary_open.json
(cbs_summary.json with errors as {exception type: count}; the other fields in that allow-list, terminated added).
Only these leave the program, on the console and in --out:
  per point: kind, step, source (a composite's), tokens, m, the block's index, the open status (ok, invalid or error; a
  composite's done, invalid or error), for an invalid or error point only the kind of its reason or error (the text
  before the first ':') and the exception type named in it, the seconds of the probe, of the microbatch record and of
  u_norm as their totals only (as cbs_events.jsonl and the hooks' summary give them; never their parts such as
  seconds.estimate, which change by the strings made only when an unweighted composite's m <= 0: spec 12-2 revision 2,
  should 3; never a composite's), first_call, the GPU memory of cbs_events, the largest relative change of the 72
  |W_l|_F from the start, the LR multiplier and whether it is at least 0.1, and the shape checks as yes or no:
  (a) the probe's and the microbatch record's 72 matrices have finite num, sig, num_I, sig_I, num_E and sig_E >= 0,
  (b) their estimates.variants P, I and E have finite num and sig >= 0, (c) u_norm's 72 matrices have finite
  p_norm, u_norm and c > 0, (d) a composite has main, variants and description, main.variants P, I and E have finite
  num and sig >= 0 and main.weights are 72 finite values > 0;
  per run: the points per kind and open status, the planned points, for each --expect-steps s whether the probe, the
  microbatch record, u_norm and both composites are there with status ok (done), the rows of metrics.jsonl per kind,
  whether the summary is there, finished and terminated, the number of errors and their exception types, the
  unreadable lines per file, and the largest GPU memory.
Never: any other value, the text of a reason, an error, errors, a note or reasons, an estimate, p_norm, u_norm, c_l, a
radial term, Algorithm 1, a squared gradient norm, update_norm; neither the denominator m, B, K1 nor note, nor whether
they are finite or None, nor Algorithm 1's statuses or reasons (all of them change with the sign; spec 12-1 revision 2
(a)), nor a composite's seconds.
gate_ok: no invalid or error point, every --expect-steps s ok, no planned point without its row, every shape check yes,
no error in the summary, no unreadable line, and the summary there and finished; or, with --probe-meta (det-copy run
under track3_probe.py, which ends with SystemExit(0) at PROBE_STOP so that the summary is written at exit with finished
false), probe_meta.json's stopped_at and stop both 250 (todo10.md's revision of 2026-10-30 13:4x EDT, item 8) and a
summary without terminated.
Exit 0: gate_ok; 1: not, with the kinds of the reasons; 2: an input cannot be read or has another form (an event or
summary field outside the allow-list included), or an unexpected exception (its type only).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

RECORDS = ("cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite")
EVENTS, SUMMARY, METRICS = "cbs_events.jsonl", "cbs_summary.json", "metrics.jsonl"
OPEN_METRICS, OPEN_EVENTS_FILE, OPEN_SUMMARY_FILE = "metrics_open.jsonl", "cbs_events_open.jsonl", \
    "cbs_summary_open.json"
GRAD_CLOSED = ("first_mb_sqsum", "batch_sqsum", "update_norm")
METRIC_KINDS = ("eval", "lr", "grad", "save")  # the rows track3_sweep_common.Recorder writes (revision 2, minor 5)
PROBE_STOP = 250  # track3_probe.py's default, where det-copy stops
EVENT_TEXTS = ("error", "collector_error", "w_frob_error")
LR_FLOOR = 0.1  # Algorithm 1 (track3_cbs_estimators.Alg1Tracker lr_floor)
N_MATRICES = 72
VARIANTS = ("P", "I", "E")
MATRIX_SUMS = ("num", "sig", "num_I", "sig_I", "num_E", "sig_E")
POINT_EVENT = dict(cbs_probe="probe_step", cbs_train="train_step", cbs_unorm="unorm_step",
                   cbs_composite="composite_step")
ROW_KIND = dict(cbs_probe="cbs_probe", cbs_train="cbs_train", cbs_unorm="unorm", cbs_composite="composite")
EXCEPTION = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Exit|Interrupt))\b")


class FormError(Exception):
    """An input cannot be read or has another form (exit 2)."""


# ----------------------------------------------------------------------------- the allow-lists (spec 12-1 rev. 2 (b))

class Each:
    """A dict whose keys all match `keys`, each value of `form`."""

    def __init__(self, keys, form):
        self.keys, self.form = keys, form


class OneOf:
    def __init__(self, *forms):
        self.forms = forms


def misfits(x, form, at="$"):
    """Where x departs from form ([] if nowhere): a dict admits exactly its keys (one ending in "?" may be missing),
    Each a dict of keys matching its pattern, [form] a list, OneOf any of its forms, a set one of its strings, None the
    value None, a type or a tuple of types an instance (bool only where named). Values are never shown, only paths."""
    if isinstance(form, OneOf):
        return [] if any(not misfits(x, f, at) for f in form.forms) else [f"{at}: fits no form"]
    if isinstance(form, Each):
        if not isinstance(x, dict):
            return [f"{at}: not a dict"]
        return [p for k, v in x.items() for p in (misfits(v, form.form, f"{at}.{k}") if re.fullmatch(form.keys, k)
                                                   else [f"{at}: key not allowed"])]
    if isinstance(form, dict):
        if not isinstance(x, dict):
            return [f"{at}: not a dict"]
        keys = {k.rstrip("?"): k for k in form}
        out = [f"{at}: key {k!r} not allowed" for k in x if k not in keys]
        out += [f"{at}: key {k!r} missing" for k, full in keys.items() if k == full and k not in x]
        return out + [p for k, v in x.items() if k in keys for p in misfits(v, form[keys[k]], f"{at}.{k}")]
    if isinstance(form, list):
        if not isinstance(x, list):
            return [f"{at}: not a list"]
        return [p for i, v in enumerate(x) for p in misfits(v, form[0], f"{at}[{i}]")]
    if isinstance(form, (set, frozenset)):
        return [] if isinstance(x, str) and x in form else [f"{at}: not one of {sorted(form)}"]
    if form is None:
        return [] if x is None else [f"{at}: not None"]
    types = form if isinstance(form, tuple) else (form,)
    if isinstance(x, bool) and bool not in types:
        return [f"{at}: a bool"]
    return [] if isinstance(x, types) else [f"{at}: {type(x).__name__}, not {'/'.join(t.__name__ for t in types)}"]


MEMORY = OneOf(None, dict(allocated=int, max_allocated=int))
DET = dict(enabled=bool, warn_only=bool)
DETERMINISM = dict(mode={"keep", "off_during_cbs"}, before=DET, during=DET, after=DET)
W_FROB = OneOf(None, [float])
POINT = {"ok", "invalid", "error"}
EVENT_FORMS = {
    "radius": dict(kind={"radius"}, step=int, when=str, names=[str], shapes=[[int]], w_frob=[float]),
    "probe_step": {"kind": {"probe_step"}, "step": int, "m": int, "block": int, "gpu_memory_before": MEMORY,
                   "determinism?": DETERMINISM, "status": POINT, "first_call?": OneOf(None, bool), "error?": str,
                   "gpu_memory_after": MEMORY, "w_frob": W_FROB, "w_frob_error?": str, "seconds": float},
    "train_batch": {"kind": {"train_batch"}, "step": int, "m": int, "collector_error?": str, "sha256?": str,
                    "tokens?": int, "data_position?": dict(shard=int, file=str, pos=int), "error?": str,
                    "seconds": float},
    "train_step": {"kind": {"train_step"}, "step": int, "m": int, "gpu_memory_before": MEMORY,
                   "determinism?": DETERMINISM, "status": POINT, "error?": str, "sync_seconds": float,
                   "gpu_memory_after": MEMORY, "w_frob": W_FROB, "w_frob_error?": str, "seconds": float},
    "unorm_step": dict(kind={"unorm_step"}, step=int, status={"ok", "invalid"}, seconds=float),
    "composite_step": dict(kind={"composite_step"}, step=int, source={"probe", "train"},
                           status={"done", "invalid", "error"}),
    "save_min": dict(kind={"save_min"}, step=int, path=str, bytes=int, sha256=str, seconds=float),
}
CONFIG = dict(setting=str, probe={"off", "grid", "steps"}, train_cbs={"off", "grid", "steps"}, cbs_steps=[int],
              determinism={"keep", "off_during_cbs"}, save={"min", "full", "both"})
SUMMARY_FORM = dict(
    finished=bool, config=CONFIG,
    **{f"{name}_{what}": str for name in ("copy", "common", "cbs", "table", "composite")
       for what in ("file", "sha256")},
    batch_tokens=int, train_steps=int,
    reserved=dict(shards=[dict(index=int, file=str, tokens=int)], first_index=int, n_blocks=int, seqs=int, seq_len=int),
    points={"probe?": [[int]], "train?": [[int]]}, unorm_points=[int], save_steps=[int],
    counts=dict(cbs_probe=Each("ok|invalid", int), cbs_train=Each("ok|invalid", int),
                cbs_unorm=Each("ok|invalid", int), cbs_composite=Each("done|invalid|error", int)),
    probe_seconds_median=OneOf(None, float), probe_seconds_first=OneOf(None, float),
    train_seconds_median=OneOf(None, float), gpu_memory_max=OneOf(None, int), w_frob_rel_diff_max=OneOf(None, float),
    saves=[dict(step=int, type={"full", "min"}, path=str, bytes=int, sha256=str, seconds=float)], errors=[str],
    torch=str, hostname=str, start_time=str, end_time=str,
    **{"terminated?": {"SIGTERM"}})  # spec 12-2 sec. 11


# ----------------------------------------------------------------------------- small parts

def kind_of(text):
    """The text before the first ':' (the whole text if there is none); None for None. A value that is not a string is
    never shown, only its type."""
    if text is None:
        return None
    if not isinstance(text, str):
        return f"<{type(text).__name__}>"
    return text.split(":", 1)[0]


def exception_type(text):
    """The first exception class named in a text (e.g. OutOfMemoryError in "probe: OutOfMemoryError: ..."), or None."""
    if not isinstance(text, str):
        return None
    m = EXCEPTION.search(text)
    return m.group(1) if m else None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    """(rows, raw lines, number of unreadable lines) of a JSON-lines file: a line that is not a JSON object (a line cut
    by the end of a process) is counted and left out, never shown; FormError if the file cannot be read."""
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise FormError(f"{Path(path).name} cannot be read ({type(e).__name__})") from None
    rows, raw, bad = [], [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(row, dict):
            bad += 1
            continue
        rows.append(row)
        raw.append(line)
    return rows, raw, bad


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def finite_at_least(v, low, strict=False):
    return is_number(v) and math.isfinite(v) and (v > low if strict else v >= low)


def w_rel(w, w0):
    """max_l |w_l - w0_l| / w0_l, or None if the two lists of |W_l|_F cannot be compared."""
    if not isinstance(w, list) or not isinstance(w0, list) or len(w) != len(w0) or not w0:
        return None
    if not all(is_number(a) and a > 0 for a in w0) or not all(is_number(b) for b in w):
        return None
    return max(abs(b - a) / a for a, b in zip(w0, w))


def open_status(kind, status):
    """The open form of a status: a composite's ok and no_estimate are done (spec 12-1 revision 2 (a))."""
    if kind == "cbs_composite" and status in ("ok", "no_estimate"):
        return "done"
    return status


def total_seconds(sec):
    """A row's seconds as their total (the hooks' _done): the probe's and the microbatch record's are a dict of parts
    with its total, u_norm's a number; anything else is None."""
    total = sec.get("total") if isinstance(sec, dict) else sec
    return total if is_number(total) else None


# ----------------------------------------------------------------------------- the shape checks (sec. 5.1 (a)-(d))

def matrices_ok(row):
    """(a): 72 matrices with finite num, sig, num_I, sig_I, num_E and sig_E >= 0."""
    mats = row.get("matrices")
    return (isinstance(mats, list) and len(mats) == N_MATRICES
            and all(isinstance(m, dict) and all(finite_at_least(m.get(k), 0) for k in MATRIX_SUMS) for m in mats))


def variants_ok(variants):
    """(b) and (d): P, I and E with finite num and sig >= 0 (nothing else of them is read)."""
    return (isinstance(variants, dict)
            and all(isinstance(variants.get(v), dict) and finite_at_least(variants[v].get("num"), 0)
                    and finite_at_least(variants[v].get("sig"), 0) for v in VARIANTS))


def unorm_ok(row):
    """(c): 72 matrices with finite p_norm, u_norm and c > 0."""
    mats = row.get("matrices")
    return (isinstance(mats, list) and len(mats) == N_MATRICES
            and all(isinstance(m, dict) and all(finite_at_least(m.get(k), 0, strict=True)
                                                for k in ("p_norm", "u_norm", "c")) for m in mats))


def composite_ok(row):
    """(d): main, variants and description there; main's variants P, I and E finite num and sig >= 0; main.weights 72
    finite values > 0."""
    main = row.get("main")
    if not (isinstance(main, dict) and isinstance(row.get("variants"), dict)
            and isinstance(row.get("description"), dict)):
        return False
    w = main.get("weights")
    return (variants_ok(main.get("variants")) and isinstance(w, list) and len(w) == N_MATRICES
            and all(finite_at_least(x, 0, strict=True) for x in w))


def shape_checks(kind, row):
    """{check: yes/no} of a point whose open status is ok (done); {} otherwise."""
    if row is None:
        return {}
    if kind in ("cbs_probe", "cbs_train"):
        return dict(a=matrices_ok(row), b=variants_ok((row.get("estimates") or {}).get("variants")))
    if kind == "cbs_unorm":
        return dict(c=unorm_ok(row))
    return dict(d=composite_ok(row))


# ----------------------------------------------------------------------------- points

def point_of(kind, step, source, row, event, radius):
    """The open fields of one point; row is the closed record's row (or None), event its cbs_events row (or None)."""
    status = None
    if event is not None:
        status = event.get("status")
    elif row is not None:
        status = open_status(kind, row.get("status"))
    text = None  # read for its kind and exception type only
    if status in ("invalid", "error"):
        if event is not None and event.get("error"):
            text = event["error"]
        elif row is not None:
            text = row.get("error") or row.get("reason")
    lr = (row or {}).get("lr_mult")
    out = dict(kind=kind, step=step, source=source, tokens=(row or {}).get("tokens"),
               m=(event or {}).get("m") if kind != "cbs_probe" else (row or event or {}).get("m"),
               block=((row or {}).get("block") or {}).get("index") if kind == "cbs_probe" else None,
               status=status, row=row is not None,
               reason_kind=kind_of(text) if status in ("invalid", "error") else None,
               exception_type=exception_type(text) if status in ("invalid", "error") else None,
               seconds=None, event_seconds=None, sync_seconds=None, first_call=None, gpu_memory_before=None,
               gpu_memory_after=None, w_frob_rel_diff_max=None,
               lr_mult=lr if is_number(lr) else None, lr_at_least_floor=(lr >= LR_FLOOR) if is_number(lr) else None,
               shape=shape_checks(kind, row) if status in ("ok", "done") else {})
    if kind != "cbs_composite":  # never a composite's seconds (spec 12-1 revision 2-8)
        out["seconds"] = total_seconds((row or {}).get("seconds"))
        out["event_seconds"] = (event or {}).get("seconds")
    if kind in ("cbs_probe", "cbs_train"):
        out.update(first_call=(row or {}).get("first_call") if kind == "cbs_probe" else None,
                   sync_seconds=(event or {}).get("sync_seconds"),
                   gpu_memory_before=(event or {}).get("gpu_memory_before"),
                   gpu_memory_after=(event or {}).get("gpu_memory_after"),
                   w_frob_rel_diff_max=w_rel((event or {}).get("w_frob"), radius))
    return out


def collect_points(records, events, radius):
    """The points of the run: every row of the four records and every point event, matched by kind, step and (for a
    composite) source."""
    keyed = {}
    for kind in RECORDS:
        for row in records.get(kind) or []:
            if row.get("kind") != ROW_KIND[kind] or not isinstance(row.get("step"), int):
                raise FormError(f"{kind}.jsonl has a row of another kind or without a step")
            if kind == "cbs_composite" and row.get("source") not in ("probe", "train"):
                raise FormError("cbs_composite.jsonl has a row without its source")
            key = (kind, row["step"], row.get("source") if kind == "cbs_composite" else None)
            if key in keyed and keyed[key][0] is not None:
                raise FormError(f"{kind}.jsonl has two rows of step {row['step']}")
            keyed[key] = (row, None)
    of_event = {v: k for k, v in POINT_EVENT.items()}
    for ev in events:
        kind = of_event.get(ev.get("kind"))
        if kind is None:
            continue
        key = (kind, ev["step"], ev.get("source") if kind == "cbs_composite" else None)
        keyed[key] = (keyed.get(key, (None, None))[0], ev)  # a point has one event
    order = {k: i for i, k in enumerate(RECORDS)}
    return [point_of(kind, step, source, row, ev, radius)
            for (kind, step, source), (row, ev) in sorted(keyed.items(), key=lambda x: (x[0][1], order[x[0][0]],
                                                                                         x[0][2] or ""))]


# ----------------------------------------------------------------------------- the open copies (sec. 5.2)

def metrics_open(rows, raw):
    """The lines of metrics_open.jsonl: a grad row without its closed fields, an eval, lr or save row as written;
    FormError for a row of another kind."""
    out = []
    for n, (row, line) in enumerate(zip(rows, raw), 1):
        if row.get("kind") not in METRIC_KINDS:
            raise FormError(f"{METRICS} row {n} is of a kind outside the allow-list {METRIC_KINDS}")
        if row.get("kind") == "grad":
            out.append(json.dumps({k: v for k, v in row.items() if k not in GRAD_CLOSED}))
        else:
            out.append(line)
    return out


def events_open(events):
    """The lines of cbs_events_open.jsonl; FormError if a row has a kind or a field outside the allow-list."""
    out = []
    for n, ev in enumerate(events, 1):
        form = EVENT_FORMS.get(ev.get("kind"))
        if form is None:
            raise FormError(f"{EVENTS} row {n} is of a kind outside the allow-list")
        bad = misfits(ev, form)
        if bad:
            raise FormError(f"{EVENTS} row {n} ({ev.get('kind')}) departs from the allow-list: {bad[:3]}")
        out.append(json.dumps({k: (kind_of(v) if k in EVENT_TEXTS else v) for k, v in ev.items()}))
    return out


def error_types(errors):
    """{exception type: count} of the summary's errors ("other" when the text names none)."""
    out = {}
    for text in errors:
        t = exception_type(text) or "other"
        out[t] = out.get(t, 0) + 1
    return out


def summary_open(summary):
    """cbs_summary_open.json; FormError if a field is outside the allow-list."""
    bad = misfits(summary, SUMMARY_FORM)
    if bad:
        raise FormError(f"{SUMMARY} departs from the allow-list: {bad[:3]}")
    return {k: (error_types(v) if k == "errors" else v) for k, v in summary.items()}


# ----------------------------------------------------------------------------- the check

def planned_of(summary, events):
    """[(kind, step, source)] of the points planned: the summary's points and unorm_points, each probe and microbatch
    point with its composite; without a summary, the points that cbs_events.jsonl shows started."""
    out = set()
    if summary is not None:
        pts = summary.get("points") or {}
        for src, kind in (("probe", "cbs_probe"), ("train", "cbs_train")):
            for s, _ in pts.get(src) or []:
                out.update({(kind, s, None), ("cbs_composite", s, src)})
        out.update(("cbs_unorm", s, None) for s in summary.get("unorm_points") or [])
    else:
        for ev in events:
            if ev.get("kind") == "probe_step":
                out.update({("cbs_probe", ev["step"], None), ("cbs_composite", ev["step"], "probe")})
            elif ev.get("kind") == "train_step":
                out.update({("cbs_train", ev["step"], None), ("cbs_composite", ev["step"], "train")})
            elif ev.get("kind") == "unorm_step":
                out.add(("cbs_unorm", ev["step"], None))
    return sorted(out, key=lambda x: (x[1], x[0], x[2] or ""))


def read_probe_meta(path):
    if path is None:
        return None
    try:
        meta = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise FormError(f"the probe meta {Path(path).name} cannot be read ({type(e).__name__})") from None
    if not isinstance(meta, dict):
        raise FormError(f"the probe meta {Path(path).name} is not a JSON object")
    return dict(stopped_at=meta.get("stopped_at"), stop=meta.get("stop"))


def check(sweep_out, expect_steps=(), probe_meta=None):
    """The result dict (written to --out) and {open file name: its lines or object} (None if an input failed)."""
    sweep_out = Path(sweep_out)
    result = dict(sweep_out=str(sweep_out), expect_steps=list(expect_steps), probe_meta=probe_meta, inputs={})
    try:
        meta = read_probe_meta(probe_meta)
        for name in (EVENTS, METRICS):
            if not (sweep_out / name).is_file():
                raise FormError(f"{name} is missing")
        events, _, bad_events = read_rows(sweep_out / EVENTS)
        summary = None
        if (sweep_out / SUMMARY).is_file():
            try:
                summary = json.loads((sweep_out / SUMMARY).read_text())
            except (OSError, ValueError) as e:
                raise FormError(f"{SUMMARY} cannot be read ({type(e).__name__})") from None
            if not isinstance(summary, dict):
                raise FormError(f"{SUMMARY} is not a JSON object")
        metrics, raw, bad_metrics = read_rows(sweep_out / METRICS)
        records, unreadable = {}, {EVENTS: bad_events, METRICS: bad_metrics}
        for name in RECORDS:
            path = sweep_out / f"{name}.jsonl"
            if path.is_file():
                records[name], _, unreadable[f"{name}.jsonl"] = read_rows(path)
        for name in (EVENTS, SUMMARY):  # the open inputs only: a closed file's hash is in the ledger
            if (sweep_out / name).is_file():
                result["inputs"][name] = sha256_file(sweep_out / name)
        opened = {OPEN_EVENTS_FILE: events_open(events), OPEN_METRICS: metrics_open(metrics, raw)}
        if summary is not None:
            opened[OPEN_SUMMARY_FILE] = summary_open(summary)
        radius = [e for e in events if e.get("kind") == "radius"]
        if len(radius) != 1:
            raise FormError(f"{EVENTS} has {len(radius)} radius rows (1 expected)")
        points = collect_points(records, events, radius[0]["w_frob"])
    except FormError as e:
        return dict(result, exit=2, gate_ok=False, reasons=[str(e)]), None
    planned = planned_of(summary, events)
    have = {(p["kind"], p["step"], p["source"]) for p in points if p["row"]}
    missing = [dict(kind=k, step=s, source=src) for k, s, src in planned if (k, s, src) not in have]
    counts = {}
    for p in points:
        c = counts.setdefault(p["kind"], {})
        c[str(p["status"])] = c.get(str(p["status"]), 0) + 1
    by = {(p["kind"], p["step"], p["source"]): p for p in points}
    expect = []
    for s in expect_steps:
        need = dict(probe=("cbs_probe", s, None), train=("cbs_train", s, None), unorm=("cbs_unorm", s, None),
                    composite_probe=("cbs_composite", s, "probe"), composite_train=("cbs_composite", s, "train"))
        got = {name: (by[k]["status"] if k in by and by[k]["row"] else None) for name, k in need.items()}
        expect.append(dict(step=s, **got, ok=all(v in ("ok", "done") for v in got.values())))
    metric_counts = {}
    for row in metrics:
        metric_counts[str(row.get("kind"))] = metric_counts.get(str(row.get("kind")), 0) + 1
    shape = {}
    for p in points:
        for k, v in p["shape"].items():
            s = shape.setdefault(k, dict(yes=0, no=0))
            s["yes" if v else "no"] += 1
    errors = (summary or {}).get("errors") or []
    gpu = [m["max_allocated"] for e in events for m in (e.get("gpu_memory_before"), e.get("gpu_memory_after"))
           if isinstance(m, dict) and is_number(m.get("max_allocated"))]
    w_all = [p["w_frob_rel_diff_max"] for p in points if p["w_frob_rel_diff_max"] is not None]
    reasons = []
    bad_points = [p for p in points if p["status"] in ("invalid", "error")]
    if bad_points:
        kinds = sorted({str(p["reason_kind"]) for p in bad_points})
        reasons.append(f"{len(bad_points)} invalid or error points (kinds: {', '.join(kinds)})")
    bad = [e["step"] for e in expect if not e["ok"]]
    if bad:
        reasons.append(f"--expect-steps not ok at steps {bad}")
    if missing:
        reasons.append(f"{len(missing)} planned points without a row")
    no = sorted(k for k, v in shape.items() if v["no"])
    if no:
        reasons.append(f"shape checks not passed: {', '.join(no)}")
    if errors:
        reasons.append(f"{len(errors)} errors in the summary (types: {', '.join(sorted(error_types(errors)))})")
    if any(unreadable.values()):
        reasons.append(f"unreadable lines in {sorted(k for k, v in unreadable.items() if v)}")
    terminated = (summary or {}).get("terminated")
    if summary is None:
        reasons.append("no summary (cbs_summary.json is missing; the points are counted from cbs_events.jsonl)")
    elif summary.get("finished") is not True:
        stopped_here = (meta is not None and meta.get("stopped_at") == PROBE_STOP and meta.get("stop") == PROBE_STOP
                        and terminated is None)
        if not stopped_here:
            reasons.append("the summary says finished false" + (f" (terminated {terminated})" if terminated else "")
                           + ("" if meta is None else "; probe_meta.json does not show the stop at PROBE_STOP"))
    result.update(
        exit=1 if reasons else 0, reasons=reasons, gate_ok=not reasons, points=points, counts=counts,
        planned_points=[dict(kind=k, step=s, source=src) for k, s, src in planned], missing_points=missing,
        expect=expect, shape_checks=shape, metrics_rows=metric_counts, summary_present=summary is not None,
        summary_finished=None if summary is None else summary.get("finished"), summary_terminated=terminated,
        probe_stopped_at=None if meta is None else meta.get("stopped_at"),
        probe_stop=None if meta is None else meta.get("stop"),
        errors_count=len(errors), errors_types=error_types(errors), unreadable_lines=unreadable,
        w_frob_rel_diff_max=max(w_all) if w_all else None, gpu_memory_max=max(gpu) if gpu else None)
    return result, opened


def point_line(p):
    def yn(v):
        return "-" if v is None else ("yes" if v else "no")
    sec = p["seconds"]
    shape = " ".join(f"{k} {yn(v)}" for k, v in sorted(p["shape"].items())) or "-"
    return (f"{p['kind']}{'.' + p['source'] if p['source'] else ''} step {p['step']} m {p['m']} block {p['block']} "
            f"{p['status']} reason {p['reason_kind'] or '-'} shape {shape} lr>=0.1 {yn(p['lr_at_least_floor'])}"
            + ("" if p["kind"] == "cbs_composite" else f" seconds {'-' if sec is None else f'{sec:.3f}'}"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-steps", default="")
    ap.add_argument("--probe-meta", default="")
    args = ap.parse_args(argv)
    out, sweep_out = Path(args.out), Path(args.sweep_out)
    targets = [out] + [sweep_out / n for n in (OPEN_METRICS, OPEN_EVENTS_FILE, OPEN_SUMMARY_FILE)]
    if any(p.exists() for p in targets):
        print(f"ERROR: one of {[str(p) for p in targets]} exists; nothing is replaced", file=sys.stderr)
        return 2
    try:
        steps = [int(x) for x in args.expect_steps.split(",")] if args.expect_steps else []
    except ValueError:
        print(f"ERROR: --expect-steps must be comma-separated steps, not {args.expect_steps!r}", file=sys.stderr)
        return 2
    try:
        result, opened = check(sweep_out, steps, args.probe_meta or None)
        console = [point_line(p) for p in result.get("points", [])]
    except Exception as e:  # noqa: BLE001 - only the type, never the message (it may hold a value)
        result = dict(sweep_out=args.sweep_out, expect_steps=steps, exit=2, gate_ok=False,
                      reasons=[f"unexpected error: {type(e).__name__}"])
        opened, console = None, []
    if opened is not None:
        result["open_files"] = {}
        for name, content in opened.items():
            with open(sweep_out / name, "x") as f:
                f.write("".join(line + "\n" for line in content) if isinstance(content, list)
                        else json.dumps(content, indent=1) + "\n")
            result["open_files"][name] = str(sweep_out / name)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    for line in console:
        print(line)
    print(f"counts {json.dumps(result.get('counts', {}), sort_keys=True)}")
    print(f"blind_check exit {result['exit']} (gate_ok {result['gate_ok']}): {'; '.join(result['reasons']) or 'ok'} "
          f"-> {out}")
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
