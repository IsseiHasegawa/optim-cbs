"""exp07 TODO7 (Figure D; todo/todo7.md "再開の仕様", approved 2026-12-27; the part 20a request of 2026-12-29, sec. 4):
the pieces and decisions of a measured point, how a resumed or inherited trial uses them, how a stop is classified,
the lock, and the planner that says what to measure or decide next. Writes only where a caller asks
(write_piece, write_decision, move_aside, write_inherit); prints nothing.

Folders: <root>/todo7/probe/<point>/a<trial>/ with pieces/, decisions/, aside/<UTC>/ (unconfirmed files moved out of
the way) and inherit.json (only in a trial that inherits). A piece is <kind>_<4-digit number> (no value, b, k, arm or
history in the name; the number counts the pieces of the point in planned order and goes on across trials); a
decision is d<3-digit number>_<kind>. Each has <name>.json and, written last, <name>.sha256.json naming its files with
their SHA-256 (todo5_estimate's form). A piece or decision is confirmed when that file is there and every file it names
matches; a mismatch stops (nothing is written over).

The planner (next_action) is a pure function of (point_ctx, records, now_inputs): it walks the order of request 4.5
from the start, takes the confirmed pieces and decisions it finds, and returns the first thing missing: a piece to
measure, a decision to write, a consult (waiting for consult_answer) or the end. A recorded decision is never
computed again (its value is read back; the SHA-256 of the pieces it names must still match). The cap check (used >=
cap: cap_reached) and the point check are made before the first piece of a new point only (the chat's answer of
2026-12-29: request 3.13's "piece" read as todo7's "point"); a point is one (arm, b) of stages 2 to 4, stage 1's 8
pieces, or one preparation piece. recompute_decisions walks the same order over recorded pieces and decisions,
computing every decision again, and says where the first difference is (request 4.6 (b)).

P2's planner reads six kinds of P1's decisions (include, grids, unmeasurable, cap_reached, point_check and
consult_answer: the chat's answer of 2026-12-29), so that (x) dropped by a point check, and a cap raised by a consult
answer, are seen.
"""
import functools
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
StopAndAsk = R.StopAndAsk
INF = math.inf

POINT_NAMES = {1: "l3_b262144_s2_P1", 2: "l3_b262144_s2_P2"}
PIECE_FORMAT = "exp07-todo7-piece-1"
DECISION_FORMAT = "exp07-todo7-decision-1"
PIECE_KINDS = ("base", "inf", "round", "alpha_inf", "s1", "s2", "s3", "s4", "s4ii", "c256")
PIECE_FIELDS = ("format", "name", "point", "trial", "kind", "stage", "grid_version", "arm", "b", "histories", "k",
                "planned_after", "first_measurement", "code_sha256", "commit", "gpu_name", "torch", "cuda", "payload")
ENV_FIELDS = ("code_sha256", "commit", "gpu_name", "torch", "cuda")
DECISION_KINDS = ("eta_star", "grid", "b1hat", "tau", "edge", "unmeasurable", "grids", "include", "point_check",
                  "extend", "p2_reestimate", "consult", "consult_answer", "cap_reached", "done")
DECISION_FIELDS = ("format", "number", "kind", "point", "trial", "grid_version", "value", "inputs", "marks",
                   "rules_sha256")
TIME_KINDS = ("include", "point_check", "p2_reestimate", "cap_reached")
P1_KINDS_FOR_P2 = ("include", "grids", "unmeasurable", "cap_reached", "point_check", "consult_answer")
RULE_FILES = ("todo7_rules.py", "todo7_records.py", "todo7_compute.py")
CONSULT_OPTIONS = (dict(choice="a", text="add time to the cap (the rules stay as they are)"),
                   dict(choice="b", text="stop where the measurement is and report"))
STAGE_OF = dict(s1=1, s2=2, s3=3, s4=4, s4ii=4, c256=4)
LOCK_STALE_S = 30 * 60
STOPS = ("disconnect", "drive_failure", "tool_exception", "end")  # 切断, Driveの失敗, 道具の例外, 終わり


# ----------------------------------------------------------------------------- JSON forms

def unjson(x):
    """figb_estimate.jsonable's forms back to floats ({"infinite": true}, with "sign": "negative", {"nan": true})."""
    if isinstance(x, dict):
        if x == {"nan": True}:
            return math.nan
        if x == {"infinite": True}:
            return INF
        if x == {"infinite": True, "sign": "negative"}:
            return -INF
        return {k: unjson(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unjson(v) for v in x]
    return x


def text_of(obj):
    return C.json_text(FE.jsonable(obj))


def normal(obj):
    """The value as it reads back from its JSON (tuples as lists, keys as strings, the infinite forms as floats)."""
    return unjson(json.loads(text_of(obj)))


@functools.lru_cache(maxsize=None)
def rules_sha256():
    return {f: C.sha256_file(HERE / f) for f in RULE_FILES}


# ----------------------------------------------------------------------------- 4.1: places and names

def point_dir(root, point):
    return Path(root) / "todo7" / "probe" / point


def trial_dir(root, point, trial):
    return point_dir(root, point) / f"a{trial}"


def piece_name(kind, number):
    if kind not in PIECE_KINDS:
        raise StopAndAsk(f"unknown piece kind {kind}")
    return f"{kind}_{number:04d}"


def piece_number(name):
    return int(name.rsplit("_", 1)[1])


def decision_name(number, kind):
    if kind not in DECISION_KINDS:
        raise StopAndAsk(f"unknown decision kind {kind}")
    return f"d{number:03d}_{kind}"


def histories_of(n_hist):
    """The pieces' history ranges of a version (i) point: 8 each."""
    hs = list(R.HISTORIES[n_hist][0]) + list(R.HISTORIES[n_hist][1])
    return [hs[i:i + 8] for i in range(0, len(hs), 8)]


# ----------------------------------------------------------------------------- 4.3: confirmed or not

def _sha_file(prefix):
    return prefix.with_name(prefix.name + ".sha256.json")


def piece_state(path_prefix):
    """None when <prefix>.sha256.json is not there; True when every file it names is there with its SHA-256 and it
    names at least one; StopAndAsk otherwise (nothing is written over)."""
    prefix = Path(path_prefix)
    sf = _sha_file(prefix)
    if not sf.is_file():
        return None
    try:
        shas = json.loads(sf.read_text())
    except ValueError:
        raise StopAndAsk(f"{sf.name} does not parse") from None
    if not isinstance(shas, dict) or not shas:
        raise StopAndAsk(f"{sf.name} names no file")
    for name, sha in shas.items():
        f = prefix.parent / name
        if not f.is_file() or C.sha256_file(f) != sha:
            raise StopAndAsk(f"{sf.name}: {name} is not there with its SHA-256; nothing is written over")
    return True


def _write_set(folder, name, doc, extra=None):
    folder = Path(folder)
    prefix = folder / name
    if _sha_file(prefix).exists() or (folder / f"{name}.json").exists():
        raise StopAndAsk(f"{name} is already there; nothing is written over")
    files = []
    for fname, data in sorted((extra or {}).items()):
        f = folder / fname
        if not fname.startswith(name + ".") or f.exists():
            raise StopAndAsk(f"{name}: the extra file {fname} is not <name>.<ext> or is already there")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_bytes(data)
        if tmp.read_bytes() != data:
            raise StopAndAsk(f"{fname} did not read back as written")
        tmp.replace(f)
        files.append(f)
    js = folder / f"{name}.json"
    C.write_checked(js, text_of(doc))
    files.append(js)
    C.write_checked(_sha_file(prefix), C.json_text({f.name: C.sha256_file(f) for f in files}))
    return C.sha256_file(js)


def check_piece_doc(doc):
    if not isinstance(doc, dict) or any(k not in doc for k in PIECE_FIELDS):
        raise StopAndAsk(f"a piece lacks one of {list(PIECE_FIELDS)}")
    if doc["format"] != PIECE_FORMAT or doc["kind"] not in PIECE_KINDS:
        raise StopAndAsk(f"piece {doc.get('name')}: format or kind is not todo7's")
    if not isinstance(doc["payload"], dict):
        raise StopAndAsk(f"piece {doc['name']}: payload is not a dict")


def make_piece_doc(action, env, payload, **extra):
    """A piece's record from the planner's action, the process's environment (code_sha256, commit, gpu_name, torch,
    cuda) and the measured payload; part 21a may add fields (extra)."""
    doc = dict(format=PIECE_FORMAT)
    for k in PIECE_FIELDS[1:13]:
        doc[k] = action[k]
    for k in ENV_FIELDS:
        doc[k] = env[k]
    doc["payload"] = payload
    for k in ("q", "s", "n_lags", "K", "candidates_k", "with_constants"):
        doc[k] = action.get(k)
    doc.update(extra)
    return doc


def write_piece(trial_dir_, doc, extra=None):
    """The piece's files (extra: {file name: bytes}), then <name>.json, then <name>.sha256.json; returns the SHA-256
    of <name>.json."""
    check_piece_doc(doc)
    return _write_set(Path(trial_dir_) / "pieces", doc["name"], doc, extra)


def check_decision_doc(doc):
    if not isinstance(doc, dict) or any(k not in doc for k in DECISION_FIELDS):
        raise StopAndAsk(f"a decision lacks one of {list(DECISION_FIELDS)}")
    if doc["format"] != DECISION_FORMAT or doc["kind"] not in DECISION_KINDS:
        raise StopAndAsk(f"decision {doc.get('number')}: format or kind is not todo7's")


def write_decision(trial_dir_, doc):
    check_decision_doc(doc)
    return _write_set(Path(trial_dir_) / "decisions", decision_name(doc["number"], doc["kind"]), doc)


def consult_answer_doc(point_ctx, number, choice, cap_s=None):
    """The decision part 21b writes with the user's answer to a consult: (a) with the new cap in seconds, or (b)."""
    if choice not in ("a", "b") or (choice == "a" and not R.finite_pos(cap_s)):
        raise StopAndAsk("a consult answer is (a) with a positive finite cap, or (b)")
    return dict(format=DECISION_FORMAT, number=number, kind="consult_answer", point=point_ctx["point"],
                trial=point_ctx["trial"], grid_version=None, value=dict(choice=choice, cap_s=cap_s if choice == "a"
                                                                         else None),
                inputs=dict(pieces=[]), marks=[], rules_sha256=rules_sha256())


def _prefixes(folder):
    out = {}
    if Path(folder).is_dir():
        for f in sorted(Path(folder).iterdir()):
            if f.is_file():
                out.setdefault(f.name.split(".", 1)[0], []).append(f)
    return out


def read_trial(trial_dir_):
    """The trial's confirmed pieces and decisions ({name, sha256, doc}) and the names that are not confirmed."""
    td = Path(trial_dir_)
    pieces, decisions, unconfirmed = {}, [], []
    for sub, out in (("pieces", pieces), ("decisions", decisions)):
        for prefix in _prefixes(td / sub):
            state = piece_state(td / sub / prefix)
            if state is None:
                unconfirmed.append(f"{sub}/{prefix}")
                continue
            js = td / sub / f"{prefix}.json"
            if not js.is_file():
                raise StopAndAsk(f"{sub}/{prefix}: confirmed without {prefix}.json")
            try:
                doc = json.loads(js.read_text())
            except ValueError:
                raise StopAndAsk(f"{sub}/{prefix}.json does not parse") from None
            entry = dict(name=prefix, sha256=C.sha256_file(js), doc=doc)
            if sub == "pieces":
                check_piece_doc(doc)
                if doc["name"] != prefix:
                    raise StopAndAsk(f"pieces/{prefix}.json names another piece")
                pieces[prefix] = entry
            else:
                check_decision_doc(doc)
                if decision_name(doc["number"], doc["kind"]) != prefix:
                    raise StopAndAsk(f"decisions/{prefix}.json names another decision")
                decisions.append(entry)
    decisions.sort(key=lambda e: e["doc"]["number"])
    return dict(pieces=pieces, decisions=decisions, unconfirmed=unconfirmed)


def move_aside(trial_dir_, utc):
    """Every file of an unconfirmed piece or decision to aside/<utc>/pieces|decisions/ (no value is mixed in); the
    names moved."""
    td = Path(trial_dir_)
    moved = []
    for sub in ("pieces", "decisions"):
        for prefix, files in _prefixes(td / sub).items():
            if piece_state(td / sub / prefix) is not None:
                continue
            dest = td / "aside" / utc / sub
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                if (dest / f.name).exists():
                    raise StopAndAsk(f"aside/{utc}/{sub}/{f.name} is already there")
                shutil.move(str(f), str(dest / f.name))
            moved.append(f"{sub}/{prefix}")
    return moved


def usable(pieces, env, accept_commits=()):
    """Request 4.3: the confirmed pieces whose code_sha256, commit, gpu_name, torch and cuda are the process's
    (commits in accept_commits count as the process's: the same trial after recompute_decisions found every decision
    the same). Returns (usable, not usable names, commit differs)."""
    ok, bad, commit_differs = {}, [], False
    for name, e in pieces.items():
        d = e["doc"]
        same_commit = d["commit"] == env["commit"] or d["commit"] in accept_commits
        if not same_commit:
            commit_differs = True
        if same_commit and all(d[k] == env[k] for k in ENV_FIELDS if k != "commit"):
            ok[name] = e
        else:
            bad.append(name)
    return ok, bad, commit_differs


def load_records(point_dir_, trial, env, accept_commits=()):
    """The records the planner reads for trial a<trial>: the inherited pieces and decisions (inherit.json, checked by
    SHA-256 in the older trial's folder) and the trial's own usable confirmed ones. Unconfirmed files must have been
    moved aside first. env None (part 20b's analysis, on a CPU runtime): every confirmed piece of the trial, with no
    choice by environment."""
    td = Path(point_dir_) / f"a{trial}"
    own = read_trial(td)
    if own["unconfirmed"]:
        raise StopAndAsk(f"a{trial} has unconfirmed files; move them aside first")
    if env is None:
        pieces, bad, commit_differs = dict(own["pieces"]), [], False
    else:
        pieces, bad, commit_differs = usable(own["pieces"], env, accept_commits)
    decisions = list(own["decisions"])
    inh = td / "inherit.json"
    inherited = []
    if inh.is_file():
        doc = C.read_json(inh)
        old = Path(point_dir_) / f"a{doc['from_trial']}"
        old_rec = read_trial(old)
        for kind, have in (("pieces", old_rec["pieces"]), ("decisions", {e["name"]: e for e in old_rec["decisions"]})):
            for ref in doc[kind]:
                e = have.get(ref["name"])
                if e is None or e["sha256"] != ref["sha256"]:
                    raise StopAndAsk(f"inherit.json: {ref['name']} is not in a{doc['from_trial']} with its SHA-256")
                if kind == "pieces":
                    if ref["name"] in pieces:
                        raise StopAndAsk(f"inherit.json: {ref['name']} is also a piece of a{trial}")
                    pieces[ref["name"]] = e
                    inherited.append(ref["name"])
                else:
                    decisions.append(e)
        decisions.sort(key=lambda e: e["doc"]["number"])
    return dict(pieces=pieces, decisions=decisions, not_usable=bad, commit_differs=commit_differs,
                inherited=inherited)


def number_from(point_dir_, trial):
    """The first piece number of trial a<trial>: 1 + the largest number used by the earlier trials (pieces and
    aside)."""
    top = 0
    pd = Path(point_dir_)
    for t in range(1, trial):
        td = pd / f"a{t}"
        folders = [td / "pieces"] + ([p / "pieces" for p in sorted((td / "aside").iterdir())]
                                     if (td / "aside").is_dir() else [])
        for folder in folders:
            for prefix in _prefixes(folder):
                top = max(top, piece_number(prefix))
    return top + 1


# ----------------------------------------------------------------------------- 4.6: inheriting

def inherit_or_restart(changed_files, measurement_files):
    """Request 4.6 (b): "restart" (a new trial from the start) when a measurement file is among the changed files
    (git diff --name-only; an entry matches the path or its last parts), "inherit" otherwise."""
    for f in changed_files:
        for m in measurement_files:
            if f == m or f.endswith("/" + m):
                return "restart"
    return "inherit"


def inherit_doc(from_trial, d, decisions, pieces):
    """inherit.json: the decisions before d and the pieces planned before decision d (planned_after < d)."""
    return dict(from_trial=from_trial, first_differing=d,
                decisions=[dict(name=e["name"], sha256=e["sha256"]) for e in decisions if e["doc"]["number"] < d],
                pieces=[dict(name=n, sha256=e["sha256"]) for n, e in sorted(pieces.items())
                        if e["doc"]["planned_after"] < d])


def write_inherit(trial_dir_, doc):
    f = Path(trial_dir_) / "inherit.json"
    if f.exists():
        raise StopAndAsk("inherit.json is already there")
    C.write_checked(f, C.json_text(doc))


# ----------------------------------------------------------------------------- 4.7: stops and locks

def classify_stop(start_row, end_row):
    """disconnect: no end row; drive_failure: an exception with drive_io true; tool_exception: an exception without
    drive_io true, or no exception and a non-zero exit code; end: no exception and exit code 0."""
    if not isinstance(start_row, dict):
        raise StopAndAsk("a process has no start row")
    if end_row is None:
        return "disconnect"
    exc = end_row.get("exception_type")
    if exc:
        return "drive_failure" if end_row.get("drive_io") is True else "tool_exception"
    return "end" if end_row.get("exit_code") == 0 else "tool_exception"


def _epoch(t):
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t)
    import datetime
    return datetime.datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp()


def lock_ok(locks, now, me):
    """False (consult) when a lock of another process (runtime_id, boot_id, pid) without process_end has its last
    record less than 30 minutes before now; 30 minutes exactly is old enough."""
    mine = (me.get("runtime_id"), me.get("boot_id"), me.get("pid"))
    for lk in locks:
        if (lk.get("runtime_id"), lk.get("boot_id"), lk.get("pid")) == mine or lk.get("process_end"):
            continue
        last = lk.get("last_record") or lk.get("time")
        if _epoch(now) - _epoch(last) < LOCK_STALE_S:
            return False
    return True


# ----------------------------------------------------------------------------- 4.8: counts

def piece_counts(point_dir_):
    """Per trial: confirmed pieces, pieces moved aside, inherited pieces, mirror failures (a piece's mirror.failures;
    0 when absent)."""
    out = {}
    pd = Path(point_dir_)
    for td in sorted((p for p in pd.iterdir() if p.is_dir() and p.name.startswith("a")), key=lambda p: int(p.name[1:])):
        rec = read_trial(td)
        aside = 0
        if (td / "aside").is_dir():
            for sub in sorted((td / "aside").iterdir()):
                aside += len(_prefixes(sub / "pieces"))
        inh = C.read_json(td / "inherit.json") if (td / "inherit.json").is_file() else None
        fails = 0
        for e in rec["pieces"].values():
            m = e["doc"].get("mirror")
            if isinstance(m, dict) and isinstance(m.get("failures"), int):
                fails += m["failures"]
        out[td.name] = dict(confirmed=len(rec["pieces"]), aside=aside,
                            inherited=len(inh["pieces"]) if inh else 0, mirror_failures=fails)
    return out


# ----------------------------------------------------------------------------- 4.5: the planner

class _Act(Exception):
    def __init__(self, action):
        super().__init__("action")
        self.action = action


class _End(Exception):
    pass


class _Diff(Exception):
    def __init__(self, number):
        super().__init__("differs")
        self.number = number


class _Same(Exception):
    pass


def piece_key(d):
    hs = d.get("histories")
    return (d["kind"], d.get("stage"), d.get("grid_version"), d.get("arm"), d.get("b"),
            tuple(hs) if hs is not None else None, d.get("k"))


def make_point_ctx(*, q, trial, lr, measure, env, measurement_files, cap_s=R.CAP_S, number_from_=1,
                   p1_decisions=None, p2_by_input=False):
    """The planner's view of a point: measure is {ok, why} (request 2.5); p2_by_input (P1 only) whether P2 may be
    measured by its input; p1_decisions (P2 only) the six kinds of P1's confirmed decisions as {name, sha256, doc}."""
    return dict(point=POINT_NAMES[q], q=q, trial=trial, _lr=lr, measure=dict(measure), env=dict(env),
                measurement_files=list(measurement_files), cap_s=cap_s, number_from=number_from_,
                arms=CP.arm_table(), p1_decisions=list(p1_decisions or []), p2_by_input=p2_by_input)


class Walk:
    def __init__(self, ctx, records, now, recompute=False):
        self.ctx, self.now, self.recompute = ctx, now, recompute
        self.q = ctx["q"]
        self.cap = ctx["cap_s"]
        self.pieces, self.by_name = {}, {}
        for name, e in records["pieces"].items():
            key = piece_key(e["doc"])
            if key in self.pieces:
                raise StopAndAsk(f"two pieces have the key of {name}")
            if e["doc"]["point"] != ctx["point"]:
                raise StopAndAsk(f"piece {name} is of another point")
            self.pieces[key] = e
            self.by_name[name] = e
        self.recorded = list(records["decisions"])
        for i, e in enumerate(self.recorded):
            if e["doc"]["number"] != i + 1 or e["doc"]["point"] != ctx["point"]:
                raise StopAndAsk(f"the decisions are not numbered 1, 2, ... of this point (at {e['name']})")
        self.pos = 0
        self.used = []
        self.version = None
        self.tau = None
        self.p1refs = None
        self.phase = "preparation_and_search"
        self.included, self.estimates, self.current = [], {}, None
        self.arm_status, self.arm_points = {}, {}
        # kept for replay's summary only (part 20b): values the walk computes anyway, never used by a decision
        self.seen, self.track, self.ix_skipped = {}, {}, []

    # ------------------------------------------------------------------ pieces

    def spec(self, kind, *, arm=None, b=None, histories=None, k=None, first=False, version=None, cand=None,
             n_lags=None):
        stage = STAGE_OF.get(kind)
        K = CP.K_OF[arm] if arm in CP.K_OF else None
        with_constants = bool(kind == "s4" and self.q == 1 and b == 256 and histories == list(range(1, 9)))
        return dict(kind=kind, stage=stage, grid_version=version, arm=arm, b=b, histories=histories, k=k,
                    first_measurement=first, q=self.q, s=stage, K=K, n_lags=n_lags if n_lags is not None else K,
                    candidates_k=cand, with_constants=with_constants or kind == "c256")

    def has(self, spec):
        return piece_key(spec) in self.pieces

    def take(self, spec):
        e = self.pieces.get(piece_key(spec))
        if e is None:
            if self.recompute:
                raise _Diff(self.pos + 1) if self.pos < len(self.recorded) else _Same()
            if self.pos < len(self.recorded):
                raise StopAndAsk(f"decision {self.pos + 1} is recorded after a piece that is not there")
            raise _Act(self.piece_action(spec))
        p = e["doc"].get("payload")
        if spec["with_constants"] and (not isinstance(p, dict) or "block_constants" not in p):
            raise StopAndAsk(f"piece {e['name']} has no block_constants")
        self.used.append(e)
        return e

    def piece_action(self, spec):
        own = [piece_number(n) for n, e in self.by_name.items() if e["doc"]["trial"] == self.ctx["trial"]]
        number = max([self.ctx["number_from"] - 1] + own) + 1
        a = dict(action="piece", name=piece_name(spec["kind"], number), point=self.ctx["point"],
                 trial=self.ctx["trial"], planned_after=self.pos)
        a.update({k: spec[k] for k in ("kind", "stage", "grid_version", "arm", "b", "histories", "k",
                                       "first_measurement", "q", "s", "n_lags", "K", "candidates_k",
                                       "with_constants")})
        return a

    def payload(self, e, key):
        return payload_of(e, key)

    def num(self, e, key):
        return num_of(e, key)

    def used_sizes(self):
        out = set()
        for e in self.used:
            d = e["doc"]
            if d["kind"] in ("base", "inf", "round", "alpha_inf"):
                out.add(CP.MB)
            else:
                out |= R.sizes_of(d["b"])
        return out

    # ------------------------------------------------------------------ decisions

    def _time_of(self, rec_doc):
        t = (rec_doc.get("inputs") or {}).get("time")
        if not isinstance(t, dict):
            raise StopAndAsk(f"decision {rec_doc['number']} has no time inputs")
        return t

    def decide(self, kind, compute, pieces=(), time=False, version="current"):
        number = self.pos + 1
        if self.pos < len(self.recorded) and not self.recompute:
            doc = self.recorded[self.pos]["doc"]
            if doc["kind"] != kind:
                raise StopAndAsk(f"decision {number} is {doc['kind']}; the plan needs {kind} there")
            for ref in doc["inputs"].get("pieces") or []:
                e = self.by_name.get(ref["name"])
                if e is None or e["sha256"] != ref["sha256"]:
                    raise StopAndAsk(f"decision {number}: piece {ref['name']} is not there with its SHA-256")
            self.pos += 1
            return unjson(doc["value"])
        if self.recompute and self.pos >= len(self.recorded):
            raise _Same()
        now = self.now
        if self.recompute:
            rec = self.recorded[self.pos]["doc"]
            if rec["kind"] != kind:
                raise _Diff(number)
            if time:
                now = dict(timecheck=self._time_of(rec)["timecheck"], used_s=self._time_of(rec)["used_s"])
        elif time and now is None:
            raise StopAndAsk(f"a {kind} decision needs now_inputs")
        value, marks = compute(now)
        inputs = dict(pieces=[dict(name=e["name"], sha256=e["sha256"]) for e in pieces])
        if time:
            inputs["time"] = dict(timecheck=now["timecheck"], used_s=now["used_s"], cap_s=self.cap)
        if number == 1 and self.p1refs is not None:
            inputs["p1_decisions"] = self.p1refs
        doc = dict(format=DECISION_FORMAT, number=number, kind=kind, point=self.ctx["point"],
                   trial=self.ctx["trial"], grid_version=self.version if version == "current" else version,
                   value=value, inputs=inputs, marks=list(marks), rules_sha256=rules_sha256())
        doc = normal(doc)
        if self.recompute:
            rec = self.recorded[self.pos]["doc"]
            if text_of(rec["value"]) != text_of(FE.jsonable(doc["value"])) or rec["marks"] != doc["marks"]:
                raise _Diff(number)
            self.pos += 1
            return doc["value"]
        raise _Act(dict(action="decision", decision=FE.jsonable(doc)))

    def answer(self):
        if self.pos < len(self.recorded):
            doc = self.recorded[self.pos]["doc"]
            if doc["kind"] == "consult_answer":
                self.pos += 1
                v = unjson(doc["value"])
                if v.get("choice") not in ("a", "b") or (v["choice"] == "a" and not R.finite_pos(v.get("cap_s"))):
                    raise StopAndAsk(f"decision {doc['number']}: the consult answer is not (a) with a cap or (b)")
                return v
            if self.recompute:
                raise _Diff(self.pos + 1)
            raise StopAndAsk(f"decision {self.pos + 1} is {doc['kind']}; the plan waits for a consult answer")
        if self.recompute:
            raise _Same()
        last = self.recorded[-1]["doc"] if self.recorded else None
        raise _Act(dict(action="consult", reason=unjson(last["value"]) if last else None,
                        options=[dict(o) for o in CONSULT_OPTIONS]))

    def consult(self, why):
        self.decide("consult", lambda now: (dict(why, options=[dict(o) for o in CONSULT_OPTIONS]), []))
        ans = self.answer()
        if ans["choice"] == "a":
            self.cap = float(ans["cap_s"])
            return
        self.decide("cap_reached", lambda now: (self.cap_value("consult_answer_b"), []))
        raise _End()

    def cap_value(self, why):
        cur = None
        if self.current is not None:
            cur = dict(item=self.current["item"], arm=self.current["arm"],
                       status="stopped_extending" if self.current["base_done"] else "cap_unmeasured")
        if self.phase in ("main", "p2_main"):
            later = [dict(item=i, arms=self.item_arms(i)) for i in self.included
                     if self.current is None or R.ITEM_IDS.index(i) > R.ITEM_IDS.index(self.current["item"])]
        else:
            later = "the main measurement"
        return dict(why=why, phase=self.phase, current=cur, not_measured=later)

    def item_arms(self, item):
        return list(self.estimate_arms.get(item, [])) if hasattr(self, "estimate_arms") else []

    def cap_check(self):
        if self.pos < len(self.recorded):
            rec = self.recorded[self.pos]["doc"]
            if rec["kind"] != "cap_reached":
                return
            if self.recompute and not self._time_of(rec)["used_s"] >= self.cap:
                return
            self.decide("cap_reached", lambda now: (self.cap_value("cap"), []), time=True)
            raise _End()
        if self.recompute:
            return
        if self.now is None:
            raise StopAndAsk("now_inputs is needed before a new point (the cap check)")
        if self.now["used_s"] >= self.cap:
            self.decide("cap_reached", lambda now: (self.cap_value("cap"), []), time=True)

    def unit(self, specs):
        """One point that is not a main-measurement point: the cap check before its first piece when it is new."""
        if not self.has(specs[0]):
            self.cap_check()
        return [self.take(s) for s in specs]

    def pending(self, item):
        i = R.ITEM_IDS.index(item)
        return [(it, self.estimates[it]) for it in self.included if R.ITEM_IDS.index(it) > i]

    def next_kind(self):
        return self.recorded[self.pos]["doc"]["kind"] if self.pos < len(self.recorded) else None

    def main_point(self, item, arm, specs, est, base_done):
        """A main-measurement point: the cap check and the point check first (computed when the point is new, read
        back when they are recorded). Returns ok, stop_extending or cap_unmeasured."""
        if not self.has(specs[0]) or self.next_kind() in ("point_check", "cap_reached"):
            self.cap_check()
            while True:
                b = specs[0]["b"]

                def compute(now):
                    tc = R.check_tc(now["timecheck"])
                    new = len(R.sizes_of(b) - self.used_sizes())
                    res = R.before_point(now["used_s"], self.cap, est(tc, new), self.pending(item), current=item,
                                         base_done=base_done)
                    return dict(item=item, arm=arm, kind=specs[0]["kind"], b=b, **res), []
                v = self.decide("point_check", compute, time=True)
                if v["result"] == "consult":
                    self.consult(dict(why="point_check", item=item, arm=arm, b=b))
                    continue
                for it in v["dropped"]:
                    if it in self.included:
                        self.included.remove(it)
                if v["result"] != "ok":
                    return v["result"]
                break
        for s in specs:
            self.take(s)
        return "ok"


def payload_of(e, key):
    """A piece's payload field, the jsonable forms back to floats."""
    p = e["doc"]["payload"]
    if key not in p:
        raise StopAndAsk(f"piece {e['name']}: payload has no {key}")
    return unjson(p[key])


def num_of(e, key):
    x = payload_of(e, key)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise StopAndAsk(f"piece {e['name']}: payload {key} is not a number")
    return float(x)


def merge_rows(entries, key):
    """{history: value} of the pieces' payload[key], each piece holding exactly its own histories."""
    out = {}
    for e in entries:
        part = payload_of(e, key)
        if not isinstance(part, dict):
            raise StopAndAsk(f"piece {e['name']}: payload {key} is not a dict")
        hs = e["doc"]["histories"]
        if sorted(int(h) for h in part) != sorted(hs):
            raise StopAndAsk(f"piece {e['name']}: payload {key} is not of the piece's histories")
        for h, v in part.items():
            out[int(h)] = v
    return out


def progress_rows(entries, L, n_cand):
    """Version (i) (stages 3 and 4): {history: [Delta of each candidate]} from the pieces' loss_after
    (todo7_rules.delta against L)."""
    raw = merge_rows(entries, "loss_after")
    D = {}
    for h, row in raw.items():
        if not isinstance(row, list) or len(row) != n_cand:
            raise StopAndAsk(f"history {h}: loss_after is not one value per candidate")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in row):
            raise StopAndAsk(f"history {h}: a loss_after is not a number")
        D[h] = [R.delta(L, x) for x in row]
    return D


def alpha_rows(entries):
    """Version (ii) and stage 2: {history: alpha_h}. Each alpha_h must be a number (int or float, not bool; a
    non-finite alpha is the float its jsonable form reads back as): null, a string or any other type stops."""
    out = {}
    for e in entries:
        part = merge_rows([e], "alpha")
        for h, v in part.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise StopAndAsk(f"piece {e['name']}: payload alpha of history {h} is not a number")
        out.update(part)
    return out


def block_constants_of(entry):
    """The piece's payload block_constants (todo7_estimates.check_block_constants checks its form)."""
    return payload_of(entry, "block_constants")


def _deltas(W, entries, L, n_cand):
    return progress_rows(entries, L, n_cand)


def _d_fp32(W, e):
    a, b = W.num(e, "loss_fp32"), W.num(e, "loss_after_fp32")
    return a - b if (R.finite(a) and R.finite(b)) else math.nan


def _chunks(hs):
    return [list(hs[i:i + 8]) for i in range(0, len(hs), 8)]


def _walk(W):
    ctx = W.ctx
    q = W.q
    if q == 2:
        _p2_gate(W)
    if not ctx["measure"]["ok"]:
        W.decide("unmeasurable", lambda now: (dict(reason="input", why=ctx["measure"]["why"]), []))
        W.decide("done", lambda now: (dict(measured=False, reason="unmeasurable"), []))
        raise _End()

    # 1. the coarse grid, L(W), alpha(inf), eta*
    infs = {}
    for k in R.COARSE_K:
        infs[k] = W.unit([W.spec("inf", k=k, first=(q == 1 and k == R.COARSE_K[0]))])[0]
    base = W.unit([W.spec("base")])[0]
    ainf = W.unit([W.spec("alpha_inf")])[0]
    L = W.num(base, "loss_bf16")
    if not R.finite(L):
        raise StopAndAsk(f"piece {base['name']}: L(W) is not finite")
    W.seen["L"] = L
    dinf ={k: R.delta(L, W.num(e, "loss_after_bf16")) for k, e in infs.items()}

    def inf_of(k):
        if k not in infs:
            infs[k] = W.unit([W.spec("inf", k=k)])[0]
            dinf[k] = R.delta(L, W.num(infs[k], "loss_after_bf16"))
        return dinf[k]

    while True:
        st = R.coarse_next(dinf)
        if st[0] != "extend":
            break
        inf_of(st[1])
    _, k_star0, marks0 = st
    v = W.decide("eta_star", lambda now: (dict(coarse=[[k, dinf[k]] for k in sorted(dinf)], k_star=k_star0),
                                          marks0), pieces=[infs[k] for k in sorted(infs)] + [base])
    k_star = v["k_star"]

    # 2. the rounding check and the grid (version 1)
    low = k_star - 1
    inf_of(low)
    r_low = W.unit([W.spec("round", k=low)])[0]
    ex_low, rd_low = R.round_exceeds(dinf[low], _d_fp32(W, r_low))
    used_round = [r_low]
    ex_k = rd_k = None
    if ex_low:
        r_k = W.unit([W.spec("round", k=k_star)])[0]
        used_round.append(r_k)
        ex_k, rd_k = R.round_exceeds(dinf[k_star], _d_fp32(W, r_k))
    cands0, gmarks = R.rounding_grid(k_star, ex_low, ex_k)
    v = W.decide("grid", lambda now: (dict(version=1, candidates=cands0, round_low=dict(k=low, rel=rd_low,
                                                                                         over=ex_low),
                                           round_kstar=None if ex_k is None else dict(k=k_star, rel=rd_k, over=ex_k)),
                                      gmarks), pieces=used_round + [infs[low], infs[k_star], base], version=1)
    W.version = 1
    grid = list(v["candidates"])
    for k in grid:
        inf_of(k)
    dsi = R.delta_star_inf([dinf[k] for k in grid])[0]
    W.seen.update(grid=list(grid), dsi=dsi)
    if not R.finite_pos(dsi):
        W.decide("unmeasurable", lambda now: (dict(reason="delta_star_inf"), []),
                 pieces=[infs[k] for k in grid] + [base])
        W.decide("done", lambda now: (dict(measured=False, reason="unmeasurable"), []))
        raise _End()

    # 3. stage 1, stage 2, B1hat
    W.unit([W.spec("s1", b=1, histories=h, n_lags=1) for h in _chunks(R.S1_HISTORIES)])
    a_inf = W.num(ainf, "alpha")
    W.seen["a_inf"] = a_inf
    s2pts, s2used = [], []
    if R.finite_pos(a_inf):
        while True:
            st2 = R.stage2_next(s2pts)
            if st2[0] != "measure":
                break
            b = st2[1]
            es = W.unit([W.spec("s2", arm="beta0", b=b, histories=h) for h in _chunks(R.V2_HISTORIES)])
            s2used += es
            s2pts.append((b, R.R1_of(R.alpha_mean(alpha_rows(es), R.V2_HISTORIES), a_inf)))
        _, b1, mode, bmarks = st2
    else:
        b1, mode, bmarks = None, "v2_unmeasurable", ["v2_unmeasurable"]
    v_b1 = W.decide("b1hat", lambda now: (dict(B1hat=b1, mode=mode, points=[[b, x] for b, x in s2pts]), bmarks),
                    pieces=[ainf] + s2used)

    # 4. stage 3, tau, the edge check
    start = R.stage3_start(v_b1["B1hat"], v_b1["mode"])
    adds = 0
    while True:
        dsi = R.delta_star_inf([dinf[k] for k in grid])[0]
        W.seen.update(grid=list(grid), dsi=dsi)
        planned, meas, data, s3used, s3_of = list(start), {}, {}, [], {}
        while True:
            st3 = R.stage3_next(planned, meas)
            if st3[0] == "measure":
                b = st3[1]
                es = W.unit([W.spec("s3", arm="beta0", b=b, histories=h, version=W.version, cand=grid)
                             for h in _chunks(R.HISTORIES[16][0] + R.HISTORIES[16][1])])
                s3used += es
                s3_of[b] = es
                D = _deltas(W, es, L, len(grid))
                meas[b], sel = R.v1_point_R(D, 16, dsi)
                data[b] = (D, sel)
            elif st3[0] == "add":
                planned.append(st3[1])
            else:
                stop = st3[1]
                break
        pts = sorted(meas.items())
        tau, cr = R.decide_tau(pts, stop)
        s3_inputs = s3used + [infs[k] for k in grid] + [base]
        if tau is None:
            W.decide("unmeasurable", lambda now: (dict(reason=cr, points=[[b, x] for b, x in pts]), []),
                     pieces=s3_inputs)
            W.decide("done", lambda now: (dict(measured=False, reason="unmeasurable"), []))
            raise _End()
        i = cr["pair"]
        around = [pts[j][0] for j in (i - 1, i, i + 1)]
        read16 = R.HISTORIES[16][1]
        s_hat, s_per = R.s_hat([[data[b][0][h][data[b][1]] for h in read16] for b in around])
        v_tau = W.decide("tau", lambda now: (dict(tau=tau, B_loc=cr["value"], stop=stop, candidates=grid,
                                                  points=[[b, x, data[b][1]] for b, x in pts],
                                                  after_below=cr["after_below"], drops=cr["drops"], s_hat=s_hat,
                                                  s_hat_points=[[b, s] for b, s in zip(around, s_per)]), []),
                         pieces=s3_inputs)
        b_a, b_b = pts[i - 1][0], pts[i][0]
        up, down = R.edge_sides(data[b_a][1], data[b_b][1], len(grid))
        emarks, add_up, add_down, down_rel, more = [], None, None, None, []
        if (up or down) and adds >= R.EDGE_ADDS:
            emarks.append("edge_fixed")
        elif up or down:
            if down:
                kd = min(grid) - 1
                inf_of(kd)
                rdn = W.unit([W.spec("round", k=kd)])[0]
                more += [rdn, infs[kd]]
                ex, down_rel = R.round_exceeds(dinf[kd], _d_fp32(W, rdn))
                if ex:
                    emarks.append("down_blocked")
                else:
                    add_down = kd
            if up:
                add_up = max(grid) + 1
        new_grid = sorted(grid + [k for k in (add_down, add_up) if k is not None])
        changed = new_grid != grid
        v_edge = W.decide("edge", lambda now: (dict(from_version=W.version, to_version=W.version + 1 if changed
                                                    else None, added_down=add_down, added_up=add_up,
                                                    down_round_rel=down_rel, candidates=new_grid, fixed=not changed,
                                                    adds=adds + (1 if changed else 0), up=up, down=down), emarks),
                          pieces=s3_of[b_a] + s3_of[b_b] + more)
        if v_edge["fixed"]:
            W.tau = v_tau["tau"]
            break
        grid = list(v_edge["candidates"])
        W.version = v_edge["to_version"]
        adds += 1
        for k in grid:
            inf_of(k)
    s3_final = sorted(meas)

    # 5. grids, include (P1) or the re-estimate (P2)
    p = R.p_of(v_tau["B_loc"])
    arms = CP.ARMS if q == 1 else ("beta0", "beta0.95")
    b0s = R.base_b0(p)

    def grids_value(now):
        out, unb = {}, []
        for a in arms:
            pts_a, pairs = R.arm_points(CP.KAPPA[a], b0s)
            ok = len(pts_a) >= 2
            out[a] = dict(b0s=b0s, points=pts_a, pairs=[[x, y] for x, y in pairs], buildable=ok)
            if not ok:
                unb.append(a)
        win = None
        if q == 1 and v_b1["mode"] != "v2_unmeasurable":
            win = {}
            for a in R.ITEM_ARMS["viii"]:
                c = CP.KAPPA[a] * v_b1["B1hat"]
                wp, wpairs = R.window_points(c)
                win[a] = dict(c=c, jlo=R.V2_J[0], jhi=R.V2_J[-1], points=wp, pairs=[[j, x] for j, x in wpairs])
        return dict(p=p, b0s=b0s, candidates=grid, arms=out, unbuildable=unb, window=win), []
    v_grids = W.decide("grids", grids_value)
    for a in v_grids["unbuildable"]:
        W.arm_status[f"v1:{a}"] = "unbuildable"
    n_cand = len(grid)
    base_specs = dict(L=L, dsi=R.delta_star_inf([dinf[k] for k in grid])[0], grid=grid,
                      grid_inputs=[infs[k] for k in grid] + [base], a_inf=a_inf, ainf=ainf)

    if q == 1:
        W.phase = "include"
        arm_pts = {a: v_grids["arms"][a]["points"] for a in arms if v_grids["arms"][a]["buildable"]}
        win = v_grids["window"]
        while True:
            def include_value(now):
                tc = R.check_tc(now["timecheck"])
                est = R.item_estimates(
                    tc, W.used_sizes(), p=p, n_cand=n_cand, arm_pts=arm_pts,
                    window=None if win is None else {a: (w["c"], w["jhi"], w["points"]) for a, w in win.items()},
                    b1_mode=v_b1["mode"], p2=bool(ctx["p2_by_input"]), p2_s3_points=R.p2_stage3_points(s3_final),
                    beta0_b0s=b0s)
                res = R.include_items(now["used_s"], W.cap, [(e["item"], e["estimate_s"]) for e in est
                                                             if not e["empty"]])
                return dict(items=res["items"], included=res["included"], consult=res["consult"],
                            arms={e["item"]: e["arms"] for e in est}, not_items=[e["item"] for e in est
                                                                                 if e["empty"]]), []
            v_inc = W.decide("include", include_value, time=True)
            if v_inc["consult"]:
                W.consult(dict(why="include"))
                continue
            break
        W.included = list(v_inc["included"])
        W.estimates = {e["item"]: e["estimate_s"] for e in v_inc["items"]}
        W.estimate_arms = v_inc["arms"]
        W.phase = "main"
        for item in R.ITEM_IDS:
            if item not in W.included or item == "x":
                continue
            if item in ("i", "ii", "iii", "iv", "v", "vi", "vii"):
                for a in W.estimate_arms[item]:
                    _arm_v1(W, item, a, 96 if a in R.MAIN_ARMS else 48, v_grids, base_specs)
            elif item == "viii":
                for a in R.ITEM_ARMS["viii"]:
                    _arm_v2(W, item, a, v_grids, base_specs)
            else:
                for a in W.estimate_arms["i"] + W.estimate_arms.get("ii", []) + [
                        x for it in ("iii", "iv", "v", "vi", "vii") for x in W.estimate_arms.get(it, [])]:
                    st_a = W.arm_status.get(f"v1:{a}")
                    if st_a not in ("measured", "stopped_extending") or 256 in W.arm_points[f"v1:{a}"]:
                        W.ix_skipped.append(a)
                        continue
                    W.current = dict(item=item, arm=a, base_done=False)
                    spec = W.spec("c256", arm=a, b=256, histories=list(R.C256_HISTORIES))
                    r = W.main_point(item, a, [spec], lambda tc, new, a=a: R.c256_point_s(tc, CP.K_OF[a], new),
                                     False)
                    W.arm_status[f"c256:{a}"] = "measured" if r == "ok" else r
                    if r == "ok":
                        W.track[f"c256:{a}"] = dict(points=[256], pieces={256: [W.used[-1]["name"]]})
                    W.current = None
        W.current = None
        W.decide("done", lambda now: (dict(measured=True, included=W.included, arms=W.arm_status,
                                           points=W.arm_points), []))
        raise _End()

    # P2
    W.phase = "p2_reestimate"

    def p2_value(now):
        tc = R.check_tc(now["timecheck"])
        used = W.used_sizes()
        total, sizes = 0.0, set()
        for a in arms:
            ga = v_grids["arms"][a]
            if not ga["buildable"]:
                continue
            for b in ga["points"] + R.up_two_v1(CP.KAPPA[a], p, ga["points"]):
                total += R.v1_point_s(tc, CP.K_OF[a], b, 48, n_cand)
                sizes |= R.sizes_of(b)
        total += len(sizes - used) * tc["first_shape"]
        return dict(estimate_s=total, remaining_s=W.cap - now["used_s"],
                    fits=now["used_s"] + total <= W.cap), []
    v_p2 = W.decide("p2_reestimate", p2_value, time=True)
    if not v_p2["fits"]:
        W.decide("done", lambda now: (dict(measured=False, reason="cap_unmeasured", arms={}), []))
        raise _End()
    W.phase = "p2_main"
    W.included = ["x"]
    W.estimates = {"x": v_p2["estimate_s"]}
    W.estimate_arms = {"x": [a for a in arms if v_grids["arms"][a]["buildable"]]}
    for a in W.estimate_arms["x"]:
        _arm_v1(W, "x", a, 48, v_grids, base_specs)
    W.current = None
    W.decide("done", lambda now: (dict(measured=True, included=W.included, arms=W.arm_status,
                                       points=W.arm_points), []))
    raise _End()


def _track(W, tag, measured, entries):
    """replay's summary: the arm's measured b's and each b's pieces (history order)."""
    W.track[tag].update(points=sorted(measured), pieces={b: [e["name"] for e in entries[b]] for b in sorted(measured)})


def _arm_v1(W, item, arm, n_hist, v_grids, bs):
    q = W.q
    ga = v_grids["arms"][arm]
    kappa = CP.KAPPA[arm]
    tag = f"v1:{arm}"
    W.current = dict(item=item, arm=arm, base_done=False)
    W.track[tag] = dict(points=[], pieces={}, n_hist=n_hist)
    hs_chunks = histories_of(n_hist)
    grid = bs["grid"]

    def specs(b):
        return [W.spec("s4", arm=arm, b=b, histories=h, version=W.version, cand=grid) for h in hs_chunks]

    def est(b):
        return lambda tc, new: R.v1_point_s(tc, CP.K_OF[arm], b, n_hist, len(grid), new)
    measured, entries = [], {}
    for b in ga["points"]:
        r = W.main_point(item, arm, specs(b), est(b), False)
        if r != "ok":
            W.arm_status[tag] = r
            W.arm_points[tag] = measured
            W.current = None
            return
        measured.append(b)
        entries[b] = [W.by_name[e["name"]] for e in W.used[-len(hs_chunks):]]
        _track(W, tag, measured, entries)
    W.current["base_done"] = True
    state = dict(b0s=list(ga["b0s"]), points=list(ga["points"]), count=dict(low=0, high=0),
                 blocked=dict(low=False, high=False))

    def ext_value(final):
        def compute(now):
            pts = [(b, _deltas(W, entries[b], bs["L"], len(grid))) for b in sorted(measured)]
            res, short_lo, short_hi, step_marks = {}, False, False, []
            sides = [n_hist] + ([48] if (q == 1 and arm == "beta0" and n_hist == 96) else [])
            for n in sides:
                r = R.resample_v1(q, pts, n, bs["dsi"], W.tau)
                r.pop("crossings")
                res[str(n)] = r
                short_lo |= r["frac_below"] >= R.OUT_FRAC
                short_hi |= r["frac_above"] >= R.OUT_FRAC
                step_marks += [m for m in R.main_step_marks(r) if m not in step_marks]
            if final:
                return dict(arm=arm, version="v1", resample=res, added=[], state=state, finished=True,
                            stopped=True), ["stopped_extending"] + step_marks
            added, st, finished, marks = R.extend_v1(state, short_lo, short_hi, kappa)
            return dict(arm=arm, version="v1", resample=res, added=[list(a) for a in added], state=st,
                        finished=finished, stopped=False), marks + step_marks
        return compute

    while True:
        ins = [e for b in sorted(measured) for e in entries[b]] + bs["grid_inputs"]
        v = W.decide("extend", ext_value(False), pieces=ins)
        if v["finished"]:
            W.arm_status[tag] = "measured"
            break
        state = v["state"]
        stopped = False
        for side, b0, b in sorted(v["added"], key=lambda a: a[2]):
            r = W.main_point(item, arm, specs(b), est(b), True)
            if r != "ok":
                stopped = True
                break
            measured.append(b)
            entries[b] = [W.by_name[e["name"]] for e in W.used[-len(hs_chunks):]]
            _track(W, tag, measured, entries)
        if stopped:
            ins = [e for b in sorted(measured) for e in entries[b]] + bs["grid_inputs"]
            W.decide("extend", ext_value(True), pieces=ins)
            W.arm_status[tag] = "stopped_extending"
            break
    W.arm_points[tag] = sorted(measured)
    W.current = None


def _arm_v2(W, item, arm, v_grids, bs):
    q = W.q
    w = v_grids["window"][arm]
    tag = f"v2:{arm}"
    W.current = dict(item=item, arm=arm, base_done=False)
    W.track[tag] = dict(points=[], pieces={})

    def specs(b):
        return [W.spec("s4ii", arm=arm, b=b, histories=h) for h in _chunks(R.V2_HISTORIES)]

    def est(b):
        return lambda tc, new: R.v2_point_s(tc, CP.K_OF[arm], b, new)
    measured, entries = [], {}
    for b in w["points"]:
        r = W.main_point(item, arm, specs(b), est(b), False)
        if r != "ok":
            W.arm_status[tag] = r
            W.arm_points[tag] = measured
            W.current = None
            return
        measured.append(b)
        entries[b] = [W.by_name[e["name"]] for e in W.used[-2:]]
        _track(W, tag, measured, entries)
    W.current["base_done"] = True
    state = dict(jlo=w["jlo"], jhi=w["jhi"], points=list(w["points"]), count=dict(low=0, high=0),
                 blocked=dict(low=False, high=False))

    def ext_value(final):
        def compute(now):
            pts = [(b, alpha_rows(entries[b])) for b in sorted(measured)]
            r = R.resample_v2(q, pts, bs["a_inf"])
            r.pop("crossings")
            if final:
                return dict(arm=arm, version="v2", resample={"16": r}, added=[], state=state, finished=True,
                            stopped=True), ["stopped_extending"]
            added, st, finished, marks = R.extend_v2(state, r["crossing"], w["c"])
            return dict(arm=arm, version="v2", resample={"16": r}, added=[list(a) for a in added], state=st,
                        finished=finished, stopped=False), marks
        return compute

    while True:
        ins = [e for b in sorted(measured) for e in entries[b]] + [bs["ainf"]]
        v = W.decide("extend", ext_value(False), pieces=ins)
        if v["finished"]:
            W.arm_status[tag] = "measured"
            break
        state = v["state"]
        stopped = False
        for side, j, b in sorted(v["added"], key=lambda a: a[2]):
            r = W.main_point(item, arm, specs(b), est(b), True)
            if r != "ok":
                stopped = True
                break
            measured.append(b)
            entries[b] = [W.by_name[e["name"]] for e in W.used[-2:]]
            _track(W, tag, measured, entries)
        if stopped:
            ins = [e for b in sorted(measured) for e in entries[b]] + [bs["ainf"]]
            W.decide("extend", ext_value(True), pieces=ins)
            W.arm_status[tag] = "stopped_extending"
            break
    W.arm_points[tag] = sorted(measured)
    W.current = None


def _p2_gate(W):
    """P2 is measured only when its input allows it, P1 has no unmeasurable and no cap_reached, and (x) is in P1's
    last include and not dropped by a later point check; the cap is the last consult answer (a)'s."""
    ctx = W.ctx
    p1 = sorted((d for d in ctx["p1_decisions"] if d["doc"]["kind"] in P1_KINDS_FOR_P2),
                key=lambda d: d["doc"]["number"])
    W.p1refs = [dict(name=d["name"], sha256=d["sha256"]) for d in p1]
    kinds = [d["doc"]["kind"] for d in p1]
    why = None
    last_inc = max((d["doc"]["number"] for d in p1 if d["doc"]["kind"] == "include"), default=None)
    for d in p1:
        v = unjson(d["doc"]["value"])
        if d["doc"]["kind"] == "consult_answer" and v.get("choice") == "a":
            W.cap = float(v["cap_s"])
    if not ctx["measure"]["ok"]:
        why = "input"
    elif "unmeasurable" in kinds:
        why = "p1_unmeasurable"
    elif "cap_reached" in kinds:
        why = "p1_cap_reached"
    elif last_inc is None:
        why = "p1_has_no_include"
    else:
        inc = unjson(next(d for d in p1 if d["doc"]["number"] == last_inc)["doc"]["value"])
        if "x" not in inc["included"]:
            why = "x_not_included"
        elif any(d["doc"]["kind"] == "point_check" and d["doc"]["number"] > last_inc
                 and unjson(d["doc"]["value"])["result"] != "consult" and "x" in unjson(d["doc"]["value"])["dropped"]
                 for d in p1):
            why = "x_dropped"
    if why is not None:
        W.decide("done", lambda now: (dict(measured=False, reason=why, input_why=ctx["measure"].get("why")), []))
        raise _End()


def _run(W):
    try:
        _walk(W)
    except _End:
        return None
    raise StopAndAsk("the plan ended without its end")


def next_action(point_ctx, records, now_inputs=None):
    """Request 4.5: the one next thing for the point: {"action": "piece", ...} (the piece to measure, its key fields,
    planned_after, first_measurement, q, s, K, n_lags, candidates_k, with_constants), {"action": "decision",
    "decision": doc} (to write with write_decision), {"action": "consult", ...} or {"action": "end"}. records:
    {"pieces": {name: {name, sha256, doc}}, "decisions": [{name, sha256, doc}]} (load_records)."""
    W = Walk(point_ctx, records, now_inputs)
    try:
        _run(W)
    except _Act as a:
        return a.action
    if W.pos < len(W.recorded):
        raise StopAndAsk(f"decision {W.pos + 1} is recorded after the end of the plan")
    return dict(action="end")


def recompute_decisions(point_ctx, pieces, recorded_decisions):
    """Request 4.6 (b): every decision computed again from the pieces and the recorded time inputs, compared with the
    record (value and marks, bit for bit). Returns {same: bool, first_differing: number or None, compared: n}. A
    piece the plan needs that is not among pieces ends the comparison there (the number the next decision would
    have)."""
    W = Walk(point_ctx, dict(pieces=pieces, decisions=recorded_decisions), None, recompute=True)
    try:
        _run(W)
    except _Same:
        return dict(same=True, first_differing=None, compared=W.pos)
    except _Diff as d:
        return dict(same=False, first_differing=d.number, compared=d.number - 1)
    if W.pos < len(W.recorded):
        return dict(same=False, first_differing=W.pos + 1, compared=W.pos)
    return dict(same=True, first_differing=None, compared=W.pos)


# ----------------------------------------------------------------------------- part 20b: replay

ARM_STATUSES = ("measured", "stopped_extending", "cap_unmeasured", "unbuildable", "not_included", "dropped")
MEASURED = ("measured", "stopped_extending")
V1_ITEMS = ("i", "ii", "iii", "iv", "v", "vi", "vii")


def replay(point_ctx, pieces, decisions):
    """Part 20b sec. 2.2: the planner replayed on the confirmed records as recompute_decisions does (every decision
    computed again and compared). Returns {same, first_differing, compared, ended, summary}: ended only when the plan
    reached its end (a done or cap_reached read back, no decision left after it); summary (sec. 2.3) then, else
    None."""
    W = Walk(point_ctx, dict(pieces=pieces, decisions=decisions), None, recompute=True)
    ended = False
    try:
        _run(W)
        ended = True
    except _Same:
        res = dict(same=True, first_differing=None, compared=W.pos)
    except _Diff as d:
        res = dict(same=False, first_differing=d.number, compared=d.number - 1)
    if ended:
        if W.pos < len(W.recorded):
            res = dict(same=False, first_differing=W.pos + 1, compared=W.pos)
            ended = False
        else:
            res = dict(same=True, first_differing=None, compared=W.pos)
    return dict(res, ended=ended, summary=_summary(W) if ended else None)


def _docs(W, kind):
    return [e["doc"] for e in W.recorded if e["doc"]["kind"] == kind]


def _last_value(W, kind):
    ds = _docs(W, kind)
    return unjson(ds[-1]["value"]) if ds else None


def _value_marks(W, kind):
    ds = _docs(W, kind)
    return dict(value=unjson(ds[-1]["value"]), marks=list(ds[-1]["marks"])) if ds else None


def _item_of(W, tag):
    kind, arm = tag.split(":", 1)
    if kind == "v2":
        return "viii"
    if kind == "c256":
        return "ix"
    if W.q == 2:
        return "x"
    for item in V1_ITEMS:
        if arm in R.ITEM_ARMS[item]:
            return item
    raise StopAndAsk(f"no item for {tag}")


def _current_tag(W):
    cur = W.current
    if cur is None:
        return None
    item = cur["item"]
    kind = "v2" if item == "viii" else "c256" if item == "ix" else "v1"
    return f"{kind}:{cur['arm']}"


def _summary(W):
    """Part 20b sec. 2.3: the state at the end of the plan."""
    last = W.recorded[-1]["doc"]
    end = last["kind"]
    if end not in ("done", "cap_reached"):
        raise StopAndAsk(f"the plan ended at a {end} decision")
    um = _last_value(W, "unmeasurable")
    done = unjson(last["value"]) if end == "done" else None
    grids = _last_value(W, "grids")
    b1 = _value_marks(W, "b1hat")
    incs = _docs(W, "include")
    inc_included = list(unjson(incs[-1]["value"])["included"]) if incs else []
    main_started = W.phase in ("main", "p2_main")
    if W.q == 1:
        included = list(W.included) if main_started else inc_included
    else:
        included = list(W.included) if main_started else []
    dropped = [i for i in inc_included if i not in W.included] if (W.q == 1 and main_started) else []
    estimate_arms = {k: list(v) for k, v in getattr(W, "estimate_arms", {}).items()}

    gate_done = W.q == 2 and done is not None and done.get("measured") is False and \
        done.get("reason") not in ("cap_unmeasured", "unmeasurable")
    arms = {}
    if um is None and not gate_done:
        v1_arms = list(CP.ARMS) if W.q == 1 else ["beta0", "beta0.95"]
        v2_known_none = (b1 is not None and b1["value"]["mode"] == "v2_unmeasurable") or \
            (grids is not None and grids.get("window") is None)
        tags = [f"v1:{a}" for a in v1_arms]
        if W.q == 1 and not v2_known_none:
            tags += [f"v2:{a}" for a in R.ITEM_ARMS["viii"]]
        if W.q == 1 and main_started:
            tags += [f"c256:{a}" for a in estimate_arms.get("ix", []) if a not in W.ix_skipped]
        cur = _current_tag(W)
        for tag in tags:
            st = W.arm_status.get(tag)
            if st is None:
                if tag == cur:
                    st = "stopped_extending" if W.current["base_done"] else "cap_unmeasured"
                elif not main_started:
                    st = "cap_unmeasured"
                else:
                    item = _item_of(W, tag)
                    if W.q == 1 and item not in inc_included:
                        st = "not_included"
                    elif item not in W.included:
                        st = "dropped"
                    elif end == "cap_reached":
                        st = "cap_unmeasured"
                    else:
                        raise StopAndAsk(f"{tag} has no status at the end of the plan")
            if st not in ARM_STATUSES:
                raise StopAndAsk(f"{tag}: the status is not one of the summary's")
            tr = W.track.get(tag, {})
            row = dict(status=st, points=list(tr.get("points", [])), pieces={b: list(v) for b, v in
                                                                           tr.get("pieces", {}).items()})
            if tag.startswith("v1:"):
                row["n_hist"] = tr.get("n_hist", (96 if tag[3:] in R.MAIN_ARMS else 48) if W.q == 1 else 48)
            arms[tag] = row
    if done is not None:
        for tag, st in (done.get("arms") or {}).items():
            if tag not in arms or arms[tag]["status"] != st:
                raise StopAndAsk(f"{tag}: the summary's status is not done's")
        for tag, pts in (done.get("points") or {}).items():
            if tag not in arms or arms[tag]["points"] != list(pts):
                raise StopAndAsk(f"{tag}: the summary's points are not done's")

    constants = {}
    if W.q == 1:
        for a in CP.ARMS:
            name = None
            v1 = arms.get(f"v1:{a}")
            c = arms.get(f"c256:{a}")
            if v1 is not None and 256 in v1["points"]:
                first = v1["pieces"][256][0]
                if W.by_name[first]["doc"]["histories"] != list(R.C256_HISTORIES):
                    raise StopAndAsk(f"{first}: the first piece at 256 is not histories 1 to 8")
                name = first
            elif c is not None and c["status"] == "measured":
                name = c["pieces"][256][0]
            constants[a] = name
    env = sorted({tuple(e["doc"][k] for k in ("gpu_name", "torch", "cuda", "commit")) for e in W.used},
                 key=lambda t: tuple(str(x) for x in t))
    return dict(point=W.ctx["point"], q=W.q, end=end, phase=W.phase, unmeasurable=um, done=done,
                cap_reached=unjson(last["value"]) if end == "cap_reached" else None,
                L=W.seen.get("L"), a_inf=W.seen.get("a_inf"), eta_star=_value_marks(W, "eta_star"),
                grid=W.seen.get("grid"), grid_version=W.version,
                grid_marks=[m for d in _docs(W, "grid") + _docs(W, "edge") for m in d["marks"]],
                dsi=W.seen.get("dsi"), b1hat=b1, tau=_last_value(W, "tau"), grids=grids, included=included,
                dropped=dropped, estimate_arms=estimate_arms, arms=arms, constants=constants,
                env=[dict(gpu_name=g, torch=t, cuda=c, commit=m) for g, t, c, m in env],
                pieces_used=[e["name"] for e in W.used])
