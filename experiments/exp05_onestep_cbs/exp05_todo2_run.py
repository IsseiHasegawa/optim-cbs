"""exp05 TODO2 on the Mac (todo/todo2.md holds every rule). From the repository root, in this order:

    python <this file> precheck   tests 1 to 8; none of the 15 conditions is measured
    python <this file> main       the 15 conditions: seeds 0, 10, 20, each with training steps 5, 15, 40, 100, 300
    python <this file> analyze    the four criteria and the tables, into results/
    python <this file> figures    figures A and B, into figures/
    python <this file> upload     W&B, after the measurement

Exit code: 0 done, 1 a test failed, a condition was stopped by a rule, an upload failed or text overlaps in a figure,
2 refused (nothing was measured), 130 interrupted (Ctrl-C). An interrupted main goes on from its first unfinished set when
it is started again, with the same values as without the interruption. main shows no CBS, share, spread or ratio.

Gates of main: a precheck that passed with the same code, the Python, torch and numpy that todo2.md names, no uncommitted
change outside "Claude outputs/", the checkpoints and TODO1's results with the SHA-256 written in todo2.md, and no other
measurement of exp05 running.

Records, outside git, for each trial: logs/exp05_todo2/<run_id>/ with ledger.json, sets/<condition>/ (one file per set),
centers/<condition>/ (what the next set needs; not sent to W&B) and conditions/<condition>.json.
"""
import argparse
import contextlib
import fcntl
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import onestep_cbs as O  # noqa: E402
import exp05_todo1_run as R  # noqa: E402
import exp05_todo2_judge as J  # noqa: E402
import exp05_todo2_measure as M  # noqa: E402

SEEDS, STEPS = (0, 10, 20), (5, 15, 40, 100, 300)
PREREGISTRATION = "todo/todo2.md"
MANIFEST_SHA = "d2a158121bdfecc702a49bc5160fb82d942b0223497730056f23407184e09955"
TODO1_SHA = "470f7df0af9beb5178b34e82e5d43e8ba047f174597c0ba5c081fbde8f01ac73"
TODO1_RESULTS = "todo1_analysis.json"
MEASURE_FILES = ("exp05_todo2_measure.py", "onestep_cbs.py", "reference/muon_onestep_reference.py")
CODE_FILES = MEASURE_FILES + ("exp05_todo2_run.py", "exp05_todo2_judge.py", "exp05_todo2_precheck.py",
                              "exp05_todo1_run.py", "reference/todo2_reference.py", "reference/todo2_rehearsal.py")
TESTS = 8
Refused = R.Refused


def place_of(repo):
    """Where the commands read and write (the tests use a temporary one)."""
    exp = Path(repo) / "experiments" / "exp05_onestep_cbs"
    return R.Place(repo=Path(repo), checkpoints=exp / "checkpoints", logs=Path(repo) / "logs" / "exp05_todo2",
                   results=exp / "results", figures=exp / "figures")


PLACE = place_of(HERE.parents[1])


@contextlib.contextmanager
def one_at_a_time(place, measuring=False):
    """Only one command of TODO2 at a time; while measuring, none of TODO1 either. TODO1's lock file is opened for
    reading only, so that nothing in its folder changes."""
    place.logs.mkdir(parents=True, exist_ok=True)
    others = place.logs.parent / "exp05_todo1" / "lock"
    with contextlib.ExitStack() as files:
        wanted = [(files.enter_context(open(place.logs / "lock", "w")), "TODO2")]
        if measuring and others.exists():
            wanted.append((files.enter_context(open(others)), "TODO1"))
        for f, name in wanted:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Refused(f"another command of {name} is running") from None
        yield


# ------------------------------------------------------------------------------ what the measurement starts from
def verified_inputs(place):
    """Refuses unless the checkpoints and TODO1's results are those of todo2.md (detail 1)."""
    manifest, results = place.checkpoints / "manifest.json", place.results / TODO1_RESULTS
    for path, want in ((manifest, MANIFEST_SHA), (results, TODO1_SHA)):
        if not path.exists():
            raise Refused(f"{path} is missing")
        if R.sha256(path) != want:
            raise Refused(f"{path} is not the file of todo2.md: SHA-256 {R.sha256(path)}, registered {want}")
    R.verified_manifest(place)


def todo1_values(place):
    """{(seed, step): dict(estimate, answer, answer_ci)}: TODO1's MuonH estimate with kappa, its CBS and interval."""
    out = {}
    for p in R.read_json(place.results / TODO1_RESULTS)["main"]:
        if p["method"] == "muonh" and p["step"] in STEPS:
            out[p["seed"], p["step"]] = dict(estimate=p["estimate"]["muonh"], answer=p["result"]["measured"],
                                             answer_ci=p["result"]["ci"])
    if sorted(out) != [(s, t) for s in SEEDS for t in STEPS]:
        raise Refused(f"TODO1's results do not hold the 15 conditions: {sorted(out)}")
    return out


class Sets:
    """Gives, for a condition, the function that measures one of its sets. Takes the weights, the data and the labels of
    a checkpoint and nothing else: TODO1's Checkpoint is not built, since it computes the true gradient."""

    def __init__(self, place):
        self.place, self.weights = place, R.Weights(place)

    def __call__(self, seed, step):
        with np.load(self.place.checkpoints / R.checkpoint_name(seed, step)) as z:
            net = M.Net([torch.from_numpy(z[b]) for b in O.BLOCKS], *self.weights.data(seed))
        return M.measurer(net, lambda number, retry: M.generator(seed, step, number, retry))


# ------------------------------------------------------------------------------ the records of one condition
def condition_id(step):
    return f"step{step:03d}"


class Store:
    """The finished sets of one condition on disk: the numbers in sets/, the center in centers/. A set counts once its
    numbers are written, and they are written last."""

    def __init__(self, folder, cid):
        self.sets, self.centers = folder / "sets" / cid, folder / "centers" / cid

    def save(self, record):
        name = f"set{record['set']:03d}_r{record['retry']}"
        center = self.centers / f"{name}.npz"
        R.write_npz(center, {b: g.numpy() for b, g in zip(O.BLOCKS, record["center"])})
        numbers = {k: v for k, v in record.items() if k != "center"}
        R.write_json(self.sets / f"{name}.json", plain(dict(numbers, center_sha256=R.sha256(center))))

    def load(self, with_center=True):
        """The records in the order they were measured, the last one with its center."""
        files = sorted(self.sets.glob("set*.json"))
        out = [R.read_json(f) for f in files]
        if out and with_center:
            path = self.centers / f"{files[-1].stem}.npz"
            if not path.exists() or R.sha256(path) != out[-1]["center_sha256"]:
                raise Refused(f"{path} is missing or changed since it was written")
            with np.load(path) as z:
                out[-1]["center"] = [torch.from_numpy(z[b]) for b in O.BLOCKS]
        return out


def plain(v):
    """Plain numbers and lists for JSON, which has neither NaN nor infinity: those are written as text."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    return str(v) if isinstance(v, float) and not math.isfinite(v) else v


def measure_condition(store, start, one_set, after=lambda number, retry: None):
    """Measures until the condition is finished, from wherever its records stand. Returns all its sets."""
    sets = store.load()
    while (plan := M.next_set(sets, start)) is not None:
        t = time.time()
        record = dict(set=plan["set"], retry=plan["retry"], **one_set(plan))
        record["seconds"] = time.time() - t
        store.save(record)
        if sets:
            sets[-1].pop("center", None)        # only the last one is needed
        sets.append(record)
        after(plan["set"], plan["retry"])
    return sets


# ------------------------------------------------------------------------------ precheck: tests 1 to 8
def identity():
    """What a precheck vouches for."""
    return dict(code_sha256=R.code_shas(CODE_FILES), checkpoints_sha256=MANIFEST_SHA, todo1_results_sha256=TODO1_SHA,
                versions=R.versions())


def cmd_precheck(place, tests=None):
    if tests is None:
        import exp05_todo2_precheck as P
        tests = P.all_tests
    with one_at_a_time(place, measuring=True):
        t0 = t = time.time()
        out = dict(started_at=R.now(), identity=identity(), machine=R.machine(), tests={},
                   commit=R.git(place, "rev-parse", "HEAD").strip(), uncommitted=R.uncommitted(place),
                   preregistration_sha256=R.sha256(HERE / PREREGISTRATION))
        for n, ok, text, details in tests():
            seconds = time.time() - t
            out["tests"][str(n)] = dict(ok=bool(ok), seconds=seconds, summary=text, details=plain(details))
            print(f"test {n}: {'pass' if ok else 'FAIL'}  {text}  [{seconds:.0f} s]", flush=True)
            t = time.time()
        passed = list(out["tests"]) == [str(n) for n in range(1, TESTS + 1)] and all(
            v["ok"] for v in out["tests"].values())
        out.update(passed=passed, ended_at=R.now(), seconds=time.time() - t0)
        path = place.logs / "precheck" / f"precheck_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        R.write_json(path, out)
        print(f"precheck: {'PASS' if passed else 'FAIL'}  {out['seconds']:.0f} s  {path}")
        if R.env_differs():
            print(f"note: {'; '.join(R.env_differs())}: main will refuse to start")
        if out["uncommitted"]:
            print(f"note: uncommitted changes: {out['uncommitted'][:5]}: main will refuse to start")
    return 0 if passed else 1


def require_precheck(place):
    want = identity()
    found = [p for p in map(R.read_json, sorted((place.logs / "precheck").glob("precheck_*.json")))
             if p["identity"] == want]
    if not found:
        raise Refused("no precheck with this code: run `precheck` first")
    if not found[-1]["passed"]:
        raise Refused("the last precheck with this code did not pass")
    return found[-1]


# ------------------------------------------------------------------------------ trials and their ledgers
def trials(place, seed):
    """[(attempt, folder, ledger)] of one seed, oldest first."""
    out = []
    for p in place.logs.glob(f"exp05-todo2-main_s{seed}_a*/ledger.json"):
        out.append((int(re.fullmatch(r".*_a(\d+)", p.parent.name).group(1)), p.parent, R.read_json(p)))
    return sorted(out, key=lambda t: t[0])


def latest(place, seed):
    """The last trial that is not marked invalid, or None."""
    valid = [t for t in trials(place, seed) if t[2]["status"] != "invalid"]
    return valid[-1] if valid else None


def load_conditions(folder):
    """{condition id: record} of the conditions that are finished or were stopped by a rule."""
    paths = {condition_id(s): folder / "conditions" / f"{condition_id(s)}.json" for s in STEPS}
    return {cid: R.read_json(p) for cid, p in paths.items() if p.exists()}


def measuring_code():
    """What may not change within a trial."""
    return dict(code_sha256=R.code_shas(MEASURE_FILES), checkpoints_sha256=MANIFEST_SHA,
                todo1_results_sha256=TODO1_SHA)


def start_trial(place, seed, pre):
    """(folder, ledger) of the trial to go on with or to begin."""
    commit, measure = R.git(place, "rev-parse", "HEAD").strip(), measuring_code()
    session = dict(started_at=R.now(), ended_at=None, commit=commit, code_sha256=R.code_shas(CODE_FILES),
                   versions=R.versions(), threads=torch.get_num_threads(),
                   preregistration_sha256=R.sha256(HERE / PREREGISTRATION), precheck_started_at=pre["started_at"])
    old, t = trials(place, seed), latest(place, seed)
    if t is not None:
        _, folder, led = t
        if led["status"] == "complete":
            return folder, led
        if led["measuring_code"] != measure:
            raise Refused(f"the measuring code changed since {folder.name} began")
        led["status"], led["failure_reason"] = "running", None
        led["sessions"].append(session)
        R.write_json(folder / "ledger.json", led)
        return folder, led
    if any(x[2]["draw_base"] == M.DRAW_BASE for x in old):
        raise Refused(f"an invalid trial used the same first number of the draws ({M.DRAW_BASE}); todo2.md asks for "
                      "the next one")
    run_id = f"exp05-todo2-main_s{seed}_a{old[-1][0] + 1 if old else 1}"
    manifest = R.read_json(place.checkpoints / "manifest.json")
    led = dict(run_id=run_id, experiment="exp05", role="main", method="muonh_mlp_chunks", status="running", seed=seed,
               seeds=dict(data=seed + 1, init=seed + 2, train=seed + 3), commit=commit, draw_base=M.DRAW_BASE,
               preregistration=PREREGISTRATION, preregistration_sha256=session["preregistration_sha256"],
               measuring_code=measure, code_sha256=session["code_sha256"], versions=R.versions(), machine=R.machine(),
               gpu_model="none (CPU)", gpu_count=0, cost_cap="none (todo2.md)", kappa=M.KAPPA, beta=0.95,
               history=O.HISTORY, data_sha256=manifest["data_sha256"][str(seed)],
               settings=dict(chunks=M.CHUNKS, mixtures=M.MIXTURES, loss_points=M.LOSS_POINTS, data_factor=M.DATA_FACTOR,
                             first_sets=M.FIRST, most_sets=M.MOST, rel=list(M.REL)),
               planned_conditions=[condition_id(s) for s in STEPS], started_at=session["started_at"], ended_at=None,
               sessions=[session], conditions={}, failure_reason=None,
               artifact_paths=["conditions/", "sets/"], wandb_status=None, wandb_url=None)
    folder = place.logs / run_id
    folder.mkdir(parents=True)
    R.write_json(folder / "ledger.json", led)
    return folder, led


def end_session(folder, led, status, reason=None):
    led["status"], led["failure_reason"] = status, reason
    led["sessions"][-1]["ended_at"] = led["ended_at"] = R.now()
    R.write_json(folder / "ledger.json", led)


# ------------------------------------------------------------------------------ main
class Clock:
    """The line after each set: the condition, the number of the set, the time. The time left counts the 13 sets that
    every condition has at least, since a better guess would show how many sets this one needs, and so its spread."""
    USUAL = M.FIRST + 1

    def __init__(self, conditions_left):
        self.left, self.seconds, self.t0, self.last = conditions_left, [], time.time(), time.time()

    def set_done(self, name, number, retry):
        t = time.time()
        self.seconds.append(t - self.last)
        self.last = t
        sets = max(0, self.USUAL - number - 1) + self.USUAL * (self.left - 1)
        left = sets * sum(self.seconds) / len(self.seconds) / 60
        again = f" (shift {retry})" if retry else ""
        print(f"{name}: set {number}{again} done in {self.seconds[-1]:.1f} s | {(t - self.t0) / 60:.1f} min so far, "
              f"at least {left:.0f} min left", flush=True)


def condition_record(place, folder, seed, step, start, sets, stopped):
    """The record of a condition: its value, or the rule that stopped it and what was measured until then."""
    cid, old = condition_id(step), todo1_values(place)[seed, step]
    name = R.checkpoint_name(seed, step)
    rec = dict(condition=cid, seed=seed, step=step, kappa=M.KAPPA, start=start, **old, checkpoint=name,
               checkpoint_sha256=R.read_json(place.checkpoints / "manifest.json")["files"][name]["sha256"],
               seconds=sum(s["seconds"] for s in sets),
               sets_sha256={f.name: R.sha256(f) for f in sorted((folder / "sets" / cid).glob("set*.json"))},
               draws={f"set{s['set']:03d}_r{s['retry']}": O.seed64(M.DRAW_BASE, seed, step, s["set"], s["retry"])
                      for s in sets})
    if stopped is not None:
        rec.update(status="stopped", rule=stopped.rule, reason=str(stopped), result=None, unfinished_set=stopped.partial)
    else:
        r = M.result(sets)
        rec.update(status="done", rule=None, reason=None, unfinished_set=None, result=dict(
            r, ratio=r["cbs"] / old["answer"], ratio_ci=J.ratio_interval(
                r["cbs"], math.log(r["ci"][1] / r["ci"][0]) / 2, old["answer"], old["answer_ci"])))
    return dict(rec, finished_at=R.now())


def cmd_main(place, sets_of=Sets):
    with one_at_a_time(place, measuring=True):
        dirty = R.uncommitted(place)
        if dirty:
            raise Refused(f"uncommitted changes: {dirty[:5]}{' ...' if len(dirty) > 5 else ''}")
        if R.env_differs():
            raise Refused(f"{'; '.join(R.env_differs())}: todo2.md asks to report instead of measuring")
        verified_inputs(place)
        pre = require_precheck(place)
        values, of = todo1_values(place), sets_of(place)
        known = {s: latest(place, s) for s in SEEDS}
        clock = Clock(sum(len(STEPS) - (len(load_conditions(t[1])) if t else 0) for t in known.values()))
        for seed in SEEDS:
            folder, led = start_trial(place, seed, pre)
            if led["status"] == "complete":
                print(f"{led['run_id']}: measured before", flush=True)
                continue
            finished = load_conditions(folder)
            for step in STEPS:
                cid = condition_id(step)
                if cid in finished:
                    continue
                name, store = f"{led['run_id']} {cid}", Store(folder, cid)
                start, stopped = M.START_FACTOR * values[seed, step]["estimate"], None
                try:
                    try:
                        sets = measure_condition(store, start, of(seed, step),
                                                 lambda number, retry: clock.set_done(name, number, retry))
                    except M.Stopped as e:
                        stopped, sets = e, store.load(with_center=False)
                    rec = condition_record(place, folder, seed, step, start, sets, stopped)
                    R.write_json(folder / "conditions" / f"{cid}.json", plain(rec))
                except BaseException as e:
                    end_session(folder, led, "interrupted", f"{cid}: {type(e).__name__}: {e}")
                    raise
                led["conditions"][cid] = dict(status=rec["status"], rule=rec["rule"], seconds=rec["seconds"],
                                              sets=len(sets))
                R.write_json(folder / "ledger.json", led)
                clock.left -= 1
                print(f"{name}: {'finished' if stopped is None else 'STOPPED by a rule, going on with the next one'}",
                      flush=True)
            end_session(folder, led, "complete")
        return finish(place)


def finish(place):
    """The last lines of main: how many conditions have a value, and which rule stopped the others."""
    stopped = [(f"seed {s} {cid}", r["rule"]) for s in SEEDS
               for cid, r in load_conditions(latest(place, s)[1]).items() if r["status"] == "stopped"]
    total = len(SEEDS) * len(STEPS)
    print(f"main: {total - len(stopped)} of {total} conditions have a value, {len(stopped)} stopped by a rule")
    for name, rule in stopped:
        print(f"  {name}: {rule}")
    return 1 if stopped else 0


# ------------------------------------------------------------------------------ the commands
def cmd_analyze(place):
    import exp05_todo2_analysis as A
    with one_at_a_time(place):
        return A.analyze(place)


def cmd_figures(place):
    import exp05_todo2_analysis as A
    import exp05_todo2_figures as FIG
    with one_at_a_time(place):
        return FIG.draw_all(A.collect(place), place.figures)


def cmd_upload(place):
    import exp05_todo2_upload_wandb as W
    with one_at_a_time(place):
        return W.upload_all(place)


COMMANDS = {"precheck": cmd_precheck, "main": cmd_main, "analyze": cmd_analyze, "figures": cmd_figures,
            "upload": cmd_upload}


def main(argv=None, place=PLACE):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS))
    args = ap.parse_args(argv)
    torch.set_num_threads(R.THREADS)
    try:
        return COMMANDS[args.command](place)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; start the same command again to go on", file=sys.stderr)
        return 130


if __name__ == "__main__":
    import exp05_todo2_run                      # the same module the other files import
    sys.exit(exp05_todo2_run.main())
