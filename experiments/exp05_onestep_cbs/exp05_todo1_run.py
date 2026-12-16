"""exp05 TODO1 on the Mac (todo/todo1.md holds every rule). From the repository root, in this order:

    python <this file> checkpoints   the weights of 3 seeds x 6 training steps (once)
    python <this file> precheck      pass criteria 1 to 5
    python <this file> check         measurement 1 (beta at step 5), criterion 6
    python <this file> main          measurement 2 (training steps), criteria 7 and 8
    python <this file> analyze       the judgements, into results/
    python <this file> figures       figures A, B and the supplement, into figures/
    python <this file> upload        W&B, after the measurements

Exit code: 0 done, 1 a criterion is not met or a stop rule stopped the run, 2 refused (nothing was measured),
130 interrupted (Ctrl-C). An interrupted check or main goes on from its first unfinished condition when it is started
again; the draws depend only on the condition, so they are the same as without the interruption.

Gates: check needs a precheck that passed with the same code and checkpoints; main needs that and a check that passed
with the same measuring code; both need a tree with no uncommitted change outside "Claude outputs/" and the Python,
torch and numpy that todo1.md names. A run that a stop rule stopped is not started again.

Records, all outside git: checkpoints/ (here), logs/exp05_todo1/precheck/, and for each trial
logs/exp05_todo1/<run_id>/ with ledger.json, conditions/<condition>.json and raw/<condition>.npz.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import onestep_cbs as O  # noqa: E402
import exp05_todo1_judge as J  # noqa: E402

REGISTERED = {"python": "3.14.11", "torch": "2.14.0", "numpy": "2.5.3"}  # todo1.md, detail 1
THREADS = 4                                     # torch's own choice on this Mac, fixed so that a session cannot differ
MEASURE_FILES = ("onestep_cbs.py", "reference/muon_onestep_reference.py")
CODE_FILES = MEASURE_FILES + ("exp05_todo1_run.py", "exp05_todo1_judge.py", "reference/step5_weights.npz",
                              "reference/estimates_2026-12-16.json")
PREREGISTRATION = "todo/todo1.md"
MAIN_BETA, CHECK_STEP = 0.95, 5
PARTS = ("check", "main")
# the three conditions measured on 2026-12-16 with the reference code's random numbers (todo1.md "すでに見た値"); the
# other set there (2,415, 141) came from another order of the draws
MEASURED_2026_12_16 = {("muon", 0.0): 2390, ("muon", 0.95): 138, ("muonh", 0.95): 139}
TOLERANCE = {2: 0.01, 3: 0.02, 4: 1e-5, 5: 1e-6}


class Refused(Exception):
    """The command may not start; nothing was measured."""


@dataclass(frozen=True)
class Place:
    """Where the commands read and write (the tests use a temporary one)."""
    repo: Path
    checkpoints: Path
    logs: Path
    results: Path
    figures: Path

    @classmethod
    def of(cls, repo):
        exp = Path(repo) / "experiments" / "exp05_onestep_cbs"
        return cls(repo=Path(repo), checkpoints=exp / "checkpoints", logs=Path(repo) / "logs" / "exp05_todo1",
                   results=exp / "results", figures=exp / "figures")


PLACE = Place.of(HERE.parents[1])


# ------------------------------------------------------------------------------ small tools
def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Whole or not at all: a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def git(place, *args):
    return subprocess.run(["git", "-C", str(place.repo), *args], capture_output=True, text=True, check=True).stdout


def uncommitted(place):
    """Changed or untracked paths outside "Claude outputs/"."""
    out = git(place, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    return [e[3:] for e in out.split("\0") if e and not e[3:].startswith("Claude outputs/")]


def versions():
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}


def machine():
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True).stdout.strip()
    return {"cpu": cpu, "arch": platform.machine(), "os": platform.platform(), "threads": torch.get_num_threads()}


def code_shas(names=CODE_FILES):
    return {n: sha256(HERE / n) for n in names}


def env_differs():
    """The versions that are not the registered ones: "torch 2.15.0, registered 2.14.0"."""
    return [f"{k} {v}, registered {REGISTERED[k]}" for k, v in versions().items() if v.split("+")[0] != REGISTERED[k]]


@contextlib.contextmanager
def one_at_a_time(place):
    place.logs.mkdir(parents=True, exist_ok=True)
    with open(place.logs / "lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused("another command of TODO1 is running") from None
        yield


# ------------------------------------------------------------------------------ checkpoints
def checkpoint_name(seed, step):
    return f"s{seed:02d}_step{step:03d}.npz"


def data_sha(x, y):
    return hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()


def cmd_checkpoints(place):
    """Makes the 18 weights once; if they exist, only compares their SHA-256."""
    with one_at_a_time(place):
        manifest = place.checkpoints / "manifest.json"
        if place.checkpoints.exists() and any(place.checkpoints.iterdir()):
            m = verified_manifest(place)
            print(f"the checkpoints exist (made {m['made_at']}); all {len(m['files'])} SHA-256 match, nothing was made")
        else:
            place.checkpoints.mkdir(parents=True, exist_ok=True)
            files, data = {}, {}
            for seed in O.SEEDS:
                x, y = O.make_data(seed)
                data[str(seed)] = data_sha(x, y)
                w = O.train(seed, x, y)
                for step in O.STEPS:
                    path = place.checkpoints / checkpoint_name(seed, step)
                    write_npz(path, {b: w[step][b].numpy() for b in O.BLOCKS})
                    loss = O.ref.Checkpoint(w[step], x, y).loss0
                    files[path.name] = dict(sha256=sha256(path), loss=loss, seed=seed, step=step)
            m = dict(made_at=now(), commit=git(place, "rev-parse", "HEAD").strip(), files=files, data_sha256=data,
                     code_sha256=code_shas(MEASURE_FILES), versions=versions(), machine=machine())
            write_json(manifest, m)
            print(f"made {len(files)} checkpoints in {place.checkpoints}")
        for name, f in m["files"].items():
            print(f"  {name}  loss {f['loss']:.6f}  {f['sha256']}")
    return 0


def verified_manifest(place):
    path = place.checkpoints / "manifest.json"
    if not path.exists():
        raise Refused(f"no checkpoints with a manifest in {place.checkpoints}: run `checkpoints` (if the folder holds "
                      "files without a manifest, move them away first)")
    m = read_json(path)
    bad = [n for n, f in m["files"].items()
           if not (place.checkpoints / n).exists() or sha256(place.checkpoints / n) != f["sha256"]]
    if bad:
        raise Refused(f"checkpoints missing or changed since they were made: {bad}")
    return m


class Weights:
    """Loads checkpoints; keeps the last one, since its per-sample gradients are large."""

    def __init__(self, place):
        self.place, self.manifest = place, verified_manifest(place)
        self._data, self._ck, self._key = {}, None, None

    def data(self, seed):
        if seed not in self._data:
            x, y = O.make_data(seed)
            if data_sha(x, y) != self.manifest["data_sha256"][str(seed)]:
                raise Refused(f"the data of seed {seed} are not those the checkpoints were trained on")
            self._data = {seed: (x, y)}
        return self._data[seed]

    def __call__(self, seed, step):
        if self._key != (seed, step):
            with np.load(self.place.checkpoints / checkpoint_name(seed, step)) as z:
                w = {b: torch.from_numpy(z[b]) for b in O.BLOCKS}
            self._ck, self._key = O.ref.Checkpoint(w, *self.data(seed)), (seed, step)
        return self._ck

    def facts(self, seed, step):
        """What a condition's record says about its checkpoint."""
        ck = self(seed, step)
        f = self.manifest["files"][checkpoint_name(seed, step)]
        return dict(checkpoint=checkpoint_name(seed, step), checkpoint_sha256=f["sha256"], loss=ck.loss0,
                    estimates_without_kappa=O.estimates(ck)), O.spectrum(ck.grad64)

    def meter(self, seed, step, beta, method):
        return O.Meter(self(seed, step), seed, step, beta, method)


# ------------------------------------------------------------------------------ precheck: criteria 1 to 5
def identity(place):
    """What a precheck vouches for: the code and the checkpoints."""
    return dict(code_sha256=code_shas(), checkpoints_sha256=sha256(place.checkpoints / "manifest.json"))


def reference_order(ck, method, beta, history, batches, rel, draws, seed, eta):
    """The new code's draws in the order of the reference's measure(): one generator for all batches."""
    gen = torch.Generator().manual_seed(seed)
    out = {b: np.zeros((draws, len(rel))) for b in batches}
    for d in range(draws):
        for b in batches:
            out[b][d], _ = O.one_draw(ck, method, beta, history, b, rel, eta, gen)
    return out


def precheck_items(place):
    """[(criterion, ok, {what: value})] in the order of todo1.md."""
    res = subprocess.run([sys.executable, str(HERE / "reference/muon_onestep_reference.py"), "check"],
                         capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    yield 1, res.returncode == 0 and "\nALL OK" in res.stdout, dict(
        last_line=(res.stdout.strip().splitlines() or ["(no output)"])[-1], exit_code=res.returncode,
        output=res.stdout, errors=res.stderr)

    x, y = O.make_data(0)
    with np.load(HERE / "reference/step5_weights.npz") as z:
        ck = O.ref.Checkpoint({b: torch.from_numpy(z[b]) for b in O.BLOCKS}, x, y)
    rows, ok = {}, True
    for method, beta, history, batches, rel, _, _ in O.ref.DONE:
        eta, best = ck.noise_free(method)
        old = O.ref.summarize(ck.measure(method, beta, history, batches, rel, 96, 20261216, eta), rel, best, boot=1)
        raw = reference_order(ck, method, beta, history, batches, rel, 96, 20261216, eta)
        new = O.crossing(list(batches), [O.point_share(raw[b], rel, best)[0] for b in batches])
        noted = MEASURED_2026_12_16[method, beta]
        gaps = new / old["measured"] - 1, new / noted - 1
        ok &= all(abs(g) <= TOLERANCE[2] for g in gaps)
        rows[f"{method} beta {beta} history {history}"] = dict(
            new=new, reference_now=old["measured"], noted_2026_12_16=noted, gap_to_reference=gaps[0],
            gap_to_noted=gaps[1])
    yield 2, ok, rows

    weights, want = Weights(place), read_json(HERE / "reference/estimates_2026-12-16.json")
    kappa, rows, worst = O.ref.kappa(MAIN_BETA, O.HISTORY), {}, (0.0, None)
    norm = 0.0
    for seed in O.SEEDS:
        for i, step in enumerate(O.STEPS):
            c = weights(seed, step)
            got = O.estimates(c)
            for f in O.FORMULAS:
                w = want["estimate_with_kappa"][f][str(seed)][i]
                gap = kappa * got[f] / w - 1
                rows[f"{f} s{seed} step{step}"] = dict(new=kappa * got[f], reference=w, gap=gap)
                worst = max(worst, (abs(gap), f"{f} s{seed} step{step}"))
            u = O.ref.newton_schulz({b: c.grad64[b].float() for b in O.BLOCKS})
            for eta in (0.01, 0.1, 0.5, 1.0):
                after = O.weights_after_step(c, u, eta, "muonh")
                norm = max([norm] + [abs(float(after[b].double().norm() / c.w[b].double().norm()) - 1)
                                     for b in O.BLOCKS])
    yield 3, len(rows) == 54 and worst[0] <= TOLERANCE[3], dict(
        estimates=len(rows), largest_gap=worst[0], largest_gap_at=worst[1], kappa=kappa, rows=rows)
    yield 4, norm <= TOLERANCE[4], dict(
        largest_relative_change=norm, steps="18 checkpoints x step sizes 0.01, 0.1, 0.5, 1")

    rows = {}
    for beta in O.BETAS:
        q = O.ref.momentum_weights(beta, O.HISTORY)
        idx = torch.randint(O.N, (len(q), 128), generator=torch.Generator().manual_seed(0))
        opt = O.optimizer_gradient(ck, beta, idx)
        for name, dtype in (("double", torch.float64), ("single", torch.float32)):
            g = O.grouped_sum(ck, idx, q, dtype)
            rows[f"beta {beta} {name}"] = max(float((g[b].double() - opt[b]).abs().max() / opt[b].abs().max())
                                              for b in O.BLOCKS)
    worst5 = max(v for k, v in rows.items() if k.endswith("double"))
    yield 5, worst5 <= TOLERANCE[5], dict(largest_gap_double=worst5, rows=rows,
                                          note="single precision, as in the measurement, is for information")


def brief(n, d):
    if n == 1:
        return f"reference check: {d['last_line']}"
    if n == 2:
        return "; ".join(f"{k}: {r['new']:.1f} (reference now {r['reference_now']:.1f}, noted {r['noted_2026_12_16']}; "
                         f"gaps {r['gap_to_reference']:+.2%}, {r['gap_to_noted']:+.2%})" for k, r in d.items())
    if n == 3:
        return f"{d['estimates']} estimates, largest gap {d['largest_gap']:.3%} ({d['largest_gap_at']})"
    if n == 4:
        return f"largest relative change of a Frobenius norm after one MuonH step {d['largest_relative_change']:.1e}"
    return f"grouped sum against the optimizer, largest relative gap {d['largest_gap_double']:.1e} (double precision)"


def cmd_precheck(place, items=precheck_items):
    with one_at_a_time(place):
        verified_manifest(place)
        t0, out = time.time(), dict(started_at=now(), identity=identity(place), versions=versions(), machine=machine(),
                                    commit=git(place, "rev-parse", "HEAD").strip(), uncommitted=uncommitted(place),
                                    preregistration_sha256=sha256(HERE / PREREGISTRATION), criteria={})
        passed, t = True, time.time()
        for n, ok, details in items(place):
            seconds = time.time() - t
            out["criteria"][str(n)] = dict(ok=bool(ok), seconds=seconds, **details)
            print(f"criterion {n}: {'pass' if ok else 'FAIL'}  {brief(n, details)}  [{seconds:.0f} s]", flush=True)
            t = time.time()
            passed &= bool(ok)
            if not ok:
                break                           # todo1.md: in order; a failure stops here
        differs = env_differs()
        out.update(passed=passed and len(out["criteria"]) == 5, ended_at=now(), seconds=time.time() - t0)
        path = place.logs / "precheck" / f"precheck_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        write_json(path, out)
        print(f"precheck: {'PASS' if out['passed'] else 'FAIL'}  {out['seconds']:.0f} s  {path}")
        if differs:
            print(f"note: {'; '.join(differs)}: check and main will refuse to start")
    return 0 if out["passed"] else 1


def require_precheck(place):
    want = identity(place)
    files = sorted((place.logs / "precheck").glob("precheck_*.json"))
    found = [p for p in map(read_json, files) if p["identity"] == want]
    if not found:
        raise Refused("no precheck with this code and these checkpoints: run `precheck` first")
    if not found[-1]["passed"]:
        raise Refused("the last precheck with this code did not pass")
    return found[-1]


# ------------------------------------------------------------------------------ trials and their ledgers
def condition_id(step, beta, method):
    return f"step{step:03d}_b{round(beta * 1000):04d}_{method}"


def conditions(part):
    """[(step, beta, method)] of one seed."""
    if part == "check":
        return [(CHECK_STEP, beta, "muonh") for beta in O.BETAS]
    return [(step, MAIN_BETA, method) for step in O.STEPS for method in O.METHODS]


def trials(place, part, seed):
    """[(attempt, folder, ledger)] of one part and seed, oldest first."""
    out = []
    for p in place.logs.glob(f"exp05-todo1-{part}_s{seed}_a*/ledger.json"):
        out.append((int(re.fullmatch(r".*_a(\d+)", p.parent.name).group(1)), p.parent, read_json(p)))
    return sorted(out, key=lambda t: t[0])


def latest(place, part, seed):
    """The last trial that is not marked invalid, or None."""
    valid = [t for t in trials(place, part, seed) if t[2]["status"] != "invalid"]
    return valid[-1] if valid else None


def load_conditions(folder, part):
    """{condition id: record} of the finished conditions of one trial."""
    out = {}
    for c in conditions(part):
        p = folder / "conditions" / f"{condition_id(*c)}.json"
        if p.exists():
            out[p.stem] = read_json(p)
    return out


def x_of(rec, formula):
    return rec["result"]["measured"] / (rec["kappa"] * rec["estimates_without_kappa"][formula])


def check_verdict(place):
    """Criterion 6 from the records of the three seeds."""
    xs, ids = {}, {}
    for seed in O.SEEDS:
        t = latest(place, "check", seed)
        if t is None or t[2]["status"] != "complete":
            raise Refused(f"`check` is not complete for seed {seed}")
        recs = load_conditions(t[1], "check")
        xs[seed], ids[str(seed)] = [x_of(recs[condition_id(*c)], "muonh") for c in conditions("check")], t[1].name
    return dict(J.criterion6(xs), x={str(s): v for s, v in xs.items()}, betas=list(O.BETAS), runs=ids)


def measuring_code(place):
    """What may not change within a trial, nor between check and main."""
    return dict(code_sha256=code_shas(MEASURE_FILES), checkpoints_sha256=sha256(place.checkpoints / "manifest.json"))


def start_trial(place, part, seed, pre):
    """(folder, ledger) of the trial to go on with or to begin."""
    measure = measuring_code(place)
    commit = git(place, "rev-parse", "HEAD").strip()
    session = dict(started_at=now(), ended_at=None, commit=commit, code_sha256=code_shas(), versions=versions(),
                   preregistration_sha256=sha256(HERE / PREREGISTRATION), precheck_started_at=pre["started_at"])
    old = trials(place, part, seed)
    t = latest(place, part, seed)
    if t is not None:
        led = t[2]
        if led["status"] == "stopped":
            raise Refused(f"{t[1].name} was stopped by a rule: {led['failure_reason']}. Consult before anything else")
        if led["status"] == "complete":
            return t[1], led
        if led["measuring_code"] != measure:
            raise Refused(f"the measuring code or the checkpoints changed since {t[1].name} began")
        led["status"], led["failure_reason"] = "running", None
        led["sessions"].append(session)
        write_json(t[1] / "ledger.json", led)
        return t[1], led
    if any(x[2]["draw_base"] == O.DRAW_BASE for x in old):
        raise Refused(f"an invalid trial used the same first number of the draws ({O.DRAW_BASE}); todo1.md asks for "
                      "the next one")
    run_id = f"exp05-todo1-{part}_s{seed}_a{old[-1][0] + 1 if old else 1}"
    led = dict(run_id=run_id, experiment="exp05", role=part, method="muonh_muon_mlp", status="running", seed=seed,
               seeds=dict(data=seed + 1, init=seed + 2, train=seed + 3), commit=commit, draw_base=O.DRAW_BASE,
               preregistration=PREREGISTRATION, preregistration_sha256=session["preregistration_sha256"],
               measuring_code=measure, code_sha256=code_shas(), versions=versions(), machine=machine(),
               gpu_model="none (CPU)", gpu_count=0, cost_cap="none (todo1.md)", history=O.HISTORY, draws=O.DRAWS,
               resamples=O.BOOT, data_sha256=read_json(place.checkpoints / "manifest.json")["data_sha256"][str(seed)],
               planned_conditions=[condition_id(*c) for c in conditions(part)], started_at=session["started_at"],
               ended_at=None, sessions=[session], conditions={}, repeats=[], failure_reason=None,
               artifact_paths=["conditions/", "raw/"], wandb_status=None, wandb_url=None)
    folder = place.logs / run_id
    folder.mkdir(parents=True)
    write_json(folder / "ledger.json", led)
    return folder, led


def end_session(folder, led, status, reason=None):
    led["status"], led["failure_reason"] = status, reason
    led["sessions"][-1]["ended_at"] = led["ended_at"] = now()
    write_json(folder / "ledger.json", led)


# ------------------------------------------------------------------------------ check and main
def measure_condition(place, part, seed, c, weights, search_box):
    """(record, arrays, batches measured now) of one condition. main takes MuonH at step 5 from check, and measures a
    condition again with 384 draws when its interval is wider than criterion 8 allows."""
    step, beta, method = c
    facts, grad = weights.facts(seed, step)
    meter = weights.meter(seed, step, beta, method)
    rng, source = O.boot_rng(seed, step, beta, method), None
    if part == "main" and (step, method) == (CHECK_STEP, "muonh"):
        _, folder, led = latest(place, "check", seed)
        raw = folder / "raw" / f"{condition_id(*c)}.npz"
        if sha256(raw) != load_conditions(folder, "check")[condition_id(*c)]["raw_sha256"]:
            raise Refused(f"{raw} changed since it was measured")
        with np.load(raw) as z:
            s, source = O.Search.load(z, meter, rng), led["run_id"]
        search_box.append(s)
        before = len(s.attempts)
        result, boot = s.result()
    else:
        s = O.Search(meter, meter.best, O.REL_STEPS[method], rng)
        search_box.append(s)
        before = 0
        result, boot = s.run()
    if part == "main" and result["half_width"] > O.HALF_WIDTH_MAX and not result["redone"]:
        first = {k: result[k] for k in ("measured", "ci", "half_width")}
        result, boot = s.redo()
        result["with_192_draws"] = first
    rec = dict(condition=condition_id(*c), seed=seed, step=step, beta=beta, method=method,
               kappa=O.ref.kappa(beta, O.HISTORY), **facts, result=result, from_run=source,
               noise_free=dict(step_size=meter.eta_inf, progress=meter.best))
    arrays = dict(s.arrays(), boot=boot, **{f"gradient_spectrum_{b}": v for b, v in grad.items()})
    return rec, arrays, len(s.attempts) - before


def run_part(place, part, weights_of=Weights):
    with one_at_a_time(place):
        dirty = uncommitted(place)
        if dirty:
            raise Refused(f"uncommitted changes: {dirty[:5]}{' ...' if len(dirty) > 5 else ''}")
        differs = env_differs()
        if differs:
            raise Refused(f"{'; '.join(differs)}: todo1.md (detail 1) asks to stop and report")
        pre = require_precheck(place)
        if part == "main":
            v = check_verdict(place)
            if not v["ok"]:
                raise Refused(f"`check` did not pass criterion 6: {v['max_over_min']}")
            if any(latest(place, "check", s)[2]["measuring_code"] != measuring_code(place) for s in O.SEEDS):
                raise Refused("the measuring code or the checkpoints changed since `check`")
        weights = weights_of(place)
        todo = len(O.SEEDS) * len(conditions(part))
        done, spent, t0 = 0, [], time.time()
        for seed in O.SEEDS:
            folder, led = start_trial(place, part, seed, pre)
            finished = load_conditions(folder, part)
            if led["status"] == "complete":
                done += len(finished)
                continue
            print(f"{led['run_id']}: {len(finished)} of {len(conditions(part))} conditions were finished before",
                  flush=True)
            for c in conditions(part):
                cid, t, box = condition_id(*c), time.time(), []
                if cid in finished:
                    done += 1
                    continue
                try:
                    rec, arrays, count = measure_condition(place, part, seed, c, weights, box)
                except O.Stopped as e:
                    if box:
                        write_npz(folder / "raw" / f"{cid}_stopped.npz", box[0].arrays())
                    end_session(folder, led, "stopped", f"{cid}: {e}")
                    print(f"STOPPED at {led['run_id']} {cid}: {e}\nConsult before going on (todo1.md).", flush=True)
                    return 1
                except BaseException as e:
                    end_session(folder, led, "interrupted", f"{cid}: {type(e).__name__}: {e}")
                    raise
                write_npz(folder / "raw" / f"{cid}.npz", arrays)
                seconds = time.time() - t
                rec.update(seconds=seconds, finished_at=now(), commit=led["sessions"][-1]["commit"],
                           raw_sha256=sha256(folder / "raw" / f"{cid}.npz"))
                write_json(folder / "conditions" / f"{cid}.json", rec)
                led["conditions"][cid] = dict(seconds=seconds, batches=len(rec["result"]["batches"]),
                                              measured_now=count, from_run=rec["from_run"])
                led["repeats"] += [dict(condition=cid, **r) for r in rec["result"]["repeats"]]
                write_json(folder / "ledger.json", led)
                done += 1
                spent.append(seconds)
                left = sum(spent) / len(spent) * (todo - done)
                print(f"[{done}/{todo}] {led['run_id']} {cid}: {count} batches measured in {seconds:.0f} s | "
                      f"{(time.time() - t0) / 60:.1f} min so far, about {left / 60:.0f} min left", flush=True)
            end_session(folder, led, "complete")
        return finish(place, part)


def main_verdict(place):
    """Criteria 7 and 8 from the records of the three seeds."""
    results, ids = {}, {}
    for seed in O.SEEDS:
        t = latest(place, "main", seed)
        if t is None or t[2]["status"] != "complete":
            raise Refused(f"`main` is not complete for seed {seed}")
        ids[str(seed)] = t[1].name
        results.update({f"s{seed} {cid}": r["result"] for cid, r in load_conditions(t[1], "main").items()})
    return dict(criterion7=J.criterion7(results), criterion8=J.criterion8(results), runs=ids)


def finish(place, part):
    if part == "check":
        v = check_verdict(place)
        write_json(place.logs / "check_verdict.json", dict(v, made_at=now()))
        print(f"criterion 6: {'pass' if v['ok'] else 'FAIL'}  max / min of x over the betas (limit {v['limit']}): "
              + ", ".join(f"seed {s} {r:.3f}" for s, r in v["max_over_min"].items()))
        return 0 if v["ok"] else 1
    v = main_verdict(place)
    write_json(place.logs / "main_verdict.json", dict(v, made_at=now()))
    c7, c8 = v["criterion7"], v["criterion8"]
    print(f"criterion 7: {'pass' if c7['ok'] else 'FAIL'}  {c7['conditions']} conditions, not met {c7['not_met']}")
    print(f"criterion 8: {'pass' if c8['ok'] else 'FAIL'}  widest half-width {c8['widest']:.1%} "
          f"(limit {c8['limit']:.0%}), measured again with {O.REDO_DRAWS} draws: {c8['redone'] or 'none'}, "
          f"not met {c8['not_met'] or 'none'}")
    return 0 if c7["ok"] and c8["ok"] else 1


# ------------------------------------------------------------------------------ the commands
def cmd_analyze(place):
    import exp05_todo1_analysis as A
    with one_at_a_time(place):
        return A.analyze(place)


def cmd_figures(place):
    import exp05_todo1_analysis as A
    import exp05_todo1_figures as FIG
    with one_at_a_time(place):
        return FIG.draw_all(A.collect(place), place.figures)


def cmd_upload(place):
    import exp05_todo1_upload_wandb as W
    with one_at_a_time(place):
        return W.upload_all(place)


COMMANDS = {"checkpoints": cmd_checkpoints, "precheck": cmd_precheck, "check": lambda p: run_part(p, "check"),
            "main": lambda p: run_part(p, "main"), "analyze": cmd_analyze, "figures": cmd_figures, "upload": cmd_upload}


def main(argv=None, place=PLACE):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS))
    args = ap.parse_args(argv)
    torch.set_num_threads(THREADS)
    try:
        return COMMANDS[args.command](place)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; start the same command again to go on", file=sys.stderr)
        return 130


if __name__ == "__main__":
    import exp05_todo1_run                      # the same module the other files import: one Refused, one PLACE
    sys.exit(exp05_todo1_run.main())
