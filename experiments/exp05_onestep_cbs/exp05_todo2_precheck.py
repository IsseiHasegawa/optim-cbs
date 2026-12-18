"""Tests 1 to 8 of exp05 TODO2 (todo/todo2.md "測る前"), all of which have to pass before anything is measured.

None of them touches a checkpoint of TODO1: the problems are small random ones and those of the rehearsal, and test 4
takes TODO1's data with new random weights (detail 4). Every test returns (ok, one line, details); tests/ runs lighter
forms of tests 1 to 7 from here.

This is the only file besides tests/ that imports reference/todo2_*.py.
"""
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import onestep_cbs as O                         # also puts reference/ on the path
import exp05_todo2_judge as J
import exp05_todo2_measure as M
import exp05_todo2_run as RUN
import todo2_reference as REF
import todo2_rehearsal as REHEARSAL

REHEARSED = 155.2                               # seed 12, step 5, in reference/todo2_rehearsal_conditions.csv


# ------------------------------------------------------------------------------ the problems
def small_problem(seed=5, n=3000, sizes=(12, 24, 24, 6)):
    """(weights, data, labels) of a small random network whose labels come from another random network."""
    g = torch.Generator().manual_seed(40500 + seed)

    def matrices(scale):
        return [torch.randn(b, a, generator=g) * scale / math.sqrt(a) for a, b in zip(sizes, sizes[1:])]
    x, teacher, w = torch.randn(n, sizes[0], generator=g), matrices(2.0), matrices(1.0)
    with torch.no_grad():
        h = x
        for t in teacher[:-1]:
            h = torch.nn.functional.gelu(h @ t.T)
        y = (h @ teacher[-1].T).argmax(1)
    return w, x, y


def both(w, x, y):
    """The same problem for the new code and for the reference."""
    return M.Net(w, x, y), REF.Problem(w, x, y)


def generators(seed):
    return torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)


def problems():
    """{name: (network, reference problem, grid index of the middle batch)}: two of the rehearsal's and a small one."""
    out = {}
    for seed, step, k0 in ((12, 40, 18), (13, 300, 21)):
        p = REHEARSAL.stand_in(seed)[step]
        out[f"rehearsal seed {seed} step {step}"] = (*both(p.w, p.x, p.y), k0)
    out["small"] = (*both(*small_problem()), 12)
    return out


# ------------------------------------------------------------------------------ tests 1 to 5: one set
def test1(cases, limit=1e-3):
    """The 90% batch of one set against the reference with the same random numbers: set 0 with its own center, then a
    set with the center of the one before (each code its own) and a shifted range of step sizes."""
    rows = {}
    for name, (net, p, k0) in cases.items():
        mine, theirs = generators(7100 + k0)
        centers, c = (None, None), M.chunk_points(k0)
        for number, rel in enumerate((M.REL, tuple(r * 0.9 for r in M.REL))):
            new = M.measure_set(net, k0, c, rel, centers[0], mine)
            cbs, far, note = REF.one_set(p, k0, REF.chunk_size(k0, REF.kappa()), centers[1], theirs, REF.kappa(), rel)
            centers = new["center"], far
            rows[f"{name}, set {number}"] = dict(
                new=new["cbs"], reference=cbs, gap=new["cbs"] / cbs - 1, batches=new["batches"],
                gap_of_the_100_percent=new["full"] / note["full"] - 1,
                largest_gap_of_a_share=max(abs(a - b) for a, b in zip(new["shares"], note["shares"])),
                gap_of_side_value_a=None if note["plain"] is None or new["cbs_uncorrected"] is None
                else new["cbs_uncorrected"] / note["plain"] - 1,
                same_batches=new["k"] == note["ks"], same_ends=set(new["ends"]) == set(note["ends"]),
                same_blank_of_side_value_a=(note["plain"] is None) == (new["cbs_uncorrected"] is None))
    worst = max(abs(r["gap"]) for r in rows.values())
    same = all(r["same_batches"] and r["same_ends"] and r["same_blank_of_side_value_a"] for r in rows.values())
    return worst <= limit and same and len(cases) >= 2, (
        f"one set against the reference: largest gap of the 90% batch {worst:.1e} ({len(rows)} sets, {len(cases)} "
        f"problems; limit {limit:g})"), dict(limit=limit, rows=rows)


def test2(net, c, count=10000, seed=11):
    """The mixing weights, and the size of the mixed noise against what the scatter of the chunks gives (detail 3)."""
    g = torch.Generator().manual_seed(seed)
    chunks = [torch.stack(v) for v in zip(*[net.mean_gradient(net.draw(c, g)) for _ in range(M.CHUNKS)])]
    sums = squares = 0.0
    power, done = np.zeros(len(chunks)), 0
    while done < count:
        z = M.mixing_weights(min(M.MIXTURES, count - done), g)
        sums = max(sums, float(z.double().sum(1).abs().max()))
        squares = max(squares, float(((z.double() ** 2).sum(1) - 1).abs().max()))
        power += [float((e.double() ** 2).sum()) for e in M.mixed(z, chunks)]
        done += len(z)
    want = np.array([float(((v.double() - v.double().mean(0)) ** 2).sum()) / (M.CHUNKS - 1) for v in chunks])
    gaps = power / count / want - 1
    ok = sums <= 1e-6 and squares <= 1e-6 and np.abs(gaps).max() <= 0.05 and count >= 1000
    return ok, (f"mixing weights: |sum| at most {sums:.1e}, |sum of squares - 1| at most {squares:.1e} (limit 1e-6); size "
                f"of the mixed noise off by {' '.join(f'{v:+.1%}' for v in gaps)} per matrix (limit 5%, {count:,} "
                "mixtures)"), dict(mixtures=count, gaps=gaps)


def relative(a, b):
    """Largest |a - b| / |b| over the matrices, in the Frobenius norm."""
    return max(float((u.double() - v.double()).norm() / v.double().norm()) for u, v in zip(a, b))


def test3(net, k0, seed=12, limit=1e-5):
    """The mean of the two gradients of a pair is the center, from the smallest noise of a set to the largest."""
    g, c = torch.Generator().manual_seed(seed), M.chunk_points(k0)
    chunks = [torch.stack(v) for v in zip(*[net.mean_gradient(net.draw(c, g)) for _ in range(M.CHUNKS)])]
    center, noise = [v.mean(0) for v in chunks], M.mixed(M.mixing_weights(M.MIXTURES, g), chunks)
    worst = 0.0
    for times in (math.sqrt(1 / M.CHUNKS), *(M.amplitude(O.batch_at(k0 + j), c) for j in (M.HIGHEST, 0, M.LOWEST))):
        for i in range(M.MIXTURES):
            plus, minus = M.pair(center, noise, i, times)
            worst = max(worst, relative([(a + b) / 2 for a, b in zip(plus, minus)], center))
            if relative(plus, center) < 1e-3:
                return False, "a pair without noise", {}
    return worst <= limit, f"mean of a pair against the center: largest relative gap {worst:.1e} (limit {limit:g})", dict(
        largest_gap=worst)


def todo1_problem(seed=0, weights_seed=2026121704):
    """TODO1's data with new random weights (no checkpoint)."""
    x, y = O.make_data(seed)
    g = torch.Generator().manual_seed(weights_seed)
    w = {b: torch.randn(*s, generator=g) / math.sqrt(s[1]) for b, s in zip(O.BLOCKS, ((256, 64), (256, 256), (16, 256)))}
    return w, x, y


def test4(problem, limit=1e-3):
    """With every point once and the true gradient, the progress is TODO1's. Along the true gradient and along one noisy
    direction, at the five relative step sizes around TODO1's best one."""
    w, x, y = problem
    ck = O.ref.Checkpoint(w, x, y)
    net = M.Net([w[b] for b in O.BLOCKS], x, y)
    true = [ck.grad64[b].float() for b in O.BLOCKS]
    progress = M.Progress(net, torch.arange(len(x)), true)
    eta, best = ck.noise_free("muonh")
    noisy = net.mean_gradient(net.draw(2000, torch.Generator().manual_seed(13)))
    gaps = []
    for grads in (true, noisy):
        u, units = O.ref.newton_schulz(dict(zip(O.BLOCKS, grads))), M.directions(grads)
        gaps += [(progress(M.muonh_step(net.w, units, eta * r)) - ck.progress(u, eta * r, "muonh")) / best
                 for r in M.REL]
    _, along = M.best_along(lambda size: progress(M.muonh_step(net.w, M.directions(true), size)))
    worst = max(abs(g) for g in gaps)
    return worst <= limit, (f"progress on all points against TODO1's: largest gap {worst:.1e} of the best progress (limit "
                            f"{limit:g}); the best progress itself {along / best - 1:+.1e}"), dict(
                                gaps=gaps, best_todo1=best, best_new=along)


def test5(nets, limit=1e-5):
    """A MuonH step leaves the Frobenius norm of every matrix as it was."""
    worst = 0.0
    for net in nets:
        units = M.directions(net.mean_gradient(net.draw(1000, torch.Generator().manual_seed(14))))
        for size in (*M.SEARCH, 0.05, 0.3):
            for before, after in zip(net.w, M.muonh_step(net.w, units, size)):
                worst = max(worst, abs(float(after.double().norm() / before.double().norm()) - 1))
    return worst <= limit, (f"Frobenius norms after one MuonH step: largest relative change {worst:.1e} (limit "
                            f"{limit:g})"), dict(largest_change=worst)


# ------------------------------------------------------------------------------ test 6: the rules, on made-up numbers
class MadeUp:
    """Stands in for measure_set. values: ln CBS of the sets 1, 2, ...; place: for every try of set 0 its 90% batch and
    the ends it chose; ends: the ends that later sets choose. Keeps the plans it was given."""

    def __init__(self, values, place=((250.0, ()),), ends=()):
        self.values, self.place, self.ends, self.plans = values, place, dict(ends), []

    def __call__(self, plan):
        self.plans.append(plan)
        if plan["set"] == 0:
            cbs, ends = self.place[plan["retry"]]
        else:
            cbs, ends = math.exp(self.values[plan["set"] - 1]), self.ends.get(plan["set"], ())
        k = [plan["k0"] - 1, plan["k0"], plan["k0"] + 1]
        return dict(k0=plan["k0"], k=k, shares=[0.8, 0.9, 1.0], rel=list(plan["rel"]), ends=list(ends), cbs=cbs,
                    cbs_uncorrected=cbs if plan["set"] != 3 else None, chunk_points=plan["c"],
                    center=[torch.tensor([float(plan["set"])])])


def go(fake, start=221.0):
    """All sets of a condition with made-up numbers (no files)."""
    sets = []
    while (plan := M.next_set(sets, start)) is not None:
        sets.append(dict(set=plan["set"], retry=plan["retry"], **fake(plan)))
    return sets


def spread_out(s, n=80):
    """n values of ln CBS around ln 300 whose first 12 have the standard deviation s; the later ones scatter more."""
    first = [s * math.sqrt(11 / 12) * (-1) ** i for i in range(12)]
    return [math.log(300) + v for v in first + [3 * s * (-1) ** i for i in range(n - 12)]]


def rule_sets():
    """How many sets. By hand, (2.201 x .10 / ln 1.1)^2 = 5.3; .2 gives 21.3, .29 gives 44.8 and .5 gives 133.3."""
    for s, needed, sets in ((0.10, 12, 12), (0.2, 22, 22), (0.29, 45, 45), (0.5, 134, 80)):
        values = spread_out(s)
        done = go(MadeUp(values))
        r = M.result(done)
        yield f"spread {s}: {sets} sets, {needed} needed", (
            (r["sets"], r["needed"], len(done)) == (sets, needed, sets + 1) and abs(r["spread"] - s) < 1e-12)
        half = 2.2009851600916 * s / math.sqrt(sets)
        yield f"spread {s}: value and interval", (
            abs(math.log(r["cbs"]) - sum(values[:sets]) / sets) < 1e-12
            and abs(math.log(r["ci"][1] / r["cbs"]) - half) < 1e-12 and abs(math.log(r["cbs"] / r["ci"][0]) - half) < 1e-12
            and abs(r["half_width"] - (math.exp(half) - 1)) < 1e-12)
        yield f"spread {s}: side values", (
            r["side_a"] is None and r["side_a_sets"] == sets - 1 and abs(r["side_b"] / 256 - 1) < 1e-9)


def rule_place():
    """Where a condition begins, what set 0 decides, and the shifts of the range of step sizes."""
    flat = spread_out(0.05)
    fake = MadeUp(flat)
    go(fake, start=221.0)                       # 2 log2(221) = 15.6 -> 16 -> batch 256; 10 x 256 / .030393 / 64 = 1316.1
    a, b, c = fake.plans[:3]
    yield "start at the nearest batch of the grid", (a["k0"], a["c"], a["center"]) == (16, 1317, None)
    yield "set 0 moves the middle batch", (b["k0"], b["c"]) == (16, 1317) and c["k0"] == 16
    fake = MadeUp(flat, place=((1000.0, ()),))  # 2 log2(1000) = 19.93 -> 20 -> batch 1,024; 5264.4 -> 5,265 points
    go(fake)
    yield "middle batch and chunk from set 0", {(p["k0"], p["c"]) for p in fake.plans[1:]} == {(20, 5265)}
    yield "every set takes the center of the one before", [
        float(p["center"][0]) for p in fake.plans[1:]] == list(range(12))
    for ends, factor in ((("low",), 0.7), (("high",), 1.35)):
        fake = MadeUp(flat, place=((500.0, ends), (500.0, ends), (500.0, ends), (500.0, ())), ends={2: ("low", "high")})
        sets = go(fake)
        zero = fake.plans[:4]
        yield f"{ends[0]} end: three shifts by {factor}", (
            [(p["set"], p["retry"], p["k0"], p["center"]) for p in zero] == [(0, i, 16, None) for i in range(4)]
            and all(abs(p["rel"][j] - r * factor ** i) < 1e-12 for i, p in enumerate(zero)
                    for j, r in enumerate((.7, .85, 1., 1.2, 1.4)))
            and {p["rel"] for p in fake.plans[4:]} == {zero[3]["rel"]} and fake.plans[4]["k0"] == 18)
        yield f"{ends[0]} end: later ends are only counted", M.result(sets)["sets_at_an_end"] == 1 and len(sets) == 16
        yield f"{ends[0]} end: stop after three shifts", stopped(lambda: go(MadeUp(flat, place=((500.0, ends),) * 5)),
                                                                 "after 3 shifts")
    yield "both ends: stop at once", stopped(lambda: go(MadeUp(flat, place=((500.0, ("high", "low")),))), "both ends")


def stopped(run, text):
    try:
        run()
    except M.Stopped as e:
        return text in str(e)
    return False


def curve(cbs, best=0.05, size=0.2, width=1.2, top=1.0, kept=0.95, c=1317):
    """Made-up (along, pairs): the best step is `size`, the share rises with ln batch and is 90% of best x (2 - kept) at
    `cbs`, and the best relative step of every noisy progress is `top`."""
    def along(s):
        return best * (1 - ((math.log(s) - math.log(size)) / width) ** 2)

    def pairs(times, sizes):
        if abs(times - 0.125) < 1e-12:
            level = kept
        else:
            batch = c * M.KAPPA / (times ** 2 + 1 / 64)
            level = (0.9 + 0.1 * math.log(batch / cbs)) * (2 - kept)
        rel = np.array(sizes) / size
        return np.tile(best * level * (1 - 0.2 * (rel - top) ** 2), (16, 1))
    return along, pairs


def rule_one_set():
    """Steps 6 to 8 and the stop rules of a set, around batch 256."""
    def read(along, pairs, rel=M.REL):
        return M.read_set(along, pairs, 16, 1317, rel)
    r = read(*curve(250.0))
    yield "the best step and the 100%", (abs(r["step_size"] / 0.2 - 1) < 1e-3 and abs(r["best"] / 0.05 - 1) < 1e-6
                                         and abs(r["kept"] - 0.95) < 1e-4 and abs(r["full"] / 0.0525 - 1) < 1e-4)
    yield "90% between two neighbours", r["batches"] == [181, 256, 362] and abs(r["cbs"] / 250 - 1) < 2e-3
    for cbs, batches in ((100.0, [91, 128, 181, 256, 362]), (900.0, [181, 256, 362, 512, 724, 1024]),
                         (17.0, [16, 23, 32, 45, 64, 91, 128, 181, 256, 362]),
                         (2000.0, [181, 256, 362, 512, 724, 1024, 1448, 2048])):
        r = read(*curve(cbs))
        yield f"outwards to {cbs:g}", r["batches"] == batches and abs(r["cbs"] / cbs - 1) < 4e-3
    for cbs, name in ((15.0, "below"), (2100.0, "above")):
        yield f"not crossed {name} the range", stopped(lambda: read(*curve(cbs)), "90% is not crossed")

    along, pairs = curve(250.0)
    shares = {91: .5, 128: .95, 181: .85, 256: .92, 362: .8}        # two rises; and above 90% at the smallest of three

    def bumpy(times, sizes):
        if abs(times - 0.125) < 1e-12:
            return pairs(times, sizes)
        batch = 1317 * M.KAPPA / (times ** 2 + 1 / 64)
        level = shares[min(shares, key=lambda b: abs(b - batch))] * (2 - 0.95)
        return np.tile(0.05 * level * (1 - 0.2 * (np.array(sizes) / 0.2 - 1) ** 2), (16, 1))
    r = read(along, bumpy)
    yield "the rise that is used", r["batches"] == [181, 256, 362] and r["between"] == [181, 256]
    shares[181] = .95                           # detail 6: at 90% already at the smallest, and lower beyond it
    r = read(along, bumpy)
    yield "above 90% at the smallest batch is not a crossing", r["between"] == [91, 128] and r["batches"][0] == 91

    for top, ends in ((0.3, ["low"]), (2.0, ["high"])):
        yield f"the {ends[0]} end is noticed", read(*curve(250.0, top=top))["ends"] == ends
        for at, seen in ((181, ends), (256, ends), (362, [])):  # only the two batches around 90% count
            def one_at_the_end(times, sizes):
                here = abs(1317 * M.KAPPA / (times ** 2 + 1 / 64) / at - 1) < 0.01
                return curve(250.0, top=top if here else 1.0)[1](times, sizes) * (1.1 if here and at == 256 else 1)
            r = read(along, one_at_the_end)
            yield f"the {ends[0]} end at batch {at} alone", r["between"] == [181, 256] and r["ends"] == seen
    yield "best progress not positive", stopped(lambda: read(lambda s: -1 - (math.log(s) + 1.6) ** 2, pairs),
                                                "along the center is not positive")
    yield "100% not positive", stopped(lambda: read(*curve(250.0, kept=2.1)), "the 100% value is not positive")
    for size in (0.003, 2.0):
        yield f"best step at an end ({size})", stopped(lambda: read(*curve(250.0, size=size)), "end of the searched range")
    for bad in (math.nan, math.inf, -math.inf):
        for call in (3, 40):                    # detail 13: a single one, on the grid or in the golden section
            calls = []

            def once(s):
                calls.append(s)
                return bad if len(calls) == call else along(s)
            yield f"{bad} once, at call {call} of the search", stopped(lambda: read(once, pairs), "NaN")
        yield f"{bad} in the search", stopped(lambda: read(lambda s: bad if 0.1 < s < 0.13 else along(s), pairs), "NaN")
        for where in (0.125, None):
            def broken(times, sizes):
                out = pairs(times, sizes)
                if (abs(times - 0.125) < 1e-12) == (where is not None):
                    out[3, 2] = bad
                return out
            yield f"{bad} in a pair ({'q' if where else 'batches'})", stopped(lambda: read(along, broken), "NaN")


def made_up_results(d, needed=12):
    """TODO1's answers as they stand in todo2.md, and new values exp(d) times them."""
    old = [71, 345, 657, 1185, 1772, 171, 471, 593, 841, 1405, 243, 552, 734, 1147, 1109]
    return [dict(cbs=o * math.exp(v), needed=needed, need=needed) for o, v in zip(old, d)], old


def rule_judge():
    """The four criteria at values on both sides of every limit, against the text and against the reference's judge."""
    names = [f"c{i}" for i in range(15)]
    x = np.log(made_up_results(np.zeros(15))[1])
    z = (x - x.mean()) / math.log(6.2)          # an error of g z changes by the factor e^g while the CBS grows 6.2 times
    wiggle = np.array([.02, -.02, 0] * 5)
    one_off = (np.arange(15) == np.abs(x - x.mean()).argmin()).astype(float)     # leaves the slope as it is
    cases = {"right": (wiggle, 12, "1111"), "one condition needs 81": (wiggle, 81, "0111"),
             "needs 80": (wiggle, 80, "1111"), "all 7% high": (wiggle + math.log(1.07), 12, "1111"),
             "all 9.5% high": (wiggle + math.log(1.095), 12, "1011"),
             "all 9.5% low": (wiggle - math.log(1.095), 12, "1011"),
             "one 1.24 times": (math.log(1.24) * one_off, 12, "1111"),
             "one 1.26 times": (math.log(1.26) * one_off, 12, "1101"),
             "one 1/1.26 times": (-math.log(1.26) * one_off, 12, "1101"),
             "changes by 1.1": (math.log(1.1) * z + wiggle, 12, "1111"),
             "changes by 1.2": (math.log(1.2) * z + wiggle, 12, "1110"),
             "changes by 1/1.2": (-math.log(1.2) * z - wiggle, 12, "1110")}
    for name, (d, needed, want) in cases.items():
        new, old = made_up_results(d)
        new[6].update(needed=needed, need=needed)
        got, ref = J.judge(new, old, names), REF.judge(new, old)
        ok = "".join("1" if got["criteria"][n]["ok"] else "0" for n in "1234")
        theirs = "".join("1" if ref[k] else "0" for k in ("precision", "average", "each", "growth"))
        c = got["criteria"]
        numbers = zip([c["2"]["mean"], *c["2"]["ci"], c["3"]["smallest"], c["3"]["largest"], c["4"]["change"],
                       *c["4"]["ci"]], [*ref["mean"], *ref["worst"], *ref["growth_error"]])
        yield f"judgement, {name}", (ok == want == theirs and got["passed"] == ref["passed"] == (want == "1111")
                                     and all(abs(a / b - 1) < 1e-9 for a, b in numbers))
    new, old = made_up_results(wiggle)
    new[2] = None
    got = J.judge(new, old, names)
    yield "judgement, one condition without a value", (
        got["passed"] is False is REF.judge(new, old)["passed"] and got["without_value"] == ["c2"])


def test6():
    rows = {}
    for rules in (rule_sets, rule_place, rule_one_set, rule_judge):
        for name, ok in rules():
            rows[f"{rules.__name__}: {name}"] = bool(ok)
    bad = [n for n, ok in rows.items() if not ok]
    return not bad, f"rules on made-up numbers: {len(rows) - len(bad)} of {len(rows)} as written" + (
        f"; not so: {bad}" if bad else ""), dict(rows=rows)


# ------------------------------------------------------------------------------ tests 7 and 8: a whole condition
def test7(net, start, cuts=((0, 0), (5, 0), (11, 0)), seed=15):
    """A condition measured without a break, and the same with the process ending inside the sets after `cuts`: every
    number of every set is the same. Each restart has only the files."""
    def gen_of(number, retry):
        return torch.Generator().manual_seed(O.seed64(seed, number, retry))
    one_set = M.measurer(net, gen_of)
    with tempfile.TemporaryDirectory() as folder:
        whole = RUN.measure_condition(RUN.Store(Path(folder) / "a", "c"), start, one_set)
        store = RUN.Store(Path(folder) / "b", "c")
        for cut in cuts:
            def breaks(plan):
                if (plan["set"], plan["retry"]) > cut:
                    raise KeyboardInterrupt
                return one_set(plan)
            try:
                RUN.measure_condition(store, start, breaks)
                return False, f"the break after set {cut} did not happen", {}
            except KeyboardInterrupt:
                pass
        again = RUN.measure_condition(store, start, one_set)

    def numbers(sets):
        return [RUN.plain({k: v for k, v in s.items() if k not in ("seconds", "center", "center_sha256")}) for s in sets]
    same = numbers(whole) == numbers(again) and M.result(whole) == M.result(again)
    gap = M.result(again)["cbs"] / M.result(whole)["cbs"] - 1
    return same, (f"{len(whole)} sets with {len(cuts)} breaks against no break: "
                  f"{'every number is the same' if same else f'NOT the same, the value differs by {gap:.1e}'}"), dict(
                      sets=len(whole), gap=gap)


def test8():
    """Seed 12, step 5 of the rehearsal, all the way, against the rehearsal's value (detail 5)."""
    p = REHEARSAL.stand_in(12)[5]
    start = M.START_FACTOR * REHEARSAL.muonh_estimate(p)
    with tempfile.TemporaryDirectory() as folder:
        sets = RUN.measure_condition(RUN.Store(Path(folder), "c"), start,
                                     M.measurer(M.Net(p.w, p.x, p.y), REHEARSAL.seeds_of(12, 5)))
    r = M.result(sets)
    ratio = r["cbs"] / REHEARSED
    return 0.95 <= ratio <= 1.05, (f"rehearsal seed 12 step 5: {r['cbs']:.1f}, {ratio:.4f} times the rehearsal's "
                                   f"{REHEARSED} (limits 0.95 to 1.05); {r['sets']} sets"), dict(r, ratio=ratio)


def all_tests():
    """(number, ok, one line, details), in the order of todo2.md."""
    cases = problems()
    net, _, k0 = cases["rehearsal seed 12 step 40"]
    yield 1, *test1(cases)
    yield 2, *test2(net, M.chunk_points(k0))
    yield 3, *test3(net, k0)
    problem = todo1_problem()
    yield 4, *test4(problem)
    yield 5, *test5([net, cases["rehearsal seed 13 step 300"][0], M.Net([problem[0][b] for b in O.BLOCKS], *problem[1:])])
    yield 6, *test6()
    yield 7, *test7(cases["small"][0], 60.0)
    yield 8, *test8()
