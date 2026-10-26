"""exp03 TODO3: the next K of each batch, by the rules fixed before the runs (spec 10-3 sec. 5, todo/todo3.md).

    python scripts/track3_sweep_plan.py --ledger-dir $PROJECT/ledger/runs --data-dir $PROJECT/data/track3/fineweb10B \
        [--queue <file: squeue -h -o "%i %j %T %M %l">] --out <json>

Input (sec. 5.1): the valid TODO3 ledgers (scripts/track3_sweep_ledger.py; invalid ones are left out). For each batch
and K the latest job counts (a retry replaces the run it retries). A run is a point (K, final_val_loss_full) when its
status is complete, its <job dir>/sweep_check.json says pass, its loss is finite and within 5e-6 of the log's
final_val_loss (5 digits; otherwise a stop condition, sec. 5.1); 1x also has the 4 existing points
at K = 3250 (sec. 1), which are not counted as new runs. A batch with a run that is not a point, or with a TODO3 job
in --queue (job name exp03-todo3-B<batch tokens>), waits. Every valid ledger must have the same SHA-256 of the two
codes, of the manifest and of pip freeze; if not, nothing is planned (exit 1).
K_max(b) (sec. 5.2): from the headers of the train shards of --data-dir (name order), sum of floor((n - 2) / B) over the
shards with n >= B + 2, cut down to a multiple of 25. The same headers are walked by #36's rule (lines 40-51, as
track3_sweep_common.shard_plan, which is not imported: it needs torch): the sum must fit and the sum + 1 must not.
The states of sec. 5.4 and 5.6 in the output:
    next            a next K is given (the plan's "submit" list)       wait            待ち
    identified      終わり（同定）                                     unfittable      当てはめ不能
    unidentified    未同定                                             censored_above  打ち切り（K*＞K_max）
    censored_below  打ち切り（K*＜最小のK）
    not_added       8x or 1/8x: not added (sec. 5.6)                   not_decided     8x or 1/8x: まだ判定しない
    cannot_plan     the rules give no K (the 25-step move leaves 25..K_max, or the half of the smallest K is not
                    below it); not in the spec, so nothing is submitted for that batch and the chat decides
Writes --out (JSON: the constants, beta_1, each batch's state, points, rule, beta, K_ref, L_ref, L_aim, K_max, next K
and its CAP_H, and the submit list) and prints one line per batch. numpy only (no torch).

--todo todo8 (exp03 TODO8, spec 10-5 sec. 8): the same rules on the valid TODO8 ledgers, with these differences. No
existing point (TODO3's 1x points are not added); the batches are those of scripts/track3_tuned_hparams.py and the
first K of each is its dang_steps (813 is not rounded to 25); beta_1 is the constant -0.151338259857905 (TODO3's), so
no 1x K = 3,000 run is made and no batch waits for one; 8x and 1/8x are never added (sec. 5.6 is not used); the job
names in --queue are exp03-todo8-B<batch tokens>; the premises add the SHA-256 of the table, and a run whose
hparams_match is not true stops the plan (exit 1). CAP_H is that of track3_sweep_ledger.py cap_hours8. The output adds
the reproduction check of each batch whose first run (K = dang_steps) is complete: its final val loss (every digit),
Dang et al.'s, the difference, |difference| / sqrt(2) and pass if that is below 0.004 (todo8.md). It is shown only:
the next K does not use it.
"""
import argparse
import json
import math
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_sweep_ledger as SL  # noqa: E402

# Sec. 5.2 (decided)
TARGET, SIGMA, MARGIN, MARGIN2, Z = 3.28, 0.0013, 0.005, 0.010, 1.96
KSTAR_1X = 3225
K_FIRST_1X = 3000
BETA_README = -0.14625  # README: 0.0045 per 100 steps x 3,250
BETA1_RANGE = (0.5, 2)  # |beta_1| / |beta_README|
BETA_B_RANGE = (Fraction(1, 3), 3)  # |beta_b| / |beta_1|
MAX_NEW = 4
STEP = 25
BASE = SL.ORIG_B
MAIN = tuple(int(BASE * m) for m in (Fraction(1, 4), Fraction(1, 2), 1, 2, 4))
EXTRA_8, EXTRA_1_8 = 8 * BASE, BASE // 8
# Sec. 5.6: (the batch added, the two batches it depends on, the ratio K*(second) / K*(first) that adds it)
EXTRAS = ((EXTRA_8, (2 * BASE, 4 * BASE), lambda r: r <= 0.6, "K*(4)/K*(2) <= 0.6"),
          (EXTRA_1_8, (BASE // 2, BASE // 4), lambda r: r < 1.6, "K*(1/4)/K*(1/2) < 1.6"))
# Sec. 1: the 4 existing 1x points at K = 3250 (name, run_id, job, final val loss, commit)
EXISTING_1X = (
    ("TODO1 r1（元の#36）", "exp03-baseline-todo1_muon36_r1_j49795101", "49795101", 3.27927,
     "a5afa3141f61c333fe9dafd81b18f2d6b128c96b"),
    ("TODO1 r2（元の#36）", "exp03-baseline-todo1_muon36_r2_j49796706", "49796706", 3.27869,
     "a5afa3141f61c333fe9dafd81b18f2d6b128c96b"),
    ("TODO1 r3（元の#36）", "exp03-baseline-todo1_muon36_r3_j49796709", "49796709", 3.27898,
     "a5afa3141f61c333fe9dafd81b18f2d6b128c96b"),
    ("B_full（新しいコード）", "exp03-step4-todo2_muon36_full_prod_B524288_K3250_j49826830", "49826830",
     3.2804603576660156, "8f0e6e6b9ef589942242b71f5e98dc151167f8bf"),
)
EXISTING_K = SL.ORIG_K
PREMISES = ("code_sha256", "common_sha256", "manifest_sha256", "pip_freeze_sha256")
MAGIC, VERSION, HEADER_BYTES = 20240520, 1, 256 * 4  # #36 lines 29-30, as track3_sweep_common
TRAIN_PATTERN = "fineweb_train_*.bin"  # #36 line 317
QUEUE_NAME = re.compile(r"exp03-todo3-B(?P<batch>[0-9]+)")
LOG_MATCH = 5e-6  # sec. 5.1: final_val_loss_full against the log's 5 digits
# Spec 10-5 sec. 8 (decisions E2, G2 and 12:59): TODO8
BETA1_TODO8 = -0.151338259857905  # TODO3's beta_1 (results/todo3_plans/*.json beta1.value)
QUEUE_NAME8 = re.compile(r"exp03-todo8-B(?P<batch>[0-9]+)")
PREMISES8 = PREMISES + ("table_sha256",)
REPRO_LIMIT = 0.004  # todo8.md: |ours - Dang et al.'s| / sqrt(1/1 + 1/1) < 0.004, the Track 3 comparison of TODO1
FINAL = ("identified", "unfittable", "unidentified", "censored_above", "censored_below")


class PlanError(Exception):
    pass


def b_text(batch):
    return str(Fraction(batch, BASE))


def round25(x):
    """The nearest multiple of 25 (the smaller one exactly halfway), at least 25."""
    q = Fraction(x) / STEP
    f = math.floor(q)
    return max(STEP, STEP * (f + (1 if q - f > Fraction(1, 2) else 0)))


def k_first(batch):
    """K1(b) = round25(3,225 / b); 1x starts at 3,000 instead (sec. 5.2)."""
    return K_FIRST_1X if batch == BASE else round25(Fraction(KSTAR_1X * BASE, batch))


# ----------------------------------------------------------------------------- K_max (sec. 5.2)

def shard_tokens(data_dir):
    """The token counts of the train shards, in name order, from their headers."""
    files = sorted(Path(data_dir).glob(TRAIN_PATTERN))
    if not files:
        raise PlanError(f"no {TRAIN_PATTERN} in {data_dir}")
    out = []
    for p in files:
        with open(p, "rb") as f:
            head = f.read(HEADER_BYTES)
        if len(head) < HEADER_BYTES:
            raise PlanError(f"{p} has {len(head)} header bytes, {HEADER_BYTES} expected")
        magic, version, tokens = struct.unpack("<3i", head[:12])
        if (magic, version) != (MAGIC, VERSION):
            raise PlanError(f"{p}: magic {magic}, version {version} ({MAGIC}, {VERSION} expected)")
        out.append(tokens)
    return out


def capacity(sizes, batch):
    return sum((n - 2) // batch for n in sizes if n >= batch + 2)


def fits(sizes, batch, steps):
    """Whether #36's loader gives `steps` batches from these shards (the rule of shard_plan, step by step)."""
    it = iter(sizes)
    n, pos = next(it), 0
    for _ in range(steps):
        if pos + batch + 1 >= n:
            n, pos = next(it, None), 0
            if n is None:
                return False
            if n < batch + 1:
                raise PlanError(f"a shard has {n} tokens, fewer than one batch of {batch} + 1 (#36 fails on it)")
        pos += batch
    return True


def k_max(sizes, batch):
    """(K_max(b), the sum before it is cut to a multiple of 25)."""
    total = capacity(sizes, batch)
    if not fits(sizes, batch, total) or fits(sizes, batch, total + 1):
        raise PlanError(f"B {batch}: the sum {total} of floor((n - 2) / B) is not the number of batches the shards "
                        "give by #36's rule")
    return total - total % STEP, total


# ----------------------------------------------------------------------------- the fit L = alpha + beta ln K

class Fit:
    """Least squares of L on x = ln K."""

    def __init__(self, ks, ls):
        x, y = np.log(np.asarray(ks, dtype=float)), np.asarray(ls, dtype=float)
        self.n, self.xbar, self.ybar = len(x), float(x.mean()), float(y.mean())
        self.sxx = float(((x - self.xbar) ** 2).sum())
        if self.sxx == 0:
            raise PlanError("one K only: the line cannot be fitted")
        self.beta = float(((x - self.xbar) * (y - self.ybar)).sum() / self.sxx)
        self.alpha = self.ybar - self.beta * self.xbar
        self.x, self.y = x, y

    def at(self, k):
        return self.alpha + self.beta * math.log(k)

    def kstar(self, target=TARGET):
        """exp((target - alpha) / beta), None if beta >= 0."""
        return math.exp((target - self.alpha) / self.beta) if self.beta < 0 else None

    def fieller(self, target=TARGET, sigma=SIGMA, z=Z):
        """{x: (alpha + beta x - target)^2 <= z^2 sigma^2 (1/n + (x - xbar)^2 / Sxx)} as (K low, K high), None if it
        is not bounded (beta^2 Sxx <= z^2 sigma^2). In u = x - xbar: (beta^2 - q / Sxx) u^2 + 2 d beta u + d^2 - q / n
        <= 0, d = ybar - target, q = z^2 sigma^2; its discriminant is positive whenever it is bounded."""
        q = (z * sigma) ** 2
        if not self.beta ** 2 * self.sxx > q:
            return None
        a = self.beta ** 2 - q / self.sxx
        d = self.ybar - target
        bq, c = 2 * d * self.beta, d * d - q / self.n
        root = math.sqrt(bq * bq - 4 * a * c)
        u1, u2 = (-bq - root) / (2 * a), (-bq + root) / (2 * a)
        return math.exp(self.xbar + u1), math.exp(self.xbar + u2)

    def se_ln_kstar(self, target=TARGET, sigma=SIGMA):
        k = self.kstar(target)
        if k is None:
            return None
        return sigma / abs(self.beta) * math.sqrt(1 / self.n + (math.log(k) - self.xbar) ** 2 / self.sxx)


def ols(points):
    return Fit([p["K"] for p in points], [p["L"] for p in points])


# ----------------------------------------------------------------------------- the inputs (sec. 5.1)

def existing_points():
    return [dict(K=EXISTING_K, L=L, run_id=rid, name=name, job=job, commit=commit, new=False)
            for name, rid, job, L, commit in EXISTING_1X]


def check_verdict(rec):
    path = Path(rec["work_dir"]).parent / "sweep_check.json"
    try:
        return json.loads(path.read_text()).get("verdict")
    except (OSError, ValueError):
        return None


def check_premises(recs, premises, todo):
    differ = {k: sorted({str(r.get(k)) for r in recs}) for k in premises}
    differ = {k: v for k, v in differ.items() if len(v) > 1}
    if differ:
        raise PlanError(f"the valid {todo} ledgers differ in " + "; ".join(f"{k}: {', '.join(v)}" for k, v in
                                                                           differ.items()))


def latest_runs(recs):
    """{(batch, K): the latest valid ledger}: a retry replaces the run it retries."""
    by_bk = {}
    for r in recs:
        by_bk.setdefault((r["batch_tokens"], r["train_steps"]), []).append(r)
    return {bk: max(rs, key=lambda x: int(x["job_id"])) for bk, rs in sorted(by_bk.items())}


def wait_reason(r, submit):
    """None if the run is a point (sec. 5.1), else why its batch waits; submit is the script that retries it."""
    status, rid, job = r["status"], r["run_id"], r["job_id"]
    verdict = check_verdict(r) if status == "complete" else None
    L = r.get("final_val_loss_full")
    if status == "running":
        return f"{rid} is running"
    if status in ("failed", "stopped_cap"):
        return (f"{rid} has status {status} ({r.get('status_note')}); if it did not run to its end (time limit, "
                f"node failure), retry it with {submit} retry {job}, never because of its values")
    if status != "complete":
        return (f"{rid} has status {status} ({r.get('status_note')}): a stop condition (protocol 13.3); isolate "
                "the cause in the chat")
    if verdict != "pass":
        return (f"{rid}: sweep_check.json says {verdict or 'nothing (missing)'}: a stop condition (protocol 13.3); "
                "isolate the cause in the chat")
    if not isinstance(L, (int, float)) or not math.isfinite(L):
        return f"{rid}: final_val_loss_full is {L!r}, not a finite number: a stop condition (protocol 13.3)"
    if not isinstance(r.get("final_val_loss"), (int, float)) or abs(L - r["final_val_loss"]) > LOG_MATCH:
        return (f"{rid}: final_val_loss_full {L!r} and the log's final_val_loss {r.get('final_val_loss')!r} differ "
                f"by more than {LOG_MATCH}: a stop condition (protocol 13.3, an implementation inconsistency); "
                "isolate the cause in the chat")
    return None


def sort_points(points):
    for ps in points.values():
        ps.sort(key=lambda p: (p["K"], p["run_id"]))


def load(ledger_dir):
    """(points by batch tokens, the reasons to wait by batch tokens, the valid ledgers). PlanError if a premise of sec.
    5.1 fails."""
    recs = SL.valid3(ledger_dir)
    check_premises(recs, PREMISES, "TODO3")
    points, waits = {BASE: existing_points()}, {}
    for (batch, steps), r in latest_runs(recs).items():
        why = wait_reason(r, "todo3_submit.sh")
        if why is None:
            points.setdefault(batch, []).append(dict(K=steps, L=float(r["final_val_loss_full"]), run_id=r["run_id"],
                                                     name="", job=r["job_id"], commit=r.get("protocol_revision"),
                                                     new=True))
        else:
            waits.setdefault(batch, []).append(why)
    sort_points(points)
    return points, waits, recs


def queued(path, name=QUEUE_NAME):
    """The batch tokens of the TODO3 (or, with QUEUE_NAME8, TODO8) jobs in the queue (the second column of each line
    is the job name)."""
    out = set()
    if path is None:
        return out
    for line in Path(path).read_text().splitlines():
        f = line.split()
        m = name.fullmatch(f[1]) if len(f) >= 2 else None
        if m:
            out.add(int(m["batch"]))
    return out


# ----------------------------------------------------------------------------- the rules (sec. 5.3, 5.4)

def beta_one(points_1x):
    """beta_1 (sec. 5.3) as dict(value, raw, reason), or None until the 1x K = 3,000 run is a point."""
    if not any(p["new"] and p["K"] == K_FIRST_1X for p in points_1x):
        return None
    raw = ols(points_1x).beta
    lo, hi = BETA1_RANGE
    if raw >= 0:
        return dict(value=BETA_README, raw=raw, reason=f"beta_1 {raw} >= 0: beta_README")
    if not lo <= raw / BETA_README <= hi:
        return dict(value=BETA_README, raw=raw,
                    reason=f"|beta_1| {abs(raw)} is outside {lo}-{hi} x |beta_README| {abs(BETA_README)}: beta_README")
    return dict(value=raw, raw=raw, reason="beta_1 (least squares of the 1x points)")


def beta_rule(points, beta1):
    """(beta, reason): beta_1 for the second run (one point); else beta_b of the batch's points unless it is >= 0 or
    |beta_b| is outside 1/3-3 x |beta_1|."""
    if len(points) == 1:
        return beta1["value"], "one point (second run): beta_1"
    bb = ols(points).beta
    lo, hi = BETA_B_RANGE
    if bb >= 0:
        return beta1["value"], f"beta_b {bb} >= 0: beta_1"
    if not lo <= Fraction(bb) / Fraction(beta1["value"]) <= hi:
        return beta1["value"], f"|beta_b| {abs(bb)} is outside 1/3-3 x |beta_1| {abs(beta1['value'])}: beta_1"
    return bb, "beta_b (least squares of the batch's points)"


def next_k(k_ref, l_ref, l_aim, beta, kmax, existing):
    """(K, the formula's value, a note): K_ref exp((L_ref - L_aim) / |beta|), cut to K_ref/2..2 K_ref and to K_max,
    round25, then moved by 25 towards L_aim until it is 25 steps or more from every K of the batch. K is None if that
    leaves 25..K_max."""
    raw = k_ref * math.exp((l_ref - l_aim) / abs(beta))
    k = min(max(raw, k_ref / 2), 2 * k_ref)
    k = round25(min(k, kmax))
    move = STEP if l_ref > l_aim else -STEP  # a lower loss is aimed at with more steps
    while any(abs(k - e) < STEP for e in existing):
        k += move
    if not STEP <= k <= kmax:
        return None, raw, f"the move away from the existing K reaches {k}, outside {STEP}..{kmax}"
    return k, raw, None


def decide(batch, points, kmax, beta1):
    """Sec. 5.4 for one batch; points are its points (1x: the 4 existing ones included)."""
    n_new = sum(p["new"] for p in points)
    out = dict(rule=None, next_k=None, beta=None, beta_reason=None, k_ref=None, l_ref=None, l_aim=None, fit=None)
    if not points:
        return dict(out, state="next", next_k=k_first(batch), rule="1: no point yet: K1(b)")
    ks = sorted({p["K"] for p in points})
    upper = [p for p in points if p["L"] > TARGET]
    lower = [p for p in points if p["L"] <= TARGET]
    if len(ks) == 1:
        if batch == BASE and n_new == 0:
            return dict(out, state="next", next_k=K_FIRST_1X,
                        rule="one K (the 4 existing 1x points at 3,250) cannot be fitted: 1x first run K = 3,000")
        mean = sum(p["L"] for p in points) / len(points)
        side = [dict(points[0], L=mean)]  # one K on both sides: the mean is the one point that sets the side
        return one_side(out, batch, side, ks, n_new, kmax, beta1, mean > TARGET)
    if upper and lower:
        return both_sides(out, batch, points, upper, lower, ks, n_new, kmax, beta1)
    return one_side(out, batch, points, ks, n_new, kmax, beta1, bool(upper))


def aim(out, points, ref, l_aim, ks, kmax, beta1, rule):
    if beta1 is None:
        return dict(out, state="wait", rule=rule, k_ref=ref["K"], l_ref=ref["L"], l_aim=l_aim,
                    reason="beta_1 is not known until the 1x K = 3,000 run is complete (sec. 5.3)")
    beta, why = beta_rule(points, beta1)
    k, raw, note = next_k(ref["K"], ref["L"], l_aim, beta, kmax, ks)
    out = dict(out, rule=rule, beta=beta, beta_reason=why, k_ref=ref["K"], l_ref=ref["L"], l_aim=l_aim, k_formula=raw)
    if k is None:
        return dict(out, state="cannot_plan", reason=note)
    return dict(out, state="next", next_k=k)


def one_side(out, batch, points, ks, n_new, kmax, beta1, above):
    if above and kmax in ks:  # K_max has run and is still above T: not reached, whatever the number of runs
        return dict(out, state="censored_above", rule=f"3: above {TARGET} only with a run at K_max: K* > K_max {kmax}")
    if n_new < MAX_NEW:
        ref = min(points, key=lambda p: (abs(p["L"] - TARGET), p["K"]))
        l_aim = TARGET - MARGIN if above else TARGET + MARGIN
        return aim(out, points, ref, l_aim, ks, kmax, beta1,
                   f"3: {'above' if above else 'at or below'} {TARGET} only, {n_new} new runs: towards {l_aim:.3f}")
    if above:
        if n_new == MAX_NEW and kmax not in ks:
            return dict(out, state="next", next_k=kmax, rule=f"3: {MAX_NEW} new runs above {TARGET} only: K_max")
        return dict(out, state="censored_above", rule=f"3: above {TARGET} only after K_max: K* > K_max {kmax}")
    if n_new == MAX_NEW:
        half = round25(Fraction(ks[0], 2))
        if half >= ks[0]:
            return dict(out, state="cannot_plan", rule=f"3: {MAX_NEW} new runs at or below {TARGET} only",
                        reason=f"round25 of half the smallest K {ks[0]} is {half}, not below it")
        return dict(out, state="next", next_k=half,
                    rule=f"3: {MAX_NEW} new runs at or below {TARGET} only: half the smallest K")
    return dict(out, state="censored_below", rule=f"3: at or below {TARGET} only after the half: K* < {ks[0]}")


def both_sides(out, batch, points, upper, lower, ks, n_new, kmax, beta1):
    fit = ols(points)
    interval = fit.fieller()
    out = dict(out, fit=dict(n=fit.n, alpha=fit.alpha, beta=fit.beta, kstar=fit.kstar(),
                             kstar_low=interval[0] if interval else None,
                             kstar_high=interval[1] if interval else None))
    if fit.beta >= 0:
        return dict(out, state="unfittable", rule=f"2: both sides, beta {fit.beta} >= 0")
    if interval is not None:
        return dict(out, state="identified", rule="2: both sides, the Fieller interval is bounded")
    if n_new >= MAX_NEW:
        return dict(out, state="unidentified", rule=f"2: both sides, not bounded after {n_new} new runs")
    up, lo = max(upper, key=lambda p: p["L"]), min(lower, key=lambda p: p["L"])
    ref, l_aim = (up, TARGET + MARGIN2) if abs(up["L"] - TARGET) < abs(lo["L"] - TARGET) else (lo, TARGET - MARGIN2)
    return aim(out, points, ref, l_aim, ks, kmax, beta1,
               f"2: both sides, not bounded, {n_new} new runs: one more beyond the outer point nearer {TARGET}")


def extra_state(states, fits, deps, test, text):
    """Sec. 5.6: 'add', 'not_added' or 'not_decided', and the reason."""
    s = [states.get(b) for b in deps]
    if all(x == "identified" for x in s):
        r = fits[deps[1]]["kstar"] / fits[deps[0]]["kstar"]
        if test(r):
            return "add", f"{text}: {r}"
        return "not_added", f"the ratio {r} does not satisfy {text}"
    names = ", ".join(f"{b_text(b)}x {x or 'no state'}" for b, x in zip(deps, s))
    if all(x in FINAL for x in s):
        return "not_added", f"not both identified ({names})"
    return "not_decided", f"not both final yet ({names})"


def evaluate(ledger_dir, data_dir, queue=None):
    """The plan as a dict; PlanError if a premise fails."""
    points, waits, recs = load(ledger_dir)
    in_queue = queued(queue)
    sizes = shard_tokens(data_dir)
    beta1 = beta_one(points[BASE])
    batches, states, fits = [], {}, {}

    def one(batch):
        kmax, total = k_max(sizes, batch)
        ps = points.get(batch, [])
        base = dict(b=b_text(batch), batch_tokens=batch, n_points=len(ps), n_new_runs=sum(p["new"] for p in ps),
                    k_max=kmax, k_max_sum=total, points=[dict(K=p["K"], L=p["L"], run_id=p["run_id"]) for p in ps])
        if batch in in_queue:
            row = dict(base, state="wait", reason=f"a job exp03-todo3-B{batch} is in the queue", next_k=None)
        elif batch in waits:
            row = dict(base, state="wait", reason="; ".join(waits[batch]), next_k=None)
        else:
            row = dict(base, **decide(batch, ps, kmax, beta1))
        if row.get("next_k") is not None:
            row["cap_h"] = SL.cap_hours(batch, row["next_k"])
        states[batch] = row["state"]
        if row.get("fit"):
            fits[batch] = row["fit"]
        batches.append(row)

    for batch in MAIN:
        one(batch)
    extras = []
    for batch, deps, test, text in EXTRAS:
        decision, why = extra_state(states, fits, deps, test, text)
        extras.append(dict(b=b_text(batch), batch_tokens=batch, decision=decision, reason=why))
        if decision == "add":
            one(batch)
        else:
            n = len(points.get(batch, []))
            if n:
                why += f"; {n} runs of this batch exist and are not planned"
            batches.append(dict(b=b_text(batch), batch_tokens=batch, state=decision, reason=why, next_k=None,
                                n_points=n, points=[]))
    planned = set(MAIN) | {b for b, *_ in EXTRAS}
    notes = [f"ledgers of B {b} (b = {b_text(b)}), which is not a batch of the sweep, are not used"
             for b in sorted(set(points) - planned)]
    submit = [dict(b=r["b"], batch_tokens=r["batch_tokens"], train_steps=r["next_k"], cap_h=r["cap_h"])
              for r in batches if r["state"] == "next"]
    return dict(
        ledger_dir=str(ledger_dir), data_dir=str(data_dir), queue=str(queue) if queue else None,
        n_valid_ledgers=len(recs), invalid_jobs_ignored=SL.invalid_jobs3(ledger_dir), shards=len(sizes),
        constants=dict(target=TARGET, sigma=SIGMA, m=MARGIN, m2=MARGIN2, z=Z, kstar_1x=KSTAR_1X,
                       k_first_1x=K_FIRST_1X, beta_readme=BETA_README, max_new_runs=MAX_NEW),
        beta1=beta1, batches=batches, extras=extras, submit=submit, notes=notes, generated_at=SL.now_text())


# ----------------------------------------------------------------------------- TODO8 (spec 10-5 sec. 8)

def tuned_table():
    """scripts/track3_tuned_hparams.py's table, imported only for TODO8 (the TODO3 plan does not need the file)."""
    return SL.tuned().TABLE


def beta_one8():
    return dict(value=BETA1_TODO8, raw=BETA1_TODO8, reason="TODO3's beta_1, a constant (spec 10-5 sec. 8)")


def load8(ledger_dir):
    """As load, for TODO8: no existing point, the premises with the table's SHA-256, and every run's hparams_match
    must be true (a complete run's must be true; any run's may not be false)."""
    recs = SL.valid8(ledger_dir)
    check_premises(recs, PREMISES8, "TODO8")
    bad = [r["run_id"] for r in recs
           if r.get("hparams_match") is False or (r["status"] == "complete" and r.get("hparams_match") is not True)]
    if bad:
        raise PlanError(f"hparams_match is not true in {', '.join(bad)}: the settings the run used differ from "
                        f"{SL.TABLE} or were not recorded, a stop condition (protocol 13.3); isolate the cause in "
                        "the chat")
    points, waits = {}, {}
    for (batch, steps), r in latest_runs(recs).items():
        why = wait_reason(r, "todo8_submit.sh")
        if why is None:
            points.setdefault(batch, []).append(dict(K=steps, L=float(r["final_val_loss_full"]), run_id=r["run_id"],
                                                     name="", job=r["job_id"], commit=r.get("protocol_revision"),
                                                     new=True))
        else:
            waits.setdefault(batch, []).append(why)
    sort_points(points)
    return points, waits, recs


def repro_check(ours, dang):
    """todo8.md, the reproduction check: (difference, |difference| / sqrt(2), passed)."""
    diff = ours - dang
    stat = abs(diff) / math.sqrt(2)
    return diff, stat, stat < REPRO_LIMIT


def repro_rows(recs):
    """One row per batch whose latest valid run at K = dang_steps is complete with a finite final val loss."""
    runs = latest_runs(recs)
    out = []
    for batch, row in sorted(tuned_table().items()):
        r = runs.get((batch, row.dang_steps))
        L = r.get("final_val_loss_full") if r else None
        if r is None or r["status"] != "complete" or not isinstance(L, (int, float)) or not math.isfinite(L):
            continue
        diff, stat, passed = repro_check(L, row.dang_val_loss)
        out.append(dict(b=b_text(batch), batch_tokens=batch, train_steps=row.dang_steps, run_id=r["run_id"],
                        final_val_loss=L, dang_val_loss=row.dang_val_loss, diff=diff, abs_diff_over_sqrt2=stat,
                        verdict="pass" if passed else "fail"))
    return out


def decide8(batch, points, kmax):
    """Sec. 5.4 for one TODO8 batch: the first K is dang_steps, then the TODO3 rules with the constant beta_1."""
    if not points:
        return dict(rule="1: no point yet: Dang et al.'s length dang_steps", next_k=tuned_table()[batch].dang_steps,
                    beta=None, beta_reason=None, k_ref=None, l_ref=None, l_aim=None, fit=None, state="next")
    return decide(batch, points, kmax, beta_one8())


def evaluate8(ledger_dir, data_dir, queue=None):
    """The TODO8 plan as a dict; PlanError if a premise fails."""
    points, waits, recs = load8(ledger_dir)
    in_queue = queued(queue, QUEUE_NAME8)
    sizes = shard_tokens(data_dir)
    table = tuned_table()
    batches = []
    for batch in sorted(table):
        kmax, total = k_max(sizes, batch)
        ps = points.get(batch, [])
        base = dict(b=b_text(batch), batch_tokens=batch, n_points=len(ps), n_new_runs=sum(p["new"] for p in ps),
                    k_max=kmax, k_max_sum=total, dang_steps=table[batch].dang_steps,
                    points=[dict(K=p["K"], L=p["L"], run_id=p["run_id"]) for p in ps])
        if batch in in_queue:
            row = dict(base, state="wait", reason=f"a job exp03-todo8-B{batch} is in the queue", next_k=None)
        elif batch in waits:
            row = dict(base, state="wait", reason="; ".join(waits[batch]), next_k=None)
        else:
            row = dict(base, **decide8(batch, ps, kmax))
        if row.get("next_k") is not None:
            row["cap_h"] = SL.cap_hours8(batch, row["next_k"])
        batches.append(row)
    notes = [f"ledgers of B {b} (b = {b_text(b)}), which is not a batch of the TODO8 table, are not used"
             for b in sorted(set(points) | set(waits)) if b not in table]
    submit = [dict(b=r["b"], batch_tokens=r["batch_tokens"], train_steps=r["next_k"], cap_h=r["cap_h"])
              for r in batches if r["state"] == "next"]
    return dict(
        todo="todo8", ledger_dir=str(ledger_dir), data_dir=str(data_dir), queue=str(queue) if queue else None,
        n_valid_ledgers=len(recs), invalid_jobs_ignored=SL.invalid_jobs8(ledger_dir), shards=len(sizes),
        constants=dict(target=TARGET, sigma=SIGMA, m=MARGIN, m2=MARGIN2, z=Z, beta1=BETA1_TODO8, max_new_runs=MAX_NEW,
                       repro_limit=REPRO_LIMIT),
        beta1=beta_one8(), batches=batches, extras=[], submit=submit, repro=repro_rows(recs), notes=notes,
        generated_at=SL.now_text())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--todo", choices=("todo3", "todo8"), default="todo3")
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--queue")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        plan = (evaluate if args.todo == "todo3" else evaluate8)(args.ledger_dir, args.data_dir, args.queue)
    except (PlanError, SL.LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}; nothing is planned", file=sys.stderr)
        return 1
    with open(args.out, "w") as f:
        f.write(json.dumps(plan, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    b1 = plan["beta1"]
    print("beta_1: " + ("not known yet (1x K = 3,000)" if b1 is None else f"{b1['value']} ({b1['reason']})"))
    for r in plan.get("repro", []):
        print(f"reproduction {r['b']}x K {r['train_steps']}: ours {r['final_val_loss']!r}, Dang et al. "
              f"{r['dang_val_loss']}, difference {r['diff']:+.6f}, |difference| / sqrt(2) "
              f"{r['abs_diff_over_sqrt2']:.6f} ({'<' if r['verdict'] == 'pass' else '>='} {REPRO_LIMIT}): "
              f"{r['verdict']}")
    for r in plan["batches"]:
        detail = f"next K {r['next_k']} (CAP_H {r['cap_h']} h)" if r.get("next_k") is not None else r["state"]
        beta = f", beta {r['beta']} ({r['beta_reason']})" if r.get("beta") is not None else ""
        print(f"{r['b']}x B {r['batch_tokens']}: {r['state']}: {detail}{beta}, K_max {r.get('k_max')}; "
              f"{r.get('reason') or r.get('rule')}")
    for note in plan["notes"]:
        print(f"NOTE: {note}")
    print(f"plan: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
