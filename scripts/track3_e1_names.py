"""exp03 TODO13 (E1, todo/todo13.md), spec 15-1 sec. 2: the names of E1. The test names (T12_TEST, at most 7
lower-case letters and digits), the codes of beta and of the LR points, the run name, the job name, the ledger's
role and method, and the seed_role of each kind of test. Spec 15-2 uses this file too. Standard library only (a
login node runs it).

    kind      form                         points
    check     chkrec, chkdref              the DeltaAI check (todo13 sec. 13)
    lr1       lr<beta><g1..g5>             the first LR stage: centre x 1/4, 1/2, 1, 2, 4
    lrout     lr<beta>go                   the point outside: x 1/8 or x 8 (told apart by the ledger's cmp_lr_mult)
    lr2       lr<beta>fn, lr<beta>fp       the second LR stage: the first stage's choice x 1/sqrt(2), x sqrt(2)
    kstar     k<beta>                      a run of K*
    sigma     sg<beta>                     a run of sigma (seeds 2 and 3)
    t942      t<b975|b929><n1|c|p1|n2|p2>  942: the moved centre x 1/sqrt(2), 1, sqrt(2), the outside x 1/2, x 2
"""
import math
import re

GROUP = "exp03-step7-e1beta"  # the W&B group (CLAUDE.md sec. 5)
JOB_PREFIX = "exp03-todo13-"
ROLE = "step7_e1beta_{test}"
METHOD = "muonh"
MAX_TEST = 7
MAX_ID = 64

# beta: its code in a test name and the value given as CMP_MU (the text the job passes on)
BETAS = {"b00": "0", "b80": "0.8", "b90": "0.9", "b95": "0.95", "b99": "0.99"}
BETAS_942 = {"b975": "0.975", "b929": "0.929"}
# the LR multipliers of each point (of the centre, or of the first stage's choice for fn and fp)
LR1 = {"g1": 1 / 4, "g2": 1 / 2, "g3": 1.0, "g4": 2.0, "g5": 4.0}
LR_OUT = (1 / 8, 8.0)
LR2 = {"fn": 1 / math.sqrt(2), "fp": math.sqrt(2)}
T942 = {"n1": 1 / math.sqrt(2), "c": 1.0, "p1": math.sqrt(2), "n2": 1 / 2, "p2": 2.0}

_B = "|".join(BETAS)
PATTERNS = {
    "check": re.compile(r"chk(?P<point>rec|dref)"),
    "lr1": re.compile(rf"lr(?P<beta>{_B})(?P<point>g[1-5])"),
    "lrout": re.compile(rf"lr(?P<beta>{_B})(?P<point>go)"),
    "lr2": re.compile(rf"lr(?P<beta>{_B})(?P<point>fn|fp)"),
    "kstar": re.compile(rf"k(?P<beta>{_B})"),
    "sigma": re.compile(rf"sg(?P<beta>{_B})"),
    "t942": re.compile(rf"t(?P<beta>{'|'.join(BETAS_942)})(?P<point>n1|c|p1|n2|p2)"),
}
# spec 15-1 sec. 3 (b): the ledger's seed_role of each kind
SEED_ROLE = {"check": "check", "lr1": "development", "lrout": "development", "lr2": "development",
             "t942": "development", "kstar": "repeat", "sigma": "repeat"}
# spec 15-1 sec. 3, replacement 0: the form of a training run's run_id
RUN_ID_RE = re.compile(r"^exp03-step7-e1beta_(?P<test>[a-z0-9]{1,7})_(?P<method>muonh)_B(?P<batch>[0-9]+)"
                       r"_K(?P<steps>[0-9]+)_s(?P<seed>[0-9]+)_j(?P<job>[0-9]+)$")


def parse(test):
    """(kind, beta code or None, point or None) of an E1 test name, or None if it is not one."""
    if not isinstance(test, str) or len(test) > MAX_TEST:
        return None
    for kind, pat in PATTERNS.items():
        m = pat.fullmatch(test)
        if m:
            d = m.groupdict()
            return kind, d.get("beta"), d.get("point")
    return None


def is_test(test):
    return parse(test) is not None


def seed_role(test):
    p = parse(test)
    if p is None:
        raise ValueError(f"{test!r} is not an E1 test name (spec 15-1 sec. 2)")
    return SEED_ROLE[p[0]]


def beta_text(code):
    """The CMP_MU text of a beta code."""
    if code in BETAS:
        return BETAS[code]
    if code in BETAS_942:
        return BETAS_942[code]
    raise ValueError(f"unknown beta code {code!r}")


def all_tests():
    """Every E1 test name of the table of sec. 2, in its order."""
    out = ["chkrec", "chkdref"]
    for b in BETAS:
        out += [f"lr{b}{g}" for g in LR1] + [f"lr{b}go"] + [f"lr{b}{p}" for p in LR2] + [f"k{b}", f"sg{b}"]
    for b in BETAS_942:
        out += [f"t{b}{p}" for p in T942]
    return out


def job_name(test):
    return f"{JOB_PREFIX}{test}"


def role(test):
    return ROLE.format(test=test)


def method_name(setting):
    """The ledger's method: muonh_dang, or muonh_rec37 for the check run chkrec (the record's setting)."""
    return {"dang": "muonh_dang", "rec": "muonh_rec37"}[setting]


def run_name(test, batch_tokens, steps, seed, job):
    """exp03-step7-e1beta_<test>_muonh_B<batch tokens>_K<steps>_s<seed>_j<jobid>, at most 64 characters."""
    if not is_test(test):
        raise ValueError(f"{test!r} is not an E1 test name (spec 15-1 sec. 2)")
    rid = f"{GROUP}_{test}_{METHOD}_B{batch_tokens}_K{steps}_s{seed}_j{job}"
    if len(rid) > MAX_ID:
        raise ValueError(f"run name {rid} has {len(rid)} characters, at most {MAX_ID}")
    return rid
