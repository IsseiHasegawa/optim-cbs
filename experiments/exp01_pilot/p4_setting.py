"""The evaluation setting of every P4 job after stage 1 (spec 4-1 sec. 3 and 6a Q2; README "P4: setup", step 1, P4-C2):
the setting chosen by `p4_check.py --stage 1` (results/p4_eval.json), completed by the user's decisions in
experiments/exp01_pilot/p4_user_decisions.tsv where stage 1 leaves them to the user: no passing setting
(chosen_setting) and a chosen size >= 2048 (compile). Standard library only, so that the job scripts and p4_submit.sh
can call it, and p4_check.py imports it: one definition for all of them.

The decisions file (committed; 6a Q2): a header line 'key<TAB>value<TAB>decided_at<TAB>note', then one row per decision.
Keys and values: compile on|off; accept_v1 yes|no; accept_v2 yes|no; chosen_setting '<size> <precision>' (a setting of
step 1, e.g. '1024 fp32'); budget_over_16 proceed|stop (the upper-end runs above the 16 SU limit of P4, P-4: submitted
or not); upper_run_<run_id> fails_b|rerun (a failed upper-end run counts as a failure of its B, or waits for its
<tag>_rerun). No file means no decision.

python experiments/exp01_pilot/p4_setting.py [--eval-json PATH] [--decisions PATH] prints '<size> <precision>
<compile>' (exit 0), or names what is missing (exit 1).
"""
import argparse
import json
import re
import sys
from pathlib import Path

# README "P4: setup", step 1: the settings in the order of production cost; the last is the reference itself.
SETTINGS = (("256", "bf16"), ("256", "fp32"), ("1024", "bf16"), ("1024", "fp32"), ("2048", "bf16"), ("2048", "fp32"),
            ("all", "bf16"), ("all", "fp32"))
DECISION_COLUMNS = ("key", "value", "decided_at", "note")
VALUES = {"compile": ("on", "off"), "accept_v1": ("yes", "no"), "accept_v2": ("yes", "no"),
          "budget_over_16": ("proceed", "stop"),
          "chosen_setting": tuple(f"{size} {precision}" for size, precision in SETTINGS)}
UPPER_RUN = re.compile(r"upper_run_\S+")
UPPER_VALUES = ("fails_b", "rerun")
EVAL_JSON = Path("experiments/exp01_pilot/results/p4_eval.json")
DECISIONS = Path("experiments/exp01_pilot/p4_user_decisions.tsv")


class DecisionError(ValueError):
    """The decisions file or p4_eval.json cannot be used."""


def read_decisions(path):
    """{key: dict(value, decided_at, note)}, or None if the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if not lines or tuple(lines[0].split("\t")) != DECISION_COLUMNS:
        raise DecisionError(f"{path}: the first line must be the header {chr(9).join(DECISION_COLUMNS)!r}")
    out = {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != 4 or cells[0] in out:
            raise DecisionError(f"{path}: bad or repeated row {line!r}")
        key, value = cells[:2]
        allowed = UPPER_VALUES if UPPER_RUN.fullmatch(key) else VALUES.get(key)
        if allowed is None or value not in allowed:
            raise DecisionError(f"{path}: {key!r} = {value!r} is not a known key and value")
        out[key] = dict(value=value, decided_at=cells[2], note=cells[3])
    return out


def decision(decisions, key):
    return (decisions or {}).get(key, {}).get("value")


def needs_compile(size):
    """README step 1: compile stays off below 2048; for 2048 or all the user decides (P4-C2)."""
    return size in ("2048", "all")


def effective_setting(chosen, decisions):
    """((size, precision, compile), []) for the jobs after stage 1, or (None, [missing decision keys]). chosen is the
    stage-1 setting (size, precision), or None if no setting passed."""
    if chosen is None:
        value = decision(decisions, "chosen_setting")
        if value is None:
            return None, ["chosen_setting"]
        chosen = tuple(value.split())
    size, precision = chosen
    if not needs_compile(size):
        return (size, precision, "off"), []
    value = decision(decisions, "compile")
    return ((size, precision, value), []) if value else (None, ["compile"])


def chosen_of(eval_json):
    """The stage-1 setting recorded in p4_eval.json, (size, precision) or None."""
    data = json.loads(Path(eval_json).read_text())
    chosen = data["values"]["chosen"]
    return None if chosen is None else tuple(chosen.split())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-json", default=str(EVAL_JSON))
    p.add_argument("--decisions", default=str(DECISIONS))
    args = p.parse_args(argv)
    try:
        if not Path(args.eval_json).is_file():
            raise DecisionError(f"{args.eval_json} missing (written by p4_check.py --stage 1, then committed)")
        setting, missing = effective_setting(chosen_of(args.eval_json), read_decisions(args.decisions))
    except (DecisionError, KeyError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if missing:
        print(f"ERROR: decision needed in {args.decisions}: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(" ".join(setting))
    return 0


if __name__ == "__main__":
    sys.exit(main())
