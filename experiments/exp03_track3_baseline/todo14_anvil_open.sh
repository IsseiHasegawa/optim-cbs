#!/bin/bash
# --- expected values (spec 16-5 sec. 2-3) ---
# Only these values are used for the checks; the tests rewrite only this block.
ANVIL_PROJECT=/anvil/projects/x-cis261753
WANT_CLUSTER=anvil
WANT_TREE=soap-cbs-figctools
# --- end of expected values ---
# exp03 TODO14 (Figure C), spec 16-5 sec. 2-3: the one way into scripts/track3_figc_open.py on an Anvil login node,
# from the root of ~/soap-cbs-figctools (the tools' clone, pull only, any time; the job clone ~/soap-cbs-figc is not
# used):
#   bash experiments/exp03_track3_baseline/todo14_anvil_open.sh verify
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo14_anvil_open.sh open
#   bash experiments/exp03_track3_baseline/todo14_anvil_open.sh open-fix --reason TEXT
#   bash experiments/exp03_track3_baseline/todo14_anvil_open.sh wandb [--limit N]
# The paths are given here, never by the user: --root $PROJECT/runs/exp03/figc and --ledger-dir $PROJECT/ledger/runs
# always, --data $PROJECT/data/track3/fineweb10B for verify, open and open-fix, --closed-dir
# $PROJECT/ledger/figc_closed for open and open-fix. The user's arguments are --reason TEXT (open-fix, required) and
# --limit N (wandb) only.
# Refused (exit 2, nothing run): another command or argument; --now (the tool's clock for the tests: the time the
# values were opened is evidence); DRY_RUN with a command other than open; WANDB_MODE or WANDB_DISABLED with wandb (the
# runs must go online); scontrol's ClusterName is not anvil; the current folder is not the root of
# $HOME/soap-cbs-figctools, or not clean, or HEAD is not in origin/main; PROJECT is not ANVIL_PROJECT or has no
# envs/soap/bin/python. The tool runs only with FIGC_OPEN_WRAPPER_SHA256 = the SHA-256 of this file, which only this
# script sets, and checks the clone again itself.
set -euo pipefail
say() {
    echo "figc open wrapper: $*"
}
fail() {
    echo "figc open wrapper: ERROR: $*; nothing is run" >&2
    exit 2
}
[ $# -ge 1 ] || fail "usage: todo14_anvil_open.sh verify | open | open-fix --reason TEXT | wandb [--limit N]"
CMD=$1
shift
case "$CMD" in
    verify | open | open-fix | wandb) ;;
    *) fail "unknown command '$CMD'" ;;
esac
DRY=
if [ -n "${DRY_RUN:-}" ]; then
    [ "$CMD" = open ] || fail "DRY_RUN goes with open only, not with $CMD"
    [ "$DRY_RUN" = 1 ] || fail "DRY_RUN must be 1 or unset"
    DRY=1
fi
# the user's arguments: none for verify and open, --reason TEXT for open-fix, --limit N for wandb
USER_ARGS=()
REASON=
while [ $# -gt 0 ]; do
    case "$1" in
        --now | --now=*)
            fail "the argument $1 is not given by hand (it is the tests' clock)" ;;
        --reason)
            [ "$CMD" = open-fix ] || fail "--reason goes with open-fix only"
            [ -z "$REASON" ] || fail "--reason is given twice"
            [ $# -ge 2 ] && [ -n "$2" ] || fail "--reason needs a text"
            REASON=1
            USER_ARGS+=(--reason "$2")
            shift 2 ;;
        --limit)
            [ "$CMD" = wandb ] || fail "--limit goes with wandb only"
            [ $# -ge 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]] || fail "--limit needs a positive whole number"
            USER_ARGS+=(--limit "$2")
            shift 2 ;;
        *)
            fail "the argument $1 is not taken (the paths come from this script)" ;;
    esac
done
[ "$CMD" != open-fix ] || [ -n "$REASON" ] || fail "open-fix needs --reason TEXT (the notebook's line)"
if [ "$CMD" = wandb ]; then
    for NAME in WANDB_MODE WANDB_DISABLED; do
        [ -z "${!NAME+x}" ] || fail "this shell has $NAME; unset it (the runs must be sent online)"
    done
fi

# 1. the cluster
CONFIG=$(scontrol show config 2> /dev/null) || fail "scontrol show config fails"
CLUSTER=$(printf '%s\n' "$CONFIG" | awk '$1 == "ClusterName" && $2 == "=" { print $3 }')
[ "$CLUSTER" = "$WANT_CLUSTER" ] || fail "scontrol's ClusterName is '$CLUSTER', not $WANT_CLUSTER"
# 2. the tree
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || fail "the current folder is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || fail "the current folder is not the root of \$HOME/$WANT_TREE"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || fail "git status fails"
[ -z "$STATUS" ] || fail "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || fail "git rev-parse HEAD fails"
git --no-optional-locks merge-base --is-ancestor "$HEAD" origin/main 2> /dev/null \
    || fail "HEAD $HEAD is not in origin/main (only reviewed and merged code opens the values)"
# 3. $PROJECT
[ "${PROJECT:-}" = "$ANVIL_PROJECT" ] || fail "PROJECT is '${PROJECT:-}', not $ANVIL_PROJECT"
PY=$PROJECT/envs/soap/bin/python
[ -x "$PY" ] || fail "$PY is not there"
say "cluster $CLUSTER, tree \$HOME/$WANT_TREE clean at HEAD $HEAD (in origin/main), PROJECT $PROJECT"

ARGS=(--root "$PROJECT/runs/exp03/figc" --ledger-dir "$PROJECT/ledger/runs")
case "$CMD" in
    verify) ARGS+=(--data "$PROJECT/data/track3/fineweb10B") ;;
    open | open-fix) ARGS+=(--closed-dir "$PROJECT/ledger/figc_closed" --data "$PROJECT/data/track3/fineweb10B") ;;
esac
# sha256sum on Anvil; shasum where there is none (the Mac's tests)
SELF_SHA=$( (sha256sum "${BASH_SOURCE[0]}" 2> /dev/null || shasum -a 256 "${BASH_SOURCE[0]}") | cut -d' ' -f1)
[[ $SELF_SHA =~ ^[0-9a-f]{64}$ ]] || fail "the SHA-256 of this script cannot be computed"
ENVS=(-u PYTHONPATH -u DRY_RUN)
[ -z "$DRY" ] || ENVS=(-u PYTHONPATH DRY_RUN=1)
exec env "${ENVS[@]}" FIGC_OPEN_WRAPPER_SHA256="$SELF_SHA" "$PY" -B scripts/track3_figc_open.py "$CMD" \
    "${ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"}
