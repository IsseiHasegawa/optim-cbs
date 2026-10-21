#!/bin/bash
# exp01 pilot P4: submits the P4 jobs from a Bridges-2 login node (spec 4-1 sec. 3.3 and 6a Q9).
#   bash experiments/exp01_pilot/p4_submit.sh jeval        J-eval (its --time is in the job file)
#   bash experiments/exp01_pilot/p4_submit.sh reeval4096   the B = 4096 re-evaluation; --time from the setting in the
#                                                          committed results/p4_eval.json and p4_user_decisions.tsv
#   bash experiments/exp01_pilot/p4_submit.sh upper        one job per method of the committed p4_upper_runs.tsv;
#                                                          --time = the sum of its run caps + 15 min
# Before anything is submitted it prints HEAD and refuses (exit 1) if the tree is not clean, if scripts/ or
# third_party/ differ from f54abb7, or if an exp01- job is running or pending (squeue --me, R or PD). It does not fetch.
# --time is rounded up to the minute (P3-C2). The 16 SU limit of P4 (P-4) is checked by p4_check.py --stage 2 before the
# run list is written; this script prints the planned SU.
# Prints "<job-name> <job id>" per submitted job and stops at the first sbatch that fails (the jobs already submitted
# stay queued). DRY_RUN=1 prints the sbatch commands instead of running them (the checks still apply).
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
set -euo pipefail
usage() { echo "usage: [DRY_RUN=1] bash experiments/exp01_pilot/p4_submit.sh jeval|reeval4096|upper" >&2; exit 1; }
[ $# -eq 1 ] || usage
[ -f scripts/train.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp01_pilot
DEV_SEQS=11791  # sequences of dev.bin (README "P2: setup", C4): the size "all"

checks() {
    echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
    local status queue
    status=$(git --no-optional-locks status --porcelain)
    if [ -n "$status" ]; then
        echo "ERROR: working tree is not clean; nothing is submitted" >&2
        echo "$status" >&2
        exit 1
    fi
    if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
        echo "ERROR: scripts/ or third_party/ differ from f54abb7 (P-3); nothing is submitted" >&2
        exit 1
    fi
    queue=$(squeue --me -o "%.10i %.24j %.8T %.10M")  # no user column (presentation recording, notebook 2026-10-20)
    echo "$queue"
    if echo "$queue" | awk 'NR > 1 && $2 ~ /^exp01-/ && ($3 == "RUNNING" || $3 == "PENDING") { found = 1 }
                            END { exit !found }'; then
        echo "ERROR: an exp01- job is running or pending; nothing is submitted" >&2
        exit 1
    fi
}

committed() {  # tracked and unchanged against HEAD
    git --no-optional-locks ls-files --error-unmatch "$1" > /dev/null 2>&1 &&
        git --no-optional-locks diff --quiet HEAD -- "$1"
}

hours() {  # hours <hundredths of a GPU-hour>: the value with two decimals
    printf '%d.%02d' $(($1 / 100)) $(($1 % 100))
}

wall() {  # wall <cap in hundredths of a GPU-hour>: cap + 15 min, rounded up to the minute, as hh:mm:00
    local minutes=$((($1 * 60 + 99) / 100 + 15))
    printf '%02d:%02d:00' $((minutes / 60)) $((minutes % 60))
}

submit() {  # submit <job name> <sbatch arguments...>
    local name=$1
    shift
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' sbatch "$@"; echo
        return 0
    fi
    local out
    out=$(sbatch "$@") || { echo "ERROR: sbatch failed for $name; nothing more is submitted" >&2; exit 1; }
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$name ${BASH_REMATCH[1]}"
    else
        echo "ERROR: $name: unexpected sbatch output '$out' (the job may be queued); nothing more is submitted" >&2
        exit 1
    fi
}

jeval() {
    echo "planned: J-eval, estimate 1.49 GPU-hours = 2.97 SU, cap 2.23 GPU-hours (spec 4-1 sec. 2.3)"
    submit exp01-P4-jeval "$DIR/p4_jeval.sbatch"
}

reeval4096() {
    local eval=$DIR/results/p4_eval.json decisions=$DIR/p4_user_decisions.tsv setting size precision comp
    if ! { [ -f "$eval" ] && committed "$eval"; }; then
        echo "ERROR: $eval missing or not committed" >&2
        exit 1
    fi
    if [ -f "$decisions" ] && ! committed "$decisions"; then
        echo "ERROR: $decisions is not committed" >&2
        exit 1
    fi
    if ! setting=$("$PROJECT/envs/soap/bin/python" "$DIR/p4_setting.py" --eval-json "$eval" \
                   --decisions "$decisions"); then
        echo "ERROR: no evaluation setting (see above); nothing is submitted" >&2
        exit 1
    fi
    read -r size precision comp <<< "$setting"
    if [ "$size $precision" = "256 bf16" ]; then
        echo "ERROR: the setting is the P3 setting; there is nothing to re-evaluate" >&2
        exit 1
    fi
    local n us est_us cap
    n=$([ "$size" = all ] && echo $DEV_SEQS || echo "$size")
    case "$precision $comp" in  # microseconds per sequence (spec 4-1 F10)
        "bf16 off") us=1140 ;; "fp32 off") us=2150 ;; "bf16 on") us=309 ;; "fp32 on") us=1870 ;;
        *) echo "ERROR: unknown setting $setting" >&2; exit 1 ;;
    esac
    # Spec 4-1 sec. 3.1: 72 x (size x per-sequence time + 5 s per checkpoint load) + cold start 644 s; cap 1.5 x.
    est_us=$((72 * (n * us + 5000000) + 644000000))
    cap=$(((3 * est_us + 71999999) / 72000000))
    echo "planned: re-evaluation with $setting, estimate $(hours $(((est_us + 17999999) / 36000000))) GPU-hours," \
         "cap $(hours "$cap") GPU-hours = $(hours $((2 * cap))) SU, --time $(wall "$cap")"
    submit exp01-P4-reeval4096 --job-name exp01-P4-reeval4096 --time "$(wall "$cap")" "$DIR/p4_reeval4096.sbatch"
}

upper() {
    local tsv=$DIR/p4_upper_runs.tsv sums
    if ! { [ -f "$tsv" ] && committed "$tsv"; }; then
        echo "ERROR: $tsv missing or not committed (p4_check.py --stage 2, then commit)" >&2
        exit 1
    fi
    [ -f "$DIR/p4_upper.sbatch" ] || { echo "ERROR: $DIR/p4_upper.sbatch missing" >&2; exit 1; }
    # Per method, in the order adamw, soap, muon, klsoap: rows and the sums of est and cap in hundredths of a GPU-hour.
    sums=$(awk -F'\t' '
        function centi(s, p) { split(s, p, "."); return p[1] * 100 + p[2] }
        BEGIN { split("adamw soap muon klsoap", order, " "); for (i = 1; i <= 4; i++) known[order[i]] = 1 }
        /^#/ || NF == 0 { next }
        NF != 9 || !($1 in known) || $8 !~ /^[0-9]+\.[0-9][0-9]$/ || $9 !~ /^[0-9]+\.[0-9][0-9]$/ {
            bad = bad " " NR; next }
        { n[$1]++; e[$1] += centi($8); c[$1] += centi($9) }
        END {
            if (bad != "") { print "BAD" bad; exit }
            for (i = 1; i <= 4; i++) if (order[i] in n) print order[i], n[order[i]], e[order[i]], c[order[i]]
        }' "$tsv")
    case $sums in
        BAD*) echo "ERROR: $tsv: malformed row at line(s)${sums#BAD}" >&2; exit 1 ;;
        "") echo "ERROR: $tsv has no rows" >&2; exit 1 ;;
    esac
    local m n e c total_e=0 total_c=0 methods=() walls=() i
    while read -r m n e c; do
        echo "$m: $n runs, estimates $(hours "$e") GPU-hours = $(hours $((2 * e))) SU, caps $(hours "$c") GPU-hours" \
             "= $(hours $((2 * c))) SU, --time $(wall "$c")"
        total_e=$((total_e + e))
        total_c=$((total_c + c))
        methods+=("$m")
        walls+=("$(wall "$c")")
    done <<< "$sums"
    echo "total: estimates $(hours $total_e) GPU-hours = $(hours $((2 * total_e))) SU, caps $(hours $total_c)" \
         "GPU-hours = $(hours $((2 * total_c))) SU (H100, 2 SU per GPU-hour)"
    for i in "${!methods[@]}"; do
        submit "exp01-P4-upper-${methods[i]}" --job-name "exp01-P4-upper-${methods[i]}" --time "${walls[i]}" \
               "$DIR/p4_upper.sbatch" "${methods[i]}"
    done
}

case $1 in
    jeval) checks; jeval ;;
    reeval4096) checks; reeval4096 ;;
    upper) checks; upper ;;
    *) usage ;;
esac
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was submitted"
