#!/bin/bash
# exp01 pilot P3: submits the P3 jobs from a Bridges-2 login node (spec 3-1 sec. 3.3, 4.3 and 6a-g, 6a-h).
#   bash experiments/exp01_pilot/p3_submit.sh 1   the 12 round-1 jobs, in the order of spec 3-1 sec. 3.2; each job
#                                                 file holds its own --time, so the command is "sbatch <file>" only
#   bash experiments/exp01_pilot/p3_submit.sh 2   one round-2 job per method with rows in p3_round2_runs.tsv, with
#                                                 --time = the sum of its run caps + 15 min, rounded up to the minute;
#                                                 refused (exit 1, nothing submitted) if 2 x the sum of the estimates
#                                                 exceeds 25 SU (README "Round 2", P3-C2)
# Prints "<job-name> <job id>" per submitted job and stops at the first sbatch that fails (the jobs already submitted
# stay queued). DRY_RUN=1 prints the sbatch commands instead of running them (the 25 SU check still applies).
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
set -euo pipefail
usage() { echo "usage: [DRY_RUN=1] bash experiments/exp01_pilot/p3_submit.sh 1|2" >&2; exit 1; }
[ $# -eq 1 ] || usage
[ -f scripts/train.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp01_pilot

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

round1() {
    local m b file name
    for m in adamw soap muon klsoap; do
        for b in 16 256 4096; do
            file=$DIR/p3_r1_${m}_b${b}.sbatch
            [ -f "$file" ] || { echo "ERROR: $file missing" >&2; exit 1; }
            name=$(sed -n 's/^#SBATCH --job-name=//p' "$file")
            submit "$name" "$file"
        done
    done
}

hours() {  # hours <hundredths of a GPU-hour>: the value with two decimals
    printf '%d.%02d' $(($1 / 100)) $(($1 % 100))
}

round2() {
    local tsv=$DIR/p3_round2_runs.tsv job=$DIR/p3_r2.sbatch
    [ -f "$tsv" ] || { echo "ERROR: $tsv missing (written by p3_check.py --round 1, then committed)" >&2; exit 1; }
    [ -f "$job" ] || { echo "ERROR: $job missing" >&2; exit 1; }
    # Per method, in the order adamw, soap, muon, klsoap: rows, and the sums of est and cap in hundredths of a
    # GPU-hour (both have two decimals in the TSV), so that the sums and --time carry no rounding error.
    local sums
    sums=$(awk -F'\t' '
        function centi(s, p) { split(s, p, "."); return p[1] * 100 + p[2] }
        BEGIN { split("adamw soap muon klsoap", order, " "); for (i = 1; i <= 4; i++) known[order[i]] = 1 }
        /^#/ || NF == 0 { next }
        NF != 8 || !($1 in known) || $6 !~ /^[0-9]+\.[0-9][0-9]$/ || $7 !~ /^[0-9]+\.[0-9][0-9]$/ {
            bad = bad " " NR; next }
        { n[$1]++; e[$1] += centi($6); c[$1] += centi($7) }
        END {
            if (bad != "") { print "BAD" bad; exit }
            for (i = 1; i <= 4; i++) if (order[i] in n) print order[i], n[order[i]], e[order[i]], c[order[i]]
        }' "$tsv")
    case $sums in
        BAD*) echo "ERROR: $tsv: malformed row at line(s)${sums#BAD}" >&2; exit 1 ;;
        "") echo "ERROR: $tsv has no rows" >&2; exit 1 ;;
    esac
    local m n e c minutes wall total_e=0 total_c=0 methods=() walls=()
    while read -r m n e c; do
        minutes=$(((c * 60 + 99) / 100 + 15))  # sum of the caps + 15 min, rounded up to the minute
        wall=$(printf '%02d:%02d:00' $((minutes / 60)) $((minutes % 60)))
        echo "$m: $n runs, estimates $(hours "$e") GPU-hours = $(hours $((2 * e))) SU, caps $(hours "$c") GPU-hours" \
             "= $(hours $((2 * c))) SU, --time $wall"
        total_e=$((total_e + e))
        total_c=$((total_c + c))
        methods+=("$m")
        walls+=("$wall")
    done <<< "$sums"
    echo "total: estimates $(hours $total_e) GPU-hours = $(hours $((2 * total_e))) SU, caps $(hours $total_c)" \
         "GPU-hours = $(hours $((2 * total_c))) SU (H100, 2 SU per GPU-hour)"
    if [ $((2 * total_e)) -gt 2500 ]; then
        echo "ERROR: 2 x the sum of the estimates is $(hours $((2 * total_e))) SU > 25 SU (README \"Round 2\"," \
             "P3-C2); nothing is submitted" >&2
        exit 1
    fi
    local i
    for i in "${!methods[@]}"; do
        submit "exp01-P3-r2-${methods[i]}" --job-name "exp01-P3-r2-${methods[i]}" --time "${walls[i]}" "$job" \
               "${methods[i]}"
    done
}

case $1 in
    1) round1 ;;
    2) round2 ;;
    *) usage ;;
esac
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was submitted"
