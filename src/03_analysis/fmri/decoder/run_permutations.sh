#!/bin/bash
# Permutation test (null distribution) of the final models, LOSO:
#   01_train.py --permute SEED shuffles the labels between the trials of each
#   subject (same shuffle for every feature set with the same seed), so every
#   seed gives one null run of each base model:
#     IPCnoLowOrdernoGSR        model A, and part of the ensemble (B)
#     DISTANCESLOSO, GSbrain    parts of the ensemble (B)
#     DISTANCESLOSO GSbrain     model C
#   collect_permutations.py builds the ensemble of every seed and the p-values.
#
# Usage (inside tmux, with the julearn_env environment active):
#   bash run_permutations.sh                     # seeds 1..100
#   SEEDS="101 200" bash run_permutations.sh     # more seeds later
#   MAX_JOBS=2 bash run_permutations.sh          # even gentler
#   touch $OUT/STOP                              # no new job starts (running
#                                                # ones finish), rm to resume
#
# Safety (kronos must not be disturbed):
#   - at most MAX_JOBS jobs at the same time (default 4)
#   - every job in its own systemd scope: 1 core (CPUQuota=100%), hard memory
#     cap, no swap, lowest CPU and I/O priority (SCHED_IDLE, nice 19, ionice
#     idle), 1 thread for the math libraries
#   - a new job only starts if the machine has MIN_FREE_GB of available memory
#     (default 100) and the output disk MIN_DISK_GB free (default 50);
#     otherwise it waits (memory) or stops (disk)
#   - finished runs (scores.csv exists) are skipped, so the script can be
#     stopped (Ctrl-C or STOP) and started again where it was
# Time (1 core per job): one seed of the 4 models ~6 min, i.e. 100 seeds
# ~2.5 h with MAX_JOBS=4. Disk ~2 MB per run (~1 GB for 100 seeds).
# Outputs: $OUT/cv_loso/*_perm-SEED_*; logs of failed runs and summary.txt in
# $OUT/logs (logs of successful runs are deleted, 01_train.py keeps its own
# *_log.log next to the results).

DATA=${DATA:-/data/project/mb_decoder/data/bids/mb_decoder/derivatives/features}
OUT=${OUT:-/data/project/mb_decoder/output/03_analysis/decoder/permutations}
SEEDS=${SEEDS:-"1 100"}
MAX_JOBS=${MAX_JOBS:-4}
MIN_FREE_GB=${MIN_FREE_GB:-100}
MIN_DISK_GB=${MIN_DISK_GB:-50}
MODEL=logithc
TARGET=BlankvsMS
WINDOW_START=-10
WINDOW_END=0

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
TRAIN="${SCRIPT_DIR}/01_train.py"

# Job: name | memory cap | features
JOBS=(
    "IPCnoLowOrdernoGSR|16G|IPCnoLowOrdernoGSR"
    "GSbrain|8G|GSbrain"
    "DISTANCESLOSO|16G|DISTANCESLOSO"
    "DISTANCESLOSO_GSbrain|16G|DISTANCESLOSO GSbrain"
)

if ! python -c "import julearn" 2> /dev/null; then
    echo "julearn not found: activate julearn_env first"
    exit 1
fi
read -r SEED_FIRST SEED_LAST <<< "${SEEDS}"

LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}" "${OUT}/cv_loso"
SUMMARY="${LOG_DIR}/summary.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

log() { echo "$(date '+%F %T') $*" | tee -a "${SUMMARY}"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_gb() { df -P -BG "${OUT}" | awk 'NR == 2 {print int($4)}'; }

run_job() {
    local seed=$1 name=$2 mem=$3 features=$4
    local feat_name=${features// /_}
    local base="model-${MODEL}_target-${TARGET}_window-${WINDOW_START}-${WINDOW_END}_features-${feat_name}_perm-${seed}"
    local job_log="${LOG_DIR}/perm-${seed}_${name}.out"
    # shellcheck disable=SC2086
    systemd-run --user --scope --quiet \
        -p CPUQuota=100% -p MemoryMax="${mem}" -p MemorySwapMax=0 \
        chrt --idle 0 nice -n 19 ionice -c3 \
        python "${TRAIN}" --model "${MODEL}" --target "${TARGET}" \
        --window "${WINDOW_START}" "${WINDOW_END}" --cv loso \
        --feature ${features} --data "${DATA}" --out-path "${OUT}" \
        --permute "${seed}" --n_jobs 1 \
        > "${job_log}" 2>&1
    local rc=$?
    if [ ${rc} -eq 0 ] && [ -f "${OUT}/cv_loso/${base}_scores.csv" ]; then
        rm -f "${job_log}"
        log "perm ${seed} ${name}: done"
    else
        log "perm ${seed} ${name}: FAILED (exit ${rc}), see ${job_log}"
    fi
}

log "start: seeds ${SEED_FIRST}..${SEED_LAST}, MAX_JOBS=${MAX_JOBS}, min free memory ${MIN_FREE_GB} GB"
for seed in $(seq "${SEED_FIRST}" "${SEED_LAST}"); do
    for job in "${JOBS[@]}"; do
        IFS="|" read -r name mem features <<< "${job}"
        feat_name=${features// /_}
        base="model-${MODEL}_target-${TARGET}_window-${WINDOW_START}-${WINDOW_END}_features-${feat_name}_perm-${seed}"
        [ -f "${OUT}/cv_loso/${base}_scores.csv" ] && continue
        # wait for a free slot and enough memory; stop on STOP or full disk
        while true; do
            if [ -f "${OUT}/STOP" ]; then
                log "STOP file found: no new jobs (running ones finish)"
                wait
                exit 0
            fi
            if [ "$(disk_gb)" -lt "${MIN_DISK_GB}" ]; then
                log "less than ${MIN_DISK_GB} GB free on the output disk: stopping"
                wait
                exit 1
            fi
            if [ "$(jobs -rp | wc -l)" -lt "${MAX_JOBS}" ] && \
                [ "$(free_gb)" -ge "${MIN_FREE_GB}" ]; then
                break
            fi
            sleep 5
        done
        run_job "${seed}" "${name}" "${mem}" "${features}" &
        sleep 2
    done
done
wait
log "all jobs ended"
