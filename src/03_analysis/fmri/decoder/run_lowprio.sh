#!/bin/bash
# Run the decoder models at the lowest possible priority, each one in its own
# resource-capped group. The lanes run in parallel; the jobs inside a lane
# run one after the other (gssvm only starts when gslinearsvm has finished).
#
# Usage (inside tmux, with the julearn_env environment active):
#   bash run_lowprio.sh
#
# Each job gets:
#   - chrt --idle 0 : SCHED_IDLE, only uses CPU time nobody else wants
#   - nice -n 19    : lowest nice value (also for its child processes)
#   - ionice -c3    : idle disk priority
#   - a systemd scope with a hard CPU cap (CPUQuota, 100% = 1 core) and a
#     hard memory cap (MemoryMax, no swap): if a job goes over its memory,
#     only that job is killed, not the server
#   - 1 thread per process for the math libraries (OMP / BLAS / MKL)
#
# Jobs whose *_fullrecording_predictions.csv already exists are skipped, so
# the script can just be started again after a crash or reboot.
# Logs: $OUT/cv_loso/lowprio_logs/<job>.out, summary in summary.txt there.
#
# DATA, OUT and FEATURE can be overridden from the environment (for tests).

DATA=${DATA:-/data/project/mb_decoder/data/bids/mb_decoder/derivatives/features}
OUT=${OUT:-/data/project/mb_decoder/output/03_analysis/decoder/}
FEATURE=${FEATURE:-IPCnoLowOrdernoGSR}

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
TRAIN="${SCRIPT_DIR}/01_train.py"
COMMON="--target BlankvsMS --feature ${FEATURE} --cv loso --data ${DATA} --out-path ${OUT} --full_recording"

# One lane per line; jobs inside a lane are separated by ";" and run in order.
# Job: name | cores (CPUQuota) | memory cap | output model name | window |
#      arguments
LANES=(
    "miSVM_-20-0|4|48G|milmiSVM|-20-0|--window -20 0 --model svm --mil miSVM --n_jobs 4"
    "gslinearsvm_-10-0|1|16G|gslinearsvm|-10-0|--window -10 0 --model gslinearsvm;gssvm_-10-0|1|16G|gssvm|-10-0|--window -10 0 --model gssvm"
    "gsridge_-10-0|1|16G|gsridge|-10-0|--window -10 0 --model gsridge"
)

if ! python -c "import julearn" 2> /dev/null; then
    echo "julearn not found: activate julearn_env first"
    exit 1
fi

LOG_DIR="${OUT}/cv_loso/lowprio_logs"
mkdir -p "${LOG_DIR}"
SUMMARY="${LOG_DIR}/summary.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

run_job() {
    local name=$1 cores=$2 mem=$3 model=$4 window=$5 job_args=$6
    local done_file="${OUT}/cv_loso/model-${model}_target-BlankvsMS_window-${window}_features-${FEATURE}_fullrecording_predictions.csv"
    if [ -f "${done_file}" ]; then
        echo "$(date '+%F %T') ${name}: already done, skipped" | tee -a "${SUMMARY}"
        return
    fi
    echo "$(date '+%F %T') ${name}: started (${cores} cores, ${mem})" | tee -a "${SUMMARY}"
    # shellcheck disable=SC2086
    systemd-run --user --scope --quiet \
        -p CPUQuota=$((cores * 100))% -p MemoryMax="${mem}" -p MemorySwapMax=0 \
        chrt --idle 0 nice -n 19 ionice -c3 \
        python "${TRAIN}" ${COMMON} ${job_args} \
        > "${LOG_DIR}/${name}.out" 2>&1
    local rc=$?
    echo "$(date '+%F %T') ${name}: finished, exit code ${rc}" | tee -a "${SUMMARY}"
}

run_lane() {
    local job name cores mem model window job_args
    IFS=";" read -ra lane_jobs <<< "$1"
    for job in "${lane_jobs[@]}"; do
        IFS="|" read -r name cores mem model window job_args <<< "${job}"
        run_job "${name}" "${cores}" "${mem}" "${model}" "${window}" \
            "${job_args}"
    done
}

for lane in "${LANES[@]}"; do
    run_lane "${lane}" &
done
wait
echo "$(date '+%F %T') all jobs ended" | tee -a "${SUMMARY}"
