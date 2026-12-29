#!/bin/bash
# Train the base models of the final decoders (BlankvsMS, window -10 0):
#   IPCnoLowOrdernoGSR      IPC, SomMot+Vis regressed out, global signal kept
#   IPCnoLowOrder           IPC, SomMot+Vis regressed out, GSR (for the stack)
#   BOLD
#   GSbrain
#   DISTANCES               k-means distances (4 IPC states)
#   DISTANCES GSbrain
# in LOSO (evaluation) and/or nosplit (final model on all subjects, for the
# external datasets). The final decoders built from them:
#   a) IPCnoLowOrdernoGSR                       (best single model)
#   b) stack IPCnoLowOrder + BOLD + GSbrain + DISTANCES
#      (equal-weight average of the within-subject ranks of the predictions)
#   c) DISTANCES GSbrain                        (few features, no overfitting)
# plus a chance baseline (dummy_stratified, LOSO only): it ignores the
# features (random labels in the training class proportions), so it runs once,
# with the smallest feature file (GSbrain). It must give AUC ~0.5. Not in
# nosplit (nothing is tested there).
#
# DISTANCES is DISTANCESLOSO in LOSO (centroids fitted per fold, without the
# held-out subject) and DISTANCESALL in nosplit (centroids of all subjects).
# Both come from 02_markers/distances/03_compute_distances_loso.py:
#   python 03_compute_distances_loso.py --data <features> --ipc IPC
#   (--all-only writes only DISTANCESALL)
#
# Usage (inside tmux, with the julearn_env environment active):
#   bash run_final_models.sh            # loso and nosplit
#   CV=loso bash run_final_models.sh    # only loso
#   CV=nosplit bash run_final_models.sh # only nosplit
#
# Environment overrides:
#   DATA, OUT   features folder / output folder
#   CV          "loso nosplit" (default), "loso" or "nosplit"
#   MODEL       01_train.py model of the base models (default logithc)
#   DUMMY=0     do not run the dummy baseline
#   MAX_JOBS    jobs running at the same time (default 2)
#   FULL_RECORDING=1  add --full_recording to the LOSO jobs (every TR of the
#                     held-out subject is predicted, not only -10..0)
#
# Every job always runs: existing results of the same job are overwritten.
# Each job runs at the lowest priority (SCHED_IDLE, nice 19, idle I/O) in its
# own systemd scope with 1 core and a hard memory cap (no swap), with 1
# thread per process for the math libraries.
# Logs: $OUT/final_models_logs/<cv>_<job>.out, summary in summary.txt there.
# nosplit runs log "'NoneType' object has no attribute 'get_n_splits'" when
# collecting fold predictions: there are no folds, the model and scores are
# still saved.

DATA=${DATA:-/data/project/mb_decoder/data/bids/mb_decoder/derivatives/features}
OUT=${OUT:-/data/project/mb_decoder/output/03_analysis/decoder/}
CV=${CV:-"loso nosplit"}
MODEL=${MODEL:-logithc}
MAX_JOBS=${MAX_JOBS:-2}
DUMMY=${DUMMY:-1}
FULL_RECORDING=${FULL_RECORDING:-0}
TARGET=BlankvsALL #MS
WINDOW_START=-10
WINDOW_END=0

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
TRAIN="${SCRIPT_DIR}/01_train.py"

# Job: name | model | memory cap | features ("DISTANCES" is replaced per CV
# scheme)
JOBS=(
    "IPCnoLowOrdernoGSR|${MODEL}|16G|IPCnoLowOrdernoGSR"
    "IPCnoLowOrder|${MODEL}|16G|IPCnoLowOrder"
    "BOLD|${MODEL}|16G|BOLD"
    "GSbrain|${MODEL}|8G|GSbrain"
    "DISTANCES|${MODEL}|16G|DISTANCES"
    "DISTANCES_GSbrain|${MODEL}|16G|DISTANCES GSbrain"
)
# chance baseline, LOSO only
DUMMY_JOBS=(
    "dummy_GSbrain|dummy_stratified|8G|GSbrain"
)

if ! python -c "import julearn" 2> /dev/null; then
    echo "julearn not found: activate julearn_env first"
    exit 1
fi

LOG_DIR="${OUT}/final_models_logs"
mkdir -p "${LOG_DIR}"
SUMMARY="${LOG_DIR}/summary.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

run_job() {
    local cv=$1 name=$2 model=$3 mem=$4 features=$5
    local dist="DISTANCESLOSO"
    [ "${cv}" == "nosplit" ] && dist="DISTANCESALL"
    features=${features//DISTANCES/${dist}}
    if [ ! -f "${DATA}/${dist}.jay" ] && [[ " ${features} " == *" ${dist} "* ]]; then
        echo "$(date '+%F %T') ${cv} ${name}: ${DATA}/${dist}.jay missing, skipped (run 03_compute_distances_loso.py)" | tee -a "${SUMMARY}"
        return
    fi
    local extra=""
    if [ "${cv}" == "loso" ] && [ "${FULL_RECORDING}" == "1" ]; then
        extra="--full_recording"
    fi
    echo "$(date '+%F %T') ${cv} ${name} (${features}): started (${mem})" | tee -a "${SUMMARY}"
    # shellcheck disable=SC2086
    systemd-run --user --scope --quiet \
        -p CPUQuota=100% -p MemoryMax="${mem}" -p MemorySwapMax=0 \
        chrt --idle 0 nice -n 19 ionice -c3 \
        python "${TRAIN}" --model "${model}" --target "${TARGET}" \
        --window "${WINDOW_START}" "${WINDOW_END}" --cv "${cv}" \
        --feature ${features} --data "${DATA}" --out-path "${OUT}" ${extra} \
        > "${LOG_DIR}/${cv}_${model}_${name}.out" 2>&1
    local rc=$?
    echo "$(date '+%F %T') ${cv} ${name}: finished, exit code ${rc}" | tee -a "${SUMMARY}"
}

for cv in ${CV}; do
    if [ "${cv}" != "loso" ] && [ "${cv}" != "nosplit" ]; then
        echo "Unknown CV scheme: ${cv} (use loso and/or nosplit)"
        exit 1
    fi
    cv_jobs=("${JOBS[@]}")
    if [ "${cv}" == "loso" ] && [ "${DUMMY}" == "1" ]; then
        cv_jobs+=("${DUMMY_JOBS[@]}")
    fi
    for job in "${cv_jobs[@]}"; do
        IFS="|" read -r name model mem features <<< "${job}"
        while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS}" ]; do
            wait -n
        done
        run_job "${cv}" "${name}" "${model}" "${mem}" "${features}" &
    done
done
wait
echo "$(date '+%F %T') all jobs ended" | tee -a "${SUMMARY}"
