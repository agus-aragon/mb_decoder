#!/bin/bash
# Compute the features of the final models for any fMRIPrep dataset, with its
# own TR, from the existing yamls (they are not changed):
#   IPCnoLowOrdernoGSR  IPC/01_compute_IPC_noLowOrder.yaml  (model A, ensemble)
#   GSbrain             GS/01_compute_GS_brain.yaml         (ensemble, model C)
#   IPC                 IPC/01_compute_IPC.yaml             (-> DISTANCES with the
#                       saved centroids of 03_compute_distances_loso.py)
# For each feature a copy of the yaml is written to $OUT/yamls with the
# dataset's datadir, TR and output path (no queue section), then every element
# (subject, task) is run as its own job and the elements are collected.
#
# Usage (inside tmux, with the junifer_env environment active):
#   DATADIR=/path/to/bids TR=1.17 bash compute_features.sh
#   DATADIR=... TR=1.17 TASKS="rest" bash compute_features.sh      # only rest
#   DATADIR=... TR=1.17 FEATURES="GSbrain" bash compute_features.sh
#   bash compute_features.sh   # mb_decoder, TR 1.5 (e.g. TASKS=rest for rest)
#
# Environment:
#   DATADIR    BIDS folder with derivatives/fmriprep (same file names as the
#              yamls). Default: mb_decoder
#   TR         repetition time in s. Default 1.5 (mb_decoder). Checked against
#              the NIfTI header of the first BOLD file: a mismatch stops the
#              script (FORCE_TR=1 to run anyway)
#   OUT        output folder. Default: $DATADIR/derivatives/junifer
#   FEATURES   default "IPCnoLowOrdernoGSR GSbrain IPC"
#   TASKS      only these task labels (e.g. "ES" or "rest pmb", not "task-ES").
#              Default: all
#   SESSION    session of the functional files (e.g. 2 -> sub-X/ses-2/func/
#              sub-X_ses-2_task-...). The anat files stay sub-X/anat/ (no
#              session). Default: none (mb_decoder)
#   MAX_JOBS   elements running at the same time (default 2)
#   MIN_FREE_GB  a new job only starts with this much available memory
#              (default 60)
#   DRY_RUN=1  write the yamls and list the elements that would run, nothing
#              is computed (check a new dataset first)
#   touch $OUT/STOP   no new job starts (running ones finish); rm to resume
#
# Safety: every element runs in its own systemd scope (1 core, 16 GB hard
# memory cap, no swap, lowest CPU and I/O priority). Elements whose file
# already exists are skipped (resume; nothing is recomputed). A collected file
# that already exists is not touched (delete it to collect again).
# Logs: $OUT/logs (logs of successful elements are deleted), summary.txt.

DATADIR=${DATADIR:-/data/project/mb_decoder/data/bids/mb_decoder}
TR=${TR:-1.5}
OUT=${OUT:-${DATADIR}/derivatives/junifer}
FEATURES=${FEATURES:-"IPCnoLowOrdernoGSR GSbrain IPC"}
TASKS=${TASKS:-""}
SESSION=${SESSION:-""}
SESSION=${SESSION#ses-}
MAX_JOBS=${MAX_JOBS:-2}
MIN_FREE_GB=${MIN_FREE_GB:-60}
FORCE_TR=${FORCE_TR:-0}
DRY_RUN=${DRY_RUN:-0}

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# feature | yaml | output subfolder | collected file name
declare -A YAML=(
    [IPCnoLowOrdernoGSR]="IPC/01_compute_IPC_noLowOrder.yaml|IPCnoLowOrdernoGSR|IPCnoLowOrdernoGSR.hdf5"
    [GSbrain]="GS/01_compute_GS_brain.yaml|GS_brain|GS_all.hdf5"
    [IPC]="IPC/01_compute_IPC.yaml|IPC|IPC_all.hdf5"
)

if ! command -v junifer > /dev/null; then
    echo "junifer not found: activate junifer_env first"
    exit 1
fi
mkdir -p "${OUT}/yamls" "${OUT}/logs"
SUMMARY="${OUT}/logs/summary.txt"
log() { echo "$(date '+%F %T') $*" | tee -a "${SUMMARY}"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

# ---- TR check: NIfTI header of the first BOLD file -------------------------
HEADER_TR=$(python - "${DATADIR}" "${SESSION}" << 'EOF'
import sys, glob
import nibabel as nib
ses = f"ses-{sys.argv[2]}/" if sys.argv[2] else ""
files = sorted(glob.glob(f"{sys.argv[1]}/derivatives/fmriprep/*/{ses}func/*_desc-preproc_bold.nii.gz"))
print(round(float(nib.load(files[0]).header.get_zooms()[3]), 4) if files else "none")
EOF
)
if [ "${HEADER_TR}" == "none" ]; then
    echo "No BOLD file found in ${DATADIR}/derivatives/fmriprep"
    exit 1
fi
if awk -v a="${TR}" -v b="${HEADER_TR}" 'BEGIN {exit !((a - b) ^ 2 > 0.0001)}'; then
    if [ "${FORCE_TR}" != "1" ]; then
        echo "TR=${TR} but the NIfTI header says ${HEADER_TR}. Set TR (or FORCE_TR=1)."
        exit 1
    fi
    log "WARNING: TR=${TR} differs from the header (${HEADER_TR}), FORCE_TR=1"
fi
log "start: ${DATADIR} | session ${SESSION:-none} | TR ${TR} (header ${HEADER_TR}) | features: ${FEATURES} | tasks: ${TASKS:-all} | out: ${OUT}"

# ---- yaml copies with this dataset's datadir, TR and output ----------------
make_yaml() {  # feature -> $OUT/yamls/<feature>.yaml
    local feature=$1
    IFS="|" read -r src sub collected <<< "${YAML[${feature}]}"
    python - "${SCRIPT_DIR}/${src}" "${OUT}/yamls/${feature}.yaml" "${DATADIR}" "${TR}" \
        "${OUT}/${sub}/${collected}" "${SESSION}" << 'EOF'
import sys
import yaml
src, dst, datadir, tr, uri, ses = sys.argv[1:]
c = yaml.safe_load(open(src))
c.pop("queue", None)  # elements are run by this script
c["datagrabber"]["datadir"] = datadir
if ses:  # functional files in sub-X/ses-N/func/sub-X_ses-N_task-...
    old = "{subject}/func/{subject}_task-"
    new = f"{{subject}}/ses-{ses}/func/{{subject}}_ses-{ses}_task-"
    def fix(d):
        for k, v in d.items():
            if isinstance(v, dict):
                fix(v)
            elif k == "pattern":
                d[k] = v.replace(old, new)
    fix(c["datagrabber"]["patterns"])
for p in c.get("preprocess") or []:
    if "t_r" in p:
        p["t_r"] = float(tr)
for m in c["markers"]:
    if m["kind"].startswith("InstantPhaseConnectivity"):
        m["tr"] = float(tr)  # IPC band-pass filter (else read from the header)
c["storage"]["uri"] = uri
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
EOF
}

# tools for junifer (ANTs / AFNI / FSL), sourced in every job if present
PRE_RUN="${OUT}/yamls/pre_run.sh"
cat > "${PRE_RUN}" << 'EOF'
for f in /data/project/tools/juseless_tools/afni_24.3.06/afni.sh \
         /data/project/tools/juseless_tools/ants_2.5.0/ants.sh \
         /data/project/tools/juseless_tools/fsl_6.0.4-patched2/fsl.sh; do
    [ -f "$f" ] && source "$f"
done
EOF

run_element() {
    local feature=$1 element=$2
    local job_log="${OUT}/logs/${feature}_${element//,/_}.out"
    systemd-run --user --scope --quiet \
        -p CPUQuota=100% -p MemoryMax=16G -p MemorySwapMax=0 \
        chrt --idle 0 nice -n 19 ionice -c3 \
        bash -c "source '${PRE_RUN}'; junifer run '${OUT}/yamls/${feature}.yaml' --element '${element}'" \
        > "${job_log}" 2>&1
    local rc=$?
    if [ ${rc} -eq 0 ]; then
        rm -f "${job_log}"
        log "${feature} ${element}: done"
    else
        log "${feature} ${element}: FAILED (exit ${rc}), see ${job_log}"
    fi
}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# ---- run every element ------------------------------------------------------
for feature in ${FEATURES}; do
    if [ -z "${YAML[${feature}]}" ]; then
        log "unknown feature ${feature} (known: ${!YAML[*]})"
        exit 1
    fi
    make_yaml "${feature}" || exit 1
    IFS="|" read -r src sub collected <<< "${YAML[${feature}]}"
    stem=${collected%.hdf5}
    junifer list-elements "${OUT}/yamls/${feature}.yaml" \
        -o "${OUT}/yamls/${feature}_elements.txt" > /dev/null 2>&1
    mapfile -t elements < <(grep -v '^$' "${OUT}/yamls/${feature}_elements.txt" | sort)
    n_run=0
    for element in "${elements[@]}"; do
        task=${element##*,}
        if [ -n "${TASKS}" ] && [[ " ${TASKS} " != *" ${task} "* ]]; then
            continue
        fi
        [ -f "${OUT}/${sub}/element_${element//,/_}_${stem}.hdf5" ] && continue
        if [ "${DRY_RUN}" == "1" ]; then
            echo "  would run: ${feature} ${element}"
            n_run=$((n_run + 1))
            continue
        fi
        while true; do
            if [ -f "${OUT}/STOP" ]; then
                log "STOP file found: no new jobs (running ones finish)"
                wait
                exit 0
            fi
            if [ "$(jobs -rp | wc -l)" -lt "${MAX_JOBS}" ] && \
                [ "$(free_gb)" -ge "${MIN_FREE_GB}" ]; then
                break
            fi
            sleep 10
        done
        run_element "${feature}" "${element}" &
        n_run=$((n_run + 1))
        sleep 2
    done
    log "${feature}: ${n_run} elements started (${#elements[@]} in the dataset)"
done
wait
if [ "${DRY_RUN}" == "1" ]; then
    log "dry run: nothing computed. yamls in ${OUT}/yamls"
    exit 0
fi

# ---- collect ------------------------------------------------------------------
for feature in ${FEATURES}; do
    IFS="|" read -r src sub collected <<< "${YAML[${feature}]}"
    if [ -f "${OUT}/${sub}/${collected}" ]; then
        log "${feature}: ${OUT}/${sub}/${collected} exists, not collected again (delete it to collect)"
        continue
    fi
    if nice -n 19 ionice -c3 junifer collect "${OUT}/yamls/${feature}.yaml" \
        > "${OUT}/logs/${feature}_collect.out" 2>&1; then
        rm -f "${OUT}/logs/${feature}_collect.out"
        log "${feature}: collected -> ${OUT}/${sub}/${collected}"
    else
        log "${feature}: collect FAILED, see ${OUT}/logs/${feature}_collect.out"
    fi
done
log "all done"
