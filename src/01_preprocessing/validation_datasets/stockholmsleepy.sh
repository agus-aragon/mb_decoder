#!/bin/bash
set -e -u

## ##  ########### Console usage: bash stockholmsleepy.sh [DS_DIR] ########### ## ##
# Stockholm Sleepy Brain, OpenNeuro ds000201: clone the dataset as a DataLad    #
# dataset and preprocess task-sleepiness and task-rest (both sessions: one is   #
# sleep-deprived, see SleepDeprivedSession1/2 in participants.tsv) with this    #
# repo's run_fmriprep.sh.                                                       #
#                                                                               #
# Same layout as data/bids/mb_decoder, so downstream scripts only need the root #
# swapped. Created in DS_DIR:                                                   #
#   participants.tsv, sub-*/   raw data (anat, fmap, sleepiness + rest fetched) #
#   code/run_fmriprep.sh       frozen copy of the fMRIPrep runner that was used #
#   derivatives/fmriprep/      fMRIPrep outputs (subdataset)                    #
#                                                                               #
# Distortion correction: per-session GRE fieldmap (phase1/phase2), IntendedFor  #
# includes rest and sleepiness. fMRIPrep picks it up automatically.             #
#                                                                               #
# The fMRIPrep call is recorded with `datalad run` (command, inputs, outputs),  #
# so it can be inspected with `git log` and re-executed with `datalad rerun`.   #
# Safe to call again: existing steps are skipped, and run_fmriprep.sh skips     #
# subjects whose output folder already exists.                                  #
# Local clone only: never push it back to OpenNeuro.                            #
#################################################################################

SAMPLE="ds000201"
TASKS="sleepiness rest"   # space-separated; the runner turns it into a BIDS filter
RAW_URL="https://github.com/OpenNeuroDatasets/${SAMPLE}.git"
DS_DIR="${1:-/data/project/mb_decoder/data/bids/${SAMPLE}}"
RUNNER="$(cd "$(dirname "$0")/.." && pwd)/run_fmriprep.sh"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mb_decoder   # provides datalad + git-annex

# ---- 1. raw dataset (file content is fetched by step 4) -----------------------
if [ ! -e "${DS_DIR}/.git" ]; then
    datalad clone "${RAW_URL}" "${DS_DIR}"
fi
cd "${DS_DIR}"

# ---- 2. output subdataset -----------------------------------------------------
if [ ! -d derivatives/fmriprep/.datalad ]; then
    datalad create -d . derivatives/fmriprep
fi

# ---- 3. freeze the runner inside the dataset ----------------------------------
# The run record points at code/run_fmriprep.sh, so later edits to the repo copy
# do not change what this dataset says was executed. Re-copied only on change.
# code/ and derivatives/ are ignored by pybids, so fMRIPrep does not index them.
mkdir -p code
if ! cmp -s "${RUNNER}" code/run_fmriprep.sh; then
    cp "${RUNNER}" code/run_fmriprep.sh
    datalad save --to-git -m "Add fMRIPrep runner (from mb_decoder repo)" code/run_fmriprep.sh
fi

# ---- 4. preprocess (recorded) -------------------------------------------------
# --input globs are fetched by datalad before the command starts. What fMRIPrep
# reads, so what must have content:
#   - all anat images (T1w of both sessions, T2w): fMRIPrep builds the
#     anatomical reference from every T1w of the subject and indexes the T2w
#   - all fieldmaps (small): sdcflows scans every fieldmap of the subject
#   - the sleepiness and rest BOLD runs of both sessions; the other tasks
#     (arrows, faces, hands) are never downloaded, and the runner's BIDS
#     filter keeps fMRIPrep from looking at them
# JSON sidecars live in git. Absolute paths ({pwd}) in case the fmriprep
# wrapper needs them.
# --output is a glob over the subdataset's *contents*: on a resumed call datalad
# then unlocks existing outputs (fmriprep rewrites dataset_description.json and
# logs/ every time); giving the subdataset path itself would not unlock them.
datalad run \
    -m "fMRIPrep 24.1.1 on ${SAMPLE}, tasks: ${TASKS}" \
    --input "sub-*/ses-*/anat/*.nii.gz" \
    --input "sub-*/ses-*/fmap/*.nii.gz" \
    --input "sub-*/ses-*/func/*_task-sleepiness_bold.nii.gz" \
    --input "sub-*/ses-*/func/*_task-rest_bold.nii.gz" \
    --output "derivatives/fmriprep/*" \
    "bash code/run_fmriprep.sh {pwd} {pwd}/derivatives/fmriprep '${TASKS}'"

echo SUCCESS
