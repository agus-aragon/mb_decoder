#!/bin/bash
set -e -u

## ##  ############ Console usage: bash vancalster2017.sh [DS_DIR] ############ ## ##
# Van Calster et al. (2017), OpenNeuro ds004134: clone the dataset as a DataLad #
# dataset and preprocess task-ExpSamp with this repo's run_fmriprep.sh.         #
#                                                                               #
# Same layout as data/bids/mb_decoder, so downstream scripts only need the root #
# swapped. Created in DS_DIR:                                                   #
#   participants.tsv, sub-*/   raw data (only anat + ExpSamp content fetched)   #
#   code/run_fmriprep.sh       frozen copy of the fMRIPrep runner that was used #
#   derivatives/fmriprep/      fMRIPrep outputs (subdataset)                    #
#                                                                               #
# The fMRIPrep call is recorded with `datalad run` (command, inputs, outputs),  #
# so it can be inspected with `git log` and re-executed with `datalad rerun`.   #
# Safe to call again: existing steps are skipped, and run_fmriprep.sh skips     #
# subjects whose output folder already exists.                                  #
# Local clone only: never push it back to OpenNeuro.                            #
#################################################################################

SAMPLE="ds004134"
TASK="ExpSamp"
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
# --input globs are fetched by datalad before the command starts: only the T1w
# and the task-ExpSamp BOLD runs (task-rest is never downloaded; the runner's
# --task-id keeps fMRIPrep from looking at it). JSON sidecars live in git.
# Absolute paths ({pwd}) in case the fmriprep wrapper needs them for binding.
# --output is a glob over the subdataset's *contents*: on a resumed call datalad
# then unlocks existing outputs (fmriprep rewrites dataset_description.json and
# logs/ every time); giving the subdataset path itself would not unlock them.
datalad run \
    -m "fMRIPrep 24.1.1 on ${SAMPLE}, task-${TASK}" \
    --input "sub-*/ses-*/anat/*_T1w.nii.gz" \
    --input "sub-*/ses-*/func/*_task-${TASK}_*_bold.nii.gz" \
    --output "derivatives/fmriprep/*" \
    "bash code/run_fmriprep.sh {pwd} {pwd}/derivatives/fmriprep ${TASK}"

echo SUCCESS
