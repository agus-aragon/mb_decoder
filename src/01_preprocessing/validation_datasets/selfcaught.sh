#!/bin/bash
set -e -u

## ##  ############ Console usage: bash selfcaught.sh [DS_DIR] ############ ## ##
# Self-caught (2025): the probe-caught task (task-ES, ses-2) of the self-caught #
# dataset (RESTCOG), collected locally at GIGA-CRC and published in             #
# Aragon-Daud et al., preprint. Cloned as a DataLad dataset and preprocessed    #
# with this repo's run_fmriprep.sh.                                             #
#                                                                               #
# Same layout as data/bids/mb_decoder, so downstream scripts only need the root #
# swapped. Created in DS_DIR:                                                   #
#   participants.tsv, sub-*/   raw data (only T1w, fmap + task-ES fetched)      #
#   code/run_fmriprep.sh       frozen copy of the fMRIPrep runner that was used #
#   derivatives/fmriprep/      fMRIPrep outputs (subdataset)                    #
#                                                                               #
# Distortion correction: ses-2 GRE fieldmap (acq-task phasediff, IntendedFor    #
# the ES run). fMRIPrep picks it up automatically.                              #
#                                                                               #
# The fMRIPrep call is recorded with `datalad run` (command, inputs, outputs),  #
# so it can be inspected with `git log` and re-executed with `datalad rerun`.   #
# Safe to call again: existing steps are skipped, and run_fmriprep.sh skips     #
# subjects whose output folder already exists.                                  #
# Local clone only: never push it back to the source.                           #
#################################################################################

SAMPLE="rest_cognition"
TASK="ES"
# Upstream dataset: git history on GitLab, file content in the GIGA RIA store
# (sibling ria-RESTCOG_, enabled automatically on clone; needs ssh access to
# massstorage.giga.priv until it is open access).
RAW_URL="git@ssh.gitlab.uliege.be:poc/datasets/${SAMPLE}.git"
# Optional faster source: an existing clone on this machine with the content.
# Added as an extra sibling only if present; git-annex prefers a local folder
# over the ssh RIA store, so `datalad get` copies from disk. It lives only in
# this clone's .git/config, so the dataset still points at GitLab + RIA.
LOCAL_COPY="/data/project/self_caught_mb/datasets/rawdata/RESTCOG_"
DS_DIR="${1:-/data/project/mb_decoder/data/bids/${SAMPLE}}"
RUNNER="$(cd "$(dirname "$0")/.." && pwd)/run_fmriprep.sh"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mb_decoder   # provides datalad + git-annex

# ---- 1. raw dataset (file content is fetched by step 4) -----------------------
if [ ! -e "${DS_DIR}/.git" ]; then
    datalad clone "${RAW_URL}" "${DS_DIR}"
fi
cd "${DS_DIR}"

if [ -d "${LOCAL_COPY}/.git" ] && ! git remote | grep -qx local-copy; then
    datalad siblings add -s local-copy --url "${LOCAL_COPY}"
fi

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
# --input globs are fetched by datalad before the command starts. Files are
# uncompressed .nii. What fMRIPrep reads, so what must have content:
#   - both T1w (ses-1 and ses-2): fMRIPrep builds the anatomical reference
#     from every T1w of the subject, whatever --task-id says
#   - all fieldmaps (small): sdcflows scans every fieldmap of the subject;
#     the ses-2 acq-task one is the one used for the ES run
#   - the task-ES BOLD (ses-2); the other tasks are never downloaded, and the
#     runner's --task-id keeps fMRIPrep from looking at them
# Absolute paths ({pwd}) in case the fmriprep wrapper needs them for binding.
# --output is a glob over the subdataset's *contents*: on a resumed call datalad
# then unlocks existing outputs (fmriprep rewrites dataset_description.json and
# logs/ every time); giving the subdataset path itself would not unlock them.
datalad run \
    -m "fMRIPrep 24.1.1 on ${SAMPLE}, task-${TASK}" \
    --input "sub-*/ses-*/anat/*_T1w.nii" \
    --input "sub-*/ses-*/fmap/*.nii" \
    --input "sub-*/ses-2/func/*_task-${TASK}_bold.nii" \
    --output "derivatives/fmriprep/*" \
    "bash code/run_fmriprep.sh {pwd} {pwd}/derivatives/fmriprep ${TASK}"

echo SUCCESS
