#!/bin/bash
set -e -u

## ##  ########## Console usage: bash drop_raw.sh DS_DIR [--force] ########### ## ##
# Free disk space after fMRIPrep: drop the local content of the raw images of a #
# validation dataset created by vancalster2017.sh, selfcaught.sh or             #
# stockholmsleepy.sh (e.g. /data/project/mb_decoder/data/bids/ds000201).        #
#                                                                               #
# - Only the raw dataset's annexed files (sub-*/: NIfTIs) are dropped; files in #
#   git (JSON sidecars, events.tsv, participants.tsv) stay.                     #
# - derivatives/fmriprep is a subdataset and is NOT touched (drop is not        #
#   recursive).                                                                 #
# - Safe: datalad only drops a file after verifying that its source (OpenNeuro, #
#   the GIGA RIA store) still has it. Get it back with `datalad get <path>`;    #
#   `datalad rerun` re-fetches its inputs by itself.                            #
# - Refuses while some subjects have no fMRIPrep report (sub-*.html), since     #
#   re-running them would download the data again. --force drops anyway.       #
#################################################################################

DS_DIR="${1:?usage: bash drop_raw.sh DS_DIR [--force]}"
FORCE="${2:-}"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mb_decoder   # provides datalad + git-annex

cd "${DS_DIR}"

# ---- 1. check fMRIPrep finished for every subject -----------------------------
missing=()
for s in sub-*/; do
    s="${s%/}"
    [ -f "derivatives/fmriprep/${s}.html" ] || missing+=("$s")
done
n_sub=$(ls -d sub-*/ | wc -l)
echo "fMRIPrep reports: $(( n_sub - ${#missing[@]} ))/${n_sub} subjects"
if [ "${#missing[@]}" -gt 0 ]; then
    echo "Without report: ${missing[*]}"
    if [ "${FORCE}" != "--force" ]; then
        echo "Not dropping. Check these subjects, or pass --force to drop anyway."
        exit 1
    fi
fi

# ---- 2. drop -------------------------------------------------------------------
echo "Local raw content before: $(du -sLh sub-* 2>/dev/null | awk '{print $1}' | paste -sd+ | sed 's/+/ + /g' | cut -c1-60)..."
datalad drop -d . --what filecontent sub-*
echo "Disk used by the dataset now:"
du -sh .git/annex derivatives 2>/dev/null
echo SUCCESS
