#!/bin/bash
# Run this on your LOCAL computer (where the browser downloads the ICA
# selections from the reports). It finds the
#   sub-XXX_task-YYY_desc-fmriClean_eeg_epo-ica.json
# files in the download folder, renames browser duplicates such as
# "... (1).json" to the expected name (the newest one wins), uploads each to
# its subject folder on the server, and moves the uploaded files to
# <download folder>/ica_json_uploaded so they are not sent twice.
#
# Usage: ./sync_ica_json.sh [-n] [-a] [ssh_host] [download_folder]
#   -n               dry run: only print what would be done
#   -a               autoreject pipeline: *_desc-fmriCleanAR_* files, uploaded
#                    to derivatives/eeg_autoreject (default: the manual
#                    pipeline, *_desc-fmriClean_* to derivatives/eeg_cleaner)
#   ssh_host         default: kronos
#   download_folder  default: ~/Downloads
#
# Afterwards, on the server run 7_extract_ica_json.sh and 8_apply_ica.py
# (autoreject: eeg_autoreject/4_extract_ica_json.sh and
# eeg_autoreject/5_apply_ica_autoreject.py).

DRY=0
DERIV=eeg_cleaner
DESC=fmriClean
while [ "$1" == "-n" ] || [ "$1" == "-a" ]; do
    if [ "$1" == "-n" ]; then
        DRY=1
    else
        DERIV=eeg_autoreject
        DESC=fmriCleanAR
    fi
    shift
done
HOST=${1:-kronos}
DOWNLOADS=${2:-$HOME/Downloads}
DEST=/data/project/mb_decoder/data/bids/mb_decoder/derivatives/${DERIV}
DONE_DIR="$DOWNLOADS/ica_json_uploaded"
# the _eeg right after the desc keeps fmriClean from matching fmriCleanAR
PATTERN="sub-[0-9]+_task-[A-Za-z0-9]+_desc-${DESC}_eeg_epo-ica"

seen=" "
# newest first, so for duplicates the most recent export is uploaded
ls -t "$DOWNLOADS" | grep -E "^${PATTERN}.*\.json$" | while read -r fname; do
    base=$(echo "$fname" | grep -oE "^${PATTERN}")
    sub=${base%%_*}
    target="${base}.json"
    src="$DOWNLOADS/$fname"

    if [[ "$seen" == *" $target "* ]]; then
        echo "Older duplicate, not uploaded: $fname"
    elif ! grep -q '"reject"' "$src"; then
        echo "Not a valid ICA selection (no \"reject\" key), skipping: $fname"
        continue
    else
        seen="$seen$target "
        echo "$fname -> $HOST:$DEST/$sub/eeg/$target  ($(cat "$src"))"
        if [ $DRY -eq 0 ]; then
            rsync -a "$src" "$HOST:$DEST/$sub/eeg/$target" || {
                echo "  Upload failed, keeping $fname"
                continue
            }
        fi
    fi
    if [ $DRY -eq 0 ]; then
        mkdir -p "$DONE_DIR"
        mv "$src" "$DONE_DIR/"
    fi
done
