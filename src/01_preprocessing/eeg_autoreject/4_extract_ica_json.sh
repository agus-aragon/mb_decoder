#!/bin/bash
# Autoreject pipeline, step 4: read the uploaded component selections into
# eeg_cleaner.json (same tool as the manual pipeline, on
# derivatives/eeg_autoreject).
# Usage: bash 4_extract_ica_json.sh DB_PATH [--subject sub-001 sub-003 ...]
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EEG_DERIV=eeg_autoreject bash "${SCRIPT_DIR}/../7_extract_ica_json.sh" "$@"
