#!/bin/bash
# Autoreject pipeline, step 3: ICA reports (same tool as the manual
# pipeline, on derivatives/eeg_autoreject).
# Usage: bash 3_create_ica_report.sh DB_PATH [--subject sub-001 sub-003 ...]
# Select the components in the browser, then on your local computer:
#   ./sync_ica_json.sh -a
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EEG_DERIV=eeg_autoreject bash "${SCRIPT_DIR}/../6_create_ica_report.sh" "$@"
