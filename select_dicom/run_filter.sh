#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------------------------
# Edit the paths below, then run:   bash run_filter.sh
# Keep filter_dicom_csv.py and diagnose_filters.py in this folder.
# (Docker uses this same script and sets DIR=/data itself.)
# -------------------------------------------------------------------
DIR="${DIR:-/mnt/isilon/dbhi_external_imaging/kidneystonecenter/vander_git/stones_git/select_dicom}"
CSV="${CSV:-tags.csv}"

INPUT="$DIR/$CSV"
OUT_AUDIT="$DIR/filter_audit.csv"
OUT_FILTERED="$DIR/filtered.csv"

# Find the .py files no matter where this is launched from
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "$INPUT" ]]; then
    echo "ERROR: input CSV not found: $INPUT" >&2
    exit 1
fi

echo "=== [1] Filter audit ==="
python3 "$CODE/diagnose_filters.py" -i "$INPUT" -o "$OUT_AUDIT"

echo
echo "=== [2] Filter ==="
python3 "$CODE/filter_dicom_csv.py" -i "$INPUT" -o "$OUT_FILTERED"

echo
echo "Filter audit:    $OUT_AUDIT    <-- WHY each series was dropped"
echo "Filtered output: $OUT_FILTERED"