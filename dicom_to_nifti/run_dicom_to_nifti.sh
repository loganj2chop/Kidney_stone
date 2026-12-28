#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------------------------
# Edit the paths below, then run:   bash run_dicom_to_nifti.sh
# Keep dicom_to_nifti.py in this folder.
# -------------------------------------------------------------------
INPUT_CSV="${INPUT_CSV:-/yourdir/filtered.csv}"    # output of select_dicom
OUTPUT_DIR="${OUTPUT_DIR:-/yourdir/nifti}"         # where the NIfTIs are saved

# Find dicom_to_nifti.py no matter where this is launched from
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "$INPUT_CSV" ]]; then
    echo "ERROR: input CSV not found: $INPUT_CSV" >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR"

python3 "$CODE/dicom_to_nifti.py" -i "$INPUT_CSV" -o "$OUTPUT_DIR"

echo
echo "NIfTI files in $OUTPUT_DIR: $(find "$OUTPUT_DIR" -maxdepth 1 -name '*.nii.gz' | wc -l)"