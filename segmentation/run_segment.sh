#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------------------------
# Edit the path below, then run:   bash run_segment.sh
# Keep the .py files and the networks folder in this folder.
# (Docker uses this same script and sets NIFTI_DIR=/data itself.)
# -------------------------------------------------------------------
NIFTI_DIR="${NIFTI_DIR:-/yourdir/nifti}"    # .nii.gz files; masks are saved here too

TO_SEGMENT="$NIFTI_DIR/to_segment.csv"

# Find the .py files no matter where this is launched from
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -d "$NIFTI_DIR" ]]; then
    echo "ERROR: NIfTI folder not found: $NIFTI_DIR" >&2
    exit 1
fi
for f in best_model_renamed.pth modality_embeddings.pkl; do
    if [[ ! -f "$CODE/networks/$f" ]]; then
        echo "ERROR: missing model file: $CODE/networks/$f" >&2
        exit 1
    fi
done

echo "=== [1] List NIfTIs ==="
python3 "$CODE/prep_to_segment.py" -i "$NIFTI_DIR" -o "$TO_SEGMENT"

echo
echo "=== [2] Segment kidneys ==="
python3 -u "$CODE/to_segment.py" -i "$TO_SEGMENT" "$@"