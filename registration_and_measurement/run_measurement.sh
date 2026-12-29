#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------------------------
# Edit the paths below, then run:
#   bash run_measurement.sh                all four steps
#   bash run_measurement.sh prep           make the two manifests only
#   bash run_measurement.sh single         measure single scans only
#   bash run_measurement.sh registration   register pre/post pairs only (slow)
#   bash run_measurement.sh number         number the stones only
# Safe to rerun: finished scans and pairs are skipped.
# Keep the .py files in this folder.
# -------------------------------------------------------------------
NIFTI_DIR="${NIFTI_DIR:-/yourdir/nifti}"        # NIfTIs and _kidney masks
OUTPUT_DIR="${OUTPUT_DIR:-/yourdir/results}"    # manifests and results are saved here

STEP="${1:-all}"
MANIFESTS="$OUTPUT_DIR/manifests"

# Find the .py files no matter where this is launched from
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$STEP" in
    all|prep|single|registration|number) ;;
    *) echo "ERROR: unknown step '$STEP' (use all, prep, single, registration or number)" >&2; exit 1 ;;
esac

if [[ "$STEP" == all || "$STEP" == prep ]]; then
    if [[ ! -d "$NIFTI_DIR" ]]; then
        echo "ERROR: NIfTI folder not found: $NIFTI_DIR" >&2
        exit 1
    fi
    echo "=== [1] Make manifests ==="
    python3 "$CODE/prep_manifests.py" -i "$NIFTI_DIR" -o "$MANIFESTS"
fi

if [[ "$STEP" == all || "$STEP" == single ]]; then
    echo
    echo "=== [2] Measure single scans ==="
    python3 -u "$CODE/run_single_measures.py" --input_csv "$MANIFESTS/single_scans.csv" --output_dir "$OUTPUT_DIR"
fi

if [[ "$STEP" == all || "$STEP" == registration ]]; then
    echo
    echo "=== [3] Register and measure pre/post pairs ==="
    python3 -u "$CODE/run_registration.py" --input_csv "$MANIFESTS/pre_post_pairs.csv" --output_dir "$OUTPUT_DIR"
fi

if [[ "$STEP" == all || "$STEP" == number ]]; then
    echo
    echo "=== [4] Number the stones ==="
    for name in single registration; do
        if [[ -f "$OUTPUT_DIR/${name}_measures.csv" ]]; then
            python3 "$CODE/stone_numbering.py" -i "$OUTPUT_DIR/${name}_measures.csv" -o "$OUTPUT_DIR/${name}_numbered.csv"
        else
            echo "No ${name}_measures.csv to number, skipping."
        fi
    done
fi