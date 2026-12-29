# registration_and_measurement

Finds and measures kidney stones on non-contrast CT. For patients with more than one scan, it also registers each scan to the next one and follows each stone over time.

This is step 5 of 5: `dicomtags` → `select_dicom` → `dicom_to_nifti` → `segmentation` → `registration_and_measurement`.

## What it does

One command runs four steps:

| Step | Script | What happens |
|---|---|---|
| 1. `prep` | `prep_manifests.py` | Sorts patients into single scans and pre/post pairs |
| 2. `single` | `run_single_measures.py`, `kidney_stone_measures.py` | Measures the stones in each single scan |
| 3. `registration` | `run_registration.py`, `kidney_stone_reg.py` | Registers each pair and measures the stones in both scans. **This is the slow step.** |
| 4. `number` | `stone_numbering.py` | Gives each stone a number (L1, L2, R1) and keeps it across scans |

A patient with three scans has two pairs: 1 to 2, and 2 to 3. No GPU is needed.

## Input

One folder holding each scan and its kidney mask from the `segmentation` step:

```
nifti/
├── STUDY001-1.nii.gz
├── STUDY001-1_kidney.nii.gz
├── STUDY001-2.nii.gz
├── STUDY001-2_kidney.nii.gz
├── STUDY002-1.nii.gz
└── STUDY002-1_kidney.nii.gz
```

**File names decide which scans belong to the same patient**, so they must follow this pattern:

- `<patient>-<scan number>.nii.gz` or `<patient>-<scan number>_<anything>.nii.gz`
- Number the scans in date order: 1 is the oldest.
- Keep one file per scan number.
- Do not use periods in the patient ID.

The names come from the DICOM folder names in the first step. **Use one top-level DICOM folder per scan** (`STUDY001-1`, `STUDY001-2`), not one per patient. Otherwise `select_dicom` keeps only one scan per patient.

In the masks, 1 is the left kidney and 2 is the right.

## Run without Docker

Needs 64-bit Python 3.10 or newer.

1. Install the dependencies:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Edit `NIFTI_DIR` and `OUTPUT_DIR` at the top of `run_measurement.sh`. Use a separate folder for the output.

3. Make the manifests and check the counts and warnings:

   ```bash
   bash run_measurement.sh prep
   ```

4. Run everything:

   ```bash
   bash run_measurement.sh
   ```

You can also set the paths without editing the file:

```bash
NIFTI_DIR=/path/to/nifti OUTPUT_DIR=/path/to/results bash run_measurement.sh
```

## Run with Docker

1. Build the image once, from this folder. The `.` at the end is required.

   ```bash
   docker build -t kidney_stone_measurement .
   ```

2. Set your two folders (full paths) and run:

   ```bash
   NIFTI_DIR=/path/to/nifti
   OUTPUT_DIR=/path/to/results
   mkdir -p "$OUTPUT_DIR"

   docker run --rm \
     --user "$(id -u):$(id -g)" \
     -e NIFTI_DIR="$NIFTI_DIR" \
     -e OUTPUT_DIR="$OUTPUT_DIR" \
     -v "$NIFTI_DIR:$NIFTI_DIR:ro" \
     -v "$OUTPUT_DIR:$OUTPUT_DIR" \
     kidney_stone_measurement
   ```

To run one step, add its name to the end: `prep`, `single`, `registration` or `number`.

## Long runs

- **Try two or three patients first**, including one with more than one scan. The log shows how many seconds each scan and pair took. Multiply by the counts from `prep` to estimate the full run.
- **It is safe to stop and restart.** Each result is saved as it finishes, and running the same command again skips what is done.
- **After changing a scan, a mask or a setting, use a new output folder.** Otherwise the old results are kept.
- A single scan is stopped after 10 minutes and a pair after 60, and listed as failed. To allow more time for pairs:

  ```bash
  python3 run_registration.py --input_csv /path/to/results/manifests/pre_post_pairs.csv --output_dir /path/to/results --timeout 7200
  ```

  Then run `bash run_measurement.sh number`.

## Output

| File | Contents |
|---|---|
| **`single_numbered.csv`** | **Final results for patients with one scan** |
| **`registration_numbered.csv`** | **Final results for patients with two or more scans** |
| `single_failed.csv`, `registration_failed.csv` | Scans and pairs with no result, and why. **Check these after every run.** |
| `single_measures.csv`, `registration_measures.csv` | The same results before stone numbers are added |
| `manifests/` | The two lists made by `prep` |
| `per_scan_single/`, `per_pair_registration/` | One CSV per scan or pair, used for restarting |

The output contains patient IDs and file paths, so store it like the scans.

### Columns

There is one row per stone. A kidney with no stones has one row with blank measurements. In the pairs table, columns starting with `pre_` are from the earlier scan and `post_` from the later one.

| Column | Meaning |
|---|---|
| `study_id` | Patient and scan number. For pairs, this is the earlier scan. |
| `stone_number` | L1, L2, R1 and so on. The same number means the same stone in that patient. |
| `stone_label` | Pairs only. See below. |
| `Volume (mm^3)` | Stone volume |
| `Orthogonal`, `Width`, `Length` | Stone diameters in mm, from a fitted ellipsoid. **`Orthogonal` is the largest and `Length` is the smallest.** |
| `Centroid`, `Pre_Centroid`, `Post_Centroid` | Stone center in mm, in that scan's own coordinates |
| `SI_quantile` | Height in the kidney: 0 is the bottom, 1 is the top |
| `LR_quantile` | Side-to-side position in the kidney: 0 is toward the patient's right, 1 toward the left |
| `Intensity ...` | Stone brightness in HU. Single scans only. |

| `stone_label` | Meaning |
|---|---|
| `Stone` | Found in both scans |
| `New Stone` | Found only in the later scan |
| `Stone Loss` | Found only in the earlier scan |
| `No Stone` | No stones in that kidney in either scan |

## Before using the results

- **Check for contrast.** Contrast in the kidney can be measured as a stone. Use non-contrast scans only.
- **Check the kidney masks.** Stones outside the mask are not measured. If a kidney is missing from one mask in a pair, its stones are labeled `Stone Loss` or `New Stone`, even though nothing may have changed.
- **A missing kidney can look like a kidney with no stones** in the single-scan table. Both have one blank row.
- Objects under 8 mm³ are ignored, and long, thin or stent-like objects are removed.

## Troubleshooting

| Problem | Fix |
|---|---|
| `NIfTI folder not found` | Check `NIFTI_DIR`. With Docker, check that both `-e` and `-v` are set. |
| `file name does not match` | That scan is left out. Rename it to the pattern above and run again. |
| `no _kidney.nii.gz mask found` | Run the `segmentation` step for that scan. |
| `more than one file for the same scan number` | Keep one. Otherwise they are treated as two visits. |
| `scan numbers are missing` | A scan may have been lost in an earlier step. This is only a warning. |
| `TIMEOUT` in a failed file | Allow more time, as shown above. |
| `exited with code` in a failed file | The scan crashed, often from low memory. Run again with more memory. |
| `missing pair, stone numbers restart` | A pair failed in the middle of a patient's scans. Fix that pair, then run again. |
| `Permission denied` | Your user needs write access to the output folder. |