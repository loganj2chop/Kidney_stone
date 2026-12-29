# Kidney stone CT pipeline

Takes CT DICOMs, picks one non-contrast axial series per scan, segments the kidneys, and measures the stones. For patients with more than one scan, it also follows each stone over time.

Run the five folders in this order. Each has its own README with options, output details and troubleshooting.

| Step | Folder | Takes | Makes |
|---|---|---|---|
| 1 | [`get_tags`](get_tags/README.md) | DICOM folders | `tags.csv` |
| 2 | [`select_dicom`](select_dicom/README.md) | `tags.csv` | `filtered.csv`, `filter_audit.csv` |
| 3 | [`dicom_to_nifti`](dicom_to_nifti/README.md) | `filtered.csv` and the DICOMs | One `.nii.gz` per scan |
| 4 | [`segmentation`](segmentation/README.md) | The `.nii.gz` files | One `_kidney.nii.gz` mask per scan |
| 5 | [`registration_and_measurement`](registration_and_measurement/README.md) | Scans and masks | `single_numbered.csv`, `registration_numbered.csv` |

## Before you start

### 1. Name the DICOM folders correctly

Use **one top-level folder per scan**, named `<patient>-<scan number>`, with scan 1 the oldest:

```
dicoms/
├── STUDY001-1/        <-- patient STUDY001, first scan
│   ├── series_1/
│   │   ├── 0001.dcm
│   │   └── ...
│   └── series_2/
├── STUDY001-2/        <-- same patient, second scan
└── STUDY002-1/
```

**This matters most.** With one folder per patient instead, step 2 keeps only one scan per patient, and stones are never compared over time. There is no error message.

- Each series needs its own folder.
- DICOM files must end in lowercase `.dcm`.
- Do not use periods in patient IDs.

### 2. Download the segmentation model

`best_model_renamed.pth` is too large for GitHub and is shared through Box. Put it in `segmentation/networks/` and keep the name the same. **Do this before building the Docker image for step 4.**

### 3. Check your hardware

Step 4 should have an NVIDIA GPU. It runs without one, but much more slowly. The other steps use the CPU only.

## Run with Docker

### Build the images once

Run these from this folder:

```bash
docker build -t dicomtags get_tags
docker build -t select-dicom select_dicom
docker build -t dicom_to_nifti dicom_to_nifti
docker build -t kidney_segmentation segmentation
docker build -t kidney_stone_measurement registration_and_measurement
```

### Run the steps in order

Set these two folders first, using full paths. Everything the pipeline makes goes in `WORK`.

```bash
DICOMS=/path/to/dicoms
WORK=/path/to/work
mkdir -p "$WORK/nifti" "$WORK/results"
```

**Step 1. Extract the tags**

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$DICOMS:$DICOMS:ro" -v "$WORK:$WORK" \
  dicomtags "$DICOMS" "$WORK" tags.csv
```

**Step 2. Select the series**

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$WORK:/data" -e CSV=tags.csv \
  select-dicom
```

**Step 3. Convert to NIfTI**

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$DICOMS:$DICOMS:ro" -v "$WORK:$WORK" \
  dicom_to_nifti -i "$WORK/filtered.csv" -o "$WORK/nifti"
```

**Step 4. Segment the kidneys** (leave out `--gpus all` if there is no GPU)

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$WORK/nifti:/data" \
  kidney_segmentation
```

**Step 5. Measure and register** (the slowest step; safe to stop and rerun)

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e NIFTI_DIR="$WORK/nifti" -e OUTPUT_DIR="$WORK/results" \
  -v "$WORK/nifti:$WORK/nifti:ro" -v "$WORK/results:$WORK/results" \
  kidney_stone_measurement
```

## Run without Docker

Needs 64-bit Python 3.10 or newer. **Give each folder its own environment**, because they need different versions of some packages. Run this once, from this folder:

```bash
for d in get_tags select_dicom dicom_to_nifti segmentation registration_and_measurement; do
  python3 -m venv "$d/venv"
  "$d/venv/bin/pip" install --upgrade pip
  "$d/venv/bin/pip" install -r "$d/requirements.txt"
done
```

Set your two folders, using full paths:

```bash
export DICOMS=/path/to/dicoms
export WORK=/path/to/work
mkdir -p "$WORK"
```

Then run each step from this folder, checking the results in between:

```bash
# Step 1. Extract the tags
(source get_tags/venv/bin/activate && TAGS_PATH="$DICOMS" OUTPUT_PATH="$WORK" CSV_NAME=tags.csv bash get_tags/run_dicomtags.sh)

# Step 2. Select the series
(source select_dicom/venv/bin/activate && DIR="$WORK" CSV=tags.csv bash select_dicom/run_filter.sh)

# Step 3. Convert to NIfTI
(source dicom_to_nifti/venv/bin/activate && INPUT_CSV="$WORK/filtered.csv" OUTPUT_DIR="$WORK/nifti" bash dicom_to_nifti/run_dicom_to_nifti.sh)

# Step 4. Segment the kidneys
(source segmentation/venv/bin/activate && NIFTI_DIR="$WORK/nifti" bash segmentation/run_segment.sh)

# Step 5. Measure and register
(source registration_and_measurement/venv/bin/activate && NIFTI_DIR="$WORK/nifti" OUTPUT_DIR="$WORK/results" bash registration_and_measurement/run_measurement.sh)
```

## Check after each step

**Try three or four patients first**, including one with more than one scan. A failed scan usually does not stop the run, so check these before moving on:

| After step | Check |
|---|---|
| 1 | `tags.csv` has rows, and `Series Description` is filled in. |
| 2 | Read any `WARNING` lines. `filter_audit.csv` shows why each series was kept or dropped. **Confirm that a sample of the chosen series is non-contrast.** |
| 3 | The number of `.nii.gz` files matches the rows in `filtered.csv`. Review any scan the log says was converted with SimpleITK. |
| 4 | The log ends with `Segmented: X of Y`. Open a few masks over their scans. |
| 5 | Look at `single_failed.csv` and `registration_failed.csv`. |

**Contrast is the main risk.** Step 2 finds contrast from the DICOM tags. If the series descriptions and contrast tags were removed by de-identification, contrast scans can get through, and contrast in the kidney can be measured as a stone.

## Final results

These are in `$WORK/results`, with one row per stone:

- `single_numbered.csv`: patients with one scan
- `registration_numbered.csv`: patients with two or more scans

In both, **`Orthogonal` is the largest stone diameter and `Length` is the smallest**. The step 5 README explains every column.

## Patient information

`tags.csv`, `filtered.csv` and `filter_audit.csv` can contain names, IDs, dates and other details from the DICOM headers. The results contain patient IDs and file paths. Store them like the original scans, and de-identify them before sharing.

This pipeline is for research use, not for clinical decisions.