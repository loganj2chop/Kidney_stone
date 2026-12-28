# dicom_to_nifti

Converts one DICOM series per subject to NIfTI (`<subject>.nii.gz`). It uses `dicom2nifti` first and falls back to SimpleITK if that fails.

This is step 3 of 3: `dicomtags` → `select_dicom` → `dicom_to_nifti`.

| File | Purpose |
|---|---|
| `dicom_to_nifti.py` | Does the conversion |
| `run_dicom_to_nifti.sh` | Runs it without Docker |
| `requirements.txt` | Python dependencies, pinned to tested versions |
| `Dockerfile`, `.dockerignore` | Container setup. DICOMs, NIfTIs and CSVs are never copied into the image. |

## Input

A CSV with one row per subject, normally `filtered.csv` from `select_dicom`. Two columns are used:

| Column | Meaning |
|---|---|
| `subject` | Used as the output file name, so it must be unique. A repeated subject overwrites the earlier file. |
| `directory` | Full path to the folder holding that series' DICOM files. It should contain **one series only**. |

## Run without Docker

Needs 64-bit Python 3.10 or newer.

1. Install the dependencies:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Edit `INPUT_CSV` and `OUTPUT_DIR` at the top of `run_dicom_to_nifti.sh`.

3. Run it:

   ```bash
   bash run_dicom_to_nifti.sh
   ```

Or run the script directly:

```bash
python3 dicom_to_nifti.py -i /path/to/filtered.csv -o /path/to/nifti
```

## Run with Docker

1. Build the image once, from this folder. The `.` at the end is required.

   ```bash
   docker build -t dicom_to_nifti .
   ```

2. Set your three folders (full paths) and run:

   ```bash
   CSV_DIR=/path/to/csv_folder      # folder holding filtered.csv
   DICOMS=/path/to/dicoms           # same DICOM folder used for dicomtags
   OUTPUT=/path/to/nifti
   mkdir -p "$OUTPUT"

   docker run --rm \
     --user "$(id -u):$(id -g)" \
     -v "$CSV_DIR:$CSV_DIR:ro" \
     -v "$DICOMS:$DICOMS:ro" \
     -v "$OUTPUT:$OUTPUT" \
     dicom_to_nifti -i "$CSV_DIR/filtered.csv" -o "$OUTPUT"
   ```

**The DICOM folder must be mounted at the same path that appears in the CSV's `directory` column.** The container looks for exactly those paths. If the column says `/data/ct/subject_001/series_1`, use `DICOMS=/data/ct`.

## Check the results

One failed subject does not stop the run, and the command still finishes normally. Save the log and search it:

```bash
bash run_dicom_to_nifti.sh 2>&1 | tee convert.log
grep -E "Error converting|conversion failed" convert.log
```

| Message | Meaning |
|---|---|
| `Converted and saved` | Converted by `dicom2nifti`. |
| `Error converting`, then `Successfully converted with SimpleITK` | The fallback was used. **Review this scan before using it.** |
| `SimpleITK conversion failed` | No NIfTI was made for this subject. |

Why fallback scans need review:

- **Missing slices** (`SLICE_INCREMENT_INCONSISTENT`): the scan is still written, but the gap is spread across all slices. Slice spacing and any size or volume measured from it will be wrong.
- **More than one series in the folder:** only one is converted, and it may not be the one you want.

## If the Docker build fails

| Problem | Fix |
|---|---|
| `No matching distribution found` | No prebuilt package for this Python version or processor. Keep `python:3.11-slim` as the base; Alpine images do not work. Intel/AMD and ARM (Apple Silicon) are both supported. |
| Same error on another processor type | Add `--platform linux/amd64` to both `docker build` and `docker run`. |
| Timeout or connection error during `pip install` | Often a hospital proxy. Add `--build-arg HTTP_PROXY=http://proxy:port --build-arg HTTPS_PROXY=http://proxy:port`. |
| `CERTIFICATE_VERIFY_FAILED` | The network inspects secure traffic. Ask IT for the CA certificate and add it to the image. |
| `requires at least 1 argument` | The `.` at the end of `docker build` is missing. |

## If the run fails

| Problem | Fix |
|---|---|
| `No such file or directory` for every subject in Docker | The DICOM mount does not match the `directory` column. See above. |
| `Permission denied` | Your user needs read access to the DICOMs and write access to the output folder. |
| Compressed DICOMs fail | GDCM is included and handles most types. Check the error for the transfer syntax. |