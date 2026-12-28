# dicomtags

Reads every `.dcm` file under a folder and saves the DICOM tags to a CSV, with one row per file. The CSV is the input for `select_dicom`.

| File | Purpose |
|---|---|
| `dicomtags.py` | Extracts the tags |
| `run_dicomtags.sh` | Runs it without Docker |
| `requirements.txt` | Python dependencies (pandas, pydicom) |
| `Dockerfile`, `.dockerignore` | Container setup. DICOMs and CSVs are never copied into the image. |

> **The CSV contains patient information.** Any names, IDs, birth dates and accession numbers in the DICOM headers are copied into it. Store it like the DICOMs, and de-identify it before sharing.

## Input

One folder per subject, with one folder per series inside:

```
dicoms/
├── subject_001/
│   ├── series_1/
│   │   ├── 0001.dcm
│   │   └── 0002.dcm
│   └── series_2/
└── subject_002/
```

- The first folder level becomes the `subject` column. Deeper levels in between, such as a study folder, are fine.
- Only files ending in lowercase `.dcm` are read.

## Run without Docker

1. Install the dependencies:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Edit `TAGS_PATH`, `OUTPUT_PATH` and `CSV_NAME` at the top of `run_dicomtags.sh`.

3. Run it:

   ```bash
   bash run_dicomtags.sh
   ```

Or run the script directly. It takes three arguments: DICOM folder, output folder, CSV name.

```bash
python3 dicomtags.py /path/to/dicoms /path/to/output tags.csv
```

## Run with Docker

1. Build the image once, from this folder. The `.` at the end is required.

   ```bash
   docker build -t dicomtags .
   ```

2. Set your two folders (full paths) and run:

   ```bash
   DICOMS=/path/to/dicoms
   OUTPUT=/path/to/output
   mkdir -p "$OUTPUT"

   docker run --rm \
     --user "$(id -u):$(id -g)" \
     -v "$DICOMS:$DICOMS:ro" \
     -v "$OUTPUT:$OUTPUT" \
     dicomtags "$DICOMS" "$OUTPUT" tags.csv
   ```

Each folder is mounted at the same path inside the container, so the `directory` column holds real paths on your computer. `:ro` makes the DICOM folder read-only. `--user` makes the CSV belong to you instead of root.

## Output

A CSV with `subject`, `file_name`, `directory` and one column for each DICOM tag found. Running it again with the same name **overwrites** the old CSV.

- Text and decimal values keep their quotes, for example `'3.0'`. `select_dicom` handles this.
- Tags pydicom does not recognize, such as private vendor tags, share one empty `Privatetag` column.
- Add `--get_shape` to the end of the command to include the image dimensions. It is slower, and compressed DICOMs may need extra packages.

## Next step

Put the CSV through `select_dicom`:

```bash
DIR=/path/to/output CSV=tags.csv bash run_filter.sh
```

It works best when `Series Description` and the `Contrast/Bolus` tags are filled in. If de-identification removed them, contrast scans may not be caught.

## Troubleshooting

| Problem | Fix |
|---|---|
| CSV is empty | No `.dcm` files were found. Check the path and the file extension. |
| `InvalidDicomError` | A `.dcm` file is not a valid DICOM. This stops the run, so move that file out and run again. |
| `DICOM folder not found` | Check `TAGS_PATH`. |
| `Permission denied` writing the CSV | Your user needs write access to the output folder. |