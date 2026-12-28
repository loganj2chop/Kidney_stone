# select_dicom

Picks one non-contrast axial CT series per subject from a CSV of DICOM tags.

| File | Purpose |
|---|---|
| `filter_dicom_csv.py` | Does the filtering. Output is one row per subject. |
| `diagnose_filters.py` | Audit only. Shows why each series was kept or dropped. Imports `filter_dicom_csv.py`, so keep both in the same folder. |
| `run_filter.sh` | Runs the audit, then the filter. |
| `requirements.txt` | Python dependency (pandas). |
| `Dockerfile`, `.dockerignore` | Container setup. CSVs are never copied into the image. |

This version is for sites where **each series has its own folder**. It is not for sites that put a whole study in one flat folder.

## Input

A CSV with **one row per `.dcm` file**. Column names must match exactly.

| Column | Used for |
|---|---|
| `subject` | Keeping one series per subject |
| `directory` | Series folder; counting slices |
| `Series Description` | Contrast, urogram, lung and axial checks |
| `Image Type` | Axial check |
| `Slice Thickness` | Picking the thinnest series |
| `Series Instance UID` | Grouping rows into series (falls back to `directory`) |
| `Protocol Name`, `Image Comments` | Extra text for the contrast, urogram and lung checks |
| `Contrast/Bolus ...`, `Contrast Flow ...`, `Requested Contrast Agent` | Contrast check |

**Fill in `Series Description` and the `Contrast/Bolus` tags if you can.** Without them the filter has little to detect contrast with, and contrast scans can end up in the output. The filter prints a `WARNING` when they are blank or missing.

A missing column does not stop the run. The check that needs it is skipped or weakened, so make sure the first five are there.

## Run without Docker

Needs Python 3.9 or newer.

1. Install pandas:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Edit `DIR` and `CSV` at the top of `run_filter.sh`. `DIR` is the folder holding the input CSV. Outputs go there too.

3. Run it:

   ```bash
   bash run_filter.sh
   ```

You can also set the paths without editing the file:

```bash
DIR=/path/to/folder CSV=tags_vumc3.csv bash run_filter.sh
```

Or run the scripts directly:

```bash
python3 diagnose_filters.py -i tags.csv -o filter_audit.csv
python3 filter_dicom_csv.py -i tags.csv -o filtered.csv
```

## Run with Docker

1. Build the image once, from this folder. Rebuild if you change a script.

   ```bash
   docker build -t select-dicom .
   ```

2. Run it. Replace `/path/to/folder` with the folder holding your CSV, and set `CSV` to its file name:

   ```bash
   docker run --rm \
     --user "$(id -u):$(id -g)" \
     -v /path/to/folder:/data \
     -e CSV=tags_vumc3.csv \
     select-dicom
   ```

`-v` makes your folder visible inside the container as `/data`. `--user` makes the output files belong to you instead of root. You do not need to edit `run_filter.sh` for Docker.

## Output

Both files are written to the input folder and **overwrite** any earlier run.

**`filtered.csv`**: one row per subject. `directory` is the series folder to convert to NIfTI.

**`filter_audit.csv`**: one row per series.

| Column | Meaning |
|---|---|
| `verdict` | `kept (output row)`, or the step that removed the series |
| `rows_dropped_by` | Rows removed at each step. A kept series still shows `not lowest thickness for subject:N`, because only one of its rows goes in the output. |
| `contrast_match`, `urogram_match`, `lung_match` | The text or tag that triggered the match |

The audit also prints any subjects that ended up with no series.

## Filter steps

1. Drop CT urogram and delayed series.
2. Drop contrast series. `W/O` alone is kept; `W & W/O` and `W/WO` are dropped.
3. Drop lung series.
4. Keep axial series only.
5. Drop rows with a missing or non-numeric slice thickness.
6. Drop folders with 3 or fewer slices.
7. Keep the thinnest series per subject.

In steps 1 to 3, one flagged row drops the whole series.

## Known limits

- **Contrast is judged from tags and text, not pixels.** A contrast series with nothing in its tags will pass. This is most likely with derived (MPR) series.
- **Placeholder text in `Contrast/Bolus Agent` counts as contrast.** If a site loses too many series, look for a repeated value in `contrast_match`.
- **"Without" overrides contrast words across all text fields.** If the protocol says `W/O` but the series says `VENOUS`, it is kept. Check audit rows marked `OVERRIDDEN`.
- **Axial is judged from `Image Type` and `Series Description`.** An axial MPR with neither word in its tags is dropped as `non-axial`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `input CSV not found` | Check `DIR` and `CSV`. With Docker, check the folder given to `-v`. |
| `Permission denied` writing output | Your user needs write access to the folder. |
| `No module named 'filter_dicom_csv'` | Put both `.py` files in the same folder. |
| Every series dropped as `<= 3 slices` | The CSV has one row per series; it needs one row per `.dcm`. |