# segmentation

Segments the left and right kidneys on CT and saves a mask next to each scan.

This is step 4 of 4: `dicomtags` → `select_dicom` → `dicom_to_nifti` → `segmentation`.

| File | Purpose |
|---|---|
| `prep_to_segment.py` | Lists the NIfTIs in a folder and writes `to_segment.csv` |
| `to_segment.py` | Runs the segmentation on every scan in that CSV |
| `class_Segment_Kidneys.py` | Preprocessing, model and mask saving. Called by `to_segment.py`. |
| `networks/` | Model code, `best_model_renamed.pth` and `modality_embeddings.pkl` |
| `run_segment.sh` | Runs both steps. Used with and without Docker. |
| `requirements.txt` | Python dependencies |
| `Dockerfile`, `.dockerignore` | Container setup. Scans, masks and CSVs are never copied into the image. |

## Before you start

- **`networks/` must be in this folder**, laid out like this:

  ```
  segmentation/
  ├── class_Segment_Kidneys.py
  ├── ...
  └── networks/
      ├── best_model_renamed.pth
      ├── modality_embeddings.pkl
      ├── vit_seg_configs.py
      ├── vit_seg_modeling.py
      └── (any other model code)
  ```

- **An NVIDIA GPU is strongly recommended.** Without one it runs on the CPU, which is much slower.
- **Use non-contrast CT.** Input files must end in `.nii.gz` and sit directly in one folder, as `dicom_to_nifti` saves them. Subfolders are not searched.

## Run without Docker

Needs 64-bit Python 3.10 or newer.

1. Install the dependencies (several GB, because of PyTorch):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Check that the GPU is visible. This should print `True`:

   ```bash
   python3 -c "import torch; print(torch.cuda.is_available())"
   ```

3. Edit `NIFTI_DIR` at the top of `run_segment.sh`, then run it:

   ```bash
   bash run_segment.sh
   ```

Or run the two steps yourself:

```bash
python3 prep_to_segment.py -i /path/to/nifti -o to_segment.csv
python3 to_segment.py -i to_segment.csv
```

## Run with Docker

1. Build the image once, from this folder. The `.` at the end is required. The model is copied into the image, so rebuild if it changes.

   ```bash
   docker build -t kidney_segmentation .
   ```

2. Run it on the folder holding your NIfTIs:

   ```bash
   docker run --rm --gpus all \
     --user "$(id -u):$(id -g)" \
     -v /path/to/nifti:/data \
     kidney_segmentation
   ```

`--gpus all` needs an NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host. To run on the CPU, leave out `--gpus all`.

Do not mount the folder read-only: the masks are saved in it.

## Output

For each `scan.nii.gz`, a mask named `scan_kidney.nii.gz` is saved in the same folder, on the same grid as the scan.

| Mask value | Meaning |
|---|---|
| 0 | Background |
| 1 | **Left** kidney |
| 2 | **Right** kidney |

`to_segment.csv` is also written there. Running again skips the masks as input, but re-segments every scan and **overwrites** the old masks.

The log ends with a count and a list of any scans that failed. One failed scan does not stop the rest. A scan that ran is not necessarily segmented correctly, so review the masks before using them.

## Options

Add these to the end of `bash run_segment.sh` or `docker run ... kidney_segmentation`:

| Option | Default | Use |
|---|---|---|
| `--val_batch_size` | 2 | Set to 1 if the GPU runs out of memory. Raise it to go faster on a large GPU. |
| `--reload_path` | `networks/best_model_renamed.pth` | Use a different checkpoint. |

Leave `--common_spacing`, `--input_size`, `--clip_lower` and `--clip_upper` alone unless the model was retrained with other values.

## Troubleshooting

| Problem | Fix |
|---|---|
| `missing model file` | Put the `.pth` and `.pkl` files in `networks/`. In Docker, rebuild the image. |
| `No module named ...` | The model code needs another package. Add it to `requirements.txt` and reinstall or rebuild. |
| `CUDA out of memory` | Add `--val_batch_size 1`. |
| `could not select device driver ... gpu` | The NVIDIA Container Toolkit is not installed on the host. |
| Very slow | It is probably on the CPU. Run the GPU check above. |
| GPU not used even with `--gpus all` | The NVIDIA driver may be too old for CUDA 12.6, or the GPU too new (RTX 50 series needs a CUDA 12.8 build of PyTorch). |
| `Permission denied` | Your user needs write access to the NIfTI folder. |
| Build runs out of space or times out | PyTorch is a multi-GB download. Free up disk space. Behind a hospital proxy, add `--build-arg HTTP_PROXY=http://proxy:port --build-arg HTTPS_PROXY=http://proxy:port`. |