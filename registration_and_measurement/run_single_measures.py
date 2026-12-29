#!/usr/bin/env python3
"""
run_single_measures.py

Pipeline:
1. Load manifest from CSV (requires 'file' column)
2. Run KidneystoneMeasures per study in an isolated subprocess
   so hard crashes (SIGFPE, segfaults, SimpleITK core dumps) only
   kill that one worker and the job continues.
3. Save one CSV per scan as soon as it finishes. A rerun skips scans
   that already have one, so a stopped job can be restarted.
4. Always insert rows for both lateralities,
   filling with None if no stones detected on that side
5. Combine everything into one CSV at the end

Output (in --output_dir):
  single_measures.csv   all scans, one row per stone per kidney
  single_failed.csv     scans with no result, and why
  per_scan_single/      one CSV per scan

Usage:
  python run_single_measures.py \
    --input_csv manifests/single_scans.csv \
    --output_dir results
"""

import argparse
import logging
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from multiprocessing import Process, Queue

import pandas as pd
from kidney_stone_measures import KidneystoneMeasures


# ────────────────────────────────────────────────────────────────
# Output helpers
# ────────────────────────────────────────────────────────────────
def scan_id(path: str) -> str:
    """STUDY-1 from STUDY-1.nii.gz or STUDY-1_anything.nii.gz"""
    name = Path(path).name
    match = re.match(r"^(.*?-\d+)(?:_|\.nii\.gz$)", name)
    return match.group(1) if match else name.replace(".nii.gz", "")


def save_csv(df: pd.DataFrame, path: Path):
    """Write to a temporary name first, so a half-written file never looks finished."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ────────────────────────────────────────────────────────────────
# Worker — runs in a child process so crashes don't kill the job
# ────────────────────────────────────────────────────────────────
def _worker(file_path: str, nsigma: float,
            boundary_buffer_mm: float,
            stent_outside_fraction: float,
            stent_intensity_connect_sigma: float,
            queue: Queue):
    """
    Runs KidneystoneMeasures.run() in an isolated process.
    Puts either a DataFrame or an Exception into the queue.
    """
    try:
        runner = KidneystoneMeasures(
            boundary_buffer_mm=boundary_buffer_mm,
            stent_outside_fraction=stent_outside_fraction,
            stent_intensity_connect_sigma=stent_intensity_connect_sigma,
        )
        # run() also writes its own CSV; send that copy to a temporary folder
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = runner.run(
                input_file=file_path,
                output_folder=tmp_dir,
                nsigma=nsigma,
            )
        queue.put(result)
    except Exception as e:
        queue.put(e)


def run_in_subprocess(file_path: str, nsigma: float,
                      boundary_buffer_mm: float,
                      stent_outside_fraction: float,
                      stent_intensity_connect_sigma: float,
                      timeout: int = 600):
    """
    Spawns a child process to run one study.
    Returns (DataFrame | None, error_string | None).
    """
    queue = Queue()
    p = Process(
        target=_worker,
        args=(file_path, nsigma,
              boundary_buffer_mm,
              stent_outside_fraction,
              stent_intensity_connect_sigma,
              queue),
        daemon=True,
    )
    p.start()
    p.join(timeout=timeout)

    # ── Hard crash (SIGFPE, segfault, OOM, etc.) ─────────────────────
    if p.is_alive():
        p.terminate()
        p.join()
        return None, f"TIMEOUT after {timeout}s"

    if p.exitcode != 0:
        return None, f"Child process exited with code {p.exitcode}"

    if queue.empty():
        return None, "Child process exited cleanly but returned no result"

    result = queue.get()

    if isinstance(result, Exception):
        return None, f"{type(result).__name__}: {result}"

    return result, None


# ────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Manifest CSV with 'file' column")
    parser.add_argument("--output_dir", required=True, help="Folder for the output CSVs")
    parser.add_argument("--nsigma",    type=float, default=4.0)
    parser.add_argument("--boundary_buffer_mm",            type=float, default=0.0)
    parser.add_argument("--stent_outside_fraction",        type=float, default=0.2)
    parser.add_argument("--stent_intensity_connect_sigma", type=float, default=2.0)
    parser.add_argument("--timeout",   type=int,   default=600,
                        help="Per-study timeout in seconds (default: 600)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo scans that already have a result")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    logger = logging.getLogger("run_single_measures")

    # ────────────────────────────
    # Load Manifest CSV
    # ────────────────────────────
    manifest_path = Path(args.input_csv)
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}")
        sys.exit(1)

    df = pd.read_csv(manifest_path)
    if "file" not in df.columns:
        logger.error(f"Manifest must have a 'file' column. Found: {list(df.columns)}")
        sys.exit(1)

    logger.info(f"Loaded {len(df)} rows from {manifest_path}")

    # ────────────────────────────
    # Setup Output Folder
    # ────────────────────────────
    output_dir = Path(args.output_dir)
    per_scan_dir = output_dir / "per_scan_single"
    per_scan_dir.mkdir(parents=True, exist_ok=True)

    total  = len(df)
    n_ok   = 0
    n_done = 0
    failed    = []   # scans with no result, and why
    csv_files = []   # per-scan CSVs to combine at the end

    # ────────────────────────────
    # Process Each Study
    # ────────────────────────────
    for i, row in df.iterrows():

        file_path = str(row["file"]).strip()

        if not file_path:
            logger.warning(f"[{i+1}/{total}] SKIP — empty path")
            failed.append({"file": file_path, "reason": "empty path"})
            continue

        if not Path(file_path).exists():
            logger.warning(f"[{i+1}/{total}] SKIP — file not found: {file_path}")
            failed.append({"file": file_path, "reason": "file not found"})
            continue

        kidney_path = file_path.replace(".nii.gz", "_kidney.nii.gz")
        if not Path(kidney_path).exists():
            logger.warning(f"[{i+1}/{total}] SKIP — kidney mask not found: {kidney_path}")
            failed.append({"file": file_path, "reason": "kidney mask not found"})
            continue

        study_id = scan_id(file_path)
        out_csv  = per_scan_dir / f"{Path(file_path).name.replace('.nii.gz', '')}.csv"

        if out_csv in csv_files:
            logger.warning(f"[{i+1}/{total}] SKIP — same file name as an earlier scan: {file_path}")
            failed.append({"file": file_path, "reason": "same file name as an earlier scan"})
            continue

        if out_csv.exists() and not args.overwrite:
            logger.info(f"[{i+1}/{total}] ALREADY DONE {study_id}")
            csv_files.append(out_csv)
            n_done += 1
            continue

        logger.info(f"[{i+1}/{total}] RUN file={file_path}")
        start = time.time()

        # ── Run in isolated child process ─────────────────────────────
        result, err = run_in_subprocess(
            file_path=file_path,
            nsigma=args.nsigma,
            boundary_buffer_mm=args.boundary_buffer_mm,
            stent_outside_fraction=args.stent_outside_fraction,
            stent_intensity_connect_sigma=args.stent_intensity_connect_sigma,
            timeout=args.timeout,
        )

        if err is not None:
            logger.error(f"[{i+1}/{total}] CRASH — {err}")
            failed.append({"file": file_path, "reason": err})
            continue

        try:
            # ── No stones detected at all ─────────────────────────────
            if result is None or result.empty:
                logger.warning(f"[{i+1}/{total}] No stones detected — inserting empty rows for both sides.")
                result = pd.DataFrame([
                    {"study_id": study_id, "laterality": "Left",  "file": file_path},
                    {"study_id": study_id, "laterality": "Right", "file": file_path},
                ])
            else:
                result = result.copy()
                result["file"] = file_path
                result["study_id"] = study_id

                # ── Fill missing laterality with empty row ────────────
                for side in ["Left", "Right"]:
                    if side not in result["laterality"].values:
                        logger.warning(
                            f"[{i+1}/{total}] No stones on {side} side — inserting empty row.")
                        result = pd.concat([result, pd.DataFrame([{
                            "study_id":   study_id,
                            "laterality": side,
                            "file":       file_path,
                        }])], ignore_index=True)

            # ── Save immediately ──────────────────────────────────────
            save_csv(result, out_csv)
            csv_files.append(out_csv)
            n_ok += 1
            logger.info(f"[{i+1}/{total}] OK rows={len(result)} in {time.time() - start:.0f}s — saved")

        except Exception as e:
            logger.error(f"[{i+1}/{total}] ERROR while saving: {e}")
            logger.error(traceback.format_exc())
            failed.append({"file": file_path, "reason": f"could not save: {e}"})

    # ────────────────────────────
    # Combine into one CSV
    # ────────────────────────────
    if csv_files:
        # longest header first, so scans with no stones do not change the column order
        parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in csv_files]
        columns = list(max(parts, key=lambda p: len(p.columns)).columns)
        combined = pd.concat(parts, ignore_index=True)
        combined = combined[columns + [c for c in combined.columns if c not in columns]]
        save_csv(combined, output_dir / "single_measures.csv")
        logger.info(f"Combined {len(csv_files)} scans, {len(combined)} rows: {output_dir / 'single_measures.csv'}")
    save_csv(pd.DataFrame(failed, columns=["file", "reason"]), output_dir / "single_failed.csv")

    # ────────────────────────────
    # Summary
    # ────────────────────────────
    logger.info(f"Done. New={n_ok}  Already done={n_done}  No result={len(failed)} (see single_failed.csv)")
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()