#!/usr/bin/env python3
"""
run_registration.py

Pipeline:
1. Load manifest from CSV (pre_file and post_file, from prep_manifests.py)
2. Run KidneyStoneRegRemoveStents per study pair in an isolated subprocess
   so hard crashes (SIGFPE, segfaults, ITK core dumps) only kill that
   one worker and the job continues.
3. Save one CSV per pair as soon as it finishes. A rerun skips pairs
   that already have one, so a stopped job can be restarted.
4. Combine everything into one CSV at the end

Output (in --output_dir):
  registration_measures.csv   all pairs, one row per stone
  registration_failed.csv     pairs with no result, and why
  per_pair_registration/      one CSV per pair

Usage:
  python run_registration.py \
    --input_csv manifests/pre_post_pairs.csv \
    --output_dir results
"""

import argparse
import logging
import os
import re
import sys
import time
import traceback
from pathlib import Path
from multiprocessing import Process, Queue

import pandas as pd
from kidney_stone_reg import KidneyStoneRegRemoveStents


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


# ────────────────────────────────────────────────────────────────────────────
# Worker — runs in a child process so crashes don't kill the job
# ────────────────────────────────────────────────────────────────────────────
def _worker(pre: str, post: str,
            nsigma: float,
            boundary_buffer_mm: float,
            output_dir: str,
            queue: Queue):
    """
    Runs KidneyStoneRegRemoveStents.main() in an isolated process.
    Puts either a DataFrame or an Exception into the queue.
    """
    try:
        runner = KidneyStoneRegRemoveStents(
            boundary_buffer_mm=boundary_buffer_mm,
        )
        result = runner.main(pre, post, output_dir, nsigma=nsigma)
        queue.put(result)
    except Exception as e:
        queue.put(e)


def run_in_subprocess(pre: str, post: str,
                      nsigma: float,
                      boundary_buffer_mm: float,
                      output_dir: str,
                      timeout: int = 3600):
    """
    Spawns a child process to run one study pair.
    Returns (DataFrame | None, error_string | None).
    """
    queue = Queue()
    p = Process(
        target=_worker,
        args=(pre, post, nsigma, boundary_buffer_mm, output_dir, queue),
        daemon=True,
    )
    p.start()
    p.join(timeout=timeout)

    # ── Hard crash (SIGFPE, segfault, OOM, ITK core dump, etc.) ─────────────
    if p.is_alive():
        p.terminate()
        p.join()
        return None, f"TIMEOUT after {timeout}s"

    if p.exitcode != 0:
        return None, f"Child process exited with code {p.exitcode} (likely core dump)"

    if queue.empty():
        return None, "Child process exited cleanly but returned no result"

    result = queue.get()

    if isinstance(result, Exception):
        return None, f"{type(result).__name__}: {result}"

    return result, None


# ────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Manifest CSV with pre_file and post_file")
    parser.add_argument("--output_dir", required=True, help="Folder for the output CSVs")
    parser.add_argument("--nsigma",    type=float, default=4)
    parser.add_argument("--boundary_buffer_mm", type=float, default=0.0)
    parser.add_argument("--timeout",   type=int,   default=3600,
                        help="Per-study timeout in seconds (default: 3600)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo pairs that already have a result")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    logger = logging.getLogger("kidney_stone_batch")

    # ────────────────────────────
    # Load Manifest CSV
    # ────────────────────────────
    manifest_path = Path(args.input_csv)
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}")
        sys.exit(1)

    df = pd.read_csv(manifest_path)

    required = {"pre_file", "post_file"}
    missing = required - set(df.columns)
    if missing:
        logger.error(f"Manifest missing required columns: {missing}")
        sys.exit(1)

    logger.info(f"Loaded {len(df)} rows from {manifest_path}")

    # ────────────────────────────
    # Setup Output Folder
    # ────────────────────────────
    output_dir = Path(args.output_dir)
    per_pair_dir = output_dir / "per_pair_registration"
    per_pair_dir.mkdir(parents=True, exist_ok=True)

    total  = len(df)
    n_ok   = 0
    n_done = 0
    failed    = []   # pairs with no result, and why
    csv_files = []   # per-pair CSVs to combine at the end

    # ────────────────────────────
    # Process Each Study Pair
    # ────────────────────────────
    for i, row in df.iterrows():

        pre  = str(row["pre_file"]).strip()
        post = str(row["post_file"]).strip()

        if not pre or not post:
            logger.warning(f"[{i+1}/{total}] SKIP — empty path")
            failed.append({"pre_file": pre, "post_file": post, "reason": "empty path"})
            continue

        needed = [pre, post] + [p.replace(".nii.gz", "_kidney.nii.gz") for p in (pre, post)]
        missing_files = [p for p in needed if not Path(p).exists()]
        if missing_files:
            logger.warning(f"[{i+1}/{total}] SKIP — file not found: {missing_files}")
            failed.append({"pre_file": pre, "post_file": post,
                           "reason": "file not found: " + ", ".join(missing_files)})
            continue

        pre_name, post_name = (Path(p).name.replace(".nii.gz", "") for p in (pre, post))
        out_csv = per_pair_dir / f"{pre_name}__{post_name}.csv"

        if out_csv in csv_files:
            logger.warning(f"[{i+1}/{total}] SKIP — same file names as an earlier pair: {pre} {post}")
            failed.append({"pre_file": pre, "post_file": post,
                           "reason": "same file names as an earlier pair"})
            continue

        if out_csv.exists() and not args.overwrite:
            logger.info(f"[{i+1}/{total}] ALREADY DONE {pre_name} {post_name}")
            csv_files.append(out_csv)
            n_done += 1
            continue

        logger.info(f"[{i+1}/{total}] RUN pre={pre} post={post}")
        start = time.time()

        # ── Run in isolated child process ─────────────────────────────────
        result, err = run_in_subprocess(
            pre=pre,
            post=post,
            nsigma=args.nsigma,
            boundary_buffer_mm=args.boundary_buffer_mm,
            output_dir=str(per_pair_dir),
            timeout=args.timeout,
        )

        if err is not None:
            logger.error(f"[{i+1}/{total}] CRASH — {err}")
            failed.append({"pre_file": pre, "post_file": post, "reason": err})
            continue

        try:
            if result is None or result.empty:
                logger.warning(f"[{i+1}/{total}] No output produced.")
                failed.append({"pre_file": pre, "post_file": post, "reason": "no output produced"})
                continue

            result = result.copy()
            result["pre_file"]  = pre
            result["post_file"] = post
            result["study_id"]  = scan_id(pre)

            # ── Save immediately ──────────────────────────────────────────
            save_csv(result, out_csv)
            csv_files.append(out_csv)
            n_ok += 1
            logger.info(f"[{i+1}/{total}] OK rows={len(result)} in {time.time() - start:.0f}s — saved")

        except Exception as e:
            logger.error(f"[{i+1}/{total}] ERROR while saving: {e}")
            logger.error(traceback.format_exc())
            failed.append({"pre_file": pre, "post_file": post, "reason": f"could not save: {e}"})

    # ────────────────────────────
    # Combine into one CSV
    # ────────────────────────────
    if csv_files:
        combined = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in csv_files],
                             ignore_index=True)
        save_csv(combined, output_dir / "registration_measures.csv")
        logger.info(f"Combined {len(csv_files)} pairs, {len(combined)} rows: "
                    f"{output_dir / 'registration_measures.csv'}")
    save_csv(pd.DataFrame(failed, columns=["pre_file", "post_file", "reason"]),
             output_dir / "registration_failed.csv")

    # ────────────────────────────
    # Summary
    # ────────────────────────────
    logger.info(f"Done. New={n_ok}  Already done={n_done}  No result={len(failed)} (see registration_failed.csv)")
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()