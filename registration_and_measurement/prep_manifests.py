"""
prep_manifests.py

Scans a folder of NIfTIs and writes two manifests:
  single_scans.csv     studies with exactly one scan   -> measure only
  pre_post_pairs.csv   studies with two or more scans  -> registration

File names must be <study_id>-<scan_number>.nii.gz
or <study_id>-<scan_number>_<anything>.nii.gz

Usage:
  python prep_manifests.py -i /path/to/nifti -o /path/to/output
"""

import argparse
import os
import re
import pandas as pd

parser = argparse.ArgumentParser(description="Make the single-scan and pre/post pair manifests.")
parser.add_argument("-i", "--input_dir", required=True, help="Folder holding the NIfTIs and kidney masks.")
parser.add_argument("-o", "--output_dir", required=True, help="Folder to save the two manifests in.")
args = parser.parse_args()

BASE_DIR = args.input_dir
print(f"Scanning {BASE_DIR}")

# =========================================================
# Collect non-kidney NIfTI files
# =========================================================
all_files = []
for root, _, files in os.walk(BASE_DIR):
    for file in files:
        if file.endswith(".nii.gz") and not file.endswith("_kidney.nii.gz"):
            full_path = os.path.join(root, file)
            all_files.append(full_path)
all_files.sort()
print(f"Found {len(all_files)} candidate CT files")

# =========================================================
# Extract study_id and scan number
# =========================================================
# STUDY-1_anything.nii.gz and STUDY-1.nii.gz (what dicom_to_nifti.py saves)
pattern = re.compile(r"^(.*?)-(\d+)(?:_|\.nii\.gz$)")
records = []
skipped = []
no_mask = []
for path in all_files:
    filename = os.path.basename(path)
    match = pattern.match(filename)
    if match:
        records.append({
            "study_id": match.group(1),
            "scan_number": int(match.group(2)),
            "file": path
        })
        if not os.path.exists(path.replace(".nii.gz", "_kidney.nii.gz")):
            no_mask.append(filename)
    else:
        skipped.append(filename)

df = pd.DataFrame(records, columns=["study_id", "scan_number", "file"])
df = df.sort_values(["study_id", "scan_number", "file"]).reset_index(drop=True)
print(f"Parsed {len(df)} valid study/scan entries from {df['study_id'].nunique()} studies")

# =========================================================
# Studies with exactly one scan
# =========================================================
n_scans = df.groupby("study_id")["file"].transform("count")
single_scan_df = df[n_scans == 1].reset_index(drop=True)

# =========================================================
# Sequential pre/post pairs for studies with 2+ scans
# =========================================================
pairs = []
for study_id, group in df[n_scans > 1].groupby("study_id"):
    file_paths = group["file"].values
    for i in range(len(group) - 1):
        pairs.append({
            "study_id": study_id,
            "pre_file": file_paths[i],
            "post_file": file_paths[i + 1]
        })
pairs_df = pd.DataFrame(pairs, columns=["study_id", "pre_file", "post_file"])

# =========================================================
# Things to check (printed only, nothing is dropped here)
# =========================================================
def warn(message, items):
    if len(items):
        print(f"\nWARNING: {message} ({len(items)}):")
        for item in items:
            print(f"  {item}")

duplicates = df[df.duplicated(["study_id", "scan_number"], keep=False)]
gaps = [
    f"{study_id}: has scans {sorted(set(g))}"
    for study_id, g in df.groupby("study_id")["scan_number"]
    if set(g) != set(range(1, max(g) + 1))
]
warn("file name does not match <study_id>-<scan_number>, NOT in either manifest", skipped)
warn("no _kidney.nii.gz mask found", no_mask)
warn("more than one file for the same scan number", list(duplicates["file"]))
warn("scan numbers are missing, a scan may have been lost", gaps)

# =========================================================
# Save results
# =========================================================
os.makedirs(args.output_dir, exist_ok=True)
single_csv = os.path.join(args.output_dir, "single_scans.csv")
pairs_csv = os.path.join(args.output_dir, "pre_post_pairs.csv")
single_scan_df.to_csv(single_csv, index=False)
pairs_df.to_csv(pairs_csv, index=False)

print(f"\nSingle-scan studies:   {len(single_scan_df)}  -> {single_csv}")
print(f"Multiple-scan studies: {pairs_df['study_id'].nunique()}")
print(f"Pre/post pairs:        {len(pairs_df)}  -> {pairs_csv}")