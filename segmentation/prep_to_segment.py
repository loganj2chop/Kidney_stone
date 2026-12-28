import argparse
import os
import pandas as pd

parser = argparse.ArgumentParser(description="List the NIfTI files in a folder for to_segment.py.")
parser.add_argument("-i", "--input_dir", required=True, help="Folder holding the .nii.gz files.")
parser.add_argument("-o", "--output_csv", default="to_segment.csv", help="CSV to write.")
args = parser.parse_args()

directory_path = args.input_dir

# List all NIfTIs in the directory, leaving out masks from an earlier run
gz_files = sorted(
    f for f in os.listdir(directory_path)
    if f.endswith('.nii.gz') and not f.endswith('_kidney.nii.gz')
)

# Create a DataFrame to store the file names
df = pd.DataFrame({'file': gz_files})
df['filepath'] = df['file'].apply(lambda x: os.path.join(directory_path, x))

df.to_csv(args.output_csv, index=False)
print(f"{len(df)} NIfTI files listed in {args.output_csv}")