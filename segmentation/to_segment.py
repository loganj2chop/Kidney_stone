import argparse
import pandas as pd
from class_Segment_Kidneys import Segement

# parse_known_args: model options such as --val_batch_size are passed on to
# class_Segment_Kidneys.py
parser = argparse.ArgumentParser(description="Segment the kidneys in every NIfTI listed in a CSV.",
                                 allow_abbrev=False)
parser.add_argument("-i", "--input_csv", default="to_segment.csv", help="CSV from prep_to_segment.py.")
args, _ = parser.parse_known_args()

# --- Load CSV ---
df = pd.read_csv(args.input_csv)

print("✅ Loaded CSV:")
print(df.head())

# --- Segmentation loop ---
def seg_loop(df):
    failed = []
    for i, row in df.iterrows():
        fname = row['filepath']
        output = row['filepath']  # or row['file_kidney'] if needed

        try:
            seg = Segement(fname, output)
            seg.main()
            print(f"{fname} → new NIfTI created", flush=True)
        except Exception as e:
            print(f"❌ Error with {fname}: {e}", flush=True)
            failed.append(fname)
    return failed

failed = seg_loop(df)

print(f"\nSegmented: {len(df) - len(failed)} of {len(df)}")
for fname in failed:
    print(f"  FAILED: {fname}")