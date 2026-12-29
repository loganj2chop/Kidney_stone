import argparse
import sys

import pandas as pd
import numpy as np


def is_blank(val):
    """True if value is null, NaN, or empty/whitespace string."""
    if pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def norm_centroid(val):
    """Normalize centroid for comparison (string, stripped)."""
    return str(val).strip()


def assign_stone_numbers(df):
    df = df.copy()

    # Derive STUDY and scan number from study_id
    df["STUDY"] = df["study_id"].str.rsplit("-", n=1).str[0]
    df["scan_num"] = df["study_id"].str.rsplit("-", n=1).str[1].astype(int)

    # Preserve original row order for stable output
    df["_orig_order"] = np.arange(len(df))

    df["stone_number"] = None

    for study, study_df in df.groupby("STUDY", sort=False):
        # Process scans in sequential order (gaps are fine)
        study_df = study_df.sort_values(["scan_num", "_orig_order"])

        # Per-laterality state
        counters = {"Left": 0, "Right": 0}
        # active[laterality] = {normalized_post_centroid: stone_label}
        active = {"Left": {}, "Right": {}}

        for idx, row in study_df.iterrows():
            pre = row.get("Pre_Centroid")
            post = row.get("Post_Centroid")
            lat = str(row.get("laterality")).strip().title()  # "Left"/"Right"

            pre_blank = is_blank(pre)
            post_blank = is_blank(post)

            # Both blank -> not a stone, no number
            if pre_blank and post_blank:
                continue

            if lat not in counters:
                # Unexpected laterality value; skip or handle as needed
                continue

            label = None

            # Try to match this row's Pre_Centroid to a prior Post_Centroid
            if not pre_blank:
                key = norm_centroid(pre)
                if key in active[lat]:
                    label = active[lat].pop(key)  # same stone, remove old key

            # No match -> new stone, next sequential number for this laterality
            if label is None:
                counters[lat] += 1
                prefix = "L" if lat == "Left" else "R"
                label = f"{prefix}{counters[lat]}"

            df.at[idx, "stone_number"] = label

            # Update tracker: future scans match against THIS row's post
            if not post_blank:
                active[lat][norm_centroid(post)] = label
            # If post is blank, stone has no future centroid to match, so it
            # simply drops out of the tracker (already popped above if matched)

    df = df.sort_values("_orig_order").drop(columns=["_orig_order"])
    return df


def warn_broken_chains(df):
    """Print studies where a pair is missing between two others (for example, a
    failed registration). A stone cannot be followed across the gap, so it gets
    a new number after it. Print only."""
    if not {"pre_file", "post_file"}.issubset(df.columns):
        return
    pairs = df[["STUDY", "scan_num", "pre_file", "post_file"]].drop_duplicates()
    pairs = pairs.sort_values(["STUDY", "scan_num"])
    previous_post = pairs.groupby("STUDY")["post_file"].shift()
    broken = pairs[previous_post.notna() & (previous_post != pairs["pre_file"])]
    if len(broken):
        print(f"WARNING: missing pair, stone numbers restart in these studies ({len(broken)}):")
        for study, scan_num in zip(broken["STUDY"], broken["scan_num"]):
            print(f"  {study}: before scan {scan_num}")


def main():
    parser = argparse.ArgumentParser(
        description="Assign sequential per-laterality stone numbers (R1, L1, ...) "
                    "across scans within each STUDY, matching Post_Centroid to "
                    "later Pre_Centroid to track stones over time."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input CSV")
    parser.add_argument("-o", "--output", required=True, help="Path to output CSV")
    parser.add_argument("--keep-derived", action="store_true",
                        help="Keep the derived STUDY and scan_num columns in the output")
    args = parser.parse_args()

    df = pd.read_csv(args.input, dtype={"study_id": str})

    # Single scans have one Centroid column: number them the same way (L1, L2, R1, ...)
    single = "Centroid" in df.columns and "Pre_Centroid" not in df.columns
    if single:
        df["Pre_Centroid"], df["Post_Centroid"] = df["Centroid"], None

    required = {"study_id", "laterality", "Pre_Centroid", "Post_Centroid"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"ERROR: input CSV is missing required column(s): {', '.join(sorted(missing))}")

    result = assign_stone_numbers(df)
    warn_broken_chains(result)
    if single:
        result = result.drop(columns=["Pre_Centroid", "Post_Centroid"])

    if not args.keep_derived:
        result = result.drop(columns=["STUDY", "scan_num"])

    result.to_csv(args.output, index=False)

    n_labeled = result["stone_number"].notna().sum()
    print(f"Done: {len(result)} rows processed, {n_labeled} stones labeled -> {args.output}")


if __name__ == "__main__":
    main()
