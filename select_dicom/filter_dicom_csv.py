#!/usr/bin/env python3
"""
filter_dicom_csv.py

Standalone CSV → CSV filtering pipeline for external collaborators (no database required).

Pipeline:
  1. Exclude CT urogram SERIES (series-level only)
  2. Exclude contrast SERIES (series-level only)
  3. Exclude lung series
  4. Keep axial CT only
  5. Require slice thickness
  6. Require > 3 slices per directory
  7. Keep lowest slice thickness per subject

Key design principle:
  Filtering is always at the SERIES level. Study-level fields
  (Study Description, Scheduled Procedure Step Description,
  Requested Procedure Description) are excluded — they carry the same
  value on every series row and would incorrectly drop entire studies.

  W/O in a Series Description = without contrast = non-contrast = KEEP.
  W & W/O = both phases ordered = contrast was given = DROP that series.

  Dual energy (DE_, DualEnergy, Monoenergetic) series are non-contrast by
  nature and are NOT filtered — they are valid stone protocol reconstructions.

  Patterns and stage functions are module-level so diagnose_filters.py can
  import them and audit with the exact same logic.

Usage:
  python filter_dicom_csv.py -i input.csv -o output.csv
"""

import argparse
import re
import pandas as pd


# ────────────────────────────
# SERIES-LEVEL TEXT COLUMNS
# ────────────────────────────
SERIES_TEXT_COLS = [
    "Series Description",
    "Protocol Name",
    "Image Comments",
]


# ────────────────────────────
# PATTERNS (shared with diagnose_filters.py)
# ────────────────────────────
UROGRAM_KEYWORDS = [
    "urogram", "ct urogram", "urography", "urograph",
    "excretory phase", "excretory",
    "nephrographic", "pyelographic",
    "postvoid", "post void",
    "8min", "10min", "12min", "15min", "20min", "30min",
    "min delay", "mindelay", "min_delayed",
    "delayed phase", "fl_enhanced", "fl enhanced",
    "delay",        # catches DELAY, DELAY COR, DELAYED
]
# "ctu" needs word boundaries, otherwise it hits "struCTUre", "fraCTUre", etc.
UROGRAM_PATTERN = re.compile(
    "|".join(map(re.escape, UROGRAM_KEYWORDS)) + r"|\bctu\b", re.IGNORECASE
)

# NOTE: _combine_text turns "_", "-" and "/" into spaces before matching,
# so "w/o" is seen here as "w o" and "w/wo" as "w wo".

# Both phases: "w & w/o", "w/wo", "w and w/o", "with and without", "with/without"
# Always contrast. Checked before negation, so the "w/o" half cannot rescue it.
BOTH_PATTERN = r"\bw(?:ith)?\s*(?:&|\+|,|and)?\s*w(?:\s*o|ithout)\b"

# Plain "w/o" = without contrast = keep the series
NEGATION_PATTERN = (
    r"\b(?:without|unenhanced|noncontrast|non contrast|"
    r"wo iv|wo contrast|without contrast|non enhanced|w o)\b"
)

POSITIVE_PATTERN = (
    r"\b(?:with iv|with contrast|iv contrast|enhanced|"
    r"post contrast|w\s+contrast|"
    r"arterial|venous|portal|pv phase|"
    r"corticomedullary|equilibrium|"
    r"delay|delayed|"
    r"ven|"             # catches AX_VEN venous phase series
    r"with)\b"          # catches "ABD/PELVIS WITH" at end of string
    r"|\+c|c\+|wcon"
)
PROTOCOL_CODE_PATTERN = r"\bct[a-z]{0,5}(?:en|co|comb)\b"
PHASE_PATTERN         = r"(?<![a-z])post(?![a-z])"

LUNG_PATTERN = r"\blungs?\b"

# "TRA" must not match inside "conTRAst"/"TRAuma", nor "AX" inside "thorAX",
# or coronal/sagittal series such as "COR W/O CONTRAST" pass as axial
AXIAL_PATTERN    = re.compile(r"AXIAL|(?<![A-Z])AX\b|(?<!CON)TRA(?!UMA)", re.IGNORECASE)
LOW_DOSE_PATTERN = re.compile(r"LOW\s*DOSE\s*KIDNEY", re.IGNORECASE)

AGENT_COL = "Contrast/Bolus Agent"
AGENT_EMPTY = ["", "none", "nan"]          # compared after .lower()

NUM_CONTRAST_COLS = [
    "Contrast/Bolus Volume",
    "Contrast/Bolus Total Dose",
    "Contrast Flow Rate",
    "Contrast Flow Duration",
    "Contrast/Bolus Ingredient Concentration",
]
TEXT_CONTRAST_COLS = [
    "Contrast/Bolus Start Time",
    "Contrast/Bolus Stop Time",
    "Contrast/Bolus Route",
    "Requested Contrast Agent",
]
TEXT_EMPTY = ["", "nan", "NULL", "None"]   # case-sensitive


def _clean(col: pd.Series) -> pd.Series:
    """Column as stripped text, blanks as "". Same result on pandas 2 and 3
    (pandas 3 astype(str) leaves NaN as NaN, which would flag every blank
    contrast field as contrast). Also strips quotes some exports put around values."""
    return col.astype(object).where(col.notna(), "").astype(str).str.strip(" \t\r\n'\"")


def _num(col: pd.Series) -> pd.Series:
    """First number in each value: 1.25, '1.25', ['1.25'] and "1.25 mm" all give 1.25."""
    found = _clean(col).str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", expand=False)
    return pd.to_numeric(found, errors="coerce")


def _whole_series(mask: pd.Series, df: pd.DataFrame) -> pd.Series:
    """If any row of a series is flagged, flag every row of that series."""
    if "Series Instance UID" in df.columns:
        key = _clean(df["Series Instance UID"])
        if "directory" in df.columns:
            key = key.where(key != "", _clean(df["directory"]))
    elif "directory" in df.columns:
        key = _clean(df["directory"])
    else:
        return mask
    # rows with no series identifier are judged on their own
    return mask | (mask.groupby(key).transform("any") & (key != ""))


def _combine_text(df, cols):
    available = [c for c in cols if c in df.columns]
    if not available or df.empty:
        return pd.Series("", index=df.index)
    return (
        df[available]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.replace(r"[_\-/]", " ", regex=True)
        .str.lower()
    )


# ────────────────────────────
# UROGRAM FILTER (series-level)
# ────────────────────────────
def apply_urogram_filter(df: pd.DataFrame) -> pd.DataFrame:
    combined = _combine_text(df, SERIES_TEXT_COLS)
    uro_mask = _whole_series(combined.str.contains(UROGRAM_PATTERN, na=False), df)

    print(f"  Urogram series removed: {uro_mask.sum()}")
    return df[~uro_mask].copy()


# ────────────────────────────
# CONTRAST DETECTION (series-level)
# ────────────────────────────
def structured_contrast_masks(df: pd.DataFrame) -> dict:
    """Per-column boolean masks: True where that structured field signals contrast."""
    masks = {}

    if AGENT_COL in df.columns:
        agent = _clean(df[AGENT_COL]).str.lower()
        masks[AGENT_COL] = ~agent.isin(AGENT_EMPTY)

    for col in NUM_CONTRAST_COLS:
        if col in df.columns:
            masks[col] = _num(df[col]) > 0

    for col in TEXT_CONTRAST_COLS:
        if col in df.columns:
            v = _clean(df[col])
            masks[col] = ~v.isin(TEXT_EMPTY)

    return masks


def detect_contrast_series(df: pd.DataFrame) -> pd.Series:

    contrast_mask = pd.Series(False, index=df.index)

    # Structured DICOM fields
    for m in structured_contrast_masks(df).values():
        contrast_mask |= m

    # Series-level text only
    combined = _combine_text(df, SERIES_TEXT_COLS)
    negated = combined.str.contains(NEGATION_PATTERN, na=False, regex=True)
    positive = (
        combined.str.contains(POSITIVE_PATTERN,        na=False)
        | combined.str.contains(PROTOCOL_CODE_PATTERN, na=False)
        | combined.str.contains(PHASE_PATTERN,         na=False)
    )

    both = combined.str.contains(BOTH_PATTERN, na=False)

    contrast_mask |= both | (positive & ~negated)
    return _whole_series(contrast_mask, df)


def remove_contrast_series(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    contrast_mask = detect_contrast_series(df)
    print(f"  Contrast series removed: {contrast_mask.sum()}")
    df = df[~contrast_mask].copy()

    if "Study Instance UID" in df.columns:
        valid_studies = df["Study Instance UID"].unique()
        df = df[df["Study Instance UID"].isin(valid_studies)].copy()

    return df


# ────────────────────────────
# LUNG FILTER (series-level)
# ────────────────────────────
def exclude_lung_series(df: pd.DataFrame) -> pd.DataFrame:
    combined = _combine_text(df, SERIES_TEXT_COLS)
    mask = _whole_series(combined.str.contains(LUNG_PATTERN, case=False, na=False), df)
    print(f"  Lung series removed: {mask.sum()}")
    return df[~mask].copy()


# ────────────────────────────
# AXIAL + SLICE THICKNESS + SLICE COUNT FILTER (split into sub-steps)
# ────────────────────────────
def keep_axial(df: pd.DataFrame) -> pd.DataFrame:
    # Normalise column name spellings (handles "SeriesDescription" and
    # "Series Description" from different site exports)
    col_map = {c.lower().replace(" ", ""): c for c in df.columns}
    series_desc_col = col_map.get("seriesdescription")

    before = len(df)
    axial_mask = pd.Series(False, index=df.index)

    # 1. Image Type (standard DICOM — when present and populated)
    if "Image Type" in df.columns:
        axial_mask |= _clean(df["Image Type"]).str.contains(AXIAL_PATTERN, na=False)

    # 2. Series Description fallback (sites that omit Image Type, or encode
    #    orientation only in the series name)
    if series_desc_col is not None:
        sd = _clean(df[series_desc_col])
        axial_mask |= sd.str.contains(AXIAL_PATTERN,    na=False)
        axial_mask |= sd.str.contains(LOW_DOSE_PATTERN, na=False)

    if "Image Type" in df.columns or series_desc_col is not None:
        df = df[axial_mask].copy()
        print(f"  Non-axial removed: {before - len(df)}")
    else:
        print("  WARNING: neither 'Image Type' nor Series Description found — axial filter skipped")
    return df


def require_slice_thickness(df: pd.DataFrame) -> pd.DataFrame:
    if "Slice Thickness" in df.columns:
        df = df.copy()
        # numeric, so 10.0 does not sort before 3.0 when the column loads as text
        df["Slice Thickness"] = _num(df["Slice Thickness"])
        before = len(df)
        df = df[df["Slice Thickness"].notna()].copy()
        print(f"  Missing/non-numeric slice thickness removed: {before - len(df)}")
    return df


def require_min_slices(df: pd.DataFrame) -> pd.DataFrame:
    if "directory" in df.columns:
        df = df.copy()
        df["number_of_slices"] = df.groupby("directory")["directory"].transform("count")
        before = len(df)
        df = df[df["number_of_slices"] > 3].copy()
        print(f"  Directories with <= 3 slices removed: {before - len(df)}")
    return df


def keep_lowest_thickness_per_subject(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [c for c in ["subject", "Slice Thickness"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(by=sort_cols)
        if "subject" in df.columns:
            before = len(df)
            df = df.drop_duplicates(subset="subject", keep="first")
            print(f"  Duplicate subjects removed (kept lowest slice thickness): {before - len(df)}")
    return df


def apply_axial_slice_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = keep_axial(df)
    df = require_slice_thickness(df)
    df = require_min_slices(df)
    df = keep_lowest_thickness_per_subject(df)
    return df


def warn_missing_contrast_info(df: pd.DataFrame) -> None:
    """Print only: say so when the CSV has little or nothing to detect contrast with."""
    def blank(c):
        return c not in df.columns or (_clean(df[c]) == "").all()

    if blank("Series Description"):
        print("  WARNING: 'Series Description' is missing or blank on every row")
    if all(blank(c) for c in [AGENT_COL] + NUM_CONTRAST_COLS + TEXT_CONTRAST_COLS):
        print("  WARNING: no Contrast/Bolus tags have values - "
              "contrast series may NOT be caught")


# ────────────────────────────
# MAIN PIPELINE
# ────────────────────────────
def filter_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\nStarting pipeline with {len(df)} rows")
    warn_missing_contrast_info(df)

    print("\n[1] Urogram filter")
    df = apply_urogram_filter(df)
    print(f"    Remaining: {len(df)}")

    print("\n[2] Contrast filter")
    df = remove_contrast_series(df)
    print(f"    Remaining: {len(df)}")

    print("\n[3] Lung filter")
    df = exclude_lung_series(df)
    print(f"    Remaining: {len(df)}")

    print("\n[4] Axial / slice thickness / slice count filter")
    df = apply_axial_slice_filter(df)
    print(f"    Remaining: {len(df)}")

    print(f"\nFinal rows: {len(df)}")
    return df


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Filter DICOM metadata CSV: removes CT urogram and contrast series "
            "at the series level only; keeps axial CT with valid slice thickness "
            "and > 3 slices; outputs lowest slice thickness per subject."
        )
    )
    parser.add_argument("-i", "--input_csv",  required=True, help="Path to input CSV.")
    parser.add_argument("-o", "--output_csv", required=True, help="Path to output CSV.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv, low_memory=False)
    print(f"Loaded {len(df)} rows from {args.input_csv}")

    out = filter_pipeline(df)
    out.to_csv(args.output_csv, index=False)
    print(f"\nSaved {len(out)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()