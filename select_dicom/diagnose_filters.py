#!/usr/bin/env python3
"""
diagnose_filters.py  (standard-site version)

Audit companion to filter_dicom_csv.py. Drops nothing. Runs the filter's
OWN stage functions in order and records the stage at which each row is
removed, then writes ONE ROW PER SERIES (subject + directory; falls back to
subject + Series Instance UID if there is no 'directory' column) with:

  verdict          'kept (output row)' if this series supplied the subject's
                   final row; otherwise the stage that removed its LAST rows
  rows_dropped_by  how many rows each stage removed from this series
                   (shows partial drops, e.g. "contrast:2; non-axial:1")
  urogram_match    keyword that hit
  contrast_match   structured field(s) and/or text pattern that hit
  lung_match       lung keyword that hit

Because it calls the real filter functions, the audit cannot drift from the
filter. Keep both files in the same folder.

Usage:
  python diagnose_filters.py -i input.csv -o audit.csv
"""

import argparse
import contextlib
import io
import re
import pandas as pd

import filter_dicom_csv as F


KEPT = "kept (output row)"

STEPS = [
    ("urogram",                          F.apply_urogram_filter),
    ("contrast",                         F.remove_contrast_series),
    ("lung",                             F.exclude_lung_series),
    ("non-axial",                        F.keep_axial),
    ("no slice thickness",               F.require_slice_thickness),
    ("<= 3 slices in directory",         F.require_min_slices),
    ("not lowest thickness for subject", F.keep_lowest_thickness_per_subject),
]
STAGE_ORDER = [s for s, _ in STEPS] + [KEPT]
EMPTY_DISPLAY = ["", "nan", "none", "null"]


def track_rows(df):
    """Run the real pipeline stage by stage; label each row with where it was dropped."""
    dropped_at = pd.Series(KEPT, index=df.index)
    cur = df
    with contextlib.redirect_stdout(io.StringIO()):   # silence filter prints
        for label, fn in STEPS:
            nxt = fn(cur)
            dropped_at.loc[cur.index.difference(nxt.index)] = label
            cur = nxt
    return dropped_at


def _first(pattern, text):
    m = re.search(pattern, text)
    return m.group(0).strip() if m else None


def _first_nonempty(g, col):
    if col is None or col not in g.columns:
        return ""
    v = F._clean(g[col])
    v = v[~v.str.lower().isin(EMPTY_DISPLAY)]
    return v.iloc[0] if len(v) else ""


def main():
    parser = argparse.ArgumentParser(
        description="Audit why each series is excluded by filter_dicom_csv.py (standard sites)."
    )
    parser.add_argument("-i", "--input_csv", required=True, help="Input CSV (same as the filter's).")
    parser.add_argument("-o", "--output_csv", required=True, help="Per-series audit CSV.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv, low_memory=False).reset_index(drop=True)
    print(f"Loaded {len(df)} rows from {args.input_csv}")

    if "directory" in df.columns:
        key = [c for c in ["subject", "directory"] if c in df.columns]
    elif "Series Instance UID" in df.columns:
        key = [c for c in ["subject", "Series Instance UID"] if c in df.columns]
        print("  No 'directory' column - grouping series by Series Instance UID.")
    else:
        raise SystemExit("Need a 'directory' or 'Series Instance UID' column to group series.")

    dropped_at = track_rows(df)
    combined = F._combine_text(df, F.SERIES_TEXT_COLS)
    struct_masks = F.structured_contrast_masks(df)

    col_map = {c.lower().replace(" ", ""): c for c in df.columns}
    desc_col = col_map.get("seriesdescription")

    records = []
    for k, g in df.groupby(key, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(key, k))

        stages = dropped_at.loc[g.index]
        # Verdict: furthest stage any row of this series reached
        verdict = max(stages.unique(), key=STAGE_ORDER.index)
        counts = stages[stages != KEPT].value_counts()
        rows_dropped_by = "; ".join(
            f"{s}:{counts[s]}" for s in STAGE_ORDER if s in counts.index
        )

        text = " ".join(t for t in combined.loc[g.index].unique() if t.strip())

        # Urogram / lung explanation
        uro = _first(F.UROGRAM_PATTERN, text)
        lung = _first(F.LUNG_PATTERN, text)

        # Contrast explanation
        hits = []
        for col, m in struct_masks.items():
            mg = m.loc[g.index]
            if mg.any():
                hits.append(f"{col}={g.loc[mg, col].iloc[0]!r}")
        pos = (_first(F.POSITIVE_PATTERN, text)
               or _first(F.PROTOCOL_CODE_PATTERN, text)
               or _first(F.PHASE_PATTERN, text))
        neg = _first(F.NEGATION_PATTERN, text)
        both = _first(F.BOTH_PATTERN, text)
        parts = []
        if hits:
            parts.append("structured: " + "; ".join(hits))
        if both:
            parts.append(f"text both phases '{both}'")
        elif pos and neg:
            parts.append(f"text positive '{pos}' OVERRIDDEN by negation '{neg}'")
        elif pos:
            parts.append(f"text positive '{pos}'")

        thick_vals = g["Slice Thickness"].dropna().astype(str).unique() \
            if "Slice Thickness" in g.columns else []

        row.update({
            "series_description": _first_nonempty(g, desc_col),
            "image_type": _first_nonempty(g, "Image Type"),
            "n_rows": len(g),
            "n_series_uids": g["Series Instance UID"].nunique()
                             if "Series Instance UID" in g.columns else None,
            "slice_thickness_values": "|".join(thick_vals[:5]),
            "verdict": verdict,
            "rows_dropped_by": rows_dropped_by,
            "urogram_match": f"'{uro}'" if uro else "",
            "contrast_match": " | ".join(parts),
            "lung_match": f"'{lung}'" if lung else "",
        })
        records.append(row)

    audit = pd.DataFrame.from_records(records)
    audit.to_csv(args.output_csv, index=False)

    print(f"\nSeries audited: {len(audit)}")
    print("\n─── Verdict tally (stage that removed each series) ───")
    print(audit["verdict"].value_counts().to_string())

    partial = audit[(audit["rows_dropped_by"] != "")
                    & (audit["rows_dropped_by"].str.count(":") > 1)]
    if len(partial):
        print(f"\nSeries hit by more than one stage (partial drops): {len(partial)}")

    if "subject" in audit.columns:
        kept_subj = audit.loc[audit["verdict"] == KEPT, "subject"].unique()
        lost = sorted(set(audit["subject"].dropna()) - set(kept_subj), key=str)
        print(f"\nSubjects in final output: {len(kept_subj)}")
        if lost:
            print(f"Subjects with NO output row ({len(lost)}): {lost}")

    print(f"\nAudit → {args.output_csv}")


if __name__ == "__main__":
    main()