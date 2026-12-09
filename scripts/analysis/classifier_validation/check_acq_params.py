# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
"""
Diagnostic: does acq_threshold (and acq_pixel) actually vary across the
combined APERO export, or is the hardcoded PIXEL_THRESHOLD = 21 in the main
pipeline safe to use for every image?

Stage C currently applies a single hardcoded pixel threshold to every image
via get_uvp6_features(str(img_path), pixel_threshold, use_C=True). That
value was only ever verified against ONE sample profile TSV
(ecotaxa_APERO_CTD_UVP6_PP_119_test.tsv, which showed acq_threshold=21). If
other profiles in the export used a different acquisition threshold (or a
different pixel size, acq_pixel, which affects size-based features), feature
extraction would be systematically wrong for those images -- which would
show up exactly as "the model looks bad" without there being a bug in the
model itself.

Does NOT modify anything. Only reads combined_export.tsv (already built by
the main pipeline's Stage B) and reports per-column value counts.

Run this in the same conda env as the main pipeline (needs pandas).
"""

from pathlib import Path
import pandas as pd

# --- adjust if needed to match apero_uvpec_validation_pipeline.py ---
BASE_DIR = Path(__file__).resolve().parent   # folder of the classifier-validation scripts
COMBINED_TSV = BASE_DIR / "apero_validation" / "raw_export" / "combined_export.tsv"

# The value currently hardcoded as PIXEL_THRESHOLD in the main pipeline --
# kept here so the report can flag directly whether it's actually safe.
CURRENT_HARDCODED_PIXEL_THRESHOLD = 21

# Columns worth checking for per-profile/per-image variation that would
# invalidate a single hardcoded constant used across the whole export.
COLUMNS_TO_CHECK = [
    "acq_threshold",   # what Stage C's PIXEL_THRESHOLD is meant to match
    "acq_pixel",        # pixel size calibration -- affects size features
    "acq_gain",
    "acq_exp",
    "acq_sn",            # which physical UVP6 unit captured this image --
                          # directly relevant to the "different camera than
                          # the model's training instrument" hypothesis
    "process_footerheight_px",  # already known to vary -- included for context
]


def main():
    if not COMBINED_TSV.exists():
        raise FileNotFoundError(
            f"{COMBINED_TSV} not found -- run Stage B (or at least "
            f"concatenate_profile_tsvs()) in the main pipeline first."
        )

    print(f"Loading {COMBINED_TSV} ...")
    df = pd.read_csv(COMBINED_TSV, low_memory=False)
    print(f"Loaded {len(df)} rows.\n")

    # Restrict to validated rows -- that's the population Stage C actually
    # predicts on, so variation elsewhere isn't directly relevant.
    if "object_annotation_status" in df.columns:
        before = len(df)
        df = df[df["object_annotation_status"].astype(str).str.lower() == "validated"]
        print(f"Restricted to validated rows: {len(df)}/{before}\n")

    for col in COLUMNS_TO_CHECK:
        if col not in df.columns:
            print(f"--- {col}: COLUMN NOT FOUND in combined_export.tsv, skipping ---\n")
            continue

        counts = df[col].value_counts(dropna=False)
        n_unique = df[col].nunique(dropna=False)
        print(f"--- {col}: {n_unique} distinct value(s) ---")
        print(counts.head(20).to_string())
        if len(counts) > 20:
            print(f"... and {len(counts) - 20} more distinct value(s)")
        print()

    # Direct, explicit verdict on the one thing that actually matters for
    # Stage C's hardcoded PIXEL_THRESHOLD.
    print("=" * 70)
    if "acq_threshold" in df.columns:
        distinct_thresholds = sorted(df["acq_threshold"].dropna().unique().tolist())
        if len(distinct_thresholds) == 1 and distinct_thresholds[0] == CURRENT_HARDCODED_PIXEL_THRESHOLD:
            print(f"VERDICT: acq_threshold is uniformly {distinct_thresholds[0]} across all "
                  f"validated rows -- matches the hardcoded PIXEL_THRESHOLD "
                  f"({CURRENT_HARDCODED_PIXEL_THRESHOLD}) used in Stage C. This is NOT the "
                  f"source of the bad metrics.")
        elif len(distinct_thresholds) == 1:
            print(f"VERDICT: acq_threshold is uniformly {distinct_thresholds[0]}, but this "
                  f"does NOT match the hardcoded PIXEL_THRESHOLD "
                  f"({CURRENT_HARDCODED_PIXEL_THRESHOLD}) in Stage C. Update PIXEL_THRESHOLD "
                  f"to {distinct_thresholds[0]} and rerun Stage C -- this alone could explain "
                  f"the degraded metrics.")
        else:
            print(f"VERDICT: acq_threshold VARIES across the export: {distinct_thresholds}. "
                  f"A single hardcoded PIXEL_THRESHOLD ({CURRENT_HARDCODED_PIXEL_THRESHOLD}) "
                  f"cannot be correct for all of these rows -- Stage C needs to read "
                  f"acq_threshold per-row instead of using a constant. This is a strong "
                  f"candidate for (part of) the bad metrics.")
    else:
        print("VERDICT: acq_threshold column not present -- cannot verify PIXEL_THRESHOLD "
              "assumption from this file.")

    if "acq_sn" in df.columns:
        distinct_sn = sorted(df["acq_sn"].dropna().astype(str).unique().tolist())
        print(f"\nDistinct UVP6 serial number(s) (acq_sn) in the validated APERO data: {distinct_sn}")
        print("Compare this against the serial number of the float Mglob_20220421 was")
        print("trained/calibrated on. If they differ, that's a real instrument/domain-shift")
        print("explanation for degraded metrics -- not a pipeline bug.")
    print("=" * 70)


if __name__ == "__main__":
    main()