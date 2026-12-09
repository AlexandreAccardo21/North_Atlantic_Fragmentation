# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
_sys.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis'))  # shared Frag_functions.py
# -------------------------------------------------------------------------------------------
# =============================================================================
# Diagnostic_plume_bottom_filter_coverage.py
#
# Read-only diagnostic extending Diagnostic_plume_denominator_inspection.py:
# for the plumes flagged there as having sparse/missing temporal-bin coverage
# at specific depths (e.g. 4903659_plume_1 at 725/825 m; 1902695_plume_1 at
# 425/475/775/825/875 m), check whether the 1000 m bottom-distance QC filter
# (wired into Initialization_rates.py) is what's responsible - i.e. is that
# plume's seafloor close enough that most/all of its casts at that depth get
# removed by MIN_DIST_FROM_BOTTOM - or whether the coverage was already
# sparse in the RAW data before any QC filter is applied at all.
#
# This reads the RAW per-plume CSV directly from PLUME_DF_FOLDER (the file
# Initialization_rates.py loads BEFORE applying the bottom-distance filter
# in-memory - nothing is written back to that file by the filter, so it
# still contains every close-to-seafloor row needed to answer this).
#
# Naming convention (confirmed from Fragmentation_rates.py's own parsing,
# global_df['WMO'] = ...str.extract(r'WMO_(\d+)_plume_\d+') /
# global_df['plume_id'] = ...str.extract(r'WMO_\d+_(plume_\d+)')):
# the raw file for (WMO, plume_id) = ('4903659', 'plume_1') is
# PLUME_DF_FOLDER/WMO_4903659_plume_1.csv.
#
# For each target plume, at each depth bin, reports:
#   - n_rows_total          : raw rows in that depth bin, before any filter
#   - n_rows_removed        : rows with distance_from_bottom < 1000 m
#   - n_rows_kept           : rows that would survive the QC filter
#   - n_dates_total/kept    : distinct profile dates, before/after the filter
#                             (this is closer to "how many temporal bins have
#                             ANY data" than raw row count)
#   - min/median distance_from_bottom in that bin
#
# Interpretation guide:
#   - If n_rows_total is already small (e.g. 0-2) BEFORE filtering, the
#     sparsity is a raw-data/plume-duration issue, not the QC filter's doing.
#   - If n_rows_total is healthy but n_rows_kept collapses to 0-1 after
#     filtering, the bottom-distance QC is directly responsible for the
#     missing/fragile coverage at that depth for that plume.
#
# Independent of every other script in this pipeline - purely diagnostic,
# nothing filtered/written back for real.
# =============================================================================

import os
import numpy as np
import pandas as pd

import Frag_functions as frag_func

PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'
MIN_DIST_FROM_BOTTOM = 1000
DEPTH_BIN_WIDTH = 50

# (WMO, plume_id) as they appear in North_Atlantic_frag_results.csv's own
# 'WMO'/'plume_id' columns (short form, e.g. 'plume_1') - edit to check
# other flagged plumes.
TARGET_PLUMES = [
    ('4903659', 'plume_1'),
    ('1902695', 'plume_1'),
]

# Depths flagged by Diagnostic_plume_denominator_inspection.py as having
# 0 or 1 valid temporal bins, per plume - purely for the printed summary's
# "FLAGGED" annotation, not used in any calculation.
FLAGGED_DEPTHS = {
    ('4903659', 'plume_1'): [475, 725, 825],
    ('1902695', 'plume_1'): [425, 475, 775, 825, 875],
}

DEPTH_COL_CANDIDATES = ['Pressure_dbar', 'Pressure [dbar]']


def load_raw_plume(wmo, plume_id):
    full_id = f"WMO_{wmo}_{plume_id}"
    path = os.path.join(PLUME_DF_FOLDER, f"{full_id}.csv")
    if not os.path.exists(path):
        return None, path
    df = pd.read_csv(path)
    return df, path


def summarize_bottom_filter_coverage(df):
    depth_col = next((c for c in DEPTH_COL_CANDIDATES if c in df.columns), None)
    if depth_col is None:
        raise ValueError(f"No depth column found among {DEPTH_COL_CANDIDATES} - "
                          f"columns present: {list(df.columns)}")

    df = df.copy()
    df['depth_binned'] = df[depth_col].apply(
        lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
    )
    has_dist = 'distance_from_bottom' in df.columns
    has_date = 'date' in df.columns

    rows = []
    for depth, sub in df.groupby('depth_binned'):
        n_total = len(sub)
        n_dates_total = sub['date'].nunique() if has_date else np.nan

        if has_dist:
            keep_mask = sub['distance_from_bottom'] >= MIN_DIST_FROM_BOTTOM
            n_kept = int(keep_mask.sum())
            n_removed = n_total - n_kept
            n_dates_kept = sub.loc[keep_mask, 'date'].nunique() if has_date else np.nan
            min_dist = sub['distance_from_bottom'].min()
            median_dist = sub['distance_from_bottom'].median()
        else:
            n_kept, n_removed = n_total, 0
            n_dates_kept = n_dates_total
            min_dist = median_dist = np.nan

        rows.append({
            'depth_binned': depth,
            'n_rows_total': n_total,
            'n_rows_removed_by_bottom_filter': n_removed,
            'n_rows_kept': n_kept,
            'n_dates_total': n_dates_total,
            'n_dates_kept': n_dates_kept,
            'min_distance_from_bottom': min_dist,
            'median_distance_from_bottom': median_dist,
        })

    return pd.DataFrame(rows).sort_values('depth_binned').reset_index(drop=True)


if __name__ == '__main__':
    pd.set_option('display.width', 160)

    for wmo, plume_id in TARGET_PLUMES:
        label = f"WMO {wmo}, {plume_id}"
        print(f"\n{'=' * 100}\n{label}  (raw file: WMO_{wmo}_{plume_id}.csv)\n{'=' * 100}")

        df, path = load_raw_plume(wmo, plume_id)
        if df is None:
            print(f"  [SKIP] Raw plume file not found: {path}")
            continue

        summary = summarize_bottom_filter_coverage(df)
        flagged_depths = FLAGGED_DEPTHS.get((wmo, plume_id), [])
        summary['flagged_by_denominator_diagnostic'] = summary['depth_binned'].isin(flagged_depths)

        print(summary.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

        flagged_summary = summary[summary['flagged_by_denominator_diagnostic']]
        if not flagged_summary.empty:
            print(f"\n  --- Interpretation for the flagged depths ({flagged_depths}) ---")
            for _, row in flagged_summary.iterrows():
                if row['n_rows_total'] <= 1:
                    verdict = ("RAW DATA is already this sparse before any filter - "
                               "not the bottom-distance QC's doing.")
                elif row['n_rows_kept'] <= 1 and row['n_rows_total'] > 1:
                    verdict = ("BOTTOM-DISTANCE FILTER is responsible - raw coverage "
                               "was reasonable, but most/all rows sit within "
                               f"{MIN_DIST_FROM_BOTTOM} m of the seafloor and get removed.")
                else:
                    verdict = ("Filter does not obviously explain the sparsity seen "
                               "downstream - coverage looks adequate here; check "
                               "temporal-bin assignment (peak-timing) instead.")
                print(f"    {int(row['depth_binned'])} m: "
                      f"{int(row['n_rows_total'])} raw rows -> "
                      f"{int(row['n_rows_kept'])} kept after filter "
                      f"(min dist={row['min_distance_from_bottom']:.0f} m). {verdict}")