# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# bulk_sv_duration_stats.py
#
# Adapted from bulk_sv_stats.py: still identifies the retained ("good")
# plumes via the Plumes_to_keep PNG-folder convention and reports bulk
# sinking-speed (SV) statistics, but now ALSO reports plume total-duration
# and day-of-year (DOY) timing statistics -- the three numbers quoted in
# Results Section 3.2 ("74 +/- 11 days", "DOY 192 +/- 52", "11 to 64 m/d,
# mean 31.7 +/- 12.9 m/d").
#
# SV stats are read directly from plume_bulk_sv_for_PCA.csv (already
# retained-plume-only, one row per plume, column SV_m_d) -- no change to
# that part of the logic.
#
# Duration/DOY stats are derived from the unique per-plume plume_start/
# plume_end values already present in North_Atlantic_frag_avg_results.csv
# (Frag_with_UVP output) -- the same plume_start/plume_end used everywhere
# else downstream in the pipeline (e.g. the plume-extent boxes on the
# Figure 3 map), so these numbers stay consistent with the rest of the
# pipeline's own bookkeeping rather than being recomputed independently:
#   - duration_days = (plume_end - plume_start).days
#   - DOY = day-of-year of the plume midpoint (plume_start + duration/2)
#
# Only plumes in the retained ("good") list are included in either set of
# statistics, matching the n=17 reported in the manuscript.
# =============================================================================

import os
import pandas as pd
import numpy as np


def extract_good_plumes(folder_path):
    """
    Scan `folder_path` for PNG files that match the naming convention
    ``WMO_*_uvp*.png`` and extract the plume ID (everything before '_uvp').
    Unchanged from bulk_sv_stats.py.
    """
    good_plumes = []
    try:
        all_items = os.listdir(folder_path) if os.path.isdir(folder_path) else [l.strip() for l in open(str(folder_path).rstrip('/') + '.txt') if l.strip()]
        png_files = [item for item in all_items if item.endswith('.png') and item.startswith('WMO_')]

        for file_name in png_files:
            try:
                extracted_name = file_name.split('_uvp')[0]
                good_plumes.append(extracted_name)
            except IndexError:
                print(f"Skipped file (no '_uvp' found): {file_name}")

        print(f"Total PNG files found: {len(png_files)}")
        print(f"Total 'good_plumes' extracted: {len(good_plumes)}")
        return good_plumes

    except FileNotFoundError:
        print(f"Error: The folder path was not found: {folder_path}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    return good_plumes


def compute_plume_durations(frag_avg_results_csv, good_plumes_list):
    """
    Derive plume_start / plume_end / duration_days / DOY for every plume in
    `good_plumes_list`, from the unique (per-plume) plume_start/plume_end
    values already present in North_Atlantic_frag_avg_results.csv (the
    Frag_with_UVP output of Figure_3.py's plume-averaging step) -- these are
    the SAME plume_start/plume_end values used everywhere else downstream
    (e.g. the plume-extent boxes drawn on the Figure 3 map), so this keeps
    the duration numbers reported here consistent with the rest of the
    pipeline's own bookkeeping, rather than a separate recomputation from
    raw profile dates.

    frag_avg_results_csv has one row per (WMO, plume_id, w_s_m_d, K)
    combination, so plume_start/plume_end repeat across w_s/K -- take the
    unique (WMO, plume_id, plume_start, plume_end) combination per plume.

    Returns a DataFrame with one row per matched plume: WMO, plume_id,
    plume_event, plume_start, plume_end, duration_days, midpoint_DOY.
    """
    df = pd.read_csv(frag_avg_results_csv)
    df['WMO'] = df['WMO'].astype(str)
    df['plume_id'] = df['plume_id'].astype(str)
    df['plume_start'] = pd.to_datetime(df['plume_start'])
    df['plume_end'] = pd.to_datetime(df['plume_end'])

    unique_plumes = df[['WMO', 'plume_id', 'plume_start', 'plume_end']].drop_duplicates()

    rows = []
    for _, row in unique_plumes.iterrows():
        plume_event = f"WMO_{row['WMO']}_{row['plume_id']}"
        if plume_event not in good_plumes_list:
            continue
        plume_start, plume_end = row['plume_start'], row['plume_end']
        duration_days = (plume_end - plume_start).days
        midpoint = plume_start + (plume_end - plume_start) / 2
        rows.append({
            'WMO': row['WMO'], 'plume_id': row['plume_id'], 'plume_event': plume_event,
            'plume_start': plume_start, 'plume_end': plume_end,
            'duration_days': duration_days, 'midpoint_DOY': midpoint.dayofyear,
        })

    duration_df = pd.DataFrame(rows)
    matched = len(duration_df)
    print(f"Matched {matched} out of {len(good_plumes_list)} good plume IDs for duration/DOY computation.")
    return duration_df


def report_stats(series, label, unit=''):
    s = series.dropna()
    print(f"\n  {label}")
    print(f"    n      = {len(s)}")
    print(f"    Mean   = {s.mean():.2f} {unit} (+/- {s.std():.2f} {unit} SD)")
    print(f"    Median = {s.median():.2f} {unit}")
    print(f"    Min/Max = {s.min():.2f} / {s.max():.2f} {unit}")


if __name__ == '__main__':
    # --- Paths (adjust to your environment; same convention as
    #     Plume_peak_timing.py / bulk_sv_stats.py) ---
    GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
    SV_PCA_CSV = f'{PLUME_EVENTS}/Data/plume_bulk_sv_for_PCA.csv'
    FRAG_AVG_RESULTS_CSV = f'{FRAG}/Results/North_Atlantic_frag_avg_results.csv'

    good_plumes = extract_good_plumes(GOOD_PLUMES_FOLDER)

    # R2
    all_R2 = []
    for plume in good_plumes:
        R2_df = pd.read_csv(f'{PLUME_EVENTS}/Data/peak_timings/{plume}_sv.csv')
        R2_value = R2_df['R2_sv'].values[0]
        all_R2.append(R2_value)
    print(f"Mean R²   : {np.mean(all_R2):.3f}")
    print(f"Median R² : {np.median(all_R2):.3f}")
    print(f"Std R²    : {np.std(all_R2, ddof=1):.3f}")

    # ---- Bulk sinking-speed (SV) stats ----
    sv_df = pd.read_csv(SV_PCA_CSV)
    # WMO/plume_id dtypes must match duration_df's (both cast to str) for the
    # later merge -- plume_bulk_sv_for_PCA.csv stores WMO as int64 by default.
    sv_df['WMO'] = sv_df['WMO'].astype(str)
    sv_df['plume_id'] = sv_df['plume_id'].astype(str)
    print(f"\n{'='*70}\n  BULK SINKING SPEED (SV)\n{'='*70}")
    report_stats(sv_df['SV_m_d'], 'SV_m_d (bulk sinking speed)', unit='m/d')

    # ---- Plume duration + DOY stats ----
    duration_df = compute_plume_durations(FRAG_AVG_RESULTS_CSV, good_plumes)
    if not duration_df.empty:
        print(f"\n{'='*70}\n  PLUME TOTAL DURATION\n{'='*70}")
        report_stats(duration_df['duration_days'], 'duration_days (plume_start to plume_end)', unit='days')

        print(f"\n{'='*70}\n  PLUME MIDPOINT TIMING (DAY OF YEAR)\n{'='*70}")
        report_stats(duration_df['midpoint_DOY'], 'midpoint_DOY', unit='DOY')

        print(f"\n{'='*70}\n  PER-PLUME TABLE\n{'='*70}")
        merged = pd.merge(duration_df, sv_df, on=['WMO', 'plume_id'], how='left')
        print(merged[['plume_event', 'plume_start', 'plume_end', 'duration_days',
                       'midpoint_DOY', 'SV_m_d']].to_string(index=False))