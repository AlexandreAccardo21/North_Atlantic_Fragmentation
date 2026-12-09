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
# Diagnostic_merge_timestamp_mismatch.py
#
# Read-only, basin-wide diagnostic for a merge-key bug identified while
# investigating why contrib_frag_tot_turnover looked so unstable for
# WMO_1902695_plume_1 (and others) around 425-875 m.
#
# THE BUG: Fragmentation_rates.py merges three per-plume intermediate files
# written by Initialization_rates.py -
#   {plume_id}_big_part_df.csv    (bbl, dbbl_dt)
#   {plume_id}_small_part_df.csv  (bbs)
#   {plume_id}_dbbs_dt_w{w}.csv   (dbbs_dt, per sinking speed w)
# - on an EXACT match of ['depth_binned', 'temporal_bin',
# 'linear_peak_timing_centered_filled']. That timestamp is computed
# independently in each of the three files (likely via slightly different
# floating-point timedelta arithmetic), and can differ between files by as
# little as one second for what is conceptually the exact same temporal
# bin. An exact-match merge treats that as a non-match, and pandas' left
# merge silently fills the result with NaN instead of erroring - so a
# perfectly good small-particle or dbbs_dt estimate can vanish from the
# final Dbbl/contrib_frag_tot_turnover calculation without any warning.
#
# Confirmed directly on WMO_1902695_plume_1: rounding the timestamp to the
# nearest minute in all three files before merging took the number of
# failed joins from 23/80 rows down to 1/80, and recovered full 5/5
# temporal-bin coverage at every depth that had looked artificially sparse
# (425, 475, 775, 825, 875 m) - exactly reproducing the pattern that showed
# up as "1 valid Dbbl out of 5" in the final results and drove the
# contrib_frag_tot_turnover instability there.
#
# WHAT THIS SCRIPT DOES: for every good plume and every small-particle
# sinking speed in SMALL_PART_SV, it replicates Fragmentation_rates.py's
# exact three-way merge (no data is excluded/modified/rewritten - this is
# purely diagnostic) and reports:
#   - rows_total                      : rows in big_part_df (the base of
#                                        the merge chain)
#   - rows_failed_join_exact          : rows where the CURRENT exact-match
#                                        merge produces a NaN dbbs_dt (i.e.
#                                        the bug, as it stands today)
#   - rows_failed_join_after_rounding : rows still unmatched after rounding
#                                        the timestamp to the nearest minute
#                                        in all three files (this is what
#                                        the fix would look like)
#   - pct_recovered_by_rounding       : how much of the gap the rounding
#                                        fix would close
#
# This tells you exactly how widespread the bug is across the whole basin
# (not just the two plumes flagged earlier) before any fix is made to
# Fragmentation_rates.py / Fragmentation_rates_BBP_spikes_NEW.py.
# =============================================================================

import os
import numpy as np
import pandas as pd

import Frag_functions as frag_func

PROJECT_ROOT = ROOT  # repository root (see config.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
DATA_ROOT = f'{FRAG}'

SMALL_PART_SV = [0, 5, 10]
ROUND_TO = 'min'  # candidate fix: round linear_peak_timing_centered_filled to this resolution before merging

MERGE_KEYS = ['depth_binned', 'temporal_bin', 'linear_peak_timing_centered_filled']


def load_plume_files(plume_id):
    """Load the three intermediate files for one plume, for every w in
    SMALL_PART_SV. Returns None (with a reason) if any required file is
    missing."""
    big_path = f'{DATA_ROOT}/{plume_id}_big_part_df.csv'
    small_path = f'{DATA_ROOT}/{plume_id}_small_part_df.csv'

    if not os.path.exists(big_path) or not os.path.exists(small_path):
        return None, None, {}

    big_part_df = pd.read_csv(big_path)
    small_part_df = pd.read_csv(small_path)

    rate_dfs = {}
    for w in SMALL_PART_SV:
        rate_path = f'{DATA_ROOT}/{plume_id}_dbbs_dt_w{w}.csv'
        if os.path.exists(rate_path):
            rate_dfs[w] = pd.read_csv(rate_path)

    return big_part_df, small_part_df, rate_dfs


def check_merge_mismatch(big_part_df, small_part_df, rate_df):
    """
    Replicates Fragmentation_rates.py's exact merge, then repeats it after
    rounding the timestamp in all three (copied) dataframes, to quantify how
    many rows the timestamp-precision mismatch is silently dropping.
    """
    rows_total = len(big_part_df)

    # As it happens today (exact match)
    merged_exact = big_part_df.merge(small_part_df, on=MERGE_KEYS, how='left')
    merged_exact = merged_exact.merge(rate_df, on=MERGE_KEYS, how='left')
    n_failed_exact = merged_exact['mean_dbbs_dt'].isna().sum()

    # Candidate fix: round the timestamp before merging
    big_r = big_part_df.copy()
    small_r = small_part_df.copy()
    rate_r = rate_df.copy()
    for d in (big_r, small_r, rate_r):
        d['linear_peak_timing_centered_filled'] = (
            pd.to_datetime(d['linear_peak_timing_centered_filled']).dt.round(ROUND_TO)
        )
    merged_rounded = big_r.merge(small_r, on=MERGE_KEYS, how='left')
    merged_rounded = merged_rounded.merge(rate_r, on=MERGE_KEYS, how='left')
    n_failed_rounded = merged_rounded['mean_dbbs_dt'].isna().sum()

    return rows_total, n_failed_exact, n_failed_rounded


if __name__ == '__main__':
    good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
    print(f"Checking {len(good_plumes)} plumes x {len(SMALL_PART_SV)} sinking speeds "
          f"for the merge-timestamp mismatch...\n")

    records = []
    skipped = []

    for plume_id in good_plumes:
        big_part_df, small_part_df, rate_dfs = load_plume_files(plume_id)
        if big_part_df is None:
            skipped.append(plume_id)
            continue

        for w, rate_df in rate_dfs.items():
            rows_total, n_failed_exact, n_failed_rounded = check_merge_mismatch(
                big_part_df, small_part_df, rate_df
            )
            pct_failed_exact = 100 * n_failed_exact / rows_total if rows_total else np.nan
            pct_recovered = (
                100 * (n_failed_exact - n_failed_rounded) / n_failed_exact
                if n_failed_exact > 0 else np.nan
            )
            records.append({
                'plume_id': plume_id,
                'w_s': w,
                'rows_total': rows_total,
                'rows_failed_join_exact': n_failed_exact,
                'pct_failed_join_exact': pct_failed_exact,
                'rows_failed_join_after_rounding': n_failed_rounded,
                'pct_recovered_by_rounding': pct_recovered,
            })

    if skipped:
        print(f"[NOTE] {len(skipped)} plume(s) missing required files, skipped: {skipped}\n")

    results_df = pd.DataFrame(records)
    pd.set_option('display.width', 160)

    print("=" * 100)
    print("PER-PLUME / PER-SINKING-SPEED MERGE MISMATCH SUMMARY")
    print("=" * 100)
    print(results_df.sort_values('pct_failed_join_exact', ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\n" + "=" * 100)
    print("BASIN-WIDE SUMMARY")
    print("=" * 100)
    total_rows = results_df['rows_total'].sum()
    total_failed_exact = results_df['rows_failed_join_exact'].sum()
    total_failed_rounded = results_df['rows_failed_join_after_rounding'].sum()
    print(f"Total (plume x w_s) rows checked:            {total_rows}")
    print(f"Rows failing the join today (exact match):    {total_failed_exact} "
          f"({100 * total_failed_exact / total_rows:.1f}%)")
    print(f"Rows still failing after rounding to nearest '{ROUND_TO}': {total_failed_rounded} "
          f"({100 * total_failed_rounded / total_rows:.1f}%)")
    print(f"Overall reduction from rounding fix: "
          f"{100 * (total_failed_exact - total_failed_rounded) / total_failed_exact:.1f}%"
          if total_failed_exact > 0 else "No failures found.")

    n_plumes_affected = results_df.loc[results_df['rows_failed_join_exact'] > 0, 'plume_id'].nunique()
    print(f"\nPlumes with at least one dropped row today: {n_plumes_affected} / {len(good_plumes)}")

    out_dir = f'{DATA_ROOT}/Diagnostics'
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/merge_timestamp_mismatch_summary.csv'
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")