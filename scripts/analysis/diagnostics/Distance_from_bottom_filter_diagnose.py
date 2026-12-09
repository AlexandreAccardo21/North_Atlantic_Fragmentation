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
# Diagnostic_bottom_distance_filter_impact.py
#
# Read-only diagnostic - run BEFORE adding a distance_from_bottom exclusion
# to Initialization_rates.py. Answers: "how many measurements would I lose,
# and where (which depth bins), if I drop every row with
# distance_from_bottom < MIN_DIST_FROM_BOTTOM?"
#
# distance_from_bottom is computed PER ROW (per depth/pressure measurement),
# not per profile, so this filter removes individual rows within a profile -
# specifically the deepest rows of a cast, which are also the rows that feed
# the deepest depth_binned bins (the ones most relevant to your 600-1000 m
# "resuspension" concern). This script quantifies that overlap directly, so
# you can see whether the filter would just trim a bit of noise or whether it
# would gut entire (depth_bin x temporal_bin) cells that
# Initialization_rates.py depends on.
#
# Nothing is removed or modified anywhere - this only reports what WOULD
# happen. Uses the same plume list / paths / depth-binning convention
# (DEPTH_BIN_WIDTH=50 via frag_func.bin_midpoint) as Initialization_rates.py.
# =============================================================================

import os
import pandas as pd

import Frag_functions as frag_func

# =============================================================================
# 0.  Configuration - identical to Initialization_rates.py
# =============================================================================
PROJECT_ROOT = ROOT  # repository root (see config.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

OUT_DIR = f'{FRAG}/Diagnostics'
os.makedirs(OUT_DIR, exist_ok=True)

COL = 'distance_from_bottom'
DEPTH_COL = 'Pressure_dbar'
DEPTH_BIN_WIDTH = 50  # matches Initialization_rates.py

# Candidate threshold(s) to test - the main one Alex asked for (1000 m) plus
# a couple of neighbors so you can see the sensitivity of the cutoff choice.
THRESHOLDS_TO_TEST = [500, 750, 1000, 1250, 1500]
PRIMARY_THRESHOLD = 1000

# Mesopelagic depth-bin edges used by the fragmentation-rate pipeline
DEPTH_BIN_EDGES = [200, 400, 600, 800, 1000]
DEPTH_BIN_LABELS = ['200-400m', '400-600m', '600-800m', '800-1000m']


def load_all_plumes():
    good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
    print(f"Total plumes to check: {len(good_plumes)}")

    records = []
    missing_col_plumes, missing_depth_plumes, missing_file_plumes = [], [], []

    for plume_id in good_plumes:
        full_path = os.path.join(PLUME_DF_FOLDER, f"{plume_id}.csv")
        if not os.path.exists(full_path):
            missing_file_plumes.append(plume_id)
            continue

        plume_df = pd.read_csv(full_path)

        if COL not in plume_df.columns:
            missing_col_plumes.append(plume_id)
            continue
        if DEPTH_COL not in plume_df.columns:
            missing_depth_plumes.append(plume_id)
            continue

        sub = plume_df[['WMO', 'date', DEPTH_COL, COL]].copy()
        sub['plume_id'] = plume_id
        sub['depth_binned'] = sub[DEPTH_COL].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
        )
        records.append(sub)

    if missing_col_plumes:
        print(f"[NOTE] {len(missing_col_plumes)} plume(s) had no '{COL}' column: {missing_col_plumes}")
    if missing_depth_plumes:
        print(f"[NOTE] {len(missing_depth_plumes)} plume(s) had no '{DEPTH_COL}' column: {missing_depth_plumes}")
    if missing_file_plumes:
        print(f"[NOTE] {len(missing_file_plumes)} plume(s) had no CSV file on disk: {missing_file_plumes}")

    if not records:
        raise SystemExit("No usable plume CSVs found - nothing to diagnose.")

    return pd.concat(records, ignore_index=True)


def threshold_sweep(all_df, thresholds):
    """
    Basin-wide (all plumes pooled) row-loss sweep across several candidate
    thresholds, so you can see how sensitive the loss is to the exact cutoff.
    """
    print(f"\n{'=' * 70}\nBasin-wide threshold sweep (all plumes, all rows pooled)\n{'=' * 70}")
    total = len(all_df)
    for t in thresholds:
        n_removed = (all_df[COL] < t).sum()
        print(f"  threshold = {t:>5} m   ->  {n_removed:>6} / {total} rows removed "
              f"({100 * n_removed / total:5.1f}%)")


def per_plume_impact(all_df, threshold):
    """
    Per-plume row-loss table at the chosen threshold: how many rows/profiles
    are affected, and whether ANY (depth_bin) is left with zero rows after
    filtering (which would break that depth bin for that plume downstream).
    """
    print(f"\n{'=' * 70}\nPer-plume impact at threshold = {threshold} m\n{'=' * 70}")

    rows = []
    for plume_id, sub in all_df.groupby('plume_id'):
        n_total = len(sub)
        removed_mask = sub[COL] < threshold
        n_removed = removed_mask.sum()

        kept = sub[~removed_mask]
        depth_bins_before = set(pd.cut(sub[DEPTH_COL], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS).dropna().unique())
        depth_bins_after = set(pd.cut(kept[DEPTH_COL], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS).dropna().unique())
        depth_bins_lost_entirely = depth_bins_before - depth_bins_after

        rows.append({
            'plume_id': plume_id,
            'n_rows_total': n_total,
            'n_rows_removed': int(n_removed),
            'pct_rows_removed': round(100 * n_removed / n_total, 1),
            'depth_bins_lost_entirely': ', '.join(sorted(depth_bins_lost_entirely)) if depth_bins_lost_entirely else '-',
        })

    impact_df = pd.DataFrame(rows).sort_values('pct_rows_removed', ascending=False)
    print(impact_df.to_string(index=False))
    return impact_df


def per_depth_bin_impact(all_df, threshold):
    """
    Basin-wide breakdown by depth_bin: what fraction of each depth bin's
    rows would be removed. This is the key check for the "resuspension
    mostly hits the deepest layer" hypothesis - if the 800-1000m row-loss
    percentage is much higher than shallower bins, that supports it AND
    warns you that this is the bin you'll have the least data left in.
    """
    print(f"\n{'=' * 70}\nBasin-wide impact by depth bin at threshold = {threshold} m\n{'=' * 70}")

    df = all_df.copy()
    df['depth_bin'] = pd.cut(df[DEPTH_COL], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS)
    df = df.dropna(subset=['depth_bin'])

    rows = []
    for depth_bin, sub in df.groupby('depth_bin', observed=True):
        n_total = len(sub)
        n_removed = (sub[COL] < threshold).sum()
        rows.append({
            'depth_bin': depth_bin,
            'n_rows_total': n_total,
            'n_rows_removed': int(n_removed),
            'pct_rows_removed': round(100 * n_removed / n_total, 1) if n_total else float('nan'),
        })

    bin_impact_df = pd.DataFrame(rows).set_index('depth_bin').reindex(DEPTH_BIN_LABELS).reset_index()
    print(bin_impact_df.to_string(index=False))
    return bin_impact_df


if __name__ == '__main__':
    all_df = load_all_plumes()

    threshold_sweep(all_df, THRESHOLDS_TO_TEST)

    plume_impact_df = per_plume_impact(all_df, PRIMARY_THRESHOLD)
    bin_impact_df = per_depth_bin_impact(all_df, PRIMARY_THRESHOLD)

    plume_path = f'{OUT_DIR}/bottom_distance_filter_impact_per_plume.csv'
    bin_path = f'{OUT_DIR}/bottom_distance_filter_impact_per_depth_bin.csv'
    #plume_impact_df.to_csv(plume_path, index=False)
    #bin_impact_df.to_csv(bin_path, index=False)

    #print(f"\nSaved: {plume_path}")
    #print(f"Saved: {bin_path}")