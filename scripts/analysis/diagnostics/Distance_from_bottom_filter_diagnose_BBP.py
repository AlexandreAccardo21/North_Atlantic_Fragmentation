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
# Diagnostic_bottom_distance_filter_impact_BBP_spikes.py
#
# Read-only diagnostic for the bbp-spikes pipeline - mirrors
# Diagnostic_bottom_distance_filter_impact.py (the UVP version), but adapted
# to how distance_from_bottom must be RECONSTRUCTED for the bbp-spikes
# signal rather than read directly.
#
# WHY RECONSTRUCTED, NOT READ DIRECTLY:
# The bbp-spikes large-particle signal for each plume is read from a
# SEPARATE per-float file (test_BBP_data_WMO_{WMO}.csv, its own Pressure
# grid), which has no distance_from_bottom column of its own.
# distance_from_bottom only exists in the UVP-derived per-plume CSV
# (PLUME_DF_FOLDER/{plume_id}.csv). This diagnostic backs out the seafloor
# depth per profile date from that UVP file (seafloor = Pressure_dbar +
# distance_from_bottom, averaged per date - should be ~constant per cast),
# then reconstructs distance_from_bottom for each bbp-spikes row using ITS
# OWN Pressure_dbar and that seafloor depth. This is exactly the logic now
# wired into Initialization_rates_BBP_spikes_NEW.py, so the numbers here
# should match what that script would remove.
#
# Nothing is filtered/modified/written back anywhere real - this only
# reports what WOULD happen, same as the UVP diagnostic.
# =============================================================================

import os
import pandas as pd

import Frag_functions as frag_func

# =============================================================================
# 0.  Configuration - identical to Initialization_rates_BBP_spikes_NEW.py
# =============================================================================
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'
BBP_SPIKED_FOLDER = f'{RAW}/BBP_data'

OUT_DIR = f'{FRAG}/Diagnostics'
os.makedirs(OUT_DIR, exist_ok=True)

THRESHOLDS_TO_TEST = [500, 750, 1000, 1250, 1500]
PRIMARY_THRESHOLD = 1000

DEPTH_BIN_EDGES = [200, 400, 600, 800, 1000]
DEPTH_BIN_LABELS = ['200-400m', '400-600m', '600-800m', '800-1000m']


def load_all_plumes_bbp():
    good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
    print(f"Total plumes to check: {len(good_plumes)}")

    records = []
    missing_seafloor_info, missing_bbp_file, missing_uvp_file = [], [], []

    for plume_id in good_plumes:
        uvp_path = os.path.join(PLUME_DF_FOLDER, f"{plume_id}.csv")
        if not os.path.exists(uvp_path):
            missing_uvp_file.append(plume_id)
            continue

        uvp_df = pd.read_csv(uvp_path)
        uvp_df['WMO'] = uvp_df['WMO'].astype(str)

        if 'distance_from_bottom' not in uvp_df.columns or 'Pressure_dbar' not in uvp_df.columns:
            missing_seafloor_info.append(plume_id)
            continue

        seafloor_by_date = uvp_df.assign(
            seafloor_depth_dbar=uvp_df['Pressure_dbar'] + uvp_df['distance_from_bottom']
        ).groupby(['WMO', 'date'], as_index=False)['seafloor_depth_dbar'].mean()

        WMO = uvp_df['WMO'].iloc[0]
        bbp_path = os.path.join(BBP_SPIKED_FOLDER, f'test_BBP_data_WMO_{WMO}.csv')
        if not os.path.exists(bbp_path):
            missing_bbp_file.append(plume_id)
            continue

        bbp_df = pd.read_csv(bbp_path)
        bbp_df = bbp_df[['WMO', 'date', 'Pressure [dbar]']].rename(
            columns={'Pressure [dbar]': 'Pressure_dbar'}
        )
        bbp_df['WMO'] = bbp_df['WMO'].astype(str)

        merged = bbp_df.merge(seafloor_by_date, on=['WMO', 'date'], how='left')
        merged = merged.dropna(subset=['seafloor_depth_dbar'])  # only rows we can judge
        merged['distance_from_bottom'] = (
            merged['seafloor_depth_dbar'] - merged['Pressure_dbar']
        )
        merged['plume_id'] = plume_id
        merged['depth_binned'] = merged['Pressure_dbar'].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=50))
        )
        records.append(merged)

    if missing_seafloor_info:
        print(f"[NOTE] {len(missing_seafloor_info)} plume(s) had no usable "
              f"distance_from_bottom/Pressure_dbar in the UVP file: {missing_seafloor_info}")
    if missing_bbp_file:
        print(f"[NOTE] {len(missing_bbp_file)} plume(s) had no bbp-spikes file on disk: {missing_bbp_file}")
    if missing_uvp_file:
        print(f"[NOTE] {len(missing_uvp_file)} plume(s) had no UVP CSV file on disk: {missing_uvp_file}")

    if not records:
        raise SystemExit("No usable plumes found - nothing to diagnose.")

    return pd.concat(records, ignore_index=True)


def threshold_sweep(all_df, thresholds):
    print(f"\n{'=' * 70}\nBasin-wide threshold sweep (all plumes, bbp-spikes rows pooled)\n{'=' * 70}")
    total = len(all_df)
    for t in thresholds:
        n_removed = (all_df['distance_from_bottom'] < t).sum()
        print(f"  threshold = {t:>5} m   ->  {n_removed:>6} / {total} rows removed "
              f"({100 * n_removed / total:5.1f}%)")


def per_plume_impact(all_df, threshold):
    print(f"\n{'=' * 70}\nPer-plume impact at threshold = {threshold} m (bbp-spikes rows)\n{'=' * 70}")

    rows = []
    for plume_id, sub in all_df.groupby('plume_id'):
        n_total = len(sub)
        removed_mask = sub['distance_from_bottom'] < threshold
        n_removed = removed_mask.sum()

        kept = sub[~removed_mask]
        depth_bins_before = set(pd.cut(sub['Pressure_dbar'], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS).dropna().unique())
        depth_bins_after = set(pd.cut(kept['Pressure_dbar'], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS).dropna().unique())
        depth_bins_lost_entirely = depth_bins_before - depth_bins_after

        rows.append({
            'plume_id': plume_id,
            'n_rows_total': n_total,
            'n_rows_removed': int(n_removed),
            'pct_rows_removed': round(100 * n_removed / n_total, 1) if n_total else float('nan'),
            'depth_bins_lost_entirely': ', '.join(sorted(depth_bins_lost_entirely)) if depth_bins_lost_entirely else '-',
        })

    impact_df = pd.DataFrame(rows).sort_values('pct_rows_removed', ascending=False)
    print(impact_df.to_string(index=False))
    return impact_df


def per_depth_bin_impact(all_df, threshold):
    print(f"\n{'=' * 70}\nBasin-wide impact by depth bin at threshold = {threshold} m (bbp-spikes rows)\n{'=' * 70}")

    df = all_df.copy()
    df['depth_bin'] = pd.cut(df['Pressure_dbar'], bins=DEPTH_BIN_EDGES, labels=DEPTH_BIN_LABELS)
    df = df.dropna(subset=['depth_bin'])

    rows = []
    for depth_bin, sub in df.groupby('depth_bin', observed=True):
        n_total = len(sub)
        n_removed = (sub['distance_from_bottom'] < threshold).sum()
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
    all_df = load_all_plumes_bbp()

    threshold_sweep(all_df, THRESHOLDS_TO_TEST)

    plume_impact_df = per_plume_impact(all_df, PRIMARY_THRESHOLD)
    bin_impact_df = per_depth_bin_impact(all_df, PRIMARY_THRESHOLD)

    plume_path = f'{OUT_DIR}/bottom_distance_filter_impact_BBP_spikes_per_plume.csv'
    bin_path = f'{OUT_DIR}/bottom_distance_filter_impact_BBP_spikes_per_depth_bin.csv'
    plume_impact_df.to_csv(plume_path, index=False)
    bin_impact_df.to_csv(bin_path, index=False)

    print(f"\nSaved: {plume_path}")
    print(f"Saved: {bin_path}")