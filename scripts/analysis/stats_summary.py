# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Frag_rate_depth_layer_summary.py
#
# Produces the exact numbers needed to write/update the manuscript's
# "Magnitude and distribution of fragmentation rates" results paragraph
# (the depth-layer part - basin-scale, central parameterization, Fig. 3b/3c),
# with UVP and bbp-spikes side by side in a SINGLE combined table (not two
# separate tables) for direct comparison.
#
# METHODOLOGY (per Alex's decision):
#   1. NO EXCLUSION. Negative and out-of-[0,1] contrib_frag_tot_turnover
#      values are kept as-is - per Nathan's comment #43, negative Dbbl means
#      net aggregation and out-of-range D*bbl is genuine method uncertainty,
#      not something to filter out or clip.
#   2. MEDIAN across a plume's temporal bins per depth layer (Briggs SM p.8),
#      not the mean - the primary per-plume number.
#   3. Basin-scale layer summary = MEAN +/- SE (standard error) across the
#      N plume-level medians (Briggs SM p.8).
#
# Depth layers reported:
#   - Merged bins (3): Upper mesopelagic (200-400), Mid mesopelagic
#                       (400-800), Lower mesopelagic (800-1000) - matches
#                       the manuscript's prose grouping.
#   - Whole water column (200-1000 m) - for the basin-scale opening sentence.
# =============================================================================

import pandas as pd
import numpy as np

CENTRAL_WS = 5
CENTRAL_K = 2

MERGED_BINS = [200, 400, 800, 1000]
MERGED_LABELS = ['Upper mesopelagic (200-400m)',
                  'Mid mesopelagic (400-800m)',
                  'Lower mesopelagic (800-1000m)']

ALL_LABELS = MERGED_LABELS + ['Whole column (200-1000m)']

UVP_PATH = f'{FRAG}/Results/North_Atlantic_frag_results.csv'
BBP_PATH = f'{FRAG}/Results_with_bbp_spikes/North_Atlantic_frag_results_with_bbp_spikes.csv'


def _plume_level_by_layer(df, bin_edges, bin_labels):
    """
    Subset to the central case, assign each row to a depth layer, then take
    the MEDIAN of frag_rate and contrib_frag_tot_turnover across temporal
    bins WITHIN each (WMO, plume_id, depth layer) - one row per plume per
    layer. No rows are excluded.
    """
    central_df = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)].copy()
    central_df['depth_layer'] = pd.cut(
        central_df['depth_binned'], bins=bin_edges, labels=bin_labels
    )
    central_df = central_df.dropna(subset=['depth_layer'])

    per_plume = central_df.groupby(
        ['WMO', 'plume_id', 'depth_layer'], observed=True
    ).agg(
        frag_rate=('frag_rate', 'median'),
        contrib=('contrib_frag_tot_turnover', 'median'),
    ).reset_index()

    return per_plume


def _layer_summary(per_plume, bin_labels):
    """MEAN +/- SE across plumes for each depth layer, plus n_plumes."""
    summary = per_plume.groupby('depth_layer', observed=True).agg(
        frag_rate_mean=('frag_rate', 'mean'),
        frag_rate_sd=('frag_rate', 'std'),
        contrib_mean=('contrib', 'mean'),
        contrib_sd=('contrib', 'std'),
        n_plumes=('frag_rate', 'size'),
    ).reindex(bin_labels).reset_index()

    summary['frag_rate_se'] = summary['frag_rate_sd'] / np.sqrt(summary['n_plumes'])
    summary['contrib_se'] = summary['contrib_sd'] / np.sqrt(summary['n_plumes'])

    summary['contrib_mean_pct'] = summary['contrib_mean'] * 100
    summary['contrib_se_pct'] = summary['contrib_se'] * 100

    return summary


def _full_summary(file_path):
    """
    Runs the merged (3-layer) + whole-column summaries for one results file
    and returns a single dataframe indexed by depth_layer, covering all 4
    rows (Upper / Mid / Lower mesopelagic + Whole column).
    """
    df = pd.read_csv(file_path)

    per_plume_merged = _plume_level_by_layer(df, MERGED_BINS, MERGED_LABELS)
    merged_summary = _layer_summary(per_plume_merged, MERGED_LABELS)

    per_plume_whole = _plume_level_by_layer(df, [200, 1000], ['Whole column (200-1000m)'])
    whole_summary = _layer_summary(per_plume_whole, ['Whole column (200-1000m)'])

    combined = pd.concat([merged_summary, whole_summary], ignore_index=True)
    combined = combined.set_index('depth_layer').reindex(ALL_LABELS)
    return combined


def generate_comparison_table(uvp_path=UVP_PATH, bbp_path=BBP_PATH, round_dp=3):
    """
    Builds ONE combined side-by-side table: rows = depth layers, columns =
    UVP and bbp-spikes frag_rate/contribution (mean +/- SE) plus n_plumes
    for each source, so you can compare the two directly without cross-
    referencing two separate printouts.
    """
    uvp = _full_summary(uvp_path)
    bbp = _full_summary(bbp_path)

    table = pd.DataFrame(index=ALL_LABELS)
    table['UVP_n'] = uvp['n_plumes']
    table['UVP_frag_rate_mean'] = uvp['frag_rate_mean'].round(round_dp)
    table['UVP_frag_rate_SE'] = uvp['frag_rate_se'].round(round_dp)
    table['UVP_contrib_pct_mean'] = uvp['contrib_mean_pct'].round(round_dp)
    table['UVP_contrib_pct_SE'] = uvp['contrib_se_pct'].round(round_dp)

    table['BBP_n'] = bbp['n_plumes']
    table['BBP_frag_rate_mean'] = bbp['frag_rate_mean'].round(round_dp)
    table['BBP_frag_rate_SE'] = bbp['frag_rate_se'].round(round_dp)
    table['BBP_contrib_pct_mean'] = bbp['contrib_mean_pct'].round(round_dp)
    table['BBP_contrib_pct_SE'] = bbp['contrib_se_pct'].round(round_dp)

    return table


def print_comparison_table(table):
    print(f"\n{'=' * 100}")
    print("UVP vs. bbp-spikes fragmentation-rate summary (central parameterization: "
          f"w_bbs={CENTRAL_WS} m/d, K={CENTRAL_K})")
    print("Per-plume aggregation: MEDIAN across temporal bins. "
          "Layer-level: MEAN +/- SE across plumes. No exclusion applied.")
    print('=' * 100)
    print(table.to_string())


if __name__ == '__main__':
    comparison_table = generate_comparison_table()
    print_comparison_table(comparison_table)

    # Optional: save for direct copy-paste into the SM/manuscript table.
    # comparison_table.to_csv('UVP_vs_BBP_frag_rate_depth_layer_comparison.csv')