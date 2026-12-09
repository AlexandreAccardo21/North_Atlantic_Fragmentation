# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Denominator_steady_state_diagnostic.py
#
# Quantifies the mechanism behind the extreme contrib_frag_tot_turnover
# ([f_frag]) uncertainty at 700-900 m (see Results Section 3.3 discussion):
# f_frag = Dbbl / (Dbbl + mbbl), so its denominator (Dbbl + mbbl, the TOTAL
# attenuation rate of the large-particle pool -- proportional to
# -d[bbl]/dt / [bbl]) approaches zero whenever a plume's large-particle pool
# nears local steady state at a given depth.
#
# Compute_rate_uncertainty_robust_sensitivity.py already showed that
# excluding WMO_4903740_plume_2 (or all 3 Briggs-bbl-threshold-flagged
# plumes) does NOT meaningfully narrow the 700-900 m uncertainty envelope
# under the robust median+bootstrap-CI method -- so the instability is not a
# single-plume artifact. This script tests the alternative, basin-wide
# explanation directly: does the FRACTION of plumes sitting near a
# zero-denominator (near-steady-state) condition actually increase with
# depth, peaking around 700-900 m?
#
# Reads the same production CSV used throughout
# (North_Atlantic_frag_results.csv, central parameterization w_s=5, K=2),
# and for every (plume, depth_bin) computes:
#   - denominator = Dbbl + mbbl  (the total attenuation rate; f_frag's
#     denominator)
#   - is the plume "near steady state" at that depth: |denominator| below a
#     threshold, expressed BOTH as an absolute d-1 cutoff and (more
#     informatively) as a fraction of that plume's own basin-typical
#     denominator magnitude (since plumes differ in overall signal strength)
#
# Outputs, per depth bin:
#   - n_plumes_total, n_plumes_near_steady_state, fraction_near_steady_state
#   - median |denominator| across plumes (should shrink with depth if the
#     mechanism is real)
#   - which specific plumes are near-steady-state at each depth (so you can
#     see whether it's a rotating cast of different plumes, not the same one
#     or two repeatedly -- the "basin-wide, not single-plume" claim)
# =============================================================================

import pandas as pd
import numpy as np

# ---- Paths / config ----
FRAG_RESULTS_CSV = f'{FRAG}/Results/North_Atlantic_frag_results.csv'
CENTRAL_WS = 5
CENTRAL_K = 2

# Near-steady-state thresholds. Two complementary definitions are reported:
#   1. ABSOLUTE: |Dbbl + mbbl| < ABS_THRESHOLD (d-1) -- a fixed, easily
#      interpretable cutoff.
#   2. RELATIVE: |Dbbl + mbbl| < REL_FRACTION * (that plume's own median
#      |Dbbl + mbbl| across all its depths) -- accounts for plumes that are
#      just generally weaker/stronger signals overall, flagging a genuine
#      LOCAL dip toward steady state rather than a globally weak plume.
ABS_THRESHOLD = 0.01   # d-1
REL_FRACTION = 0.25    # 25% of the plume's own typical |denominator|


def load_central_case():
    df = pd.read_csv(FRAG_RESULTS_CSV)
    df = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)].copy()
    df['plume_event'] = 'WMO_' + df['WMO'].astype(str) + '_' + df['plume_id'].astype(str)
    return df


def per_temporal_bin_denominator(df):
    """
    Dbbl and mbbl are reported per (plume_event, depth_binned, temporal_bin).
    Average across temporal bins first (within a plume/depth) to get one
    denominator value per plume per depth, matching the granularity the
    robust budget itself aggregates over.
    """
    grouped = (
        df.groupby(['plume_event', 'depth_binned'], as_index=False)
        .agg(Dbbl_mean=('Dbbl', 'mean'), mbbl_mean=('mbbl', 'mean'))
    )
    grouped['denominator'] = grouped['Dbbl_mean'] + grouped['mbbl_mean']
    return grouped


def report_steady_state_prevalence(grouped):
    # Each plume's own typical |denominator| magnitude, for the relative
    # threshold.
    plume_typical = (
        grouped.groupby('plume_event')['denominator']
        .apply(lambda s: np.median(np.abs(s)))
        .rename('plume_typical_abs_denom')
    )
    grouped = grouped.merge(plume_typical, on='plume_event', how='left')

    grouped['near_ss_absolute'] = grouped['denominator'].abs() < ABS_THRESHOLD
    grouped['near_ss_relative'] = grouped['denominator'].abs() < (
        REL_FRACTION * grouped['plume_typical_abs_denom']
    )

    print(f"\n{'='*90}\n  DENOMINATOR (Dbbl + mbbl) NEAR-STEADY-STATE PREVALENCE BY DEPTH\n{'='*90}")
    print(f"  Absolute threshold: |denominator| < {ABS_THRESHOLD} d-1")
    print(f"  Relative threshold: |denominator| < {REL_FRACTION*100:.0f}% of that plume's own typical |denominator|\n")

    summary_rows = []
    for depth, sub in grouped.groupby('depth_binned'):
        n_total = len(sub)
        n_abs = sub['near_ss_absolute'].sum()
        n_rel = sub['near_ss_relative'].sum()
        median_abs_denom = sub['denominator'].abs().median()
        summary_rows.append({
            'depth_binned': depth,
            'n_plumes_total': n_total,
            'n_near_ss_absolute': n_abs,
            'frac_near_ss_absolute': n_abs / n_total,
            'n_near_ss_relative': n_rel,
            'frac_near_ss_relative': n_rel / n_total,
            'median_abs_denominator': median_abs_denom,
        })
    summary_df = pd.DataFrame(summary_rows).sort_values('depth_binned')
    print(summary_df.to_string(index=False))

    # Layer-level rollup matching the manuscript's three mesopelagic layers
    # plus the specific 700-900 m range under discussion.
    layers = {
        'Upper mesopelagic (200-400 m)': (200, 400),
        'Mid mesopelagic (400-700 m)': (400, 700),
        '700-900 m (flagged range)': (700, 900),
        'Deepest (900-1000 m)': (900, 1000),
    }
    print(f"\n{'='*90}\n  LAYER-LEVEL ROLLUP\n{'='*90}")
    for label, (zmin, zmax) in layers.items():
        sub = summary_df[(summary_df['depth_binned'] >= zmin) & (summary_df['depth_binned'] < zmax)]
        if sub.empty:
            continue
        print(f"\n  {label}")
        print(f"    mean fraction near-steady-state (absolute threshold): {sub['frac_near_ss_absolute'].mean():.2f}")
        print(f"    mean fraction near-steady-state (relative threshold): {sub['frac_near_ss_relative'].mean():.2f}")
        print(f"    mean median |denominator| across bins: {sub['median_abs_denominator'].mean():.4f} d-1")

    # Which plumes, specifically, are flagged near-steady-state at 700-900 m
    # -- to check whether it's a rotating cast (basin-wide mechanism) or
    # repeatedly the same 1-2 plumes (single-plume artifact).
    print(f"\n{'='*90}\n  WHICH PLUMES ARE FLAGGED NEAR-STEADY-STATE AT EACH 700-900 m DEPTH BIN\n{'='*90}")
    zoom = grouped[(grouped['depth_binned'] >= 700) & (grouped['depth_binned'] < 900)]
    for depth, sub in zoom.groupby('depth_binned'):
        flagged_rel = sub[sub['near_ss_relative']]['plume_event'].tolist()
        flagged_abs = sub[sub['near_ss_absolute']]['plume_event'].tolist()
        print(f"\n  depth_binned = {depth}")
        print(f"    near-steady-state (relative threshold): {flagged_rel}")
        print(f"    near-steady-state (absolute threshold): {flagged_abs}")

    return summary_df, grouped


if __name__ == '__main__':
    df = load_central_case()
    grouped = per_temporal_bin_denominator(df)
    report_steady_state_prevalence(grouped)