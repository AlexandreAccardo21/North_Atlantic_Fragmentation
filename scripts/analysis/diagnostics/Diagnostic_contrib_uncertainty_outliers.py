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
# Diagnostic_contrib_uncertainty_outliers.py
#
# Read-only diagnostic explaining WHY contrib_frag_tot_turnover (D*bbl) has a
# much larger natural (inter-plume) uncertainty than frag_rate (Dbbl), even
# though the uncertainty-propagation code (Frag_functions.compute_uncertainty_
# budget) treats both identically.
#
# Root cause under test: contrib_frag_tot_turnover = Dbbl / (Dbbl + mbbl), and
# Dbbl + mbbl = -dbbl_dt/bbl (straight from Briggs et al. 2020 Eq. 1) - a
# quantity independent of the w_s/K tuning parameters, that can be close to
# zero for an individual plume at a given depth (i.e. the large-particle pool
# is close to steady state there). Dividing by a near-zero, sign-changing
# denominator is classic "ratio of small numbers" instability: a single such
# plume can dominate the inter-plume standard deviation at that depth, far
# more than it would dominate Dbbl alone (which isn't divided by anything).
#
# This script, for each depth bin (at the central w_s=5, K=2 case):
#   1. Computes each plume's per-depth MEDIAN Dbbl, mbbl, denom (Dbbl+mbbl),
#      and contrib_frag_tot_turnover across its temporal bins - mirroring
#      Frag_functions.get_global_profile()'s Step A exactly.
#   2. Computes the inter-plume SD of contrib at that depth using all plumes,
#      then re-computes it with each single plume left out ("leave-one-out"),
#      to quantify how much each individual plume is inflating the spread.
#   3. Reports, per depth bin, the plume whose removal reduces the SD (and
#      therefore delta_natural in the uncertainty budget) the most, alongside
#      that plume's |denom| (small = supports the ratio-instability
#      hypothesis) and its contrib value (large/opposite-signed = the visible
#      symptom).
#
# Nothing is filtered or written back into the real pipeline - this is purely
# diagnostic, to give concrete, citable numbers for the manuscript's
# uncertainty/limitations discussion.
# =============================================================================

import numpy as np
import pandas as pd

RESULTS_PATH = f'{FRAG}/Results/North_Atlantic_frag_results.csv'

CENTRAL_WS = 5
CENTRAL_K = 2


def per_plume_medians(df):
    """
    Mirrors Frag_functions.get_global_profile() Step A: median across a
    plume's temporal bins, at the central w_s/K case, per (WMO, plume_id,
    depth_binned). Also carries the median of the raw Dbbl/mbbl/denom so we
    can test the ratio-instability hypothesis directly.
    """
    central = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)].copy()
    central['denom'] = central['Dbbl'] + central['mbbl']

    per_plume = central.groupby(['WMO', 'plume_id', 'depth_binned'], as_index=False).agg(
        Dbbl=('Dbbl', 'median'),
        mbbl=('mbbl', 'median'),
        denom=('denom', 'median'),
        frag_rate=('frag_rate', 'median'),
        contrib=('contrib_frag_tot_turnover', 'median'),
    )
    return per_plume


def leave_one_out_impact(per_plume):
    """
    For each depth bin, for each plume present, compute the SD of contrib
    across all OTHER plumes at that depth (leave-one-out), and compare to the
    SD with everyone included. The plume whose removal shrinks the SD the
    most is the one most responsible for inflating delta_natural there.
    """
    records = []
    for depth, sub in per_plume.groupby('depth_binned'):
        sub = sub.dropna(subset=['contrib'])
        n = len(sub)
        if n < 3:
            continue
        sd_all = sub['contrib'].std()

        best = None
        for _, row in sub.iterrows():
            rest = sub[sub['plume_id'] != row['plume_id']] if (sub['plume_id'] == row['plume_id']).sum() == 1 else sub.drop(row.name)
            sd_wo = rest['contrib'].std()
            reduction_pct = 100 * (sd_all - sd_wo) / sd_all if sd_all > 0 else np.nan
            record = {
                'depth_binned': depth,
                'n_plumes': n,
                'sd_all_plumes': sd_all,
                'candidate_plume': f"{row['WMO']}_{row['plume_id']}",
                'candidate_contrib': row['contrib'],
                'candidate_Dbbl': row['Dbbl'],
                'candidate_mbbl': row['mbbl'],
                'candidate_denom_Dbbl_plus_mbbl': row['denom'],
                'sd_without_candidate': sd_wo,
                'pct_sd_reduction_if_removed': reduction_pct,
            }
            if best is None or reduction_pct > best['pct_sd_reduction_if_removed']:
                best = record
        records.append(best)

    return pd.DataFrame(records).sort_values('depth_binned')


def denom_rank_check(per_plume):
    """
    Independent check of the ratio-instability hypothesis: at each depth,
    is the plume with the SMALLEST |Dbbl + mbbl| (closest to a steady-state,
    near-zero-denominator large-particle pool) also the plume with the most
    extreme (furthest from the bin's median) contrib value? If so, that's
    direct evidence the outlier is a denominator artifact, not just generic
    plume-to-plume noise.
    """
    records = []
    for depth, sub in per_plume.groupby('depth_binned'):
        sub = sub.dropna(subset=['contrib', 'denom']).copy()
        if len(sub) < 3:
            continue
        med_contrib = sub['contrib'].median()
        sub['abs_denom'] = sub['denom'].abs()
        sub['dist_from_median_contrib'] = (sub['contrib'] - med_contrib).abs()

        smallest_denom_row = sub.loc[sub['abs_denom'].idxmin()]
        most_extreme_row = sub.loc[sub['dist_from_median_contrib'].idxmax()]

        records.append({
            'depth_binned': depth,
            'n_plumes': len(sub),
            'smallest_|denom|_plume': f"{smallest_denom_row['WMO']}_{smallest_denom_row['plume_id']}",
            'smallest_|denom|_value': smallest_denom_row['denom'],
            'that_plume_contrib': smallest_denom_row['contrib'],
            'most_extreme_contrib_plume': f"{most_extreme_row['WMO']}_{most_extreme_row['plume_id']}",
            'most_extreme_contrib_value': most_extreme_row['contrib'],
            'same_plume': (smallest_denom_row['WMO'], smallest_denom_row['plume_id']) ==
                          (most_extreme_row['WMO'], most_extreme_row['plume_id']),
        })
    return pd.DataFrame(records).sort_values('depth_binned')


if __name__ == '__main__':
    df = pd.read_csv(RESULTS_PATH)
    per_plume = per_plume_medians(df)

    print("=" * 100)
    print("LEAVE-ONE-OUT IMPACT: which single plume, if removed, most reduces the "
          "inter-plume SD of contrib_frag_tot_turnover at each depth?")
    print("=" * 100)
    loo = leave_one_out_impact(per_plume)
    pd.set_option('display.width', 160)
    print(loo.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 100)
    print("RATIO-INSTABILITY CHECK: is the plume with the smallest |Dbbl+mbbl| "
          "denominator also the most extreme contrib value at that depth?")
    print("=" * 100)
    check = denom_rank_check(per_plume)
    print(check.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    n_match = check['same_plume'].sum()
    print(f"\n{n_match}/{len(check)} depth bins: the smallest-|denom| plume IS the "
          f"most extreme contrib outlier at that depth.")

    out_dir = f'{FRAG}/Diagnostics'
    import os
    os.makedirs(out_dir, exist_ok=True)
    loo.to_csv(f'{out_dir}/contrib_uncertainty_leave_one_out.csv', index=False)
    check.to_csv(f'{out_dir}/contrib_uncertainty_denom_instability_check.csv', index=False)
    print(f"\nSaved: {out_dir}/contrib_uncertainty_leave_one_out.csv")
    print(f"Saved: {out_dir}/contrib_uncertainty_denom_instability_check.csv")