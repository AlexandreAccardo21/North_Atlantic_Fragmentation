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
# Diagnostic_contrib_uncertainty_outliers_robust.py
#
# Read-only diagnostic for the ROBUST (median + bootstrap-CI) uncertainty
# budget produced by Compute_rate_uncertainties_robust.py - the counterpart
# to Diagnostic_contrib_uncertainty_outliers.py, which was built for the
# original mean/t-SE budget (Compute_rate_uncertainties.py).
#
# WHY A SEPARATE DIAGNOSTIC: switching the across-plume summary statistic
# from mean/SD to median + bootstrap CI (see chat discussion) makes the
# reported uncertainty far less sensitive to any single plume - but "far
# less sensitive" isn't "completely insensitive." At some depths (per Alex's
# observation, notably ~800 m) the robust bootstrap CI is still wide, which
# means either (a) one plume is still leveraging the bootstrap resamples
# disproportionately (the median is only degrees-of-freedom-robust, not
# immune, especially with few plumes, e.g. n=11-16 here), or (b) the
# disagreement among plumes at that depth is genuinely more distributed
# (no single culprit) - both are useful, different things to know, and this
# script tells you which one it is.
#
# Method: for each depth bin, at the central w_s=5, K=2 case,
#   1. Take each plume's median value across its own temporal bins (same
#      Step A as everywhere else in this pipeline - no rows excluded).
#   2. Compute the bootstrap-CI width (upper - lower percentile of the
#      resampled medians) using ALL plumes at that depth.
#   3. For each plume, recompute the SAME bootstrap CI width with that one
#      plume left out ("leave-one-out"), and record how much the width
#      shrinks (or grows) as a result.
#   4. Report, per depth, the plume whose removal shrinks the CI width the
#      most - this is the plume "driving" the robust uncertainty there.
#
# This mirrors Diagnostic_contrib_uncertainty_outliers.py's leave-one-out
# logic exactly, just applied to the bootstrap CI width instead of the raw
# SD, so the two diagnostics are directly comparable: e.g. does the plume
# identified as the outlier here match the one already flagged in the
# original (mean/SD) diagnostic, or has switching to a robust statistic
# actually surfaced a DIFFERENT plume as the dominant driver at some depths?
#
# Independent of Compute_rate_uncertainties_robust.py and Diagnostic_contrib_
# uncertainty_outliers.py - no shared functions, nothing filtered or written
# back to the real pipeline.
# =============================================================================

import numpy as np
import pandas as pd

RESULTS_PATH = f'{FRAG}/Results/North_Atlantic_frag_results.csv'

CENTRAL_WS = 5
CENTRAL_K = 2

N_BOOTSTRAP = 5000
CI_LOWER_PCT, CI_UPPER_PCT = 2.5, 97.5
RANDOM_SEED = 12345

TARGET_VAR = 'contrib_frag_tot_turnover'


def per_plume_medians(df):
    """
    Median across a plume's temporal bins, at the central w_s/K case, per
    (WMO, plume_id, depth_binned). Also carries the median of Dbbl/mbbl/denom
    (Dbbl+mbbl) so the ratio-instability hypothesis can be checked directly.
    Mirrors Frag_functions.get_global_profile() Step A - no rows excluded.
    """
    central = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)].copy()
    central['denom'] = central['Dbbl'] + central['mbbl']

    per_plume = central.groupby(['WMO', 'plume_id', 'depth_binned'], as_index=False).agg(
        Dbbl=('Dbbl', 'median'),
        mbbl=('mbbl', 'median'),
        denom=('denom', 'median'),
        contrib=(TARGET_VAR, 'median'),
    )
    return per_plume


def bootstrap_ci_width(values, n_boot=N_BOOTSTRAP, rng=None):
    """Percentile bootstrap CI width (upper - lower) for the median of `values`."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return 0.0
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)
    resample_idx = rng.integers(0, n, size=(n_boot, n))
    boot_medians = np.median(values[resample_idx], axis=1)
    lo, hi = np.percentile(boot_medians, [CI_LOWER_PCT, CI_UPPER_PCT])
    return hi - lo


def leave_one_out_impact_robust(per_plume, n_boot=N_BOOTSTRAP):
    """
    For each depth bin, for each plume present, compute the bootstrap CI
    width using all OTHER plumes (leave-one-out) and compare to the width
    with everyone included. The plume whose removal shrinks the width the
    most is the one most responsible for the robust uncertainty there.
    """
    records = []
    rng = np.random.default_rng(RANDOM_SEED)

    for depth, sub in per_plume.groupby('depth_binned'):
        sub = sub.dropna(subset=['contrib'])
        n = len(sub)
        if n < 3:
            continue
        width_all = bootstrap_ci_width(sub['contrib'].values, n_boot=n_boot, rng=rng)

        best = None
        for _, row in sub.iterrows():
            rest = sub.drop(row.name)
            width_wo = bootstrap_ci_width(rest['contrib'].values, n_boot=n_boot, rng=rng)
            reduction_pct = 100 * (width_all - width_wo) / width_all if width_all > 0 else np.nan
            record = {
                'depth_binned': depth,
                'n_plumes': n,
                'ci_width_all_plumes': width_all,
                'candidate_plume': f"{row['WMO']}_{row['plume_id']}",
                'candidate_contrib': row['contrib'],
                'candidate_Dbbl': row['Dbbl'],
                'candidate_mbbl': row['mbbl'],
                'candidate_denom_Dbbl_plus_mbbl': row['denom'],
                'ci_width_without_candidate': width_wo,
                'pct_ci_width_reduction_if_removed': reduction_pct,
            }
            if best is None or reduction_pct > best['pct_ci_width_reduction_if_removed']:
                best = record
        records.append(best)

    return pd.DataFrame(records).sort_values('depth_binned')


if __name__ == '__main__':
    df = pd.read_csv(RESULTS_PATH)
    per_plume = per_plume_medians(df)

    print("=" * 100)
    print("LEAVE-ONE-OUT IMPACT (ROBUST/BOOTSTRAP): which single plume, if removed, "
          "most shrinks the bootstrap-CI width of contrib_frag_tot_turnover "
          "at each depth?")
    print("=" * 100)
    loo = leave_one_out_impact_robust(per_plume)
    pd.set_option('display.width', 160)
    print(loo.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nDepths sorted by CI width (widest first) - '~800 m' corresponds "
          "to the 775/825 m bins:")
    print(loo.sort_values('ci_width_all_plumes', ascending=False)
          [['depth_binned', 'n_plumes', 'ci_width_all_plumes', 'candidate_plume',
            'pct_ci_width_reduction_if_removed']]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    import os
    out_dir = f'{FRAG}/Diagnostics'
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/contrib_uncertainty_leave_one_out_robust.csv'
    loo.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")