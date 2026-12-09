# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Compute_rate_uncertainties_robust.py
#
# ROBUST (median + bootstrap-CI) alternative to Compute_rate_uncertainties.py
# / Compute_rate_uncertainties_BBP_spikes_NEW.py, for frag_rate and
# contrib_frag_tot_turnover.
#
# WHY THIS SCRIPT EXISTS (see chat discussion):
# contrib_frag_tot_turnover = Dbbl / (Dbbl + mbbl) is a ratio, and for a
# handful of individual plumes at certain depths, Dbbl + mbbl (algebraically
# equal to -dbbl_dt/bbl, i.e. the net rate of change of the large-particle
# pool) is close to zero - the pool is nearly in steady state there. Dividing
# by a near-zero, sign-changing denominator produces occasional wildly large
# per-plume values (confirmed empirically: Diagnostic_contrib_uncertainty_
# outliers.py shows a single plume can account for 50-95% of the inter-plume
# spread at a given depth). The original compute_uncertainty_budget()
# (Compute_rate_uncertainties.py) summarizes across plumes with a MEAN and a
# t-based standard error - both of which are exactly the statistics most
# distorted by one or two extreme values.
#
# This script keeps every design decision Alex made for the original budget
# (no exclusion of any plume/value; median-first aggregation within a plume's
# temporal bins; quadrature combination of natural + ws + K + wbbl
# uncertainty; wbbl uncertainty only applied to frag_rate, not to the
# contribution, per Briggs et al. 2020's own finding that w_l cancels in the
# ratio) and changes exactly ONE thing: the across-plume summary at the
# "natural variability" step goes from (mean, t x SE) to (median, percentile
# bootstrap CI). This is the standard fix for a heavy-tailed/outlier-prone
# distribution - it doesn't hide, exclude, or reweight any individual plume's
# value, it just reports the basin-scale estimate using a statistic that
# isn't dominated by one or two of them.
#
# This script is entirely independent of Compute_rate_uncertainties.py /
# Compute_rate_uncertainties_BBP_spikes_NEW.py and Frag_functions.
# compute_uncertainty_budget() - no shared functions, so the two pipelines
# can be run, inspected, and compared side by side without one affecting the
# other. Outputs are saved to a clearly separate 'Uncertainty_Budget_Robust'
# folder with '_Robust' filenames, so the two sets of numbers/figures can
# never be confused for one another.
# =============================================================================
import os
import numpy as np
import pandas as pd

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'

CENTRAL_WS, CENTRAL_K = 5, 2
WS_MIN, WS_MAX = 0, 10
K_MIN, K_MAX = 1, 4

N_BOOTSTRAP = 10000
CI_LOWER_PCT, CI_UPPER_PCT = 2.5, 97.5
RANDOM_SEED = 12345

# One entry per (input results file, output subfolder, targets). Both the
# UVP-only pipeline and the bbp-spikes pipeline are processed the same way.
PIPELINES = [
    {
        'label': 'UVP',
        'results_path': f'{DATA_ROOT}/Results/North_Atlantic_frag_results.csv',
        'output_dir': f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust',
    },
    {
        'label': 'bbp-spikes',
        'results_path': f'{DATA_ROOT}/Results_with_bbp_spikes/North_Atlantic_frag_results_with_bbp_spikes.csv',
        'output_dir': f'{DATA_ROOT}/Results_with_bbp_spikes/Uncertainty_Budget_Robust',
    },
]

TARGETS = [
    {'var_name': 'frag_rate', 'apply_wbbl': True, 'filename': 'Global_Uncert_Budget_FragRate_Robust.csv'},
    {'var_name': 'contrib_frag_tot_turnover', 'apply_wbbl': False, 'filename': 'Global_Uncert_Budget_ContribFrag_Robust.csv'},
]


# =============================================================================
# Core logic
# =============================================================================
def per_plume_medians(df, ws_val, k_val, target_col):
    """
    Step A (unchanged from Frag_functions.get_global_profile): median across
    a plume's temporal bins, at a given (w_s, K), grouped by
    ['WMO', 'plume_id', 'depth_binned'] (plume_id alone is not unique across
    floats, so WMO must be included). No rows are excluded.
    """
    subset = df[(df['w_s_m_d'] == ws_val) & (df['K'] == k_val)].copy()
    subset = subset.dropna(subset=[target_col])
    return subset.groupby(['WMO', 'plume_id', 'depth_binned'])[target_col].median().reset_index()


def median_profile(df, ws_val, k_val, target_col):
    """Median (not mean) of the per-plume medians, per depth bin, plus n."""
    plume_meds = per_plume_medians(df, ws_val, k_val, target_col)
    stats = plume_meds.groupby('depth_binned')[target_col].agg(
        median='median', count='count'
    ).reset_index()
    return stats, plume_meds


def bootstrap_ci(values, n_boot=N_BOOTSTRAP, lo_pct=CI_LOWER_PCT, hi_pct=CI_UPPER_PCT, rng=None):
    """
    Percentile bootstrap CI for the MEDIAN of `values` (one value per
    independent plume). Resample plumes with replacement n_boot times,
    recompute the median each time, and take the [lo_pct, hi_pct] percentiles
    of that distribution as the 95% CI. This is the standard nonparametric
    alternative to a t x SE interval, and it is specifically robust to one
    or two extreme values in `values` (the median resists them; a mean/SD
    based interval does not).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan
    if n == 1:
        return values[0], values[0], values[0]

    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)
    resample_idx = rng.integers(0, n, size=(n_boot, n))
    boot_medians = np.median(values[resample_idx], axis=1)
    lo, hi = np.percentile(boot_medians, [lo_pct, hi_pct])
    return np.median(values), lo, hi


def compute_uncertainty_budget_robust(df, target_var, apply_wbbl_error=True):
    """
    Robust counterpart to Frag_functions.compute_uncertainty_budget():
    same structure (natural variability + ws + K + wbbl, combined in
    quadrature), but the natural-variability step uses median + bootstrap
    percentile CI across plumes instead of mean + t x SE.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # --- A. Baseline & natural (inter-plume) variability, via bootstrap ---
    _, central_plume_meds = median_profile(df, CENTRAL_WS, CENTRAL_K, target_var)
    rows = []
    for depth, sub in central_plume_meds.groupby('depth_binned'):
        med, lo, hi = bootstrap_ci(sub[target_var].values, rng=rng)
        rows.append({
            'depth_binned': depth,
            'count': sub[target_var].notna().sum(),
            f'{target_var}_median': med,
            'delta_natural_lower': med - lo,
            'delta_natural_upper': hi - med,
        })
    baseline_df = pd.DataFrame(rows).sort_values('depth_binned').reset_index(drop=True)

    def _median_only(ws_val, k_val):
        stats, _ = median_profile(df, ws_val, k_val, target_var)
        return stats[['depth_binned', 'median']].rename(columns={'median': f'{target_var}_median'})

    # --- B. Ws sensitivity (point difference of medians, not bootstrapped -
    #     these represent a systematic/deterministic bound, same convention
    #     as the original quadrature budget) ---
    ws_min_prof = _median_only(WS_MIN, CENTRAL_K)
    ws_max_prof = _median_only(WS_MAX, CENTRAL_K)
    baseline_df = baseline_df.merge(ws_min_prof, on='depth_binned', how='left', suffixes=('', '_ws_min'))
    baseline_df = baseline_df.merge(ws_max_prof, on='depth_binned', how='left', suffixes=('', '_ws_max'))
    baseline_df['delta_ws_lower'] = (baseline_df[f'{target_var}_median'] - baseline_df[f'{target_var}_median_ws_min']).abs()
    baseline_df['delta_ws_upper'] = (baseline_df[f'{target_var}_median_ws_max'] - baseline_df[f'{target_var}_median']).abs()

    # --- C. K sensitivity ---
    k_min_prof = _median_only(CENTRAL_WS, K_MIN)
    k_max_prof = _median_only(CENTRAL_WS, K_MAX)
    baseline_df = baseline_df.merge(k_min_prof, on='depth_binned', how='left', suffixes=('', '_k_min'))
    baseline_df = baseline_df.merge(k_max_prof, on='depth_binned', how='left', suffixes=('', '_k_max'))
    baseline_df['delta_k_lower'] = (baseline_df[f'{target_var}_median'] - baseline_df[f'{target_var}_median_k_min']).abs()
    baseline_df['delta_k_upper'] = (baseline_df[f'{target_var}_median_k_max'] - baseline_df[f'{target_var}_median']).abs()

    # --- D. Wbbl (large-particle sinking speed) sensitivity - frag_rate only,
    #     matching Briggs' own finding that this term cancels in the ratio
    #     and is therefore not applied to contrib_frag_tot_turnover. ---
    if apply_wbbl_error and f'{target_var}_wbbl_lower' in df.columns:
        wbbl_lo_prof, _ = median_profile(df, CENTRAL_WS, CENTRAL_K, f'{target_var}_wbbl_lower')
        wbbl_hi_prof, _ = median_profile(df, CENTRAL_WS, CENTRAL_K, f'{target_var}_wbbl_upper')
        wbbl_lo_prof = wbbl_lo_prof[['depth_binned', 'median']].rename(columns={'median': f'{target_var}_wbbl_lower_median'})
        wbbl_hi_prof = wbbl_hi_prof[['depth_binned', 'median']].rename(columns={'median': f'{target_var}_wbbl_upper_median'})
        baseline_df = baseline_df.merge(wbbl_lo_prof, on='depth_binned', how='left')
        baseline_df = baseline_df.merge(wbbl_hi_prof, on='depth_binned', how='left')
        baseline_df['delta_wbbl_lower'] = (baseline_df[f'{target_var}_median'] - baseline_df[f'{target_var}_wbbl_lower_median']).abs()
        baseline_df['delta_wbbl_upper'] = (baseline_df[f'{target_var}_wbbl_upper_median'] - baseline_df[f'{target_var}_median']).abs()
    else:
        baseline_df['delta_wbbl_lower'] = 0.0
        baseline_df['delta_wbbl_upper'] = 0.0

    delta_cols = ['delta_ws_lower', 'delta_ws_upper', 'delta_k_lower', 'delta_k_upper',
                  'delta_wbbl_lower', 'delta_wbbl_upper']
    baseline_df[delta_cols] = baseline_df[delta_cols].fillna(0)

    # --- E. Combine in quadrature (same convention as the original budget;
    #     natural term is now the bootstrap half-width, not t x SE) ---
    baseline_df['total_uncert_lower'] = np.sqrt(
        baseline_df['delta_natural_lower']**2 + baseline_df['delta_ws_lower']**2 +
        baseline_df['delta_k_lower']**2 + baseline_df['delta_wbbl_lower']**2
    )
    baseline_df['total_uncert_upper'] = np.sqrt(
        baseline_df['delta_natural_upper']**2 + baseline_df['delta_ws_upper']**2 +
        baseline_df['delta_k_upper']**2 + baseline_df['delta_wbbl_upper']**2
    )

    baseline_df['lower_bound'] = baseline_df[f'{target_var}_median'] - baseline_df['total_uncert_lower']
    baseline_df['upper_bound'] = baseline_df[f'{target_var}_median'] + baseline_df['total_uncert_upper']

    # No [0,1] clipping for either variable - same "no exclusion, no
    # clipping" policy as the rest of this pipeline (comment #43).
    cols_to_keep = [
        'depth_binned', 'count', f'{target_var}_median',
        'delta_natural_lower', 'delta_natural_upper',
        'delta_ws_lower', 'delta_ws_upper', 'delta_k_lower', 'delta_k_upper',
        'delta_wbbl_lower', 'delta_wbbl_upper',
        'total_uncert_lower', 'total_uncert_upper', 'lower_bound', 'upper_bound',
    ]
    return baseline_df[cols_to_keep]


def add_wbbl_error_columns(frag_results):
    """
    Precomputes frag_rate_wbbl_lower/frag_rate_wbbl_upper, matching
    Compute_rate_uncertainties.py's (the original, non-robust script's)
    inline logic exactly (lines 72-86 there) -- this step was missing from
    this script entirely, which is why compute_uncertainty_budget_robust()
    always fell through to its `else: delta_wbbl = 0.0` branch for
    frag_rate, silently defaulting the w_bbl term to zero instead of
    computing it. Ported over unchanged so the robust budget's w_bbl term
    is comparable to the original (non-robust) budget's, with only the
    across-plume aggregation step (median + bootstrap-CI vs. mean + t*SE)
    differing between the two, as intended.

    Dbbl = Wbbl * (d_bbl/dz): error in Wbbl (the bulk sinking speed
    regression, big_part_SV +/- big_part_SV_std from Plume_peak_timing.py)
    propagates linearly to Dbbl/frag_rate. Only applied to frag_rate, never
    to contrib_frag_tot_turnover (see TARGETS' apply_wbbl=False for that
    target, and the module docstring's note re: Briggs et al. 2020's
    finding that w_l cancels in the ratio).
    """
    if 'big_part_SV' in frag_results.columns and 'big_part_SV_std' in frag_results.columns:
        relative_error_wbbl = frag_results['big_part_SV_std'] / frag_results['big_part_SV']
        frag_results['frag_rate_wbbl_upper'] = (
            frag_results['frag_rate'] + np.abs(frag_results['Dbbl'] * relative_error_wbbl)
        )
        frag_results['frag_rate_wbbl_lower'] = (
            frag_results['frag_rate'] - np.abs(frag_results['Dbbl'] * relative_error_wbbl)
        )
    else:
        print("  [WARNING] big_part_SV / big_part_SV_std columns missing -- "
              "frag_rate's w_bbl uncertainty term will default to 0 (not computed).")
    return frag_results




# =============================================================================
# Backscattering-efficiency (Qbb) term - added for the revised manuscript
# =============================================================================
# The rates are recomputed EXACTLY for Qbb at the bounds of its empirical
# calibration (Compute_Qbb_calibration_sensitivity.py: 95% bootstrap CI of the
# basin-median effective efficiency) with Frag_functions.rescale_rates_for_qbb
# (only bbl in the mass-balance denominator depends on Qbb). delta_Q is the
# point difference of the basin median profiles (same convention as the w_s and
# K terms) and is combined in quadrature with the four existing terms. The
# spike-based (bbp-spikes) pipeline does not use Qbb, so its delta_Q is zero.
import Frag_functions as frag_func  # noqa: E402

QBB_SUMMARY = f'{QBB}/Qbb_calibration_summary.csv'


def qbb_bounds():
    if not os.path.exists(QBB_SUMMARY):
        raise FileNotFoundError(f'{QBB_SUMMARY} not found - run Compute_Qbb_calibration_sensitivity.py first.')
    s = pd.read_csv(QBB_SUMMARY, index_col=0)['value']
    return float(s['Qeff_basin_CI95_low']), float(s['Qeff_basin_CI95_high'])


def _median_profile_only(df, target_var):
    stats, _ = median_profile(df, CENTRAL_WS, CENTRAL_K, target_var)
    return stats.set_index('depth_binned')['median']


def add_qbb_term(result_df, frag_results_rho, target_var, q_low, q_high, q_ref=BBP_CONSTANT_CENTRAL):
    """Add delta_Q_lower/upper to a robust budget and recompute the totals/bounds."""
    out = result_df.copy().set_index('depth_binned')
    base = out[f'{target_var}_median']
    p_lo = _median_profile_only(frag_func.rescale_rates_for_qbb(frag_results_rho, q_low / q_ref), target_var)
    p_hi = _median_profile_only(frag_func.rescale_rates_for_qbb(frag_results_rho, q_high / q_ref), target_var)
    dev = pd.concat([p_lo - base, p_hi - base], axis=1)
    out['delta_Q_lower'] = (-dev).clip(lower=0).max(axis=1).reindex(out.index).fillna(0)
    out['delta_Q_upper'] = dev.clip(lower=0).max(axis=1).reindex(out.index).fillna(0)
    for b in ['lower', 'upper']:
        out[f'total_uncert_{b}'] = np.sqrt(out[f'delta_natural_{b}']**2 + out[f'delta_ws_{b}']**2 +
                                           out[f'delta_k_{b}']**2 + out[f'delta_wbbl_{b}']**2 +
                                           out[f'delta_Q_{b}']**2)
    out['lower_bound'] = out[f'{target_var}_median'] - out['total_uncert_lower']
    out['upper_bound'] = out[f'{target_var}_median'] + out['total_uncert_upper']
    cols = [c for c in result_df.columns if c != 'depth_binned']
    i = cols.index('delta_wbbl_upper') + 1
    cols = cols[:i] + ['delta_Q_lower', 'delta_Q_upper'] + cols[i:]
    return out.reset_index()[['depth_binned'] + cols]


if __name__ == '__main__':
    q_low, q_high = qbb_bounds()
    print(f"Qbb term: empirical 95% CI of the effective efficiency = {q_low:.4f}-{q_high:.4f} "
          f"(central value {BBP_CONSTANT_CENTRAL})")
    for pipeline in PIPELINES:
        print(f"\n{'=' * 70}\n{pipeline['label']}: {pipeline['results_path']}\n{'=' * 70}")
        if not os.path.exists(pipeline['results_path']):
            print(f"  [SKIP] File not found: {pipeline['results_path']}")
            continue

        os.makedirs(pipeline['output_dir'], exist_ok=True)
        frag_results = pd.read_csv(pipeline['results_path'])
        frag_results = add_wbbl_error_columns(frag_results)
        uses_qbb = pipeline['label'] == 'UVP'
        if uses_qbb:
            frag_results_rho = frag_func.attach_bbl_bbs_ratio(frag_results, DATA_ROOT)

        for target in TARGETS:
            result_df = compute_uncertainty_budget_robust(
                frag_results, target_var=target['var_name'],
                apply_wbbl_error=target['apply_wbbl'],
            )
            stem = target['filename'].replace('.csv', '')
            # budget with the four original terms only (kept for traceability)
            result_df.to_csv(f"{pipeline['output_dir']}/{stem}_without_Qbb_term.csv", index=False)
            if uses_qbb:
                final_df = add_qbb_term(result_df, frag_results_rho, target['var_name'], q_low, q_high)
                # sensitivity: literature-style factor-2 and factor-3 ranges (worst cases)
                for lab, (lo, hi) in {'x2': (0.5, 2.0), 'x3': (1 / 3, 3.0)}.items():
                    add_qbb_term(result_df, frag_results_rho, target['var_name'],
                                 lo * BBP_CONSTANT_CENTRAL, hi * BBP_CONSTANT_CENTRAL).to_csv(
                        f"{QBB}/{stem}_Qbb_range_{lab}.csv", index=False)
            else:
                final_df = result_df.copy()
                i = list(final_df.columns).index('delta_wbbl_upper') + 1
                final_df.insert(i, 'delta_Q_lower', 0.0)
                final_df.insert(i + 1, 'delta_Q_upper', 0.0)
            save_path = f"{pipeline['output_dir']}/{target['filename']}"
            final_df.to_csv(save_path, index=False)
            print(f"-> Saved robust (median + bootstrap-CI) {target['var_name']} "
                  f"budget (incl. Qbb term) to {save_path}")

    print("\nAll robust uncertainty processing complete.")
