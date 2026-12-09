# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Compute_rate_uncertainties_robust_sensitivity.py
#
# PRIMARY vs. SENSITIVITY comparison for the ROBUST (median + bootstrap-CI)
# uncertainty budget, mirroring how Briggs et al. (2020) present their
# Method 1A (primary, with QC exclusions) alongside Method 1B (a simpler
# sensitivity check without those exclusions) side by side (their Fig. S11),
# rather than picking one and hiding the other.
#
# CONTEXT: Diagnostic_briggs_bbl_threshold_check.py found that 3 of our 17
# plumes (WMO_4903740_plume_1, WMO_4903634_plume_4, WMO_4903740_plume_2) have
# bbl concentrations below the 4x10^-5 m^-1 threshold Briggs et al. (2020)
# themselves used to exclude low-precision fits from their primary method.
# But a follow-up (Diagnostic_dominant_plume_bbs_behavior.py) showed that
# removing all 3 of those plumes barely changed the CI width at the deepest,
# most uncertain depths - and that only ONE of them, WMO_4903740_plume_2,
# actually dominates the leave-one-out uncertainty (at 9 of 14 depths,
# 275-825 m) AND shows an anomalous deep bbs upturn near Briggs' own
# 850-900 m blank-calibration window. The other two flagged plumes
# (4903740_plume_1, 4903634_plume_4) each dominate only one isolated depth
# and show no such anomaly - ordinary single-plume ratio-instability
# instances, not evidence of a shared mechanism.
#
# This script therefore reports THREE things side by side, mirroring how
# Briggs et al. (2020) present their Method 1A vs. Method 1B sensitivity
# check (their Fig. S11) rather than picking one and hiding the others:
#
#   PRIMARY               : the full 17-plume robust budget (identical to
#                            Compute_rate_uncertainties_robust.py - no plume
#                            excluded; remains the headline result).
#   SENSITIVITY (3 plumes): the robust budget with all 3 Briggs-bbl-threshold
#                            -flagged plumes removed (the original check).
#   SENSITIVITY (plume_2) : the robust budget with ONLY WMO_4903740_plume_2
#                            removed - the specific, better-targeted test of
#                            whether this single outlier plume accounts for
#                            most of the depth-dependent uncertainty growth.
#
# This script does NOT modify, replace, or overwrite the existing
# Compute_rate_uncertainties_robust.py outputs (or the previous, 3-plume-only
# version of this script's outputs) - it reuses compute_uncertainty_budget_
# robust() directly (not reimplemented) and writes clearly-named comparison
# files/figures per scenario to the same 'Uncertainty_Budget_Robust_
# Sensitivity' folder, so every scenario's numbers can be inspected side by
# side without any of them being overwritten by another.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Compute_rate_uncertainty_robust as robust

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'
FIG_DIR = f'{OUT}/analysis_figures/Diagnostics'

# The 3 plumes flagged by Diagnostic_briggs_bbl_threshold_check.py as falling
# below Briggs et al. (2020)'s own bbl exclusion threshold. Edit this list if
# a rerun of that diagnostic flags a different set.
FLAGGED_PLUMES_ALL3 = [
    ('4903740', 'plume_1'),
    ('4903634', 'plume_4'),
    ('4903740', 'plume_2'),
]

# The single plume identified by Diagnostic_dominant_plume_bbs_behavior.py as
# the actual common driver of most depths' uncertainty (dominant at 9/14
# depths) AND showing the anomalous deep bbs upturn near Briggs' blank
# window - a more targeted sensitivity test than excluding all 3 bbl-flagged
# plumes together.
FLAGGED_PLUME_2_ONLY = [
    ('4903740', 'plume_2'),
]

# Each scenario: a label (used in filenames/titles/legends) and the list of
# (WMO, plume_id) pairs to exclude for that scenario's sensitivity budget.
SENSITIVITY_SCENARIOS = [
    {
        'name': 'excl_3_bbl_flagged',
        'label': '3 low-bbl plumes excluded',
        'plumes': FLAGGED_PLUMES_ALL3,
    },
    {
        'name': 'excl_plume2_only',
        'label': 'WMO_4903740_plume_2 excluded only',
        'plumes': FLAGGED_PLUME_2_ONLY,
    },
]

PIPELINES = [
    {
        'label': 'UVP',
        'results_path': f'{DATA_ROOT}/Results/North_Atlantic_frag_results.csv',
        'output_dir': f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust_Sensitivity',
        'fig_subdir': 'UVP',
    },
    {
        'label': 'bbp-spikes',
        'results_path': f'{DATA_ROOT}/Results_with_bbp_spikes/North_Atlantic_frag_results_with_bbp_spikes.csv',
        'output_dir': f'{DATA_ROOT}/Results_with_bbp_spikes/Uncertainty_Budget_Robust_Sensitivity',
        'fig_subdir': 'bbp_spikes',
    },
]

TARGETS = [
    {'var_name': 'frag_rate', 'apply_wbbl': True,
     'filename_template': 'Global_Uncert_Budget_FragRate_Robust_PrimaryVs_{scenario}.csv',
     'ylabel': 'frag_rate (Dbbl, d$^{-1}$)'},
    {'var_name': 'contrib_frag_tot_turnover', 'apply_wbbl': False,
     'filename_template': 'Global_Uncert_Budget_ContribFrag_Robust_PrimaryVs_{scenario}.csv',
     'ylabel': 'contrib_frag_tot_turnover (D*bbl)'},
]


# =============================================================================
# Core logic
# =============================================================================
def exclude_flagged_plumes(df, flagged_plumes):
    """Return a copy of df with the flagged (WMO, plume_id) pairs removed.
    Nothing else about the dataframe (rows for other plumes, all columns) is
    touched."""
    df = df.copy()
    df['WMO'] = df['WMO'].astype(str)
    flagged_set = {(str(wmo), pid) for wmo, pid in flagged_plumes}
    mask = df.apply(lambda r: (r['WMO'], r['plume_id']) in flagged_set, axis=1)
    n_removed = mask.sum()
    return df[~mask].reset_index(drop=True), n_removed


def build_comparison_table(primary_df, sensitivity_df, target_var):
    """Merge the primary (all 17 plumes) and sensitivity (flagged plumes
    excluded) robust budgets side by side, per depth, with an explicit
    interval-width comparison."""
    med_col = f'{target_var}_median'
    p = primary_df[['depth_binned', 'count', med_col, 'lower_bound', 'upper_bound']].copy()
    s = sensitivity_df[['depth_binned', 'count', med_col, 'lower_bound', 'upper_bound']].copy()

    p['ci_width'] = p['upper_bound'] - p['lower_bound']
    s['ci_width'] = s['upper_bound'] - s['lower_bound']

    merged = p.merge(s, on='depth_binned', how='outer', suffixes=('_primary', '_sensitivity'))
    merged = merged.sort_values('depth_binned').reset_index(drop=True)

    merged['ci_width_change'] = merged['ci_width_sensitivity'] - merged['ci_width_primary']
    merged['pct_ci_width_change'] = np.where(
        merged['ci_width_primary'] > 0,
        100 * merged['ci_width_change'] / merged['ci_width_primary'],
        np.nan,
    )
    return merged


def plot_primary_vs_sensitivity(merged, target_var, ylabel, scenario_label, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    med_col = f'{target_var}_median'

    ax.plot(merged['depth_binned'], merged[f'{med_col}_primary'], color='#3E0851', lw=2.5,
            marker='o', label='Primary (all 17 plumes)')
    ax.fill_between(merged['depth_binned'], merged['lower_bound_primary'], merged['upper_bound_primary'],
                     color='#3E0851', alpha=0.15)

    ax.plot(merged['depth_binned'], merged[f'{med_col}_sensitivity'], color='#F9A03F', lw=2.5,
            ls='--', marker='s', label=f'Sensitivity ({scenario_label})')
    ax.fill_between(merged['depth_binned'], merged['lower_bound_sensitivity'], merged['upper_bound_sensitivity'],
                     color='#F9A03F', alpha=0.20)

    ax.axhline(0, color='grey', lw=1, ls=':')
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel(ylabel)
    ax.set_title('Robust median + bootstrap-CI: primary vs. sensitivity (Briggs-style Method 1A/1B check)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, ls='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"  Saved figure: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    for pipeline in PIPELINES:
        print(f"\n{'=' * 70}\n{pipeline['label']}: {pipeline['results_path']}\n{'=' * 70}")
        if not os.path.exists(pipeline['results_path']):
            print(f"  [SKIP] File not found: {pipeline['results_path']}")
            continue

        os.makedirs(pipeline['output_dir'], exist_ok=True)
        frag_results = pd.read_csv(pipeline['results_path'])
        n_plumes_total = frag_results['WMO'].astype(str).str.cat(frag_results['plume_id'], sep='_').nunique()
        print(f"  Primary: {n_plumes_total} unique plumes x w_s x K rows = {len(frag_results)}")

        # Pre-compute the primary (all-plume) budget ONCE per target, reused
        # across every sensitivity scenario below.
        primary_budgets = {
            target['var_name']: robust.compute_uncertainty_budget_robust(
                frag_results, target_var=target['var_name'], apply_wbbl_error=target['apply_wbbl'],
            )
            for target in TARGETS
        }

        for scenario in SENSITIVITY_SCENARIOS:
            print(f"\n  {'-' * 60}\n  Scenario: {scenario['label']}\n  {'-' * 60}")
            sensitivity_results, n_removed = exclude_flagged_plumes(frag_results, scenario['plumes'])
            print(f"  Removed {n_removed} rows belonging to {scenario['plumes']} "
                  f"-> {len(sensitivity_results)} rows remain")

            for target in TARGETS:
                sensitivity_budget = robust.compute_uncertainty_budget_robust(
                    sensitivity_results, target_var=target['var_name'], apply_wbbl_error=target['apply_wbbl'],
                )

                comparison = build_comparison_table(
                    primary_budgets[target['var_name']], sensitivity_budget, target['var_name']
                )

                pd.set_option('display.width', 160)
                print(f"\n    --- {target['var_name']}: primary vs. '{scenario['label']}' CI width ---")
                print(comparison[['depth_binned', f"{target['var_name']}_median_primary",
                                   f"{target['var_name']}_median_sensitivity",
                                   'ci_width_primary', 'ci_width_sensitivity',
                                   'pct_ci_width_change']].to_string(
                    index=False, float_format=lambda x: f"{x:.4f}"))

                filename = target['filename_template'].format(scenario=scenario['name'])
                save_path = f"{pipeline['output_dir']}/{filename}"
                comparison.to_csv(save_path, index=False)
                print(f"    -> Saved comparison table to {save_path}")

                fig_path = (f"{FIG_DIR}/{pipeline['fig_subdir']}/"
                            f"primary_vs_{scenario['name']}_{target['var_name']}.png")
                plot_primary_vs_sensitivity(comparison, target['var_name'], target['ylabel'],
                                             scenario['label'], save_path=fig_path)

    print("\nDone. Primary = all 17 plumes (headline result, no exclusions). "
          "Two sensitivity scenarios are reported alongside it: excluding all 3 "
          "Briggs-bbl-threshold-flagged plumes, and excluding only "
          "WMO_4903740_plume_2 (the single plume shown by "
          "Diagnostic_dominant_plume_bbs_behavior.py to dominate most depths' "
          "uncertainty and to show the anomalous deep bbs upturn). Neither "
          "sensitivity scenario replaces the primary result.")