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
# Diagnostic_briggs_bbl_threshold_check.py
#
# Read-only, basin-wide check of Briggs et al. (2020)'s own large-particle
# concentration exclusion criterion, applied to our 17 plumes.
#
# CONTEXT: Diagnostic_plume2_steady_state_investigation.py showed that
# WMO_4903740_plume_2 has a raw bbl (large-particle backscatter) profile
# 2-5x lower than every comparison plume at every depth, and its
# contrib_frag_tot_turnover uncertainty is the dominant driver of the
# basin-wide leave-one-out uncertainty from ~275 m down to 875 m.
#
# The Briggs et al. (2020) Supplementary Methods ("Processing of
# large-particle signals") describe exactly this failure mode for their own
# Method 1A (Martin-curve-smoothed) pipeline:
#
#   "Five of the 34 bbl(z) fits ... yielded very low values at 275 m
#   (bbl < 4x10^-5 m^-1 ...) and were excluded from further analysis for
#   Method 1A ... The precision of the fit depends strongly on
#   large-particle concentrations in the shallowest bins."
#
# i.e. Briggs et al. themselves flag and drop pulses whose bbl at 275 m
# falls below 4x10^-5 m^-1, because the Martin-curve fit (and hence dbbl/dt,
# and hence Dbbl, and hence contrib_frag_tot_turnover) becomes unreliable
# below that concentration.
#
# WHAT THIS SCRIPT DOES: for every good plume, it reads the raw big_part_df
# (used identically by our own Fragmentation_rates.py pipeline), extracts the
# bbl value at (or nearest to) 275 m depth, and reports whether it falls
# below Briggs' 4e-5 m^-1 threshold - to see whether 4903740_plume_2 is a
# lone outlier or whether other plumes are borderline too. Nothing is
# filtered/excluded from the production pipeline here - purely diagnostic,
# to inform a transparent methods-section caveat.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Frag_functions as frag_func

PROJECT_ROOT = ROOT  # repository root (see config.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
DATA_ROOT = f'{FRAG}'
FIG_DIR = f'{OUT}/analysis_figures/Diagnostics'

BBL_COL = 'mean_total_bbp_est_UVP_martin_curve'
CHECK_DEPTH = 200          # m - the depth Briggs et al. (2020) checked
DEPTH_TOLERANCE = 25       # m - how far from 275 m a depth bin can be and still count as "the 275 m bin"
BRIGGS_BBL_THRESHOLD = 4e-5  # m^-1 - Briggs et al. (2020) SM exclusion threshold


def load_bbl_at_check_depth(plume_id):
    """Return the median bbl (across temporal bins) at the depth bin nearest
    275 m for this plume, plus how many temporal bins fed that median."""
    big_path = f'{DATA_ROOT}/{plume_id}_big_part_df.csv'
    if not os.path.exists(big_path):
        return None

    big = pd.read_csv(big_path)
    if big.empty or BBL_COL not in big.columns:
        return None

    available_depths = big['depth_binned'].unique()
    nearest_depth = min(available_depths, key=lambda d: abs(d - CHECK_DEPTH))
    if abs(nearest_depth - CHECK_DEPTH) > DEPTH_TOLERANCE:
        return None

    sub = big[big['depth_binned'] == nearest_depth]
    return {
        'plume_id': plume_id,
        'depth_used': nearest_depth,
        'n_temporal_bins': sub[BBL_COL].notna().sum(),
        'bbl_median_at_check_depth': sub[BBL_COL].median(),
    }


def plot_threshold_check(results_df, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = np.where(results_df['below_threshold'], '#AD2B25', '#2166AC')

    ax.barh(results_df['plume_id'], results_df['bbl_median_at_check_depth'], color=colors)
    ax.axvline(BRIGGS_BBL_THRESHOLD, color='black', lw=2, ls='--',
               label=f"Briggs et al. (2020) exclusion threshold ({BRIGGS_BBL_THRESHOLD:.0e} m$^{{-1}}$)")
    ax.set_xscale('log')
    ax.set_xlabel(f'bbl at ~{CHECK_DEPTH} m (log scale)')
    ax.set_title('Basin-wide check against Briggs et al. (2020)\'s own bbl exclusion threshold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, ls='--', alpha=0.4, axis='x')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"\nSaved figure: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
    print(f"Checking {len(good_plumes)} plumes against Briggs et al. (2020)'s bbl exclusion "
          f"threshold of {BRIGGS_BBL_THRESHOLD:.0e} m^-1 at ~{CHECK_DEPTH} m...\n")

    records = []
    skipped = []
    for plume_id in good_plumes:
        rec = load_bbl_at_check_depth(plume_id)
        if rec is None:
            skipped.append(plume_id)
            continue
        records.append(rec)

    if skipped:
        print(f"[NOTE] {len(skipped)} plume(s) missing data at ~{CHECK_DEPTH} m, skipped: {skipped}\n")

    results_df = pd.DataFrame(records)
    results_df['below_threshold'] = results_df['bbl_median_at_check_depth'] < BRIGGS_BBL_THRESHOLD
    results_df = results_df.sort_values('bbl_median_at_check_depth')

    pd.set_option('display.width', 160)
    print("=" * 100)
    print(f"BASIN-WIDE bbl AT ~{CHECK_DEPTH} m vs. BRIGGS ET AL. (2020) EXCLUSION THRESHOLD")
    print("=" * 100)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.6e}" if isinstance(x, float) else str(x)))

    n_below = results_df['below_threshold'].sum()
    n_total = len(results_df)
    print(f"\n{n_below} / {n_total} plumes fall below Briggs et al. (2020)'s own bbl exclusion "
          f"threshold ({BRIGGS_BBL_THRESHOLD:.0e} m^-1) at ~{CHECK_DEPTH} m:")
    flagged_plumes = results_df.loc[results_df['below_threshold'], 'plume_id'].tolist()
    print(f"  {flagged_plumes}")

    out_dir = f'{DATA_ROOT}/Diagnostics'
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/briggs_bbl_threshold_check.csv'
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    save_path = f"{FIG_DIR}/briggs_bbl_threshold_check.png"
    plot_threshold_check(results_df, save_path=save_path)