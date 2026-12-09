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
# Diagnostic_dominant_plume_bbs_behavior.py
#
# Read-only follow-up to Diagnostic_contrib_uncertainty_outliers.py and
# Diagnostic_plume2_steady_state_investigation.py.
#
# CONTEXT: Compute_rate_uncertainties_robust_sensitivity.py showed that
# excluding the 3 plumes flagged by Diagnostic_briggs_bbl_threshold_check.py
# (low bbl concentration) barely changes the robust CI width at the deepest,
# most uncertain depths (~775-875 m) - so weak large-particle abundance in
# those 3 specific plumes is NOT what's driving the systematic, basin-wide
# growth of contrib_frag_tot_turnover uncertainty with depth. Alex noted that
# Diagnostic_plume2_steady_state_investigation.py's bbs panel showed
# WMO_4903740_plume_2's small-particle signal reversing (rising again) below
# ~825 m, unlike the smooth monotonic decay of the comparison plumes - and
# that 825-900 m is exactly the depth range Briggs et al. (2020) use to
# calibrate their deep "blank" (bbr, the refractory background subtracted
# from every bbs estimate; see SM: bbr = 25th percentile of bsr from
# 850-900 m). If that reversal is a general feature of whichever plume
# actually dominates the leave-one-out uncertainty AT EACH DEPTH (not just
# plume_2), it would point to the deep blank-subtraction step itself
# becoming unreliable at depth - a basin-wide mechanism - rather than a
# property of 3 specific low-bbl plumes.
#
# WHAT THIS SCRIPT DOES:
#   1. Reads contrib_uncertainty_leave_one_out.csv (already produced by
#      Diagnostic_contrib_uncertainty_outliers.py) and, for each depth,
#      identifies the plume that was flagged as the dominant driver of
#      inter-plume uncertainty there (the `candidate_plume` column).
#   2. For each UNIQUE dominant plume (there may be repeats across depths),
#      loads its raw small_part_df and computes the per-depth median bbs
#      profile (exactly as in Diagnostic_plume2_steady_state_investigation.py).
#   3. Flags a "deep upturn": whether bbs at the deepest available bin(s)
#      (>= UPTURN_DEPTH_THRESHOLD, default 800 m) exceeds the plume's own
#      mid-profile minimum bbs by more than UPTURN_RATIO (default 1.5x) -
#      i.e. does bbs stop declining and turn back up near the deep
#      reference/blank layer, instead of continuing to decay smoothly?
#   4. Plots every unique dominant plume's bbs profile on shared axes,
#      shading the depths at which Briggs' own deep-blank reference window
#      (850-900 m) sits, so the reversal (if present) can be seen directly
#      against that reference zone.
#
# Nothing is filtered/excluded/written back to the production pipeline -
# purely diagnostic.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'
FIG_DIR = f'{OUT}/analysis_figures/Diagnostics'

LOO_PATH = f'{DATA_ROOT}/Diagnostics/contrib_uncertainty_leave_one_out.csv'

UPTURN_DEPTH_THRESHOLD = 800  # m - "deep" bins, at/near Briggs' own blank reference window
BRIGGS_BLANK_WINDOW = (850, 900)  # m - Briggs et al. (2020)'s own bbr calibration depths
UPTURN_RATIO = 1.5  # deep bbs must exceed the plume's mid-profile minimum by this factor to flag


def load_bbs_profile(plume_id):
    """Per-depth median bbs (across temporal bins) for one plume, from its
    raw small_part_df - independent of, and unaffected by, any aggregation
    step in the production pipeline."""
    small_path = f'{DATA_ROOT}/{plume_id}_small_part_df.csv'
    if not os.path.exists(small_path):
        return None
    small = pd.read_csv(small_path)
    if small.empty or 'mean_bbs' not in small.columns:
        return None
    profile = small.groupby('depth_binned')['mean_bbs'].median().rename('bbs_median').reset_index()
    return profile.sort_values('depth_binned').reset_index(drop=True)


def check_deep_upturn(profile, depth_threshold=UPTURN_DEPTH_THRESHOLD, ratio=UPTURN_RATIO):
    """Does bbs at/beyond depth_threshold exceed the plume's own mid-profile
    minimum (computed over shallower depths) by more than `ratio`? A plume
    whose bbs decays smoothly and monotonically with depth should NOT trigger
    this; one whose bbs reverses/climbs again near the deep reference layer
    will."""
    shallow = profile[profile['depth_binned'] < depth_threshold]
    deep = profile[profile['depth_binned'] >= depth_threshold]
    if shallow.empty or deep.empty:
        return {
            'mid_profile_min_bbs': np.nan, 'deepest_bbs': np.nan,
            'upturn_ratio': np.nan, 'deep_upturn_flag': False,
        }
    mid_min = shallow['bbs_median'].min()
    deepest_val = deep.sort_values('depth_binned')['bbs_median'].iloc[-1]
    # Guard against mid_min <= 0 (bbs can legitimately be near/below zero
    # once the small-particle signal is weak - treat non-positive mid_min as
    # "can't compute a meaningful ratio" rather than dividing by zero/negative.
    if mid_min <= 0:
        upturn_ratio = np.nan
        flag = deepest_val > 0 and deepest_val > abs(mid_min) * ratio
    else:
        upturn_ratio = deepest_val / mid_min
        flag = upturn_ratio > ratio
    return {
        'mid_profile_min_bbs': mid_min, 'deepest_bbs': deepest_val,
        'upturn_ratio': upturn_ratio, 'deep_upturn_flag': bool(flag),
    }


def plot_dominant_plumes(profiles, dominant_depths_by_plume, save_path=None):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(profiles), 1)))

    ax.axvspan(*BRIGGS_BLANK_WINDOW, color='grey', alpha=0.2,
               label=f"Briggs et al. (2020) deep-blank calibration window ({BRIGGS_BLANK_WINDOW[0]}-{BRIGGS_BLANK_WINDOW[1]} m)")

    for (plume_id, profile), color in zip(profiles.items(), colors):
        if profile is None:
            continue
        depths_dominant = dominant_depths_by_plume.get(plume_id, [])
        label = f"{plume_id} (dominant at {depths_dominant} m)"
        ax.plot(profile['depth_binned'], profile['bbs_median'], marker='o', lw=2,
                 color=color, label=label)

    ax.axhline(0, color='black', lw=1, ls=':')
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel('bbs (small-particle proxy, median across temporal bins)')
    ax.set_title('Raw bbs profile for each depth\'s leave-one-out-dominant plume')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, ls='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"\nSaved figure: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    if not os.path.exists(LOO_PATH):
        raise FileNotFoundError(
            f"{LOO_PATH} not found - run Diagnostic_contrib_uncertainty_outliers.py first "
            f"to produce the leave-one-out results this script reads."
        )

    loo_df = pd.read_csv(LOO_PATH)
    if 'candidate_plume' not in loo_df.columns or 'depth_binned' not in loo_df.columns:
        raise ValueError(
            f"{LOO_PATH} does not have the expected 'depth_binned'/'candidate_plume' columns - "
            f"check that it was produced by the current version of "
            f"Diagnostic_contrib_uncertainty_outliers.py."
        )

    dominant_by_depth = loo_df.set_index('depth_binned')['candidate_plume'].to_dict()
    print("Depth -> leave-one-out-dominant plume:")
    for depth, plume in sorted(dominant_by_depth.items()):
        print(f"  {depth} m -> {plume}")

    # Full plume-id string used for file lookups is 'WMO_{wmo}_{plume_id}'
    unique_plumes = sorted(set(dominant_by_depth.values()))
    full_ids = {p: f"WMO_{p}" if not p.startswith('WMO_') else p for p in unique_plumes}

    dominant_depths_by_plume = {}
    for depth, plume in dominant_by_depth.items():
        dominant_depths_by_plume.setdefault(plume, []).append(int(depth))

    profiles = {}
    records = []
    print(f"\n{len(unique_plumes)} unique dominant plume(s) across all depths: {unique_plumes}\n")

    for plume in unique_plumes:
        full_id = full_ids[plume]
        profile = load_bbs_profile(full_id)
        profiles[full_id] = profile
        if profile is None:
            print(f"[NOTE] Raw small_part_df not found for {full_id}, skipping.")
            continue

        upturn_stats = check_deep_upturn(profile)
        record = {
            'plume_id': full_id,
            'dominant_at_depths': dominant_depths_by_plume.get(plume, []),
            **upturn_stats,
        }
        records.append(record)

        print("=" * 90)
        print(f"{full_id}  (dominant leave-one-out driver at depths: {dominant_depths_by_plume.get(plume, [])})")
        print("=" * 90)
        pd.set_option('display.width', 160)
        print(profile.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
        print(f"  mid-profile min bbs (< {UPTURN_DEPTH_THRESHOLD} m): {upturn_stats['mid_profile_min_bbs']:.6f}")
        print(f"  deepest available bbs (>= {UPTURN_DEPTH_THRESHOLD} m): {upturn_stats['deepest_bbs']:.6f}")
        if upturn_stats['deep_upturn_flag']:
            print(f"  [FLAG] Deep upturn detected - bbs rises again near the deep reference "
                  f"layer instead of continuing to decay.")
        print()

    results_df = pd.DataFrame(records)
    n_flagged = results_df['deep_upturn_flag'].sum() if not results_df.empty else 0
    n_total = len(results_df)
    print("=" * 90)
    print(f"SUMMARY: {n_flagged} / {n_total} leave-one-out-dominant plumes show a deep bbs upturn "
          f"(>= {UPTURN_RATIO}x their own mid-profile minimum, at/beyond {UPTURN_DEPTH_THRESHOLD} m)")
    print("=" * 90)
    if not results_df.empty:
        print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    out_dir = f'{DATA_ROOT}/Diagnostics'
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/dominant_plume_bbs_behavior.csv'
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    save_path = f"{FIG_DIR}/dominant_plume_bbs_behavior.png"
    plot_dominant_plumes(profiles, dominant_depths_by_plume, save_path=save_path)

    print("\nInterpretation guide:")
    print("  - If MOST of the leave-one-out-dominant plumes show this deep upturn near "
          "Briggs' own 850-900 m blank-calibration window, that points to the deep "
          "blank/background subtraction step becoming unreliable at depth as a "
          "BASIN-WIDE mechanism - not a property of 3 specific low-bbl plumes.")
    print("  - If only a minority show it, the depth-dependent growth in uncertainty may "
          "have a different or plume-specific origin, and this particular bbs-reversal "
          "hypothesis would need to be revisited.")