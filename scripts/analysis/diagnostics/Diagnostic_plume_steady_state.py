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
# Diagnostic_plume2_steady_state_investigation.py
#
# Read-only follow-up to Diagnostic_plume_denominator_inspection.py, which
# showed that WMO_4903740_plume_2 has full 5/5 temporal-bin coverage at every
# depth, yet |Dbbl + mbbl| (the contrib_frag_tot_turnover denominator) decays
# smoothly and monotonically from ~0.02 at 225 m to ~0.006 at 875 m - i.e.
# this plume's large-particle pool moves steadily toward local steady state
# with depth. That rules out a sparsity/QC artifact, but leaves open WHY this
# plume specifically behaves this way. There are three distinct candidate
# explanations, and they are NOT mutually exclusive, but they call for very
# different sentences in the manuscript:
#
#   (a) GENUINE FLUX-ATTENUATION FLOOR: the plume's export pulse was already
#       weak/attenuated by ~200-900 m, so bbl sits near a low, slowly-varying
#       background level - not much left to fragment or accumulate. Testable
#       via the raw bbl (and bbs) depth profile for this plume vs. a few
#       comparison plumes: a flat, low-amplitude profile supports this.
#
#   (b) GENUINE FRAGMENTATION/CONSUMPTION EQUILIBRIUM: a real, reportable
#       oceanographic finding - the large-particle pool for this plume/water
#       mass happens to sit near a local quasi-steady-state balance between
#       fragmentation supply and microbial/zooplankton consumption. This
#       can't be ruled in or out definitively from these files alone, but if
#       (a) and (c) are both ruled out, this becomes the more likely
#       explanation by elimination.
#
#   (c) SINKING-SPEED (w_s) ESTIMATION ARTIFACT FOR THIS PLUME SPECIFICALLY:
#       dbbl_dt depends on this plume's own large-particle sinking-speed
#       estimate (big_part_SV, from the peak-timing regression) to translate
#       time-lagged temporal bins into a common depth-time frame. If that
#       estimate is unusually noisy or biased for this plume, dbbl_dt could
#       be underestimated in magnitude at every depth - which would produce
#       exactly the "small denominator basin-wide, for this one plume" motif
#       already seen, independent of any real steady-state signal. Testable
#       by comparing this plume's SV_m_d / (Std_sv / SV_m_d) against the
#       basin-wide distribution across all good plumes.
#
# WHAT THIS SCRIPT DOES (nothing is filtered, excluded, or written back to
# the production pipeline - purely diagnostic):
#   1. Auto-selects N_COMPARISON "stable" comparison plumes - those with the
#      smallest median |contrib_frag_tot_turnover| across depth in the
#      central (w_s=5, K=2) results - and plots the target plume's raw bbl
#      and bbs depth profiles (temporal-bin median at each depth) against
#      them on shared axes, to check for (a).
#   2. Loads every good plume's sinking-speed estimate
#      (peak_timings/{plume_id}_sv.csv: SV_m_d, Std_sv) and reports where the
#      target plume falls in the basin-wide distribution of SV_m_d and of
#      the relative error Std_sv/SV_m_d, to check for (c).
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Frag_functions as frag_func

PROJECT_ROOT = ROOT  # repository root (see config.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'
DATA_ROOT = f'{FRAG}'
RESULTS_PATH = f'{DATA_ROOT}/Results/North_Atlantic_frag_results.csv'
FIG_DIR = f'{OUT}/analysis_figures/Diagnostics'

CENTRAL_WS, CENTRAL_K = 5, 2
TARGET_PLUME_ID = 'WMO_4903740_plume_2'
N_COMPARISON = 3


def full_plume_id(wmo, plume_id):
    return f'WMO_{wmo}_{plume_id}'


def select_comparison_plumes(results_df, target_full_id, n_comparison):
    """Pick the n_comparison plumes with the smallest median |contrib| across
    depth in the central case - i.e. the 'best-behaved' plumes, to use as a
    visual baseline against the target."""
    df = results_df.copy()
    df['WMO'] = df['WMO'].astype(str)
    df['full_plume_id'] = df.apply(lambda r: full_plume_id(r['WMO'], r['plume_id']), axis=1)
    central = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)]

    per_plume = (
        central.groupby('full_plume_id')['contrib_frag_tot_turnover']
        .apply(lambda s: s.abs().median())
        .rename('median_abs_contrib')
        .reset_index()
    )
    per_plume = per_plume[per_plume['full_plume_id'] != target_full_id]
    per_plume = per_plume.sort_values('median_abs_contrib')
    return per_plume.head(n_comparison)['full_plume_id'].tolist()


def load_raw_bbl_bbs_profile(plume_id):
    """Load this plume's raw big_part_df / small_part_df and return a
    per-depth median (across temporal bins) of bbl and bbs, plus how many
    depths/rows were available (a quick honesty check on coverage)."""
    big_path = f'{DATA_ROOT}/{plume_id}_big_part_df.csv'
    small_path = f'{DATA_ROOT}/{plume_id}_small_part_df.csv'
    if not os.path.exists(big_path) or not os.path.exists(small_path):
        return None

    big = pd.read_csv(big_path)
    small = pd.read_csv(small_path)

    bbl_col = 'mean_total_bbp_est_UVP_martin_curve'
    bbl_profile = big.groupby('depth_binned')[bbl_col].median().rename('bbl_median')
    bbs_profile = small.groupby('depth_binned')['mean_bbs'].median().rename('bbs_median')

    profile = pd.concat([bbl_profile, bbs_profile], axis=1).reset_index()
    return profile


def load_sinking_speed_table(good_plumes):
    """Load SV_m_d / Std_sv for every good plume, to build the basin-wide
    distribution used to check whether the target plume's sinking-speed
    estimate is an outlier."""
    records = []
    for plume_id in good_plumes:
        sv_path = f'{PLUME_DF_FOLDER}/peak_timings/{plume_id}_sv.csv'
        if not os.path.exists(sv_path):
            continue
        sv_df = pd.read_csv(sv_path)
        if sv_df.empty:
            continue
        sv = sv_df['SV_m_d'].iloc[0]
        sv_std = sv_df['Std_sv'].iloc[0]
        rel_error = sv_std / abs(sv) if sv != 0 else np.nan
        records.append({
            'plume_id': plume_id,
            'SV_m_d': sv,
            'Std_sv': sv_std,
            'rel_error': rel_error,
        })
    return pd.DataFrame(records)


def report_percentile(sv_table, target_plume_id, column):
    target_row = sv_table[sv_table['plume_id'] == target_plume_id]
    if target_row.empty:
        return None, None
    target_value = target_row[column].iloc[0]
    percentile = 100 * (sv_table[column] < target_value).mean()
    return target_value, percentile


def plot_comparison(target_profile, target_plume_id, comparison_profiles, sv_table,
                     target_plume_id_short, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    ax_bbl, ax_bbs, ax_sv = axes

    colors = ['#7F7F7F', '#4C956C', '#2166AC']

    ax_bbl.plot(target_profile['depth_binned'], target_profile['bbl_median'],
                color='#AD2B25', lw=3, marker='o', label=f'{target_plume_id} (target)')
    ax_bbs.plot(target_profile['depth_binned'], target_profile['bbs_median'],
                color='#AD2B25', lw=3, marker='o', label=f'{target_plume_id} (target)')

    for (comp_id, comp_profile), color in zip(comparison_profiles.items(), colors):
        if comp_profile is None:
            continue
        ax_bbl.plot(comp_profile['depth_binned'], comp_profile['bbl_median'],
                    color=color, lw=1.8, ls='--', marker='o', ms=4, alpha=0.85, label=comp_id)
        ax_bbs.plot(comp_profile['depth_binned'], comp_profile['bbs_median'],
                    color=color, lw=1.8, ls='--', marker='o', ms=4, alpha=0.85, label=comp_id)

    ax_bbl.set_xlabel('Depth (m)')
    ax_bbl.set_ylabel('bbl (large-particle proxy, median across temporal bins)')
    ax_bbl.set_title('Raw bbl profile: target vs. stable comparison plumes')
    ax_bbl.legend(fontsize=7, loc='best')
    ax_bbl.grid(True, ls='--', alpha=0.4)

    ax_bbs.set_xlabel('Depth (m)')
    ax_bbs.set_ylabel('bbs (small-particle proxy, median across temporal bins)')
    ax_bbs.set_title('Raw bbs profile: target vs. stable comparison plumes')
    ax_bbs.legend(fontsize=7, loc='best')
    ax_bbs.grid(True, ls='--', alpha=0.4)

    # Sinking-speed distribution panel
    ax_sv.hist(sv_table['rel_error'].dropna(), bins=12, color='#999999', alpha=0.8,
               label='All good plumes')
    target_row = sv_table[sv_table['plume_id'] == target_plume_id]
    if not target_row.empty:
        ax_sv.axvline(target_row['rel_error'].iloc[0], color='#AD2B25', lw=3,
                       label=f'{target_plume_id_short}')
    ax_sv.set_xlabel('Sinking-speed relative error  (Std_sv / SV_m_d)')
    ax_sv.set_ylabel('Number of plumes')
    ax_sv.set_title('Basin-wide sinking-speed relative-error distribution')
    ax_sv.legend(fontsize=8, loc='best')
    ax_sv.grid(True, ls='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"\nSaved figure: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
    results_df = pd.read_csv(RESULTS_PATH)

    # --- 1. Select comparison plumes and load raw bbl/bbs profiles ---
    comparison_ids = select_comparison_plumes(results_df, TARGET_PLUME_ID, N_COMPARISON)
    print(f"Target plume: {TARGET_PLUME_ID}")
    print(f"Auto-selected comparison plumes (smallest median |contrib|): {comparison_ids}\n")

    target_profile = load_raw_bbl_bbs_profile(TARGET_PLUME_ID)
    if target_profile is None:
        raise FileNotFoundError(f"Raw big_part_df/small_part_df not found for {TARGET_PLUME_ID}")

    comparison_profiles = {
        comp_id: load_raw_bbl_bbs_profile(comp_id) for comp_id in comparison_ids
    }

    pd.set_option('display.width', 160)
    print("=" * 90)
    print(f"RAW bbl / bbs PROFILE - {TARGET_PLUME_ID}")
    print("=" * 90)
    print(target_profile.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    for comp_id, comp_profile in comparison_profiles.items():
        if comp_profile is None:
            print(f"\n[NOTE] Raw files not found for comparison plume {comp_id}, skipping.")
            continue
        print(f"\n{'-' * 90}\nRAW bbl / bbs PROFILE - {comp_id} (comparison)\n{'-' * 90}")
        print(comp_profile.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    # --- 2. Basin-wide sinking-speed check ---
    sv_table = load_sinking_speed_table(good_plumes)
    print(f"\n{'=' * 90}\nBASIN-WIDE SINKING-SPEED DISTRIBUTION ({len(sv_table)} plumes)\n{'=' * 90}")
    print(sv_table.sort_values('rel_error', ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    sv_value, sv_pct = report_percentile(sv_table, TARGET_PLUME_ID, 'SV_m_d')
    rel_value, rel_pct = report_percentile(sv_table, TARGET_PLUME_ID, 'rel_error')

    print(f"\n{TARGET_PLUME_ID}:")
    if sv_value is not None:
        print(f"  SV_m_d = {sv_value:.3f}  -> {sv_pct:.0f}th percentile basin-wide")
    if rel_value is not None:
        print(f"  Sinking-speed relative error (Std_sv/SV_m_d) = {rel_value:.3f}  "
              f"-> {rel_pct:.0f}th percentile basin-wide")
        if rel_pct >= 80:
            print("  [FLAG] This plume's sinking-speed estimate is among the noisiest in the "
                  "basin - candidate (c), a w_s estimation artifact, cannot be ruled out.")
        else:
            print("  This plume's sinking-speed estimate is NOT unusually noisy relative to "
                  "the rest of the basin - candidate (c) looks unlikely.")

    save_path = f"{FIG_DIR}/plume2_steady_state_investigation_{TARGET_PLUME_ID}.png"
    plot_comparison(target_profile, TARGET_PLUME_ID, comparison_profiles, sv_table,
                     TARGET_PLUME_ID, save_path=save_path)

    print("\nDone. Interpretation guide:")
    print("  - If the target's bbl profile is flat/low-amplitude vs. comparison plumes: "
          "supports (a) flux-attenuation floor.")
    print("  - If the target's sinking-speed relative error is a basin-wide outlier: "
          "supports (c) a w_s estimation artifact for this plume.")
    print("  - If neither (a) nor (c) holds: (b) a genuine local fragmentation/consumption "
          "equilibrium becomes the most likely explanation by elimination.")