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
# Diagnostic_plume_denominator_inspection.py
#
# Read-only diagnostic to physically inspect the plumes flagged by
# Diagnostic_contrib_uncertainty_outliers.py / _robust.py as the dominant
# drivers of contrib_frag_tot_turnover (D*bbl) uncertainty around 700-875 m
# (4903659_plume_1, 1902695_plume_1 - edit TARGET_PLUMES below to add more).
#
# WHAT THIS LOOKS FOR:
# The leave-one-out diagnostics only tell you THAT a plume's denominator
# (Dbbl + mbbl) is close to zero at a given depth - not WHY. There are two
# very different explanations, and they call for very different responses:
#
#   (a) GENUINE PHYSICAL SIGNAL: the large-particle pool at that plume/depth
#       really is close to steady state (fragmentation+consumption roughly
#       balance aggregation) - e.g. the transition zone at the base of an
#       actively fragmenting layer. If so, the instability is real,
#       expected, scientifically meaningful, and nothing to "fix" - it's
#       exactly what Nathan's own comment #43 discussion anticipates.
#
#   (b) DATA/QC ARTIFACT: the plume has very few usable temporal bins at
#       that depth (a median computed from 1-2 noisy points is fragile), or
#       Dbbl/mbbl themselves are individually noisy/oscillating across
#       temporal bins (suggesting a poorly constrained fit rather than a
#       real steady state), or the large-particle sinking-speed estimate
#       (big_part_SV) has an unusually large relative error at that plume.
#       If so, this points to a data-quality caveat worth noting (or a
#       future minimum-data-per-bin QC threshold), rather than a property
#       of the fragmentation process itself.
#
# This script surfaces exactly the numbers needed to tell (a) from (b):
#   - n_temporal_bins actually contributing to the per-depth median (few
#     bins -> fragile median, regardless of what the median value is).
#   - Dbbl and mbbl plotted per temporal bin (not just their depth-binned
#     median) - a real steady state should show low temporal-bin-to-bin
#     scatter; a noisy/artifactual one should show Dbbl and mbbl bouncing
#     around independently with a poorly defined sign.
#   - |Dbbl + mbbl| (the denominator) alongside contrib itself, so you can
#     see exactly where the denominator crosses/approaches zero and how
#     violently contrib reacts when it does.
#   - big_part_SV relative error (big_part_SV_std / big_part_SV) per depth -
#     large values here would independently point to a shaky large-particle
#     sinking-speed estimate for that specific plume.
#
# USEFULNESS FOR THE ANALYSIS: this turns "the uncertainty is big at ~800 m"
# into a specific, checkable claim you can put in the manuscript - either
# "the large-particle pool for these plumes approaches steady state in the
# lower mesopelagic, which is why D*bbl is poorly constrained there" (a
# genuine, citable oceanographic observation) or "a small number of
# temporal bins/noisy fits for 2 of 17 plumes drive this" (a transparent
# data-quality caveat) - both are perfectly publishable, but they are
# different sentences, and this script is what lets you write the correct
# one instead of guessing.
#
# Nothing is filtered, excluded, or written back to the real pipeline -
# purely diagnostic, independent of every other script in this pipeline.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_PATH = f'{FRAG}/Results/North_Atlantic_frag_results.csv'
FIG_DIR = f'{OUT}/analysis_figures/Diagnostics'

CENTRAL_WS, CENTRAL_K = 5, 2

# Edit this list to inspect different plumes flagged by the leave-one-out
# diagnostics (WMO, plume_id) tuples.
TARGET_PLUMES = [
    ('4903740', 'plume_2'),
    # ('1902695', 'plume_1'),
]


def load_plume_central(df, wmo, plume_id):
    df = df.copy()
    df['WMO'] = df['WMO'].astype(str)
    sub = df[
        (df['WMO'] == str(wmo)) & (df['plume_id'] == plume_id) &
        (df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)
    ].copy()
    sub['denom'] = sub['Dbbl'] + sub['mbbl']
    if 'big_part_SV' in sub.columns and 'big_part_SV_std' in sub.columns:
        sub['big_part_SV_rel_error'] = sub['big_part_SV_std'] / sub['big_part_SV'].abs()
    return sub.sort_values(['depth_binned', 'temporal_bin'])


def summarize_by_depth(sub):
    """Per depth: n temporal bins actually present, median/spread of Dbbl,
    mbbl, denom, contrib, and the large-particle sinking-speed relative
    error - the numbers that distinguish a genuine steady state from a
    fragile/noisy estimate."""
    agg = {
        'temporal_bin': 'count',
        'Dbbl': ['median', 'std'],
        'mbbl': ['median', 'std'],
        'denom': ['median', 'std'],
        'contrib_frag_tot_turnover': 'median',
    }
    if 'big_part_SV_rel_error' in sub.columns:
        agg['big_part_SV_rel_error'] = 'median'

    summary = sub.groupby('depth_binned').agg(agg)
    summary.columns = ['_'.join(c).strip('_') for c in summary.columns]
    summary = summary.rename(columns={'temporal_bin_count': 'n_temporal_bins'})
    return summary.reset_index()


def plot_plume_diagnostic(sub, summary, label, save_path=None):
    fig, axes = plt.subplots(3, 1, figsize=(9, 12), sharex=True)
    ax_rates, ax_contrib, ax_n = axes

    # Panel 1: Dbbl and mbbl, individual temporal bins (dots) + median (line)
    ax_rates.scatter(sub['depth_binned'], sub['Dbbl'], color='#3E0851', alpha=0.4, s=25, label='Dbbl (per temporal bin)')
    ax_rates.plot(summary['depth_binned'], summary['Dbbl_median'], color='#3E0851', lw=2.5, label='Dbbl (median)')
    ax_rates.scatter(sub['depth_binned'], sub['mbbl'], color='#F9A03F', alpha=0.4, s=25, label='mbbl (per temporal bin)')
    ax_rates.plot(summary['depth_binned'], summary['mbbl_median'], color='#F9A03F', lw=2.5, label='mbbl (median)')
    ax_rates.axhline(0, color='black', lw=1, ls=':')
    ax_rates.set_ylabel('Dbbl, mbbl (d$^{-1}$)')
    ax_rates.legend(fontsize=8, loc='best')
    ax_rates.grid(True, ls='--', alpha=0.4)
    ax_rates.set_title(f'{label}: Dbbl & mbbl vs depth (central w_s={CENTRAL_WS}, K={CENTRAL_K})')

    # Panel 2: |denom| (log scale) and contrib, to show the near-zero
    # crossing and how violently contrib reacts to it
    ax_denom = ax_contrib.twinx()
    ax_contrib.plot(summary['depth_binned'], summary['contrib_frag_tot_turnover_median'],
                     color='#AD2B25', lw=2.5, label='contrib_frag_tot_turnover (median)')
    ax_contrib.axhline(0, color='grey', lw=1, ls=':')
    ax_contrib.axhline(1, color='grey', lw=1, ls=':')
    ax_contrib.set_ylabel('contrib_frag_tot_turnover', color='#AD2B25')
    ax_denom.plot(summary['depth_binned'], summary['denom_median'].abs(),
                   color='#2166AC', lw=2, ls='--', label='|Dbbl+mbbl| (median)')
    ax_denom.set_yscale('log')
    ax_denom.set_ylabel('|Dbbl + mbbl|  (log scale)', color='#2166AC')
    ax_contrib.grid(True, ls='--', alpha=0.4)
    ax_contrib.set_title('contrib vs its denominator - watch contrib react as the '
                          'denominator (blue) approaches zero')

    # Panel 3: n_temporal_bins actually present per depth
    ax_n.bar(summary['depth_binned'], summary['n_temporal_bins'], width=15, color='#666666')
    ax_n.set_ylabel('n temporal bins used')
    ax_n.set_xlabel('Depth (m)')
    ax_n.grid(True, ls='--', alpha=0.4)
    ax_n.set_title('How many temporal bins the depth-level median is actually based on '
                    '(fewer = more fragile)')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"  Saved figure: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    df = pd.read_csv(RESULTS_PATH)

    for wmo, plume_id in TARGET_PLUMES:
        label = f"WMO {wmo}, {plume_id}"
        print(f"\n{'=' * 90}\n{label}\n{'=' * 90}")

        sub = load_plume_central(df, wmo, plume_id)
        if sub.empty:
            print(f"  [SKIP] No rows found for {label} at the central w_s/K case.")
            continue

        summary = summarize_by_depth(sub)
        pd.set_option('display.width', 160)
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        # Flag depths where the denominator is small relative to Dbbl/mbbl's
        # own scatter across temporal bins - a quick, printable version of
        # the "genuine steady state vs. noisy fit" question.
        summary['denom_smaller_than_its_own_std'] = (
            summary['denom_median'].abs() < summary['denom_std']
        )
        flagged = summary[summary['denom_smaller_than_its_own_std']]
        if not flagged.empty:
            print(f"\n  [FLAG] Depths where |median denom| < its own across-temporal-bin std "
                  f"(denominator's SIGN is not even consistent across temporal bins - a strong "
                  f"hint of a fragile/noisy estimate rather than a clean physical steady state):")
            print(f"  {flagged['depth_binned'].tolist()}")

        save_path = f"{FIG_DIR}/plume_denominator_inspection_WMO{wmo}_{plume_id}.png"
        plot_plume_diagnostic(sub, summary, label, save_path=save_path)