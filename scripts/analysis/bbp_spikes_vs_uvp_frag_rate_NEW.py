# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Frag_rate_contrib_BBP_vs_UVP.py
#
# UVP-vs-bbp-spike comparison figure for fragmentation rate (Dbbl) and
# fragmentation contribution (D*bbl = Dbbl/(Dbbl+mbbl)).
#
# Both quantities are computed with the SAME corrected formula in both
# pipelines (addresses manuscript comment #43, Nathan Briggs):
#   frag_rate                 = Dbbl                  (raw, signed - no clip)
#   contrib_frag_tot_turnover = Dbbl / (Dbbl + mbbl)   (raw, signed - no abs)
# via Fragmentation_rates.py (UVP) and Fragmentation_rates_BBP_spikes.py
# (bbp spikes), so this is a fair, like-for-like comparison of the two
# large-particle proxies.
#
# Requires (run first, in this order):
#   1. Fragmentation_rates.py                       -> North_Atlantic_frag_results.csv
#   2. Compute_rate_uncertainties.py                -> Global_Uncert_Budget_{FragRate,ContribFrag}.csv
#   3. Fragmentation_rates_BBP_spikes.py             -> North_Atlantic_frag_results_with_bbp_spikes.csv
#   4. Compute_rate_uncertainties_BBP_spikes.py      -> Global_Uncert_Budget_{FragRate,ContribFrag}_with_bbp_spikes.csv
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import Frag_functions as frag_func
import importlib
importlib.reload(frag_func)

# =============================================================================
# Import results from bbp spikes and UVP analysis
#
# NOTE: the bbp-spike-side paths below were updated to
# '.../Fragmentation_rates_NEW/Data/Results_with_bbp_spikes/...' to match
# Fragmentation_rates_BBP_spikes_NEW.py / Compute_rate_uncertainties_BBP_
# spikes_NEW.py (per Alex's instruction that all bbp-spike pipeline outputs
# live under Fragmentation_rates_NEW).
#
# The UVP-side paths are UNCHANGED here (still '.../Fragmentation_rates/
# Data/Results/...') since this request only concerned the bbp-spike
# pipeline. If the UVP production pipeline (Fragmentation_rates.py /
# Compute_rate_uncertainties.py) also lives under a different root on ada
# (e.g. it currently writes to '.../Fragmentation_rates_NEW/Fragmentation_
# rates/Data/Results/Uncertainty_Budget/...' in one version I've seen),
# these four UVP lines will need the same treatment - let me know and I'll
# align them too.
# =============================================================================
UVP_frag_results = pd.read_csv(f'{FRAG}/Results/North_Atlantic_frag_results.csv')

UVP_frag_rate_uncertainty_df = pd.read_csv(f'{FRAG}/Results/Uncertainty_Budget/Global_Uncert_Budget_FragRate.csv')
UVP_frag_contrib_uncertainty_df = pd.read_csv(f'{FRAG}/Results/Uncertainty_Budget/Global_Uncert_Budget_ContribFrag.csv')

UVP_frag_rate_uncertainty_robust_df = pd.read_csv(f'{FRAG}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_FragRate_Robust.csv')
UVP_frag_contrib_uncertainty_robust_df = pd.read_csv(f'{FRAG}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_ContribFrag_Robust.csv')


BBP_frag_results = pd.read_csv(f'{FRAG}/Results_with_bbp_spikes/North_Atlantic_frag_results_with_bbp_spikes.csv')

BBP_frag_rate_uncertainty_df = pd.read_csv(f'{FRAG}/Results_with_bbp_spikes/Global_Uncert_Budget_FragRate_with_bbp_spikes.csv')
BBP_frag_contrib_uncertainty_df = pd.read_csv(f'{FRAG}/Results_with_bbp_spikes/Global_Uncert_Budget_ContribFrag_with_bbp_spikes.csv')

BBP_frag_rate_uncertainty_robust_df = pd.read_csv(f'{FRAG}/Results_with_bbp_spikes/Uncertainty_Budget_Robust/Global_Uncert_Budget_FragRate_Robust.csv')
BBP_frag_contrib_uncertainty_robust_df = pd.read_csv(f'{FRAG}/Results_with_bbp_spikes/Uncertainty_Budget_Robust/Global_Uncert_Budget_ContribFrag_Robust.csv')

w_s_list = list(UVP_frag_results['w_s_m_d'].unique())
K_list = list(UVP_frag_results['K'].unique())

# --------------------------------------------
# Initial uncertainties (Briggs et al 2020)
# --------------------------------------------

# Plot parameters
# Label settings
size = 17
pad = 8
# Tick parameters
l = 8
w = 3
linewidth = 4
grid_lw = 1
color = '#AD2B25'
COLOR_UVP = "#3E0851"
COLOR_BBP = "#F9E856"

# Create the figure
# Loop over w_s and K
for w_s in w_s_list[1:2]:
    for K in K_list[1:2]:
        UVP_frag = UVP_frag_results[(UVP_frag_results['w_s_m_d'] == w_s) &
                                   (UVP_frag_results['K'] == K)]
        BBP_frag = BBP_frag_results[(BBP_frag_results['w_s_m_d'] == w_s) &
                           (BBP_frag_results['K'] == K)]

        # Adjusted dimensions to perfectly accommodate a wide top plot and two side-by-side bottom plots
        fig = plt.figure(figsize=(14, 12))

        # 1. Define a 2x2 grid layout
        gs = gridspec.GridSpec(
            2, 2,
            height_ratios=[1.2, 1],    # Gives the top main panel slightly more breathing room vertically
            width_ratios=[1, 1],       # Splits the bottom row evenly into two equal-width subpanels
            hspace=0.1,               # Vertical space between rows to clear x-axis labels
            wspace=0.1                # Horizontal space between the two bottom panels to clear y-axis labels
        )

        # 2. Assign the subplots using GridSpec indexing
        # gs[0, :] means: Row 0, spanning across ALL columns (0 and 1)
        ax_main = fig.add_subplot(gs[1, :])

        # gs[1, 0] means: Row 1, Column 0 (Bottom Left Panel)
        ax_sub1 = fig.add_subplot(gs[0, 0])

        # gs[1, 1] means: Row 1, Column 1 (Bottom Right Panel)
        ax_sub2 = fig.add_subplot(gs[0, 1])

        # Plot frag_rate from bbp and uvp relationship as scatter plot
        # NOTE: frag_rate is now the raw, signed Dbbl in both pipelines
        # (comment #43 correction) - it CAN be negative (net aggregation).
        # log10 of a negative value is NaN, so those rows are naturally
        # dropped by the isfinite mask below rather than silently distorting
        # the comparison; this is an accepted trade-off of using a log-log
        # scatter to compare magnitudes across two orders-of-magnitude proxies.
        log_uvp = np.log10(UVP_frag['frag_rate'].values)
        log_bbp = np.log10(BBP_frag['frag_rate'].values)

        # Create a combined mask: True only where BOTH values are normal, finite numbers
        valid_mask = np.isfinite(log_uvp) & np.isfinite(log_bbp)

        # Filter both arrays simultaneously to keep them perfectly aligned
        log_uvp = log_uvp[valid_mask]
        log_bbp = log_bbp[valid_mask]

        ax_main.scatter(log_uvp, log_bbp, color='#2166ac', s=100, edgecolor='black', linewidth=1.5, alpha=0.8, zorder=2)

        # 1 : 1 reference line
        all_vals = np.concatenate([log_uvp, log_bbp])
        extent = 0.3

        # Extract only the numbers that are NOT nan, inf, or -inf
        finite_vals = all_vals[np.isfinite(all_vals)]

        # Now you can safely use standard .min() and .max()
        lims = [finite_vals.min() - extent, finite_vals.max() + extent]

        ax_main.plot(lims, lims, "--", lw=2, alpha=1, zorder=5, label="1:1", color='black')
        ax_main.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)
        # y axis
        ax_main.set_ylabel(r"$\log_{10}(D_{\mathrm{bbl}_{\mathrm{BBP}}})$ (d$^{-1}$)", size=size, labelpad=pad)
        ax_main.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
        # x axis
        ax_main.set_xlabel(r"$\log_{10}(D_{\mathrm{bbl}_{\mathrm{UVP}}})$ (d$^{-1}$)", size=size, labelpad=pad)
        ax_main.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)

        # Main legend box
        legend_fontsize = 18
        ax_main.legend(fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
                       borderpad=0.9, frameon=True, loc='lower right', edgecolor='black',
                       fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)
        ax_main.text(
            0.025, 0.92, 'c',
            color='black', fontsize=35,
            ha='center', va='center',
            fontfamily='serif', fontweight='bold',
            transform=ax_main.transAxes
        )
        for spine in ax_main.spines.values():
            spine.set_linewidth(2)

        # Compare frag rates with depth for bbp and uvp
        frag_func.plot_mean_frag_rate_prof(
            ax=ax_sub1,
            UVP_frag_rate_uncertainty_df=UVP_frag_rate_uncertainty_df,
            BBP_frag_rate_uncertainty_df=BBP_frag_rate_uncertainty_df,
            subplot_indice='a', labelsize=size, l=l, w=w, pad=pad,
            linewidth=linewidth, grid_lw=grid_lw,
            uvp_color=COLOR_UVP, bbp_color=COLOR_BBP)

        frag_func.plot_mean_frag_contrib_prof(
            ax=ax_sub2,
            UVP_frag_contrib_uncertainty_df=UVP_frag_contrib_uncertainty_df,
            BBP_frag_contrib_uncertainty_df=BBP_frag_contrib_uncertainty_df,
            subplot_indice='b', labelsize=size, l=l, w=w, pad=pad,
            linewidth=linewidth, grid_lw=grid_lw,
            uvp_color=COLOR_UVP, bbp_color=COLOR_BBP)

        plt.tight_layout()
        # Figure output folder moved under Fragmentation_rates_NEW for
        # consistency with the rest of the bbp-spike pipeline. Adjust if
        # you'd rather keep comparison figures alongside the old UVP-only
        # figures folder instead.
        # plt.savefig('<server>/Fragmentation_rates_NEW/Figures/BBP_vs_UVP/frag_rate_contrib_BBP_vs_UVP_initial_uncertainties.png', dpi=300)
        plt.show()

# --------------------------------------------
# Robust uncertainties (median + bootstrap-CI)
# --------------------------------------------

# Plot parameters
# Label settings
size = 17
pad = 8
# Tick parameters
l = 8
w = 3
linewidth = 4
grid_lw = 1
color = '#AD2B25'
COLOR_UVP = "#3E0851"
COLOR_BBP = "#F9E856"

# Create the figure
# Loop over w_s and K
for w_s in w_s_list[1:2]:
    for K in K_list[1:2]:
        UVP_frag = UVP_frag_results[(UVP_frag_results['w_s_m_d'] == w_s) &
                                   (UVP_frag_results['K'] == K)]
        BBP_frag = BBP_frag_results[(BBP_frag_results['w_s_m_d'] == w_s) &
                           (BBP_frag_results['K'] == K)]

        # Adjusted dimensions to perfectly accommodate a wide top plot and two side-by-side bottom plots
        fig = plt.figure(figsize=(14, 12))

        # 1. Define a 2x2 grid layout
        gs = gridspec.GridSpec(
            2, 2,
            height_ratios=[1.2, 1],    # Gives the top main panel slightly more breathing room vertically
            width_ratios=[1, 1],       # Splits the bottom row evenly into two equal-width subpanels
            hspace=0.1,               # Vertical space between rows to clear x-axis labels
            wspace=0.1                # Horizontal space between the two bottom panels to clear y-axis labels
        )

        # 2. Assign the subplots using GridSpec indexing
        # gs[0, :] means: Row 0, spanning across ALL columns (0 and 1)
        ax_main = fig.add_subplot(gs[1, :])

        # gs[1, 0] means: Row 1, Column 0 (Bottom Left Panel)
        ax_sub1 = fig.add_subplot(gs[0, 0])

        # gs[1, 1] means: Row 1, Column 1 (Bottom Right Panel)
        ax_sub2 = fig.add_subplot(gs[0, 1])

        # Plot frag_rate from bbp and uvp relationship as scatter plot
        # NOTE: frag_rate is now the raw, signed Dbbl in both pipelines
        # (comment #43 correction) - it CAN be negative (net aggregation).
        # log10 of a negative value is NaN, so those rows are naturally
        # dropped by the isfinite mask below rather than silently distorting
        # the comparison; this is an accepted trade-off of using a log-log
        # scatter to compare magnitudes across two orders-of-magnitude proxies.
        log_uvp = np.log10(UVP_frag['frag_rate'].values)
        log_bbp = np.log10(BBP_frag['frag_rate'].values)

        # Create a combined mask: True only where BOTH values are normal, finite numbers
        valid_mask = np.isfinite(log_uvp) & np.isfinite(log_bbp)

        # Filter both arrays simultaneously to keep them perfectly aligned
        log_uvp = log_uvp[valid_mask]
        log_bbp = log_bbp[valid_mask]

        ax_main.scatter(log_uvp, log_bbp, color='#2166ac', s=100, edgecolor='black', linewidth=1.5, alpha=0.8, zorder=2)

        # 1 : 1 reference line
        all_vals = np.concatenate([log_uvp, log_bbp])
        extent = 0.3

        # Extract only the numbers that are NOT nan, inf, or -inf
        finite_vals = all_vals[np.isfinite(all_vals)]

        # Now you can safely use standard .min() and .max()
        lims = [finite_vals.min() - extent, finite_vals.max() + extent]

        ax_main.plot(lims, lims, "--", lw=2, alpha=1, zorder=5, label="1:1", color='black')
        ax_main.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)
        # y axis
        ax_main.set_ylabel(r"$\log_{10}(D_{\mathrm{bbl}_{\mathrm{BBP}}})$ (d$^{-1}$)", size=size, labelpad=pad)
        ax_main.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
        # x axis
        ax_main.set_xlabel(r"$\log_{10}(D_{\mathrm{bbl}_{\mathrm{UVP}}})$ (d$^{-1}$)", size=size, labelpad=pad)
        ax_main.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)

        # Main legend box
        legend_fontsize = 18
        ax_main.legend(fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
                       borderpad=0.9, frameon=True, loc='lower right', edgecolor='black',
                       fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)
        ax_main.text(
            0.025, 0.92, 'c',
            color='black', fontsize=35,
            ha='center', va='center',
            fontfamily='serif', fontweight='bold',
            transform=ax_main.transAxes
        )
        for spine in ax_main.spines.values():
            spine.set_linewidth(2)

        # Compare frag rates with depth for bbp and uvp
        frag_func.plot_median_frag_rate_prof_robust(
            ax_sub1,
            UVP_frag_rate_uncertainty_robust_df,
            BBP_frag_rate_uncertainty_robust_df,
            subplot_indice='a', labelsize=size, l=l, w=w, pad=pad,
            linewidth=linewidth, grid_lw=grid_lw,
            uvp_color=COLOR_UVP, bbp_color=COLOR_BBP)

        frag_func.plot_median_frag_contrib_prof_robust(
            ax_sub2,
            UVP_frag_contrib_uncertainty_robust_df,
            BBP_frag_contrib_uncertainty_robust_df,
            subplot_indice='b', labelsize=size, l=l, w=w, pad=pad,
            linewidth=linewidth, grid_lw=grid_lw,
            uvp_color=COLOR_UVP, bbp_color=COLOR_BBP)

        plt.tight_layout()
        # Figure output folder moved under Fragmentation_rates_NEW for
        # consistency with the rest of the bbp-spike pipeline. Adjust if
        # you'd rather keep comparison figures alongside the old UVP-only
        # figures folder instead.
        plt.savefig(f'{OUT}/analysis_figures/BBP_vs_UVP/frag_rate_contrib_BBP_vs_UVP_robust_uncertainties.png', dpi=300)
        plt.show()