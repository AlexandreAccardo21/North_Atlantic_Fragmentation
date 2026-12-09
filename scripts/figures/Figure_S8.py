# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S8  (formerly Figure S4 in Figure_S2_S3_S4.py)
# =============================================================================
# Two-panel diagnostic for one profile pair of WMO_2903794_plume_1:
#   (a) raw small-particle backscattering (bbs) profiles at t-∆t/2 and
#       t+∆t/2;
#   (b) the resulting dbbs/dt profile, computed under three hypothetical
#       small-particle sinking speeds (w_s).
# Split out of the combined Figure_S2_S3_S4.py script into an independent
# script, working in its own output directory. Unlike Figure S2/S6, this
# figure only needs the pre-computed {plume_id}_bbs_interp.csv (written
# upstream by Initialization_rates.py), so no plume/temporal-bin rebuild is
# required here -- the build logic (the dbbs/dt computation loop and the
# two-panel plot) is otherwise byte-identical to the original. Only the
# output directory and the saved filename have been updated to match the
# figure's new numbering (S4 -> S8).
# =============================================================================

# Standard library
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import interp1d
import warnings
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
import math

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


def bin_midpoint(x, precision):
    """
    Return the midpoint of the bin that contains scalar value `x`, given a
    bin width of `precision`.

    Parameters
    ----------
    x : float
        The value to bin.
    precision : float
        Width of each bin (e.g. 50 for 50-m depth bins).

    Returns
    -------
    float
        Midpoint of the bin containing `x`.
    """
    lower_edge = math.floor(x / precision) * precision
    return lower_edge + precision / 2


# =============================================================================
# 0.  Configuration
# =============================================================================

# Folder containing pre-processed interpolated small-particle DataFrames
# (written by Initialization_rates.py)
DATA_ROOT = f'{FRAG}'

# Output directory (independent working directory for this figure)
FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

# Depth-bin width [m] used throughout
DEPTH_BIN_WIDTH = 50

# Small-particle hypothetical sinking speeds [m d⁻¹]
W_S_LIST = [0, 5, 10]

# =============================================
# For the figure focus on WMO_2903794_plume_1
# =============================================
plume_id = 'WMO_2903794_plume_1'

print('=' * 60)
print(f'Processing plume: {plume_id}')
print('=' * 60)

try:
    # Label settings
    size = 17
    pad = 8

    # Tick parameters
    l = 8
    w = 2
    linewidth = 5
    spine_linewidth = 2

    # ------------------------------------------------------------------
    # Compute dbbs/dt (Lagrangian rate of change of small-particle bbp)
    # ------------------------------------------------------------------
    print('\n  Computing dbbs/dt …')

    # Reload the full (unfiltered) interpolated bbs for the derivative step,
    # then convert profile date to matplotlib day numbers for differencing.
    bbp_plume_interp = pd.read_csv(
        f'{DATA_ROOT}/bbs_interp/{plume_id}_bbs_interp.csv'
    )
    bbp_plume_interp['date_days'] = mdates.date2num(
        pd.to_datetime(bbp_plume_interp['date'])
    )
    bbp_plume_interp = bbp_plume_interp.sort_values(['date', 'depth'])

    profiles = bbp_plume_interp['date'].unique()  # sorted unique profile dates
    results = []

    for i in range(len(profiles) - 1):
        profile_prev = profiles[i]
        profile_next = profiles[i + 1]

        df_prev = bbp_plume_interp[
            bbp_plume_interp['date'] == profile_prev
        ].sort_values('depth')
        df_next = bbp_plume_interp[
            bbp_plume_interp['date'] == profile_next
        ].sort_values('depth')

        # Time separation between consecutive profiles [days]
        t_prev = df_prev['date_days'].iloc[0]
        t_next = df_next['date_days'].iloc[0]
        delta_t = t_next - t_prev

        print(f'  Profile pair: {profile_prev} → {profile_next}  '
              f'  Δt = {round(delta_t)} days')

        if delta_t <= 0:
            # Skip pairs in reverse chronological order (data artefact)
            continue

        # Midpoint time used to timestamp the derivative
        t_mid = t_prev + delta_t / 2

        # Build linear interpolators for each profile in depth space
        f_prev = interp1d(df_prev['depth'], df_prev['bbs'],
                          kind='linear', bounds_error=False,
                          fill_value=np.nan)
        f_next = interp1d(df_next['depth'], df_next['bbs'],
                          kind='linear', bounds_error=False,
                          fill_value=np.nan)

        # Depth grid covering the intersection of both profiles
        depth_min  = max(df_prev['depth'].min(), df_next['depth'].min())
        depth_max  = min(df_prev['depth'].max(), df_next['depth'].max())
        depth_grid = np.arange(np.floor(depth_min),
                               np.ceil(depth_max) + 1, 1.0)

        for w_s in W_S_LIST:
            # Shift sampling depths to account for small-particle sinking:
            # a parcel at depth z at time t_mid was at z − w_s·(Δt/2) at t_prev
            # and at z + w_s·(Δt/2) at t_next.
            z_prev = depth_grid - w_s * delta_t / 2
            z_next = depth_grid + w_s * delta_t / 2

            bbs_prev = f_prev(z_prev)
            bbs_next = f_next(z_next)

            # Central-difference estimate of dbbs/dt [m⁻¹ d⁻¹]
            dbbs_dt = (bbs_next - bbs_prev) / delta_t

            df_out = pd.DataFrame({
                'date_mid':   f"{profile_prev}_to_{profile_next}",
                'depth':      depth_grid,
                'w_s':        w_s,
                'dbbs_dt':    dbbs_dt,
                't_mid_days': t_mid,
            })
            results.append(df_out)

    # Concatenate all profile-pair/sinking-speed combinations
    dbbs_dt_df = pd.concat(results, ignore_index=True)

    # ------------------------------------------------------------------
    # Bin and visualise dbbs/dt
    # ------------------------------------------------------------------

    # Bin onto 50-m depth grid
    dbbs_dt_df['depth_bin'] = dbbs_dt_df['depth'].apply(
        lambda x: int(bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
    )
    # Average across the depth bin (one row per profile-pair × w_s × depth_bin)
    dbbs_dt_bin = (
        dbbs_dt_df
        .groupby(['date_mid', 't_mid_days', 'depth_bin', 'w_s'])
        .agg(dbbs_dt=('dbbs_dt', 'mean'))
        .reset_index()
    )
    # Focus on the mesopelagic
    dbbs_dt_bin = dbbs_dt_bin[dbbs_dt_bin['depth_bin'] >= 200]

    # Diagnostic plots: raw bbs + dbbs/dt side by side for each profile pair
    scale_bbs = 1e-4
    scale_dbbs = 1e-5
    df_plot_profiles = bbp_plume_interp[bbp_plume_interp['depth'] >= 200]
    cmap_ws = plt.get_cmap('viridis_r', len(W_S_LIST))
    norm_ws = plt.Normalize(min(W_S_LIST), max(W_S_LIST))

    for profile_pair in dbbs_dt_bin['date_mid'].unique()[5:6]:
        profile1, profile2 = profile_pair.split('_to_')
        df1 = df_plot_profiles[
            df_plot_profiles['date'] == profile1
        ].sort_values('depth')
        df2 = df_plot_profiles[
            df_plot_profiles['date'] == profile2
        ].sort_values('depth')
        df_pair_bin = dbbs_dt_bin[dbbs_dt_bin['date_mid'] == profile_pair]

        fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)

        ax = axes[0]
        ax.plot(df1['bbs'] / scale_bbs, df1['depth'],
                label=profile1, color='blue')
        ax.plot(df2['bbs'] / scale_bbs, df2['depth'],
                label=profile2, color='red')
        ax.invert_yaxis()
        ax.set_ylim(1000, 200)
        ax.set_xlabel(r'$bbs$ ($\mathrm{m}^{-1} \cdot 10^{4}$)', size=size, labelpad=pad)
        ax.set_ylabel('Depth (m)', size=size, labelpad=pad)
        # ax.set_title('Raw bbs profiles')

        first_profile = mlines.Line2D([], [], color='blue', lw=linewidth/2, label='t-∆t/2')
        second_profile = mlines.Line2D([], [], color='red', lw=linewidth/2, label='t+∆t/2')

        legend_handles = [first_profile, second_profile]
        legend_size = 15

        ax.legend(
            handles=legend_handles,
            loc='lower right',
            # bbox_to_anchor=(0.825, 0.65),  # Position centered at the top of the canvas framework
            ncol=1,                      # Organized in 2 columns to keep it compact
            fontsize=legend_size,
            frameon=True,
            edgecolor='black',
            facecolor='white',
            fancybox=True,
            framealpha=1,
            columnspacing=2.0,
            handlelength=1.5,
            handletextpad=0.8,
            borderpad=0.9,
            labelspacing=0.8
        )

        ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        ax.tick_params(labelsize=size, pad=pad, length=l, width=w)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(200))
        # Subplot indice
        ax.text(
            0.05, 0.95, "a",
            color='black', fontsize=30,
            ha='center', va='center',
            fontfamily='serif', fontweight='bold',
            transform=ax.transAxes)

        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)
            spine.set_edgecolor("black")


        # Second subplot

        ax = axes[1]
        for w_s in W_S_LIST:
            df_w = df_pair_bin[df_pair_bin['w_s'] == w_s]
            ax.plot(df_w['dbbs_dt'] / scale_dbbs, df_w['depth_bin'],
                    label=f'$w_s$ = {w_s} m d⁻¹', linewidth=2,
                    color=cmap_ws(norm_ws(w_s)))

        ax.axvline(0, color='k', linestyle='--', linewidth=1)
        ax.invert_yaxis()
        ax.set_ylim(1000, 200)
        ax.set_xlabel(r'$dbbs$/$dt$ ($\mathrm{m}^{-1} \cdot \mathrm{d}^{-1} \cdot 10^{5}$)', size=size, labelpad=pad)
        # ax.set_title('Rate of change of bbs (50-m bins)')

        ax.legend(
            loc='lower right',
            # bbox_to_anchor=(0.825, 0.65),  # Position centered at the top of the canvas framework
            ncol=1,                      # Organized in 2 columns to keep it compact
            fontsize=legend_size,
            frameon=True,
            edgecolor='black',
            facecolor='white',
            fancybox=True,
            framealpha=1,
            columnspacing=2.0,
            handlelength=1.5,
            handletextpad=0.8,
            borderpad=0.9,
            labelspacing=0.8
        )

        # Subplot indice
        ax.text(
            0.05, 0.95, "b",
            color='black', fontsize=30,
            ha='center', va='center',
            fontfamily='serif', fontweight='bold',
            transform=ax.transAxes)

        ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        ax.tick_params(labelsize=size, pad=pad, length=l, width=w)

        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)
            spine.set_edgecolor("black")

        plt.tight_layout()
        plt.savefig(f'{FIG_ROOT}/Figure_S8.png', dpi=300)
        # plt.show()
        print(f"Saved: {FIG_ROOT}/Figure_S8.png")

except Exception as e:
    # Extract the exact line number where the error was triggered
    error_line = e.__traceback__.tb_lineno
    print(f"\n  [ERROR] Failed to process {plume_id}")
    print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")