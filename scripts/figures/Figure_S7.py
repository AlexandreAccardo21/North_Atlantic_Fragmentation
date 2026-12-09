# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S7  (formerly Figure S3 in Figure_S2_S3_S4.py)
# =============================================================================
# Diverging colour-mesh of the large-particle time-derivative (dbbl_UVP/dt)
# for WMO_2903794_plume_1. Split out of the combined Figure_S2_S3_S4.py
# script into an independent script, working in its own output directory.
# Unlike Figure S2/S6, this figure only needs the pre-computed
# {plume_id}_big_part_df.csv (written upstream by Initialization_rates.py),
# so no plume/temporal-bin rebuild is required here -- the build logic
# (compute_time_derivative()) is otherwise byte-identical to the original.
# Only the output directory and the saved filename have been updated to
# match the figure's new numbering (S3 -> S7).
# =============================================================================

# Standard library
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


def compute_time_derivative(df, plume_id, scale, size, pad,
                            l, w, cmap='bwr', save_path=None):
    """
    Plot a diverging colour-mesh of the time-derivative of large-particle
    bbp (dbbl/dt), which has already been computed and stored in 'dbbl_dt'.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: 'depth_binned', 'temporal_bin',
        'linear_peak_timing_centered_filled', 'dbbl_dt'.
    plume_id : str or int
    scale : float
    cmap : str, optional
    save_path : str, optional
    xlim : tuple of str, optional
    """

    # Make a copy to avoid modifying the original df
    df_new = df.copy()
    # Ensure the time column is in datetime format
    df_new['linear_peak_timing_centered_filled'] = pd.to_datetime(df_new['linear_peak_timing_centered_filled'])
    # Get unique depths and sort
    depths = np.sort(df_new['depth_binned'].unique())

    # Prepare Z (values) and X (time)
    Z = []
    X = []

    for depth in depths:
        row = df_new[df_new['depth_binned'] == depth].sort_values('linear_peak_timing_centered_filled')
        Z.append(row['dbbl_dt'].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    # Convert dates to matplotlib numbers for plotting
    X_num = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)

    #plt.figure(figsize=(12, 8))

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Center colormap at zero
    vmax = np.nanmax(np.abs(Z/scale))

    pcm = plt.pcolormesh(
        X_num,
        Y_grid,
        Z/scale,
        shading='auto',
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax
    )

    # Format x-axis as dates
    plt.gca().xaxis_date()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha='right')
    plt.gca().tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
    plt.gca().tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
    plt.xlabel('Time', fontsize=size)
    plt.ylabel('Depth (m)', fontsize=size)

    # Reverse y-axis
    plt.gca().invert_yaxis()
    plt.ylim(1100, 100)

    # Calculate current data range
    t_min = df_new['linear_peak_timing_centered_filled'].min()
    t_max = df_new['linear_peak_timing_centered_filled'].max()

    # Apply 10-day padding
    start_date = t_min - pd.Timedelta(days=10)
    end_date = t_max + pd.Timedelta(days=10)

    # Set the limits
    plt.xlim(start_date, end_date)
    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label(r'$\mathit{dbbl}_{UVP}/dt$ ($m^{-1} \cdot 10^{5}$)', fontsize=size)
    cbar.ax.tick_params(labelsize=size, axis='both', pad=pad, length=l, width=w)

    for spine in cbar.ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_edgecolor('black')

    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/Figure_S7.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.show()


# =============================================================================
# 0.  Configuration
# =============================================================================

# Folder containing pre-processed large-particle DataFrames
# (written by Initialization_rates.py)
DATA_ROOT = f'{FRAG}'

# Output directory (independent working directory for this figure)
FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

# =============================================
# For the figure focus on WMO_2903794_plume_1
# =============================================
plume_id = 'WMO_2903794_plume_1'

print('=' * 60)
print(f'Processing plume: {plume_id}')
print('=' * 60)

try:
    # Import big particle dataframe
    big_part_df_filtered = pd.read_csv(
        f'{DATA_ROOT}/{plume_id}_big_part_df.csv')

    # Label settings
    size = 17
    pad = 8

    # Tick parameters
    l = 8
    w = 2
    linewidth = 5
    spine_linewidth = 2

    # dbbl_uvp/dt -- this produces Figure_S7.png
    compute_time_derivative(
        big_part_df_filtered, plume_id, scale=1e-5, cmap='bwr',
        size=size, pad=pad, l=l, w=w,
        save_path=f'{FIG_ROOT}')

except Exception as e:
    # Extract the exact line number where the error was triggered
    error_line = e.__traceback__.tb_lineno
    print(f"\n  [ERROR] Failed to process {plume_id}")
    print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")