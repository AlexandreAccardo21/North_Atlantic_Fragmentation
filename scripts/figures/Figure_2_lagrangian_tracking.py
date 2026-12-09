# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# Import the helper-function module
import math
import Plotting_functions as plot_func

# Standard library
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from scipy.interpolate import interp1d
import warnings

from scipy import stats
from scipy.stats import linregress, t
from matplotlib.colors import LogNorm
import matplotlib.lines as mlines
from matplotlib import ticker as mticker

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


# =============================================================================
# Useful functions
# =============================================================================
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


def extract_good_plumes(folder_path):
    """
    Scan `folder_path` for PNG files that match the naming convention
    ``WMO_*_uvp*.png`` and extract the plume ID (everything before '_uvp').

    Parameters
    ----------
    folder_path : str
        Absolute path to the folder containing quality-controlled plume PNGs.

    Returns
    -------
    list of str
        Sorted list of plume ID strings (e.g. 'WMO_6903548_2021_plume01').
    """
    good_plumes = []

    try:
        all_items = os.listdir(folder_path) if os.path.isdir(folder_path) else [l.strip() for l in open(str(folder_path).rstrip('/') + '.txt') if l.strip()]
        png_files = [item for item in all_items if item.endswith('.png') and item.startswith('WMO_')]

        for file_name in png_files:

            try:
                extracted_name = file_name.split('_uvp')[0]
                good_plumes.append(extracted_name)

            except IndexError:
                print(f"Skipped file (no '_uvp' found): {file_name}")

        print(f"Total PNG files found: {len(png_files)}")
        print(f"Total 'good_plumes' extracted: {len(good_plumes)}")

        return good_plumes

    except FileNotFoundError:
        print(f"Error: The folder path was not found: {folder_path}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    return good_plumes


def compute_midpoint_and_area():
    """
    Pre-compute the diameter midpoint and theoretical cross-sectional area for
    each UVP size class.

    Size classes are defined as diameter ranges in µm; areas are returned in m²

    Returns
    -------
    MIDPOINT_DIAMETER_UM : dict
        {density_column_name: midpoint_diameter_µm}
    AREA_DICT_M2 : dict
        {density_column_name: cross_sectional_area_m²}

    """
    # Original list of size classes (diameters in µm)
    SIZE_CLASSES = [
            '80.6-102', '102-128', '128-161', '161-203', 
            '203-256', '256-323', '323-406', '406-512', 
            '512-645', '645-813', '813-1020', '1020-1290', 
            '1290-1630', '1630-2050', '2050-2580', '2580-3250'
                ]

    # Create dictionary with midpoint values (µm) and theoretical particle area (m²)
    MIDPOINT_DIAMETER_UM = {}
    AREA_DICT_M2 = {}

    for s in SIZE_CLASSES:
        lower, upper = map(float, s.split('-'))
        midpoint_diameter_um = (lower + upper) / 2

        # Create the standardized column key (e.g. 'NP_Size_80_per_m3')
        lower_str = str(int(lower)) if lower.is_integer() else str(lower)
        uvp_count_col = f'NP_Size_{lower_str}' # Base name for the original column
        uvp_density_col = f'{uvp_count_col}_per_m3' # Name for the density column

        MIDPOINT_DIAMETER_UM[uvp_density_col] = midpoint_diameter_um

        # Compute theoretical particle cross-sectional area (A = π * r²)
        area_um2 = math.pi * (midpoint_diameter_um / 2)**2
        # Convert µm² to m² (1 µm² = 1e-12 m²)
        area_m2 = area_um2 * 1e-12
        AREA_DICT_M2[uvp_density_col] = area_m2

    return MIDPOINT_DIAMETER_UM, AREA_DICT_M2


# =============================================================================
# 0.  Configuration
# =============================================================================

GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'
FIG_ROOT = f'{FIG_MAIN}'
DATA_ROOT = f'{FRAG}'

BBP_CONSTANT = 0.024
DEPTH_BIN_WIDTH = 50
BIN_EDGES = [-25, -15, -5, 5, 15, 25]
BIN_LABELS = ['t-25:t-15', 't-15:t-5', 't-5:t+5', 't+5:t+15', 't+15:t+25']
TEMPORAL_BIN_TO_CENTER = {
    't-25:t-15': -20, 't-15:t-5': -10, 't-5:t+5': 0,
    't+5:t+15': 10,  't+15:t+25': 20}
W_S_LIST = [0, 5, 10]


good_plumes = extract_good_plumes(GOOD_PLUMES_FOLDER)
MIDPOINT_DIAMETER_UM, AREA_DICT_M2 = compute_midpoint_and_area()


# =============================================================================
# 2.  Function definitions
# =============================================================================
def plot_temp_depth_heatmap(ax, df, plume_id, slope, variable,
                            scale, var_label, size, pad, l, w,
                            subplot_indice, cmap='viridis',
                            save_path=None,
                            remove_xtick_labels=False):
    """
    Colour-mesh (time × depth) of any scalar variable.
    (Unchanged from original — operates on an externally supplied ax.)
    """
    depths = np.sort(df['depth_binned'].unique())
    df['linear_peak_timing_centered_filled'] = pd.to_datetime(
        df['linear_peak_timing_centered_filled'])

    Z, X = [], []
    for depth in depths:
        row = df[df['depth_binned'] == depth].sort_values(
            'linear_peak_timing_centered_filled')
        Z.append(row[variable].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    X_num  = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)

    pcm = ax.pcolormesh(X_num, Y_grid, Z / scale,
                        shading='auto', cmap=cmap)

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    ax.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
    ax.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
    ax.set_xlabel('', fontsize=size)
    ax.set_ylabel('Depth (m)', fontsize=size)
    ax.invert_yaxis()

    t_min = df['linear_peak_timing_centered_filled'].min()
    t_max = df['linear_peak_timing_centered_filled'].max()
    ax.set_xlim(t_min - pd.Timedelta(days=10),
                t_max + pd.Timedelta(days=10))
    ax.set_ylim(1100, 100)

    if remove_xtick_labels:
        ax.set_xticklabels([])
        ax.set_xlabel('')

    fig = ax.get_figure()
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(f'{var_label}', fontsize=size)
    cbar.ax.tick_params(labelsize=size, axis='both', pad=pad, length=l, width=w)
    for spine in cbar.ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_edgecolor('black')
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    ax.text(0.035, 0.95, subplot_indice,
            color='black', fontsize=40,
            ha='center', va='center',
            fontfamily='serif', fontweight='bold',
            transform=ax.transAxes)

    unique_times = np.sort(df['linear_peak_timing_centered_filled'].unique())
    mid_idx = len(unique_times) // 2
    x0 = mdates.date2num(unique_times[mid_idx]) - 1
    y0 = (1100 + 100) / 2
    x_line = np.linspace(x0 - 13, x0 + 13, 20)
    y_line = slope * (x_line - x0) + y0
    ax.plot(x_line, y_line, color='red', linestyle='-', linewidth=3, zorder=10)


def plot_tot_part_abun_weighted(uvp_data, df_plume, peak_timing_df, size, l, w, pad,
                                fig=None, axes=None,
                                save_path=None):
    """
    Scatter plot (time × depth) for each UVP size class, with WLS regression.
 
    Parameters
    ----------
    uvp_data, df_plume, peak_timing_df : pd.DataFrame
        As in the original version.
    fig : matplotlib.figure.Figure, optional
        External figure to draw into.  If None a standalone figure is created.
    axes : array-like of Axes, optional
        10 pre-created axes (flattened, row-major) corresponding to a 5×2 grid.
        Required when `fig` is supplied; ignored when `fig` is None.
    save_path : str, optional
        Directory to save a standalone PNG (only used when fig is None).
 
    Returns
    -------
    sv_df : pd.DataFrame
        Sinking-velocity results table.
    """
 
    plume_id = df_plume['plume_id'].iloc[0]
 
    start_date = pd.to_datetime(df_plume['date'].min()) - pd.Timedelta(days=30)
    end_date   = pd.to_datetime(df_plume['date'].max()) + pd.Timedelta(days=5 * 30)
 
    uvp_data['date'] = pd.to_datetime(uvp_data['date'])
    peak_timing_df['peak_timing_mean'] = pd.to_datetime(
        peak_timing_df['peak_timing_mean'])
 
    uvp_data_plume = uvp_data[
        (uvp_data['date'] >= start_date) &
        (uvp_data['date'] <= end_date)]
 
    sv_results = []
 
    size_classes = [
        ('NP_Size_203',  '203–256 µm'),
        ('NP_Size_256',  '256–323 µm'),
        ('NP_Size_323',  '323–406 µm'),
        ('NP_Size_406',  '406–512 µm'),
        ('NP_Size_512',  '512–645 µm'),
        ('NP_Size_645',  '645–813 µm'),
        ('NP_Size_813',  '813–1020 µm'),
        ('NP_Size_1020', '1020–1290 µm'),
        ('NP_Size_1290', '1290–1630 µm'),
        ('NP_Size_1630', '1630–2050 µm'),
    ]
 
    # ------------------------------------------------------------------
    # Create or reuse figure / axes
    # ------------------------------------------------------------------
    standalone = fig is None
    if standalone:
        fig, axes_arr = plt.subplots(5, 2, figsize=(10, 25))
                                     #sharex=True, sharey=True)
        axes_arr = axes_arr.flatten()
    else:
        axes_arr = list(axes)   # accept any sequence of 10 Axes
 
    # ------------------------------------------------------------------
    # Plot each size class
    # ------------------------------------------------------------------
    for i, (ax, (col, title)) in enumerate(zip(axes_arr, size_classes)):
 
        sc = ax.scatter(
            uvp_data_plume['date'],
            uvp_data_plume['Pressure [dbar]'] * -1,
            c=uvp_data_plume[col],
            cmap='viridis',
            s=50,
            norm=LogNorm(
                vmin=uvp_data_plume[col].replace(0, np.nan).min(),
                vmax=uvp_data_plume[col].max()))
 
        peak_data_for_plot = peak_timing_df.dropna(
            subset=['peak_timing_mean', 'peak_timing_std']).copy()
        peak_data_for_plot['peak_timing_std_td'] = pd.to_timedelta(
            peak_data_for_plot['peak_timing_std'])
 
        for _, row in peak_data_for_plot.iterrows():
            ax.errorbar(
                x=row['peak_timing_mean'],
                y=-row['mean_depth'],
                xerr=row['peak_timing_std_td'],
                fmt='o', markersize=10, alpha=0.7,
                mfc='none', mec='red', ecolor='red',
                elinewidth=1.5, capsize=0)
 
        # --- Weighted Linear Regression ---
        x_all    = mdates.date2num(peak_data_for_plot['peak_timing_mean'])
        y_all    = -peak_data_for_plot['mean_depth']
        std_days_all = (peak_data_for_plot['peak_timing_std_td']
                        .dt.total_seconds() / (24 * 3600))
        valid_mask = std_days_all > 1e-6
        x, y       = x_all[valid_mask], y_all[valid_mask]
        std_days   = std_days_all[valid_mask]
        weights    = 1.0 / (std_days ** 2)
 
        sv_m_d = r2_wls = np.nan
 
        if len(x) >= 2 and np.all(weights > 0):
            p, cov = np.polyfit(x, y, 1, w=weights, cov=True)
            slope_wls, intercept_wls = p
 
            y_calc    = np.linspace(-1050, 50, 200)
            x_fit_calc = (y_calc - intercept_wls) / slope_wls
            ax.plot(mdates.num2date(x_fit_calc), y_calc,
                    color='red', linewidth=3, alpha=0.7)
 
            y_mean_weighted   = np.sum(weights * y) / np.sum(weights)
            ss_total_weighted = np.sum(weights * (y - y_mean_weighted) ** 2)
            ss_residual_weighted = np.sum(weights * (y - np.polyval(p, x)) ** 2)
            r2_wls = (1 - ss_residual_weighted / ss_total_weighted
                      if ss_total_weighted > 1e-6 else np.nan)
            sv_m_d  = -slope_wls
            std_err_slope = np.sqrt(cov[0][0]) if cov is not None else np.nan
 
            sv_results.append({
                'plume_id':   plume_id,
                'SV_m_d':     sv_m_d,
                'R2_sv':      r2_wls,
                'Slope_sv':   slope_wls,
                'Std_sv':     std_err_slope,
                'Intercept_sv': intercept_wls,
            })
 
        # Axis formatting — shared tick style applied to every subplot;
        # labels shown only where needed (left column / bottom row).
        ax.set_title(f'{title}', fontsize=size)
 
        # ── Y-axis Formatting ──────────────────────────────────────────
        ax.set_ylim(-1000, 0)
        ax.set_title(f'{title}', fontsize=size)
        
        # Explicitly define ticks
        depth_ticks = np.arange(-1000, 1, 200)
        
        if i % 2 == 0:
            # LEFT COLUMN
            ax.set_ylabel('Depth (m)', fontsize=size)
            ax.set_yticks(depth_ticks)
            # Use abs() for depth as requested
            ax.tick_params(axis='y', labelleft=True, labelsize=size, 
                           pad=pad, length=l, width=w)
            ax.set_yticklabels([abs(int(y)) for y in depth_ticks])
        else:
            # RIGHT COLUMN
            ax.set_yticks(depth_ticks)
            #ax.set_yticklabels([]) # Keep ticks, hide labels
            ax.tick_params(axis='y', labelleft=False, pad=pad, length=l, width=w)
            ax.set_ylabel('')
 
        # ── X-axis ────────────────────────────────────────────────────
        # Format dates consistently on every panel …
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
 
        if i >= 8:
            # Bottom row: show rotated date labels and axis title
            ax.tick_params(axis='x', labelbottom=True)
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            ax.set_xlabel('', fontsize=size)
        else:
            # Upper rows: hide label text, keep ticks visible
            ax.tick_params(axis='x', labelbottom=False)
            ax.set_xticklabels([])
            ax.set_xlabel('')

        for spine in ax.spines.values():
            spine.set_linewidth(2)
 
    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    Peak_timing = mlines.Line2D(
        [], [], color='red', marker='o', alpha=0.7, markersize=10,
        markeredgewidth=3, markeredgecolor='red', markerfacecolor='none',
        linestyle='-', label='Peak timing (± SD)')
    SV = mlines.Line2D(
        [], [], color='red', linestyle='-', linewidth=3,
        alpha=0.7, label='WLS Regression (SV)')
    glob_legend = axes_arr[0].legend(
        handles=[Peak_timing, SV], fontsize=size, labelspacing=1.25,
        borderpad=0.75, frameon=True, loc='upper right', ncol=1,
        edgecolor='black', handletextpad=1, handlelength=1.5,
        fancybox=True, shadow=False, framealpha=1)
    for text in glob_legend.get_texts():
        text.set_ha('left')
        text.set_multialignment('left')
 
    # ------------------------------------------------------------------
    # Shared colourbar anchored to the left 5×2 block
    # ------------------------------------------------------------------
    fig.canvas.draw()
 
    top_pos    = axes_arr[0].get_position()
    bottom_pos = axes_arr[-2].get_position()
 
    if standalone:
        # Classic placement when the function owns the whole figure
        left   = 0.925
        width  = 0.02
        bottom = bottom_pos.y0
        height = top_pos.y1 - bottom_pos.y0
    else:
        # Place the colourbar just to the right of the left subplot block,
        # leaving a small gap before the right column starts.
        left   = top_pos.x1 + 0.22
        width  = 0.008
        bottom = bottom_pos.y0
        height = top_pos.y1 - bottom_pos.y0



    # Color bar
    cbar_ax = fig.add_axes([left, bottom, width, height])
    vmin = uvp_data_plume[col].replace(0, np.nan).min()
    vmax = uvp_data_plume[col].max()
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.ax.set_title(r'$\# \cdot \text{L}^{-1}$', fontsize=size,
                  loc='left',   # 'left', 'center', or 'right'
                  pad=8)  
    current_ticks = cbar.get_ticks()
    ticks_inside = [t for t in current_ticks if vmin < t < vmax]
    new_ticks = [vmin] + ticks_inside + [vmax]
    cbar.set_ticks(new_ticks)
    cbar.ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    cbar.ax.tick_params(labelsize=size, axis='both', pad=pad, length=l, width=w)
    
    # ── Minor ticks on the right ──────────────────────────────────────────
    cbar.minorticks_on()
    cbar.ax.yaxis.set_minor_formatter(mticker.LogFormatter(minor_thresholds=(2, 0.4)))
    cbar.ax.tick_params(which='minor', labelsize=size * 0.75,   # slightly smaller
                        axis='y', pad=pad, length=l * 0.6, width=w)
    
    cbar_ax.yaxis.set_ticks_position('right')
    cbar_ax.yaxis.set_label_position('right')
    for spine in cbar.ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_edgecolor('black')

    fig.autofmt_xdate()
 
    if standalone and save_path:
        filename = os.path.join(save_path, f'{plume_id}_uvp_ts_with_peaks.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
 
    return pd.DataFrame(sv_results)


# =============================================================================
# 3.  Main loop
# =============================================================================
good_plumes = ['WMO_2903794_plume_1']
for plume_id in good_plumes:
    print('=' * 60)
    print(f'Processing plume: {plume_id}')
    print('=' * 60)

    file_name = f"{plume_id}.csv"
    full_path = os.path.join(PLUME_DF_FOLDER, file_name)

    if not os.path.exists(full_path):
        print(f"[WARNING] File not found, skipping: {full_path}")
        continue

    try:
        # ------------------------------------------------------------------
        # Load data
        # ------------------------------------------------------------------
        print('\n  Loading plume DataFrame …')
        plume_df = pd.read_csv(full_path)
        wmo = plume_df['WMO'].iloc[0].astype(str)

        uvp_data = pd.read_csv(
            f'{FLOAT}/uvp_data/uvp_data_WMO_{wmo}_clean.csv')
        df_peak_mean = pd.read_csv(
            f'{PLUME_DF_FOLDER}/peak_timings/'
            f'{plume_id}_mean_peak_timings.csv')
        peak_timing_reg_df = pd.read_csv(
            f'{PLUME_DF_FOLDER}/peak_timings/{plume_id}_sv.csv')

        slope = peak_timing_reg_df['SV_m_d'].values[0]

        big_part_df_filtered = pd.read_csv(
            f'{DATA_ROOT}/{plume_id}_big_part_df.csv')
        small_part_df_filtered = pd.read_csv(
            f'{DATA_ROOT}/{plume_id}_small_part_df_for_plotting.csv')

        # ------------------------------------------------------------------
        # Label / tick parameters (shared by all plotting functions)
        # ------------------------------------------------------------------
        size = 20
        pad = 8
        l = 8
        w = 2

        # ==================================================================
        # Build the combined figure layout
        # ==================================================================
        #
        #   ┌─────────────────────────┬─────────────────────┐
        #   │                         │   bbl heatmap  (b)  │
        #   │  UVP size-class         │                     │
        #   │  scatter plots  (a)     ├─────────────────────┤
        #   │  (5 rows × 2 cols)      │   bbs heatmap  (c)  │
        #   └─────────────────────────┴─────────────────────┘
        #
        fig = plt.figure(figsize=(35, 20))

        # Outer grid: 2 columns
        # Left is wider (5×2 UVP grid), right holds the two heatmaps
        gs = gridspec.GridSpec(
            1, 2, figure=fig,
            width_ratios=[1.4, 1],   # UVP panel wider than heatmaps
            wspace=0.2)

        # ── Left column: 5 rows × 2 cols for the UVP size-class panels ──
        gs_left = gridspec.GridSpecFromSubplotSpec(
            5, 2, subplot_spec=gs[0],
            hspace=0.2, wspace=0.10)

        uvp_axes = [fig.add_subplot(gs_left[r, c])
                    for r in range(5) for c in range(2)]

        # Share x- and y-axes across all 10 UVP panels
        for ax in uvp_axes[1:]:
            ax.sharex(uvp_axes[0])
            ax.sharey(uvp_axes[0])

        # ── Right column: 2 rows stacked for the heatmaps ──
        gs_right = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=gs[1],
            hspace=0.08)

        ax_bbl = fig.add_subplot(gs_right[0])
        ax_bbs = fig.add_subplot(gs_right[1])

        # ==================================================================
        # Call the plotting functions
        # ==================================================================

        # (a) UVP size-class scatter — left panel
        sv_df = plot_tot_part_abun_weighted(
            uvp_data=uvp_data,
            df_plume=plume_df, size=size, pad=pad, l=l, w=w,
            peak_timing_df=df_peak_mean,
            fig=fig,
            axes=uvp_axes)

        # Add a global subplot label to the top-left UVP panel
        pos = uvp_axes[0].get_position()
        
        fig.text(
            0.1, 0.9, 'a',
            color='black', fontsize=40,
            ha='center', va='top',
            fontfamily='serif', fontweight='bold')

        # (b) bbl heatmap — top-right panel
        plot_temp_depth_heatmap(
            ax_bbl,
            big_part_df_filtered, plume_id, slope=slope,
            variable='mean_total_bbp_est_UVP_martin_curve',
            scale=1e-5,
            var_label=r'$\mathit{bbl}_{UVP}$ ($m^{-1} \cdot 10^{5}$)',
            size=size, pad=pad, l=l, w=w, subplot_indice='b',
            remove_xtick_labels=True)

        # (c) bbs heatmap — bottom-right panel
        plot_temp_depth_heatmap(
            ax_bbs,
            small_part_df_filtered, plume_id, slope=slope,
            variable='mean_bbs',
            scale=1e-3,
            var_label=r'$\mathit{bbs}$ ($m^{-1} \cdot 10^{3}$)',
            size=size, pad=pad, l=l, w=w, subplot_indice='c',
            remove_xtick_labels=False)

        # ==================================================================
        # Save and show
        # ==================================================================
        plt.savefig(
            f'{FIG_ROOT}/Figure_2.png',
            dpi=300, bbox_inches='tight')
        plt.show()

    except Exception as e:
        error_line = e.__traceback__.tb_lineno
        print(f"\n  [ERROR] Failed to process {file_name}")
        print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")