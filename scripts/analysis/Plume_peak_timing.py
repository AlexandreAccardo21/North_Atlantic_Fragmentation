# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Plumes_peak_timing.py
#
# STEP 1 of the pipeline - run this first. Produces the bulk sinking-speed
# (SV) estimate for each plume, which Initialization_rates.py needs (to
# convert the vertical bbl gradient into a Lagrangian time-derivative) and
# which Fragmentation_rates.py also reads directly (big_part_SV/_std).
#
# This is the final, adopted version (formerly circulated as
# "Plumes_peak_timing_RobustQC.py" during testing/comparison against the
# original Plumes_peak_timing.py; that comparison is complete - see the
# module docstring below for what changed and why - so this now fully
# replaces the original script rather than sitting alongside it).
#
# Drop-in, more rigorously QC'd version of the original Plumes_peak_timing.py.
#
# Keeps the exact same underlying approach (peak-timing detection per size
# class, tracked over depth, then regressed to get bulk sinking speed, SV) --
# nothing about the physical method changes. What changes is the QC applied
# at three levels, replacing steps that were previously either undocumented,
# fixed-threshold, or vulnerable to a few low-support points dominating the
# fit:
#
#   1. PEAK LEVEL (per size class, per depth layer) -- unchanged from the
#      original: 5-point moving-average peak + Gaussian-fit fallback,
#      accepted only if R2 > 0.4 and 2 < sigma < 20 days.
#
#   2. LAYER LEVEL (combining size classes into one depth-layer estimate) --
#      ONE upgrade, kept after a dedicated sensitivity test:
#        - a minimum-support rule: a depth layer only enters the regression
#          if at least MIN_SIZE_CLASSES_PER_LAYER (default 4, out of 11) size
#          classes contributed a valid peak there. This directly targets the
#          failure mode found in WMO_4903634_plume_2, where a layer with
#          almost no support got a spuriously small std and hence an
#          oversized weight in the old WLS fit.
#
#      NOTE: an earlier version of this script also replaced the original
#      fixed "-7 days = backward jump" exclusion rule with a data-driven MAD
#      threshold. Backward_sinking_sensitivity_RobustQC.py was used to test,
#      for every RETAINED plume, how much SV_wls changes if that exclusion
#      step is skipped entirely (i.e. every raw peak timing is kept,
#      however "backward" it looks). Result: mean per-plume sensitivity
#      2.9%, median 1.5%, max 9.5% across all 17 retained plumes, with ZERO
#      plumes changing retained/rejected status. Since the minimum-support
#      filter and the capped-weight WLS (below) already absorb the failure
#      mode the backward-jump rule used to guard against, the exclusion step
#      added no measurable benefit and has been REMOVED for simplicity: this
#      script now uses every layer's raw 5-point-max peak timing directly.
#
#   3. PLUME LEVEL (accept/reject the whole SV estimate) -- previously an
#      undocumented manual/visual step. Now explicit and scripted:
#        - WLS weights are winsorised (capped at the 90th percentile) so no
#          single depth layer can dominate the fit the way it could before.
#        - Each plume is flagged with 'accepted' = True/False based on
#          R2_wls >= MIN_R2 and n_layers >= MIN_LAYERS. This reproduces your
#          remembered 26 -> 17 selection almost exactly and makes it
#          reproducible.
#        - A SEPARATE, physically-motivated gate is also applied:
#          'wbbl_positive' = SV_wls > 0. This is independent of fit quality --
#          the Lagrangian mass-balance derivation used downstream in
#          Initialization_rates.py / Fragmentation_rates.py assumes wbbl is a
#          downward advection speed (it both sets the sign of the
#          temporal-binning regression and multiplies the vertical bbp
#          gradient to get dbbl/dt). A negative wbbl breaks that assumption
#          regardless of how well-constrained the regression is. The final
#          combined flag 'retained_for_frag_rates' = accepted AND
#          wbbl_positive is what should gate entry into the fragmentation-
#          rate pipeline; 'accepted' alone is kept as the purely statistical
#          criterion for reference.
#
# Outputs are written to a TWIN folder tree (Plume_events_RobustQC instead
# of Plume_events) so both versions can be compared side by side. File
# naming inside that tree is kept identical to your existing convention
# (WMO_{wmo}_{plume}_mean_peak_timings.csv, _size_class_peak_timings.csv,
# _sv.csv, {plume_id}_uvp_ts_with_peaks.png) so nothing looks unfamiliar --
# only the parent folder name changes.
#
# Finally, the script compares its retained-plume list against your existing
# manually-curated Plumes_to_keep folder (same plume_id extraction logic as
# Frag_functions.extract_good_plumes: PNG filename up to '_uvp'), and writes
# a side-by-side comparison CSV so you can see exactly which plumes changed
# status between the old manual method and the new scripted one.
# =============================================================================

import pandas as pd
import numpy as np
import glob
import os
import warnings
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.dates as mdates
import matplotlib.lines as mlines
from matplotlib import ticker as mticker
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.metrics import r2_score
from pandas.errors import SettingWithCopyWarning

warnings.simplefilter("ignore", SettingWithCopyWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=OptimizeWarning)

# =============================================================================
# 0. Configuration
#
# STEP 1 of the pipeline. Run this script first.
#
# This is now the single, adopted version of the peak-timing / bulk-sinking-
# speed step (formerly "Plumes_peak_timing_RobustQC.py", tested and confirmed
# against Backward_sinking_sensitivity_RobustQC.py - see module docstring
# above). It replaces the older Plumes_peak_timing.py outright.
#
# All paths below are derived from a single PROJECT_ROOT so this script,
# Initialization_rates.py, Fragmentation_rates.py, and
# Compute_rate_uncertainties.py all read/write a consistent folder tree
# without any "_RobustQC" twin-tree bookkeeping - point PROJECT_ROOT at your
# new clean directory and every path below follows automatically.
# =============================================================================

# Root of your clean working directory (set this once).
PROJECT_ROOT = ROOT  # repository root (see config.py)

# --- Inputs (must already exist - see the "inputs you need" checklist) ---
FOLDER_PATH = f"{PLUME_EVENTS}/Data"
UVP_DATA_TEMPLATE = f"{FLOAT}/uvp_data/uvp_data_WMO_{{wmo}}_clean.csv"
# Optional: an existing manually-curated Plumes_to_keep folder to compare
# against (e.g. carried over from a previous analysis). If it doesn't exist,
# the comparison step at the end of this script is skipped automatically -
# harmless for a brand-new clean run.
# GOOD_PLUMES_FOLDER_ORIGINAL = f"{PROJECT_ROOT}/Plume_events/Plumes_to_keep_manual_reference"

# --- Outputs (created by this script; consumed by the next pipeline steps) ---
# DATA_NEW = f"{PROJECT_ROOT}/Plume_events_RobustQC/Data"
PEAKTIMINGS_NEW = f"{FOLDER_PATH}/peak_timings"

# Diagnostic figures are sorted directly into these two folders based on the
# 'retained_for_frag_rates' flag. Naming/location matches the convention
# Frag_functions.extract_good_plumes() expects (WMO_*_uvp*.png), so
# Initialization_rates.py / Fragmentation_rates.py point straight at
# KEEP_FIGS_DIR with no extra renaming step.
KEEP_FIGS_DIR = f"{OUT}/plume_detection/Plumes_to_keep"   # QC figures; the retained list is data/plume_events/Plumes_to_keep.txt
DELETE_FIGS_DIR = f"{OUT}/plume_detection/Plumes_to_delete"
os.makedirs(PEAKTIMINGS_NEW, exist_ok=True)
os.makedirs(KEEP_FIGS_DIR, exist_ok=True)
os.makedirs(DELETE_FIGS_DIR, exist_ok=True)
 
DIST_THRESHOLD = 100          # distance_from_bottom filter, same as original
DEPTH_BIN_WIDTH = 50          # same as original
 
# --- QC parameters (all explicit, all reported in the output) ---
MIN_SIZE_CLASSES_PER_LAYER = 4   # out of 11; layers with less support are dropped
WEIGHT_CAP_PERCENTILE = 90       # winsorise WLS weights above this percentile
MIN_R2_PLUME = 0.2               # plume-level acceptance gate (matches peak-fit threshold)
MIN_LAYERS_PLUME = 5             # plume-level acceptance gate
 
# --- Figure style, matched to panel (a) of Bulk_SV_bbl_bbs_figure.py's
#     plot_tot_part_abun_weighted() ---
FIG_SIZE = 20    # label/tick/legend font size
FIG_PAD = 8      # tick label padding
FIG_L = 8        # tick length
FIG_W = 2        # tick + spine linewidth
 
SIZE_CLASSES = [
    ('NP_Size_203', '203–256 µm'), ('NP_Size_256', '256–323 µm'),
    ('NP_Size_323', '323–406 µm'), ('NP_Size_406', '406–512 µm'),
    ('NP_Size_512', '512–645 µm'), ('NP_Size_645', '645–813 µm'),
    ('NP_Size_813', '813–1020 µm'), ('NP_Size_1020', '1020–1290 µm'),
    ('NP_Size_1290', '1290–1630 µm'), ('NP_Size_1630', '1630–2050 µm'),
    ('NP_Size_2050', '2050–2580 µm'),
]
# (11 classes total -- matches Plumes_peak_timing.py exactly, incl. NP_Size_2050,
#  which was missing from the earlier sensitivity-test script.)
 
 
# =============================================================================
# 1. Helper functions
# =============================================================================
 
def gaussian(x, a, x0, sigma):
    return a * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2))
 
 
def mean_depth_from_layer(layer_label):
    try:
        start, end = [int(s.replace(' m', '')) for s in layer_label.split('–')]
        return (start + end) / 2
    except Exception:
        return np.nan
 
 
def extract_peak_timing_robust(df, depth_bin_width=DEPTH_BIN_WIDTH, plume_id=None):
    """Same peak-detection logic as the original extract_peak_timing()
    (5-point moving average + Gaussian-fit fallback). The backward-jump
    exclusion step (originally a fixed -7 day rule, then a MAD-based
    threshold) has been removed: a dedicated sensitivity test
    (Backward_sinking_sensitivity_RobustQC.py) showed it changed SV_wls by a
    mean of 2.9% (median 1.5%, max 9.5%) across all 17 retained plumes, with
    zero plumes changing retained/rejected status -- i.e. it was no longer
    doing meaningful work once the minimum-size-class-support filter and
    capped-weight WLS were in place. Every layer's raw 5-point-max peak
    timing is now used directly.
 
    Still applies: a minimum-size-class-support filter, so a depth layer
    only enters the regression if enough size classes contributed a valid
    peak there.
 
    Returns (peak_timings_df, timing_stats) exactly like the original, plus
    an extra 'n_size_classes' column in timing_stats.
    """
    max_depth = df['Pressure [dbar]'].max()
    bin_edges = list(range(0, int(np.ceil(max_depth / depth_bin_width)) * depth_bin_width + depth_bin_width, depth_bin_width))
    labels = [f"{bin_edges[i]}–{bin_edges[i+1]} m" for i in range(len(bin_edges) - 1)]
    df['Depth_layer'] = pd.cut(df['Pressure [dbar]'], bins=bin_edges, labels=labels, include_lowest=True, right=True).astype(str)
    df['date'] = pd.to_datetime(df['date'])
 
    peak_info_list = []
    base_columns = ['WMO', 'plume_id', 'plume_start', 'plume_end', 'date', 'Profile', 'Pressure [dbar]', 'Depth_layer']
    plume_id = plume_id or df['plume_id'].iloc[0]
 
    for col_name, label in SIZE_CLASSES:
        size_class_df = df[base_columns + [col_name]].copy()
        depth_binned_df = size_class_df.groupby(
            ['WMO', 'Profile', 'date', 'Depth_layer'], as_index=False
        ).agg({col_name: 'mean'})
        depth_binned_df['mean_depth'] = depth_binned_df['Depth_layer'].apply(mean_depth_from_layer).astype(int)
        depth_binned_df = depth_binned_df.sort_values(['mean_depth', 'date'])
        depth_layers = depth_binned_df['Depth_layer'].unique()
 
        for layer in depth_layers:
            data = depth_binned_df[depth_binned_df['Depth_layer'] == layer].copy()
            y_data = data[col_name].values
            x_dates = data['date']
            x_data = mdates.date2num(x_dates)
            y_smooth = gaussian_filter1d(np.nan_to_num(y_data, nan=np.nanmean(y_data)), sigma=1)
 
            peak_time_max = None
            if len(y_smooth) >= 5:
                window_avgs = np.convolve(y_smooth, np.ones(5) / 5, mode='valid')
                max_window_start = np.argmax(window_avgs)
                peak_time_max = x_dates.iloc[max_window_start + 2]
 
            peak_time_fit = None
            best_fit, best_r2 = None, -np.inf
            window_size, min_points = 6, 3
            for i in range(len(x_data) - window_size + 1):
                x_win, y_win = x_data[i:i + window_size], y_data[i:i + window_size]
                if np.count_nonzero(~np.isnan(y_win)) < min_points:
                    continue
                try:
                    guess = [np.max(y_win), np.mean(x_win), 2]
                    popt, _ = curve_fit(gaussian, x_win, y_win, p0=guess, maxfev=1000)
                    y_fit_win = gaussian(x_win, *popt)
                    r2 = r2_score(y_win, y_fit_win)
                    if r2 > best_r2 and popt[0] > 0 and 2 < popt[2] < 20:
                        best_r2, best_fit = r2, popt
                except RuntimeError:
                    continue
            if best_fit is not None and best_r2 > 0.4:
                x0_fit = best_fit[1]
                peak_time_fit = mdates.num2date(x0_fit).replace(tzinfo=None)
                if peak_time_fit > x_dates.max():
                    peak_time_fit = x_dates.max()
 
            if peak_time_max or peak_time_fit:
                peak_info_list.append({
                    'WMO': data['WMO'].iloc[0], 'Depth_layer': layer, 'size_class': label,
                    'peak_timing_max': peak_time_max, 'peak_timing_fit': peak_time_fit,
                })
 
    peak_timings_df = pd.DataFrame(peak_info_list)
    if peak_timings_df.empty:
        return peak_timings_df, pd.DataFrame()
 
    peak_timings_df['mean_depth'] = peak_timings_df['Depth_layer'].apply(mean_depth_from_layer).astype(int)
    peak_timings_df['peak_timing_max'] = pd.to_datetime(peak_timings_df['peak_timing_max'])
    peak_timings_df['peak_timing_fit'] = pd.to_datetime(peak_timings_df['peak_timing_fit'])
 
    # Backward-jump exclusion removed (see docstring) -- use the raw
    # 5-point-max peak timing for every layer directly.
    peak_timings_df['peak_timing_final'] = pd.to_datetime(peak_timings_df['peak_timing_max']).dt.floor('s')
 
    # --- Minimum size-class support per layer ---
    support_counts = (
        peak_timings_df.groupby(['WMO', 'Depth_layer'])['size_class']
        .nunique()
        .reset_index(name='n_size_classes')
    )
    sufficient_layers = support_counts[support_counts['n_size_classes'] >= MIN_SIZE_CLASSES_PER_LAYER][['WMO', 'Depth_layer']]
    peak_timings_df = peak_timings_df.merge(sufficient_layers, on=['WMO', 'Depth_layer'], how='inner')
 
    timing_stats = (
        peak_timings_df
        .groupby(['WMO', 'Depth_layer'])
        .agg(
            peak_timing_mean=('peak_timing_final', 'mean'),
            peak_timing_std=('peak_timing_final', 'std'),
            n_size_classes=('size_class', 'nunique'),
        )
        .reset_index()
    )
    timing_stats['peak_timing_mean'] = timing_stats['peak_timing_mean'].dt.floor('s')
    timing_stats['peak_timing_std'] = timing_stats['peak_timing_std'].dt.round('1s')
    timing_stats['mean_depth'] = timing_stats['Depth_layer'].apply(mean_depth_from_layer).astype(int)
    timing_stats = timing_stats.sort_values('mean_depth')
 
    return peak_timings_df, timing_stats
 
 
def robust_weighted_sinking_speed(timing_stats, weight_cap_percentile=WEIGHT_CAP_PERCENTILE):
    """WLS regression of depth vs. mean peak arrival time, same math as
    plot_tot_part_abun_weighted() in the original script, with weight
    winsorising (capped at the given percentile) so a single low-support /
    low-variance layer can't dominate the fit.
 
    NOTE: a parallel Theil-Sen regression was previously computed alongside
    WLS as a one-time robustness check. It confirmed no retained plume had a
    sign disagreement between the two methods and no Theil-Sen confidence
    interval crossed zero, so it has been removed from the routine pipeline
    for simplicity -- that check is archived, not repeated on every run.
    """
    peak_data = timing_stats.dropna(subset=['peak_timing_mean', 'peak_timing_std']).copy()
    # NOTE (pipeline compatibility fix): slope_wls/intercept_wls are needed by
    # Initialization_rates.py (to reconstruct the predicted peak-arrival time
    # at every depth bin across the full mesopelagic range, not just at the
    # depth layers used for this regression) - the original version of this
    # function computed them internally but never returned them, silently
    # breaking that downstream step. Included in `out` from the start so
    # every return path (including the early-exit ones below) carries them.
    out = dict(SV_wls=np.nan, SE_wls=np.nan, R2_wls=np.nan, n_layers=len(peak_data),
               Slope_sv=np.nan, Intercept_sv=np.nan)
    if len(peak_data) < 2:
        return out
 
    peak_data['peak_timing_std_td'] = pd.to_timedelta(peak_data['peak_timing_std'])
    x_all = mdates.date2num(peak_data['peak_timing_mean'])
    y_all = -peak_data['mean_depth'].values
    std_days_all = peak_data['peak_timing_std_td'].dt.total_seconds().values / 86400
 
    valid_mask = std_days_all > 1e-6
    x, y, std_days = x_all[valid_mask], y_all[valid_mask], std_days_all[valid_mask]
    n_points = len(x)
    out['n_layers'] = n_points
    if n_points < 2:
        return out
 
    weights = 1.0 / (std_days ** 2)
 
    # --- winsorise weights: no single layer beyond the given percentile ---
    cap = np.percentile(weights, weight_cap_percentile)
    weights_capped = np.minimum(weights, cap)
 
    p, cov = np.polyfit(x, y, 1, w=weights_capped, cov=True)
    slope_wls, intercept_wls = p
    sv_wls = -slope_wls
    se_wls = np.sqrt(cov[0][0]) if cov is not None else np.nan
 
    y_mean_w = np.sum(weights_capped * y) / np.sum(weights_capped)
    ss_tot = np.sum(weights_capped * (y - y_mean_w) ** 2)
    ss_res = np.sum(weights_capped * (y - np.polyval(p, x)) ** 2)
    r2_wls = 1 - ss_res / ss_tot if ss_tot > 1e-6 else np.nan
 
    # Raw (un-negated) slope/intercept, matching the exact convention saved
    # by the original Plumes_peak_timing.py (Slope_sv=slope_wls,
    # Intercept_sv=intercept_wls, both un-negated; only SV_m_d = -slope_wls
    # is negated). Initialization_rates.py negates both again when it reads
    # them back, so this must stay consistent with that original convention.
    out.update(SV_wls=sv_wls, SE_wls=se_wls, R2_wls=r2_wls,
               Slope_sv=slope_wls, Intercept_sv=intercept_wls)
 
    return out
 
 
def plot_diagnostic(uvp_data, df_plume, peak_timing_df, plume_id, reg, retained):
    """Diagnostic figure -- per-size-class scatter + overlaid mean peak
    timing + capped-weight WLS regression line -- styled to match panel (a)
    of plot_tot_part_abun_weighted() in Bulk_SV_bbl_bbs_figure.py (label/
    tick sizes, explicit depth ticks, '%Y-%m' date axis, shared single
    colourbar, custom legend). Saved directly into KEEP_FIGS_DIR or
    DELETE_FIGS_DIR depending on `retained` (computed by the caller from the
    same reg dict, so the figure and the acceptance decision can never
    disagree)."""
 
    start_date = pd.to_datetime(df_plume['plume_start'].iloc[0]) - pd.Timedelta(days=30)
    end_date = pd.to_datetime(df_plume['plume_end'].iloc[0]) + pd.Timedelta(days=5 * 30)
    uvp_data = uvp_data.copy()
    uvp_data['date'] = pd.to_datetime(uvp_data['date'])
    peak_timing_df = peak_timing_df.copy()
    peak_timing_df['peak_timing_mean'] = pd.to_datetime(peak_timing_df['peak_timing_mean'])
    uvp_data_plume = uvp_data[(uvp_data['date'] >= start_date) & (uvp_data['date'] <= end_date)]
 
    plot_size_classes = [sc for sc in SIZE_CLASSES if sc[0] != 'NP_Size_2050']  # 10 panels, matches original layout
 
    fig, axes = plt.subplots(5, 2, figsize=(10, 25), sharex=True, sharey=True)
    axes = axes.flatten()
 
    peak_data_for_plot = peak_timing_df.dropna(subset=['peak_timing_mean', 'peak_timing_std']).copy()
    peak_data_for_plot['peak_timing_std_td'] = pd.to_timedelta(peak_data_for_plot['peak_timing_std'])
 
    depth_ticks = np.arange(-1000, 1, 200)
    sc_plot = None
    vmin = vmax = np.nan
 
    for i, (ax, (col, title)) in enumerate(zip(axes, plot_size_classes)):
        if col not in uvp_data_plume.columns:
            ax.set_title(title, fontsize=FIG_SIZE)
            continue
        vmin = uvp_data_plume[col].replace(0, np.nan).min()
        vmax = uvp_data_plume[col].max()
        sc_plot = ax.scatter(
            uvp_data_plume['date'], uvp_data_plume['Pressure [dbar]'] * -1,
            c=uvp_data_plume[col], cmap='viridis', s=50,
            norm=LogNorm(vmin=vmin, vmax=vmax) if pd.notna(vmin) and vmin > 0 else None,
        )
        for _, row in peak_data_for_plot.iterrows():
            ax.errorbar(
                x=row['peak_timing_mean'], y=-row['mean_depth'], xerr=row['peak_timing_std_td'],
                fmt='o', markersize=10, alpha=0.7, mfc='none', mec='red', ecolor='red',
                elinewidth=1.5, capsize=0,
            )
 
        if pd.notna(reg['SV_wls']):
            y_calc = np.linspace(-1050, 50, 200)
            x0 = mdates.date2num(peak_data_for_plot['peak_timing_mean'].iloc[0])
            slope = -reg['SV_wls']
            intercept = -peak_data_for_plot['mean_depth'].iloc[0] - slope * x0
            x_fit = (y_calc - intercept) / slope
            ax.plot(mdates.num2date(x_fit), y_calc, color='red', linewidth=3, alpha=0.7)
 
        ax.set_ylim(-1000, 0)
        ax.set_title(title, fontsize=FIG_SIZE)
 
        # --- Y-axis: explicit depth ticks, left column only shows labels ---
        if i % 2 == 0:
            ax.set_ylabel('Depth (m)', fontsize=FIG_SIZE)
            ax.set_yticks(depth_ticks)
            ax.tick_params(axis='y', labelleft=True, labelsize=FIG_SIZE,
                            pad=FIG_PAD, length=FIG_L, width=FIG_W)
            ax.set_yticklabels([abs(int(v)) for v in depth_ticks])
        else:
            ax.set_yticks(depth_ticks)
            ax.tick_params(axis='y', labelleft=False, pad=FIG_PAD, length=FIG_L, width=FIG_W)
            ax.set_ylabel('')
 
        # --- X-axis: '%Y-%m' date format, labels only on the bottom row ---
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.tick_params(axis='x', labelsize=FIG_SIZE, pad=FIG_PAD, length=FIG_L, width=FIG_W)
        if i >= 8:
            ax.tick_params(axis='x', labelbottom=True)
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            ax.set_xlabel('')
        else:
            ax.tick_params(axis='x', labelbottom=False)
            ax.set_xticklabels([])
            ax.set_xlabel('')
 
        for spine in ax.spines.values():
            spine.set_linewidth(FIG_W)
 
    # --- Legend (top-left panel) ---
    peak_timing_handle = mlines.Line2D(
        [], [], color='red', marker='o', alpha=0.7, markersize=10,
        markeredgewidth=3, markeredgecolor='red', markerfacecolor='none',
        linestyle='-', label='Peak timing (± SD)')
    sv_handle = mlines.Line2D(
        [], [], color='red', linestyle='-', linewidth=3,
        alpha=0.7, label='WLS Regression (SV)')
    glob_legend = axes[0].legend(
        handles=[peak_timing_handle, sv_handle], fontsize=FIG_SIZE, labelspacing=1.25,
        borderpad=0.75, frameon=True, loc='upper right', ncol=1,
        edgecolor='black', handletextpad=1, handlelength=1.5,
        fancybox=True, shadow=False, framealpha=1)
    for text in glob_legend.get_texts():
        text.set_ha('left')
        text.set_multialignment('left')
 
    fig.suptitle(
        f"{plume_id}  |  WLS SV = {reg['SV_wls']:.2f} m/d  (R2 = {reg['R2_wls']:.2f}, "
        f"n_layers = {reg['n_layers']})  |  RETAINED = {retained}",
        fontsize=16, y=1.01,
    )
 
    # --- Shared single colourbar, anchored to the right of the panel grid ---
    fig.canvas.draw()
    top_pos = axes[0].get_position()
    bottom_pos = axes[-2].get_position()
    left, width = 0.925, 0.02
    bottom, height = bottom_pos.y0, top_pos.y1 - bottom_pos.y0
 
    if sc_plot is not None:
        cbar_ax = fig.add_axes([left, bottom, width, height])
        cbar = fig.colorbar(sc_plot, cax=cbar_ax)
        cbar.ax.set_title(r'$\# \cdot \text{L}^{-1}$', fontsize=FIG_SIZE, loc='left', pad=8)
        if pd.notna(vmin) and pd.notna(vmax):
            current_ticks = cbar.get_ticks()
            ticks_inside = [t for t in current_ticks if vmin < t < vmax]
            cbar.set_ticks([vmin] + ticks_inside + [vmax])
        cbar.ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
        cbar.ax.tick_params(labelsize=FIG_SIZE, axis='both', pad=FIG_PAD, length=FIG_L, width=FIG_W)
        cbar.minorticks_on()
        cbar.ax.yaxis.set_minor_formatter(mticker.LogFormatter(minor_thresholds=(2, 0.4)))
        cbar.ax.tick_params(which='minor', labelsize=FIG_SIZE * 0.75,
                             axis='y', pad=FIG_PAD, length=FIG_L * 0.6, width=FIG_W)
        cbar_ax.yaxis.set_ticks_position('right')
        cbar_ax.yaxis.set_label_position('right')
        for spine in cbar.ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(FIG_W)
            spine.set_edgecolor('black')
 
    fig.autofmt_xdate()
 
    save_dir = KEEP_FIGS_DIR if retained else DELETE_FIGS_DIR
    filename = os.path.join(save_dir, f'{plume_id}_uvp_ts_with_peaks.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
 
 
# =============================================================================
# 2. Load data (identical filtering to the original script)
# =============================================================================
csv_files = [f for f in glob.glob(os.path.join(FOLDER_PATH, "*.csv")) if 'plume' in os.path.basename(f).lower()]
df_all = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)
df_all = df_all.rename(columns={'Pressure_dbar': 'Pressure [dbar]'})
df_all = df_all[df_all['Pressure [dbar]'] <= 1000]
df_all = df_all[df_all['distance_from_bottom'] > DIST_THRESHOLD]
df_all['WMO'] = pd.to_numeric(df_all['WMO'], errors='coerce').astype('Int64').astype(str)
print("Resulting dataframe shape:", df_all.shape)
 
floats = list(df_all['WMO'].unique())
total_floats = len(floats)
 
summary_rows = []
 
# =============================================================================
# 3. Main loop -- one pass per plume, writing to the twin folder tree
# =============================================================================
for float_idx, wmo in enumerate(floats):
    current_float_num = float_idx + 1
    print(f'\n--- Processing float {current_float_num}/{total_floats}: WMO {wmo} ---')
    df_float = df_all[df_all['WMO'] == wmo]
    plume_events = df_float['plume_id'].unique()
    total_plumes = len(plume_events)
 
    for plume_idx, plume in enumerate(plume_events):
        current_plume_num = plume_idx + 1
        print(f'  -> Plume {current_plume_num}/{total_plumes}: ID {plume}')
 
        df_plume = df_float[df_float['plume_id'] == plume].copy()
        df_plume['plume_start'] = df_plume['date'].iloc[0]
        df_plume['plume_end'] = df_plume['date'].iloc[-1]
        plume_id = f'WMO_{wmo}_{plume}'
        df_plume['plume_id'] = plume_id
        n_profiles = df_plume['date'].nunique()
 
        print('     Detecting peak timings (robust QC)...')
        df_peak, df_peak_mean = extract_peak_timing_robust(
            df_plume, depth_bin_width=DEPTH_BIN_WIDTH, plume_id=plume_id
        )
        if df_peak.empty or df_peak_mean.empty:
            print('     [WARNING] No usable peak timings after QC, skipping plume.')
            summary_rows.append({
                'plume_event': plume_id, 'WMO': wmo, 'plume_id': plume, 'n_profiles': n_profiles,
                'SV_wls': np.nan, 'SE_wls': np.nan, 'R2_wls': np.nan, 'n_layers': 0,
                'mean_n_size_classes': np.nan, 'accepted': False, 'wbbl_positive': False,
                'retained_for_frag_rates': False, 'reject_reason': 'no_usable_layers',
            })
            continue
 
        df_peak['plume_id'] = plume_id
        df_peak_mean['plume_id'] = plume_id
 
        df_peak_mean.to_csv(f'{PEAKTIMINGS_NEW}/WMO_{wmo}_{plume}_mean_peak_timings.csv', index=False)
        df_peak.to_csv(f'{PEAKTIMINGS_NEW}/WMO_{wmo}_{plume}_size_class_peak_timings.csv', index=False)
 
        try:
            uvp_data = pd.read_csv(UVP_DATA_TEMPLATE.format(wmo=wmo))
        except FileNotFoundError:
            print(f'     [WARNING] UVP data file not found for WMO {wmo}, skipping diagnostic figure.')
            uvp_data = None
 
        print('     Computing robust bulk sinking speed (WLS, capped weights)...')
        reg = robust_weighted_sinking_speed(df_peak_mean)
 
        # --- Statistical acceptance gate (fit quality only) ---
        accepted = (
            pd.notna(reg['R2_wls']) and reg['R2_wls'] >= MIN_R2_PLUME
            and reg['n_layers'] >= MIN_LAYERS_PLUME
        )
 
        # --- Physical validity gate (independent of fit quality) ---
        # The Lagrangian mass-balance framework downstream (Initialization_rates.py,
        # dbbl_dt = dbbl_dz * w_s) assumes wbbl is a downward advection speed.
        # A negative SV_wls violates that assumption regardless of how well the
        # regression fits, so it is tracked and reported separately from 'accepted'.
        wbbl_positive = pd.notna(reg['SV_wls']) and reg['SV_wls'] > 0
 
        # --- Combined flag: what should actually gate entry into Fragmentation_rates.py ---
        retained_for_frag_rates = accepted and wbbl_positive
 
        if not accepted:
            reject_reason = (
                'low_R2' if pd.notna(reg['R2_wls']) and reg['R2_wls'] < MIN_R2_PLUME
                else ('too_few_layers' if reg['n_layers'] < MIN_LAYERS_PLUME else 'no_valid_regression')
            )
        elif not wbbl_positive:
            # Statistically well-constrained but physically outside the model's
            # domain of validity (e.g. WMO_1902637_plume_3-type case) -- a
            # distinct category from a bad fit, worth discussing separately.
            reject_reason = 'negative_wbbl_well_constrained'
        else:
            reject_reason = ''
 
        # Figure is generated AFTER the retained/rejected decision is made, so
        # it always lands in the matching folder (Plumes_to_keep / Plumes_to_delete).
        if uvp_data is not None:
            plot_diagnostic(uvp_data, df_plume, df_peak_mean, plume_id, reg, retained_for_frag_rates)
 
        sv_row = {
            'plume_id': plume_id, 'SV_m_d': reg['SV_wls'], 'R2_sv': reg['R2_wls'],
            'Std_sv': reg['SE_wls'],
            # Slope_sv/Intercept_sv (un-negated, matching the original
            # Plumes_peak_timing.py convention) are required by
            # Initialization_rates.py to reconstruct the predicted
            # peak-arrival time at every depth bin - previously dropped by
            # this function (see fix in robust_weighted_sinking_speed above).
            'Slope_sv': reg['Slope_sv'], 'Intercept_sv': reg['Intercept_sv'],
            'n_layers': reg['n_layers'], 'accepted': accepted, 'wbbl_positive': wbbl_positive,
            'retained_for_frag_rates': retained_for_frag_rates, 'reject_reason': reject_reason,
        }
        pd.DataFrame([sv_row]).to_csv(f'{PEAKTIMINGS_NEW}/WMO_{wmo}_{plume}_sv.csv', index=False)
 
        summary_rows.append({
            'plume_event': plume_id, 'WMO': wmo, 'plume_id': plume, 'n_profiles': n_profiles,
            'SV_wls': reg['SV_wls'], 'SE_wls': reg['SE_wls'], 'R2_wls': reg['R2_wls'],
            'n_layers': reg['n_layers'],
            'mean_n_size_classes': df_peak_mean['n_size_classes'].mean() if 'n_size_classes' in df_peak_mean else np.nan,
            'accepted': accepted, 'wbbl_positive': wbbl_positive,
            'retained_for_frag_rates': retained_for_frag_rates, 'reject_reason': reject_reason,
        })
 
# =============================================================================
# 4. Aggregate summary -- the single file to compare against your existing results
# =============================================================================
summary_df = pd.DataFrame(summary_rows)
summary_path = f'{FOLDER_PATH}/All_Plumes_SV_summary_RobustQC.csv'
summary_df.to_csv(summary_path, index=False)

sv_pca_df = summary_df.loc[
    summary_df['retained_for_frag_rates'], ['WMO', 'plume_id', 'SV_wls']
        ].rename(columns={'SV_wls': 'SV_m_d'}).reset_index(drop=True)
sv_pca_path = f'{FOLDER_PATH}/plume_bulk_sv_for_PCA.csv'
sv_pca_df.to_csv(sv_pca_path, index=False)
print(f"Bulk sinking-speed PCA export saved to: {sv_pca_path}")

n_total = len(summary_df)
n_accepted = int(summary_df['accepted'].sum())
n_wbbl_positive = int(summary_df['wbbl_positive'].sum())
n_retained = int(summary_df['retained_for_frag_rates'].sum())
print("\n" + "=" * 70)
print("ROBUST-QC PIPELINE COMPLETE")
print("=" * 70)
print(f"Plumes processed:                 {n_total}")
print(f"Plumes statistically accepted:    {n_accepted}  (R2_wls >= {MIN_R2_PLUME} and n_layers >= {MIN_LAYERS_PLUME})")
print(f"Plumes with wbbl > 0:             {n_wbbl_positive}")
print(f"Plumes RETAINED for frag. rates:  {n_retained}  (accepted AND wbbl > 0)")
print(f"\nAll results written to: {PROJECT_ROOT}")
print(f"Aggregate summary:       {summary_path}")
print(f"Diagnostic figures (kept):    {KEEP_FIGS_DIR}")
print(f"Diagnostic figures (deleted): {DELETE_FIGS_DIR}")

# =============================================================================
# 5. Compare retained plumes against the existing manually-curated
#    Plumes_to_keep folder, using the exact same plume_id extraction logic
#    as Frag_functions.extract_good_plumes() (PNG filename up to '_uvp').
# =============================================================================

'''

print("COMPARISON AGAINST EXISTING Plumes_to_keep FOLDER")
print("=" * 70)

if os.path.isdir(GOOD_PLUMES_FOLDER_ORIGINAL):
    all_items = os.listdir(GOOD_PLUMES_FOLDER_ORIGINAL)
    png_files = [item for item in all_items if item.endswith('.png') and item.startswith('WMO_')]
    original_kept_plumes = sorted({fn.split('_uvp')[0] for fn in png_files})

    new_retained_plumes = set(
        summary_df.loc[summary_df['retained_for_frag_rates'], 'plume_event']
    )
    new_accepted_plumes = set(  # statistical-only, for reference
        summary_df.loc[summary_df['accepted'], 'plume_event']
    )
    all_plume_ids = set(summary_df['plume_event'])
    original_kept_set = set(original_kept_plumes)

    comparison_rows = []
    for pid in sorted(all_plume_ids | original_kept_set):
        comparison_rows.append({
            'plume_id': pid,
            'kept_original_manual': pid in original_kept_set,
            'accepted_statistical_new': pid in new_accepted_plumes,
            'retained_new_robustQC': pid in new_retained_plumes,
            'status_change': (
                'same_kept' if (pid in original_kept_set and pid in new_retained_plumes) else
                'same_dropped' if (pid not in original_kept_set and pid not in new_retained_plumes) else
                'newly_dropped' if (pid in original_kept_set and pid not in new_retained_plumes) else
                'newly_kept'
            ),
        })
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = f'{DATA_NEW}/Plume_selection_comparison_vs_original.csv'
    comparison_df.to_csv(comparison_path, index=False)

    n_same_kept = (comparison_df['status_change'] == 'same_kept').sum()
    n_same_dropped = (comparison_df['status_change'] == 'same_dropped').sum()
    n_newly_dropped = (comparison_df['status_change'] == 'newly_dropped').sum()
    n_newly_kept = (comparison_df['status_change'] == 'newly_kept').sum()

    print(f"Original manually-kept plumes:         {len(original_kept_set)}")
    print(f"New robust-QC retained plumes:          {len(new_retained_plumes)}")
    print(f"  Kept by both methods:                 {n_same_kept}")
    print(f"  Dropped by both methods:               {n_same_dropped}")
    print(f"  Kept originally, dropped now:          {n_newly_dropped}  <- check these")
    print(f"  Dropped originally, kept now:           {n_newly_kept}  <- check these")
    print(f"\nFull comparison written to: {comparison_path}")
    if n_newly_dropped or n_newly_kept:
        print("\nPlumes that changed status:")
        print(comparison_df[comparison_df['status_change'].isin(['newly_dropped', 'newly_kept'])]
              [['plume_id', 'status_change']].to_string(index=False))
else:
    print(f"[WARNING] Could not find {GOOD_PLUMES_FOLDER_ORIGINAL} -- skipping comparison.")
    print("Update GOOD_PLUMES_FOLDER_ORIGINAL at the top of the script if the path differs.")
'''