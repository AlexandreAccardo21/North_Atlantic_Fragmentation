# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# Libraries
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math
from scipy.signal import find_peaks
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib import ticker as mticker
import matplotlib.patches as patches
from mpl_toolkits.basemap import Basemap

from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter, LogLocator, ScalarFormatter
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.interpolate import griddata
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.legend_handler import HandlerTuple
import matplotlib.lines as mlines
# (unused import removed: from argopy import DataFetcher)
import os
import glob
from matplotlib.colors import LogNorm

# Useful functions


def plot_chla_ts(ax, chla_df, bloom_periods, label_size, pad,
                 l, w, remove_xtick_labels=False):
    ax.tick_params(axis='y', labelsize=label_size, pad=pad, length=l, width=w)
    ax.tick_params(axis='x', labelsize=label_size, pad=pad, length=l, width=w)

    if remove_xtick_labels:
        ax.set_xticklabels([])

    ax.set_ylabel('Integrated Chlorophyll-a ($mg$.$m^{-2}$)', fontsize=label_size)
    ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)

    ax.scatter(
        chla_df['date'],
        chla_df['int_chl'],
        c = 'black',
        s=40,
        alpha = 0.5,
        label='Raw'
                )

    ax.plot(
        chla_df['date'],
        chla_df['int_chl_smoothed'],
        color='black',
        linewidth=2,
        label='Smoothed'
                )

    # --- Add bloom periods ---
    for i, row in enumerate(bloom_periods.itertuples()):
        start = row.bloom_start
        end = row.bloom_end

        # Vertical lines
        ax.axvline(start, color='green', linestyle='--', alpha=0.7)
        ax.axvline(end, color='green', linestyle='--', alpha=0.7)

        # Shaded bloom area (label only once)
        ax.axvspan(
            start,
            end,
            color='green',
            alpha=0.2
        )

    # Display WMO
    ax.text(
        0.03, 0.94, 'WMO 6990636',
        color='black', fontsize=23,
        ha='left', va='center',
        fontfamily='serif', fontstyle='italic',
        transform=ax.transAxes)

    # Legend
    smooth = mlines.Line2D([], [], color='black', alpha=1, linestyle='-',
                           linewidth=3, label='Smoothed')

    raw = mlines.Line2D([], [], color='black', alpha=0.5, marker='o',
                        markersize=30, markeredgewidth=2,
                        markeredgecolor='black', linestyle='',
                        linewidth=1, label='Raw')

    bloom = mlines.Line2D([], [], color='green',
                          alpha=0.2, marker='s',
                          markersize=30, markeredgewidth=2,
                          markeredgecolor='green', linestyle='',
                          linewidth=1, label='Blooms')

    legend = ax.legend(handles=[raw, smooth, bloom], labelspacing=1, fontsize=15,
                       markerscale=0.5, handletextpad=1, borderpad=1,
                       edgecolor='black', frameon=True, framealpha=1,
                       fancybox=True, shadow=True, loc='upper right')

    for spine in ax.spines.values():
        spine.set_linewidth(2)


def create_chla_map(ax, min_lon, min_lat, max_lon, max_lat, float_df,
                    global_bloom_metrics):

    m = Basemap(llcrnrlon=min_lon + 15, llcrnrlat=min_lat - 10,
                urcrnrlon=max_lon + 10, urcrnrlat=max_lat, resolution='i',
                projection='lcc', lon_0=0, lat_0=30)

    # --- Add Background Map Text ---

    zone_size = 20
    box_dict = dict(facecolor='white', edgecolor='none', pad=3)

    # Atlantic Ocean (43°N, 38°W)
    x_atl, y_atl = m(-38, 43)
    ax.text(x_atl, y_atl, "Atlantic\nOcean", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

    # Norwegian Sea (65°N, 5°W)
    x_nor, y_nor = m(-4, 65)
    ax.text(x_nor, y_nor, "Norwegian\nSea", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

    # Labrador Sea (59°N, 58°W)
    x_lab, y_lab = m(-55, 59)
    ax.text(x_lab, y_lab, "Labrador\nSea", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

    # List with floats WMO
    floats = floats_df['WMO'].unique()
    n_floats = len(floats)

    # Loop over each float (mapping trajectories)
    for wmo in floats:

        # Select the current float
        float_df = floats_df[floats_df['WMO'] == wmo]

        # Float trajectory
        sorted_float_pos = float_df.sort_values(by='date')
        trajectory_lons = sorted_float_pos['Longitude'].values
        trajectory_lats = sorted_float_pos['Latitude'].values
        x_traj, y_traj = m(trajectory_lons, trajectory_lats)

        # Plot the trajectory line with lower zorder to ensure it is in the background
        if wmo == '6990636':
            m.plot(x_traj, y_traj, color='black', label = wmo, linestyle='-', linewidth=3, zorder=3, alpha = 1)
        else:
            m.plot(x_traj, y_traj, color='grey', label = wmo, linestyle='-', linewidth=3, zorder=3, alpha = 0.5)

    # Normalize for color mapping
    cmap = plt.cm.YlGn
    vmin = global_bloom_metrics['int_chla_norm_per_day'].min()
    vmax = global_bloom_metrics['int_chla_norm_per_day'].max()
    norm = LogNorm(vmin=vmin, vmax=vmax)

    # Loop over each plume
    for idx, row in global_bloom_metrics.iterrows():

        lon1, lon2 = row['bloom_longitude_min'], row['bloom_longitude_max']
        lat1, lat2 = row['bloom_latitude_min'], row['bloom_latitude_max']

        # 1. Generate points along the four geographical edges
        num_points = 20 # 20 points per edge is plenty for smooth curves

        # Bottom edge (left to right)
        lons_bottom = np.linspace(lon1, lon2, num_points)
        lats_bottom = np.full(num_points, lat1)

        # Right edge (bottom to top)
        lons_right = np.full(num_points, lon2)
        lats_right = np.linspace(lat1, lat2, num_points)

        # Top edge (right to left)
        lons_top = np.linspace(lon2, lon1, num_points)
        lats_top = np.full(num_points, lat2)

        # Left edge (top to bottom)
        lons_left = np.full(num_points, lon1)
        lats_left = np.linspace(lat2, lat1, num_points)

        # Combine all points into a single closed loop
        lons_box = np.concatenate([lons_bottom, lons_right, lons_top, lons_left])
        lats_box = np.concatenate([lats_bottom, lats_right, lats_top, lats_left])

        # 2. Project all points to the map coordinates
        x_box, y_box = m(lons_box, lats_box)
        xy_poly = np.column_stack([x_box, y_box])

        # 3. Create and add the polygon patch
        poly = patches.Polygon(xy_poly, closed=True,
                               linewidth=2, edgecolor='black',
                               facecolor=cmap(norm(row['int_chla_norm_per_day'])),
                               alpha=0.7, zorder=4)
        ax.add_patch(poly)

    # Draw parallels and meridians with larger tick labels
    parallels = np.arange(round(min_lat - 10), round(max_lat + 5), 5)
    meridians = np.arange(round(min_lon - 10), round(max_lon + 10), 10)

    m.drawcoastlines(linewidth=1)
    m.fillcontinents(color='#bdbdbd', lake_color='white')
    # dashes=[line_length, space_length]
    m.drawparallels(parallels, labels=[True, False, False, False], fontsize=20,
                    dashes=[10, 10], textcolor = 'black', color='grey', linewidth=1, zorder=1)
    m.drawmeridians(meridians, labels=[False, False, True, False], fontsize=20,
                    dashes=[10, 10], textcolor = 'black', color='grey', linewidth=1, zorder=1)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    vmin, vmax = sm.get_clim()
    print(vmin, vmax)
    cbar = plt.colorbar(sm, location='right', extend='neither', ax=ax, fraction=0.05, pad=0.05)

    current_ticks = cbar.get_ticks()
    ticks_inside = [t for t in current_ticks if vmin < t < vmax]
    new_ticks = [vmin] + ticks_inside + [vmax]
    cbar.set_ticks(new_ticks)
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    cbar.set_label('Total integrated chlorophyll-a ($mg \cdot m^{-2} \cdot d^{-1}$)', fontsize=20, labelpad=10)
    cbar.ax.tick_params(labelsize=20, axis='both')
    cbar.ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    # Frame width
    spine_linewidth = 2
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(spine_linewidth)

    for spine in ax.spines.values():
        spine.set_linewidth(spine_linewidth)
        spine.set_edgecolor("black")

    float_traj = mlines.Line2D([], [], color = 'grey',
                               alpha = 0.5, linestyle= '-',
                               linewidth=5, label='BGC-Argo float trajectories')

    plume_event = mlines.Line2D([], [], color = 'white',
                                alpha = 1, marker = 's',
                                markersize=20, markeredgewidth=2,
                                markeredgecolor='black', linestyle= '',
                                linewidth=1, label='Bloom events')

    legend = ax.legend(handles=[float_traj, plume_event], fontsize=17, labelspacing=1.25, markerscale=1, borderpad=0.75,
                             frameon = True, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0), edgecolor='black',
                             handletextpad=1, handlelength=1.5, fancybox=True, shadow=False, framealpha=1)


# ===============================================
# Import chl-a data from North Atlantic bgc argo
# ===============================================

chla_df = pd.read_csv(f'{FLOAT}/chl_integrated_per_profile.csv')
chla_df = chla_df.rename(columns={
    "lon": "Longitude",
    "lat": "Latitude",
    "float_wmo": "WMO",
    "sa": "salinity",
    "ct": "conservative_temp",
    "sigma0": "density"
})
chla_df['date'] = pd.to_datetime(chla_df['date'])

# Extract the starting date of the float time series (first profile date) for each float (WMO)
float_date_ts = (
    chla_df[['WMO', 'date', 'prof_number']]
    .drop_duplicates()
    .sort_values(['WMO', 'prof_number'])
    .groupby('WMO', as_index=False)
    .first()
    .rename(columns={
    "date": "float_ts_start"})
    .drop(columns='prof_number')
)

# ================
# Bloom detection
# ================
# METHOD UPDATE: replaced the 2-regime Markov-switching model (fit on a
# 5-profile rolling mean) with the local-peak/prominence method from
# bloom_detection_and_analysis.py (a.k.a. bloom_detection_NEW.py), the
# method now adopted throughout the manuscript. Detection is run on int_chl
# interpolated onto a regular DAILY grid (not a fixed number of profiles,
# since BGC-Argo cycle time is irregular) and smoothed with a fixed
# SMOOTHING_WINDOW_DAYS window, then local peaks are flagged with
# scipy.signal.find_peaks using a per-float RELATIVE prominence threshold
# (a fraction of the float's own chlorophyll IQR) and a minimum peak-to-peak
# spacing, so multiple distinct within-season bloom pulses can be resolved
# (a 2-state HMM cannot represent this). See bloom_detection_and_analysis.py
# for the full parameter justification.

# Parameters (identical to bloom_detection_and_analysis.py)
SMOOTHING_WINDOW_DAYS = 8
PEAK_PROMINENCE_IQR_FRACTION = 0.5
PEAK_MIN_DISTANCE_DAYS = 15
MIN_BLOOM_DURATION_DAYS = 10
MAX_PLAUSIBLE_BLOOM_DURATION_DAYS = 120


def build_daily_series(df_wmo):
    """Interpolate int_chl onto a regular daily grid (linear, no
    extrapolation past the float's own first/last profile) and apply a
    fixed-duration rolling-mean smoothing. Mirrors
    bloom_detection_and_analysis.py's build_daily_series()."""
    raw_series = (
        df_wmo[['date', 'int_chl']]
        .drop_duplicates()
        .dropna()
        .sort_values('date')
        .set_index('date')['int_chl']
    )
    if raw_series.index.duplicated().any():
        raw_series = raw_series.groupby(level=0).mean()

    daily_index = pd.date_range(raw_series.index.min(), raw_series.index.max(), freq='D')
    daily = raw_series.reindex(raw_series.index.union(daily_index)).sort_index()
    daily = daily.interpolate(method='linear', limit_area='inside')
    daily = daily.reindex(daily_index)

    smoothed = daily.rolling(window=SMOOTHING_WINDOW_DAYS, center=True, min_periods=1).mean()

    daily_df = pd.DataFrame({'int_chl_interp': daily, 'int_chl_smoothed': smoothed})
    daily_df.index.name = 'date'
    daily_df = daily_df.dropna(subset=['int_chl_interp'])
    return daily_df, raw_series


def compute_relative_prominence(smoothed, fraction):
    """Prominence threshold scaled to the float's own IQR, per
    bloom_detection_and_analysis.py."""
    s = smoothed.dropna()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    return max(iqr * fraction, 1e-6)


def merge_overlapping_runs(runs):
    """Merge touching/overlapping bloom windows into one, per
    bloom_detection_and_analysis.py."""
    if runs.empty:
        return runs
    runs = runs.sort_values('bloom_start').reset_index(drop=True)
    merged = [runs.iloc[0].to_dict()]
    for _, row in runs.iloc[1:].iterrows():
        if row['bloom_start'] <= merged[-1]['bloom_end']:
            merged[-1]['bloom_end'] = max(merged[-1]['bloom_end'], row['bloom_end'])
        else:
            merged.append(row.to_dict())
    return pd.DataFrame(merged)


def find_bloom_windows(daily_df):
    """Local-peak/prominence bloom-window detection, per
    bloom_detection_and_analysis.py's find_bloom_windows()."""
    smoothed = daily_df['int_chl_smoothed'].dropna()
    if len(smoothed) < 20:
        return pd.DataFrame(columns=['bloom_start', 'bloom_end'])

    values = smoothed.values
    min_prominence = compute_relative_prominence(smoothed, PEAK_PROMINENCE_IQR_FRACTION)
    peaks_idx, props = find_peaks(values, prominence=min_prominence, distance=PEAK_MIN_DISTANCE_DAYS)

    runs = []
    for idx, prom in zip(peaks_idx, props['prominences']):
        peak_val = values[idx]
        half_level = peak_val - prom / 2
        left = idx
        while left > 0 and values[left] > half_level:
            left -= 1
        right = idx
        while right < len(values) - 1 and values[right] > half_level:
            right += 1
        runs.append({'bloom_start': smoothed.index[left], 'bloom_end': smoothed.index[right]})

    return merge_overlapping_runs(pd.DataFrame(runs))


bloom_wmo_6990636_df = []

# Focus on WMO: 6990636
wmo = 6990636
df_wmo = chla_df[chla_df['WMO'] == wmo].sort_values('date')
df_wmo = df_wmo.sort_values('date')

# Kept for compatibility with create_chla_map()'s signature below (the
# function itself actually builds its trajectories from the global
# floats_df, not this parameter, but it's still a required argument).
float_df = df_wmo

# Daily-grid interpolation + smoothing (replaces the 5-profile rolling mean)
daily_df, raw_series = build_daily_series(df_wmo)

# int_chla_ts feeds plot_chla_ts unchanged: 'date'/'int_chl' come from the
# true, irregularly-spaced profile measurements (raw_series), and
# 'int_chl_smoothed' is looked up from the daily-grid smoothed series at
# those same profile dates, so the plotted "raw" points are never the
# interpolated daily values.
int_chla_ts = raw_series.reset_index()
int_chla_ts.columns = ['date', 'int_chl']
int_chla_ts['int_chl_smoothed'] = int_chla_ts['date'].map(daily_df['int_chl_smoothed'])

# Detect bloom windows (local-peak/prominence, on the smoothed daily series)
runs = find_bloom_windows(daily_df)
runs['duration_days'] = (runs['bloom_end'] - runs['bloom_start']).dt.days
runs = runs[runs['duration_days'] >= MIN_BLOOM_DURATION_DAYS].reset_index(drop=True)
runs['flag_long_duration'] = runs['duration_days'] > MAX_PLAUSIBLE_BLOOM_DURATION_DAYS

# Build bloom_periods dataframe (same schema as before: WMO, bloom_start,
# bloom_end, bloom_id), for plot_chla_ts
bloom_periods = runs.copy()
bloom_periods['WMO'] = wmo
bloom_periods['bloom_number'] = np.arange(1, len(bloom_periods) + 1)
bloom_periods['bloom_id'] = (
    bloom_periods['WMO'].astype(str)
    + '_bloom_'
    + bloom_periods['bloom_number'].astype(str)
)
bloom_periods = bloom_periods.drop(columns='bloom_number')

# Append to global_df
bloom_wmo_6990636_df.append(bloom_periods)

bloom_wmo_6990636_df = pd.concat(bloom_wmo_6990636_df, ignore_index=True)

# ======================
# Compute bloom metrics
# ======================
# METHOD UPDATE: per-bloom metrics are now computed from the same daily-grid
# smoothed series used for detection (SMOOTHING_WINDOW_DAYS = 8), instead of
# a separate 6-profile rolling mean recomputed per bloom on the raw,
# irregularly-spaced profiles. "Raw" metrics (max, sum) still come from the
# true discrete profile measurements (raw_series), never the interpolated
# daily grid. NOTE: this dataframe is not referenced by any of the plotting
# calls below (it wasn't in the original script either) but is kept, using
# the correct method, for consistency with the rest of the pipeline.

wmo_6990636_bloom_metrics_df = []

bloom_list = list(bloom_wmo_6990636_df[bloom_wmo_6990636_df['WMO'] == wmo]['bloom_id'].unique())

for bloom_id in bloom_list:
    print(' ')
    print('Processsing bloom:', bloom_id)

    # Define the current bloom period
    bloom_period = bloom_wmo_6990636_df[bloom_wmo_6990636_df['bloom_id'] == bloom_id]

    # Extract starting and ending of the bloom
    start_date = pd.to_datetime(bloom_period['bloom_start'].iloc[0])
    end_date = pd.to_datetime(bloom_period['bloom_end'].iloc[0])

    # Daily-grid smoothed window for this bloom (detection-consistent metrics)
    window = daily_df.loc[(daily_df.index >= start_date) & (daily_df.index <= end_date)]

    # True discrete profile measurements in this window (raw metrics only)
    raw_window = raw_series.loc[(raw_series.index >= start_date) & (raw_series.index <= end_date)]

    max_raw_int_chla = raw_window.max() if not raw_window.empty else np.nan
    max_smoothed_int_chla = window['int_chl_smoothed'].max()

    # Extract peak timing (from the smoothed daily series, consistent with detection)
    peak_timing = window['int_chl_smoothed'].idxmax()
    peak_timing_day_of_year = peak_timing.dayofyear

    # Compute total bloom duration
    bloom_duration = (end_date - start_date).days

    # Compute time delta between bloom start and peak timing
    time_from_start_to_peak = (peak_timing - start_date).days

    # Compute the total integrated chla in the bloom
    tot_raw_int_chla = raw_window.sum() if not raw_window.empty else np.nan
    tot_smoothed_int_chla = window['int_chl_smoothed'].sum()

    # Normalize it by the bloom duration
    int_chla_norm_per_day = tot_smoothed_int_chla / max(bloom_duration, 1)

    # Number of true discrete profiles in this bloom
    nb_profiles = len(raw_window)

    bloom_metrics_df = pd.DataFrame([{
        'WMO': wmo,
        'bloom_id': bloom_id,
        'nb_profiles': nb_profiles,
        'start_date': start_date,
        'end_date': end_date,
        'tot_bloom_duration_days': bloom_duration,
        'int_chla_peak_timing': peak_timing,
        'int_chla_peak_day_of_year': peak_timing_day_of_year,
        'time_from_start_to_peak_days': time_from_start_to_peak,
        'max_int_chla_raw': max_raw_int_chla,
        'max_int_chla_smoothed': max_smoothed_int_chla,
        'tot_int_chla_raw': tot_raw_int_chla,
        'tot_int_chla_smoothed': tot_smoothed_int_chla,
        'int_chla_norm_per_day': int_chla_norm_per_day,
    }])

    wmo_6990636_bloom_metrics_df.append(bloom_metrics_df)

wmo_6990636_bloom_metrics_df = pd.concat(wmo_6990636_bloom_metrics_df, ignore_index=True)

# Add the float time series starting date
wmo_6990636_bloom_metrics_df = pd.merge(wmo_6990636_bloom_metrics_df, float_date_ts, on = 'WMO')

# ====================================
# Import bloom metrics for all floats
# ====================================
global_bloom_metrics = pd.read_csv(f'{PRED}/blooms/North_Atlantic_bloom_metrics_for_PCA.csv')
global_bloom_metrics['bloom_id'] = global_bloom_metrics['bloom_id'].str.extract(r'(bloom_\d+)')
global_bloom_metrics['WMO'] = global_bloom_metrics['WMO'].astype(str)

# ==========================================
# Compute geographical extent of each bloom
# ==========================================

# Import float positions data
floats_df = pd.read_csv(f'{FLOAT}/float_positions.csv')
floats_df = floats_df.rename(columns={
    "PLATFORM_NUMBER": "WMO",
    "JULD": "date",
    "LONGITUDE": "Longitude",
    "LATITUDE": "Latitude"
})

floats_df['date'] = pd.to_datetime(floats_df['date']).dt.floor('d')
floats_df = floats_df[['WMO', 'date', 'Longitude', 'Latitude']].drop_duplicates()
floats_df['date'] = pd.to_datetime(floats_df['date'])
floats_df['WMO'] = floats_df['WMO'].astype(str)

# Define latitude and longitude ranges
min_lat = floats_df['Latitude'].min()
max_lat = floats_df['Latitude'].max()

min_lon = floats_df['Longitude'].min()
max_lon = floats_df['Longitude'].max()

mean_lat = floats_df['Latitude'].mean()
mean_lon = floats_df['Longitude'].mean()

# Ensure date columns are datetime
global_bloom_metrics['bloom_start_date'] = pd.to_datetime(global_bloom_metrics['bloom_start_date'])
global_bloom_metrics['bloom_end_date'] = pd.to_datetime(global_bloom_metrics['bloom_end_date'])

# Initialize the new columns
global_bloom_metrics['bloom_longitude_min'] = None
global_bloom_metrics['bloom_longitude_max'] = None
global_bloom_metrics['bloom_latitude_min'] = None
global_bloom_metrics['bloom_latitude_max'] = None

# Loop through each bloom event
for idx, row in global_bloom_metrics.iterrows():
    wmo = row['WMO']
    start = row['bloom_start_date']
    end = row['bloom_end_date']

    # Filter float positions for this WMO and date range
    mask = (floats_df['WMO'] == wmo) & (floats_df['date'] >= start) & (floats_df['date'] <= end)
    relevant_positions = floats_df.loc[mask]

    if not relevant_positions.empty:
        global_bloom_metrics.at[idx, 'bloom_longitude_min'] = relevant_positions['Longitude'].min()
        global_bloom_metrics.at[idx, 'bloom_longitude_max'] = relevant_positions['Longitude'].max()
        global_bloom_metrics.at[idx, 'bloom_latitude_min'] = relevant_positions['Latitude'].min()
        global_bloom_metrics.at[idx, 'bloom_latitude_max'] = relevant_positions['Latitude'].max()
    else:
        # Optional: handle cases where no positions exist for this bloom
        global_bloom_metrics.at[idx, 'bloom_longitude_min'] = float('nan')
        global_bloom_metrics.at[idx, 'bloom_longitude_max'] = float('nan')
        global_bloom_metrics.at[idx, 'bloom_latitude_min'] = float('nan')
        global_bloom_metrics.at[idx, 'bloom_latitude_max'] = float('nan')

global_bloom_metrics['bloom_mean_lat'] = (global_bloom_metrics['bloom_latitude_min'] + global_bloom_metrics['bloom_latitude_max'])/2
global_bloom_metrics['bloom_mean_lon'] = (global_bloom_metrics['bloom_longitude_min'] + global_bloom_metrics['bloom_longitude_max'])/2

# =====
# Plot -- two fully independent figures, generated by the same script
# =====

# Label settings
size = 17
pad = 8

# Tick parameters
l = 8
w = 3

# --- Figure S11: chlorophyll time series (standalone figure) ---
fig_s6, ax_chla = plt.subplots(figsize=(16.3, 8))

plot_chla_ts(ax=ax_chla, chla_df=int_chla_ts, bloom_periods=bloom_periods,
             label_size=size, pad=pad, l=l, w=w, remove_xtick_labels=False)

fig_s6.savefig(f'{FIG_SUPP}/Figure_S11.png', dpi=300, bbox_inches='tight')

# --- Figure S12: North Atlantic bloom map (standalone figure) ---
fig_s7, ax_map = plt.subplots(figsize=(16.3, 14))

create_chla_map(ax_map, min_lon=min_lon, min_lat=min_lat,
                max_lon=max_lon, max_lat=max_lat,
                float_df=float_df, global_bloom_metrics=global_bloom_metrics)

fig_s7.savefig(f'{FIG_SUPP}/Figure_S12.png', dpi=300, bbox_inches='tight')

plt.show()