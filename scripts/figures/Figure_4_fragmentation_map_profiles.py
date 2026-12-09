# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# frag_rate_figure.py
#
# REVISION NOTE (this pass - fixing crashes found in the uploaded version):
# The uploaded script ("frag_rate_figure (1).py") was written against an
# older version of the pipeline and would crash for several independent
# reasons before ever reaching plt.show(). Fixed here, in order of how early
# each one would have failed:
#
#   1. STALE FILE PATHS. ROOT pointed at
#      '<server>', which does
#      not match where Fragmentation_rates.py / Fragmentation_rates_BBP_
#      spikes_NEW.py / Compute_rate_uncertainties_robust.py actually write
#      their outputs in this pipeline (PROJECT_ROOT = '.../NOC/
#      Fragmentation_rates_NEW'). Every pd.read_csv() in the original script
#      would have raised FileNotFoundError. Fixed to use the same
#      PROJECT_ROOT/DATA_ROOT convention as every other script in this
#      pipeline (Compute_rate_uncertainties_robust.py etc.).
#
#   2. MISSING COLUMNS (the specific issue flagged: "make sure it will not
#      crash with the column names"). cols_to_agg listed 13 columns -
#      'Dbbl', 'mbbl', 'frag_rate', 'agg_rate', 'total_activity',
#      'contrib_frag_tot_turnover', 'contrib_agg_tot_turnover',
#      'sink_total', 'source_total', 'net_sink_source',
#      'frag_fraction_of_sink', 'consumption_fraction_of_sink',
#      'agg_fraction_of_source' - but Fragmentation_rates.py's own revision
#      note (lines 37-39) explicitly says 9 of these ('agg_rate',
#      'total_activity', 'contrib_agg_tot_turnover', 'sink_total',
#      'source_total', 'net_sink_source', 'frag_fraction_of_sink',
#      'consumption_fraction_of_sink', 'agg_fraction_of_source') were
#      REMOVED as obsolete abs()/clip()-based derived columns and no longer
#      exist in North_Atlantic_frag_results.csv. df.groupby(...).agg(...)
#      on a column list containing missing columns raises a KeyError
#      immediately. Fixed: cols_to_agg now only lists the 4 columns that
#      actually exist in the current pipeline output ('Dbbl', 'mbbl',
#      'frag_rate', 'contrib_frag_tot_turnover'). The line
#      `plume_mean_frag_df['agg_rate_mean'] = abs(...)` depended on the
#      now-removed 'agg_rate' column and has been deleted entirely (there is
#      no aggregation-rate quantity being plotted in this figure - only
#      frag_rate and contrib_frag_tot_turnover are used downstream).
#
#   3. WRONG FUNCTION SIGNATURE. plot_median_frag_rate_prof_robust() and
#      plot_median_frag_contrib_prof_robust() in Frag_functions.py both
#      require TWO separate dataframes (UVP_..._robust_df and
#      BBP_..._robust_df - both required, no default), because the figures
#      they draw compare the UVP-based and bbp-spikes-based estimates on the
#      same axes. The uploaded script passed only one dataframe under the
#      wrong keyword name (`frag_rate_uncertainty_df=...`), which would
#      raise TypeError: unexpected keyword argument, AND never loaded the
#      bbp-spikes robust CSV at all. Fixed: both the UVP and bbp-spikes
#      robust budget CSVs (frag_rate and contrib_frag_tot_turnover) are now
#      loaded, and passed with the correct keyword argument names.
#
#   4. FRAGILE PARAMETER SELECTION. `for w_s in w_s_list[1:2]:` and
#      `for K in K_list[1:2]:` picked the central (w_s=5, K=2) case by
#      *position* in whatever order pd.unique() happened to return, which is
#      not guaranteed and would silently plot the wrong parameterization
#      (not a crash, but a correctness risk) if the underlying CSV's row
#      order ever changes. Fixed to select explicitly by value
#      (CENTRAL_WS = 5, CENTRAL_K = 2).
#
#   5. Basemap (mpl_toolkits.basemap) is a long-deprecated package that may
#      not be installed in every environment. Left as-is here since swapping
#      mapping libraries is a larger design decision - flagging so it's
#      checked before running, not fixed silently. If it's not available,
#      the whole script will ImportError at the top before anything else
#      runs, regardless of any other fix.
#
# REVISION NOTE (this pass - panel b/c styling):
#   - Panel b (frag_rate) and panel c (contrib) UVP profile/uncertainty
#     envelope color changed to '#651214' (matching the high end of the
#     Reds colormap used for the frag_rate colorbar in panel a). The
#     bbp-spikes color is left at its existing default (untouched).
#   - Panel c's y-axis title ("Depth (m)") was silently hardcoded to blank
#     in _apply_squeezed_01_axis_style (it assumed the panel always shared
#     an axis with a neighbor that already showed the title). Now tied to
#     show_y_ticklabels: whenever this panel's y tick labels are shown, its
#     axis title is shown too - fixed in Frag_functions.py.
#   - Axis sides restored to match the very first uploaded version: y axis
#     on the RIGHT for both panels b and c; x axis on TOP for panel b, x
#     axis on the BOTTOM for panel c. This is done via the new
#     x_axis_side/y_axis_side (and show_y_ticklabels for panel c) arguments
#     added to plot_median_frag_rate_prof_robust() /
#     plot_median_frag_contrib_prof_robust() in Frag_functions.py, rather
#     than hardcoding it there - so it stays callable either way.
#
# File paths below are left exactly as provided (per instruction) - not
# touched in this pass.
# =============================================================================

# Libraries
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib import ticker as mticker
import matplotlib.patches as patches
from mpl_toolkits.basemap import Basemap  # NOTE: deprecated package - confirm it is installed before running
import matplotlib.lines as mlines
import os

import Frag_functions as frag_func
import importlib
importlib.reload(frag_func)


# ==================================
# Config
# ==================================

# Same PROJECT_ROOT/DATA_ROOT convention as Fragmentation_rates.py,
# Fragmentation_rates_BBP_spikes_NEW.py, and Compute_rate_uncertainties_
# robust.py - fixes the stale ROOT used in the uploaded script.
PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'
FIG_ROOT = f'{FIG_MAIN}'
os.makedirs(FIG_ROOT, exist_ok=True)

CENTRAL_WS = 5
CENTRAL_K = 2

# ===============================
# Import bgc-argo float data
# ===============================

floats_df = pd.read_csv(f'{FLOAT}/float_positions.csv')
floats_df = floats_df.rename(columns={
    "PLATFORM_NUMBER": "WMO",
    "JULD": "date",
    "LONGITUDE": "Longitude",
    "LATITUDE": "Latitude"})

floats_df['date'] = pd.to_datetime(floats_df['date']).dt.floor('d')
floats_df = floats_df[['WMO', 'date', 'Longitude', 'Latitude']].drop_duplicates()
floats_df['WMO'] = floats_df['WMO'].astype(str)

min_lat = floats_df['Latitude'].min()
max_lat = floats_df['Latitude'].max()

min_lon = floats_df['Longitude'].min()
max_lon = floats_df['Longitude'].max()

mean_lat = floats_df['Latitude'].mean()
mean_lon = floats_df['Longitude'].mean()

# ============================
# Frag results (UVP)
# ============================

frag_results = pd.read_csv(f'{DATA_ROOT}/Results/North_Atlantic_frag_results.csv')
frag_results['WMO'] = frag_results['WMO'].astype(str)
frag_results['plume_id'] = frag_results['plume_id'].astype(str)

w_s_list = sorted(frag_results['w_s_m_d'].unique())
K_list = sorted(frag_results['K'].unique())

if CENTRAL_WS not in w_s_list or CENTRAL_K not in K_list:
    raise ValueError(
        f"CENTRAL_WS={CENTRAL_WS} / CENTRAL_K={CENTRAL_K} not found in the data "
        f"(available w_s: {w_s_list}, available K: {K_list}). Check the CSV or adjust "
        f"CENTRAL_WS/CENTRAL_K above."
    )

# ===========================
# Compute geographical extent of each plume event
# ===========================

plume_df_all = frag_results[['WMO', 'plume_id', 'depth_binned', 'temporal_bin', 'linear_peak_timing_centered_filled']].drop_duplicates()

# Ensure temporal column is datetime
plume_df_all['linear_peak_timing_centered_filled'] = pd.to_datetime(plume_df_all['linear_peak_timing_centered_filled'])

# Filter for the min-depth condition
min_filter = plume_df_all['temporal_bin'] == 't-25:t-15'
min_rows = plume_df_all[min_filter].loc[plume_df_all[min_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmin()]

# Filter for the max-depth condition
max_filter = plume_df_all['temporal_bin'] == 't+15:t+25'
max_rows = plume_df_all[max_filter].loc[plume_df_all[max_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmax()]

# Combine the results
plume_df_all = pd.concat([min_rows, max_rows]).sort_values(['WMO', 'plume_id', 'depth_binned']).reset_index(drop=True)

start_df = plume_df_all[plume_df_all['temporal_bin'] == 't-25:t-15'].copy()
start_df['linear_peak_timing_centered_filled'] = pd.to_datetime(start_df['linear_peak_timing_centered_filled'])
start_df['plume_start'] = start_df['linear_peak_timing_centered_filled'] - pd.Timedelta(days=5)
start_df['plume_start'] = pd.to_datetime(start_df['plume_start']).dt.floor('d')
start_df = start_df[['WMO', 'plume_id', 'plume_start']]

end_df = plume_df_all[plume_df_all['temporal_bin'] == 't+15:t+25'].copy()
end_df['linear_peak_timing_centered_filled'] = pd.to_datetime(end_df['linear_peak_timing_centered_filled'])
end_df['plume_end'] = end_df['linear_peak_timing_centered_filled'] + pd.Timedelta(days=5)
end_df['plume_end'] = pd.to_datetime(end_df['plume_end']).dt.floor('d')
end_df = end_df[['WMO', 'plume_id', 'plume_end']]

plume_df_all = pd.merge(start_df, end_df, on=['WMO', 'plume_id'])
plume_df_all['plume_start'] = pd.to_datetime(plume_df_all['plume_start'])
plume_df_all['plume_end'] = pd.to_datetime(plume_df_all['plume_end'])

plume_df_all['longitude_min'] = np.nan
plume_df_all['longitude_max'] = np.nan
plume_df_all['latitude_min'] = np.nan
plume_df_all['latitude_max'] = np.nan

for idx, row in plume_df_all.iterrows():
    wmo = row['WMO']
    start = row['plume_start']
    end = row['plume_end']

    mask = (floats_df['WMO'] == wmo) & (floats_df['date'] >= start) & (floats_df['date'] <= end)
    relevant_positions = floats_df.loc[mask]

    if not relevant_positions.empty:
        plume_df_all.at[idx, 'longitude_min'] = relevant_positions['Longitude'].min()
        plume_df_all.at[idx, 'longitude_max'] = relevant_positions['Longitude'].max()
        plume_df_all.at[idx, 'latitude_min'] = relevant_positions['Latitude'].min()
        plume_df_all.at[idx, 'latitude_max'] = relevant_positions['Latitude'].max()

print(plume_df_all.head(5))

# ==================================
# Average frag rates for each plume
# ==================================

# FIXED: only the columns that actually exist in the current pipeline
# output (Fragmentation_rates.py's own revision note confirms the other 9
# were removed as obsolete abs()/clip()-based derived columns).
cols_to_agg = ['Dbbl', 'mbbl', 'frag_rate', 'contrib_frag_tot_turnover']
agg_dict = {col: ['mean', 'std'] for col in cols_to_agg}

plume_mean_frag_df = frag_results.groupby(['WMO', 'plume_id', 'w_s_m_d', 'K']).agg(agg_dict)
plume_mean_frag_df.columns = ['_'.join(col).strip() for col in plume_mean_frag_df.columns.values]
plume_mean_frag_df = plume_mean_frag_df.reset_index()

plume_mean_frag_df = pd.merge(plume_mean_frag_df, plume_df_all, on=['WMO', 'plume_id'])
plume_mean_frag_df['plume_event'] = 'WMO' + '_' + plume_mean_frag_df['WMO'].astype(str) + '_' + plume_mean_frag_df['plume_id'].astype(str)
# REMOVED: `plume_mean_frag_df['agg_rate_mean'] = abs(...)` - 'agg_rate' no
# longer exists in the pipeline output, so 'agg_rate_mean' was never
# produced by the groupby.agg() above either.

print('min date:', plume_mean_frag_df['plume_start'].min())
print('max date:', plume_mean_frag_df['plume_end'].max())

avg_results_dir = f'{TABLES}'   # plume-averaged table written here (does not overwrite data/)
os.makedirs(avg_results_dir, exist_ok=True)
plume_mean_frag_df.to_csv(f'{avg_results_dir}/North_Atlantic_frag_avg_results.csv', index=False)

floats = floats_df['WMO'].unique()
n_floats = len(floats)

# =============================
# Import robust uncertainty budgets (UVP and bbp-spikes)
# =============================
# plot_median_frag_rate_prof_robust()/plot_median_frag_contrib_prof_robust()
# both REQUIRE a UVP dataframe and a bbp-spikes dataframe (see Frag_
# functions.py signatures) - both must be loaded, not just the UVP one.

frag_rate_uncertainty_uvp_df = pd.read_csv(
    f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_FragRate_Robust.csv')
frag_contrib_uncertainty_uvp_df = pd.read_csv(
    f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_ContribFrag_Robust.csv')
frag_rate_uncertainty_bbp_df = pd.read_csv(
    f'{DATA_ROOT}/Results_with_bbp_spikes/Uncertainty_Budget_Robust/Global_Uncert_Budget_FragRate_Robust.csv')
frag_contrib_uncertainty_bbp_df = pd.read_csv(
    f'{DATA_ROOT}/Results_with_bbp_spikes/Uncertainty_Budget_Robust/Global_Uncert_Budget_ContribFrag_Robust.csv')

# Plot parameters
size = 25
pad = 10
l = 8
w = 3
linewidth = 5
color = '#651214'

# Create the figure - explicit central (w_s, K) selection, not positional
w_s = CENTRAL_WS
K = CENTRAL_K

fig = plt.figure(figsize=(28, 12))
gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.4, 1], wspace=0.05)

ax_map = fig.add_subplot(gs[0])
gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], hspace=0.08)
ax_frag_rate = fig.add_subplot(gs_right[0])
ax_frag_contrib = fig.add_subplot(gs_right[1])

# ==========================
# Frag rates map
# ==========================
plume_df_frag = plume_mean_frag_df[(plume_mean_frag_df['w_s_m_d'] == w_s) &
                                    (plume_mean_frag_df['K'] == K)]

m = Basemap(llcrnrlon=min_lon + 15, llcrnrlat=min_lat - 10, urcrnrlon=max_lon + 10,
            urcrnrlat=max_lat, resolution='i', projection='lcc', lon_0=0, lat_0=30, ax=ax_map)

zone_size = 20
box_dict = dict(facecolor='white', edgecolor='none', pad=3)

x_atl, y_atl = m(-38, 43)
ax_map.text(x_atl, y_atl, "Atlantic\nOcean", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

x_nor, y_nor = m(-4, 65)
ax_map.text(x_nor, y_nor, "Norwegian\nSea", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

x_lab, y_lab = m(-55, 59)
ax_map.text(x_lab, y_lab, "Labrador\nSea", fontsize=zone_size, bbox=box_dict,
            ha='center', va='center', color='black', fontstyle='italic', zorder=2)

ax_map.text(0.03, 0.03, 'a', color='black', fontsize=40, ha='center', va='center',
            fontfamily='serif', fontweight='bold', transform=ax_map.transAxes)

for wmo in floats:
    float_df = floats_df[floats_df['WMO'] == wmo]
    sorted_float_pos = float_df.sort_values(by='date')
    trajectory_lons = sorted_float_pos['Longitude'].values
    trajectory_lats = sorted_float_pos['Latitude'].values
    x_traj, y_traj = m(trajectory_lons, trajectory_lats)

    if wmo == "2903794":
        m.plot(x_traj, y_traj, color='black', label=wmo, linestyle='-', linewidth=3, zorder=3, alpha=1)
    else:
        m.plot(x_traj, y_traj, color='grey', label=wmo, linestyle='-', linewidth=3, zorder=3, alpha=0.5)

cmap = plt.cm.Reds
vmin = plume_df_frag['frag_rate_mean'].min()
vmax = plume_df_frag['frag_rate_mean'].max()
norm = plt.Normalize(vmin=vmin, vmax=vmax)

for idx, row in plume_df_frag.iterrows():
    lon1, lon2 = row['longitude_min'], row['longitude_max']
    lat1, lat2 = row['latitude_min'], row['latitude_max']

    if pd.isna(lon1) or pd.isna(lon2) or pd.isna(lat1) or pd.isna(lat2):
        # No float positions were found for this plume's date window -
        # skip drawing its box rather than crash on NaN coordinates.
        print(f"  [SKIP] No geographic extent for {row['WMO']}_{row['plume_id']} - "
              f"no float fixes found in its plume_start/plume_end window.")
        continue

    num_points = 20
    lons_bottom = np.linspace(lon1, lon2, num_points)
    lats_bottom = np.full(num_points, lat1)
    lons_right = np.full(num_points, lon2)
    lats_right = np.linspace(lat1, lat2, num_points)
    lons_top = np.linspace(lon2, lon1, num_points)
    lats_top = np.full(num_points, lat2)
    lons_left = np.full(num_points, lon1)
    lats_left = np.linspace(lat2, lat1, num_points)

    lons_box = np.concatenate([lons_bottom, lons_right, lons_top, lons_left])
    lats_box = np.concatenate([lats_bottom, lats_right, lats_top, lats_left])

    x_box, y_box = m(lons_box, lats_box)
    xy_poly = np.column_stack([x_box, y_box])

    poly = patches.Polygon(xy_poly, closed=True, linewidth=2, edgecolor='black',
                            facecolor=cmap(norm(row['frag_rate_mean'])), alpha=0.7, zorder=4)
    ax_map.add_patch(poly)

parallels = np.arange(round(min_lat - 10), round(max_lat + 5), 5)
meridians = np.arange(round(min_lon - 10), round(max_lon + 10), 10)

m.drawcoastlines(linewidth=1)
m.fillcontinents(color='#bdbdbd', lake_color='white')
m.drawparallels(parallels, labels=[True, False, False, False], fontsize=20,
                 dashes=[10, 10], textcolor='black', color='grey', linewidth=1, zorder=1)
m.drawmeridians(meridians, labels=[False, False, True, False], fontsize=20,
                 dashes=[10, 10], textcolor='black', color='grey', linewidth=1, zorder=1)
ax_map.set_xticks([])
ax_map.set_yticks([])

scalar_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
scalar_mappable.set_array([])
cbar = plt.colorbar(scalar_mappable, location='left', extend='neither', ax=ax_map, fraction=0.05, pad=0.085)
cbar.ax.tick_params(labelsize=20, axis='both')

spine_linewidth = 2
for spine in cbar.ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor('black')

cbar.set_label(r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$ (d$^{-1}$)", fontsize=size)

for spine in ax_map.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

float_traj = mlines.Line2D([], [], color='grey', alpha=0.5, linestyle='-',
                            linewidth=5, label='BGC-Argo float trajectories')
plume_event = mlines.Line2D([], [], color='white', alpha=1, marker='s',
                             markersize=20, markeredgewidth=2, markeredgecolor='black',
                             linestyle='', linewidth=1, label='Plume events')

legend = ax_map.legend(handles=[float_traj, plume_event], fontsize=17, labelspacing=1.25,
                        markerscale=1, borderpad=0.75, frameon=True, loc='upper center',
                        ncol=2, bbox_to_anchor=(0.5, 0), edgecolor='black', handletextpad=1,
                        handlelength=1.5, fancybox=True, shadow=False, framealpha=1)

# Panel b (frag_rate): UVP color matches the red end of the Reds colorbar
# in panel a (color = '#AD2B25', as in the very first uploaded version of
# this script); bbp-spikes color left at its existing default. Y axis on
# the right, x axis on top - via the new x_axis_side/y_axis_side arguments
# on plot_median_frag_rate_prof_robust (Frag_functions.py), rather than
# hardcoded inside the function.
frag_func.plot_median_frag_rate_prof_robust(
    ax=ax_frag_rate,
    UVP_frag_rate_uncertainty_robust_df=frag_rate_uncertainty_uvp_df,
    BBP_frag_rate_uncertainty_robust_df=frag_rate_uncertainty_bbp_df,
    subplot_indice='b', labelsize=size, l=l, w=w, pad=pad, linewidth=linewidth,
    uvp_color=color, x_axis_side='top', y_axis_side='right',
)

# Panel c (contrib): same UVP color, y axis on the right, x axis on the
# BOTTOM this time - via the same new arguments on
# plot_median_frag_contrib_prof_robust.
frag_func.plot_median_frag_contrib_prof_robust(
    ax=ax_frag_contrib,
    UVP_frag_contrib_uncertainty_robust_df=frag_contrib_uncertainty_uvp_df,
    BBP_frag_contrib_uncertainty_robust_df=frag_contrib_uncertainty_bbp_df,
    subplot_indice='c', labelsize=size, l=l, w=w, pad=pad, linewidth=linewidth,
    uvp_color=color, x_axis_side='bottom', y_axis_side='right',
    show_y_ticklabels=True,
)

save_path = f'{FIG_ROOT}/Figure_4.png'
plt.savefig(save_path, dpi=300)
print(f"\nSaved: {save_path}")
plt.show()