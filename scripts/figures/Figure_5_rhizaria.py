# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# ====================
# Figure 5
# ====================
# Panel a: same basin map as Figure_3.py panel a (BGC-Argo float
#          trajectories + plume-event boxes), but boxes are colored by the
#          plume-averaged MESOPELAGIC Rhizaria_total mean concentration
#          (rhizaria_total_mean_nb_m3_meso) instead of frag_rate_mean, using
#          cmap = cm.Blues.
# Panel b: basin-wide median + bootstrap-CI vertical profile of Rhizaria_total
#          concentration, restricted to the mesopelagic zone (200-1000 m),
#          from Rhizaria_vertical_profile_median_bootstrapCI.csv (built by
#          Zooplankton_metrics_temporal_bins.py, Section 12). Y axis (ticks,
#          labels, "Depth (m)" title) on the RIGHT; x axis (ticks, labels,
#          concentration title) on TOP - mirroring the panel-b/c axis-side
#          convention already used in Figure_3.py.

# Libraries
import os

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib import ticker as mticker
from mpl_toolkits.basemap import Basemap  # NOTE: deprecated package - confirm it is installed before running


# ==================================
# Config
# ==================================
# Same PROJECT_ROOT convention as Figure_3.py; the Rhizaria-specific inputs
# (zooplankton PCA table, vertical-profile CSV) live under Data/Zooplankton,
# per your instruction - you copy the pipeline outputs there yourself.
PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'
ZOO_DATA_ROOT = f'{PRED}/zooplankton'
FIG_ROOT = f'{FIG_MAIN}'
os.makedirs(FIG_ROOT, exist_ok=True)

MAP_CMAP = cm.Blues
PROFILE_COLOR = "#2b8cbe"

# Plot parameters (matches Figure_3.py's convention)
size = 25
pad = 10
l = 8
w = 3
linewidth = 5
grid_lw = 1
spine_linewidth = 2


def robust_wmo_to_str(series):
    """Cast a WMO column to string safely regardless of whether pandas
    inferred it as int, float, or object - avoids a bare `.astype(str)`
    baking a trailing '.0' into every WMO (e.g. '7901028.0'), which then
    breaks any downstream merge/filename built from it."""
    return pd.to_numeric(series, errors='coerce').astype('Int64').astype(str)


# ===============================
# Import BGC-Argo float trajectory data
# ===============================
floats_df = pd.read_csv(f'{FLOAT}/float_positions.csv')
floats_df = floats_df.rename(columns={
    "PLATFORM_NUMBER": "WMO",
    "JULD": "date",
    "LONGITUDE": "Longitude",
    "LATITUDE": "Latitude",
})
floats_df['date'] = pd.to_datetime(floats_df['date']).dt.floor('d')
floats_df = floats_df[['WMO', 'date', 'Longitude', 'Latitude']].drop_duplicates()
floats_df['WMO'] = robust_wmo_to_str(floats_df['WMO'])

min_lat = floats_df['Latitude'].min()
max_lat = floats_df['Latitude'].max()
min_lon = floats_df['Longitude'].min()
max_lon = floats_df['Longitude'].max()

floats = floats_df['WMO'].unique()

# ============================
# Frag results - used ONLY to derive each plume event's geographic extent
# (plume_start/plume_end window -> bounding box of float fixes), exactly as
# in Figure_3.py. frag_rate values themselves are not used in this figure.
# ============================
frag_results = pd.read_csv(f'{DATA_ROOT}/Results/North_Atlantic_frag_results.csv')
frag_results['WMO'] = robust_wmo_to_str(frag_results['WMO'])
frag_results['plume_id'] = frag_results['plume_id'].astype(str)

plume_df_all = frag_results[
    ['WMO', 'plume_id', 'depth_binned', 'temporal_bin', 'linear_peak_timing_centered_filled']
].drop_duplicates()
plume_df_all['linear_peak_timing_centered_filled'] = pd.to_datetime(
    plume_df_all['linear_peak_timing_centered_filled'])

min_filter = plume_df_all['temporal_bin'] == 't-25:t-15'
min_rows = plume_df_all[min_filter].loc[
    plume_df_all[min_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmin()]

max_filter = plume_df_all['temporal_bin'] == 't+15:t+25'
max_rows = plume_df_all[max_filter].loc[
    plume_df_all[max_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmax()]

plume_df_all = pd.concat([min_rows, max_rows]).sort_values(
    ['WMO', 'plume_id', 'depth_binned']).reset_index(drop=True)

start_df = plume_df_all[plume_df_all['temporal_bin'] == 't-25:t-15'].copy()
start_df['plume_start'] = (start_df['linear_peak_timing_centered_filled']
                            - pd.Timedelta(days=5)).dt.floor('d')
start_df = start_df[['WMO', 'plume_id', 'plume_start']]

end_df = plume_df_all[plume_df_all['temporal_bin'] == 't+15:t+25'].copy()
end_df['plume_end'] = (end_df['linear_peak_timing_centered_filled']
                        + pd.Timedelta(days=5)).dt.floor('d')
end_df = end_df[['WMO', 'plume_id', 'plume_end']]

plume_df_all = pd.merge(start_df, end_df, on=['WMO', 'plume_id'])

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

# ==================================
# Rhizaria mesopelagic abundance per plume event (for the map colouring)
# ==================================
zoo_pca_df = pd.read_csv(f'{ZOO_DATA_ROOT}/zooplankton_df_for_pca_new.csv')
zoo_pca_df['WMO'] = robust_wmo_to_str(zoo_pca_df['WMO'])
# plume_id here is 'WMO_<wmo>_plume_<n>' (e.g. 'WMO_1902637_plume_2'), but
# plume_df_all's plume_id (from frag_results) is just 'plume_<n>' - strip the
# 'WMO_<wmo>_' prefix so the merge key matches, same convention already used
# in Zooplankton_metrics_temporal_bins.py for the equivalent df_taxo fix.
zoo_pca_df['plume_id'] = zoo_pca_df['plume_id'].astype(str).str.replace(r'^WMO_.*_plume_', 'plume_', regex=True)

RHIZ_MESO_COL = 'rhizaria_total_mean_nb_m3_meso'
if RHIZ_MESO_COL not in zoo_pca_df.columns:
    raise ValueError(f"'{RHIZ_MESO_COL}' not found in {ZOO_DATA_ROOT}/zooplankton_df_for_pca_new.csv - "
                      f"available columns: {list(zoo_pca_df.columns)}")

plume_df_rhiz = pd.merge(
    plume_df_all, zoo_pca_df[['WMO', 'plume_id', RHIZ_MESO_COL]],
    on=['WMO', 'plume_id'], how='left',
)
n_missing_rhiz = plume_df_rhiz[RHIZ_MESO_COL].isna().sum()
if n_missing_rhiz:
    print(f"  [WARNING] {n_missing_rhiz} plume event(s) have no {RHIZ_MESO_COL} value "
          f"(missing from zooplankton_df_for_pca_new.csv or dropped upstream) - their box will "
          f"be skipped on the map.")

# ==================================
# Rhizaria mesopelagic vertical profile (median + bootstrap CI)
# ==================================
profile_df = pd.read_csv(f'{ZOO_DATA_ROOT}/Rhizaria_vertical_profile_median_bootstrapCI.csv')
profile_df = profile_df[profile_df['variable'] == 'Rhizaria_total_mean'].copy()
# Mesopelagic zone only (200-1000 m), matching the surface/mesopelagic split
# used everywhere else in this project (depth_binned > 200 & <= 1000).
profile_meso_df = profile_df[
    (profile_df['depth_binned'] > 200) & (profile_df['depth_binned'] <= 1000)
].sort_values('depth_binned')

# ==================================
# Narrative-ready summary table (basin-scale abundance + mesopelagic profile)
# ==================================
# Compact, directly-citable statistics for the Results-section narrative on
# Rhizaria abundance, built from the EXACT same data drawn in panels a and b
# above (plume_df_rhiz, profile_meso_df) - not re-derived from raw data, so
# it can't silently drift from what the figure actually shows.
summary_rows = []

# --- Panel a: basin-scale, per-plume-event mesopelagic abundance ---
valid_rhiz = plume_df_rhiz.dropna(subset=[RHIZ_MESO_COL])
n_events = len(valid_rhiz)
mean_v = valid_rhiz[RHIZ_MESO_COL].mean()
median_v = valid_rhiz[RHIZ_MESO_COL].median()
std_v = valid_rhiz[RHIZ_MESO_COL].std()
mad_v = (valid_rhiz[RHIZ_MESO_COL] - median_v).abs().median()
cv_pct = (std_v / mean_v * 100) if mean_v else np.nan
robust_cv_pct = (mad_v / median_v * 100) if median_v else np.nan

min_row = valid_rhiz.loc[valid_rhiz[RHIZ_MESO_COL].idxmin()]
max_row = valid_rhiz.loc[valid_rhiz[RHIZ_MESO_COL].idxmax()]
fold_range = (max_row[RHIZ_MESO_COL] / min_row[RHIZ_MESO_COL]) if min_row[RHIZ_MESO_COL] else np.nan

BASIN_CAT = 'Basin-scale (per plume event, mesopelagic)'
summary_rows += [
    {'category': BASIN_CAT, 'metric': 'n_plume_events', 'value': n_events, 'unit': 'count', 'note': ''},
    {'category': BASIN_CAT, 'metric': 'mean', 'value': round(mean_v, 3), 'unit': 'ind/m3', 'note': ''},
    {'category': BASIN_CAT, 'metric': 'median', 'value': round(median_v, 3), 'unit': 'ind/m3', 'note': ''},
    {'category': BASIN_CAT, 'metric': 'std', 'value': round(std_v, 3), 'unit': 'ind/m3', 'note': ''},
    {'category': BASIN_CAT, 'metric': 'min', 'value': round(min_row[RHIZ_MESO_COL], 3), 'unit': 'ind/m3',
     'note': f"WMO_{min_row['WMO']}_{min_row['plume_id']}"},
    {'category': BASIN_CAT, 'metric': 'max', 'value': round(max_row[RHIZ_MESO_COL], 3), 'unit': 'ind/m3',
     'note': f"WMO_{max_row['WMO']}_{max_row['plume_id']}"},
    {'category': BASIN_CAT, 'metric': 'fold_range_max_over_min', 'value': round(fold_range, 2), 'unit': 'ratio', 'note': ''},
    {'category': BASIN_CAT, 'metric': 'CV', 'value': round(cv_pct, 1), 'unit': '%', 'note': 'std / mean'},
    {'category': BASIN_CAT, 'metric': 'robust_CV', 'value': round(robust_cv_pct, 1), 'unit': '%', 'note': 'MAD / median'},
]

# --- Panel b: mesopelagic vertical profile (median + bootstrap CI) ---
PROFILE_CAT = 'Mesopelagic vertical profile (median + bootstrap CI)'
if not profile_meso_df.empty:
    depth_min = int(profile_meso_df['depth_binned'].min())
    depth_max = int(profile_meso_df['depth_binned'].max())
    mean_of_medians = profile_meso_df['median_nb_m3'].mean()
    peak_row = profile_meso_df.loc[profile_meso_df['median_nb_m3'].idxmax()]
    trough_row = profile_meso_df.loc[profile_meso_df['median_nb_m3'].idxmin()]
    ci_width = profile_meso_df['ci_high_nb_m3'] - profile_meso_df['ci_low_nb_m3']
    mean_ci_width = ci_width.mean()
    n_zero_lower_bound = int((profile_meso_df['ci_low_nb_m3'] <= 0).sum())

    summary_rows += [
        {'category': PROFILE_CAT, 'metric': 'depth_range', 'value': f'{depth_min}-{depth_max}', 'unit': 'm',
         'note': f"{len(profile_meso_df)} depth bins, n={int(profile_meso_df['n_plumes'].min())}-"
                 f"{int(profile_meso_df['n_plumes'].max())} plume events per bin"},
        {'category': PROFILE_CAT, 'metric': 'mean_of_depth_medians', 'value': round(mean_of_medians, 3),
         'unit': 'ind/m3', 'note': 'average of the per-depth-bin medians'},
        {'category': PROFILE_CAT, 'metric': 'peak_concentration', 'value': round(peak_row['median_nb_m3'], 3),
         'unit': 'ind/m3', 'note': f"at {int(peak_row['depth_binned'])} m"},
        {'category': PROFILE_CAT, 'metric': 'trough_concentration', 'value': round(trough_row['median_nb_m3'], 3),
         'unit': 'ind/m3', 'note': f"at {int(trough_row['depth_binned'])} m"},
        {'category': PROFILE_CAT, 'metric': 'mean_CI_width', 'value': round(mean_ci_width, 3), 'unit': 'ind/m3',
         'note': 'average (ci_high - ci_low) across meso depth bins'},
        {'category': PROFILE_CAT, 'metric': 'depth_bins_with_CI_touching_zero', 'value': n_zero_lower_bound,
         'unit': 'count', 'note': f'of {len(profile_meso_df)} mesopelagic depth bins'},
    ]
else:
    print("  [WARNING] profile_meso_df is empty - mesopelagic profile summary rows skipped.")

narrative_summary_df = pd.DataFrame(summary_rows)
narrative_summary_path = f'{ZOO_DATA_ROOT}/Rhizaria_results_narrative_summary.csv'
narrative_summary_df.to_csv(narrative_summary_path, index=False)
print(f"\nSaved: {narrative_summary_path}")
print(narrative_summary_df.to_string(index=False))

# ==================================
# Figure
# ==================================
fig = plt.figure(figsize=(28, 12))
gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.4, 1], wspace=0.05)

ax_map = fig.add_subplot(gs[0])
ax_profile = fig.add_subplot(gs[1])

# ==========================
# Panel a - Rhizaria (mesopelagic) map
# ==========================
m = Basemap(llcrnrlon=min_lon + 15, llcrnrlat=min_lat - 10, urcrnrlon=max_lon + 10,
            urcrnrlat=max_lat, resolution='i', projection='lcc', lon_0=0, lat_0=30, ax=ax_map)

def parallel_rotation_deg(m, lon, lat, dlon=0.5):
    """
    Local rotation angle (degrees) of the parallel passing through (lon, lat)
    in the given Basemap projection's (x, y) plane - so text can be aligned
    with the map's local east-west direction at that point instead of the
    plot's horizontal axis.
    """
    x1, y1 = m(lon - dlon, lat)
    x2, y2 = m(lon + dlon, lat)
    return np.degrees(np.arctan2(y2 - y1, x2 - x1))

zone_size = 20
box_dict = dict(facecolor='white', edgecolor='none', pad=3)

zone_labels = [
    ("Atlantic\nOcean", -38, 43),
    ("Norwegian\nSea", -4, 65),
    ("Labrador\nSea", -55, 59),
    ("PAP-SO", -16.5, 46.8),
    ("Irminger\nSea", -35, 63),
    ("Iceland Basin", -18, 62.5),
]

for label, lon, lat in zone_labels:
    x, y = m(lon, lat)
    rot = parallel_rotation_deg(m, lon, lat)
    ax_map.text(x, y, label, fontsize=zone_size, bbox=box_dict,
                ha='center', va='center', color='black', fontstyle='italic',
                rotation=rot, rotation_mode='anchor', zorder=2)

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

cmap = MAP_CMAP
vmin = plume_df_rhiz[RHIZ_MESO_COL].min()
vmax = plume_df_rhiz[RHIZ_MESO_COL].max()
norm = plt.Normalize(vmin=vmin, vmax=vmax)

for idx, row in plume_df_rhiz.iterrows():
    lon1, lon2 = row['longitude_min'], row['longitude_max']
    lat1, lat2 = row['latitude_min'], row['latitude_max']

    if pd.isna(lon1) or pd.isna(lon2) or pd.isna(lat1) or pd.isna(lat2) or pd.isna(row[RHIZ_MESO_COL]):
        # No float positions found for this plume's date window, or no
        # Rhizaria mesopelagic value available - skip drawing its box
        # rather than crash on NaN coordinates/colour.
        print(f"  [SKIP] {row['WMO']}_{row['plume_id']}: missing geographic extent or "
              f"{RHIZ_MESO_COL} value.")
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
                            facecolor=cmap(norm(row[RHIZ_MESO_COL])), alpha=0.7, zorder=4)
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
for spine in cbar.ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor('black')
cbar.set_label(r"Rhizaria mean mesopelagic abundance (ind $\cdot$ m$^{-3}$)", fontsize=size)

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

# ==========================
# Panel b - mesopelagic Rhizaria median + bootstrap-CI vertical profile
# ==========================
ax_profile.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)

ax_profile.fill_betweenx(
    profile_meso_df['depth_binned'], profile_meso_df['ci_low_nb_m3'], profile_meso_df['ci_high_nb_m3'],
    color=PROFILE_COLOR, alpha=0.3, zorder=2,
)
ax_profile.plot(
    profile_meso_df['median_nb_m3'], profile_meso_df['depth_binned'],
    color=PROFILE_COLOR, linewidth=linewidth, zorder=3, label='Median (across plume events)',
)
ax_profile.plot(
    profile_meso_df['ci_low_nb_m3'], profile_meso_df['depth_binned'],
    color=PROFILE_COLOR, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2,
)
ax_profile.plot(
    profile_meso_df['ci_high_nb_m3'], profile_meso_df['depth_binned'],
    color=PROFILE_COLOR, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2,
)

# x axis (ticks, tick labels, title) on TOP
ax_profile.xaxis.tick_top()
ax_profile.xaxis.set_label_position('top')
ax_profile.set_xlabel(r"Rhizaria (total) concentration (ind $\cdot$ m$^{-3}$)", size=size, labelpad=pad)
ax_profile.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)

# y axis (ticks, tick labels, title) on the RIGHT, depth increasing downward
ax_profile.yaxis.set_major_locator(mticker.MultipleLocator(200))
ax_profile.yaxis.tick_right()
ax_profile.yaxis.set_label_position('right')
ax_profile.invert_yaxis()
ax_profile.set_ylabel("Depth (m)", size=size, labelpad=pad)
ax_profile.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w,
                        labelleft=False, labelright=True)

ax_profile.set_ylim(1000, 200)

ax_profile.text(0.03, 0.03, 'b', color='black', fontsize=40, ha='center', va='center',
                 fontfamily='serif', fontweight='bold', transform=ax_profile.transAxes)

# ax_profile.legend(fontsize=size / 1.5, loc='lower right', frameon=True,
#                    facecolor='white', edgecolor='black')

for spine in ax_profile.spines.values():
    spine.set_linewidth(spine_linewidth)

save_path = f'{FIG_ROOT}/Figure_5.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {save_path}")
plt.show()