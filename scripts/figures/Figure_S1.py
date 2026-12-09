# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S1
# =============================================================================
# Standalone North Atlantic BGC-Argo float-trajectory map, spun out of
# Figure_S6_S7.py's create_chla_map() (Figure S7). Same basemap projection,
# region labels, coastline/parallel/meridian styling, and spine formatting --
# but stripped down to ONLY the float trajectories, each colored by its own
# WMO identifier (11 floats, tab20 colormap) with a per-float legend, and
# with no bloom boxes, no chlorophyll-linked colorbar, and no chlorophyll
# data loaded at all.
#
# Output: <server>/Figure_S1/Figure_S1.png
# =============================================================================

import os

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from mpl_toolkits.basemap import Basemap

# ==================================
# Config
# ==================================
FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

FLOAT_DATA_CSV = f'{FLOAT}/float_positions.csv'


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


def create_trajectory_map(ax, min_lon, min_lat, max_lon, max_lat, floats_df):
    """
    Same aesthetic settings as Figure_S6_S7.py's create_chla_map(): basemap
    extent/projection, region text labels, coastlines, parallels/meridians,
    spine width/color -- but ONLY float trajectories, each colored by its
    own WMO identifier (tab20 colormap) with a per-float legend; no bloom
    boxes, no chlorophyll colormap/colorbar.
    """
    m = Basemap(llcrnrlon=min_lon + 15, llcrnrlat=min_lat - 10,
                urcrnrlon=max_lon + 10, urcrnrlat=max_lat, resolution='i',
                projection='lcc', lon_0=0, lat_0=30)

    # --- Add Background Map Text (identical to Figure S7) ---
    zone_size = 20
    # box_dict = dict(facecolor='white', edgecolor='none', pad=3)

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
        ax_map.text(x, y, label, fontsize=zone_size,
                    ha='center', va='center', color='black', fontstyle='italic',
                    rotation=rot, rotation_mode='anchor', zorder=4,
                    path_effects=[pe.withStroke(linewidth=3, foreground='white')])

    # --- Float trajectories: one distinct color per WMO float identifier.
    # 11 floats -> tab20's first 11 colors give good pairwise separation
    # without repeats (tab10 would only supply 10 distinct colors).
    floats = sorted(floats_df['WMO'].unique())
    n_floats = len(floats)
    cmap_wmo = plt.cm.tab20
    float_colors = {wmo: cmap_wmo(i / max(n_floats - 1, 1)) for i, wmo in enumerate(floats)}

    traj_handles = []
    for wmo in floats:
        float_df = floats_df[floats_df['WMO'] == wmo]
        sorted_float_pos = float_df.sort_values(by='date')
        trajectory_lons = sorted_float_pos['Longitude'].values
        trajectory_lats = sorted_float_pos['Latitude'].values
        x_traj, y_traj = m(trajectory_lons, trajectory_lats)

        color = float_colors[wmo]
        m.plot(x_traj, y_traj, color=color, label=wmo, linestyle='-',
               linewidth=3, zorder=3, alpha=1)
        traj_handles.append(
            mlines.Line2D([], [], color=color, alpha=1, linestyle='-',
                          linewidth=4, label=wmo)
        )

    # Draw parallels and meridians with larger tick labels (identical to Figure S7)
    parallels = np.arange(round(min_lat - 10), round(max_lat + 5), 5)
    meridians = np.arange(round(min_lon - 10), round(max_lon + 10), 10)

    m.drawcoastlines(linewidth=1)
    m.fillcontinents(color='#bdbdbd', lake_color='white')
    m.drawparallels(parallels, labels=[True, False, False, False], fontsize=20,
                     dashes=[10, 10], textcolor='black', color='grey', linewidth=1, zorder=1)
    m.drawmeridians(meridians, labels=[False, False, True, False], fontsize=20,
                     dashes=[10, 10], textcolor='black', color='grey', linewidth=1, zorder=1)

    # Frame width (identical to Figure S7)
    spine_linewidth = 2
    for spine in ax.spines.values():
        spine.set_linewidth(spine_linewidth)
        spine.set_edgecolor("black")

    # Legend: one entry per WMO float (11 floats), matching each
    # trajectory's own color. Laid out over 3 columns so 11 entries stay
    # compact rather than stretching into a tall single column; font size
    # trimmed slightly from the single-entry legend used elsewhere in this
    # figure family, to keep the box a reasonable size with 11 labels.
    ax.legend(handles=traj_handles, title='BGC-Argo floats (WMO)', title_fontsize=17,
              fontsize=14, labelspacing=0.8, markerscale=1, borderpad=0.75,
              frameon=True, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 0),
              edgecolor='black', handletextpad=1, handlelength=1.5,
              fancybox=True, shadow=False, framealpha=1)


# ===============================
# Import BGC-Argo float trajectory data
# ===============================
floats_df = pd.read_csv(FLOAT_DATA_CSV)
floats_df = floats_df.rename(columns={
    "PLATFORM_NUMBER": "WMO",
    "JULD": "date",
    "LONGITUDE": "Longitude",
    "LATITUDE": "Latitude",
})

floats_df['date'] = pd.to_datetime(floats_df['date']).dt.floor('d')
floats_df = floats_df[['WMO', 'date', 'Longitude', 'Latitude']].drop_duplicates()
floats_df['WMO'] = floats_df['WMO'].astype(str)

min_lat = floats_df['Latitude'].min()
max_lat = floats_df['Latitude'].max()
min_lon = floats_df['Longitude'].min()
max_lon = floats_df['Longitude'].max()

# ==================================
# Figure
# ==================================
fig_s1, ax_map = plt.subplots(figsize=(16.3, 14))

create_trajectory_map(ax_map, min_lon=min_lon, min_lat=min_lat,
                       max_lon=max_lon, max_lat=max_lat, floats_df=floats_df)

save_path = f'{FIG_ROOT}/Figure_S1.png'
fig_s1.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {save_path}")

plt.show()