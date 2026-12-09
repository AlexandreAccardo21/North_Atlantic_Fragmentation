# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S10
# =============================================================================
# Bloom-detection smoothing-window sensitivity for a single float
# (WMO 6990636), reproducing the sweep in
# Diagnostic_bloom_window_literature_thresholds.py (a.k.a.
# bloom_smoothing_sensitivity.py) -- SMOOTHING_WINDOW_DAYS in {5, 8, 15, 24},
# everything else (relative-prominence peak detection, minimum peak
# spacing, overlap-merging, minimum bloom duration) held fixed and
# identical to that script / bloom_detection_and_analysis.py.
#
# One panel per tested window, stacked vertically, each showing the raw
# and smoothed integrated-chlorophyll time series with detected bloom
# windows shaded in green -- exactly the plot_chla_ts() styling used for
# Figure S11 in Figure_S11_S12.py (tick/label sizes, grid, scatter/line
# style, bloom axvspan style, legend, spine width). The only visual
# addition is a text label giving each detected bloom's total duration
# (in days), placed inside its green shaded region.
#
# Data path: identical to Figure_S11_S12.py (NOT the Diagnostic script's
# own DATA_DIR, per instruction) --
# <server>/Data/NPP/uvp6_float_contextual_chl_data.csv
#
# Output: <server>/Figure_S10/Figure_S10.png
# =============================================================================

import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.lines as mlines
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# ==================================
# Config
# ==================================
CHLA_DATA_PATH = (
    f'{FLOAT}/chl_integrated_per_profile.csv'
)

FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

WMO_TARGET = 6990636

# Same candidate windows as Diagnostic_bloom_window_literature_thresholds.py
# / bloom_smoothing_window_sensitivity.py.
WINDOWS_TO_TEST = [5, 8, 15, 24]

# Held fixed across all tested windows, identical to
# bloom_detection_and_analysis.py / the diagnostic script.
PEAK_PROMINENCE_IQR_FRACTION = 0.5
PEAK_MIN_DISTANCE_DAYS = 15
MIN_BLOOM_DURATION_DAYS = 10
MAX_PLAUSIBLE_BLOOM_DURATION_DAYS = 120  # production pipeline's own review flag


# =============================================================================
# Detection logic (identical to Diagnostic_bloom_window_literature_thresholds.py
# / bloom_detection_and_analysis.py), restricted to a single float.
# =============================================================================
def build_daily_series(df_wmo: pd.DataFrame, smoothing_window_days: int):
    raw_series = (
        df_wmo[["date", "int_chl"]]
        .drop_duplicates()
        .dropna()
        .sort_values("date")
        .set_index("date")["int_chl"]
    )
    if raw_series.index.duplicated().any():
        raw_series = raw_series.groupby(level=0).mean()

    if len(raw_series) < 2:
        return None, raw_series

    daily_index = pd.date_range(raw_series.index.min(), raw_series.index.max(), freq="D")
    daily = raw_series.reindex(raw_series.index.union(daily_index)).sort_index()
    daily = daily.interpolate(method="linear", limit_area="inside").reindex(daily_index)

    smoothed = daily.rolling(window=smoothing_window_days, center=True, min_periods=1).mean()

    daily_df = pd.DataFrame({"int_chl_interp": daily, "int_chl_smoothed": smoothed})
    daily_df.index.name = "date"
    daily_df = daily_df.dropna(subset=["int_chl_interp"])
    return daily_df, raw_series


def compute_relative_prominence(smoothed: pd.Series, fraction: float) -> float:
    s = smoothed.dropna()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    return max(iqr * fraction, 1e-6)


def merge_overlapping_runs(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    runs = runs.sort_values("bloom_start").reset_index(drop=True)
    merged = [runs.iloc[0].to_dict()]
    for _, row in runs.iloc[1:].iterrows():
        if row["bloom_start"] <= merged[-1]["bloom_end"]:
            merged[-1]["bloom_end"] = max(merged[-1]["bloom_end"], row["bloom_end"])
        else:
            merged.append(row.to_dict())
    return pd.DataFrame(merged)


def find_bloom_windows(daily_df: pd.DataFrame) -> pd.DataFrame:
    smoothed = daily_df["int_chl_smoothed"].dropna()
    if len(smoothed) < 20:
        return pd.DataFrame(columns=["bloom_start", "bloom_end"])

    values = smoothed.values
    min_prominence = compute_relative_prominence(smoothed, PEAK_PROMINENCE_IQR_FRACTION)
    peaks_idx, props = find_peaks(values, prominence=min_prominence, distance=PEAK_MIN_DISTANCE_DAYS)

    runs = []
    for idx, prom in zip(peaks_idx, props["prominences"]):
        peak_val = values[idx]
        half_level = peak_val - prom / 2
        left = idx
        while left > 0 and values[left] > half_level:
            left -= 1
        right = idx
        while right < len(values) - 1 and values[right] > half_level:
            right += 1
        runs.append({"bloom_start": smoothed.index[left], "bloom_end": smoothed.index[right]})

    return merge_overlapping_runs(pd.DataFrame(runs))


def detect_blooms_for_window(df_wmo: pd.DataFrame, smoothing_window_days: int):
    """Detect bloom windows for one float at one smoothing window, and
    build the (raw + smoothed) time series to plot -- same logic as
    Diagnostic_bloom_window_literature_thresholds.py's
    detect_blooms_with_metrics(), trimmed to what the figure needs
    (duration_days per bloom; magnitude metrics aren't plotted)."""
    daily_df, raw_series = build_daily_series(df_wmo, smoothing_window_days)
    if daily_df is None:
        return None, None

    runs = find_bloom_windows(daily_df)
    if not runs.empty:
        runs["duration_days"] = (runs["bloom_end"] - runs["bloom_start"]).dt.days
        runs = runs[runs["duration_days"] >= MIN_BLOOM_DURATION_DAYS].reset_index(drop=True)
        runs["flag_long_duration"] = runs["duration_days"] > MAX_PLAUSIBLE_BLOOM_DURATION_DAYS

    # int_chla_ts: 'date'/'int_chl' from the true, irregularly-spaced raw
    # profiles; 'int_chl_smoothed' looked up from the daily grid at those
    # same profile dates -- same construction as Figure_S11_S12.py.
    int_chla_ts = raw_series.reset_index()
    int_chla_ts.columns = ["date", "int_chl"]
    int_chla_ts["int_chl_smoothed"] = int_chla_ts["date"].map(daily_df["int_chl_smoothed"])

    return int_chla_ts, runs


# =============================================================================
# Plotting -- same styling as plot_chla_ts() in Figure_S11_S12.py (Figure
# S11 panel), extended with a per-bloom duration-day text label placed
# inside each green shaded bloom window.
# =============================================================================
def plot_chla_ts_window(ax, chla_ts, bloom_periods, window_days, label_size, pad,
                        l, w, remove_xtick_labels=False, show_legend=False):
    ax.tick_params(axis='y', labelsize=label_size, pad=pad, length=l, width=w)
    ax.tick_params(axis='x', labelsize=label_size, pad=pad, length=l, width=w)

    # Hide (but do not clear) x tick labels on non-bottom panels: under
    # sharex=True, ax.set_xticklabels([]) clears the shared date
    # Locator/Formatter for ALL panels (including the bottom one), which is
    # what was causing the bottom panel's dates to disappear too.
    # tick_params(labelbottom=False) only toggles visibility.
    if remove_xtick_labels:
        ax.tick_params(axis='x', labelbottom=False)
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)

    ax.scatter(
        chla_ts['date'],
        chla_ts['int_chl'],
        c='black',
        s=40,
        alpha=0.5,
        label='Raw'
    )

    ax.plot(
        chla_ts['date'],
        chla_ts['int_chl_smoothed'],
        color='black',
        linewidth=2,
        label='Smoothed'
    )

    # --- Add bloom periods, each labelled with its total duration (days) ---
    # x in data coordinates (the bloom's temporal midpoint), y in
    # axes-fraction coordinates (fixed height near the top of the panel),
    # so the label stays inside the visible plot area regardless of the
    # chlorophyll y-range for that panel.
    blended = transforms.blended_transform_factory(ax.transData, ax.transAxes)

    for i, row in enumerate(bloom_periods.itertuples()):
        start = row.bloom_start
        end = row.bloom_end

        # Vertical lines
        ax.axvline(start, color='green', linestyle='--', alpha=0.7)
        ax.axvline(end, color='green', linestyle='--', alpha=0.7)

        # Shaded bloom area
        ax.axvspan(
            start,
            end,
            color='green',
            alpha=0.2
        )

        # Bloom-duration text label, centered in the shaded area
        bloom_mid = start + (end - start) / 2
        ax.text(
            bloom_mid, 0.92, f"{row.duration_days:.0f} d",
            transform=blended,
            color='darkgreen', fontsize=label_size - 3,
            ha='center', va='top', fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='green', alpha=0.85,
                     boxstyle='round,pad=0.25'),
            zorder=5,
        )

    # Smoothing window size, bottom-right of the panel
    ax.text(
        0.97, 0.04, f'Smoothing window = {window_days} d',
        color='black', fontsize=label_size - 2,
        ha='right', va='bottom',
        fontfamily='serif',
        transform=ax.transAxes,
        bbox=dict(facecolor='white', edgecolor='black', alpha=0.85,
                 boxstyle='round,pad=0.3'),
        zorder=6)

    # Legend -- only drawn once, in the first panel (see show_legend below)
    if show_legend:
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

        ax.legend(handles=[raw, smooth, bloom], labelspacing=1, fontsize=15,
                 markerscale=0.5, handletextpad=1, borderpad=1,
                 edgecolor='black', frameon=True, framealpha=1,
                 fancybox=True, shadow=True, loc='upper right')

    for spine in ax.spines.values():
        spine.set_linewidth(2)


# =============================================================================
# 1.  Load chlorophyll data (same renaming convention as Figure_S11_S12.py)
# =============================================================================
chla_df = pd.read_csv(CHLA_DATA_PATH)
chla_df = chla_df.rename(columns={
    "lon": "Longitude",
    "lat": "Latitude",
    "float_wmo": "WMO",
    "sa": "salinity",
    "ct": "conservative_temp",
    "sigma0": "density"
})
chla_df['date'] = pd.to_datetime(chla_df['date'])

df_wmo = chla_df[chla_df['WMO'] == WMO_TARGET].sort_values('date')
if df_wmo.empty:
    raise ValueError(f"No rows found for WMO {WMO_TARGET} in {CHLA_DATA_PATH}")

# =============================================================================
# 2.  Sweep the candidate smoothing windows for this float
# =============================================================================
panel_data = []
for window_days in WINDOWS_TO_TEST:
    int_chla_ts, bloom_periods = detect_blooms_for_window(df_wmo, window_days)
    if int_chla_ts is None:
        print(f"  [WARNING] Not enough data to build a daily series at "
              f"window={window_days} d -- skipping this panel.")
        continue
    if bloom_periods is None or bloom_periods.empty:
        print(f"  [NOTE] No blooms >= {MIN_BLOOM_DURATION_DAYS} d detected at "
              f"window={window_days} d.")
        bloom_periods = pd.DataFrame(columns=['bloom_start', 'bloom_end', 'duration_days'])
    else:
        print(f"  window={window_days} d: {len(bloom_periods)} bloom(s), "
              f"durations (d) = {bloom_periods['duration_days'].tolist()}")
    panel_data.append((window_days, int_chla_ts, bloom_periods))

if not panel_data:
    raise ValueError(f"No usable panels for WMO {WMO_TARGET} across any tested window.")

# =============================================================================
# 3.  Figure -- one panel per tested window (Figure S11 aesthetic settings)
# =============================================================================
# Label settings (identical to Figure_S11_S12.py)
size = 17
pad = 8

# Tick parameters (identical to Figure_S11_S12.py)
l = 8
w = 3

n_panels = len(panel_data)
fig, axes = plt.subplots(n_panels, 1, figsize=(16.3, 4 * n_panels), sharex=True)
if n_panels == 1:
    axes = [axes]

for i, (ax, (window_days, int_chla_ts, bloom_periods)) in enumerate(zip(axes, panel_data)):
    plot_chla_ts_window(
        ax=ax, chla_ts=int_chla_ts, bloom_periods=bloom_periods,
        window_days=window_days, label_size=size, pad=pad, l=l, w=w,
        remove_xtick_labels=(i != n_panels - 1),
        show_legend=(i == 0))

# WMO id, centered above the first (top) panel only.
axes[0].set_title(f'WMO {WMO_TARGET}', fontsize=23, fontfamily='serif',
                  fontstyle='italic', color='black', pad=12)

# One common, vertically-centered y-axis title for the whole figure,
# instead of repeating it on every panel.
fig.text(0.02, 0.5, 'Integrated Chlorophyll-a ($mg$.$m^{-2}$)',
         fontsize=size, rotation='vertical', va='center', ha='center')

plt.tight_layout(rect=[0.03, 0, 1, 1])

save_path = f'{FIG_ROOT}/Figure_S10.png'
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {save_path}")

plt.show()