# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S4
# =============================================================================
# Schematic illustration of the bulk sinking-speed (SV) method implemented
# in Plumes_peak_timing.py, using REAL data from WMO_2903794_plume_1 (the
# plume event described as an example in the main text).
#
# THIS VERSION fixes a real numerical mismatch found by the user: an earlier
# draft derived its own ad hoc depth bins/peak-timing procedure from the raw
# per-float UVP CSV and got SV = 35.72 m/d, vs. SV_m_d = 27.874796216455948
# in the pipeline's own WMO_2903794_plume_1_sv.csv. Root causes, found by
# comparing line-by-line against Plumes_peak_timing.py:
#
#   1. WRONG INPUT DATA. Plumes_peak_timing.py's peak-timing step does NOT
#      read the raw per-float UVP CSV -- it reads the plume-event CSV
#      itself ({PLUME_DF_FOLDER}/{plume_id}.csv), pre-filtered to
#      Pressure <= 1000 dbar and distance_from_bottom > DIST_THRESHOLD
#      (100). The earlier draft instead re-derived a date-window subset of
#      the raw per-float CSV, which is a different (and differently
#      filtered) set of profiles. Fixed: this version loads and filters
#      the plume-event CSV exactly as Plumes_peak_timing.py's main loop
#      does, and uses that as the sole analysis input.
#   2. WRONG DEPTH BINS. extract_peak_timing_robust() bins depth with
#      edges = range(0, max_depth, 50) starting at 0 dbar, giving bin
#      centres at 25, 75, 125, 175, 225, ... m. The earlier draft used
#      manually chosen +/-25 m windows centred on round hundreds (100,
#      200, ...), which are offset by 25 m from the real bins and do not
#      correspond to the same sets of profiles/peaks at all. Fixed: this
#      version reproduces pd.cut(bins=range(0, max_depth, 50)) exactly.
#   3. MISSING GAUSSIAN PRE-SMOOTHING. extract_peak_timing_robust() applies
#      gaussian_filter1d(..., sigma=1) to each size class's depth-layer
#      time series BEFORE the 5-point moving average. The earlier draft
#      skipped this step. Fixed: gaussian_filter1d(sigma=1) is now applied
#      identically.
#   4. MISSING SIZE CLASS / SUPPORT FILTER. extract_peak_timing_robust()
#      uses 11 size classes (203-2050 um, INCLUDING NP_Size_2050,
#      2050-2580 um) for peak detection, and only keeps a depth layer if
#      >= MIN_SIZE_CLASSES_PER_LAYER (4 of 11) size classes produced a
#      usable peak there. The earlier draft used only 10 classes and a
#      looser >=2 threshold. Fixed: both now match exactly.
#
# extract_peak_timing_robust() and robust_weighted_sinking_speed() below
# are reproduced verbatim from Plumes_peak_timing.py (only the unused
# Gaussian-curve-fit fallback and file I/O are dropped, since
# peak_timing_final always resolves to the moving-average peak
# (peak_timing_max) regardless -- see Plumes_peak_timing.py's own
# docstring). Running these functions on the same input the real pipeline
# uses should reproduce SV_m_d in WMO_2903794_plume_1_sv.csv to numerical
# precision; the printed SV is worth checking against that CSV directly.
#
# Panel a: for readability, only every ~200 m (surface to 1000 m) is shown
#   as a concentration-vs-time series -- the mean across the same 10-11
#   size classes used for peak detection, at the ACTUAL surviving depth
#   bins closest to 200/400/600/800/1000 m (bin centres are offset from
#   round hundreds, e.g. ~175 or ~225 m, not exactly 200 m -- the closest
#   surviving bin is used and its true centre is shown in the title).
# Panel b: ALL surviving depth layers (after the MIN_SIZE_CLASSES_PER_LAYER
#   filter) are plotted as peak_timing_mean vs. depth, with x-axis error
#   bars = peak_timing_std (std of the per-size-class peak times at that
#   layer) -- the same points/weights entering robust_weighted_sinking_speed().
#   The regression line spans the full plotted depth range, matching
#   plot_tot_part_abun_weighted()'s / plot_diagnostic()'s own
#   y_calc/x_fit_calc convention in Figure_2.py / Plumes_peak_timing.py.
#
# Aesthetic settings (label/tick sizes, spine widths, subplot index style,
# legend styling) match Figure_1.py exactly; panel-b marker/line styling
# and legend labels match Figure_2.py's plot_tot_part_abun_weighted().
#
# Output: <server>/Figure_S4/Figure_S4.png
# =============================================================================

import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# ==================================
# Config
# ==================================
FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

# Same plume-event folder Plumes_peak_timing.py's main loop reads from
# (FOLDER_PATH there) and Figure_2.py reads plume_df from (PLUME_DF_FOLDER).
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

WMO_TARGET = '2903794'
PLUME_ID = 'WMO_2903794_plume_1'

# --- Parameters copied verbatim from Plumes_peak_timing.py ---
DIST_THRESHOLD = 100             # distance_from_bottom filter
DEPTH_BIN_WIDTH = 50
MIN_SIZE_CLASSES_PER_LAYER = 4   # out of 11; layers with less support are dropped
WEIGHT_CAP_PERCENTILE = 90       # winsorise WLS weights above this percentile

# --- Plume-level acceptance gates (retained_for_frag_rates), copied
#     verbatim from Plumes_peak_timing.py's main loop ---
MIN_R2_PLUME = 0.2       # statistical acceptance gate: R2_wls >= MIN_R2_PLUME
MIN_LAYERS_PLUME = 5     # statistical acceptance gate: n_layers >= MIN_LAYERS_PLUME

# Same 11 size classes (203-2050 um incl. NP_Size_2050) used by
# extract_peak_timing_robust() for peak detection -- NOT the 10-panel
# subset plot_diagnostic() uses only for its own display grid.
SIZE_CLASSES = [
    ('NP_Size_203', '203–256 µm'), ('NP_Size_256', '256–323 µm'),
    ('NP_Size_323', '323–406 µm'), ('NP_Size_406', '406–512 µm'),
    ('NP_Size_512', '512–645 µm'), ('NP_Size_645', '645–813 µm'),
    ('NP_Size_813', '813–1020 µm'), ('NP_Size_1020', '1020–1290 µm'),
    ('NP_Size_1290', '1290–1630 µm'), ('NP_Size_1630', '1630–2050 µm'),
    ('NP_Size_2050', '2050–2580 µm'),
]

# Nominal target depths for panel a's thinned-out display (nearest
# surviving bin to each of these is used).
PANEL_A_TARGET_DEPTHS = [200, 400, 600, 800, 1000]

# ==================================
# Aesthetic settings (matched to Figure_1.py exactly)
# ==================================
size = 30
l, w, pad = 10, 2, 10
spine_linewidth = 2
legend_fontsize = 18
LINE_COLOR = 'red'


# =============================================================================
# Core functions, reproduced from Plumes_peak_timing.py
# =============================================================================
def mean_depth_from_layer(layer_label):
    try:
        start, end = [int(s.replace(' m', '')) for s in layer_label.split('–')]
        return (start + end) / 2
    except Exception:
        return np.nan


def extract_peak_timing_robust(df, depth_bin_width=DEPTH_BIN_WIDTH):
    """
    Reproduced from Plumes_peak_timing.py. Same peak-detection logic: for
    each size class and each 50-m depth layer (bin edges starting at 0
    dbar), a 5-point moving average of the gaussian-smoothed (sigma=1)
    time series gives the peak timing. A depth layer only survives if
    >= MIN_SIZE_CLASSES_PER_LAYER size classes contributed a valid peak.
    Returns (peak_timings_df, timing_stats), exactly as in the original.
    """
    df = df.copy()
    max_depth = df['Pressure [dbar]'].max()
    bin_edges = list(range(0, int(np.ceil(max_depth / depth_bin_width)) * depth_bin_width + depth_bin_width, depth_bin_width))
    labels = [f"{bin_edges[i]}–{bin_edges[i + 1]} m" for i in range(len(bin_edges) - 1)]
    df['Depth_layer'] = pd.cut(df['Pressure [dbar]'], bins=bin_edges, labels=labels, include_lowest=True, right=True).astype(str)
    df['date'] = pd.to_datetime(df['date'])

    peak_info_list = []
    base_columns = ['WMO', 'date', 'Profile', 'Pressure [dbar]', 'Depth_layer']

    for col_name, label in SIZE_CLASSES:
        if col_name not in df.columns:
            continue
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
            y_smooth = gaussian_filter1d(np.nan_to_num(y_data, nan=np.nanmean(y_data)), sigma=1)

            peak_time_max = None
            if len(y_smooth) >= 5:
                window_avgs = np.convolve(y_smooth, np.ones(5) / 5, mode='valid')
                max_window_start = np.argmax(window_avgs)
                peak_time_max = x_dates.iloc[max_window_start + 2]

            if peak_time_max is not None:
                peak_info_list.append({
                    'WMO': data['WMO'].iloc[0], 'Depth_layer': layer, 'size_class': label,
                    'peak_timing_max': peak_time_max,
                })

    peak_timings_df = pd.DataFrame(peak_info_list)
    if peak_timings_df.empty:
        return peak_timings_df, pd.DataFrame()

    peak_timings_df['mean_depth'] = peak_timings_df['Depth_layer'].apply(mean_depth_from_layer).astype(int)
    # peak_timing_final always resolves to peak_timing_max (the backward-jump
    # exclusion / gaussian-fit fallback were removed upstream -- see
    # Plumes_peak_timing.py's own module docstring).
    peak_timings_df['peak_timing_final'] = pd.to_datetime(peak_timings_df['peak_timing_max']).dt.floor('s')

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
    """Reproduced from Plumes_peak_timing.py. WLS regression of
    -mean_depth vs. peak_timing_mean, weights = 1/peak_timing_std^2
    (winsorised at the given percentile). SV_wls = -slope."""
    peak_data = timing_stats.dropna(subset=['peak_timing_mean', 'peak_timing_std']).copy()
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

    out.update(SV_wls=sv_wls, SE_wls=se_wls, R2_wls=r2_wls,
               Slope_sv=slope_wls, Intercept_sv=intercept_wls)
    return out


def moving_average_peak(dates, values, window=5):
    """Illustrative-only helper for panel a's displayed curve (mean
    concentration across size classes) -- NOT used for the peak-timing
    regression itself (that comes from extract_peak_timing_robust() /
    robust_weighted_sinking_speed() above, run on a per-size-class basis)."""
    if len(values) < window:
        return dates, values, dates[np.argmax(values)] if len(values) else None
    y_smooth = gaussian_filter1d(np.nan_to_num(values, nan=np.nanmean(values)), sigma=1)
    window_avgs = np.convolve(y_smooth, np.ones(window) / window, mode='valid')
    max_window_start = np.argmax(window_avgs)
    peak_date = dates[max_window_start + window // 2]
    smoothed_dates = dates[window // 2: len(values) - window // 2]
    return smoothed_dates, window_avgs, peak_date


# =============================================================================
# Load the plume-event CSV -- the SAME input Plumes_peak_timing.py's main
# loop uses for this plume (NOT the raw per-float UVP CSV), filtered
# exactly the same way (Pressure <= 1000 dbar, distance_from_bottom > 100).
# =============================================================================
plume_event_path = os.path.join(PLUME_DF_FOLDER, f'{PLUME_ID}.csv')
if not os.path.exists(plume_event_path):
    raise FileNotFoundError(
        f"Plume event file not found: {plume_event_path} -- check PLUME_DF_FOLDER/"
        "PLUME_ID match your directory layout (same folder Plumes_peak_timing.py reads from).")

df_plume = pd.read_csv(plume_event_path)
df_plume = df_plume.rename(columns={'Pressure_dbar': 'Pressure [dbar]'})
df_plume['date'] = pd.to_datetime(df_plume['date'])

if 'WMO' not in df_plume.columns:
    df_plume['WMO'] = WMO_TARGET
df_plume['WMO'] = df_plume['WMO'].astype(str)

if 'Profile' not in df_plume.columns:
    # Fallback only if the plume-event CSV doesn't carry its own Profile
    # column -- groups identically to grouping by date alone.
    df_plume['Profile'] = df_plume['date']

if 'distance_from_bottom' in df_plume.columns:
    n_before = len(df_plume)
    df_plume = df_plume[df_plume['distance_from_bottom'] > DIST_THRESHOLD]
    print(f"distance_from_bottom filter: {n_before} -> {len(df_plume)} rows")
else:
    print("[WARNING] 'distance_from_bottom' column not found in plume-event CSV -- "
          "skipping that filter (matches Plumes_peak_timing.py only if this column "
          "was genuinely absent upstream, otherwise SV may still differ slightly).")

df_plume = df_plume[df_plume['Pressure [dbar]'] <= 1000]
if df_plume.empty:
    raise ValueError(f"No usable rows left in {plume_event_path} after filtering.")

PLUME_START_DATE = df_plume['date'].min()
PLUME_END_DATE = df_plume['date'].max()
print(f"Plume window for {PLUME_ID}: {PLUME_START_DATE.date()} to {PLUME_END_DATE.date()}")

# =============================================================================
# Run the real peak-timing / bulk sinking-speed pipeline
# =============================================================================
peak_timings_df, timing_stats = extract_peak_timing_robust(df_plume)
if timing_stats.empty:
    raise ValueError("No depth layers survived the MIN_SIZE_CLASSES_PER_LAYER filter -- "
                      "check that df_plume actually contains the expected NP_Size_* columns.")

reg = robust_weighted_sinking_speed(timing_stats)
SV_m_d = reg['SV_wls']

# =============================================================================
# Print every selective/threshold parameter used in the Methods paragraph
# ("Estimation of individual plume bulk sinking speed"), alongside the
# figure, so the two can be checked against each other directly.
# =============================================================================
print("\n" + "=" * 70)
print(f"METHODS PARAMETERS USED -- {PLUME_ID}")
print("=" * 70)
print(f"Seafloor-proximity filter (distance_from_bottom > DIST_THRESHOLD): "
      f"{DIST_THRESHOLD} m")
print(f"  [CHECK] Methods text currently says 'less than 1000 m above the "
      f"seafloor' -- the code filters at {DIST_THRESHOLD} m, not 1000 m. "
      f"Confirm which is correct and make the text and code agree.")
print(f"Depth bin width: {DEPTH_BIN_WIDTH} m")
print(f"Number of size classes used for peak detection: {len(SIZE_CLASSES)} "
      f"({SIZE_CLASSES[0][1].split('–')[0]}–{SIZE_CLASSES[-1][1].split('–')[1]})")
print("Peak-detection smoothing: 1D Gaussian filter, sigma = 1 profile interval")
print("Peak-detection window: 5-point moving average (maximum of the smoothed window)")
print(f"Minimum size-class support per depth layer (of {len(SIZE_CLASSES)}): "
      f"{MIN_SIZE_CLASSES_PER_LAYER}")
print(f"WLS weight winsorisation cap: {WEIGHT_CAP_PERCENTILE}th percentile "
      f"of 1/variance weights")
print(f"  [NOTE] This winsorisation cap is not currently described in the "
      f"Methods text ('weighting data points inversely by their variance') "
      f"-- add a sentence if you want the text to fully match the code.")
print(f"Depth filter applied to input data: Pressure <= 1000 dbar")
print("-" * 70)
print(f"n_size_classes range at surviving depth layers: "
      f"{int(timing_stats['n_size_classes'].min())}"
      f"-{int(timing_stats['n_size_classes'].max())} (of {len(SIZE_CLASSES)})")
print(f"n_layers retained for WLS regression: {reg['n_layers']}")
print(f"WLS slope (Slope_sv): {reg['Slope_sv']:.6f}")
print(f"WLS intercept (Intercept_sv): {reg['Intercept_sv']:.6f}")
print(f"Bulk sinking speed (SV_wls, W_bblUVP): {SV_m_d:.6f} m/d")
print(f"Standard error of SV (SE_wls): {reg['SE_wls']:.6f} m/d")
print(f"R2 of WLS regression (R2_wls): {reg['R2_wls']:.6f}")
print("=" * 70)
print("Compare SV_wls/SE_wls/R2_wls directly against "
      f"{PLUME_DF_FOLDER}/peak_timings/{PLUME_ID}_sv.csv")

# =============================================================================
# Plume-level acceptance gates (retained_for_frag_rates in
# Plumes_peak_timing.py's main loop) -- print this plume's actual value
# against each threshold, as "X > Y (passed/FAILED)".
# =============================================================================
r2_val = reg['R2_wls']
n_layers_val = reg['n_layers']
sv_val = reg['SV_wls']

r2_pass = pd.notna(r2_val) and r2_val >= MIN_R2_PLUME
layers_pass = n_layers_val >= MIN_LAYERS_PLUME
wbbl_pass = pd.notna(sv_val) and sv_val > 0
accepted = r2_pass and layers_pass
retained_for_frag_rates = accepted and wbbl_pass

print("\n" + "=" * 70)
print(f"PLUME ACCEPTANCE GATES -- {PLUME_ID}")
print("=" * 70)
print(f"R2_wls:    {r2_val:.3f} > {MIN_R2_PLUME:.2f}   "
      f"({'passed' if r2_pass else 'FAILED'})")
print(f"n_layers:  {n_layers_val} > {MIN_LAYERS_PLUME}   "
      f"({'passed' if layers_pass else 'FAILED'})")
print(f"SV_wls:    {sv_val:.3f} > 0   "
      f"({'passed' if wbbl_pass else 'FAILED'})   [wbbl_positive]")
print("-" * 70)
print(f"accepted (R2 gate AND n_layers gate): {accepted}")
print(f"retained_for_frag_rates (accepted AND wbbl_positive): {retained_for_frag_rates}")
print("=" * 70)

# ==================================
# Panel a: illustrative mean-concentration-vs-time curve at the surviving
# depth layers closest to 200/400/600/800/1000 m.
# ==================================
surviving_depths = sorted(timing_stats['mean_depth'].unique())
panel_a_depths = sorted({
    min(surviving_depths, key=lambda d: abs(d - target))
    for target in PANEL_A_TARGET_DEPTHS
})

size_class_cols = [c for c, _ in SIZE_CLASSES if c in df_plume.columns]

# Re-derive the same Depth_layer bins used inside extract_peak_timing_robust,
# so panel a's display curve uses IDENTICAL bin edges to the regression.
max_depth = df_plume['Pressure [dbar]'].max()
bin_edges = list(range(0, int(np.ceil(max_depth / DEPTH_BIN_WIDTH)) * DEPTH_BIN_WIDTH + DEPTH_BIN_WIDTH, DEPTH_BIN_WIDTH))
bin_labels = [f"{bin_edges[i]}–{bin_edges[i + 1]} m" for i in range(len(bin_edges) - 1)]
df_plume['Depth_layer'] = pd.cut(df_plume['Pressure [dbar]'], bins=bin_edges, labels=bin_labels,
                                  include_lowest=True, right=True).astype(str)
df_plume['mean_depth_layer'] = df_plume['Depth_layer'].apply(mean_depth_from_layer)
df_plume['mean_conc_per_L'] = df_plume[size_class_cols].mean(axis=1)

panel_a_results = []
for depth_mid in panel_a_depths:
    layer_df = df_plume[df_plume['mean_depth_layer'] == depth_mid].dropna(subset=['mean_conc_per_L'])
    if layer_df.empty:
        continue
    profile_df = layer_df.groupby('date', as_index=False)['mean_conc_per_L'].mean().sort_values('date')
    raw_dates = profile_df['date'].values
    raw_vals = profile_df['mean_conc_per_L'].values
    smooth_dates, smooth_vals, peak_date_avg = moving_average_peak(raw_dates, raw_vals, window=5)
    panel_a_results.append({
        'depth': depth_mid, 'raw_dates': raw_dates, 'raw_vals': raw_vals,
        'smooth_dates': smooth_dates, 'smooth_vals': smooth_vals, 'peak_date': peak_date_avg,
    })

# ==================================
# Panel b data: ALL surviving depth layers used in the WLS regression.
# ==================================
timing_stats_valid = timing_stats.dropna(subset=['peak_timing_mean', 'peak_timing_std']).copy()
timing_stats_valid['peak_timing_std_td'] = pd.to_timedelta(timing_stats_valid['peak_timing_std'])
peak_days_num = mdates.date2num(timing_stats_valid['peak_timing_mean'])
depths_arr = timing_stats_valid['mean_depth'].values.astype(float)
peak_std_days = (timing_stats_valid['peak_timing_std_td'].dt.total_seconds() / 86400).values
peak_std_days = np.maximum(peak_std_days, 1e-6)

# Regression line spans the FULL plotted depth range, solved back for time
# from reg['Slope_sv']/reg['Intercept_sv'] (fit of y=-depth vs. time, the
# exact convention robust_weighted_sinking_speed() uses) -- matching
# plot_tot_part_abun_weighted()'s y_calc/x_fit_calc convention in
# Figure_2.py, rather than being clipped tightly around the data points.
depth_axis_max = depths_arr.max() + 40
depth_axis_min = depths_arr.min() - 60
depth_fit = np.linspace(depth_axis_min, depth_axis_max, 200)
y_calc = -depth_fit  # regression convention: y = -depth
t_fit = (y_calc - reg['Intercept_sv']) / reg['Slope_sv']

# ==================================
# Figure
# ==================================
n_layers_plotted = len(panel_a_results)
fig = plt.figure(figsize=(20, 3.2 * n_layers_plotted + 2))
gs = fig.add_gridspec(n_layers_plotted, 2, width_ratios=[1, 1.1], hspace=0.55, wspace=0.4)

left_axes = [fig.add_subplot(gs[i, 0]) for i in range(n_layers_plotted)]
right_ax = fig.add_subplot(gs[:, 1])

for i, (ax, res) in enumerate(zip(left_axes, panel_a_results)):
    ax.scatter(res['raw_dates'], res['raw_vals'], color='grey', alpha=0.5, s=40, zorder=2,
               label='Raw' if i == 0 else None)
    ax.plot(res['smooth_dates'], res['smooth_vals'], color=LINE_COLOR, linewidth=3, zorder=3,
            label='5-pt moving avg. (fit)' if i == 0 else None)
    ax.axvline(res['peak_date'], color='black', linestyle='--', linewidth=3, zorder=4)

    ax.set_title(f"{res['depth']:.0f} m",
                 fontsize=size * 0.5, pad=8)
    ax.set_ylabel(r"Conc. (#.L$^{-1}$)", fontsize=size * 0.55, labelpad=pad)
    ax.tick_params(axis='both', labelsize=size * 0.45, pad=pad / 2, length=l * 0.6, width=w)
    ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)

    for spine in ax.spines.values():
        spine.set_linewidth(spine_linewidth)
        spine.set_edgecolor('black')

    if i == n_layers_plotted - 1:
        ax.set_xlabel('Date', fontsize=size * 0.6, labelpad=pad)
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    else:
        ax.tick_params(axis='x', labelbottom=False)

left_axes[0].legend(fontsize=legend_fontsize * 0.65, ncol=1, labelspacing=0.8, borderpad=0.9,
                     frameon=True, loc='upper right', edgecolor='black', fancybox=True,
                     framealpha=1, handlelength=1.5, handletextpad=0.8)

# ==================================
# Right panel (b): depth vs. peak timing + WLS regression -- ALL surviving
# depth layers, red open-circle markers with xerr = peak_timing_std, WLS
# line/legend styled exactly as Figure_2.py's plot_tot_part_abun_weighted().
# ==================================
wls_line, = right_ax.plot(t_fit, depth_fit, color=LINE_COLOR, linewidth=3, alpha=0.7, zorder=3,
                           label=r'WLS Regression')

slope = plt.matplotlib.lines.Line2D(
    [], [], color='none', label=fr"Slope ($W_{{bbl}}$) = {float(SV_m_d):.2f} m $d^{{-1}}$")

r2_handle = plt.matplotlib.lines.Line2D(
    [], [], color='none', label=fr'$R^2$ = {reg["R2_wls"]:.2f}')

peak_handle = right_ax.errorbar(
    x=peak_days_num, y=depths_arr, xerr=peak_std_days,
    fmt='o', markersize=10, alpha=0.7, mfc='none', mec='red', ecolor='red',
    elinewidth=1.5, capsize=0, zorder=4, label='Peak timing (± SD)')

right_ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
right_ax.xaxis_date()
right_ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=8))
right_ax.set_xlim(min(t_fit.min(), (peak_days_num - peak_std_days).min() - 1),
                   max(t_fit.max(), (peak_days_num + peak_std_days).max() + 1))
right_ax.set_ylim(depth_axis_max, depth_axis_min)  # inverted: deepest at bottom

right_ax.set_xlabel('Date', fontsize=size, labelpad=pad)
right_ax.set_ylabel('Depth (m)', fontsize=size, labelpad=pad)
right_ax.tick_params(axis='both', labelsize=size * 0.7, pad=pad, length=l, width=w)
plt.setp(right_ax.get_xticklabels(), rotation=30, ha='right')

right_ax.legend(handles=[peak_handle, wls_line, slope, r2_handle],
                 fontsize=legend_fontsize, ncol=1, labelspacing=1.25, borderpad=0.75,
                 frameon=True, loc='upper right', bbox_to_anchor=(1, 0.9),
                 edgecolor='black', fancybox=True,
                 framealpha=1, handlelength=1.5, handletextpad=1)

right_ax.grid(True, linestyle='--', linewidth=1, alpha=0.5)

for spine in right_ax.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor('black')

# Subplot indices
fig.text(0.1, 0.9, "a", color='black', fontsize=size, ha='center', va='center',
          fontfamily='serif', fontweight='bold')
fig.text(0.55, 0.9, "b", color='black', fontsize=size, ha='center', va='center',
          fontfamily='serif', fontweight='bold')

save_path = f'{FIG_ROOT}/Figure_S4.png'
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {save_path}")

plt.show()