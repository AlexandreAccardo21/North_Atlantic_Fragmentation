# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Initialization_rates.py
#
# STEP 2 of the pipeline - run after Plumes_peak_timing.py.
#
# Pre-compute all quantities needed for the fragmentation-rate calculation.
# Methods adapted from Briggs et al. (2020).
#
# Large-particle pool  -> UVP6 size-fractionated particle counts
# Small-particle pool  -> float optical backscattering (bbs)
# =============================================================================

# Import the helper-function module
import Frag_functions as frag_func

# Standard library
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import interp1d
import warnings

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


# =============================================================================
# 0.  Configuration
#
# Same PROJECT_ROOT convention as Plumes_peak_timing.py, so this script reads
# that script's outputs with no path translation needed.
# =============================================================================

PROJECT_ROOT = ROOT  # repository root (see config.py)

# Folder containing quality-controlled plume PNGs (written by Plumes_peak_timing.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'

# Folder containing per-plume CSV files exported by the UVP processing pipeline
# (also where Plumes_peak_timing.py writes peak_timings/{plume_id}_sv.csv)
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

# Float-level raw data inputs
BBP_DATA_TEMPLATE = f'{RAW}/BBP_data/new_BBP_data_WMO_{{wmo}}.csv'
FLOAT_CORE_DATA = f'{FLOAT}/float_positions.csv'

# Output directories (figures and data) - read by Fragmentation_rates.py
FIG_ROOT = f'{OUT}/analysis_figures'
DATA_ROOT = f'{FRAG}'

# Backscattering efficiency factor used to convert particle cross-sectional
# area to an optical backscattering coefficient (dimensionless).
# Value from Briggs et al. (2020) and references therein (Mie theory estimate
# for randomly oriented non-spherical particles).
BBP_CONSTANT = 0.024

# Depth-bin width [m] used throughout
DEPTH_BIN_WIDTH = 50

# Martin-curve reference depth [m] (comment #37/#39 - see revision note above)
MARTIN_Z0 = 200

# Minimum distance from the seafloor [m] a measurement must have to be kept.
# Rows closer to the bottom than this are excluded before any downstream
# processing, to avoid bottom-interaction/resuspension artifacts
# contaminating the large-particle signal in the deepest bins. Chosen after
# running Diagnostic_bottom_distance_filter_impact.py: at 1000 m, basin-wide
# row loss is a modest 4.1% (concentrated in the 600-1000 m layer, as
# expected for a resuspension effect: 2.9% / 5.0% / 9.3% / 11.5% loss in the
# 200-400 / 400-600 / 600-800 / 800-1000 m bins respectively), no plume loses
# an entire depth bin, and only 3 of 17 plumes lose a non-trivial fraction of
# rows (WMO_4903740_plume_3: 26.4%, WMO_1902637_plume_2: 23.2%,
# WMO_1902695_plume_1: 16.6%; all others <5%, 7 of them 0%).
MIN_DIST_FROM_BOTTOM = 1000

# Temporal-bin edges [days relative to the plume peak] and their labels.
BIN_EDGES = [-25, -15, -5, 5, 15, 25]
BIN_LABELS = ['t-25:t-15', 't-15:t-5', 't-5:t+5', 't+5:t+15', 't+15:t+25']

# Center offset (days) for each temporal bin, used to pin the representative
# date of each bin to its midpoint.
TEMPORAL_BIN_TO_CENTER = {
    't-25:t-15': -20,
    't-15:t-5': -10,
    't-5:t+5': 0,
    't+5:t+15': 10,
    't+15:t+25': 20}

# Small-particle hypothetical sinking speeds [m d⁻¹]
W_S_LIST = [0, 5, 10]

# Ensure output directories exist
for _d in [f'{FIG_ROOT}/big_particles/Martin_curves',
           f'{FIG_ROOT}/big_particles/temp_depth_bins',
           f'{FIG_ROOT}/small_particles/raw_bbs',
           f'{FIG_ROOT}/small_particles/interp_bbs',
           f'{FIG_ROOT}/small_particles/temp_depth_bins/temp_bin_as_subplots',
           f'{FIG_ROOT}/small_particles/time_derivatives',
           DATA_ROOT, f'{DATA_ROOT}/bbs_interp']:
    os.makedirs(_d, exist_ok=True)


def safe_plot(label, func, *args, **kwargs):
    """
    ROBUSTNESS FIX: several diagnostic figures (heatmaps in particular) can
    raise on sparse or edge-effect data - e.g. a temporal/depth bin with zero
    observations produces a NaT/NaN that matplotlib's pcolormesh rejects
    outright. These are purely visual diagnostics with no return value the
    rest of the pipeline depends on, but previously a single failed figure
    would raise all the way up to the per-plume try/except and abort that
    plume entirely - discarding the big_part_df/small_part_df/dbbs_dt CSVs
    that ARE required by Fragmentation_rates.py, even though they'd already
    been computed successfully by that point. Wrapping these calls means a
    bad figure is skipped with a warning instead of losing the plume's data.
    Only used for calls whose return value isn't needed downstream (Martin-
    curve fitting itself is NOT wrapped this way, since its returned
    parameters are required for the dbbl_dt calculation).
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"  [WARNING] Skipped diagnostic figure '{label}' "
              f"({type(e).__name__}: {e})")
        return None


# =============================================================================
# 1.  Build plume ID list and size-class metadata
# =============================================================================

# Extract IDs of quality-controlled plumes from the PNG file names
good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)

# Pre-compute UVP size-class diameter midpoints and cross-sectional areas.
# These are used by compute_bbp_from_uvp() to convert particle counts to bbp.
MIDPOINT_DIAMETER_UM, AREA_DICT_M2 = frag_func.compute_midpoint_and_area()

# =============================================================================
# 2.  Main processing loop — one plume at a time
# =============================================================================

for plume_id in good_plumes[12:13]:
    print('=' * 60)
    print(f'Processing plume: {plume_id}')
    print('=' * 60)

    file_name = f"{plume_id}.csv"
    full_path = os.path.join(PLUME_DF_FOLDER, file_name)

    if not os.path.exists(full_path):
        print(f"  [WARNING] File not found, skipping: {full_path}")
        continue

    try:
        # ------------------------------------------------------------------
        # 2a.  Load plume data and compute UVP-derived bbp
        # ------------------------------------------------------------------
        print('\n  Loading plume DataFrame …')
        plume_df = pd.read_csv(full_path)

        # Record plume temporal extent from the first and last profile dates
        plume_df['plume_start'] = plume_df['date'].iloc[0]
        plume_df['plume_end'] = plume_df['date'].iloc[-1]
        plume_df['WMO'] = plume_df['WMO'].astype(str)

        # ------------------------------------------------------------------
        # Bottom-distance QC filter (per-row, not per-profile):
        # distance_from_bottom is computed for each individual measurement,
        # so this drops only the deepest rows of a cast that are too close
        # to the seafloor to trust (possible resuspension contamination of
        # the large-particle signal), not the whole profile/plume. See
        # Diagnostic_bottom_distance_filter_impact.py for the impact
        # analysis that justified MIN_DIST_FROM_BOTTOM = 1000 m.
        # ------------------------------------------------------------------
        if 'distance_from_bottom' in plume_df.columns:
            n_before = len(plume_df)
            plume_df = plume_df[plume_df['distance_from_bottom'] >= MIN_DIST_FROM_BOTTOM].copy()
            n_removed = n_before - len(plume_df)
            if n_removed:
                print(f"  [QC] Removed {n_removed}/{n_before} rows "
                      f"({100 * n_removed / n_before:.1f}%) with "
                      f"distance_from_bottom < {MIN_DIST_FROM_BOTTOM} m")
            if plume_df.empty:
                print(f"  [WARNING] All rows removed by the bottom-distance "
                      f"filter, skipping plume: {plume_id}")
                continue
        else:
            print(f"  [WARNING] 'distance_from_bottom' column not found - "
                  f"bottom-distance QC filter skipped for this plume.")

        # Convert UVP6 size-class counts to an optical bbp estimate [m⁻¹]
        plume_df = frag_func.compute_bbp_from_uvp(plume_df,
                                                  AREA_DICT_M2,
                                                  BBP_CONSTANT)

        # Assign each measurement to a 50-m depth bin
        plume_df['depth_binned'] = plume_df['Pressure_dbar'].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
        )

        # ------------------------------------------------------------------
        # 2b.  Build temporal bins relative to the plume sinking peak
        # ------------------------------------------------------------------
        print('\n  Building temporal bins …')

        # Load regression output that describes the linear propagation of the
        # large-particle peak with depth (used to estimate bulk sinking speed).
        # Produced by Plumes_peak_timing.py: SV_m_d, Std_sv, Slope_sv,
        # Intercept_sv, R2_sv, n_layers, accepted, wbbl_positive,
        # retained_for_frag_rates, reject_reason.
        peak_timing_reg_df = pd.read_csv(
            f'{PLUME_DF_FOLDER}/peak_timings/{plume_id}_sv.csv'
        )

        if not bool(peak_timing_reg_df['retained_for_frag_rates'].iloc[0]):
            print(f"  [SKIP] Plume not retained for fragmentation-rate "
                  f"analysis (reason: {peak_timing_reg_df['reject_reason'].iloc[0]})")
            continue

        # Extract intercept and slope of the depth–time peak regression.
        # Note the sign convention: the regression stores depth = intercept + slope × time,
        # so we negate both to recover time = (depth - intercept) / slope.
        intercept = -peak_timing_reg_df['Intercept_sv'].iloc[0]
        slope = -peak_timing_reg_df['Slope_sv'].iloc[0]

        # Predicted peak-arrival date (in matplotlib day-number units) at each depth
        plume_df['linear_peak_timing_day'] = (
            plume_df['depth_binned'] - intercept) / slope

        plume_df['linear_peak_timing_date'] = pd.to_datetime(
            mdates.num2date(plume_df['linear_peak_timing_day']))

        # Strip timezone and sub-second precision
        plume_df['linear_peak_timing_date'] = (
            plume_df['linear_peak_timing_date']
            .dt.tz_localize(None)
            .dt.floor('s')
        )

        plume_df['date'] = pd.to_datetime(plume_df['date'])
        plume_df['linear_peak_timing_date'] = pd.to_datetime(
            plume_df['linear_peak_timing_date'])

        # Time offset from the local (depth-resolved) peak [days]
        plume_df['days_from_peak'] = (
            (plume_df['date'] - plume_df['linear_peak_timing_date'])
            .dt.total_seconds() / 86400)

        # Assign to temporal bins; rows outside the bin range become NaN
        plume_df['temporal_bin'] = pd.cut(
            plume_df['days_from_peak'],
            bins=BIN_EDGES, labels=BIN_LABELS)

        plume_df = plume_df.dropna(subset=['temporal_bin'])

        print(f'  Total profiles in plume: {len(plume_df["date"].unique())}')

        # ------------------------------------------------------------------
        # 2c.  Representative datetime for each depth × temporal bin
        # ------------------------------------------------------------------
        # Compute the mean predicted peak date inside each (depth, temp) bin
        mean_dates_df = (
            plume_df
            .groupby(['temporal_bin', 'depth_binned'])['linear_peak_timing_date']
            .mean()
            .reset_index())

        mean_dates_df['linear_peak_timing_date'] = (
            mean_dates_df['linear_peak_timing_date'].dt.floor('s'))

        mean_dates_df['linear_peak_timing_date'] = pd.to_datetime(
            mean_dates_df['linear_peak_timing_date'])

        # Shift each bin's representative date to the bin centre
        mean_dates_df['linear_peak_timing_centered'] = mean_dates_df.apply(
            lambda row: (
                row['linear_peak_timing_date']
                + pd.Timedelta(days=TEMPORAL_BIN_TO_CENTER[row['temporal_bin']])
                        ), axis=1)

        mean_dates_df = mean_dates_df[
            ['temporal_bin', 'depth_binned', 'linear_peak_timing_centered']
                                        ]

        # Fill any NaT values with a linear regression along depth
        mean_dates_df['linear_peak_timing_centered'] = pd.to_datetime(
            mean_dates_df['linear_peak_timing_centered'])

        mean_dates_df = mean_dates_df.groupby(
            'temporal_bin', group_keys=False
                    ).apply(frag_func.fill_NaT_with_regression)

        mean_dates_df['linear_peak_timing_centered_filled'] = (
            mean_dates_df['linear_peak_timing_centered_filled'].dt.floor('s'))

        # ------------------------------------------------------------------
        # 2d.  Large-particle processing — Martin curve fit (z0=200 m)
        # ------------------------------------------------------------------
        print('\n  Fitting Martin curve (z0=200 m) …')

        # Overall (time-averaged) depth profile for a sanity-check plot
        mean_df_all = (
            plume_df.groupby('depth_binned')['total_bbp_est_UVP']
            .mean()
            .reset_index())

        safe_plot('plot_martin_fit', frag_func.plot_martin_fit,
                  mean_df_all, plume_df, plume_id,
                  save_path=f'{FIG_ROOT}/big_particles/Martin_curves')

        # Average large-particle bbp per (WMO, plume, depth, temporal) bin
        avg_df = plume_df.groupby(['WMO', 'plume_id', 'depth_binned', 'temporal_bin'],
                                  as_index=False)['total_bbp_est_UVP'].agg(['mean', 'std']).reset_index()

        # Rename columns
        avg_df = avg_df.rename(columns={'mean': 'mean_total_bbp_est_UVP',
                                        'std': 'std_total_bbp_est_UVP'})

        avg_df = avg_df.drop('index', axis=1)

        # Fit a Martin curve inside each temporal bin and store parameters
        # (frag_func.plot_martin_fit_temporal_bins now defaults to z0=200
        # internally and returns dict keys 'b', 'F200', 'R2', 'stderr_b',
        # 'n_points' - see Frag_functions.py revision note)
        results_martin_fit = frag_func.plot_martin_fit_temporal_bins(
            avg_df, plume_id,
            save_path=f'{FIG_ROOT}/big_particles/Martin_curves')
        martin_df = pd.DataFrame(results_martin_fit).T
        martin_df.index.name = 'temporal_bin'
        martin_df.reset_index(inplace=True)
        avg_df = avg_df.merge(martin_df, on='temporal_bin', how='left')

        # ROBUSTNESS FIX: a temporal bin's Martin-curve fit can fail (too few
        # valid points; frag_func.plot_martin_fit_temporal_bins already
        # handles this gracefully at the plotting level, storing None for
        # that bin and labelling it "Insufficient points" on the figure).
        # Previously, that None silently propagated into 'b'/'F200' as
        # object-dtype None (not NaN) after the merge above, and the very
        # next line (F_martin = F200 * (z/MARTIN_Z0)**(-b)) crashed with
        # "bad operand type for unary -: 'NoneType'", aborting the ENTIRE
        # plume rather than just excluding the one bad temporal bin. Now the
        # affected rows are dropped explicitly, with a warning naming which
        # temporal bin(s) failed, and processing continues for the rest of
        # the plume's depth/temporal grid.
        failed_bins = avg_df.loc[avg_df['b'].isna(), 'temporal_bin'].unique()
        if len(failed_bins) > 0:
            print(f"  [WARNING] Martin-curve fit failed for temporal bin(s) "
                  f"{list(failed_bins)} (insufficient valid points) - "
                  f"excluding those rows rather than aborting the plume.")
            avg_df = avg_df.dropna(subset=['b', 'F200']).reset_index(drop=True)

        # Evaluate the Martin curve at each depth bin using the fitted parameters
        z = avg_df['depth_binned'].values
        b = avg_df['b'].values.astype(float)
        F200 = avg_df['F200'].values.astype(float)
        sigma_b = avg_df['stderr_b'].values.astype(float)
        # Uncertainty on F200 is not directly estimated; set to 0
        sigma_F200 = np.zeros_like(F200)

        F_martin = F200 * (z / MARTIN_Z0) ** (-b)

        # Propagate uncertainty via the delta method:
        # σ_F = sqrt[ (∂F/∂F200 · σ_F200)² + (∂F/∂b · σ_b)² ]
        sigma_F = np.sqrt(
            ((z / MARTIN_Z0) ** (-b) * sigma_F200) ** 2 +
            (-F200 * (z / MARTIN_Z0) ** (-b) * np.log(z / MARTIN_Z0) * sigma_b) ** 2
        )

        avg_df['mean_total_bbp_est_UVP_martin_curve'] = F_martin
        avg_df['mean_total_bbp_est_UVP_martin_curve_std'] = sigma_F

        # Diagnostic plot of the smoothed bbp profile per temporal bin
        safe_plot('plot_martin_curve_values_temp_bins',
                  frag_func.plot_martin_curve_values_temp_bins,
                  avg_df, plume_id, ylim=(1000, 200),
                  save_path=f'{FIG_ROOT}/big_particles/Martin_curves',
        )

        # ------------------------------------------------------------------
        # 2e.  Assemble and save the large-particle DataFrame
        # ------------------------------------------------------------------
        big_part_df = avg_df[[
            'WMO', 'plume_id', 'depth_binned', 'temporal_bin',
            'mean_total_bbp_est_UVP', 'std_total_bbp_est_UVP',
            'mean_total_bbp_est_UVP_martin_curve',
            'mean_total_bbp_est_UVP_martin_curve_std']]

        # Attach the representative timestamp for each (depth, temp) cell
        big_part_df = big_part_df.merge(
            mean_dates_df, on=['depth_binned', 'temporal_bin'], how='left')

        # Restrict to mesopelagic range (>200 m), consistent with the
        # Martin-curve fitting range and reference depth (z0=200 m above)
        big_part_df_filtered = big_part_df[big_part_df['depth_binned'] > 200]

        # Heatmap of the Martin-smoothed large-particle bbp
        safe_plot('temp_depth_heatmap_bbl', frag_func.plot_temp_depth_heatmap,
                  big_part_df_filtered, plume_id,
                  variable='mean_total_bbp_est_UVP_martin_curve',
                  scale=1e-5,
                  var_label='UVP bbp estimates ($m^{-1}$ × $10^{5}$)',
                  xlim=None,
                  save_path=(f'{FIG_ROOT}/big_particles/temp_depth_bins/'
                  f'{plume_id}_temp_depth_bins_bbl'))

        # Compute ∂bbl/∂z (vertical derivative of Martin-curve-smoothed bbp)
        print('\n  Computing vertical derivative of large-particle bbp …')
        big_part_df_filtered = frag_func.compute_and_plot_vertical_derivative(
            big_part_df_filtered, plume_id, scale=1e-5,
            save_path=f'{FIG_ROOT}/big_particles/temp_depth_bins',
            xlim=None)

        # Convert to a Lagrangian time-derivative using the bulk sinking speed:
        #   dbbl/dt = dbbl/dz × w_s
        # This converts the spatial gradient to the rate of change seen by a
        # parcel sinking at speed w_s. w_s comes from the corrected
        # Plumes_peak_timing.py (capped-weight WLS, no backward-jump
        # exclusion).
        w_s = peak_timing_reg_df['SV_m_d'].iloc[0]
        print(f'  Bulk sinking speed: {w_s:.1f} m d⁻¹')
        big_part_df_filtered['dbbl_dt'] = big_part_df_filtered['dbbl_dz'] * w_s

        safe_plot('compute_time_derivative', frag_func.compute_time_derivative,
            big_part_df_filtered, plume_id, scale=1e-5, cmap='bwr',
            save_path=f'{FIG_ROOT}/big_particles/temp_depth_bins',
            xlim=None)

        # Keep only necessary columns and save
        big_part_df_filtered = big_part_df_filtered[[
            'WMO', 'plume_id', 'depth_binned', 'temporal_bin',
            'mean_total_bbp_est_UVP_martin_curve',
            'mean_total_bbp_est_UVP_martin_curve_std',
            'linear_peak_timing_centered_filled',
            'dbbl_dz', 'dbbl_dt']]

        big_part_df_filtered.to_csv(
            f'{DATA_ROOT}/{plume_id}_big_part_df.csv', index=False
                                    )

        # ------------------------------------------------------------------
        # 2f.  Small-particle (bbs) processing
        # ------------------------------------------------------------------
        print('\n  Processing small-particle backscattering (bbs) …')

        wmo = plume_df['WMO'].iloc[0]
        bbp_data = pd.read_csv(BBP_DATA_TEMPLATE.format(wmo=wmo))

        # Keep only data below the near-surface noise layer
        bbp_data = bbp_data[bbp_data['Pressure [dbar]'] >= 5]
        bbp_data['date'] = pd.to_datetime(bbp_data['date']).dt.floor('D')

        # Subset to profile dates that belong to this plume
        plume_profile_dates = list(
            pd.to_datetime(plume_df['date']).dt.floor('D').unique()
                                    )

        bbp_plume_df = bbp_data[bbp_data['date'].isin(plume_profile_dates)]

        print(f'  bbs NaN fraction: {bbp_plume_df["bbs"].isna().mean():.2%}')

        # Plot raw bbs profiles
        safe_plot('plot_bbs_profiles_raw', frag_func.plot_bbs_profiles,
            bbp_plume_df, plume_id=plume_id, depth_col='Pressure [dbar]',
            title='Raw',
            save_path=f'{FIG_ROOT}/small_particles/raw_bbs',
                                        )

        # Interpolate each profile onto a 1-m depth grid
        print('\n  Interpolating bbs onto 1-m depth grid …')
        bbp_plume_interp = frag_func.interpolate_profiles(
            bbp_plume_df,
            depth_col='Pressure [dbar]',
            value_col='bbs',
            profile_col='date',
            dz=1.0,
            extra_cols=['date'])

        print(f'  bbs NaN fraction after interpolation: '
              f'{bbp_plume_interp["bbs"].isna().mean():.2%}')

        safe_plot('plot_bbs_profiles_interpolated', frag_func.plot_bbs_profiles,
            bbp_plume_interp, plume_id=plume_id, title='Interpolated',
            depth_col='depth',
            save_path=f'{FIG_ROOT}/small_particles/interp_bbs',
        )

        # Assign 50-m depth bins
        bbp_plume_interp['depth_binned'] = bbp_plume_interp['depth'].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
                                                                            )

        # Assign temporal bins (same logic as for the large-particle data)
        bbp_plume_interp['linear_peak_timing_day'] = (
            (bbp_plume_interp['depth_binned'] - intercept) / slope)

        bbp_plume_interp['linear_peak_timing_date'] = pd.to_datetime(
            mdates.num2date(bbp_plume_interp['linear_peak_timing_day']))

        bbp_plume_interp['linear_peak_timing_date'] = (
            bbp_plume_interp['linear_peak_timing_date']
            .dt.tz_localize(None)
            .dt.floor('s'))

        bbp_plume_interp['date'] = pd.to_datetime(bbp_plume_interp['date'])
        bbp_plume_interp['linear_peak_timing_date'] = pd.to_datetime(
            bbp_plume_interp['linear_peak_timing_date'])

        bbp_plume_interp['days_from_peak'] = (
            (bbp_plume_interp['date'] - bbp_plume_interp['linear_peak_timing_date'])
            .dt.total_seconds() / 86400)

        bbp_plume_interp['temporal_bin'] = pd.cut(
            bbp_plume_interp['days_from_peak'],
            bins=BIN_EDGES, labels=BIN_LABELS)

        # Save full interpolated bbs (before temporal filtering) for derivative step
        bbp_plume_interp.to_csv(
            f'{DATA_ROOT}/bbs_interp/{plume_id}_bbs_interp.csv', index=False
                                )

        # Drop rows outside the temporal-bin range
        bbp_plume_interp = bbp_plume_interp.dropna(subset=['temporal_bin'])
        print(f'  bbs NaN fraction after binning: '
              f'{bbp_plume_interp["bbs"].isna().mean():.2%}')

        # Representative timestamp for each (depth, temp) cell — same approach as above
        mean_dates_df_bbs = (
            bbp_plume_interp
            .groupby(['temporal_bin', 'depth_binned'])['linear_peak_timing_date']
            .mean()
            .reset_index())

        mean_dates_df_bbs['linear_peak_timing_date'] = (
            mean_dates_df_bbs['linear_peak_timing_date'].dt.floor('s'))

        mean_dates_df_bbs['linear_peak_timing_date'] = pd.to_datetime(
            mean_dates_df_bbs['linear_peak_timing_date'])

        mean_dates_df_bbs['linear_peak_timing_centered'] = mean_dates_df_bbs.apply(
            lambda row: (
                row['linear_peak_timing_date']
                + pd.Timedelta(days=TEMPORAL_BIN_TO_CENTER[row['temporal_bin']])
            ),
            axis=1,
        )
        mean_dates_df_bbs = mean_dates_df_bbs[
            ['temporal_bin', 'depth_binned', 'linear_peak_timing_centered']
        ]
        mean_dates_df_bbs['linear_peak_timing_centered'] = pd.to_datetime(
            mean_dates_df_bbs['linear_peak_timing_centered']
        )

        mean_dates_df_bbs = mean_dates_df_bbs.groupby(
            'temporal_bin', group_keys=False
        ).apply(frag_func.fill_NaT_with_regression)
        mean_dates_df_bbs['linear_peak_timing_centered_filled'] = (
            mean_dates_df_bbs['linear_peak_timing_centered_filled'].dt.floor('s')
        )

        # Bin-count diagnostics
        profiles_per_bin = (
            bbp_plume_interp
            .groupby(['temporal_bin', 'depth_binned'])
            .size().reset_index(name='n_points')
        )
        dates_per_bin = (
            bbp_plume_interp
            .groupby(['temporal_bin', 'depth_binned'])['date']
            .agg(['min', 'max']).reset_index()
        )
        bin_info = profiles_per_bin.merge(
            dates_per_bin, on=['temporal_bin', 'depth_binned'], how='left'
        )
        print('\n  Temporal bins with zero observations:')
        print(bin_info[bin_info['n_points'] == 0])

        # Average bbs inside each (depth, temporal) bin
        avg_bbs_df = bbp_plume_interp.groupby(
                            ['depth_binned', 'temporal_bin'],
                            as_index=False)['bbs'].agg(['mean', 'std']).reset_index()

        # Rename columns
        avg_bbs_df = avg_bbs_df.rename(columns={'mean': 'mean_bbs', 'std': 'std_bbs'})
        safe_plot('plot_bbs_temporal_bins', frag_func.plot_bbs_temporal_bins,
            avg_bbs_df, plume_id,
            save_path=f'{FIG_ROOT}/small_particles/temp_depth_bins/temp_bin_as_subplots',
        )
        print(f'  mean_bbs NaN fraction: {avg_bbs_df["mean_bbs"].isna().mean():.2%}')

        # Attach representative timestamp
        small_part_df = avg_bbs_df.merge(
            mean_dates_df_bbs, on=['depth_binned', 'temporal_bin'], how='left'
        )

        # Restrict to mesopelagic (200–1000 m)
        small_part_df_filtered = small_part_df[
            (small_part_df['depth_binned'] > 200) &
            (small_part_df['depth_binned'] <= 1000)
        ]
        
        small_part_df_filtered.to_csv(f'{DATA_ROOT}/{plume_id}_small_part_df_for_plotting.csv', index=False)
        
        safe_plot(
            'plot_temp_depth_heatmap_bbs',
            frag_func.plot_temp_depth_heatmap,
            small_part_df_filtered, plume_id,
            variable='mean_bbs',
            scale=1e-3,
            var_label='Bbs ($m^{-1}$ × $10^{3}$)',
            xlim=None,
            save_path=(f'{FIG_ROOT}/small_particles/temp_depth_bins/'
                       f'{plume_id}_temp_depth_bins_bbs'),
        )

        # Save small-particle DataFrame
        small_part_df_filtered[
            ['depth_binned', 'temporal_bin', 'mean_bbs', 'std_bbs',
             'linear_peak_timing_centered_filled']
        ].to_csv(f'{DATA_ROOT}/{plume_id}_small_part_df.csv', index=False)

        # ------------------------------------------------------------------
        # 2g.  Compute dbbs/dt (Lagrangian rate of change of small-particle bbp)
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
        # 2h.  Bin and visualise dbbs/dt
        # ------------------------------------------------------------------

        # Bin onto 50-m depth grid
        dbbs_dt_df['depth_bin'] = dbbs_dt_df['depth'].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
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

        for profile_pair in dbbs_dt_bin['date_mid'].unique():
            try:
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
                ax.set_xlabel(r'bbs ($\mathrm{m}^{-1} \cdot 10^{-4}$)')
                ax.set_ylabel('Depth (m)')
                ax.set_title('Raw bbs profiles')
                ax.legend()
                ax.grid(alpha=0.3)
                ax.xaxis.set_label_position('top')
                ax.xaxis.tick_top()

                ax = axes[1]
                for w_s in W_S_LIST:
                    df_w = df_pair_bin[df_pair_bin['w_s'] == w_s]
                    ax.plot(df_w['dbbs_dt'] / scale_dbbs, df_w['depth_bin'],
                            label=f'$w_s$ = {w_s} m d⁻¹',
                            color=cmap_ws(norm_ws(w_s)))
                ax.axvline(0, color='k', linestyle='--', linewidth=1)
                ax.invert_yaxis()
                ax.set_ylim(1000, 200)
                ax.set_xlabel(r'dbbs/dt ($\mathrm{m}^{-1} \cdot \mathrm{d}^{-1} \cdot 10^{-5}$)')
                ax.set_title('Rate of change of bbs (50-m bins)')
                ax.legend()
                ax.grid(alpha=0.3)
                ax.xaxis.set_label_position('top')
                ax.xaxis.tick_top()

                plt.tight_layout()
                plt.savefig(
                    f'{FIG_ROOT}/small_particles/time_derivatives/'
                    f'{plume_id}_{profile1}_to_{profile2}_dbbs_dt.png',
                    dpi=300,
                )
                plt.close()
            except Exception as e:
                plt.close('all')
                print(f"  [WARNING] Skipped diagnostic figure "
                      f"'raw_bbs_dbbs_dt' for pair '{profile_pair}' "
                      f"({type(e).__name__}: {e})")

        # Assign temporal bins to dbbs/dt (same logic as before)
        dbbs_dt_bin.rename(columns={'depth_bin': 'depth_binned'}, inplace=True)
        dbbs_dt_bin['linear_peak_timing_day'] = (
            (dbbs_dt_bin['depth_binned'] - intercept) / slope
        )
        dbbs_dt_bin['linear_peak_timing_date'] = pd.to_datetime(
            mdates.num2date(dbbs_dt_bin['linear_peak_timing_day'])
        )
        dbbs_dt_bin['linear_peak_timing_date'] = (
            dbbs_dt_bin['linear_peak_timing_date']
            .dt.tz_localize(None)
            .dt.floor('s')
        )

        # 't_mid_days' is the matplotlib day number of the midpoint between profiles
        dbbs_dt_bin['date'] = (
            pd.to_datetime(mdates.num2date(dbbs_dt_bin['t_mid_days']))
            .tz_localize(None)
            .floor('s')
        )
        dbbs_dt_bin['linear_peak_timing_date'] = pd.to_datetime(
            dbbs_dt_bin['linear_peak_timing_date']
        )

        dbbs_dt_bin['days_from_peak'] = (
            (dbbs_dt_bin['date'] - dbbs_dt_bin['linear_peak_timing_date'])
            .dt.total_seconds() / 86400
        )
        dbbs_dt_bin['temporal_bin'] = pd.cut(
            dbbs_dt_bin['days_from_peak'],
            bins=BIN_EDGES, labels=BIN_LABELS,
        )
        dbbs_dt_bin = dbbs_dt_bin.dropna(subset=['temporal_bin'])

        print(f'\n  dbbs/dt NaN fraction: '
              f'{dbbs_dt_bin["dbbs_dt"].isna().mean():.2%}')

        # Representative timestamp for each cell of the dbbs/dt grid
        mean_dates_dbbs = (
            dbbs_dt_bin
            .groupby(['temporal_bin', 'depth_binned'])['linear_peak_timing_date']
            .mean()
            .reset_index()
        )
        mean_dates_dbbs['linear_peak_timing_date'] = (
            mean_dates_dbbs['linear_peak_timing_date'].dt.floor('s')
        )
        mean_dates_dbbs['linear_peak_timing_date'] = pd.to_datetime(
            mean_dates_dbbs['linear_peak_timing_date']
        )
        mean_dates_dbbs['linear_peak_timing_centered'] = mean_dates_dbbs.apply(
            lambda row: (
                row['linear_peak_timing_date']
                + pd.Timedelta(days=TEMPORAL_BIN_TO_CENTER[row['temporal_bin']])
            ),
            axis=1,
        )
        mean_dates_dbbs = mean_dates_dbbs[
            ['temporal_bin', 'depth_binned', 'linear_peak_timing_centered']
        ]
        mean_dates_dbbs['linear_peak_timing_centered'] = pd.to_datetime(
            mean_dates_dbbs['linear_peak_timing_centered']
        )
        mean_dates_dbbs = mean_dates_dbbs.groupby(
            'temporal_bin', group_keys=False
        ).apply(frag_func.fill_NaT_with_regression)
        mean_dates_dbbs['linear_peak_timing_centered_filled'] = (
            mean_dates_dbbs['linear_peak_timing_centered_filled'].dt.floor('s')
        )

        # Average dbbs/dt per (depth, temporal) bin
        avg_dbbs_df = dbbs_dt_bin.groupby(
            ['depth_binned', 'temporal_bin', 'w_s'],
            as_index=False)['dbbs_dt'].agg(['mean', 'std']).reset_index()

        # Rename columns
        avg_dbbs_df = avg_dbbs_df.rename(columns={'mean': 'mean_dbbs_dt', 'std': 'std_dbbs_dt'})
        avg_dbbs_df = avg_dbbs_df.drop('index', axis=1)

        # Attach representative timestamps
        heatmap_df = avg_dbbs_df.merge(
            mean_dates_dbbs, on=['depth_binned', 'temporal_bin'], how='left'
        )

        # ------------------------------------------------------------------
        # 2i.  Save one dbbs/dt CSV per sinking-speed hypothesis
        # ------------------------------------------------------------------
        for ws_val in [0, 5, 10]:
            df_ws = heatmap_df[heatmap_df['w_s'] == ws_val][
                ['depth_binned', 'temporal_bin', 'w_s',
                 'mean_dbbs_dt', 'std_dbbs_dt',
                 'linear_peak_timing_centered_filled']
            ].copy()
            df_ws['WMO'] = wmo
            df_ws['plume_id'] = plume_id
            df_ws.to_csv(
                f'{DATA_ROOT}/{plume_id}_dbbs_dt_w{ws_val}.csv', index=False
            )

        # Heatmap of dbbs/dt for each sinking-speed hypothesis
        for ws_val in sorted(heatmap_df['w_s'].unique()):
            try:
                df_ws = heatmap_df[heatmap_df['w_s'] == ws_val]
                depths = np.sort(df_ws['depth_binned'].unique())

                Z, X = [], []
                for depth in depths:
                    row = df_ws[df_ws['depth_binned'] == depth].sort_values(
                        'linear_peak_timing_centered_filled')
                    Z.append(row['mean_dbbs_dt'].values)
                    X.append(row['linear_peak_timing_centered_filled'].values)

                Z = np.array(Z)
                X = np.array(X)
                X_num = mdates.date2num(X)
                Y_grid = np.repeat(depths[:, None], X.shape[1], axis=1)
                scale = 1e-5
                vmax = np.nanmax(np.abs(Z / scale))
                if not np.isfinite(vmax) or vmax == 0:
                    raise ValueError(
                        f"non-finite or zero vmax (all-NaN slice) for w_s={ws_val}"
                    )

                plt.figure(figsize=(12, 8))
                pcm = plt.pcolormesh(X_num, Y_grid, Z / scale,
                                     shading='auto', cmap='bwr',
                                     vmin=-vmax, vmax=vmax)
                plt.gca().xaxis_date()
                plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
                plt.xticks(rotation=45, ha='right', fontsize=14)
                plt.yticks(fontsize=14)
                plt.xlabel('Time', fontsize=14)
                plt.ylabel('Depth (m)', fontsize=14)
                plt.title(f'dbbs/dt — $w_s$ = {ws_val} m d⁻¹', fontsize=16)
                plt.gca().invert_yaxis()
                plt.ylim(1100, 0)
                cbar = plt.colorbar(pcm)
                cbar.set_label(
                    r'dbbs/dt ($\mathrm{m}^{-1} \cdot \mathrm{d}^{-1} \times 10^{-5}$)',
                    fontsize=12,
                )
                plt.tight_layout()
                plt.savefig(
                    f'{FIG_ROOT}/small_particles/time_derivatives/'
                    f'{plume_id}_dbbs_dt_{ws_val}m_d.png'
                )
                plt.close()
            except Exception as e:
                plt.close('all')
                print(f"  [WARNING] Skipped diagnostic figure "
                      f"'dbbs_dt_heatmap' for w_s={ws_val} "
                      f"({type(e).__name__}: {e})")

        print(f'Initialization done for plume: {plume_id}')

    except Exception as e:
        # Extract the exact line number where the error was triggered
        error_line = e.__traceback__.tb_lineno
        print(f"\n  [ERROR] Failed to process {file_name}")
        print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")

print('INITIALIZATION FINISHED!')