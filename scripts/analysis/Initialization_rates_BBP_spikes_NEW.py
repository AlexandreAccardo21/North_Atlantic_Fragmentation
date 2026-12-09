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
# Pre-compute all quantities needed for the fragmentation-rate calculation.
# Methods adapted from Briggs et al. (2020).
#
# Large-particle pool  → UVP6 size-fractionated particle counts
# Small-particle pool  → float optical backscattering (bbs)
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
import importlib
importlib.reload(frag_func)

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


# =============================================================================
# 0.  Configuration
# =============================================================================

# Folder containing quality-controlled plume PNGs (one file per accepted plume)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'

# Folder containing per-plume CSV files exported by the UVP processing pipeline
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

# Folder containing bbp spikes data
BBP_SPIKED_FOLDER = f'{RAW}/BBP_data'

# Output directories (figures and data)
FIG_ROOT = f'{OUT}/analysis_figures/Frag_analysis_with_BBP_spikes_results'
DATA_ROOT = f'{FRAG}'

# Backscattering efficiency factor used to convert particle cross-sectional
# area to an optical backscattering coefficient (dimensionless).
# Value from Briggs et al. (2020) and references therein (Mie theory estimate
# for randomly oriented non-spherical particles).
BBP_CONSTANT = 0.024

# Depth-bin width [m] used throughout
DEPTH_BIN_WIDTH = 50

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

# =============================================================================
# 0b.  Ensure all output folders exist
#
# FIX: plt.savefig()/DataFrame.to_csv() do NOT create missing parent
# directories - they raise FileNotFoundError if the target folder doesn't
# already exist on disk. This script writes into several FIG_ROOT/DATA_ROOT
# subfolders that were never explicitly created, so the very first plume to
# reach a savefig() call for a not-yet-existing folder would crash (e.g.
# "[Errno 2] No such file or directory: '.../big_particles/Martin_curves/
# ..._big_part_avg_plume.png'"). Creating every subfolder up front,
# exist_ok=True, makes the script runnable on a fresh machine/output tree
# without any manual mkdir step.
# =============================================================================
for _subdir in [
    'big_particles/Martin_curves',
    'big_particles/temp_depth_bins',
    'small_particles/raw_bbs',
    'small_particles/interp_bbs',
    'small_particles/temp_depth_bins/temp_bin_as_subplots',
    'small_particles/time_derivatives',
]:
    os.makedirs(os.path.join(FIG_ROOT, _subdir), exist_ok=True)

os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(os.path.join(DATA_ROOT, 'bbs_interp'), exist_ok=True)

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

for plume_id in good_plumes:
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
        # Bottom-distance QC filter, step 1: capture seafloor depth per date.
        #
        # The bbp-spike large-particle signal (bbl) for this plume is read
        # from a SEPARATE per-float file below (test_BBP_data_WMO_{WMO}.csv),
        # which has its own 'Pressure [dbar]' grid and no distance_from_bottom
        # column of its own. distance_from_bottom only exists in THIS
        # (UVP-derived) plume_df, and is about to be dropped by the metadata
        # trim on the next line. So before trimming, back out the seafloor
        # depth for each profile date (seafloor = Pressure_dbar +
        # distance_from_bottom, which should be ~constant for a given cast)
        # and carry that forward to apply the same filter to the bbp-spikes
        # rows further down (see step 2), using their own Pressure_dbar.
        # ------------------------------------------------------------------
        seafloor_by_date = None
        if 'distance_from_bottom' in plume_df.columns and 'Pressure_dbar' in plume_df.columns:
            tmp = plume_df.copy()
            tmp['seafloor_depth_dbar'] = tmp['Pressure_dbar'] + tmp['distance_from_bottom']
            seafloor_by_date = tmp.groupby(['WMO', 'date'], as_index=False)['seafloor_depth_dbar'].mean()
        else:
            print("  [WARNING] 'distance_from_bottom'/'Pressure_dbar' not found in "
                  "the UVP-derived plume CSV - bottom-distance QC filter will be "
                  "skipped for the bbp-spikes signal of this plume.")

        # Extract plume metadata
        plume_df = plume_df[['WMO', 'date', 'plume_id', 'plume_start', 'plume_end']].drop_duplicates()

        # Extract WMO
        WMO = plume_df['WMO'].iloc[0]
        
        # Import bbp spikes dataset for this plume event
        bbp_spikes_path = os.path.join(BBP_SPIKED_FOLDER, f'test_BBP_data_WMO_{WMO}.csv')
        bbp_spikes_df = pd.read_csv(bbp_spikes_path)

        # Select bbp spikes signal
        bbp_spikes_df = bbp_spikes_df[['WMO', 'date', 'Pressure [dbar]', 'bbl']]

        bbp_spikes_df['WMO'] = bbp_spikes_df['WMO'].astype(str)

        # Add plume metadata to the bbp spikes DataFrame
        bbp_spikes_df = bbp_spikes_df.merge(plume_df, on=['WMO', 'date'], how='left')

        # Remove rows with nan plume_id
        bbp_spikes_df = bbp_spikes_df.dropna(subset=['plume_id'])

        # Rename pressure column
        bbp_spikes_df = bbp_spikes_df.rename(columns={'Pressure [dbar]': 'Pressure_dbar'})

        # ------------------------------------------------------------------
        # Bottom-distance QC filter, step 2: apply it to the bbp-spikes rows.
        #
        # Reconstruct distance_from_bottom for each bbp-spikes measurement
        # using its OWN Pressure_dbar and the per-date seafloor depth carried
        # over from the UVP-derived plume_df (step 1 above), then drop rows
        # closer to the seafloor than MIN_DIST_FROM_BOTTOM - same rationale
        # and threshold as the UVP pipeline's Initialization_rates.py (see
        # Diagnostic_bottom_distance_filter_impact.py for the impact analysis
        # that justified 1000 m: basin-wide row loss ~4%, concentrated in the
        # 600-1000 m layer, no plume loses an entire depth bin).
        # ------------------------------------------------------------------
        MIN_DIST_FROM_BOTTOM = 1000
        if seafloor_by_date is not None:
            n_before = len(bbp_spikes_df)
            bbp_spikes_df = bbp_spikes_df.merge(seafloor_by_date, on=['WMO', 'date'], how='left')
            bbp_spikes_df['distance_from_bottom'] = (
                bbp_spikes_df['seafloor_depth_dbar'] - bbp_spikes_df['Pressure_dbar']
            )
            # Rows with no matching seafloor depth (e.g. date not present in
            # the UVP plume_df) are kept as-is rather than dropped by the
            # filter - there's no way to judge them, so don't silently lose
            # rows for an unrelated reason.
            keep_mask = (
                bbp_spikes_df['distance_from_bottom'].isna() |
                (bbp_spikes_df['distance_from_bottom'] >= MIN_DIST_FROM_BOTTOM)
            )
            bbp_spikes_df = bbp_spikes_df[keep_mask].drop(
                columns=['seafloor_depth_dbar', 'distance_from_bottom']
            )
            n_removed = n_before - len(bbp_spikes_df)
            if n_removed:
                print(f"  [QC] Removed {n_removed}/{n_before} bbp-spikes rows "
                      f"({100 * n_removed / n_before:.1f}%) with "
                      f"distance_from_bottom < {MIN_DIST_FROM_BOTTOM} m")
            if bbp_spikes_df.empty:
                print(f"  [WARNING] All bbp-spikes rows removed by the "
                      f"bottom-distance filter, skipping plume: {plume_id}")
                continue

        # Assign each measurement to a 50-m depth bin
        bbp_spikes_df['depth_binned'] = bbp_spikes_df['Pressure_dbar'].apply(
            lambda x: int(frag_func.bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
        )
        
        # ------------------------------------------------------------------
        # 2b.  Build temporal bins relative to the plume sinking peak
        # ------------------------------------------------------------------
        print('\n  Building temporal bins …')

        # Load regression output that describes the linear propagation of the
        # large-particle peak with depth (used to estimate bulk sinking speed)
        peak_timing_reg_df = pd.read_csv(
            f'{PLUME_DF_FOLDER}/peak_timings/{plume_id}_sv.csv'
        )

        # Extract intercept and slope of the depth–time peak regression.
        # Note the sign convention: the regression stores depth = intercept + slope × time,
        # so we negate both to recover time = (depth - intercept) / slope.
        intercept = -peak_timing_reg_df['Intercept_sv'].iloc[0]
        slope = -peak_timing_reg_df['Slope_sv'].iloc[0]

        # Predicted peak-arrival date (in matplotlib day-number units) at each depth
        bbp_spikes_df['linear_peak_timing_day'] = (
            bbp_spikes_df['depth_binned'] - intercept) / slope

        bbp_spikes_df['linear_peak_timing_date'] = pd.to_datetime(
            mdates.num2date(bbp_spikes_df['linear_peak_timing_day']))

        # Strip timezone and sub-second precision
        bbp_spikes_df['linear_peak_timing_date'] = (
            bbp_spikes_df['linear_peak_timing_date']
            .dt.tz_localize(None)
            .dt.floor('s')
        )

        bbp_spikes_df['date'] = pd.to_datetime(bbp_spikes_df['date'])
        bbp_spikes_df['linear_peak_timing_date'] = pd.to_datetime(
            bbp_spikes_df['linear_peak_timing_date'])

        # Time offset from the local (depth-resolved) peak [days]
        bbp_spikes_df['days_from_peak'] = (
            (bbp_spikes_df['date'] - bbp_spikes_df['linear_peak_timing_date'])
            .dt.total_seconds() / 86400)

        # Assign to temporal bins; rows outside the bin range become NaN
        bbp_spikes_df['temporal_bin'] = pd.cut(
            bbp_spikes_df['days_from_peak'],
            bins=BIN_EDGES, labels=BIN_LABELS)

        bbp_spikes_df = bbp_spikes_df.dropna(subset=['temporal_bin'])

        print(f'  Total profiles in plume: {len(bbp_spikes_df["date"].unique())}')
        
        # ------------------------------------------------------------------
        # 2c.  Representative datetime for each depth × temporal bin
        # ------------------------------------------------------------------
        # Compute the mean predicted peak date inside each (depth, temp) bin
        mean_dates_df = (
            bbp_spikes_df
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

        #print('\n  Mean-date DataFrame (first rows):')
        #print(mean_dates_df.head(3))

        # ------------------------------------------------------------------
        # 2d.  Large-particle processing — Martin curve fit
        # ------------------------------------------------------------------
        print('\n  Fitting Martin curve …')

        # Overall (time-averaged) depth profile for a sanity-check plot
        mean_df_all = (
            bbp_spikes_df.groupby('depth_binned')['bbl']
            .mean()
            .reset_index())

        frag_func.plot_martin_fit_with_bbp_spikes(
            mean_df_all, bbp_spikes_df, plume_id,
            save_path=f'{FIG_ROOT}/big_particles/Martin_curves')

        # Average large-particle bbp per (WMO, plume, depth, temporal) bin
        avg_df = bbp_spikes_df.groupby(['WMO', 'plume_id', 'depth_binned', 'temporal_bin'], 
                                  as_index=False)['bbl'].agg(['mean', 'std']).reset_index()

        # Rename columns
        avg_df = avg_df.rename(columns={'mean': 'mean_bbl',
                                        'std': 'std_bbl'})

        avg_df = avg_df.drop('index', axis=1)
        # print(avg_df.head(3))

        # Fit a Martin curve inside each temporal bin and store parameters
        results_martin_fit = frag_func.plot_martin_fit_temporal_bins_with_bbp_spikes(
            avg_df, plume_id,
            save_path=f'{FIG_ROOT}/big_particles/Martin_curves')

        martin_df = pd.DataFrame(results_martin_fit).T
        martin_df.index.name = 'temporal_bin'
        martin_df.reset_index(inplace=True)
        avg_df = avg_df.merge(martin_df, on='temporal_bin', how='left')

        # Evaluate the Martin curve at each depth bin using the fitted parameters
        #
        # FIX: Frag_functions.py's fit_martin_b() / plot_martin_fit_temporal_
        # bins_with_bbp_spikes() were updated (comment #37/#39, Nathan Briggs
        # / Laurent Memery) to use a z0=200 m reference depth instead of
        # z0=100 m, so the fitted dict now returns 'F200' rather than 'F100'.
        # This script still read 'F100' and evaluated with /100, which would
        # raise a KeyError (or silently mix z0=100 evaluation with a z0=200
        # fit if the column happened to exist) - updated to match.
        # FIX: a temporal bin with too few valid (depth, bbl) points makes
        # plot_martin_fit_temporal_bins_with_bbp_spikes() store None (not
        # NaN) for that bin's fit ("Insufficient points" branch), which
        # previously crashed the delta-method uncertainty propagation below
        # with a TypeError on 'unary -: NoneType'. Coercing to numeric turns
        # those into NaN, which propagates through the arithmetic below as a
        # normal missing value instead of aborting the whole plume.
        z = avg_df['depth_binned'].values.astype(float)
        b = pd.to_numeric(avg_df['b'], errors='coerce').values
        F200 = pd.to_numeric(avg_df['F200'], errors='coerce').values
        sigma_b = pd.to_numeric(avg_df['stderr_b'], errors='coerce').values
        # Uncertainty on F200 is not directly estimated; set to 0
        sigma_F200 = np.zeros_like(F200)

        F_martin = F200 * (z / 200) ** (-b)

        # Propagate uncertainty via the delta method:
        # σ_F = sqrt[ (∂F/∂F200 · σ_F200)² + (∂F/∂b · σ_b)² ]
        sigma_F = np.sqrt(
            ((z / 200) ** (-b) * sigma_F200) ** 2 +
            (-F200 * (z / 200) ** (-b) * np.log(z / 200) * sigma_b) ** 2
        )

        avg_df['mean_bbl_martin_curve'] = F_martin
        avg_df['mean_bbl_martin_curve_std'] = sigma_F

        #print('\n  Depth/temporal-bin averaged DataFrame:')
        #print(avg_df.head(3))

        # Diagnostic plot of the smoothed bbp profile per temporal bin
        frag_func.plot_martin_curve_values_temp_bins_with_bbp_spikes(
            avg_df, plume_id, ylim=(1000, 200),
            save_path=f'{FIG_ROOT}/big_particles/Martin_curves',
        )
        
        # ------------------------------------------------------------------
        # 2e.  Assemble and save the large-particle DataFrame
        # ------------------------------------------------------------------
        big_part_df = avg_df[[
            'WMO', 'plume_id', 'depth_binned', 'temporal_bin',
            'mean_bbl', 'std_bbl',
            'mean_bbl_martin_curve',
            'mean_bbl_martin_curve_std']]

        # Attach the representative timestamp for each (depth, temp) cell
        big_part_df = big_part_df.merge(
            mean_dates_df, on=['depth_binned', 'temporal_bin'], how='left')

        # Restrict to mesopelagic range (>200 m) to avoid surface-layer effects
        big_part_df_filtered = big_part_df[big_part_df['depth_binned'] > 200]

        # Heatmap of the Martin-smoothed large-particle bbp
        frag_func.plot_temp_depth_heatmap(
            big_part_df_filtered, plume_id,
            variable='mean_bbl_martin_curve',
            scale=1e-5,
            var_label=r'$bbl_{\mathrm{BBP}}$ ($m^{-1}$ × $10^{5}$)',
            xlim=None,
            save_path=(f'{FIG_ROOT}/big_particles/temp_depth_bins/'
                       f'{plume_id}_temp_depth_bins_bbl'))

        # Compute ∂bbl/∂z (vertical derivative of Martin-curve-smoothed bbp)
        print('\n  Computing vertical derivative of large-particle bbp …')
        big_part_df_filtered = frag_func.compute_and_plot_vertical_derivative_with_bbp_spikes(
            big_part_df_filtered, plume_id, scale=1e-5,
            save_path=f'{FIG_ROOT}/big_particles/temp_depth_bins',
            xlim=None)

        # Convert to a Lagrangian time-derivative using the bulk sinking speed:
        #   dbbl/dt = dbbl/dz × w_s
        # This converts the spatial gradient to the rate of change seen by a
        # parcel sinking at speed w_s.
        w_s = peak_timing_reg_df['SV_m_d'].iloc[0]
        print(f'  Bulk sinking speed: {w_s:.1f} m d⁻¹')
        big_part_df_filtered['dbbl_dt'] = big_part_df_filtered['dbbl_dz'] * w_s

        frag_func.compute_time_derivative(
            big_part_df_filtered, plume_id, scale=1e-5, cmap='bwr',
            save_path=f'{FIG_ROOT}/big_particles/temp_depth_bins',
            xlim=None)

        # Keep only necessary columns and save
        big_part_df_filtered = big_part_df_filtered[[
            'WMO', 'plume_id', 'depth_binned', 'temporal_bin',
            'mean_bbl_martin_curve',
            'mean_bbl_martin_curve_std',
            'linear_peak_timing_centered_filled',
            'dbbl_dz', 'dbbl_dt']]

        #print('\n  Large-particle DataFrame (first rows):')
        #print(big_part_df_filtered.head(3))

        big_part_df_filtered.to_csv(
            f'{DATA_ROOT}/{plume_id}_big_part_BBP_df.csv', index=False
                                    )

        # ------------------------------------------------------------------
        # 2f.  Small-particle (bbs) processing
        # ------------------------------------------------------------------
        print('\n  Processing small-particle backscattering (bbs) …')

        wmo = plume_df['WMO'].iloc[0]
        # FIX: was hardcoded to a separate absolute path with a DIFFERENT
        # filename prefix ('new_BBP_data_WMO_{wmo}.csv') than the large-
        # particle bbp-spike load above ('test_BBP_data_WMO_{WMO}.csv'), even
        # though both are meant to come from the same BBP_SPIKED_FOLDER
        # directory. Routed through the BBP_SPIKED_FOLDER config variable so
        # both reads point at the same directory as requested.
        #
        # NOTE FOR ALEX: the filename prefix here ('new_BBP_data_WMO_') still
        # differs from the one used for the large-particle bbp-spike file
        # above ('test_BBP_data_WMO_'). If both are supposed to be the same
        # underlying per-float bbp file, please confirm which prefix is
        # actually correct on disk in BBP_SPIKED_FOLDER - left unchanged here
        # since I can't verify the actual filenames on ada.
        bbp_data = pd.read_csv(
            os.path.join(BBP_SPIKED_FOLDER, f'new_BBP_data_WMO_{wmo}.csv')
        )

        # Keep only data below the near-surface noise layer
        bbp_data = bbp_data[bbp_data['Pressure [dbar]'] >= 5]
        bbp_data['date'] = pd.to_datetime(bbp_data['date']).dt.floor('D')

        # Subset to profile dates that belong to this plume
        plume_profile_dates = list(
            pd.to_datetime(plume_df['date']).dt.floor('D').unique()
                                    )

        bbp_plume_df = bbp_data[bbp_data['date'].isin(plume_profile_dates)]

        print(f'  bbs NaN fraction: {bbp_plume_df["bbs"].isna().mean():.2%}')
        #print(bbp_plume_df.head(3))

        # Plot raw bbs profiles
        frag_func.plot_bbs_profiles(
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
        #print(bbp_plume_interp.head(3))

        frag_func.plot_bbs_profiles(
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
        #print(avg_bbs_df.head(3))
        frag_func.plot_bbs_temporal_bins(
            avg_bbs_df, plume_id,
            save_path=f'{FIG_ROOT}/small_particles/temp_depth_bins/temp_bin_as_subplots',
        )
        #print('\n  bbs binned DataFrame (first rows):')
        #print(avg_bbs_df.head(3))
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
        #print('\n  Small-particle DataFrame (first rows):')
        #print(small_part_df_filtered.head(3))

        #small_part_df_filtered.to_csv(f'{DATA_ROOT}/{plume_id}_small_part_df_for_plotting.csv', index=False)

        frag_func.plot_temp_depth_heatmap(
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
        #print('\n  dbbs/dt DataFrame (first rows):')
        #print(dbbs_dt_df.head(3))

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
        # FIX: prefixed with 'frag_func.' (was bare, causing NameError)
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
        #print('\n  dbbs/dt binned DataFrame (first rows):')
        #print(avg_dbbs_df.head(10))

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

        print(f'Initialization done for plume: {plume_id}')

    except Exception as e:
        # Extract the exact line number where the error was triggered
        error_line = e.__traceback__.tb_lineno
        print(f"\n  [ERROR] Failed to process {file_name}")
        print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")

print('INITIALIZATION FINISHED!')