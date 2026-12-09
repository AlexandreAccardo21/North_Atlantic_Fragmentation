# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S6  (formerly Figure S2 in Figure_S2_S3_S4.py)
# =============================================================================
# Martin-curve fit per temporal bin for the large-particle (bbl_UVP) depth
# profile of WMO_2903794_plume_1. Split out of the combined
# Figure_S2_S3_S4.py script into an independent script, working in its own
# output directory. The build logic (every function body, every processing
# step feeding into the plot) is unchanged from the original -- only the
# output directory and the saved filename have been updated to match the
# figure's new numbering (S2 -> S6).
# =============================================================================

# Standard library
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
from scipy import stats
from scipy.stats import linregress
import math

# Mute FutureWarning and DeprecationWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
pd.set_option('display.max_rows', None)


# =============================================================================
# Useful functions (unchanged)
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


def compute_bbp_from_uvp(plume_df: pd.DataFrame, AREA_DICT_M2: dict, BBP_CONSTANT) -> pd.DataFrame:
    """
    Estimate the particulate backscattering coefficient (bbp) from UVP size-
    class particle concentrations.

    Formula per size class:
        bbp_i = N_i [m⁻³] × A_i [m²] × C   (C = BBP_CONSTANT = 0.024)

    Total bbp is the sum across all size classes.

    Parameters
    ----------
    plume_df : pd.DataFrame
        DataFrame containing UVP count columns named 'NP_Size_<lower_edge>'
        (counts per litre).
    area_dict : dict
        Dictionary mapping density column names → cross-sectional area [m²],
        as returned by compute_midpoint_and_area().

    Returns
    -------
    pd.DataFrame
        Subset of `plume_df` with identifying columns and 'total_bbp_est_UVP'.
    """

    # Create a copy to avoid modifying the input DataFrame
    df = plume_df.copy()

    # Identify all base size class columns (e.g., 'NP_Size_80.6')
    base_size_cols = [col for col in df.columns
                      if col.startswith('NP_Size_')
                      and not col.endswith('_per_m3')]

    # Convert counts (per L) to (per m³)
    uvp_density_cols = []
    for col in base_size_cols:
        density_col = f'{col}_per_m3'
        df[density_col] = df[col] * 1000
        uvp_density_cols.append(density_col)

    # Compute the bbp estimate for each UVP size class
    # Formula: bbp_size_class = N (per m³) * A (m²) * C (unitless)
    bbp_area_cols = []
    for density_col in uvp_density_cols:
        # Check if we have the necessary area information for this column
        if density_col in AREA_DICT_M2:
            area_col = f'{density_col}_area'
            # Multiply density by area and the constant
            df[area_col] = df[density_col] * AREA_DICT_M2[density_col] * BBP_CONSTANT
            bbp_area_cols.append(area_col)
        # else: the column is skipped if it doesn't match the defined size classes

    # Sum all individual bbp estimates to get the total bbp
    df['total_bbp_est_UVP'] = df[bbp_area_cols].sum(axis=1)

    # Filter and return the desired output columns
    output_columns = ['WMO', 'plume_id', 'plume_start',
                      'plume_end', 'date', 'Pressure_dbar',
                      'total_bbp_est_UVP']  # 'Profile'

    # Filter the list to only include columns that exist in the DataFrame
    final_cols = [col for col in output_columns if col in df.columns]

    return df[final_cols]


def fill_NaT_with_regression(group):
    """
    Within a group (typically a single temporal bin), fit a linear regression
    of `linear_peak_timing_centered` vs `depth_binned` and use it to fill
    any NaT values.

    Parameters
    ----------
    group : pd.DataFrame
        Sub-DataFrame for one temporal bin. Must contain columns
        'linear_peak_timing_centered' and 'depth_binned'.

    Returns
    -------
    pd.DataFrame
        Same group with an additional column
        'linear_peak_timing_centered_filled'.
    """

    # Select rows with actual datetimes
    mask = group['linear_peak_timing_centered'].notna()

    if mask.sum() < 2:
        # Not enough points to fit a line
        group['linear_peak_timing_centered_filled'] = group['linear_peak_timing_centered']
        return group

    # Convert datetime to timestamp for numeric regression
    x = group['depth_binned'][mask]
    y = group['linear_peak_timing_centered'][mask].map(pd.Timestamp.timestamp)

    # Fit linear regression
    slope, intercept, _, _, _ = linregress(x, y)

    # Predict timestamps for all depths in this bin
    predicted_ts = group['depth_binned'] * slope + intercept
    # Convert back to datetime
    group['linear_peak_timing_centered_filled'] = pd.to_datetime(predicted_ts, unit='s')

    return group


def fit_martin_b(z, F, z0=200):
    """
    Fit the Martin power-law flux-attenuation curve:
        F(z) = F(z0) · (z / z0)^(-b)
    using log–log OLS regression.

    REVISION NOTE (comment #37/#39, Nathan Briggs / Laurent Memery): the
    reference depth was previously hardcoded to 100 m, but the data actually
    fit spans 200-1000 m (below the mixed layer / upper mesopelagic
    boundary), so a bbl_UVP(100) value would be a 100-m extrapolation below
    the fitted range. Nathan's suggested fix: "you can either change your
    reference depth to 200 m in Eq. 3 or make it clear that your
    bbl_UVP100 in Eq. 3 is extrapolated." Changed the default to 200 m,
    matching the actual bottom of the excluded near-surface layer, so F(z0)
    is no longer an extrapolated value.

    Parameters
    ----------
    z : array-like
        Depth values [m].
    F : array-like
        Concentration or flux values (must be > 0).
    z0 : float, optional
        Reference depth [m] (default 200 m - see revision note above).

    Returns
    -------
    dict with keys: 'b', f'F{z0}', 'R2', 'stderr_b', 'n_points'
    """

    z = np.asarray(z)
    F = np.asarray(F)

    mask = (F > 0) & (z > 0)
    z, F = z[mask], F[mask]

    if len(z) < 2:
        raise ValueError("Need at least two valid points.")

    # Log-linearise: log(F) = log(F_z0) - b·log(z/z0)
    X = np.log(z / z0)
    Y = np.log(F)

    slope, intercept, r_value, p_value, stderr_slope = stats.linregress(X, Y)

    return {
        "b": -slope,  # Martin b exponent (positive convention)
        f"F{z0}": np.exp(intercept),  # Intercept at reference depth
        "R2": r_value ** 2,
        "stderr_b": stderr_slope,
        "n_points": len(z),
            }


def plot_martin_fit_temporal_bins(avg_df, plume_id, save_path=None):
    """
    One subplot per temporal bin showing the depth profile of large-particle
    bbp (mean ± std) with the Martin curve overlaid.

    Parameters
    ----------
    avg_df : pd.DataFrame
        Must contain: 'temporal_bin', 'depth_binned',
        'mean_total_bbp_est_UVP', 'std_total_bbp_est_UVP'.
    plume_id : str or int
    save_path : str, optional

    Returns
    -------
    dict
        Martin-fit parameters keyed by temporal-bin label.
    """

    # Get ordered temporal bins
    temporal_bins = avg_df['temporal_bin'].unique()
    n_bins = len(temporal_bins)

    # Create the subplots
    fig, axes = plt.subplots(
        n_bins, 1,
        figsize=(6, 3 * n_bins),
        sharex=True, sharey=True
    )

    # If only one bin, axes won't be a list → convert to list
    if n_bins == 1:
        axes = [axes]

    scale = 1e-5
    martin_fit_results = {}

    for i, (ax, bin_label) in enumerate(zip(axes, temporal_bins)):

        # Subset data for this bin
        df_bin = avg_df[avg_df['temporal_bin'] == bin_label]

        # Plot mean + error bars
        ax.errorbar(
            df_bin['mean_total_bbp_est_UVP'] / scale,
            df_bin['depth_binned'],
            xerr=df_bin['std_total_bbp_est_UVP'] / scale,
            fmt='o',
            color='red',
            ecolor='black',
            elinewidth=1.5,
            capsize=3,
            markersize=6,
            alpha=0.8,
            label = "Mean ± SD"
        )

        # Fit Martin curve
        legend_label = None
        try:
            fit = fit_martin_b(df_bin['depth_binned'], df_bin['mean_total_bbp_est_UVP'])
            b = fit['b']
            F200 = fit['F200']
            R2 = fit['R2']

            # Store results
            martin_fit_results[bin_label] = {
                "b": b,
                "F100": F200,
                "R2": R2,
                "stderr_b": fit["stderr_b"],
                "n_points": fit["n_points"]
            }

            # Build fitted curve
            z_fit = np.linspace(df_bin['depth_binned'].min(),
                                df_bin['depth_binned'].max(), 100)
            F_fit = F200 * (z_fit / 200) ** (-b)

            # Legend text
            fit_label = (
                f"Martin Fit\n"
                f"b = {b:.1f}\n"
                f"R² = {R2:.1f}"
            )

            # Plot curve
            ax.plot(F_fit / scale, z_fit, color='black', linewidth=2, label = fit_label)

        except ValueError:
            martin_fit_results[bin_label] = None
            legend_label = "Insufficient points"

        # Depth axis reversed
        ax.invert_yaxis()

        # Y label
        ax.set_ylabel("Depth (m)", fontsize=14)
        ax.tick_params(axis='y', labelsize=12)

        # Move x-axis to top
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        # Handle x-axis ticks
        if i == 0:
            ax.set_xlabel(r'$\mathit{bbl}_{UVP}$ ($m^{-1} \cdot 10^{-5}$)',
                          fontsize=14, labelpad=15)
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=True, labelsize=12)
        else:
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=False)

        # Temporal bin label in subplot
        ax.text(
            0.98, 0.02, f"{bin_label}",
            transform=ax.transAxes,
            fontsize=12,
            ha='right', va='bottom',
            fontweight='bold'
        )

        ax.grid(True, which="both", ls="--", linewidth=1.5, zorder = 1, alpha=1)
        for spine in ax.spines.values():
            spine.set_linewidth(2)

        # Legend box
        ax.legend(
            loc='upper right',
            fontsize=14,
            frameon=True,
            title_fontsize=14,
            labelspacing=0.8,
            borderpad=0.9,
            edgecolor='black',
            fancybox=True,
            framealpha=1,
            columnspacing=2.0,
            handlelength=1.5,
            handletextpad=0.8
        )

    # Layout and save
    plt.tight_layout()

    if save_path:
        outfile = f"{save_path}/Figure_S6.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")

    plt.show()

    return martin_fit_results


# =============================================================================
# 0.  Configuration
# =============================================================================

# Folder containing quality-controlled plume PNGs (one file per accepted plume)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'

# Folder containing per-plume CSV files exported by the UVP processing pipeline
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

# Output directory (independent working directory for this figure)
FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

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

# =============================================================================
# 1.  Build plume ID list and size-class metadata
# =============================================================================

# Extract IDs of quality-controlled plumes from the PNG file names
good_plumes = extract_good_plumes(GOOD_PLUMES_FOLDER)

# Pre-compute UVP size-class diameter midpoints and cross-sectional areas.
# These are used by compute_bbp_from_uvp() to convert particle counts to bbp.
MIDPOINT_DIAMETER_UM, AREA_DICT_M2 = compute_midpoint_and_area()

# =============================================
# For the figure focus on WMO_2903794_plume_1
# =============================================
good_plumes = ['WMO_2903794_plume_1']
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

        # Convert UVP6 size-class counts to an optical bbp estimate [m⁻¹]
        # FIX: pass AREA_DICT_M2 explicitly (was referenced as an undefined global)
        plume_df = compute_bbp_from_uvp(plume_df,
                                                  AREA_DICT_M2,
                                                  BBP_CONSTANT)

        # Assign each measurement to a 50-m depth bin
        plume_df['depth_binned'] = plume_df['Pressure_dbar'].apply(
            lambda x: int(bin_midpoint(x, precision=DEPTH_BIN_WIDTH))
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
                    ).apply(fill_NaT_with_regression)

        mean_dates_df['linear_peak_timing_centered_filled'] = (
            mean_dates_df['linear_peak_timing_centered_filled'].dt.floor('s'))

        # ------------------------------------------------------------------
        # 2d.  Large-particle processing — Martin curve fit
        # ------------------------------------------------------------------
        print('\n  Fitting Martin curve …')

        # Average large-particle bbp per (WMO, plume, depth, temporal) bin
        avg_df = plume_df.groupby(['WMO', 'plume_id', 'depth_binned', 'temporal_bin'],
                                  as_index=False)['total_bbp_est_UVP'].agg(['mean', 'std']).reset_index()

        # Rename columns
        avg_df = avg_df.rename(columns={'mean': 'mean_total_bbp_est_UVP',
                                        'std': 'std_total_bbp_est_UVP'})

        avg_df = avg_df.drop('index', axis=1)

        # Martin curve smoothed bbl_uvp -- this produces Figure_S6.png
        results_martin_fit = plot_martin_fit_temporal_bins(
            avg_df, plume_id, save_path=f'{FIG_ROOT}')

    except Exception as e:
        # Extract the exact line number where the error was triggered
        error_line = e.__traceback__.tb_lineno
        print(f"\n  [ERROR] Failed to process {file_name}")
        print(f"  [DETAILS] Error '{e}' occurred on line {error_line}")