# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# Libraries
import math
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.interpolate import UnivariateSpline, interp1d
from scipy import stats
from scipy.stats import linregress, t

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


def plot_martin_fit(mean_df, plume_df, plume_id, save_path=None):
    """
    Plot depth profile of total_bbp_est_UVP with the Martin curve fit overlaid.

    Parameters
    ----------
    mean_df : pd.DataFrame
        Depth-binned averages; must contain 'depth_binned' and
        'total_bbp_est_UVP'.
    plume_df : pd.DataFrame
        Full (un-averaged) data; must contain the same two columns.
    plume_id : str or int
        Used for the output filename.
    save_path : str, optional
        Directory in which to save the figure.
    """

    # --- 1. Prepare data ---
    z = mean_df['depth_binned'].values
    F = mean_df['total_bbp_est_UVP'].values

    # Fit Martin curve (z0=200 m - see revision note in fit_martin_b)
    fit = fit_martin_b(z, F, z0=200)
    b = fit['b']
    F200 = fit['F200']

    # --- 2. Generate fitted curve ---
    z_fit = np.linspace(z.min(), z.max(), 100)
    F_fit = F200 * (z_fit / 200) ** (-b)

    # --- 3. Plot ---
    plt.figure(figsize=(10, 12))
    scale = 1e-5

    # Raw data
    plt.scatter(plume_df['total_bbp_est_UVP'] / scale,
                plume_df['depth_binned'],
                color='grey', s=30, alpha=0.7,
                label='Raw data')

    # Mean values
    plt.scatter(mean_df['total_bbp_est_UVP'] / scale,
                mean_df['depth_binned'],
                facecolors='none', edgecolors='red',
                s=100, linewidths=2, label='Mean')

    # Martin curve
    plt.plot(F_fit / scale, z_fit,
             color='black', linewidth=2,
             label=f'Martin fit (b={b:.2f})')

    # Invert depth axis
    plt.gca().invert_yaxis()

    # Move x-axis to top
    ax = plt.gca()
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    # Labels
    plt.xlabel('Total UVP bbp estimates ($m^{-1}$×$10^{-5}$)', fontsize=14, labelpad=15)
    plt.ylabel('Depth (m)', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.grid(True)
    plt.legend(fontsize=12, title=f"{plume_id}")

    # --- Save figure ---
    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_avg_plume.png"
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        print(f"Saved: {outfile}")
    plt.close()


def plot_martin_fit_with_bbp_spikes(mean_df, plume_df, plume_id, save_path=None):
    """
    Plot depth profile of total_bbp_est_UVP with the Martin curve fit overlaid.

    Parameters
    ----------
    mean_df : pd.DataFrame
        Depth-binned averages; must contain 'depth_binned' and
        'total_bbp_est_UVP'.
    plume_df : pd.DataFrame
        Full (un-averaged) data; must contain the same two columns.
    plume_id : str or int
        Used for the output filename.
    save_path : str, optional
        Directory in which to save the figure.
    """

    # --- 1. Prepare data ---
    z = mean_df['depth_binned'].values
    F = mean_df['bbl'].values

    # Fit Martin curve (z0=200 m - see revision note in fit_martin_b)
    fit = fit_martin_b(z, F, z0=200)
    b = fit['b']
    F200 = fit['F200']

    # --- 2. Generate fitted curve ---
    z_fit = np.linspace(z.min(), z.max(), 100)
    F_fit = F200 * (z_fit / 200) ** (-b)

    # --- 3. Plot ---
    plt.figure(figsize=(10, 12))
    scale = 1e-5

    # Raw data
    plt.scatter(plume_df['bbl'] / scale,
                plume_df['depth_binned'],
                color='grey', s=30, alpha=0.7,
                label='Raw data')

    # Mean values
    plt.scatter(mean_df['bbl'] / scale,
                mean_df['depth_binned'],
                facecolors='none', edgecolors='red',
                s=100, linewidths=2, label='Mean')

    # Martin curve
    plt.plot(F_fit / scale, z_fit,
             color='black', linewidth=2,
             label=f'Martin fit (b={b:.2f})')

    # Invert depth axis
    plt.gca().invert_yaxis()

    # Move x-axis to top
    ax = plt.gca()
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    # Labels
    plt.xlabel('bbl ($m^{-1}$×$10^{-5}$)',
               fontsize=14, labelpad=15)
    plt.ylabel('Depth (m)', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.grid(True)
    plt.legend(fontsize=12, title=f"{plume_id}")

    # --- Save figure ---
    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_avg_plume.png"
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        print(f"Saved: {outfile}")
    plt.close()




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
            alpha=0.8
        )

        # Fit Martin curve
        legend_label = None
        try:
            fit = fit_martin_b(df_bin['depth_binned'], df_bin['mean_total_bbp_est_UVP'], z0=200)
            b = fit['b']
            F200 = fit['F200']
            R2 = fit['R2']

            # Store results
            martin_fit_results[bin_label] = {
                "b": b,
                "F200": F200,
                "R2": R2,
                "stderr_b": fit["stderr_b"],
                "n_points": fit["n_points"]
            }

            # Build fitted curve
            z_fit = np.linspace(df_bin['depth_binned'].min(),
                                df_bin['depth_binned'].max(), 100)
            F_fit = F200 * (z_fit / 200) ** (-b)

            # Plot curve
            ax.plot(F_fit / scale, z_fit, color='black', linewidth=2)

            # Legend text
            legend_label = (
                f"b = {b:.2f}\n"
                f"F₂₀₀ = {F200:.2e}\n"
                f"R² = {R2:.2f}"
            )

        except ValueError:
            martin_fit_results[bin_label] = None
            legend_label = "Insufficient points"

        # Legend box
        ax.legend(
            [legend_label],
            loc='upper right',
            fontsize=10,
            frameon=True,
            title="Martin Fit",
            title_fontsize=11
        )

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
            ax.set_xlabel('Total UVP bbp estimates ($m^{-1}$×$10^{-5}$)',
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

        ax.grid(True)

    # Layout and save
    plt.tight_layout()

    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_martin_fit_temp_depth_bins.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()

    return martin_fit_results


def plot_martin_fit_temporal_bins_with_bbp_spikes(avg_df, plume_id, save_path=None):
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
            df_bin['mean_bbl'] / scale,
            df_bin['depth_binned'],
            xerr=df_bin['std_bbl'] / scale,
            fmt='o',
            color='red',
            ecolor='black',
            elinewidth=1.5,
            capsize=3,
            markersize=6,
            alpha=0.8
        )

        # Fit Martin curve
        legend_label = None
        try:
            fit = fit_martin_b(df_bin['depth_binned'], df_bin['mean_bbl'], z0=200)
            b = fit['b']
            F200 = fit['F200']
            R2 = fit['R2']

            # Store results
            martin_fit_results[bin_label] = {
                "b": b,
                "F200": F200,
                "R2": R2,
                "stderr_b": fit["stderr_b"],
                "n_points": fit["n_points"]
            }

            # Build fitted curve
            z_fit = np.linspace(df_bin['depth_binned'].min(),
                                df_bin['depth_binned'].max(), 100)
            F_fit = F200 * (z_fit / 200) ** (-b)

            # Plot curve
            ax.plot(F_fit / scale, z_fit, color='black', linewidth=2)

            # Legend text
            legend_label = (
                f"b = {b:.2f}\n"
                f"F₂₀₀ = {F200:.2e}\n"
                f"R² = {R2:.2f}"
            )

        except ValueError:
            martin_fit_results[bin_label] = None
            legend_label = "Insufficient points"

        # Legend box
        ax.legend(
            [legend_label],
            loc='upper right',
            fontsize=10,
            frameon=True,
            title="Martin Fit",
            title_fontsize=11
        )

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
            ax.set_xlabel('bbl ($m^{-1}$×$10^{-5}$)',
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

        ax.grid(True)

    # Layout and save
    plt.tight_layout()

    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_martin_fit_temp_depth_bins.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()

    return martin_fit_results


def plot_martin_curve_values_temp_bins(avg_df, plume_id,
                                       ylim=(1000, 200), save_path=None):
    """
    Plot Martin-curve-smoothed large-particle bbp (mean ± propagated
    uncertainty) for each temporal bin.

    Parameters
    ----------
    avg_df : pd.DataFrame
        Must contain: 'temporal_bin', 'depth_binned',
        'mean_total_bbp_est_UVP_martin_curve',
        'mean_total_bbp_est_UVP_martin_curve_std'.
    plume_id : str or int
    ylim : tuple, optional
        Depth axis limits (bottom, top) — default (1000, 200).
    save_path : str, optional
    """

    # Get unique temporal bins
    temporal_bins = avg_df['temporal_bin'].unique()
    n_bins = len(temporal_bins)

    # Create subplots
    fig, axes = plt.subplots(
        n_bins, 1,
        figsize=(6, 3 * n_bins),
        sharex=True, sharey=True
    )

    # If only one bin, axes won't be a list → convert to list
    if n_bins == 1:
        axes = [axes]

    scale = 1e-5

    for i, (ax, bin_label) in enumerate(zip(axes, temporal_bins)):

        # Subset data for this temporal bin
        df_bin = avg_df[avg_df['temporal_bin'] == bin_label]
        max_bbp = df_bin['mean_total_bbp_est_UVP_martin_curve'].max()

        # Plot Martin curve ± std
        ax.errorbar(
            df_bin['mean_total_bbp_est_UVP_martin_curve'] / scale,
            df_bin['depth_binned'],
            xerr=df_bin['mean_total_bbp_est_UVP_martin_curve_std'] / scale,
            fmt='o',
            color='blue',
            ecolor='black',
            elinewidth=1.5,
            capsize=3,
            markersize=6,
            alpha=0.8,
            label='Martin curve ± std'
        )

        # Reverse y-axis
        ax.invert_yaxis()

        # Y-axis label and ticks
        ax.set_ylabel('Depth (m)', fontsize=14)
        ax.tick_params(axis='y', labelsize=12)

        # Move x-axis to top
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        # Handle x-axis ticks
        if i == 0:
            ax.set_xlabel('Total UVP bbp estimates ($m^{-1}$×$10^{-5}$)',
                          fontsize=14, labelpad=15)
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=True, labelsize=12)
        else:
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=False)

        # Add temporal bin text
        ax.text(
            0.98, 0.02, f'{bin_label}',
            transform=ax.transAxes,
            fontsize=12,
            ha='right',
            va='bottom',
            fontweight='bold'
        )

        ax.grid(True)
        ax.set_xlim(0, max_bbp*1e5)
        ax.set_ylim(ylim)

    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_martin_curve_value_with_uncert.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()


def plot_martin_curve_values_temp_bins_with_bbp_spikes(avg_df, plume_id,
                                       ylim=(1000, 200), save_path=None):
    """
    Plot Martin-curve-smoothed large-particle bbp (mean ± propagated
    uncertainty) for each temporal bin.

    Parameters
    ----------
    avg_df : pd.DataFrame
        Must contain: 'temporal_bin', 'depth_binned',
        'mean_total_bbp_est_UVP_martin_curve',
        'mean_total_bbp_est_UVP_martin_curve_std'.
    plume_id : str or int
    ylim : tuple, optional
        Depth axis limits (bottom, top) — default (1000, 200).
    save_path : str, optional
    """

    # Get unique temporal bins
    temporal_bins = avg_df['temporal_bin'].unique()
    n_bins = len(temporal_bins)

    # Create subplots
    fig, axes = plt.subplots(
        n_bins, 1,
        figsize=(6, 3 * n_bins),
        sharex=True, sharey=True
    )

    # If only one bin, axes won't be a list → convert to list
    if n_bins == 1:
        axes = [axes]

    scale = 1e-5

    for i, (ax, bin_label) in enumerate(zip(axes, temporal_bins)):

        # Subset data for this temporal bin
        df_bin = avg_df[avg_df['temporal_bin'] == bin_label]

        # FIX: a temporal bin with too few valid (depth, bbl) points for the
        # per-bin Martin fit stores NaN for 'mean_bbl_martin_curve' (see
        # Initialization script's "Insufficient points" handling). max() over
        # an all-NaN column previously returned NaN, which crashed
        # ax.set_xlim(0, NaN) with "Axis limits cannot be NaN or Inf" and
        # aborted the WHOLE plume - not just this one diagnostic plot.
        # Falling back to the max across ALL bins keeps the plot readable and
        # lets processing continue for the still-valid bins/plumes.
        max_bbp = df_bin['mean_bbl_martin_curve'].max()
        if not np.isfinite(max_bbp):
            max_bbp = avg_df['mean_bbl_martin_curve'].max()
        if not np.isfinite(max_bbp):
            max_bbp = 1.0  # last-resort fallback if every bin is empty

        # Plot Martin curve ± std
        ax.errorbar(
            df_bin['mean_bbl_martin_curve'] / scale,
            df_bin['depth_binned'],
            xerr=df_bin['mean_bbl_martin_curve_std'] / scale,
            fmt='o',
            color='blue',
            ecolor='black',
            elinewidth=1.5,
            capsize=3,
            markersize=6,
            alpha=0.8,
            label='Martin curve ± std'
        )

        # Reverse y-axis
        ax.invert_yaxis()

        # Y-axis label and ticks
        ax.set_ylabel('Depth (m)', fontsize=14)
        ax.tick_params(axis='y', labelsize=12)

        # Move x-axis to top
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        # Handle x-axis ticks
        if i == 0:
            ax.set_xlabel('bbl ($m^{-1}$×$10^{-5}$)',
                          fontsize=14, labelpad=15)
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=True, labelsize=12)
        else:
            ax.tick_params(axis='x', which='both', labelbottom=False,
                           labeltop=False)

        # Add temporal bin text
        ax.text(
            0.98, 0.02, f'{bin_label}',
            transform=ax.transAxes,
            fontsize=12,
            ha='right',
            va='bottom',
            fontweight='bold'
        )

        ax.grid(True)
        ax.set_xlim(0, max_bbp*1e5)
        ax.set_ylim(ylim)

    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_big_part_martin_curve_value_with_uncert.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()


def plot_temp_depth_heatmap(df, plume_id, variable,
                            scale, var_label, cmap='viridis',
                            xlim=None, save_path=None):
    """
    Colour-mesh (time × depth) of any scalar variable.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: 'depth_binned', 'temporal_bin',
        'linear_peak_timing_centered_filled', `variable`.
    plume_id : str or int
    variable : str
        Column to display.
    scale : float
        Divide values by this factor before plotting.
    var_label : str
        Colourbar label.
    cmap : str, optional
    xlim : tuple of str, optional
        (start_date, end_date) strings for x-axis limits.
    save_path : str, optional
        Full path *without* extension; '.png' is appended automatically.
    """

    # Get unique depths and sort
    depths = np.sort(df['depth_binned'].unique())

    # Prepare arrays for pcolormesh
    Z = []
    X = []

    for depth in depths:
        row = df[df['depth_binned'] == depth]
        # Sort row by time
        row = row.sort_values('linear_peak_timing_centered_filled')
        Z.append(row[variable].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    # Convert dates to matplotlib numbers
    X_num = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)

    plt.figure(figsize=(12, 8))

    pcm = plt.pcolormesh(
        X_num,
        Y_grid,
        Z / scale,
        shading='auto',
        cmap=cmap
    )

    # Format x-axis as dates
    plt.gca().xaxis_date()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha='right')
    plt.gca().tick_params(axis='x', labelsize=14)
    plt.gca().tick_params(axis='y', labelsize=14)
    plt.xlabel('Time', fontsize=14)
    plt.ylabel('Depth (m)', fontsize=14)

    # Reverse y-axis
    plt.gca().invert_yaxis()

    # Set x-axis limits if provided
    if xlim is not None:
        start, end = pd.to_datetime(xlim[0]), pd.to_datetime(xlim[1])
        plt.xlim(start, end)

    plt.ylim(1100, 0)  # depth limits

    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label(f'{var_label}', fontsize=12)

    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()


def compute_and_plot_vertical_derivative(df, plume_id, scale, cmap='bwr',
                                         save_path=None, xlim=None):
    """
    Compute ∂bbl/∂z (vertical derivative of Martin-smoothed large-particle
    bbp) using central differences, append the result to the DataFrame as
    'dbbl_dz', and plot a diverging heatmap.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: 'depth_binned', 'temporal_bin',
        'linear_peak_timing_centered_filled',
        'mean_total_bbp_est_UVP_martin_curve'.
    plume_id : str or int
    scale : float
        Scale factor for the colourbar.
    cmap : str, optional
    save_path : str, optional
    xlim : tuple of str, optional

    Returns
    -------
    pd.DataFrame
        A copy of `df` with the new column 'dbbl_dz'.
    """

    # Make a copy to avoid modifying the original df
    df_new = df.copy()

    # Get unique depths and sort
    depths = np.sort(df_new['depth_binned'].unique())

    # Prepare Z (values) and X (time)
    Z, X = [], []

    for depth in depths:
        row = df_new[df_new['depth_binned'] == depth].sort_values('linear_peak_timing_centered_filled')
        Z.append(row['mean_total_bbp_est_UVP_martin_curve'].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    # Compute vertical derivative along depth
    dbbl_dz = np.gradient(Z, Y, axis=0)

    # Flatten to add to dataframe
    dbbl_dz_flat = dbbl_dz.flatten()

    # Make sure the lengths match (if any padding needed)
    if len(dbbl_dz_flat) != len(df_new):
        # Sort df_new by depth then time to align
        df_new = df_new.sort_values(['depth_binned', 'linear_peak_timing_centered_filled']).reset_index(drop=True)
        dbbl_dz_flat = dbbl_dz.flatten()[:len(df_new)]

    # Add new column
    df_new['dbbl_dz'] = dbbl_dz_flat

    # Convert dates to matplotlib numbers for plotting
    X_num = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)
    dbbl_dz_scaled = dbbl_dz / scale

    plt.figure(figsize=(12, 8))

    # Center colormap at zero
    vmax = np.nanmax(np.abs(dbbl_dz_scaled))

    pcm = plt.pcolormesh(
        X_num,
        Y_grid,
        dbbl_dz_scaled,
        shading='auto',
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax
    )

    # Format x-axis as dates
    plt.gca().xaxis_date()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha='right')
    plt.gca().tick_params(axis='x', labelsize=14)
    plt.gca().tick_params(axis='y', labelsize=14)
    plt.xlabel('Time', fontsize=14)
    plt.ylabel('Depth (m)', fontsize=14)

    # Reverse y-axis
    plt.gca().invert_yaxis()
    plt.ylim(1100, 0)

    # Set x-axis limits if provided
    if xlim is not None:
        start, end = pd.to_datetime(xlim[0]), pd.to_datetime(xlim[1])
        plt.xlim(start, end)

    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label('dbbl/dz ($m^{-1}$ x $10^{5}$)', fontsize=12)

    plt.title(f"Vertical derivative of large-particle concentration (dbbl/dz)", fontsize=14)
    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_dbbl_dz.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()

    return df_new


def compute_and_plot_vertical_derivative_with_bbp_spikes(df, plume_id, scale, cmap='bwr',
                                         save_path=None, xlim=None):
    """
    Compute ∂bbl/∂z (vertical derivative of Martin-smoothed large-particle
    bbp) using central differences, append the result to the DataFrame as
    'dbbl_dz', and plot a diverging heatmap.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: 'depth_binned', 'temporal_bin',
        'linear_peak_timing_centered_filled',
        'mean_total_bbp_est_UVP_martin_curve'.
    plume_id : str or int
    scale : float
        Scale factor for the colourbar.
    cmap : str, optional
    save_path : str, optional
    xlim : tuple of str, optional

    Returns
    -------
    pd.DataFrame
        A copy of `df` with the new column 'dbbl_dz'.
    """

    # Make a copy to avoid modifying the original df
    df_new = df.copy()

    # Get unique depths and sort
    depths = np.sort(df_new['depth_binned'].unique())

    # Prepare Z (values) and X (time)
    Z, X = [], []

    for depth in depths:
        row = df_new[df_new['depth_binned'] == depth].sort_values('linear_peak_timing_centered_filled')
        Z.append(row['mean_bbl_martin_curve'].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    # Compute vertical derivative along depth
    dbbl_dz = np.gradient(Z, Y, axis=0)

    # Flatten to add to dataframe
    dbbl_dz_flat = dbbl_dz.flatten()

    # Make sure the lengths match (if any padding needed)
    if len(dbbl_dz_flat) != len(df_new):
        # Sort df_new by depth then time to align
        df_new = df_new.sort_values(['depth_binned', 'linear_peak_timing_centered_filled']).reset_index(drop=True)
        dbbl_dz_flat = dbbl_dz.flatten()[:len(df_new)]

    # Add new column
    df_new['dbbl_dz'] = dbbl_dz_flat

    # Convert dates to matplotlib numbers for plotting
    X_num = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)
    dbbl_dz_scaled = dbbl_dz / scale

    plt.figure(figsize=(12, 8))

    # Center colormap at zero
    vmax = np.nanmax(np.abs(dbbl_dz_scaled))

    pcm = plt.pcolormesh(
        X_num,
        Y_grid,
        dbbl_dz_scaled,
        shading='auto',
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax
    )

    # Format x-axis as dates
    plt.gca().xaxis_date()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha='right')
    plt.gca().tick_params(axis='x', labelsize=14)
    plt.gca().tick_params(axis='y', labelsize=14)
    plt.xlabel('Time', fontsize=14)
    plt.ylabel('Depth (m)', fontsize=14)

    # Reverse y-axis
    plt.gca().invert_yaxis()
    plt.ylim(1100, 0)

    # Set x-axis limits if provided
    if xlim is not None:
        start, end = pd.to_datetime(xlim[0]), pd.to_datetime(xlim[1])
        plt.xlim(start, end)

    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label('dbbl/dz ($m^{-1}$ x $10^{5}$)', fontsize=12)

    plt.title(f"Vertical derivative of large-particle concentration (dbbl_BBP/dz)", fontsize=14)
    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_dbbl_dz.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()

    return df_new



def compute_time_derivative(df, plume_id, scale, cmap='bwr',
                            save_path=None, xlim=None):
    """
    Plot a diverging colour-mesh of the time-derivative of large-particle
    bbp (dbbl/dt), which has already been computed and stored in 'dbbl_dt'.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: 'depth_binned', 'temporal_bin',
        'linear_peak_timing_centered_filled', 'dbbl_dt'.
    plume_id : str or int
    scale : float
    cmap : str, optional
    save_path : str, optional
    xlim : tuple of str, optional
    """

    # Make a copy to avoid modifying the original df
    df_new = df.copy()

    # Get unique depths and sort
    depths = np.sort(df_new['depth_binned'].unique())

    # Prepare Z (values) and X (time)
    Z = []
    X = []

    for depth in depths:
        row = df_new[df_new['depth_binned'] == depth].sort_values('linear_peak_timing_centered_filled')
        Z.append(row['dbbl_dt'].values)
        X.append(row['linear_peak_timing_centered_filled'].values)

    Z = np.array(Z)
    X = np.array(X)
    Y = depths

    # Convert dates to matplotlib numbers for plotting
    X_num = mdates.date2num(X)
    Y_grid = np.repeat(Y[:, None], X.shape[1], axis=1)

    plt.figure(figsize=(12, 8))

    # Center colormap at zero
    vmax = np.nanmax(np.abs(Z/scale))

    pcm = plt.pcolormesh(
        X_num,
        Y_grid,
        Z/scale,
        shading='auto',
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax
    )

    # Format x-axis as dates
    plt.gca().xaxis_date()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha='right')
    plt.gca().tick_params(axis='x', labelsize=14)
    plt.gca().tick_params(axis='y', labelsize=14)
    plt.xlabel('Time', fontsize=14)
    plt.ylabel('Depth (m)', fontsize=14)

    # Reverse y-axis
    plt.gca().invert_yaxis()
    plt.ylim(1100, 0)

    # Set x-axis limits if provided
    if xlim is not None:
        start, end = pd.to_datetime(xlim[0]), pd.to_datetime(xlim[1])
        plt.xlim(start, end)

    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label('dbbl/dt ($m^{-1}$ x $10^{5}$)', fontsize=12)

    plt.title(f"Time derivative of large-particle concentration (dbbl/dt)", fontsize=14)
    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_dbbl_dt.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")

    plt.close()


def plot_bbs_temporal_bins(avg_df, plume_id, save_path=None):
    """
    One subplot per temporal bin showing the depth profile of bbs (mean ± std).
 
    Parameters
    ----------
    avg_df : pd.DataFrame
        Must contain: 'temporal_bin', 'depth_binned',
        'mean_bbs', 'std_bbs'.   ← Bug fixed: was 'std_bss' in original docstring.
    plume_id : str or int
    save_path : str, optional
 
    Returns
    -------
    dict
        Empty (placeholder for future curve-fit results).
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

    scale = 1e-3
    fit_results = {}

    for i, (ax, bin_label) in enumerate(zip(axes, temporal_bins)):

        # Subset data for this bin
        df_bin = avg_df[avg_df['temporal_bin'] == bin_label]

        # Plot mean + error bars
        ax.errorbar(
            df_bin['mean_bbs'] / scale,
            df_bin['depth_binned'],
            xerr=df_bin['std_bbs'] / scale,
            fmt='o',
            color='red',
            ecolor='black',
            elinewidth=1.5,
            capsize=3,
            markersize=6,
            alpha=0.8
        )
        '''
        # Fit bbs curve from 200 to 1000m
        legend_label = None
        try:
            fit = fit_bbp(df_bin['depth_binned'], df_bin['mean_bbs'])
            R2 = fit['R2']

            # Store results
            fit_results[bin_label] = {
                "R2": R2,
                "stderr": fit["stderr"],
                "n_points": fit["n_points"]
            }

            # Build fitted curve
            z_fit = ...
            bbs_fit = ...

            # Plot curve
            ax.plot(bbs_fit / scale, z_fit, color='black', linewidth=2)

            # Legend text
            legend_label = (
                f"R² = {R2:.2f}"
            )

        except ValueError:
            fit_results[bin_label] = None
            legend_label = "Insufficient points"

        # Legend box
        ax.legend(
            [legend_label],
            loc='upper right',
            fontsize=10,
            frameon=True,
            title="Fit",
            title_fontsize=11
        )
        '''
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
            ax.set_xlabel('Mean bbs ($m^{-1}$×$10^{3}$)',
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

        ax.grid(True)

    # Layout and save
    plt.tight_layout()

    if save_path:
        outfile = f"{save_path}/{plume_id}_small_part_temp_depth_bins.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")
    plt.close()

    return fit_results


def interpolate_profiles(df, depth_col='depth', value_col='bbs',
                         profile_col='date', dz=1.0, extra_cols=None):
    """
    Interpolate a scalar variable onto a regular 1-m depth grid for each
    profile.

    Parameters
    ----------
    df : pd.DataFrame
    depth_col : str
        Name of the depth column (default 'depth').
    value_col : str
        Variable to interpolate (default 'bbs').
    profile_col : str
        Column identifying individual profiles (default 'date').
    dz : float
        Depth resolution [m] of the output grid (default 1.0).
    extra_cols : list of str, optional
        Additional columns whose value is copied from the first row of each
        profile (e.g. ['date']).

    Returns
    -------
    pd.DataFrame
        Concatenated interpolated profiles on a regular depth grid.

    """

    interpolated_list = []

    # Loop over each profile
    for profile, group in df.groupby(profile_col):
        depth_orig = group[depth_col].values
        value_orig = group[value_col].values

        # Skip if not enough points to interpolate
        if len(depth_orig) < 2:
            print(f"Not enough points to interpolate profile: {profile}")
            continue

        # Define regular depth grid
        depth_new = np.arange(np.floor(depth_orig.min()),
                              np.ceil(depth_orig.max()) + dz,
                              dz)

        # Create interpolation function (linear)
        f = interp1d(depth_orig, value_orig, kind='linear', bounds_error=False, fill_value='extrapolate')
        value_new = f(depth_new)

        # Create interpolated DataFrame
        df_interp = pd.DataFrame({
            profile_col: profile,
            depth_col: depth_new,
            value_col: value_new
        })

        # Copy extra columns if requested
        if extra_cols is not None:
            for col in extra_cols:
                if col in group.columns:
                    df_interp[col] = group[col].iloc[0]

        interpolated_list.append(df_interp)

    # Combine all profiles
    df_interp_all = pd.concat(interpolated_list, ignore_index=True)
    df_interp_all = df_interp_all.rename(columns={'Pressure [dbar]': 'depth'})
    return df_interp_all


def plot_bbs_profiles(df, plume_id, title, depth_col,
                      scale=1e-3, xlim=(0, 2.5),
                      figsize=(8, 6), save_path=None):
    """
    Overplot bbs depth profiles from multiple dates.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'date', 'bbs', and `depth_col`.
    plume_id : str or int
    title : str
        'Raw' or 'Interpolated' (also used to choose the output filename).
    depth_col : str
        Name of the depth column.
    scale : float, optional
        Divide bbs by this factor before plotting (default 1e-3).
    xlim : tuple, optional
    figsize : tuple, optional
    save_path : str, optional
    """

    profiles = df['date'].unique()
    palette = sns.color_palette("tab10", n_colors=len(profiles))

    plt.figure(figsize=figsize)

    # Plot each profile
    for i, profile in enumerate(profiles):
        df_profile = df[df['date'] == profile]
        df_profile = df_profile.sort_values(by=depth_col)
        plt.plot(df_profile['bbs'] / scale,
                 df_profile[depth_col],
                 label=profile,
                 color=palette[i])

    # Reverse y-axis (depth increases downward)
    plt.gca().invert_yaxis()

    # Move x-axis to the top
    ax = plt.gca()
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    # Axis limits
    plt.xlim(xlim)
    plt.ylim(1000, 200)

    # Labels
    plt.xlabel('bbs ($\\times 10^{3}$)', fontsize=14)
    plt.ylabel('Depth (m)', fontsize=14)
    plt.title(f'{title} bbs profiles', fontsize=16)

    # Legend
    plt.legend(title='Profile', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Grid + layout
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        if title == 'Interpolated':
            outfile = f'{save_path}/{plume_id}_bss_interp.png'
            plt.savefig(f'{outfile}', dpi=300)
            print(f"Saved: {outfile}")
        else:
            outfile = f'{save_path}/{plume_id}_bss_raw.png'
            plt.savefig(f'{outfile}', dpi=300)
            print(f"Saved: {outfile}")

    plt.close()


def plot_frag_agg_contrib_by_temporal_bin(final_df, plume_id, w, k, save_path):
    """
    For each temporal bin, plot the absolute contributions of aggregation
    (left panel) and fragmentation (right panel) to the total large-particle
    turnover.

    Parameters
    ----------
    final_df : pd.DataFrame
        Output of Fragmentation_rates.py. Must contain columns:
        'temporal_bin', 'depth_binned',
        'contrib_agg_tot_turnover', 'contrib_frag_tot_turnover'.
    plume_id : str or int
    w : int or float
        Small-particle sinking speed [m d⁻¹].
    k : int or float
        Large-to-small particle consumption ratio K.
    save_path : str
        Full output file path.

    Bug fixed
    ---------
    Column names corrected from the nonexistent 'contrib_agg_abs' /
    'contrib_frag_abs' to the actual column names produced by
    Fragmentation_rates.py: 'contrib_agg_tot_turnover' /
    'contrib_frag_tot_turnover'.
    """

    temporal_bins = final_df['temporal_bin'].unique()
    n_bins = len(temporal_bins)

    fig, axes = plt.subplots(
        n_bins, 2,
        figsize=(12, 3 * n_bins),
        sharex=False,
        sharey=True
    )

    if n_bins == 1:
        axes = axes.reshape(1, 2)

    # Share x by column
    for r in range(1, n_bins):
        axes[r, 0].sharex(axes[0, 0])
        axes[r, 1].sharex(axes[0, 1])

    axes[0, 0].invert_yaxis()

    for row, bin_label in enumerate(temporal_bins):

        df_bin = final_df[final_df['temporal_bin'] == bin_label]

        # Aggregation
        axL = axes[row, 0]
        df1 = df_bin.dropna(subset=['contrib_agg_tot_turnover']).sort_values('depth_binned')
        axL.scatter(df1['contrib_agg_tot_turnover'], df1['depth_binned'],
                    facecolors='none', edgecolors='red', s=100, linewidths=2)
        axL.plot(df1['contrib_agg_tot_turnover'], df1['depth_binned'], color='black', linewidth=2)
        axL.axvline(0, color='k', linestyle='--', linewidth=1)
        axL.set_ylabel("Depth (m)", fontsize=13)
        axL.xaxis.set_label_position('top')
        axL.xaxis.tick_top()

        if row == 0:
            axL.set_xlabel("Aggregation contribution (|agg| / total turnover)", fontsize=14, labelpad=15)
        else:
            axL.tick_params(axis='x', labelbottom=False, labeltop=False)

        axL.grid(True)
        axL.text(0.98, 0.9, bin_label, transform=axL.transAxes,
                 fontsize=12, ha='right', va='bottom', weight='bold')

        # Fragmentation
        axR = axes[row, 1]
        df2 = df_bin.dropna(subset=['contrib_frag_tot_turnover']).sort_values('depth_binned')
        axR.scatter(df2['contrib_frag_tot_turnover'], df2['depth_binned'],
                    facecolors='none', edgecolors='blue', s=100, linewidths=2)
        axR.plot(df2['contrib_frag_tot_turnover'], df2['depth_binned'], color='black', linewidth=2)
        axR.axvline(0, color='k', linestyle='--', linewidth=1)
        axR.tick_params(axis='y', labelleft=False)
        axR.xaxis.set_label_position('top')
        axR.xaxis.tick_top()

        if row == 0:
            axR.set_xlabel("Fragmentation contribution (|frag| / total turnover)", fontsize=14, labelpad=15)
        else:
            axR.tick_params(axis='x', labelbottom=False, labeltop=False)

        axR.grid(True)

    fig.text(
        0.5, 0.01,
        rf'Plume ID: {plume_id} | $w_s = {w}\ \mathrm{{m}}\cdot\mathrm{{d}}^{{-1}}$ | $K = {k}$',
        ha='center', va='bottom', fontsize=12
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=300)
    plt.close()
    # plt.show()


def plot_mean_frag_agg_rates(plume_frag_df, plume_id, w, k, save_path):
    """
    Plot depth profiles of mean fragmentation and aggregation rates
    (smoothed with a UnivariateSpline) for a single plume.
 
    Parameters
    ----------
    plume_frag_df : pd.DataFrame
        Must contain: 'depth_binned',
        'frag_rate_mean', 'frag_rate_std',
        'agg_rate_mean',  'agg_rate_std'.
    plume_id : str or int
    w : int or float
    k : int or float
    save_path : str
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
 
    depth_smooth = np.linspace(plume_frag_df['depth_binned'].min(),
                               plume_frag_df['depth_binned'].max(), 200)
 
    # --- Fragmentation ---
    df = plume_frag_df.dropna(subset=['frag_rate_mean', 'frag_rate_std']
                                ).sort_values('depth_binned')
    axF = axes[1]
    axF.invert_yaxis()

    axF.scatter(df['frag_rate_mean'], df['depth_binned'],
                facecolors='none', edgecolors='red', s=50, linewidths=1.5)
    sp = UnivariateSpline(df['depth_binned'], df['frag_rate_mean'], s=0.1)
    fr_s = sp(depth_smooth)
    axF.plot(fr_s, depth_smooth, color='red', linewidth=2)
    axF.fill_betweenx(depth_smooth,
                      fr_s - df['frag_rate_std'].mean(),
                      fr_s + df['frag_rate_std'].mean(),
                      color='red', alpha=0.2)
    axF.axvline(0, color='k', linestyle='--')
    axF.axvline(df['frag_rate_mean'].mean(), color='red',
                linestyle='--', label='Mean')
    axF.set_xlabel("Mean Fragmentation rate ($d^{-1}$)", fontsize=14, labelpad=15)
    axF.xaxis.tick_top()
    axF.grid(True)
    axF.legend()

    # --- Aggregation ---
    df = plume_frag_df.dropna(subset=['agg_rate_mean', 'agg_rate_std']
                                ).sort_values('depth_binned')
    axA = axes[0]
    axA.scatter(df['agg_rate_mean'], df['depth_binned'],
                facecolors='none', edgecolors='blue', s=50, linewidths=1.5)
    sp = UnivariateSpline(df['depth_binned'], df['agg_rate_mean'], s=0.025)
    ag_s = sp(depth_smooth)
    axA.plot(ag_s, depth_smooth, color='blue', linewidth=2)
    axA.fill_betweenx(depth_smooth,
                      ag_s - df['agg_rate_std'].mean(),
                      ag_s + df['agg_rate_std'].mean(),
                      color='blue', alpha=0.2)
    axA.axvline(0, color='k', linestyle='--')
    axA.axvline(df['agg_rate_mean'].mean(), color='blue',
                linestyle='--', label='Mean')
    axA.set_ylabel("Depth (m)", fontsize=13)
    axA.set_xlabel("Mean Aggregation rate ($d^{-1}$)", fontsize=14, labelpad=15)
    axA.xaxis.tick_top()
    axA.grid(True)
    axA.legend()
 
    fig.text(
        0.5, 0.01,
        rf'Plume ID: {plume_id} | $w_s = {w}\ \mathrm{{m}}\cdot\mathrm{{d}}^{{-1}}$ | $K = {k}$',
        ha='center', va='bottom', fontsize=12,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_mean_frag_agg_contrib(plume_frag_df, plume_id, w, k, save_path):
    """
    Plot depth profiles of the mean absolute contribution of fragmentation and
    aggregation to total large-particle turnover.
 
    Parameters
    ----------
    plume_frag_df : pd.DataFrame
        Must contain: 'depth_binned',
        'frag_contrib_mean', 'frag_contrib_std',
        'agg_contrib_mean',  'agg_contrib_std'.
    plume_id : str or int
    w : int or float
    k : int or float
    save_path : str
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
 
    depth_smooth = np.linspace(plume_frag_df['depth_binned'].min(),
                               plume_frag_df['depth_binned'].max(), 200)
 
    # --- Fragmentation contribution ---
    df   = plume_frag_df.dropna(
               subset=['frag_contrib_mean', 'frag_contrib_std']
           ).sort_values('depth_binned')
    axF  = axes[1]
    axF.invert_yaxis()
    axF.scatter(df['frag_contrib_mean'], df['depth_binned'],
                facecolors='none', edgecolors='red', s=50, linewidths=1.5)
    sp   = UnivariateSpline(df['depth_binned'], df['frag_contrib_mean'], s=0.1)
    fr_s = sp(depth_smooth)
    axF.plot(fr_s, depth_smooth, color='red', linewidth=2)
    axF.fill_betweenx(depth_smooth,
                      fr_s - df['frag_contrib_std'].mean(),
                      fr_s + df['frag_contrib_std'].mean(),
                      color='red', alpha=0.2)
    axF.axvline(0, color='k', linestyle='--')
    axF.axvline(df['frag_contrib_mean'].mean(), color='red',
                linestyle='--', label='Mean')
    axF.set_xlabel("Fragmentation contribution", fontsize=14, labelpad=15)
    axF.xaxis.tick_top()
    axF.grid(True)
    axF.legend()

    # --- Aggregation contribution ---
    df = plume_frag_df.dropna(
               subset=['agg_contrib_mean', 'agg_contrib_std']
           ).sort_values('depth_binned')
    axA = axes[0]
    axA.scatter(df['agg_contrib_mean'], df['depth_binned'],
                facecolors='none', edgecolors='blue', s=50, linewidths=1.5)
    sp = UnivariateSpline(df['depth_binned'], df['agg_contrib_mean'], s=0.025)
    ag_s = sp(depth_smooth)
    axA.plot(ag_s, depth_smooth, color='blue', linewidth=2)
    axA.fill_betweenx(depth_smooth,
                      ag_s - df['agg_contrib_std'].mean(),
                      ag_s + df['agg_contrib_std'].mean(),
                      color='blue', alpha=0.2)
    axA.axvline(0, color='k', linestyle='--')
    axA.axvline(df['agg_contrib_mean'].mean(), color='blue',
                linestyle='--', label='Mean')
    axA.set_ylabel("Depth (m)", fontsize=13)
    axA.set_xlabel("Aggregation contribution", fontsize=14, labelpad=15)
    axA.xaxis.tick_top()
    axA.grid(True)
    axA.legend()

    fig.text(
        0.5, 0.01,
        rf'Plume ID: {plume_id} | $w_s = {w}\ \mathrm{{m}}\cdot\mathrm{{d}}^{{-1}}$ | $K = {k}$',
        ha='center', va='bottom', fontsize=12,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=300)
    plt.close()


# -----------------------------
# Uncertainty budget functions
# -----------------------------

def get_global_profile(df, ws_val, k_val, target_col):
    """
    Extracts the global mean depth profile.
    Step A: Median across temporal bins for each plume (removes noise).
    Step B: Mean and Standard Error across all plumes.

    BUG FIX: plume_id (e.g. 'plume_1') is NOT unique across floats - the
    same plume_id string is reused for different WMOs (e.g. 'plume_1'
    exists for 7 different WMOs in the North Atlantic dataset; 'plume_2'
    for 6). Grouping by 'plume_id' alone silently merges distinct plume
    events from different floats into a single group, which (a) mixes
    temporal-bin values from unrelated physical events into one "median",
    and (b) undercounts the true number of independent plumes feeding the
    natural inter-plume variability estimate (e.g. collapsing to 5 groups
    instead of the true ~17). This directly affects the "Natural
    Variability" percentage in the uncertainty budget. Grouping by
    ['WMO', 'plume_id', 'depth_binned'] fixes this.
    """
    subset = df[(df['w_s_m_d'] == ws_val) & (df['K'] == k_val)].copy()
    subset = subset.dropna(subset=[target_col]) # Drop NaNs for safety

    # 1. Median for each individual plume event (WMO + plume_id) & depth bin
    plume_medians = subset.groupby(['WMO', 'plume_id', 'depth_binned'])[target_col].median().reset_index()

    # 2. Global Mean, Std, and Count across different plumes
    global_stats = plume_medians.groupby('depth_binned')[target_col].agg(['mean', 'std', 'count']).reset_index()

    # 3. Standard Error (SE = std / sqrt(n))
    global_stats['se'] = global_stats['std'] / np.sqrt(global_stats['count'])
    global_stats = global_stats.rename(columns={'mean': f'{target_col}_mean'})

    return global_stats


# Main Uncertainty Processing Function

def compute_uncertainty_budget(df, target_var, CENTRAL_WS, CENTRAL_K, WS_MIN, WS_MAX, K_MIN, K_MAX, apply_wbbl_error=True, is_fraction=False):
    """
    Computes the total uncertainty budget for a specified target variable across depth bins.

    This function calculates both natural variability (inter-plume distribution) and 
    systematic uncertainties (parameter sensitivities) for a given variable, combining 
    them using the square root of the sum of squares.

    Parameters
    ----------
    df : pandas.DataFrame
        The main dataset containing fragmentation results across different parameter combinations.
    target_var : str
        The name of the variable to process (e.g., 'frag_rate' or 'contrib_frag_tot_turnover').
    apply_wbbl_error : bool, default True
        If True, incorporates the large-particle sinking speed ($W_{bbl}$) uncertainty 
        into the total budget. Set to False for relative fraction variables.
    is_fraction : bool, default False
        If True, clips the final lower and upper bounds to a [0, 1] range, ensuring 
        relative contributions do not logically drop below 0% or exceed 100%.

    Returns
    -------
    pandas.DataFrame
        A cleaned dataframe containing the depth bins, mean values, individual 
        uncertainty components (deltas), and the final combined lower and upper bounds.
    """
    print(f"\nProcessing uncertainty for: {target_var}...")

    # --- A. Baseline & Natural Variability ---
    baseline_df = get_global_profile(df, CENTRAL_WS, CENTRAL_K, target_var)
    
    # Dynamic t-distribution multiplier based on actual sample size (n)
    
    # Degrees of freedom = n - 1
    dof = baseline_df['count'] - 1
    
    # Use np.where to calculate exact t-multiplier. If dof <= 0, set multiplier to 0 to avoid crash.
    t_mult = np.where(dof > 0, t.ppf(0.975, dof), 0)
    
    # 95% Confidence Interval = t * SE
    baseline_df['delta_natural'] = t_mult * baseline_df['se']

    # --- B. Ws Uncertainty ---
    ws_min_prof = get_global_profile(df, WS_MIN, CENTRAL_K, target_var)
    ws_max_prof = get_global_profile(df, WS_MAX, CENTRAL_K, target_var)

    baseline_df = baseline_df.merge(ws_min_prof[['depth_binned', f'{target_var}_mean']], on='depth_binned', how='left', suffixes=('', '_ws_min'))
    baseline_df = baseline_df.merge(ws_max_prof[['depth_binned', f'{target_var}_mean']], on='depth_binned', how='left', suffixes=('', '_ws_max'))

    baseline_df['delta_ws_lower'] = np.abs(baseline_df[f'{target_var}_mean'] - baseline_df[f'{target_var}_mean_ws_min'])
    baseline_df['delta_ws_upper'] = np.abs(baseline_df[f'{target_var}_mean_ws_max'] - baseline_df[f'{target_var}_mean'])

    # --- C. K Uncertainty ---
    k_min_prof = get_global_profile(df, CENTRAL_WS, K_MIN, target_var)
    k_max_prof = get_global_profile(df, CENTRAL_WS, K_MAX, target_var)

    baseline_df = baseline_df.merge(k_min_prof[['depth_binned', f'{target_var}_mean']], on='depth_binned', how='left', suffixes=('', '_k_min'))
    baseline_df = baseline_df.merge(k_max_prof[['depth_binned', f'{target_var}_mean']], on='depth_binned', how='left', suffixes=('', '_k_max'))

    baseline_df['delta_k_lower'] = np.abs(baseline_df[f'{target_var}_mean'] - baseline_df[f'{target_var}_mean_k_min'])
    baseline_df['delta_k_upper'] = np.abs(baseline_df[f'{target_var}_mean_k_max'] - baseline_df[f'{target_var}_mean'])

    # --- D. Wbbl Uncertainty ---
    if apply_wbbl_error and f'{target_var}_wbbl_lower' in df.columns:
        wbbl_lower_prof = get_global_profile(df, CENTRAL_WS, CENTRAL_K, f'{target_var}_wbbl_lower')
        wbbl_upper_prof = get_global_profile(df, CENTRAL_WS, CENTRAL_K, f'{target_var}_wbbl_upper')

        baseline_df = baseline_df.merge(wbbl_lower_prof[['depth_binned', f'{target_var}_wbbl_lower_mean']], on='depth_binned', how='left')
        baseline_df = baseline_df.merge(wbbl_upper_prof[['depth_binned', f'{target_var}_wbbl_upper_mean']], on='depth_binned', how='left')

        baseline_df['delta_wbbl_lower'] = np.abs(baseline_df[f'{target_var}_mean'] - baseline_df[f'{target_var}_wbbl_lower_mean'])
        baseline_df['delta_wbbl_upper'] = np.abs(baseline_df[f'{target_var}_wbbl_upper_mean'] - baseline_df[f'{target_var}_mean'])
    else:
        baseline_df['delta_wbbl_lower'] = 0
        baseline_df['delta_wbbl_upper'] = 0

    # Clean up NaNs from merged extreme bounds
    uncert_cols = ['delta_ws_lower', 'delta_ws_upper', 'delta_k_lower', 'delta_k_upper', 'delta_wbbl_lower', 'delta_wbbl_upper']
    baseline_df[uncert_cols] = baseline_df[uncert_cols].fillna(0)

    # --- E. Combine Uncertainties (Quadratic Sum) ---
    baseline_df['total_uncert_lower'] = np.sqrt(
        baseline_df['delta_natural']**2 + baseline_df['delta_ws_lower']**2 +
        baseline_df['delta_k_lower']**2 + baseline_df['delta_wbbl_lower']**2
    )

    baseline_df['total_uncert_upper'] = np.sqrt(
        baseline_df['delta_natural']**2 + baseline_df['delta_ws_upper']**2 +
        baseline_df['delta_k_upper']**2 + baseline_df['delta_wbbl_upper']**2
    )

    # Calculate final absolute bounds
    baseline_df['lower_bound'] = baseline_df[f'{target_var}_mean'] - baseline_df['total_uncert_lower']
    baseline_df['upper_bound'] = baseline_df[f'{target_var}_mean'] + baseline_df['total_uncert_upper']

    # Apply logic clipping if it is a relative fraction
    if is_fraction:
        baseline_df['lower_bound'] = baseline_df['lower_bound'].clip(lower=0.0)
        baseline_df['upper_bound'] = baseline_df['upper_bound'].clip(upper=1.0)

    # Return cleaned dataframe
    cols_to_keep = [
        'depth_binned', 'count', f'{target_var}_mean', 
        'delta_natural', 'delta_ws_lower', 'delta_ws_upper', 
        'delta_k_lower', 'delta_k_upper', 'delta_wbbl_lower', 'delta_wbbl_upper',
        'total_uncert_lower', 'total_uncert_upper', 'lower_bound', 'upper_bound'
    ]
    return baseline_df[cols_to_keep]


def compute_global_uncertainty_contribution(uncert_df):
    """
    Takes the depth-binned output of compute_uncertainty_budget and integrates 
    the variances to provide a single global water-column percentage contribution 
    for each uncertainty source.
    """
    
    global_summary = {}
    
    for bound in ['lower', 'upper']:
        # Define the exact column suffixes based on the bound
        sfx = '_lower' if bound == 'lower' else '_upper'
        
        # 1. Calculate the sum of squared deltas across all depth bins (Integrated Variance)
        var_natural = (uncert_df['delta_natural'] ** 2).sum()
        var_ws      = (uncert_df[f'delta_ws{sfx}'] ** 2).sum()
        var_k       = (uncert_df[f'delta_k{sfx}'] ** 2).sum()
        var_wbbl    = (uncert_df[f'delta_wbbl{sfx}'] ** 2).sum()
        
        # 2. Total integrated variance
        total_var   = var_natural + var_ws + var_k + var_wbbl
        
        # 3. Calculate global percentage contribution
        global_summary[f'Natural Variability ({bound})'] = (var_natural / total_var) * 100
        global_summary[f'w_bbs Sensitivity ({bound})']   = (var_ws / total_var) * 100
        global_summary[f'K Sensitivity ({bound})']       = (var_k / total_var) * 100
        global_summary[f'W_bbl Regression Error ({bound})'] = (var_wbbl / total_var) * 100

    # Convert to a clean, readable DataFrame
    res_df = pd.DataFrame.from_dict(global_summary, orient='index', columns=['Global_Contribution_Percentage'])
    return res_df.round(1)


# -----------------------------------------------------------------------------
# UVP vs. bbp-spike comparison plots
#
# Added to support the UVP-vs-bbp fragmentation-rate comparison (comment #43
# follow-up): overlay the depth-resolved mean +/- total-uncertainty envelope
# from the UVP-based pipeline (Fragmentation_rates.py /
# Compute_rate_uncertainties.py) against the bbp-spike-based pipeline
# (Fragmentation_rates_BBP_spikes.py / Compute_rate_uncertainties_BBP_spikes.py)
# on the same axes, one function per target variable (frag_rate = signed
# Dbbl, contrib_frag_tot_turnover = signed D*bbl = Dbbl/(Dbbl+mbbl)). Both
# input dataframes are the output of compute_uncertainty_budget(), i.e. they
# already carry 'depth_binned', '{target}_mean', 'lower_bound', 'upper_bound'.
# -----------------------------------------------------------------------------

def plot_mean_frag_rate_prof(ax, UVP_frag_rate_uncertainty_df, BBP_frag_rate_uncertainty_df,
                              subplot_indice='a', labelsize=17, l=8, w=3, pad=8,
                              linewidth=4, grid_lw=1, uvp_color="#3E0851",
                              bbp_color="#F9E856"):
    """
    Overlay UVP-based and bbp-spike-based mean fragmentation-rate (frag_rate,
    i.e. signed Dbbl) depth profiles, each with its total-uncertainty envelope,
    on a single provided axis.

    Styling matches the manuscript's other paired-panel depth-profile figures:
    x axis (labels/ticks/tick labels) on TOP, y axis on the left with a
    200 m major-tick spacing, panel letter top-left, and a two-tone
    legend patch for the shared uncertainty envelope.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to draw on (caller owns the figure/layout).
    UVP_frag_rate_uncertainty_df, BBP_frag_rate_uncertainty_df : pd.DataFrame
        Output of frag_func.compute_uncertainty_budget(..., target_var='frag_rate').
        Must contain 'depth_binned', 'frag_rate_mean', 'lower_bound', 'upper_bound'.
    subplot_indice : str
        Panel letter drawn in the top-left corner (e.g. 'a').
    labelsize, l, w, pad, linewidth, grid_lw : numeric
        Styling parameters, matching the conventions used elsewhere in this module.
    uvp_color, bbp_color : str
        Line/fill colors for the UVP and bbp-spike profiles respectively.
    """
    ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)

    # UVP part - mean, dashed bounds, and shaded uncertainty envelope
    ax.plot(UVP_frag_rate_uncertainty_df['frag_rate_mean'],
            UVP_frag_rate_uncertainty_df['depth_binned'],
            color=uvp_color, linewidth=linewidth, zorder=3)
    ax.plot(UVP_frag_rate_uncertainty_df['lower_bound'],
            UVP_frag_rate_uncertainty_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(UVP_frag_rate_uncertainty_df['upper_bound'],
            UVP_frag_rate_uncertainty_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(UVP_frag_rate_uncertainty_df['depth_binned'],
                      UVP_frag_rate_uncertainty_df['lower_bound'],
                      UVP_frag_rate_uncertainty_df['upper_bound'],
                      color=uvp_color, alpha=0.3, zorder=2)

    # bbp-spikes part
    ax.plot(BBP_frag_rate_uncertainty_df['frag_rate_mean'],
            BBP_frag_rate_uncertainty_df['depth_binned'],
            color=bbp_color, linewidth=linewidth, zorder=3)
    ax.plot(BBP_frag_rate_uncertainty_df['lower_bound'],
            BBP_frag_rate_uncertainty_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(BBP_frag_rate_uncertainty_df['upper_bound'],
            BBP_frag_rate_uncertainty_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(BBP_frag_rate_uncertainty_df['depth_binned'],
                      BBP_frag_rate_uncertainty_df['lower_bound'],
                      BBP_frag_rate_uncertainty_df['upper_bound'],
                      color=bbp_color, alpha=0.3, zorder=2)

    # x axis on top
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    # y axis on the left, 200 m ticks, inverted (depth increases downward)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(200))
    ax.yaxis.tick_left()
    ax.yaxis.set_label_position('left')
    ax.invert_yaxis()

    ax.set_ylabel("Depth (m)", size=labelsize, labelpad=pad)
    ax.set_xlabel(r"$D_{\mathrm{bbl}}$ ($d^{-1}$)", size=labelsize, labelpad=pad)
    ax.tick_params(axis='y', labelsize=labelsize, pad=pad, length=l, width=w)
    ax.tick_params(axis='x', labelsize=labelsize, pad=pad, length=l, width=w)
    ax.set_xlim(-0.04, 0.17)

    # --- Subplot indice ---
    ax.text(
        0.04, 0.94, subplot_indice,
        color='black', fontsize=30,
        ha='center', va='center',
        fontfamily='serif', fontweight='bold',
        transform=ax.transAxes
    )

    # Legend: line + line + fused two-tone uncertainty patch
    legend_handles = [
        Line2D([0], [0], color=uvp_color, lw=linewidth),
        Line2D([0], [0], color=bbp_color, lw=linewidth),
        (
            Patch(facecolor=uvp_color, alpha=0.35, edgecolor=uvp_color, linewidth=2),
            Patch(facecolor=bbp_color, alpha=0.35, edgecolor=bbp_color, linewidth=2),
        ),
    ]
    legend_labels = [r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$", r"$D_{\mathrm{bbl}_{\mathrm{BBP}}}$", "Uncertainties"]
    ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        fontsize=labelsize,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    )

    for spine in ax.spines.values():
        spine.set_linewidth(2)


def plot_median_frag_rate_prof_robust(ax, UVP_frag_rate_uncertainty_robust_df,
                                       BBP_frag_rate_uncertainty_robust_df,
                                       subplot_indice='a', labelsize=17, l=8, w=3, pad=8,
                                       linewidth=4, grid_lw=1, uvp_color="#3E0851",
                                       bbp_color="#F9E856", x_axis_side='top',
                                       y_axis_side='left'):
    """
    ROBUST counterpart to plot_mean_frag_rate_prof(): plots the median +
    bootstrap-CI fragmentation-rate profile produced by Compute_rate_
    uncertainties_robust.py (Global_Uncert_Budget_FragRate_Robust.csv),
    instead of the mean + t x SE profile from Compute_rate_uncertainties.py -
    the same median+bootstrap-CI treatment used for
    plot_median_frag_contrib_prof_robust(), applied here to frag_rate so the
    two panels of a comparison figure can both be drawn the robust way.

    Kept fully separate from plot_mean_frag_rate_prof() for the same reason
    plot_median_frag_contrib_prof_robust() is separate from plot_mean_frag_
    contrib_prof(): the input column is named 'frag_rate_median' rather than
    'frag_rate_mean', and keeping this as its own function means the
    original mean/SE code path is never at risk of being altered while using
    the robust alternative.

    Unlike plot_mean_frag_rate_prof(), the x axis here is left at its
    natural (auto-scaled) limits rather than a fixed (-0.04, 0.17) window -
    matching the natural-axis convention used for the contribution panels,
    so nothing is clipped if the robust bounds happen to fall outside that
    fixed range.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    UVP_frag_rate_uncertainty_robust_df, BBP_frag_rate_uncertainty_robust_df : pd.DataFrame
        Output of Compute_rate_uncertainties_robust.py. Must contain
        'depth_binned', 'frag_rate_median', 'lower_bound', 'upper_bound'.
    subplot_indice, labelsize, l, w, pad, linewidth, grid_lw, uvp_color, bbp_color :
        Same as plot_mean_frag_rate_prof.
    x_axis_side : {'top', 'bottom'}, default 'top'
        Which side of the axes the x-axis ticks/label are drawn on.
    y_axis_side : {'left', 'right'}, default 'left'
        Which side of the axes the y-axis ticks/label are drawn on.
    """
    ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=grid_lw*2, zorder=1)
    # bbp-spikes part drawn FIRST and at LOWER zorder, so it always sits in
    # the background regardless of draw order - previously both series used
    # the same zorder (3 for the line, 2 for bounds/fill), which meant
    # whichever was drawn second (bbp-spikes) actually ended up on top.
    ax.plot(BBP_frag_rate_uncertainty_robust_df['frag_rate_median'],
            BBP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linewidth=linewidth, zorder=3)
    ax.plot(BBP_frag_rate_uncertainty_robust_df['lower_bound'],
            BBP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(BBP_frag_rate_uncertainty_robust_df['upper_bound'],
            BBP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(BBP_frag_rate_uncertainty_robust_df['depth_binned'],
                      BBP_frag_rate_uncertainty_robust_df['lower_bound'],
                      BBP_frag_rate_uncertainty_robust_df['upper_bound'],
                      color=bbp_color, alpha=0.3, zorder=2)

    # UVP part drawn SECOND and at a HIGHER zorder, so it is always in the
    # foreground (median line, dashed bounds, and shaded uncertainty
    # envelope all sit above the bbp-spikes equivalents).
    ax.plot(UVP_frag_rate_uncertainty_robust_df['frag_rate_median'],
            UVP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linewidth=linewidth, zorder=6)
    ax.plot(UVP_frag_rate_uncertainty_robust_df['lower_bound'],
            UVP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=5)
    ax.plot(UVP_frag_rate_uncertainty_robust_df['upper_bound'],
            UVP_frag_rate_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=5)
    ax.fill_betweenx(UVP_frag_rate_uncertainty_robust_df['depth_binned'],
                      UVP_frag_rate_uncertainty_robust_df['lower_bound'],
                      UVP_frag_rate_uncertainty_robust_df['upper_bound'],
                      color=uvp_color, alpha=0.3, zorder=4)

    # x axis on the requested side, natural (auto-scaled) limits - no
    # fixed/clipped window
    if x_axis_side == 'top':
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
    else:
        ax.xaxis.tick_bottom()
        ax.xaxis.set_label_position('bottom')

    # y axis on the requested side, 200 m ticks, inverted (depth increases
    # downward). tick_right()/tick_left() move the tick MARKS; the explicit
    # labelleft/labelright pair below is needed on top of that to guarantee
    # the tick LABELS also move (not just the axis label text) regardless of
    # matplotlib defaults/backend.
    ax.yaxis.set_major_locator(mticker.MultipleLocator(200))
    if y_axis_side == 'right':
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position('right')
    else:
        ax.yaxis.tick_left()
        ax.yaxis.set_label_position('left')
    ax.invert_yaxis()

    ax.set_ylabel("Depth (m)", size=labelsize, labelpad=pad)
    ax.set_xlabel(r"$D_{\mathrm{bbl}}$ ($d^{-1}$)", size=labelsize, labelpad=pad)
    ax.tick_params(axis='y', labelsize=labelsize, pad=pad, length=l, width=w,
                    labelleft=(y_axis_side == 'left'), labelright=(y_axis_side == 'right'))
    ax.tick_params(axis='x', labelsize=labelsize, pad=pad, length=l, width=w)

    # --- Subplot indice ---
    ax.text(
        0.04, 0.94, subplot_indice,
        color='black', fontsize=30,
        ha='center', va='center',
        fontfamily='serif', fontweight='bold',
        transform=ax.transAxes
    )

    # Legend: line + line + fused two-tone uncertainty patch (same convention
    # as plot_mean_frag_rate_prof)
    legend_handles = [
        Line2D([0], [0], color=uvp_color, lw=linewidth),
        Line2D([0], [0], color=bbp_color, lw=linewidth),
        (
            Patch(facecolor=uvp_color, alpha=0.35, edgecolor=uvp_color, linewidth=2),
            Patch(facecolor=bbp_color, alpha=0.35, edgecolor=bbp_color, linewidth=2),
        ),
    ]
    legend_labels = [r"$\mathrm{bbl}_{\mathrm{UVP}}$", r"$\mathrm{bbl}_{\mathrm{BBP}}$", "Uncertainties"]
    ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        fontsize=labelsize/1.25,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    )

    for spine in ax.spines.values():
        spine.set_linewidth(2)


def _data_extent(*value_arrays):
    """Min/max across all finite values in the given arrays (or None if empty)."""
    vals = np.concatenate([np.asarray(v, dtype=float) for v in value_arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None
    return vals.min(), vals.max()


def _make_squeeze_transform(compress=0.12):
    """
    Build a piecewise-linear forward/inverse transform pair for a matplotlib
    'function' scale that is the identity on [0, 1] (where D*bbl/f_frag is
    physically interpretable) and compresses everything outside that window
    by `compress` (e.g. 0.12 means 1 data unit beyond 0 or 1 only takes up
    12% as much visual width as 1 data unit inside [0, 1]).

    This lets the axis show the full range actually present in the data -
    so a depth where the mean is, say, -0.8 or +2.3 is still visible exactly
    where it is - while still giving [0, 1] the bulk of the visual space,
    with a visible "squeeze" past each boundary instead of a hard clip.
    """
    def forward(x):
        x = np.asarray(x, dtype=float)
        return np.where(x < 0, x * compress,
               np.where(x > 1, 1 + (x - 1) * compress, x))

    def inverse(x):
        x = np.asarray(x, dtype=float)
        return np.where(x < 0, x / compress,
               np.where(x > 1, 1 + (x - 1) / compress, x))

    return forward, inverse


def _draw_axis_cut_marks_at(ax, x0, y_center=1.0, dx=0.02, dy=0.016, spacing=0.014):
    """
    Draw the standard "broken/cut axis" double-diagonal-tick symbol at data
    x-coordinate x0 (e.g. 0 or 1), at height y_center in axes-fraction
    (blended transform: x in data coords, y in axes coords), marking the
    point where the axis scale switches from identity to the compressed
    region beyond it.
    """
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    kwargs = dict(transform=trans, color='black', clip_on=False,
                   linewidth=1.6, zorder=10, solid_capstyle='round')
    for offset in (-spacing / 2, spacing / 2):
        yc = y_center + offset
        ax.plot([x0 - dx, x0 + dx], [yc - dy, yc + dy], **kwargs)


def _apply_squeezed_01_axis_style(ax, subplot_indice, labelsize, l, w, pad,
                                    uvp_series_list=None, bbp_series_list=None,
                                    x_axis_side='top', y_axis_side='left',
                                    show_y_ticklabels=False):
    """
    Shared axis styling for the D*bbl / f_frag panel: y axis on the left
    (200 m ticks, inverted), x axis on top, labeled f_frag, subplot-indice
    label, spine width. The x axis is left at its natural (auto-scaled)
    limits - no compression/squeeze scale, no forced [0,1] window, no cut
    marks - so whatever range the plotted mean/median and uncertainty bounds
    actually span is shown as-is, unclipped.

    `uvp_series_list`/`bbp_series_list` are accepted for backward
    compatibility with callers but are no longer used to compute a custom
    xlim/scale - matplotlib's default autoscaling handles that from the data
    already plotted on `ax`.

    `x_axis_side`/`y_axis_side` control which side of the axes the x/y axis
    ticks and label are drawn on ('top'/'bottom' and 'left'/'right'
    respectively), instead of hardcoding top/left - so callers (e.g. a
    stacked-panel figure that wants panel b's x axis on top and panel c's on
    the bottom, both with the y axis on the right) can set this per call.
    `show_y_ticklabels` controls whether the y tick labels are drawn at all
    (default False, matching the original hidden-y-tick-labels convention
    for this panel).

    Factored out of plot_mean_frag_contrib_prof so that alternative
    (e.g. robust median + bootstrap-CI) variants can reuse the exact same
    visual convention without duplicating/diverging the styling logic.
    """
    ax.yaxis.set_major_locator(mticker.MultipleLocator(200))
    if y_axis_side == 'right':
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position('right')
    else:
        ax.yaxis.tick_left()
        ax.yaxis.set_label_position('left')
    ax.invert_yaxis()

    if x_axis_side == 'top':
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
    else:
        ax.xaxis.tick_bottom()
        ax.xaxis.set_label_position('bottom')

    # Y-axis title ("Depth (m)") - previously hardcoded to "" (blank), which
    # assumed this panel always shared an axis with a neighboring panel that
    # already showed it. Now tied to show_y_ticklabels: whenever the tick
    # labels are shown on this panel, the axis title is shown too (matching
    # plot_median_frag_rate_prof_robust's own "Depth (m)" label).
    ax.set_ylabel("Depth (m)" if show_y_ticklabels else "", size=labelsize, labelpad=pad)
    ax.tick_params(axis='y', labelsize=labelsize, pad=pad, length=l, width=w,
                    labelleft=(show_y_ticklabels and y_axis_side == 'left'),
                    labelright=(show_y_ticklabels and y_axis_side == 'right'))
    ax.tick_params(axis='x', labelsize=labelsize, pad=pad, length=l, width=w)
    ax.set_xlabel(r'$f_{\mathrm{frag}}$', size=labelsize, labelpad=pad)

    ax.text(
        0.04, 0.94, subplot_indice,
        color='black', fontsize=30,
        ha='center', va='center',
        fontfamily='serif', fontweight='bold',
        transform=ax.transAxes
    )

    for spine in ax.spines.values():
        spine.set_linewidth(2)


def plot_mean_frag_contrib_prof(ax, UVP_frag_contrib_uncertainty_df, BBP_frag_contrib_uncertainty_df,
                                 subplot_indice='b', labelsize=17, l=8, w=3, pad=8,
                                 linewidth=4, grid_lw=1, uvp_color="#3E0851",
                                 bbp_color="#F9E856"):
    """
    Overlay UVP-based and bbp-spike-based mean fragmentation-contribution
    (contrib_frag_tot_turnover, i.e. signed D*bbl = Dbbl/(Dbbl+mbbl)) depth
    profiles, each with its total-uncertainty envelope, on a single provided
    axis.

    The x axis gives [0, 1] (the physically interpretable D*bbl window) the
    bulk of the visual space, but per Nathan's comment #43 negative/out-of-
    [0,1] D*bbl values are real method-uncertainty information, not noise to
    be clipped away - so rather than hard-clipping at 0/1, the axis beyond
    each boundary is compressed (squeezed) rather than cut off entirely: any
    depth whose value exceeds the [0, 1] window is still visible exactly
    where it falls, just in a visually compressed region past a "cut" mark
    at the 0/1 boundary. See _make_squeeze_transform()/_draw_axis_cut_marks_at().

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    UVP_frag_contrib_uncertainty_df, BBP_frag_contrib_uncertainty_df : pd.DataFrame
        Output of frag_func.compute_uncertainty_budget(...,
        target_var='contrib_frag_tot_turnover'). Must contain 'depth_binned',
        'contrib_frag_tot_turnover_mean', 'lower_bound', 'upper_bound'.
    subplot_indice, labelsize, l, w, pad, linewidth, grid_lw, uvp_color, bbp_color :
        Same as plot_mean_frag_rate_prof.
    """
    ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)

    # UVP part
    ax.plot(UVP_frag_contrib_uncertainty_df['contrib_frag_tot_turnover_mean'],
            UVP_frag_contrib_uncertainty_df['depth_binned'],
            color=uvp_color, linewidth=linewidth, zorder=3)
    ax.plot(UVP_frag_contrib_uncertainty_df['lower_bound'],
            UVP_frag_contrib_uncertainty_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(UVP_frag_contrib_uncertainty_df['upper_bound'],
            UVP_frag_contrib_uncertainty_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(UVP_frag_contrib_uncertainty_df['depth_binned'],
                      UVP_frag_contrib_uncertainty_df['lower_bound'],
                      UVP_frag_contrib_uncertainty_df['upper_bound'],
                      color=uvp_color, alpha=0.3, zorder=2)

    # bbp-spikes part
    ax.plot(BBP_frag_contrib_uncertainty_df['contrib_frag_tot_turnover_mean'],
            BBP_frag_contrib_uncertainty_df['depth_binned'],
            color=bbp_color, linewidth=linewidth, zorder=3)
    ax.plot(BBP_frag_contrib_uncertainty_df['lower_bound'],
            BBP_frag_contrib_uncertainty_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(BBP_frag_contrib_uncertainty_df['upper_bound'],
            BBP_frag_contrib_uncertainty_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(BBP_frag_contrib_uncertainty_df['depth_binned'],
                      BBP_frag_contrib_uncertainty_df['lower_bound'],
                      BBP_frag_contrib_uncertainty_df['upper_bound'],
                      color=bbp_color, alpha=0.3, zorder=2)

    _apply_squeezed_01_axis_style(
        ax, subplot_indice, labelsize, l, w, pad,
        uvp_series_list=[
            UVP_frag_contrib_uncertainty_df['contrib_frag_tot_turnover_mean'],
            UVP_frag_contrib_uncertainty_df['lower_bound'],
            UVP_frag_contrib_uncertainty_df['upper_bound'],
        ],
        bbp_series_list=[
            BBP_frag_contrib_uncertainty_df['contrib_frag_tot_turnover_mean'],
            BBP_frag_contrib_uncertainty_df['lower_bound'],
            BBP_frag_contrib_uncertainty_df['upper_bound'],
        ],
    )


def plot_median_frag_contrib_prof_robust(ax, UVP_frag_contrib_uncertainty_robust_df,
                                          BBP_frag_contrib_uncertainty_robust_df,
                                          subplot_indice='b', labelsize=17, l=8, w=3, pad=8,
                                          linewidth=4, grid_lw=1, uvp_color="#3E0851",
                                          bbp_color="#F9E856", x_axis_side='top',
                                          y_axis_side='left', show_y_ticklabels=False):
    """
    ROBUST counterpart to plot_mean_frag_contrib_prof(): plots the median +
    bootstrap-CI fragmentation-contribution profile produced by
    Compute_rate_uncertainties_robust.py (Global_Uncert_Budget_ContribFrag_
    Robust.csv), instead of the mean + t x SE profile from
    Compute_rate_uncertainties.py.

    Why a separate function rather than a flag on plot_mean_frag_contrib_
    prof(): the input dataframes have a different central-tendency column
    name ('contrib_frag_tot_turnover_median' instead of '..._mean') and, more
    importantly, keeping this fully separate means the original mean/SE
    figure-generation code path is never at risk of being altered while
    exploring the robust alternative - exactly mirroring the choice to keep
    Compute_rate_uncertainties_robust.py independent of Compute_rate_
    uncertainties.py.

    All visual conventions (top x axis, [0,1] window at 1:1 scale with a
    compressed/cut-marked region beyond it, hidden y tick labels, subplot
    indice, spine width) are identical to plot_mean_frag_contrib_prof, via
    the shared _apply_squeezed_01_axis_style() helper - so the two figures
    are visually comparable side by side, differing only in the data drawn.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    UVP_frag_contrib_uncertainty_robust_df, BBP_frag_contrib_uncertainty_robust_df : pd.DataFrame
        Output of Compute_rate_uncertainties_robust.py. Must contain
        'depth_binned', 'contrib_frag_tot_turnover_median', 'lower_bound',
        'upper_bound'.
    subplot_indice, labelsize, l, w, pad, linewidth, grid_lw, uvp_color, bbp_color :
        Same as plot_mean_frag_rate_prof.
    x_axis_side : {'top', 'bottom'}, default 'top'
        Which side of the axes the x-axis ticks/label are drawn on.
    y_axis_side : {'left', 'right'}, default 'left'
        Which side of the axes the y-axis ticks/label are drawn on.
    show_y_ticklabels : bool, default False
        Whether to draw the y tick labels on this panel at all.
    """
    ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)

    # bbp-spikes part drawn FIRST and at LOWER zorder, so it always sits in
    # the background regardless of draw order - previously both series used
    # the same zorder (3 for the line, 2 for bounds/fill), which meant
    # whichever was drawn second (bbp-spikes) actually ended up on top.
    ax.plot(BBP_frag_contrib_uncertainty_robust_df['contrib_frag_tot_turnover_median'],
            BBP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linewidth=linewidth, zorder=3)
    ax.plot(BBP_frag_contrib_uncertainty_robust_df['lower_bound'],
            BBP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.plot(BBP_frag_contrib_uncertainty_robust_df['upper_bound'],
            BBP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=bbp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=2)
    ax.fill_betweenx(BBP_frag_contrib_uncertainty_robust_df['depth_binned'],
                      BBP_frag_contrib_uncertainty_robust_df['lower_bound'],
                      BBP_frag_contrib_uncertainty_robust_df['upper_bound'],
                      color=bbp_color, alpha=0.3, zorder=2)

    # UVP part drawn SECOND and at a HIGHER zorder, so it is always in the
    # foreground (median line, dashed bounds, and shaded uncertainty
    # envelope all sit above the bbp-spikes equivalents).
    ax.plot(UVP_frag_contrib_uncertainty_robust_df['contrib_frag_tot_turnover_median'],
            UVP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linewidth=linewidth, zorder=6)
    ax.plot(UVP_frag_contrib_uncertainty_robust_df['lower_bound'],
            UVP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=5)
    ax.plot(UVP_frag_contrib_uncertainty_robust_df['upper_bound'],
            UVP_frag_contrib_uncertainty_robust_df['depth_binned'],
            color=uvp_color, linestyle='--', linewidth=linewidth - 1, alpha=0.4, zorder=5)
    ax.fill_betweenx(UVP_frag_contrib_uncertainty_robust_df['depth_binned'],
                      UVP_frag_contrib_uncertainty_robust_df['lower_bound'],
                      UVP_frag_contrib_uncertainty_robust_df['upper_bound'],
                      color=uvp_color, alpha=0.3, zorder=4)

    ax.axvline(x=0, color='black', linestyle='--', linewidth=grid_lw*2)
    ax.axvline(x=1, color='black', linestyle='--', linewidth=grid_lw*2)

    _apply_squeezed_01_axis_style(
        ax, subplot_indice, labelsize, l, w, pad,
        uvp_series_list=[
            UVP_frag_contrib_uncertainty_robust_df['contrib_frag_tot_turnover_median'],
            UVP_frag_contrib_uncertainty_robust_df['lower_bound'],
            UVP_frag_contrib_uncertainty_robust_df['upper_bound'],
        ],
        bbp_series_list=[
            BBP_frag_contrib_uncertainty_robust_df['contrib_frag_tot_turnover_median'],
            BBP_frag_contrib_uncertainty_robust_df['lower_bound'],
            BBP_frag_contrib_uncertainty_robust_df['upper_bound'],
        ],
        x_axis_side=x_axis_side, y_axis_side=y_axis_side,
        show_y_ticklabels=show_y_ticklabels,
    )