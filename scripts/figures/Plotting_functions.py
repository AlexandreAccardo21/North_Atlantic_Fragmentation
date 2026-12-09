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
import matplotlib.dates as mdates
import numpy as np
from scipy import stats
from scipy.stats import linregress, t
import pandas as pd


def fit_martin_b(z, F, z0=100):
    """
    Fit the Martin power-law flux-attenuation curve:
        F(z) = F(z0) · (z / z0)^(-b)
    using log–log OLS regression.

    Parameters
    ----------
    z : array-like
        Depth values [m].
    F : array-like
        Concentration or flux values (must be > 0).
    z0 : float, optional
        Reference depth [m] (default 100 m).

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
            F100 = fit['F100']
            R2 = fit['R2']

            # Store results
            martin_fit_results[bin_label] = {
                "b": b,
                "F100": F100,
                "R2": R2,
                "stderr_b": fit["stderr_b"],
                "n_points": fit["n_points"]
            }

            # Build fitted curve
            z_fit = np.linspace(df_bin['depth_binned'].min(),
                                df_bin['depth_binned'].max(), 100)
            F_fit = F100 * (z_fit / 100) ** (-b)

            # Legend text
            fit_label = (
                f"Martin Fit\n"
                f"b = {b:.1f}\n"
                #f"F₁₀₀ = {F100:.2e}\n"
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
        outfile = f"{save_path}/{plume_id}_martin_fit_temp_bins.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")

    plt.show()

    return martin_fit_results


def compute_time_derivative(df, plume_id, scale, size, pad,
                            l, w, cmap='bwr', save_path=None):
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
    # Ensure the time column is in datetime format
    df_new['linear_peak_timing_centered_filled'] = pd.to_datetime(df_new['linear_peak_timing_centered_filled'])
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

    #plt.figure(figsize=(12, 8))

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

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
    plt.gca().tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
    plt.gca().tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
    plt.xlabel('Time', fontsize=size)
    plt.ylabel('Depth (m)', fontsize=size)

    # Reverse y-axis
    plt.gca().invert_yaxis()
    plt.ylim(1100, 100)

    # Calculate current data range
    t_min = df_new['linear_peak_timing_centered_filled'].min()
    t_max = df_new['linear_peak_timing_centered_filled'].max()

    # Apply 10-day padding
    start_date = t_min - pd.Timedelta(days=10)
    end_date = t_max + pd.Timedelta(days=10)

    # Set the limits
    plt.xlim(start_date, end_date)
    # Colorbar
    cbar = plt.colorbar(pcm)
    cbar.set_label(r'$\mathit{bbl}_{UVP}/dt$ ($m^{-1} \cdot 10^{5}$)', fontsize=size)
    cbar.ax.tick_params(labelsize=size, axis='both', pad=pad, length=l, width=w)

    for spine in cbar.ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_edgecolor('black')
    
    plt.tight_layout()

    # Save figure
    if save_path:
        outfile = f"{save_path}/{plume_id}_dbbl_dt.png"
        plt.savefig(outfile, dpi=300)
        print(f"Saved: {outfile}")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.show()