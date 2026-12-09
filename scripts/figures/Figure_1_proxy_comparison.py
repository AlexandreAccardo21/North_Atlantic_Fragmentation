# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import glob
import os
from scipy.stats import ks_2samp, mannwhitneyu, shapiro, spearmanr, wilcoxon
from scipy.stats import kruskal, spearmanr as sp_r
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
import math


# Useful functions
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


# ============================================================
# CONFIGURATION
# ============================================================
DEPTH_MIN = 195    # dbar
DEPTH_MAX = 875   # dbar
DEPTH_BIN_SIZE = 25     # dbar  — increase to 50 if too few pairs
# ---------------------------------------------------------------------------
# Paired 25-dbar bins (bbl_UVP vs bbl_BBP), pre-computed from the raw float files
# (UVP6 *_clean.csv and BBP spike files) by scripts/make_processed_extracts_from_raw.py,
# using exactly the loading/binning/merging logic that this block originally contained.
# Columns: WMO, date, depth_bin, uvp_bbp (= bbl_UVP), bbp_bbl (= bbl_BBP), n_uvp, n_bbp.
# ---------------------------------------------------------------------------
merged = pd.read_csv(f'{PROXY}/paired_bbl_uvp_bbp_25m_bins_{DEPTH_MIN}_{DEPTH_MAX}dbar.csv')
print(f"Loaded {len(merged)} paired bins ({DEPTH_MIN}-{DEPTH_MAX} dbar)")

n_pairs = len(merged)
print(f"Matched depth-binned pairs: {n_pairs}")
if n_pairs < 30:
    print("⚠  Very few pairs — consider increasing DEPTH_BIN_SIZE to 50 dbar.")

# ============================================================
# STEP 5 — Log10-transform (physics lives in log-space)
# ============================================================
log_uvp = np.log10(merged["uvp_bbp"].values)
# log_uvp = merged["uvp_bbp"].values
log_bbp = np.log10(merged["bbp_bbl"].values)
# log_bbp = merged["bbp_bbl"].values

# ============================================================
# STEP 6 — Pearson r and OLS fit in log-space
# ============================================================
r, pval = stats.pearsonr(log_uvp, log_bbp)
slope, intercept, *_ = stats.linregress(log_uvp, log_bbp)

x_fit = np.linspace(log_uvp.min(), log_uvp.max(), 200)
y_fit = slope * x_fit + intercept

print(f"Pearson r (log-space) = {r:.3f}  (p = {pval})")
print(f"OLS fit (log-space):  slope = {slope:.3f},  intercept = {intercept:.3f}")

# ============================================================
# STEP 6b — Comprehensive statistical comparison
# ============================================================

print("\n" + "="*65)
print("  FULL STATISTICAL COMPARISON: uvp_bbp  vs  bbp_bbl")
print("="*65)

# ── 1. Descriptive statistics (original and log space) ───────
for label, arr_raw, arr_log in [
    ("uvp_bbp", merged["uvp_bbp"].values, log_uvp),
    ("bbp_bbl", merged["bbp_bbl"].values, log_bbp),
]:
    print(f"\n── {label} ──")
    print(f"  n                    = {len(arr_raw)}")
    print(f"  Mean   (raw)         = {arr_raw.mean():.4e}  m⁻¹")
    print(f"  Median (raw)         = {np.median(arr_raw):.4e}  m⁻¹")
    print(f"  Std    (raw)         = {arr_raw.std():.4e}  m⁻¹")
    print(f"  CV     (raw)         = {arr_raw.std()/arr_raw.mean()*100:.1f} %")
    print(f"  Skewness (raw)       = {stats.skew(arr_raw):.3f}")
    print(f"  Kurtosis (raw)       = {stats.kurtosis(arr_raw):.3f}")
    print(f"  Min / Max (raw)      = {arr_raw.min():.4e} / {arr_raw.max():.4e}  m⁻¹")
    print(f"  IQR (raw)            = {np.percentile(arr_raw,75)-np.percentile(arr_raw,25):.4e}  m⁻¹")
    print(f"  Mean   (log₁₀)       = {arr_log.mean():.4f}")
    print(f"  Median (log₁₀)       = {np.median(arr_log):.4f}")
    print(f"  Std    (log₁₀)       = {arr_log.std():.4f}")
    # Shapiro-Wilk on log-transformed (max 5000 obs for Shapiro)
    sw_stat, sw_p = shapiro(arr_log[:5000])
    print(f"  Shapiro-Wilk (log₁₀) = W={sw_stat:.4f}, p={sw_p:.4e}  "
          f"→ {'likely log-normal ✓' if sw_p > 0.05 else 'departs from log-normal'}")

# ── 2. Distribution comparison tests ─────────────────────────
print("\n── Distribution comparison (log₁₀ space) ──")

# Kolmogorov-Smirnov: are the two ECDFs drawn from the same distribution?
ks_stat, ks_p = ks_2samp(log_uvp, log_bbp)
print(f"  KS test      : D={ks_stat:.4f}, p={ks_p:.4e}"
      f"  → {'same distribution (p>0.05)' if ks_p > 0.05 else 'different distributions (p≤0.05)'}")

# Mann-Whitney U: non-parametric location test (does not assume normality)
mw_stat, mw_p = mannwhitneyu(log_uvp, log_bbp, alternative="two-sided")
print(f"  Mann-Whitney : U={mw_stat:.0f}, p={mw_p:.4e}"
      f"  → {'no significant location shift (p>0.05)' if mw_p > 0.05 else 'significant location shift (p≤0.05)'}")

# Wilcoxon signed-rank: paired test on matched depth bins
wil_stat, wil_p = wilcoxon(log_uvp, log_bbp)
print(f"  Wilcoxon     : W={wil_stat:.0f}, p={wil_p:.4e}"
      f"  → {'no significant paired difference (p>0.05)' if wil_p > 0.05 else 'significant paired difference (p≤0.05)'}")

# ── 3. Agreement / regression metrics ─────────────────────────
print("\n── Regression & agreement (log₁₀ space) ──")

# Already computed: r (Pearson), pval, slope, intercept
r_spearman, p_spearman = spearmanr(log_uvp, log_bbp)
r2 = r**2

# Residuals: log_bbp - log_uvp  (i.e. log of the ratio bbp/uvp)
residuals = log_bbp - log_uvp

# Mean bias in log-space = mean log-ratio  → ratio in linear space = 10^bias
mean_bias_log = residuals.mean()
median_bias_log = np.median(residuals)
rmse_log = np.sqrt(np.mean(residuals**2))
mae_log = np.mean(np.abs(residuals))

# Convert log-bias back to a multiplicative factor in linear space
factor_mean = 10**mean_bias_log
factor_median = 10**median_bias_log

print(f"  Pearson  r   (log₁₀)  = {r:.4f}  (p={pval:.4e})")
print(f"  Spearman ρ   (log₁₀)  = {r_spearman:.4f}  (p={p_spearman:.4e})")
print(f"  R²           (log₁₀)  = {r2:.4f}")
print(f"  OLS slope    (log₁₀)  = {slope:.4f}  (intercept = {intercept:.4f})")
print(f"  RMSE         (log₁₀)  = {rmse_log:.4f}  log-units")
print(f"  MAE          (log₁₀)  = {mae_log:.4f}  log-units")
print(f"  Mean  log-bias         = {mean_bias_log:+.4f}  "
      f"(bbp_bbl is ×{factor_mean:.2f} the uvp_bbp on average)")
print(f"  Median log-bias        = {median_bias_log:+.4f}  "
      f"(bbp_bbl is ×{factor_median:.2f} the uvp_bbp at median)")

# ── 4. Percentile comparison table ───────────────────────────
print("\n── Percentile comparison (original space, m⁻¹) ──")
print(f"  {'Percentile':>12}  {'uvp_bbp':>14}  {'bbp_bbl':>14}  {'ratio bbp/uvp':>14}")
for p in [5, 10, 25, 50, 75, 90, 95]:
    v_uvp = np.percentile(merged["uvp_bbp"], p)
    v_bbp = np.percentile(merged["bbp_bbl"], p)
    print(f"  {p:>11}th  {v_uvp:>14.4e}  {v_bbp:>14.4e}  {v_bbp/v_uvp:>14.2f}")

print("\n" + "="*65)

# ============================================================
# STEP 6c — Depth-stratified analysis
# ============================================================

# ── Define depth layers ──────────────────────────────────────
depth_layers = [
    (200,  400,  "200–400 m"),
    (400,  600,  "400–600 m"),
    (600,  800,  "600–800 m"),
    (800,  1000, "800–1000 m"),
]

print("\n" + "="*80)
print("  DEPTH-STRATIFIED COMPARISON")
print("="*80)
header = (f"{'Layer':>12} {'n':>7} {'med_UVP':>12} {'med_BBP':>12} "
          f"{'med_bias':>10} {'factor':>8} {'r':>7} {'R2':>7} {'RMSE':>7} {'MAE':>7}")
print(header)
print("-"*80)

# Store results for plotting
layer_records = []

for z_min, z_max, label in depth_layers:
    mask = merged["depth_bin"].between(z_min, z_max - 1)
    sub = merged[mask].copy()

    if len(sub) < 10:
        print(f"{label:>12}  too few pairs ({len(sub)}), skipped")
        continue

    l_uvp = np.log10(sub["uvp_bbp"].values)
    l_bbp = np.log10(sub["bbp_bbl"].values)

    res = l_bbp - l_uvp
    med_bias = np.median(res)
    mean_bias = res.mean()
    factor = 10**med_bias
    rmse = np.sqrt(np.mean(res**2))
    mae = np.mean(np.abs(res))
    r_layer, _ = stats.pearsonr(l_uvp, l_bbp)
    r2_layer = r_layer**2
    med_uvp = np.median(sub["uvp_bbp"].values)
    med_bbp = np.median(sub["bbp_bbl"].values)

    print(f"{label:>12} {len(sub):>7} {med_uvp:>12.3e} {med_bbp:>12.3e} "
          f"{med_bias:>+10.3f} {factor:>8.2f} {r_layer:>7.3f} "
          f"{r2_layer:>7.3f} {rmse:>7.3f} {mae:>7.3f}")

    layer_records.append({
        "label": label,
        "z_mid": (z_min + z_max) / 2,
        "z_min": z_min,
        "z_max": z_max,
        "n": len(sub),
        "med_uvp": med_uvp,
        "med_bbp": med_bbp,
        "med_bias": med_bias,
        "factor": factor,
        "r": r_layer,
        "r2": r2_layer,
        "rmse": rmse,
        "mae": mae,
        "log_uvp": l_uvp,
        "log_bbp": l_bbp,
        "residuals": res,
        "depth_bin": sub["depth_bin"].values,
    })

print("="*80)

# ── Kruskal-Wallis: is the log-bias the same across depth layers? ─────────────
residuals_by_layer = [rec["residuals"] for rec in layer_records]
kw_stat, kw_p = kruskal(*residuals_by_layer)
print("\nKruskal-Wallis on log-bias across depth layers:")
print(f"  H = {kw_stat:.3f},  p = {kw_p:.4e}  "
      f"→ {'significant depth effect (p≤0.05)' if kw_p <= 0.05 else 'no significant depth effect (p>0.05)'}")

# Spearman correlation between depth-bin midpoint and residual (all data)
sp_stat, sp_p = sp_r(merged["depth_bin"].values,
                     np.log10(merged["bbp_bbl"].values) - np.log10(merged["uvp_bbp"].values))
print("\nSpearman ρ (depth vs log-bias, all pairs):")
print(f"  ρ = {sp_stat:.4f},  p = {sp_p:.4e}  "
      f"→ {'significant depth trend in bias' if sp_p <= 0.05 else 'no significant depth trend'}")


# =========
# Figure 2
# =========

# Label settings
size = 30
l, w, pad = 10, 2, 10

COLOR_UVP = '#651214'
COLOR_BBP = "#F9E856"
COLOR_BIAS = "#E05C2E"

fig = plt.figure(figsize=(15, 20))  # Increased height slightly for stack space

# Changed to 2 rows, 1 column layout
gs = gridspec.GridSpec(
    2, 1,
    height_ratios=[1, 1],  # Even distribution for both panels
    hspace=0.25            # Space between panels to clear axis labels
)

# Created independent subplots (removed sharex/sharey constraints)
ax_top = fig.add_subplot(gs[0, 0])
ax_main = fig.add_subplot(gs[1, 0])

# ── Main panel: hist2d ────────────────────────────────────
h, xedges, yedges, img = ax_main.hist2d(
    log_uvp, log_bbp,
    bins=25,  # number of square bins along each axis
    cmap="viridis",
    # norm=matplotlib.colors.LogNorm(),  # log-scaled colormap
    cmin=1  # hide empty bins
)

# 1 : 1 reference line
all_vals = np.concatenate([log_uvp, log_bbp])
extent = 0.3
lims = [all_vals.min() - extent, all_vals.max() + extent]
ax_main.plot(lims, lims, "--", lw=2, alpha=1, zorder=5, label="1:1", color='black')

# OLS regression line
ols_label = fr"OLS ($y = {slope:.2f}x {intercept:+.2f}$, $R^2 = {r2:.2f}$)"

ax_main.plot(
    x_fit, y_fit, "-",
    color="red", lw=3, zorder=6,
    label=ols_label
)

print(lims)
ax_main.set_ylim(lims)
ax_main.set_xlim(-6, -3)

ax_main.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax_main.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax_main.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax_main.xaxis.set_major_locator(ticker.MultipleLocator(1))

ax_main.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
ax_main.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
ax_main.set_xlabel(r"$\log_{10}(bbl_{\mathrm{UVP}})$ (m$^{-1}$)", fontsize=size, labelpad=pad)
ax_main.set_ylabel(r"$\log_{10}(bbl_{\mathrm{BBP}})$ (m$^{-1}$)", fontsize=size, labelpad=pad)
ax_main.grid(True, linestyle='--', linewidth=1, alpha=0.5)

# Main legend box
legend_fontsize = 18
ax_main.legend(fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
               borderpad=0.9, frameon=True, loc='lower left', edgecolor='black',
               fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)

# Colorbar
cbar_inset_ax = inset_axes(
    ax_main,
    width="2.5%",
    height="40%",
    loc="lower right",
    borderpad=2.5,
)

img.set_clim(0, 1000)
tick_values = np.linspace(0, 1000, 5)  # Generates: [200, 400, 600, 800, 1000]


cbar = fig.colorbar(img, cax=cbar_inset_ax, orientation="vertical", location='left')
cbar.ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
cbar.set_ticks(tick_values)
cbar.ax.tick_params(
    axis="y",
    which="major",
    direction="out",
    length=l/1.5,
    width=w/1.5,
    color="black",
    labelsize=size/1.5,
    left=True,
    right=False,
    labelleft=True,
    labelright=False
)

cbar.set_label("Count", fontsize=size / 1.5, labelpad=8)

# Subplot indice
ax_main.text(
    0.02, 0.96, "b",
    color='black', fontsize=30,
    ha='center', va='center',
    fontfamily='serif', fontweight='bold',
    transform=ax_main.transAxes)

top_color = "#3E0851"
right_color = "#F9E856"

# ── Top panel: Overlaid KDEs of log_uvp and log_bbp ─────────────────────────
# UVP distribution
sns.kdeplot(log_uvp, ax=ax_top,
            color=top_color, fill=True, alpha=0.30, linewidth=2.0)

# BBP distribution (MANDATORY CHANGE: switched from y=log_bbp to default x=log_bbp for overlay)
sns.kdeplot(log_bbp, ax=ax_top,
            color=right_color, fill=True, alpha=0.30, linewidth=2.0)

ax_top.set_ylim(-0.15, 1.7)

# Calculate statistics
mu_top = log_uvp.mean()
sigma_top = log_uvp.std()
mu_right = log_bbp.mean()
sigma_right = log_bbp.std()

# Combined metrics text block
stats_text_combined = (
    f"$\\mu_{{bbl_{{\\mathrm{{UVP}}}}}} = {round(mu_top, 1)}$ ;  "
    f"$\\sigma_{{bbl_{{\\mathrm{{UVP}}}}}} = {round(sigma_top, 1)}$\n"
    f"$\\mu_{{bbl_{{\\mathrm{{BBP}}}}}} = {round(mu_right, 1)}$ ;  "
    f"$\\sigma_{{bbl_{{\\mathrm{{BBP}}}}}} = {round(sigma_right, 1)}$"
)

props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.7)

# Re-positioned combined text box cleanly to the upper-left inside the panel
ax_top.text(
    0.35,
    0.5,
    stats_text_combined,
    transform=ax_top.transAxes,
    fontsize=size/1.5,
    verticalalignment="center",
    horizontalalignment="center",
    bbox=props,
)

# Tuning ticks (MANDATORY CHANGE: removed labelbottom=False so labels show up)
ax_top.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
ax_top.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
ax_top.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax_top.set_ylabel(r"Density", fontsize=size, labelpad=pad)
ax_top.set_xlabel(r"$\log_{10}(bbl)$ (m$^{-1}$)", fontsize=size, labelpad=pad) # Added separate x-label

ax_top.grid(True, linestyle='--', linewidth=1, alpha=0.5)

# Combined top legend box showing both variables
ax_top.legend(handles=[
                  Patch(facecolor=top_color, alpha=0.45, label=r"$bbl_{\mathrm{UVP}}$"),
                  Patch(facecolor=right_color, alpha=0.45, label=r"$bbl_{\mathrm{BBP}}$")
              ],
              fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
              borderpad=0.9, frameon=True, loc='upper right', edgecolor='black',
              fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)

# Subplot indice
ax_top.text(
    0.02, 0.96, "a",
    color='black', fontsize=30,
    ha='center', va='center',
    fontfamily='serif', fontweight='bold',
    transform=ax_top.transAxes)

# Frame width styling (MANDATORY CHANGE: removed ax_right loop)
spine_linewidth = 2
for spine in cbar.ax.spines.values():
    spine.set_linewidth(spine_linewidth)

for spine in ax_main.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

for spine in ax_top.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

OUTPUT = (
    f'{FIG_MAIN}/Figure_1.png'
)

plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()