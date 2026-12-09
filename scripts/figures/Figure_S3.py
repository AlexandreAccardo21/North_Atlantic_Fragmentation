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

# ============================================================
# STEP 6d — Depth-profile figure (3 panels)
# ============================================================
# Label settings
size = 30
l, w, pad = 10, 2, 10

COLOR_UVP = "#3E0851"
COLOR_BBP = "#F9E856"
COLOR_BIAS = "#E05C2E"

fig, axes = plt.subplots(1, 2, figsize=(15, 12),
                         # sharey=True,
                         gridspec_kw={"wspace": 0.08})

ax_med, ax_bias = axes
size_p = 22
lw = 3

# ── Compute running median profiles (25 dbar bins already in merged) ─────────
profile_stats = (
    merged
    .groupby("depth_bin", as_index=False)
    .agg(
        med_uvp=("uvp_bbp", "median"),
        med_bbp=("bbp_bbl", "median"),
        p25_uvp=("uvp_bbp", lambda x: np.percentile(x, 25)),
        p75_uvp=("uvp_bbp", lambda x: np.percentile(x, 75)),
        p25_bbp=("bbp_bbl", lambda x: np.percentile(x, 25)),
        p75_bbp=("bbp_bbl", lambda x: np.percentile(x, 75)),
        n=("uvp_bbp", "count"),
    )
)
profile_stats["log_med_uvp"] = np.log10(profile_stats["med_uvp"])
profile_stats["log_med_bbp"] = np.log10(profile_stats["med_bbp"])
profile_stats["log_p25_uvp"] = np.log10(profile_stats["p25_uvp"])
profile_stats["log_p75_uvp"] = np.log10(profile_stats["p75_uvp"])
profile_stats["log_p25_bbp"] = np.log10(profile_stats["p25_bbp"])
profile_stats["log_p75_bbp"] = np.log10(profile_stats["p75_bbp"])

# Running log-bias profile
merged["log_bias"] = (np.log10(merged["bbp_bbl"])
                      - np.log10(merged["uvp_bbp"]))
bias_profile = (
    merged
    .groupby("depth_bin", as_index=False)
    .agg(
        med_bias=("log_bias", "median"),
        p25_bias=("log_bias", lambda x: np.percentile(x, 25)),
        p75_bias=("log_bias", lambda x: np.percentile(x, 75)),
    )
)

# ── Panel 1: median profiles with IQR shading ────────────────
depth_axis = profile_stats["depth_bin"].astype(int).values

ax_med.plot(profile_stats["log_med_uvp"], depth_axis,
            color=COLOR_UVP, lw=lw)  # , label=r"$bbl_{\mathrm{UVP}}$ median")
ax_med.fill_betweenx(depth_axis,
                     profile_stats["log_p25_uvp"],
                     profile_stats["log_p75_uvp"],
                     color=COLOR_UVP, alpha=0.20)  # , label="IQR")

ax_med.plot(profile_stats["log_med_bbp"], depth_axis,
            color=COLOR_BBP, lw=lw, linestyle="-")  # label=r"$bbl_{\mathrm{BBP}}$ median")
ax_med.fill_betweenx(depth_axis,
                     profile_stats["log_p25_bbp"],
                     profile_stats["log_p75_bbp"],
                     color=COLOR_BBP, alpha=0.20)

ax_med.set_xlabel(r"$\log_{10}(bbl)$ (m$^{-1}$)", fontsize=size_p, labelpad=pad)
ax_med.set_ylabel("Depth (m)", fontsize=size_p, labelpad=pad)
ax_med.invert_yaxis()
ax_med.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax_med.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x)}"))
ax_med.tick_params(labelsize=size_p - 4, pad=pad, length=l, width=w)
ax_med.grid(True, ls="--", lw=0.8, alpha=0.5)

# Legend box
legend_handles = [
    Line2D([0], [0], color=COLOR_UVP, lw=lw),  # UVP Line
    Line2D([0], [0], color=COLOR_BBP, lw=lw),  # , linestyle="--"),  # BBP Line
    (
        Patch(facecolor=COLOR_UVP, alpha=0.35, edgecolor=COLOR_UVP, linewidth=2),  # Left side of IQR box
        Patch(facecolor=COLOR_BBP, alpha=0.35, edgecolor=COLOR_BBP, linewidth=2),  # Right side of IQR box
    ),
]

legend_labels = [r"$bbl_{\mathrm{UVP}}$ median", r"$bbl_{\mathrm{BBP}}$ median", "IQR"]

# ax_med.legend(fontsize=size_p - 8, loc="lower left", frameon=True,
#             facecolor="white", edgecolor="black")

ax_med.legend(
    handles=legend_handles,
    labels=legend_labels,
    fontsize=size_p - 8,
    loc="lower left",
    frameon=True,
    facecolor="white",
    edgecolor="black",
    # The magic trick: pad=0 fuses the tuple patches into one bicolored block
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
)

# Subplot indice
ax_med.text(
    0.05, 0.97, "a",
    color='black', fontsize=30,
    ha='center', va='center',
    fontfamily='serif', fontweight='bold',
    transform=ax_med.transAxes)

# ax_med.set_title("(a) Median profiles", fontsize=size_p - 2, pad=10)

# ── Panel 2: log-bias profile ─────────────────────────────────
bias_depth = bias_profile["depth_bin"].values

ax_bias.axvline(0, color="black", lw=lw, ls="--", alpha=0.7, label="No bias")
ax_bias.plot(bias_profile["med_bias"], bias_depth,
             color=COLOR_BIAS, lw=lw, label="Median log-bias")
ax_bias.fill_betweenx(bias_depth,
                      bias_profile["p25_bias"],
                      bias_profile["p75_bias"],
                      color=COLOR_BIAS, alpha=0.20, label="IQR")

ax_bias.set_xlabel(r"$\log_{10}(bbl_{\mathrm{BBP}}-bbl_{\mathrm{UVP}})$ (m$^{-1}$)",
                   fontsize=size_p, labelpad=pad)
ax_bias.invert_yaxis()
ax_bias.set_yticklabels([])
ax_bias.tick_params(labelsize=size_p - 4, pad=pad, length=l, width=w)
ax_bias.grid(True, ls="--", lw=0.8, alpha=0.5)
ax_bias.legend(fontsize=size_p - 8, loc="lower left", frameon=True,
               facecolor="white", edgecolor="black")
# ax_bias.set_title("(b) Log-bias vs depth", fontsize=size_p - 2, pad=10)

# Subplot indice
ax_bias.text(
    0.05, 0.97, "b",
    color='black', fontsize=30,
    ha='center', va='center',
    fontfamily='serif', fontweight='bold',
    transform=ax_bias.transAxes)

for ax in axes:
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor("black")

OUTPUT = (
    f'{FIG_SUPP}/Figure_S3.png'
)
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()