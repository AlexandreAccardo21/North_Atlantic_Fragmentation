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
import Frag_functions as frag_func
import importlib
from scipy.stats import ks_2samp, mannwhitneyu, shapiro, spearmanr, wilcoxon
from scipy.stats import kruskal, spearmanr as sp_r
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
importlib.reload(frag_func)

# =============================================================================
# REVISION NOTES (updated to match all recent pipeline changes):
#
# 1. Bottom-distance QC filter (1000 m), same as Initialization_rates.py /
#    Initialization_rates_BBP_spikes_NEW.py. This script compares RAW UVP-
#    derived bbp estimates against RAW float bbp (bbl) directly at the
#    per-cast/per-depth-bin level - not the plume-level Dbbl/frag_rate
#    outputs - so the filter is applied here independently rather than
#    inherited from an upstream results CSV:
#      - final_uvp_df (built from the 'clean' UVP CSVs) is filtered directly
#        if it carries its own distance_from_bottom column.
#      - final_bbp_df (the separate per-float bbp file) has no
#        distance_from_bottom column of its own, so the seafloor depth is
#        reconstructed per (WMO, date) from final_uvp_df (seafloor_depth_dbar
#        = Pressure_dbar + distance_from_bottom, averaged per date) BEFORE
#        any columns are dropped, then merged onto final_bbp_df to compute
#        its own distance_from_bottom on its own Pressure_dbar grid. Rows
#        with no seafloor match (date not found in the UVP data) are KEPT,
#        not dropped, since there is nothing to judge them against - same
#        convention as Initialization_rates_BBP_spikes_NEW.py.
#    See Diagnostic_bottom_distance_filter_impact.py /
#    Diagnostic_bottom_distance_filter_impact_BBP_spikes.py for the impact
#    analysis that justified MIN_DIST_FROM_BOTTOM = 1000 m.
#
# 2. This script does not compute frag_rate / Dbbl / contrib_frag_tot_turnover
#    itself (it only compares raw bbp/bbl magnitudes), so the comment #43
#    signed/unclipped formula fix does not apply here directly - it's already
#    baked into the frag-rate result CSVs consumed elsewhere
#    (Frag_rate_depth_layer_summary.py, bbp_spikes_vs_uvp_frag_rate_NEW.py).
#
# 3. Figure output paths updated to the current Fragmentation_rates_NEW
#    convention (were still pointing at the old Fragmentation_rates/Figures
#    tree); directories are now created automatically if missing.
#
# 4. KNOWN OPEN ISSUE (unchanged, flagged for confirmation on ada): the bbp
#    float file filter below still selects files containing 'test' in their
#    name (test_BBP_data_WMO_{WMO}.csv), while other parts of the pipeline
#    use the 'new_BBP_data_WMO_{WMO}.csv' prefix. Left as-is pending your
#    confirmation of which prefix is actually correct on disk.
# =============================================================================

# ============================================================
# CONFIGURATION
# ============================================================
DEPTH_MIN = 195    # dbar
DEPTH_MAX = 875   # dbar
DEPTH_BIN_SIZE = 25     # dbar  — increase to 50 if too few pairs

# Minimum distance from the seafloor [m] a measurement must have to be kept,
# to avoid bottom-interaction/resuspension contamination of the large-
# particle signal near the seafloor (see REVISION NOTES above).
MIN_DIST_FROM_BOTTOM = 1000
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

FIG_ROOT = f'{OUT}/analysis_figures'
OUTPUT_DIR = f'{FIG_ROOT}/BBP_vs_UVP'
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT = f'{OUTPUT_DIR}/bbp_uvp_depth_profile_comparison.png'
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()


# ==========================================================================
# STEP 7b — Alternative Figure: Two independent panels stacked vertically
# ==========================================================================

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

OUTPUT = f'{OUTPUT_DIR}/bbp_uvp_vs_bbl_comparison_counts.png'

plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()

'''
# ============================================================
# STEP 8 — Figure layout: main depth colored plot + marginal KDEs
# ============================================================

# Label settings
size = 30
l, w, pad = 10, 2, 10

fig = plt.figure(figsize=(20, 15))

gs = gridspec.GridSpec(
    2, 2,
    width_ratios=[4.5, 1],
    height_ratios=[1, 4.5],
    hspace=0.04,
    wspace=0.04
)

ax_main = fig.add_subplot(gs[1, 0])
ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

# ── Main panel: hist2d ────────────────────────────────────
depth_vals = merged["depth_bin"].values

# Use scatter instead of hist2d
# c=depth_vals maps the color to the depth array
# cmap="plasma_r" works great for ocean depth (inverted so deeper is darker/blue)
img = ax_main.scatter(
    log_uvp, log_bbp,
    c=depth_vals,
    cmap="viridis_r",
    s=50,               # Size of the dots, adjust based on data density
    alpha=1,          # Transparency so overlapping points are visible
    edgecolors='none',  # Removes borders around dots for a cleaner look
    zorder=4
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
    #label=r"OLS  ($\mathit{Pearson\ coef.} = " + f"{r:.2f}", slope = {slope:.2f})"
)

ax_main.set_xlim(lims)
ax_main.set_ylim(lims)

ax_main.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax_main.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax_main.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax_main.xaxis.set_major_locator(ticker.MultipleLocator(2))

ax_main.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
ax_main.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
# ax_main.tick_params(axis='both', which='both', top=True, right=True, labelsize=size, pad=pad, length=l, width=w)
ax_main.set_xlabel(r"$\log_{10}(bbl_{\mathrm{UVP}})$ (m$^{-1}$)", fontsize=size, labelpad=pad)
ax_main.set_ylabel(r"$\log_{10}(bbl_{\mathrm{BBP}})$ (m$^{-1}$)", fontsize=size, labelpad=pad)
ax_main.grid(True, linestyle='--', linewidth=1, alpha=0.5)

# Main legend box
legend_fontsize = 18
ax_main.legend(fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
               borderpad=0.9, frameon=True, loc='upper left', edgecolor='black',
               fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)

# Colorbar
# width: width of the colorbar (e.g., 5% of the main plot width)
# height: vertical height of the colorbar (e.g., 40% of the main plot height)
# loc: 'lower left' forces it to align perfectly with the bottom-left corner inside the box
# borderpad: padding between the colorbar and the axes frame (in points)
cbar_inset_ax = inset_axes(
    ax_main,
    width="2.5%",
    height="40%",
    loc="lower right",
    borderpad=2.5,  # Increase to move it further away from the inside edges
)

# 2. Draw the colorbar in this inset axis
img.set_clim(200, 1000)
cbar = fig.colorbar(img, cax=cbar_inset_ax, orientation="vertical", location='left')

cbar.ax.invert_yaxis()

tick_values = np.linspace(200, 1000, 5)  # Generates: [200, 400, 600, 800, 1000]
cbar.set_ticks(tick_values)

# 3. Clean up ticks and labels
cbar.ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

# 3. Tune the MAJOR ticks
cbar.ax.tick_params(
    axis="y",
    which="major",          # Target major ticks specifically
    direction="out",
    length=l/1.5,               # Longer lines for major ticks
    width=w/1.5,              # Thicker lines
    color="black",          # Tick color
    labelsize=size/1.5,
    left=True,
    right=False,
    labelleft=True,
    labelright=False
)

# Position the text label nicely
cbar.set_label(r"Depth (m)", fontsize=size / 1.5, labelpad=8)

# ── Top marginal: KDE of log_uvp ─────────────────────────
sns.kdeplot(log_uvp, ax=ax_top,
            color=top_color, fill=True, alpha=0.30, linewidth=2.0)

ax_top.set_ylim(-0.15, 1.7)

# Calculate mean (mu) and standard deviation (sigma)
mu_top = log_uvp.mean()
sigma_top = log_uvp.std()

# Create the text string using LaTeX formatting for greek letters
stats_text_top = (
    f"$\\mu_{{bbl_{{\\mathrm{{UVP}}}}}} = {round(mu_top, 1)}$\n"
    f"$\\sigma_{{bbl_{{\\mathrm{{UVP}}}}}} = {round(sigma_top, 1)}$"
)

# Place a text box in the upper right corner of the subplot
props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.7)

ax_top.text(
    0.4,
    0.5,
    stats_text_top,
    transform=ax_top.transAxes,
    fontsize=size/1.5,
    verticalalignment="center",
    horizontalalignment="center",
    bbox=props,
)

ax_top.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w)
ax_top.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w, labelbottom=False)

ax_top.set_ylabel(r"Density", fontsize=size, labelpad=pad)

ax_top.grid(True, linestyle='--', linewidth=1, alpha=0.5)

# Top legend box
ax_top.legend(handles=[Patch(facecolor=top_color, alpha=0.45, label=r"$bbl_{\mathrm{UVP}}$")],
              fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
              borderpad=0.9, frameon=True, loc='upper right', edgecolor='black',
              fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)

# sns.despine(ax=ax_top, bottom=True)

# ── Right marginal: KDE of log_bbp (horizontal) ──────────
sns.kdeplot(y=log_bbp, ax=ax_right,
            color=right_color, fill=True, alpha=0.30, linewidth=2.0)

ax_right.set_xlim(-0.15, 1.7)

# Calculate mean (mu) and standard deviation (sigma)
mu_right = log_bbp.mean()
sigma_right = log_bbp.std()

# Create the text string using LaTeX formatting for greek letters
stats_text_right = (
    f"$\\mu_{{bbl_{{\\mathrm{{BBP}}}}}} = {round(mu_right, 1)}$\n"
    f"$\\sigma_{{bbl_{{\\mathrm{{BBP}}}}}} = {round(sigma_right, 1)}$"
)

# Place a text box in the upper right corner of the subplot
props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.7)

ax_right.text(
    0.55,
    0.35,
    stats_text_right,
    transform=ax_right.transAxes,
    fontsize=size/1.5,
    verticalalignment="center",
    horizontalalignment="center",
    bbox=props,
)

ax_right.set_xlabel(r"Density", fontsize=size, labelpad=pad)

ax_right.tick_params(labelleft=False)

ax_right.tick_params(axis='y', labelsize=size, pad=pad, length=l, width=w, labelleft=False)
ax_right.tick_params(axis='x', labelsize=size, pad=pad, length=l, width=w)
ax_right.grid(True, linestyle='--', linewidth=1, alpha=0.5)

# Right Legend box
ax_right.legend(handles=[Patch(facecolor=right_color, alpha=0.45, label=r"$bbl_{\mathrm{BBP}}$")],
                fontsize=legend_fontsize, ncol=1, labelspacing=0.8,
                borderpad=0.9, frameon=True, loc='upper right', edgecolor='black',
                fancybox=True, framealpha=1, columnspacing=2.0, handlelength=1.5, handletextpad=0.8)

# sns.despine(ax=ax_right, left=True)

# Frame width
spine_linewidth = 2
for spine in cbar.ax.spines.values():
    spine.set_linewidth(spine_linewidth)

for spine in ax_main.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

for spine in ax_top.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

for spine in ax_right.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

OUTPUT_PATH = f'{OUTPUT_DIR}/bbp_uvp_vs_bbl_comparison_all_depth.png'
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.show()


# ==========================================================================
# STEP 8b — Alternative Figure: Single panel depth-colored scatter plot
# ==========================================================================

# Adjusted height to fit a single panel beautifully without stretching
fig = plt.figure(figsize=(15, 13))

# Define a single subplot filling the figure
ax_main = fig.add_subplot(1, 1, 1)

depth_vals = merged["depth_bin"].values

# Use scatter instead of hist2d
img = ax_main.scatter(
    log_uvp, log_bbp,
    c=depth_vals,
    cmap="viridis_r",
    s=50,               # Size of the dots
    alpha=1,            # Opacity
    edgecolors='none',  # Removes borders around dots
    zorder=4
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

# Colorbar Inset
cbar_inset_ax = inset_axes(
    ax_main,
    width="2.5%",
    height="40%",
    loc="lower right",
    borderpad=2.5,
)

# Draw the colorbar in this inset axis
img.set_clim(200, 1000)
cbar = fig.colorbar(img, cax=cbar_inset_ax, orientation="vertical", location='left')

cbar.ax.invert_yaxis()

tick_values = np.linspace(200, 1000, 5)  # Generates: [200, 400, 600, 800, 1000]
cbar.set_ticks(tick_values)

# Clean up ticks and labels
cbar.ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

# Tune the MAJOR ticks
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

# Position the text label nicely
cbar.set_label(r"Depth (m)", fontsize=size / 1.5, labelpad=8)

# Frame width styling (removed ax_top and ax_right loops)
spine_linewidth = 2
for spine in cbar.ax.spines.values():
    spine.set_linewidth(spine_linewidth)

for spine in ax_main.spines.values():
    spine.set_linewidth(spine_linewidth)
    spine.set_edgecolor("black")

OUTPUT = f'{OUTPUT_DIR}/bbp_uvp_vs_bbl_comparison_all_depth_single_panel.png'

plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()
'''