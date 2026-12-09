# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S9
# =============================================================================
# Three-panel supplementary figure built from the two read-only diagnostic
# scripts Diagnostic_plume_steady_state.py and
# Diagnostic_plume_denominator_inspection.py, for the same target plume
# (WMO_4903740_plume_2) both diagnostics already focus on.
#
# Panel a: raw bbl_UVP depth profile (median across temporal bins) for the
#   target plume and its 3 auto-selected "stable" comparison plumes -- same
#   4 example profiles as Diagnostic_plume_steady_state.py's ax_bbl panel.
# Panel b: same, for bbs -- same 4 example profiles as that script's ax_bbs
#   panel. Shares the y-axis (depth, reversed) with panel a.
# Panel c: the target plume's f_frag (= contrib_frag_tot_turnover, median
#   per depth at the central w_s=5, K=2 case) on a TOP x-axis, with dashed
#   vertical reference lines at the plausible bounds f_frag = 0 and
#   f_frag = 1, and the denominator (denom_median = Dbbl + mbbl, same
#   central case) on a separate BOTTOM x-axis -- both against the same
#   shared depth y-axis. This is the same underlying data as the second
#   panel (ax_contrib/ax_denom) of
#   Diagnostic_plume_denominator_inspection.py's plot_plume_diagnostic().
#
# Aesthetic settings (label/tick sizes, spine widths, grid style, legend
# styling, subplot-index style) are taken exactly from Figure_S3.py.
#
# Output: <server>/Figure_S9/Figure_S9.png
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================
# Config
# ==================================
DATA_ROOT = f'{FRAG}/Results'
FRAG_PATH = f'{DATA_ROOT}/North_Atlantic_frag_results.csv'

PART_PATH = f'{FRAG}'

FIG_ROOT = f'{FIG_SUPP}'
os.makedirs(FIG_ROOT, exist_ok=True)

CENTRAL_WS, CENTRAL_K = 5, 2

# Same target plume in both source diagnostics.
TARGET_PLUME_ID = 'WMO_4903740_plume_2'   # Diagnostic_plume_steady_state.py convention
TARGET_WMO = '4903740'                     # Diagnostic_plume_denominator_inspection.py convention
TARGET_PLUME_SHORT = 'plume_2'
N_COMPARISON = 3

# ==================================
# Aesthetic settings (matched to Figure_S3.py exactly)
# ==================================
size = 30       # subplot-index label fontsize
size_p = 22     # axis label / tick fontsize
lw = 3
l, w, pad = 10, 2, 10

COLOR_TARGET = '#AD2B25'
COMPARISON_COLORS = ['#7F7F7F', '#4C956C', '#2166AC']
COLOR_FFRAG = '#AD2B25'
COLOR_DENOM = 'black'


# =============================================================================
# Functions reproduced from Diagnostic_plume_steady_state.py
# =============================================================================
def full_plume_id(wmo, plume_id):
    return f'WMO_{wmo}_{plume_id}'


def select_comparison_plumes(results_df, target_full_id, n_comparison):
    """Pick the n_comparison plumes with the smallest median |contrib| across
    depth in the central case - i.e. the 'best-behaved' plumes, to use as a
    visual baseline against the target."""
    df = results_df.copy()
    df['WMO'] = df['WMO'].astype(str)
    df['full_plume_id'] = df.apply(lambda r: full_plume_id(r['WMO'], r['plume_id']), axis=1)
    central = df[(df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)]

    per_plume = (
        central.groupby('full_plume_id')['contrib_frag_tot_turnover']
        .apply(lambda s: s.abs().median())
        .rename('median_abs_contrib')
        .reset_index()
    )
    per_plume = per_plume[per_plume['full_plume_id'] != target_full_id]
    per_plume = per_plume.sort_values('median_abs_contrib')
    return per_plume.head(n_comparison)['full_plume_id'].tolist()


def load_raw_bbl_bbs_profile(plume_id):
    """Load this plume's raw big_part_df / small_part_df and return a
    per-depth median (across temporal bins) of bbl and bbs."""
    big_path = f'{PART_PATH}/{plume_id}_big_part_df.csv'
    small_path = f'{PART_PATH}/{plume_id}_small_part_df.csv'
    if not os.path.exists(big_path) or not os.path.exists(small_path):
        return None

    big = pd.read_csv(big_path)
    small = pd.read_csv(small_path)

    bbl_col = 'mean_total_bbp_est_UVP_martin_curve'
    bbl_profile = big.groupby('depth_binned')[bbl_col].median().rename('bbl_median')
    bbs_profile = small.groupby('depth_binned')['mean_bbs'].median().rename('bbs_median')

    profile = pd.concat([bbl_profile, bbs_profile], axis=1).reset_index()
    return profile


# =============================================================================
# Functions reproduced from Diagnostic_plume_denominator_inspection.py
# =============================================================================
def load_plume_central(df, wmo, plume_id):
    df = df.copy()
    df['WMO'] = df['WMO'].astype(str)
    sub = df[
        (df['WMO'] == str(wmo)) & (df['plume_id'] == plume_id) &
        (df['w_s_m_d'] == CENTRAL_WS) & (df['K'] == CENTRAL_K)
    ].copy()
    sub['denom'] = sub['Dbbl'] + sub['mbbl']
    if 'big_part_SV' in sub.columns and 'big_part_SV_std' in sub.columns:
        sub['big_part_SV_rel_error'] = sub['big_part_SV_std'] / sub['big_part_SV'].abs()
    return sub.sort_values(['depth_binned', 'temporal_bin'])


def summarize_by_depth(sub):
    """Per depth: n temporal bins actually present, median/spread of Dbbl,
    mbbl, denom, contrib, and the large-particle sinking-speed relative
    error."""
    agg = {
        'temporal_bin': 'count',
        'Dbbl': ['median', 'std'],
        'mbbl': ['median', 'std'],
        'denom': ['median', 'std'],
        'contrib_frag_tot_turnover': 'median',
    }
    if 'big_part_SV_rel_error' in sub.columns:
        agg['big_part_SV_rel_error'] = 'median'

    summary = sub.groupby('depth_binned').agg(agg)
    summary.columns = ['_'.join(c).strip('_') for c in summary.columns]
    summary = summary.rename(columns={'temporal_bin_count': 'n_temporal_bins'})
    return summary.reset_index()


# =============================================================================
# 1.  Load data
# =============================================================================
results_df = pd.read_csv(FRAG_PATH)

# --- Panels a/b: target + comparison bbl/bbs profiles ---
comparison_ids = select_comparison_plumes(results_df, TARGET_PLUME_ID, N_COMPARISON)
print(f"Target plume: {TARGET_PLUME_ID}")
print(f"Auto-selected comparison plumes (smallest median |contrib|): {comparison_ids}\n")

target_profile = load_raw_bbl_bbs_profile(TARGET_PLUME_ID)
if target_profile is None:
    raise FileNotFoundError(f"Raw big_part_df/small_part_df not found for {TARGET_PLUME_ID}")

comparison_profiles = {
    comp_id: load_raw_bbl_bbs_profile(comp_id) for comp_id in comparison_ids
}

# --- Panel c: target plume's f_frag and denominator vs depth ---
sub = load_plume_central(results_df, TARGET_WMO, TARGET_PLUME_SHORT)
if sub.empty:
    raise ValueError(f"No rows found for {TARGET_PLUME_ID} at the central "
                      f"w_s={CENTRAL_WS}, K={CENTRAL_K} case.")
summary = summarize_by_depth(sub)

# =============================================================================
# 2.  Figure
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 12), sharey=True,
                          gridspec_kw={"wspace": 0.12})
ax_a, ax_b, ax_c = axes

# ------------------------------------------------------------------
# Panel a: bbl_UVP depth profile (top x-axis)
# ------------------------------------------------------------------
ax_a.plot(target_profile['bbl_median']/1e-3, target_profile['depth_binned'],
          color=COLOR_TARGET, lw=lw, marker='o', label=f'{TARGET_PLUME_ID}')

for (comp_id, comp_profile), color in zip(comparison_profiles.items(), COMPARISON_COLORS):
    if comp_profile is None:
        continue
    ax_a.plot(comp_profile['bbl_median']/1e-3, comp_profile['depth_binned'],
              color=color, lw=1.8, ls='--', marker='o', ms=4, alpha=0.85, label=comp_id)

ax_a.set_xlabel(r"$bbl_{UVP}$ (m$^{-1}$) × 10$^{3}$", fontsize=size_p, labelpad=pad)
ax_a.set_ylabel("Depth (m)", fontsize=size_p, labelpad=pad)
ax_a.xaxis.set_label_position('top')
ax_a.xaxis.tick_top()
ax_a.invert_yaxis()
ax_a.tick_params(labelsize=size_p - 4, pad=pad, length=l, width=w)
ax_a.grid(True, ls='--', lw=0.8, alpha=0.5)
ax_a.legend(fontsize=size_p - 8, loc='lower right', frameon=True,
            facecolor='white', edgecolor='black')

ax_a.text(0.05, 0.97, "a", color='black', fontsize=size, ha='center', va='center',
          fontfamily='serif', fontweight='bold', transform=ax_a.transAxes)

# ------------------------------------------------------------------
# Panel b: bbs depth profile (top x-axis), shared y-axis with panel a
# ------------------------------------------------------------------
ax_b.plot(target_profile['bbs_median']/1e-3, target_profile['depth_binned'],
          color=COLOR_TARGET, lw=lw, marker='o', label=f'{TARGET_PLUME_ID}')

for (comp_id, comp_profile), color in zip(comparison_profiles.items(), COMPARISON_COLORS):
    if comp_profile is None:
        continue
    ax_b.plot(comp_profile['bbs_median']/1e-3, comp_profile['depth_binned'],
              color=color, lw=1.8, ls='--', marker='o', ms=4, alpha=0.85, label=comp_id)

ax_b.set_xlabel(r"$bbs$ (m$^{-1}$) × 10$^{3}$", fontsize=size_p, labelpad=pad)
ax_b.xaxis.set_label_position('top')
ax_b.xaxis.tick_top()
ax_b.tick_params(labelsize=size_p - 4, pad=pad, length=l, width=w)
ax_b.grid(True, ls='--', lw=0.8, alpha=0.5)
#ax_b.legend(fontsize=size_p - 8, loc='lower right', frameon=True,
#            facecolor='white', edgecolor='black')

ax_b.text(0.05, 0.97, "b", color='black', fontsize=size, ha='center', va='center',
          fontfamily='serif', fontweight='bold', transform=ax_b.transAxes)

# ------------------------------------------------------------------
# Panel c: f_frag (top x-axis) and denom_median (bottom x-axis),
# shared y-axis (depth) with panels a/b.
# ------------------------------------------------------------------
ax_c.plot(summary['contrib_frag_tot_turnover_median'], summary['depth_binned'],
          color=COLOR_FFRAG, lw=lw, marker='o', label=f'{TARGET_PLUME_ID}')
ax_c.axvline(0, color=COLOR_FFRAG, lw=lw, ls='--', alpha=0.7)
ax_c.axvline(1, color=COLOR_FFRAG, lw=lw, ls='--', alpha=0.7)
ax_c.tick_params(axis='y', labelsize=size_p - 4, pad=pad, length=l, width=w)
ax_c.grid(True, ls='--', lw=0.8, alpha=0.5)

# NOTE: twiny() resets the host axis's own tick/label side, so both axes'
# xaxis.set_ticks_position()/set_label_position() calls MUST come AFTER
# twiny() is called, not before -- doing it before silently leaves both
# axes' tick labels stacked on the bottom side.
ax_c2 = ax_c.twiny()
ax_c2.plot(summary['denom_median'], summary['depth_binned'],
           color=COLOR_DENOM, lw=lw, ls='--', marker='o', label='Denominator (median)')

ax_c.set_xlabel(r'$f_{frag}$', fontsize=size_p, labelpad=pad, color=COLOR_FFRAG)
ax_c.xaxis.set_ticks_position('top')
ax_c.xaxis.set_label_position('top')
ax_c.tick_params(axis='x', labelsize=size_p - 4, pad=pad, length=l, width=w,
                  labelcolor=COLOR_FFRAG, color=COLOR_FFRAG)

ax_c2.set_xlabel(r"$D_{{bbl}_{UVP}}+m_{{bbl}_{UVP}}$ (d$^{-1}$)",
                  fontsize=size_p, labelpad=pad, color=COLOR_DENOM)
ax_c2.xaxis.set_ticks_position('bottom')
ax_c2.xaxis.set_label_position('bottom')
ax_c2.tick_params(axis='x', labelsize=size_p - 4, pad=pad, length=l, width=w,
                   labelcolor=COLOR_DENOM, color=COLOR_DENOM)

# Combined legend for both x-axes of panel c
lines_c, labels_c = ax_c.get_legend_handles_labels()
lines_c2, labels_c2 = ax_c2.get_legend_handles_labels()
# ax_c.legend(lines_c + lines_c2, labels_c + labels_c2, fontsize=size_p - 8,
#            loc='lower left', frameon=True, facecolor='white', edgecolor='black')

ax_c.text(0.05, 0.97, "c", color='black', fontsize=size, ha='center', va='center',
          fontfamily='serif', fontweight='bold', transform=ax_c.transAxes)

for ax in [ax_a, ax_b, ax_c, ax_c2]:
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor("black")

plt.tight_layout()

save_path = f'{FIG_ROOT}/Figure_S9.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {save_path}")

plt.show()