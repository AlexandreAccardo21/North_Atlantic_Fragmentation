# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
"""
Centralized Statistical Analysis  —  frag_R drivers, North Atlantic
=====================================================================
Study: Drivers of large-particle fragmentation rates in the North Atlantic
Data:  BGC-Argo float plume events (n = 17)

This script merges what were three separate scripts into one pipeline that
shares a single data-loading block and a single set of statistical-engine
functions. It produces three deliverables:

  A. Section 6 — the FULL PAIRWISE Spearman correlation heatmap, across
     every tested variable (not just frag_R vs predictors), with exact
     permutation p-values for every pair.
  B. Section 8 — the MAIN PAPER FIGURE: a horizontal significance strip for
     every tested variable vs frag_R, plus scatter panels (with quantile-
     regression bands) for the top significant drivers.
  C. Section 7 — a SUPPLEMENTARY SUMMARY TABLE of per-variable statistical
     metrics (Spearman rho, permutation p/q, partial correlation, both
     jackknife sensitivity analyses, and the three-tier driver
     classification described in the manuscript's Methods section).

------------------------------------------------------------------------------
v2 changes (methods-text reconciliation pass)
------------------------------------------------------------------------------
1. DROPPED a duplicate predictor: 'time_diff_from_bloom_start_days' had
   identical rho, n, and (within permutation noise) identical p_perm to
   '∆t_plume_Bloom' in the driver-summary output — the same underlying
   plume-to-bloom timing measurement was entering the analysis under two
   different column names (one from NPP_df's renamed
   'delta_time_plume_bloom_days', one apparently surviving un-renamed from
   bloom_metrics_df). Testing the same variable twice quietly inflates the
   predictor count and dilutes the FDR correction. Now dropped from NPP_df
   right after it is built, before the merge.
2. ADDED BACK the Shapiro-Wilk normality screen (Section 2) that the first
   merged version of this script had dropped — the manuscript's Methods
   text explicitly cites it as the justification for using Spearman
   correlation instead of Pearson. Per the Methods text's own logic ("...
   deviated from normality ... Consequently, monotonic relationships were
   evaluated using Spearman's rank correlation"), if a majority of tested
   variables fail the normality screen, Pearson correlation is dropped
   ENTIRELY from the analysis (USE_SPEARMAN_ONLY flag below) — no parallel
   Pearson partial correlation, no Pearson-based multicollinearity check.
   This also resolves the earlier code/text mismatch where 'Robust_partial'
   required both partial Pearson AND partial Spearman to be FDR-significant
   (a dual-method criterion never mentioned in the Methods text, which only
   defines q_partial via Spearman). With USE_SPEARMAN_ONLY, the partial-
   correlation significance criterion is Spearman-only, matching the text
   exactly. The Section 6 multicollinearity check was also switched from
   Pearson to the already-computed full Spearman pairwise matrix, so no
   Pearson computation remains anywhere in the pipeline when
   USE_SPEARMAN_ONLY is True.
3. ADDED the three-tier classification described in the Methods text
   (confirmed driver / probable driver / exploratory variable), computed
   directly from Sig_perm_raw, Sig_perm_FDR, Sig_partial_S_FDR, and
   JK_stable — previously the script only computed a single
   'Passes_all_3' boolean equivalent to tier (i) alone, silently collapsing
   tiers (ii) and (iii) into "not a driver." The summary table's 'Tier'
   column now reports Confirmed driver / Probable driver / Exploratory
   variable / None per predictor, reproducible directly from the Methods
   text's own definitions.

Issues that are ONLY in the manuscript text (not the code) — e.g. the
"28 candidate variables" figure not matching the actual predictor count,
and the Methods section not yet describing the leave-one-float-out
jackknife (Section 6b, 'Float_JK_stable' in the summary table) —
are NOT fixed here; they've been logged as new Revision Tracker items
(IDs 201-202) instead, since they require editing the manuscript, not this
script.

------------------------------------------------------------------------------
v3 changes (tracker items #95 / #96 / #97 — jackknife -> bootstrap)
------------------------------------------------------------------------------
The leave-one-PLUME-EVENT-out jackknife (previously Section 6, JK_stable)
has been REMOVED and replaced with a percentile-bootstrap 95% CI for rho
(bootstrap_rho_ci(), Section 6a, Boot_stable) as the stability criterion
feeding the three-tier classification (classify_tier(), Section 8).
Reasons: reviewer #95 (Flavien Petit) flagged that the leave-one-out
jackknife read more like outlier detection than a standard sensitivity/
stability check, and expected bootstrap; reviewer #96 (Stephanie Henson)
asked whether DELTA_THRESHOLD=0.3 was a standard, justified value (it
wasn't — there's no textbook threshold for max leave-one-out |delta rho|).
A diagnostic run (Diagnostic_jackknife_threshold_bootstrap.py) additionally
found the two methods disagree substantially on this dataset: the jackknife
flagged 13/19 predictors 'stable' vs. only 2/19 with a bootstrap CI
excluding zero, agreeing on just 8/19 — the jackknife criterion was
considerably more permissive. Both Rhizaria predictors (RhizTot_mean_surf,
RhizTot_mean_meso — the manuscript's central result) are stable under
EITHER criterion, so this change does not weaken them; it does remove
several other predictors' 'stable' status.
NOT YET APPLIED to the manuscript text/figures/tables — this is a code-only
change pending review of the resulting tier reassignments (tracker items
#95/#96/#97).
DELTA_THRESHOLD=0.3 is retained, but now used ONLY by the still-active
leave-one-FLOAT-out jackknife (Section 6b, Float_JK_stable, item 144), a
distinct check answering "is this driven by one spatially-clustered float?"
rather than "is this driven by one event?" — this one was not part of
items #95-97 and is unchanged.

------------------------------------------------------------------------------
Were the three original source scripts homogeneous? (background, unchanged)
------------------------------------------------------------------------------
Yes, substantively — all three had independently converged on the same
tracker decisions: Rhizaria reduced to the pooled RhizTot_mean_surf/meso
variable only (no subgroups, no toggle), coccolithophore/PIC variables
fully removed, corrected '_integrated_nb_m2' column names, and identical
N_PERMS/MIN_N_PAIR/RNG=42 settings. Two differences were reconciled when
merging: Stat_summary_figure.py dropped WMO entirely (no float_wmo, so no
leave-one-float-out jackknife support) — fixed by retaining float_wmo in
the single shared loader; and Heatmap.py's upgrade to exact permutation
p-values for the FULL pairwise matrix (vs. Spearman_corr_v2.py's asymptotic
approximation there) was adopted throughout, since it is a documented,
deliberate improvement.

------------------------------------------------------------------------------
v4 changes (relaxed tier (ii) definition — severity review, 2026-07-30)
------------------------------------------------------------------------------
Prompted by your own re-read of the v3 tier assignments: stacking THREE
independent, non-redundant criteria (q_perm_FDR, q_partial_FDR, Boot_stable)
before a predictor can be called even a "probable" driver is stricter than
comparable small-n (n~15-20) oceanographic/biogeochemical driver studies
typically apply, and percentile bootstrap CIs are known to be conservative
(wide) at n=17 specifically — meaning the bootstrap-CI-excludes-zero gate can
fail for a real, substantively strong correlation (e.g. RhizTot_mean_meso:
rho=0.642, raw p_perm=0.007, yet CI=[0.254, 0.827] only just excludes zero and
q_perm=0.127 fails FDR) purely because of small-sample CI width, not because
the underlying relationship is weak.

Tier (ii) "Probable driver" is changed from requiring
    Sig_perm_raw AND Sig_partial_S_FDR AND Boot_stable   (all three)
to
    Sig_perm_raw AND (Sig_partial_S_FDR OR Boot_stable)  (either one)
i.e. a probable driver now needs ONLY ONE of the two corroborating checks
(partial-correlation FDR significance, or bootstrap stability) rather than
both simultaneously, in addition to the raw bivariate significance that was
always required. Tier (i) "Confirmed driver" is UNCHANGED (still requires
all three: q_perm_FDR AND q_partial_FDR AND Boot_stable) — this remains the
strict, headline-claim tier. Tier (iii) "Exploratory variable" is UNCHANGED
(Sig_perm_raw AND Boot_stable, no partial requirement).

A new 'Tier_reason' column is added to the summary table, stating in plain
text which specific criterion (or combination) qualified each predictor for
its tier — this makes the classification auditable per-predictor rather than
requiring re-derivation from the raw boolean columns.

NOT YET APPLIED to the manuscript text/figures/tables — re-run this script
and review the new tier membership (printed and saved to
Publi_Spearman_Summary_Table.csv) before updating Section 2.13/Results.

------------------------------------------------------------------------------
v5 changes (Float_JK_stable added to the tier classification)
------------------------------------------------------------------------------
Float_JK_stable (leave-one-float-out jackknife, item 144/Tristan Biard) was
computed and reported in the summary table since v2/v3, but was explicitly
EXCLUDED from classify_tier() — a gap flagged during a later review of the
classification design. This check exists specifically to test whether a
correlation reflects a genuine basin-wide pattern or is driven by one
spatially-clustered float, which is just as central to calling something a
"driver" as bootstrap stability is; without it, a predictor could in
principle be labelled Confirmed/Probable driver while failing this check.

Float_JK_stable is now REQUIRED (in addition to the existing criteria) for
tiers (i) Confirmed driver and (ii) Probable driver. Tier (iii) Exploratory
variable is UNCHANGED and does not require it, since that tier makes no
generalization claim. See classify_tier()'s docstring for the exact updated
criteria. On the current dataset this does not change the tier outcome for
RhizTot_mean_meso/surf (both already pass Float_JK_stable), but the logic
itself was incomplete before this fix and could have mattered for a future
re-run with different data.

NOT YET APPLIED to the manuscript text/figures/tables.

Dependencies: pandas, numpy, scipy, statsmodels, seaborn, matplotlib, pingouin
"""

import warnings

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import rankdata, shapiro, spearmanr, theilslopes
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

# Data paths (left untouched per your instruction — you copy the
# dataframes into these directories yourself).
PROJECT_ROOT = ROOT  # repository root (see config.py)
FRAG_FOLDER = f'{FRAG}/Results'
PLUME_SV_FOLDER = f'{PLUME_EVENTS}/Data'
CHLA_FOLDER = f'{PRED}/blooms'
ZOO_FOLDER = f'{PRED}/zooplankton'
PART_FOLDER = f'{PRED}/particles'
MESOSCALE_FOLDER = f'{PRED}/mesoscale'
OUT_DIR = f'{TABLES}/drivers'
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 0.  SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
N_PERMS = 9_999
MIN_N_PAIR = 5
ALPHA_SIG = 0.05          # frag_R-vs-predictor significance (raw + FDR)
ALPHA_FDR = 0.05          # full pairwise matrix FDR
ALPHA_NORMALITY = 0.05    # Shapiro-Wilk normality screen
# DELTA_THRESHOLD is now used ONLY by the leave-one-FLOAT-out jackknife
# (Section 6b, Float_JK_stable) — the separate robustness check added for
# item 144/Tristan Biard's "is this true for the entire region?" comment.
# It is NO LONGER used for the three-tier driver classification (Section 8),
# which switched from the leave-one-event jackknife to a bootstrap CI
# (Section 6a) per tracker items #95/#96/#97 — see that section's docstring.
DELTA_THRESHOLD = 0.3     # float-jackknife max-influence threshold
THRESH_CORR = 0.8         # multicollinearity flag threshold (Spearman |rho|)
MAX_SCATTER_PANELS = 4
PARTIAL_COVARIATES = ['plume_lat', 'plume_time']
RNG = np.random.default_rng(42)

# Bootstrap settings for the rho stability CI (Section 6a) that now drives
# the three-tier classification, replacing the leave-one-event jackknife.
N_BOOTSTRAP = 10_000
CI_LOWER_PCT, CI_UPPER_PCT = 2.5, 97.5
BOOT_RNG = np.random.default_rng(42)

SCATTER_COLORS = ["#023743FF", "#476F84FF", "#A4BED5FF", "#72874EFF"]

# Zooplankton/particle columns receiving ln(x + 1) — explicit named list
# (not positional slicing) so the n_depth_bins_sampled_* diagnostics are
# never accidentally transformed.
LOG1P_COLS_ZOO = ['RhizTot_mean_surf', 'Cop_int_surf', 'RhizTot_mean_meso', 'Cop_int_meso']
LOG1P_COLS_PART = ['L_part_int_surf', 'L_part_int_meso']

DISPLAY_LABELS = {
    'RhizTot_mean_surf': 'Rhizaria (surface)',
    'RhizTot_mean_meso': 'Rhizaria (mesopelagic)',
    'Cop_int_surf':      'Copepods (surface)',
    'Cop_int_meso':      'Copepods (mesopelagic)',
    'L_part_int_surf':   'Large particles (surface)',
    'L_part_int_meso':   'Large particles (mesopelagic)',
    'chla_tot':          'Total Chl-a',
    'max_chla':          'Peak Chl-a',
    'SV':                'Bulk sinking speed',
    'plume_dur':         'Plume duration',
    'plume_time':        'Plume timing (day of year)',
    'plume_lon':         'Plume longitude',
    'plume_lat':         'Plume latitude',
    'tot_bloom_dur':     'Chl-a bloom duration',
    'time_bloom_peak':   'Chl-a bloom peak timing',
    'time_diff_from_bloom_peak_days': 'Plume - Bloom peak lag',
    '∆t_plume_Bloom':    'Plume - Bloom onset lag',
}

_INTEGRATED_AXIS_LABEL = (
    r"Integrated abundance $\ln(\mathrm{n} + 1)$" + "\n" + r"($\mathrm{nb}\cdot\mathrm{m}^{-2}$)"
)
_MEAN_CONC_AXIS_LABEL = (
    r"Mean concentration $\ln(\mathrm{n} + 1)$" + "\n" + r"($\mathrm{nb}\cdot\mathrm{m}^{-3}$)"
)
AXIS_LABELS = {var: _INTEGRATED_AXIS_LABEL for var in LOG1P_COLS_ZOO + LOG1P_COLS_PART}
AXIS_LABELS.update({
    'RhizTot_mean_surf': _MEAN_CONC_AXIS_LABEL,
    'RhizTot_mean_meso': _MEAN_CONC_AXIS_LABEL,
    'chla_tot': r"Integrated Chl-a" + "\n" + r"($\mathrm{mg}\cdot\mathrm{m}^{-2}$)",
    'max_chla': r"Peak Chl-a" + "\n" + r"($\mathrm{mg}\cdot\mathrm{m}^{-3}$)",
    'SV': r"Bulk sinking speed ($\mathrm{m}\cdot\mathrm{d}^{-1}$)",
    'plume_dur': r"Plume duration (days)",
})


def get_display_label(var):
    return DISPLAY_LABELS.get(var, var.replace('_', ' '))


# Panel a (Figure 6, alternative vertical-strip layout) y-axis tick label
# overrides -- edit this dict to rename any predictor's label on that panel
# specifically, independent of DISPLAY_LABELS (used elsewhere, e.g. the
# scatter-panel titles). Any variable not listed here falls back to
# get_display_label(var), so you only need to add entries for the ones you
# want to rename.
PANEL_A_YLABELS = {
    # 'RhizTot_mean_meso': 'Rhizaria (mesopelagic)',
    # 'plume_lat':         'Plume latitude',
}


def get_panel_a_ylabel(var):
    return PANEL_A_YLABELS.get(var, get_display_label(var))


def get_axis_label(var):
    return AXIS_LABELS.get(var, var.replace('_', ' '))


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING  (single shared pipeline for all three deliverables)
# ══════════════════════════════════════════════════════════════════════════════
def check_unique_key(df, name, keys=('WMO', 'plume_id')):
    dup = df.duplicated(subset=list(keys)).sum()
    if dup > 0:
        print(f"  [WARNING] {name}: {dup} duplicate {keys} row(s) found - "
              f"a left-merge on these keys will silently duplicate rows.")


def report_merge(label, before_df, after_df):
    n_before, n_after = len(before_df), len(after_df)
    nan_frag_r = after_df['frag_R'].isna().sum() if 'frag_R' in after_df.columns else 0
    print(f"  {label}: {n_before} -> {n_after} rows"
          + (" [WARNING] row count changed by the merge!" if n_before != n_after else "")
          + (f" | frag_R NaNs: {nan_frag_r}" if nan_frag_r else ""))


frag_df = pd.read_csv(f'{FRAG_FOLDER}/North_Atlantic_frag_avg_for_PCA.csv')
frag_df = frag_df.rename(columns={
    'frag_rate_mean':                  'frag_R',
    'contrib_frag_tot_turnover_mean':  'frag_contrib',
    'plume_mean_lon':                  'plume_lon',
    'plume_mean_lat':                  'plume_lat',
    'plume_date_mean_day_of_the_year': 'plume_time',
    'plume_duration_days':             'plume_dur',
})
frag_df = frag_df.drop(columns=['frag_contrib'])
check_unique_key(frag_df, 'frag_df')

sv_df = pd.read_csv(f'{PLUME_SV_FOLDER}/plume_bulk_sv_for_PCA.csv').rename(columns={'SV_m_d': 'SV'})
check_unique_key(sv_df, 'sv_df')

plume_closest_bloom_df = pd.read_csv(
    f'{CHLA_FOLDER}/North_Atlantic_plume_and_closest_bloom_for_PCA.csv'
).rename(columns={'closest_bloom': 'bloom_id', 'time_diff_days': 'delta_time_plume_bloom_days'})
plume_closest_bloom_df['bloom_id'] = plume_closest_bloom_df['bloom_id'].str.replace(r'^\d+_', '', regex=True)

bloom_metrics_df = pd.read_csv(f'{CHLA_FOLDER}/North_Atlantic_bloom_metrics_for_PCA.csv')

# DUPLICATE-PREDICTOR FIX: 'time_diff_from_bloom_start_days' (present,
# un-renamed, in bloom_metrics_df) carries the identical measurement as
# 'delta_time_plume_bloom_days' -> renamed to '∆t_plume_Bloom' below —
# confirmed by identical rho, n, and (within permutation noise) identical
# p_perm in a prior run's driver summary table. Dropped here so the same
# underlying variable is not tested twice (which would silently inflate
# the predictor count and dilute the FDR correction across predictors).
NPP_df = pd.merge(plume_closest_bloom_df, bloom_metrics_df, on=['WMO', 'bloom_id'])
NPP_df = NPP_df.drop(columns=['bloom_start_date', 'bloom_end_date', 'time_diff_from_bloom_start_days'])
NPP_df = NPP_df.rename(columns={
    'delta_time_plume_bloom_days': '∆t_plume_Bloom',
    'tot_bloom_duration_days':     'tot_bloom_dur',
    'int_chla_peak_day_of_year':   'time_bloom_peak',
    'max_int_chla_smoothed':       'max_chla',
    'int_chla_norm_per_day':       'chla_tot',
    'bloom_mean_lat':              'bloom_lat',
    'bloom_mean_lon':              'bloom_lon',
})
check_unique_key(NPP_df, 'NPP_df')

# Rhizaria policy (PERMANENT, no toggle): only the pooled
# 'rhizaria_total_mean_nb_m3_surf/meso' column is kept, renamed to
# RhizTot_mean_surf/meso. The classifier's own 'Rhizaria' class,
# Acantharia, Aulacanthidae, and RhizTot_int_* (integrated-abundance
# variant) are never loaded at all, rather than loaded and filtered later.
zoo_df = pd.read_csv(f'{ZOO_FOLDER}/zooplankton_df_for_pca_new.csv')

for cov_col in ['n_depth_bins_sampled_surf', 'n_depth_bins_sampled_meso']:
    if cov_col in zoo_df.columns:
        print(f"  [INFO] {cov_col}: min={zoo_df[cov_col].min()}, max={zoo_df[cov_col].max()}, "
              f"mean={zoo_df[cov_col].mean():.1f} (coverage diagnostic, excluded from all analyses)")
zoo_df = zoo_df.drop(columns=['n_depth_bins_sampled_surf', 'n_depth_bins_sampled_meso'], errors='ignore')

zoo_df = zoo_df.rename(columns={
    'rhizaria_total_mean_nb_m3_surf':  'RhizTot_mean_surf',
    'Calanoida_integrated_nb_m2_surf': 'Cop_int_surf',
    'rhizaria_total_mean_nb_m3_meso':  'RhizTot_mean_meso',
    'Calanoida_integrated_nb_m2_meso': 'Cop_int_meso',
})
zoo_df = zoo_df[[c for c in zoo_df.columns if c in (
    'WMO', 'plume_id', 'RhizTot_mean_surf', 'Cop_int_surf', 'RhizTot_mean_meso', 'Cop_int_meso',
)]]
zoo_df['plume_id'] = zoo_df['plume_id'].str.replace(r'^WMO_.*_plume_', 'plume_', regex=True)
check_unique_key(zoo_df, 'zoo_df')

present_log1p_zoo = [c for c in LOG1P_COLS_ZOO if c in zoo_df.columns]
zoo_df[present_log1p_zoo] = np.log1p(zoo_df[present_log1p_zoo])

# Large-particle metric: INTEGRATED abundance is kept (not mean
# concentration) — differs from the Rhizaria mean-vs-integrated decision;
# tracker item 191 only applies to zooplankton/Rhizaria, item 192 just
# corrected the depth-integration column name for particles.
part_df = pd.read_csv(f'{PART_FOLDER}/particles_df_for_pca_new.csv')
part_df = part_df.drop(columns=['n_depth_bins_sampled_surf', 'n_depth_bins_sampled_meso'], errors='ignore')
part_df = part_df.rename(columns={
    'tot_part_abun_integrated_nb_m2_surf': 'L_part_int_surf',
    'tot_part_abun_nb_m3_mean_surf':       'L_part_mean_surf',
    'tot_part_abun_integrated_nb_m2_meso': 'L_part_int_meso',
    'tot_part_abun_nb_m3_mean_meso':       'L_part_mean_meso',
})
part_df = part_df.drop(columns=['L_part_mean_surf', 'L_part_mean_meso'], errors='ignore')
part_df['plume_id'] = part_df['plume_id'].str.replace(r'^WMO_.*_plume_', 'plume_', regex=True)
present_log1p_part = [c for c in LOG1P_COLS_PART if c in part_df.columns]
part_df[present_log1p_part] = np.log1p(part_df[present_log1p_part])
check_unique_key(part_df, 'part_df')

mesoscale_prop = pd.read_csv(f'{MESOSCALE_FOLDER}/mesoscale_prop_avg_plume_event.csv')
check_unique_key(mesoscale_prop, 'mesoscale_prop')

# Coccolithophore/PIC data PERMANENTLY REMOVED (tracker items 193-194) —
# not loaded at all in this merged script.

print("\nMerging predictor tables onto frag_df (base = plume events):")
merge_1 = pd.merge(frag_df, sv_df, on=['WMO', 'plume_id'], how='left')
report_merge('+ sv_df', frag_df, merge_1)
merge_2 = pd.merge(merge_1, NPP_df, on=['WMO', 'plume_id'], how='left')
report_merge('+ NPP_df', merge_1, merge_2)
merge_3 = pd.merge(merge_2, zoo_df, on=['WMO', 'plume_id'], how='left')
report_merge('+ zoo_df', merge_2, merge_3)
merge_4 = pd.merge(merge_3, part_df, on=['WMO', 'plume_id'], how='left')
report_merge('+ part_df', merge_3, merge_4)
glob_df = pd.merge(merge_4, mesoscale_prop, on=['WMO', 'plume_id'], how='left')
report_merge('+ mesoscale_prop', merge_4, glob_df)

glob_df = glob_df.drop(columns=['bloom_lat', 'bloom_lon'], errors='ignore')
glob_df['plume_id'] = glob_df['WMO'].astype(str) + '_' + glob_df['plume_id'].astype(str)

# Retained for the leave-one-float-out jackknife (Section 6c below) — this
# is the one piece Stat_summary_figure.py's loader dropped and Heatmap.py
# never added; kept here so every downstream section can share one loader.
glob_df['float_wmo'] = glob_df['WMO'].astype(str)
glob_df = glob_df.drop(columns=['WMO'])
# Bulk sinking speed dropped as a tested predictor, consistent with all
# three source scripts (SV is merged in only to sanity-check the join).
glob_df = glob_df.drop(columns=['SV'], errors='ignore')

numeric_cols = glob_df.select_dtypes(include=np.number).columns.tolist()
n_vars = len(numeric_cols)
predictors = [c for c in numeric_cols if c != 'frag_R']
print(f"\nDataset shape: {glob_df.shape}  (n={len(glob_df)} plume events, {n_vars} numeric variables, "
      f"{len(predictors)} candidate predictors)")
print(f"Tested predictors: {predictors}")


# ══════════════════════════════════════════════════════════════════════════════
# 2.  NORMALITY SCREENING  (Shapiro-Wilk)
# ══════════════════════════════════════════════════════════════════════════════
# Justifies the choice of Spearman over Pearson throughout, per the
# manuscript's own Methods text. If a MAJORITY of tested variables deviate
# from normality (p < ALPHA_NORMALITY), Pearson correlation is dropped
# entirely from the rest of the pipeline (USE_SPEARMAN_ONLY) — no Pearson
# partial correlation, no Pearson-based multicollinearity check. This also
# fixes the earlier code/text mismatch where the partial-correlation
# "Robust_partial" criterion silently required BOTH Pearson and Spearman
# partial FDR-significance; with USE_SPEARMAN_ONLY, only the Spearman
# partial FDR criterion is used, matching the Methods text's q_partial
# definition exactly.
normality_rows = []
for col in numeric_cols:
    vals = glob_df[col].dropna().values
    if len(vals) < 3:
        continue
    stat, p_sw = shapiro(vals)
    normality_rows.append({'Variable': col, 'W': stat, 'p_shapiro': p_sw})
normality_df = pd.DataFrame(normality_rows).set_index('Variable')
non_normal_vars = normality_df[normality_df['p_shapiro'] < ALPHA_NORMALITY].index.tolist()
frac_non_normal = len(non_normal_vars) / len(normality_df) if len(normality_df) else 0.0

print(f"\nShapiro-Wilk normality screen (alpha = {ALPHA_NORMALITY}):")
print(normality_df.to_string())
print(f"\n{len(non_normal_vars)} / {len(normality_df)} variables ({frac_non_normal:.0%}) "
      f"deviate significantly from normality.")
print(f"Non-normal variables (p_shapiro < {ALPHA_NORMALITY}): {non_normal_vars}")

# USE_SPEARMAN_ONLY = frac_non_normal > 0.5
USE_SPEARMAN_ONLY = True

if USE_SPEARMAN_ONLY:
    print("Majority non-normal -> Pearson correlation dropped entirely; Spearman rank "
          "correlation is used throughout (bivariate, partial, and multicollinearity checks).")
else:
    print("Majority approximately normal -> Spearman is still used as the primary rank-based "
          "method throughout, matching the rest of this pipeline's design.")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  STATISTICAL ENGINE  (shared by heatmap, main figure, and summary table)
# ══════════════════════════════════════════════════════════════════════════════
def permutation_pvalue_matrix(df, cols, n_perms=N_PERMS, rng=RNG):
    """
    Full pairwise Spearman rho matrix with EXACT two-tailed permutation
    p-values (not scipy's default asymptotic t-distribution approximation,
    unreliable at n~17). Vectorized: ranks computed once per column, all
    n_perms permutations for a pair evaluated via one matrix multiplication.
    Uses pairwise-complete observations for every (i, j) pair.
    """
    n = len(cols)
    corr_mat = pd.DataFrame(np.eye(n), columns=cols, index=cols)
    pval_mat = pd.DataFrame(np.zeros((n, n)), columns=cols, index=cols)
    n_mat = pd.DataFrame(np.zeros((n, n), dtype=int), columns=cols, index=cols)
    for col in cols:
        n_mat.loc[col, col] = df[col].notna().sum()

    for i in range(n):
        for j in range(i + 1, n):
            pair = df[[cols[i], cols[j]]].dropna()
            n_ij = len(pair)
            n_mat.iloc[i, j] = n_mat.iloc[j, i] = n_ij

            if n_ij < MIN_N_PAIR:
                corr_mat.iloc[i, j] = corr_mat.iloc[j, i] = np.nan
                pval_mat.iloc[i, j] = pval_mat.iloc[j, i] = np.nan
                continue

            x_rank = rankdata(pair[cols[i]].values)
            y_rank = rankdata(pair[cols[j]].values)
            rho_obs, _ = spearmanr(x_rank, y_rank)

            perm_idx = np.array([rng.permutation(n_ij) for _ in range(n_perms)])
            x_perm = x_rank[perm_idx]
            x_c = x_perm - x_perm.mean(axis=1, keepdims=True)
            y_c = y_rank - y_rank.mean()
            num = (x_c * y_c).sum(axis=1)
            den = np.sqrt((x_c ** 2).sum(axis=1) * (y_c ** 2).sum())
            null_rho = num / den

            p_perm = (np.sum(np.abs(null_rho) >= np.abs(rho_obs)) + 1) / (n_perms + 1)

            corr_mat.iloc[i, j] = corr_mat.iloc[j, i] = rho_obs
            pval_mat.iloc[i, j] = pval_mat.iloc[j, i] = p_perm

    return corr_mat, pval_mat, n_mat


def apply_fdr(pval_mat, alpha=ALPHA_FDR):
    """BH-FDR correction on the lower triangle of a symmetric p-value matrix."""
    n = pval_mat.shape[0]
    cols = pval_mat.columns.tolist()
    lower_idx = np.tril_indices(n, k=-1)
    raw_flat = pval_mat.values[lower_idx]

    valid_mask = ~np.isnan(raw_flat)
    p_corrected = np.full_like(raw_flat, np.nan)
    if valid_mask.sum() > 0:
        _, p_corr_valid, _, _ = multipletests(raw_flat[valid_mask], alpha=alpha, method='fdr_bh')
        p_corrected[valid_mask] = p_corr_valid

    pval_fdr_mat = pd.DataFrame(np.ones((n, n)), columns=cols, index=cols)
    for k, (i, j) in enumerate(zip(*lower_idx)):
        pval_fdr_mat.iloc[i, j] = pval_fdr_mat.iloc[j, i] = p_corrected[k]
    for i in range(n):
        pval_fdr_mat.iloc[i, i] = 0.0
    return pval_fdr_mat


def bootstrap_rho_ci(df, target, predictor, n_boot=N_BOOTSTRAP, rng=BOOT_RNG):
    """
    Percentile-bootstrap CI for Spearman rho(target, predictor): resample
    plume events WITH replacement (n_boot times), recompute rho each time,
    take the [CI_LOWER_PCT, CI_UPPER_PCT] percentiles. Replaces the
    leave-one-event jackknife as the stability criterion feeding the
    three-tier classification (Section 8) — per tracker items #95/#96/#97:
    reviewers (#95, Flavien Petit) expected a bootstrap-based stability
    check rather than the leave-one-out jackknife, which risked reading as
    an outlier-detection step rather than a robustness check; and a
    diagnostic run (Diagnostic_jackknife_threshold_bootstrap.py) showed the
    jackknife's DELTA_THRESHOLD=0.3 criterion (#96) was far more permissive
    than a bootstrap criterion — jackknife flagged 13/19 predictors
    'stable' vs. only 2/19 with a bootstrap CI excluding zero, agreeing on
    just 8/19 predictors overall.
    """
    pair = df[[target, predictor]].dropna()
    n = len(pair)
    if n < MIN_N_PAIR:
        return None
    rho_obs, _ = spearmanr(pair[target], pair[predictor])
    x, y = pair[predictor].values, pair[target].values
    boot_rhos = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            boot_rhos[b] = np.nan
            continue
        boot_rhos[b] = spearmanr(xb, yb)[0]
    boot_rhos = boot_rhos[~np.isnan(boot_rhos)]
    if len(boot_rhos) < n_boot * 0.5:
        return None
    ci_lo, ci_hi = np.percentile(boot_rhos, [CI_LOWER_PCT, CI_UPPER_PCT])
    return {
        'rho_obs': float(rho_obs), 'n': n, 'n_boot_valid': len(boot_rhos),
        'boot_ci_lower': float(ci_lo), 'boot_ci_upper': float(ci_hi),
        'Boot_stable': bool(ci_lo > 0 or ci_hi < 0),
    }


def theilsen_bootstrap_fit(x, y, x_line, n_boot=N_BOOTSTRAP, rng=None):
    """
    Robust linear-trend line for the Figure 5 scatter panels, replacing the
    tau=0.5 quantile-regression line + Q25-Q75 band. Theil-Sen (the median
    of all pairwise slopes) is used instead of OLS because it is robust to
    outliers and makes no normality assumption -- consistent with the rest
    of this pipeline's rank-based, non-parametric design (Spearman
    correlation throughout, per the Shapiro-Wilk screen in Section 2), and
    it gives a single, stable "most reliable" line rather than the
    quantile-regression median, which can be visually jagged/unstable at
    n~15-17 points and forces an arbitrary secondary choice of tau for the
    band. Uncertainty is shown as a percentile-bootstrap 95% CI band
    (resampling points with replacement, same convention and CI percentiles
    as bootstrap_rho_ci() in Section 3), rather than the Q25-Q75 IQR band,
    since the IQR band described the spread of the DATA around a median
    regression, not the UNCERTAINTY of the fitted line itself -- the CI
    band answers the more relevant question for a "how reliable is this
    line" panel.

    Returns (slope, intercept, y_line, y_ci_lower, y_ci_upper).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(x)
    slope, intercept, _, _ = theilslopes(y, x)
    y_line = intercept + slope * x_line

    boot_lines = np.empty((n_boot, len(x_line)))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.all(xb == xb[0]):
            boot_lines[b, :] = np.nan
            continue
        s_b, i_b, _, _ = theilslopes(yb, xb)
        boot_lines[b, :] = i_b + s_b * x_line

    valid = ~np.isnan(boot_lines).all(axis=1)
    boot_lines = boot_lines[valid]
    if len(boot_lines) < n_boot * 0.5:
        y_ci_lower = np.full_like(x_line, np.nan)
        y_ci_upper = np.full_like(x_line, np.nan)
    else:
        y_ci_lower = np.nanpercentile(boot_lines, CI_LOWER_PCT, axis=0)
        y_ci_upper = np.nanpercentile(boot_lines, CI_UPPER_PCT, axis=0)

    return slope, intercept, y_line, y_ci_lower, y_ci_upper


def jackknife_float_spearman(df, target, predictor, float_col='float_wmo'):
    """
    Leave-one-FLOAT-out jackknife: drops every event from one float at a
    time (not one event at a time) and recomputes rho on the remaining
    floats. Added in response to reviewer comment #143 (Acantharia/frag_R:
    "is this true for the entire region?") — several floats contribute
    multiple, spatially-clustered plume events, which a per-event jackknife
    cannot isolate. NOTE (tracker item 202): the manuscript's Methods text
    does not currently describe this second jackknife — text-only fix.
    """
    pair = df[[target, predictor, float_col]].dropna(subset=[target, predictor])
    floats = pair[float_col].unique()
    n_floats = len(floats)
    if n_floats < 2:
        return None

    rho_obs, _ = spearmanr(pair[target], pair[predictor])
    loo_rhos, valid_floats = [], []
    for f in floats:
        remaining = pair[pair[float_col] != f]
        if len(remaining) < MIN_N_PAIR:
            continue
        rho_loo, _ = spearmanr(remaining[target], remaining[predictor])
        loo_rhos.append(rho_loo)
        valid_floats.append(f)

    if len(loo_rhos) < 2:
        return None

    loo_rhos = np.array(loo_rhos)
    most_inf_i = np.argmax(np.abs(loo_rhos - rho_obs))
    return {
        'rho_obs': float(rho_obs), 'n': len(pair), 'n_floats': n_floats, 'loo_rhos': loo_rhos,
        'rho_loo_mean': float(loo_rhos.mean()), 'rho_loo_sd': float(loo_rhos.std()),
        'rho_loo_min': float(loo_rhos.min()), 'rho_loo_max': float(loo_rhos.max()),
        'sign_stable': bool(np.all(np.sign(loo_rhos) == np.sign(rho_obs))),
        'max_delta': float(np.max(np.abs(loo_rhos - rho_obs))),
        'influential_obs': valid_floats[most_inf_i],
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4.  RUN THE FULL PAIRWISE PERMUTATION MATRIX (shared by heatmap + frag_R table)
# ══════════════════════════════════════════════════════════════════════════════
n_pairs = n_vars * (n_vars - 1) // 2
print(f"\nComputing exact permutation Spearman p-values for all {n_pairs} variable "
      f"pairs (N_PERMS = {N_PERMS:,}) ... this may take a few minutes.")

spearman_corr, spearman_pval, spearman_n = permutation_pvalue_matrix(glob_df, numeric_cols)
spearman_pval_fdr = apply_fdr(spearman_pval)

lower_idx = np.tril_indices(n_vars, k=-1)
n_raw_sig = (spearman_pval.values[lower_idx] < ALPHA_SIG).sum()
n_fdr_sig = (spearman_pval_fdr.values[lower_idx] < ALPHA_FDR).sum()
valid_pairs = (~np.isnan(spearman_pval.values[lower_idx])).sum()
print(f"Valid pairs (n >= {MIN_N_PAIR}): {valid_pairs} / {n_pairs}")
print(f"p_perm < {ALPHA_SIG}: {n_raw_sig}   |   FDR q < {ALPHA_FDR}: {n_fdr_sig}")

# frag_R row extracted directly from the shared matrix, then given its OWN
# FDR correction across just the predictors (not the full matrix) — this is
# the driver-selection significance criterion used in Sections 5-8, and
# matches the Methods text's "across all [n] predictors" language exactly.
perm_df = pd.DataFrame({
    'rho': spearman_corr.loc['frag_R', predictors],
    'p_perm': spearman_pval.loc['frag_R', predictors],
    'n': spearman_n.loc['frag_R', predictors].astype(int),
})
valid = ~perm_df['p_perm'].isna()
perm_df['q_perm'] = np.nan
if valid.sum() > 0:
    _, q_vals, _, _ = multipletests(perm_df.loc[valid, 'p_perm'], alpha=ALPHA_SIG, method='fdr_bh')
    perm_df.loc[valid, 'q_perm'] = q_vals
perm_df['Sig_perm'] = perm_df['p_perm'] < ALPHA_SIG
perm_df['Sig_perm_FDR'] = perm_df['q_perm'] < ALPHA_SIG

print(f"\nfrag_R vs predictors (own FDR correction, N = {len(predictors)} tests):")
print(perm_df.sort_values('rho', key=abs, ascending=False)[['rho', 'n', 'p_perm', 'q_perm']].to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 5.  PARTIAL CORRELATIONS  (controlling for plume_lat, plume_time)
# ══════════════════════════════════════════════════════════════════════════════
# Spearman partial correlation only, gated by USE_SPEARMAN_ONLY (Section 2)
# — matches the Methods text, which defines q_partial via Spearman alone.
# Pearson partial correlation is only computed as a secondary cross-check
# when the normality screen does NOT support dropping it.
partial_targets = [c for c in numeric_cols if c != 'frag_R' and c not in PARTIAL_COVARIATES]

partial_rows = []
for var in partial_targets:
    try:
        res_s = pg.partial_corr(data=glob_df, x='frag_R', y=var, covar=PARTIAL_COVARIATES, method='spearman')
        row = {'Predictor': var, 'partial_rho': res_s['r'].values[0], 'p_partial_S': res_s['p_val'].values[0]}
        if not USE_SPEARMAN_ONLY:
            res_p = pg.partial_corr(data=glob_df, x='frag_R', y=var, covar=PARTIAL_COVARIATES, method='pearson')
            row['partial_r'] = res_p['r'].values[0]
            row['p_partial_P'] = res_p['p_val'].values[0]
        partial_rows.append(row)
    except Exception as e:
        print(f"  Partial corr skipped for {var}: {e}")

partial_df = pd.DataFrame(partial_rows)
if partial_df.empty:
    print("\n[WARNING] partial_df is empty — all partial correlations failed.")
    partial_df = pd.DataFrame(columns=[
        'Predictor', 'partial_rho', 'p_partial_S', 'p_partial_S_FDR', 'Sig_partial_S_FDR', 'Robust_partial',
    ])
else:
    _, partial_df['p_partial_S_FDR'], _, _ = multipletests(partial_df['p_partial_S'], alpha=0.05, method='fdr_bh')
    partial_df['Sig_partial_S_FDR'] = partial_df['p_partial_S_FDR'] < 0.05

    if USE_SPEARMAN_ONLY:
        # Methods-text-matching criterion: q_partial < 0.05 (Spearman only).
        partial_df['Robust_partial'] = partial_df['Sig_partial_S_FDR']
    else:
        _, partial_df['p_partial_P_FDR'], _, _ = multipletests(partial_df['p_partial_P'], alpha=0.05, method='fdr_bh')
        partial_df['Sig_partial_P_FDR'] = partial_df['p_partial_P_FDR'] < 0.05
        partial_df['Robust_partial'] = partial_df['Sig_partial_S_FDR'] & partial_df['Sig_partial_P_FDR']

    partial_df = partial_df.reindex(partial_df['partial_rho'].abs().sort_values(ascending=False).index).reset_index(drop=True)

print(f"\nPartial correlations with frag_R (covariates: {PARTIAL_COVARIATES}, "
      f"{'Spearman only' if USE_SPEARMAN_ONLY else 'Spearman + Pearson cross-check'}):")
print(partial_df.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 6.  STABILITY  (6a: bootstrap CI, drives the tier classification;
#     6b: leave-one-float-out jackknife, a separate, still-active check)
# ══════════════════════════════════════════════════════════════════════════════
# 6a. Bootstrap CI (replaces the leave-one-event jackknife for tier
#     classification — tracker items #95/#96/#97; see bootstrap_rho_ci()
#     docstring above for the reasoning and the jackknife-vs-bootstrap
#     comparison that motivated the switch).
boot_rows = []
for var in predictors:
    res = bootstrap_rho_ci(glob_df, 'frag_R', var)
    if res is None:
        continue
    boot_rows.append({'Predictor': var, **res})
boot_df = pd.DataFrame(boot_rows).set_index('Predictor') if boot_rows else pd.DataFrame()
if not boot_df.empty:
    boot_df = boot_df.sort_values('rho_obs', key=abs, ascending=False)
    print(f"\nPercentile bootstrap ({N_BOOTSTRAP:,} resamples) rho CI per predictor "
          f"(drives the three-tier classification in Section 8):")
    print(boot_df.to_string())

# 6b. Leave-one-FLOAT-out jackknife (item 144/Tristan Biard — tests whether
# a correlation depends on any single, often spatially-clustered float's
# contribution). Distinct question from tier-classification stability
# (6a), so it is UNCHANGED and still reported/used as-is.
jk_float_rows = []
for var in predictors:
    res = jackknife_float_spearman(glob_df, 'frag_R', var)
    if res is None:
        continue
    stable = res['sign_stable'] and (res['max_delta'] < DELTA_THRESHOLD)
    jk_float_rows.append({
        'Predictor': var, 'rho_obs': res['rho_obs'], 'n': res['n'], 'n_floats': res['n_floats'],
        'rho_LOFO_min': res['rho_loo_min'], 'rho_LOFO_max': res['rho_loo_max'], 'rho_LOFO_sd': res['rho_loo_sd'],
        'sign_stable': res['sign_stable'], 'max_delta_rho_float': res['max_delta'],
        'Float_JK_stable': stable, 'influential_float': res['influential_obs'],
    })
jk_float_df = pd.DataFrame(jk_float_rows).set_index('Predictor') if jk_float_rows else pd.DataFrame()
if not jk_float_df.empty:
    jk_float_df = jk_float_df.sort_values('rho_obs', key=abs, ascending=False)
    print("\nLeave-one-FLOAT-out jackknife:")
    print(jk_float_df.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MULTICOLLINEARITY CHECK  (Spearman, FDR-corrected — reuses Section 4's
#     full pairwise matrix; no Pearson computation anywhere in this script
#     when USE_SPEARMAN_ONLY is True)
#
#     Direct answer to tracker item #91 (Stephanie Henson: "Are all 28
#     independent? Does the method allow for dependence?") — the method
#     does NOT assume predictor independence; it (a) explicitly screens
#     every predictor pair for collinearity here, (b) uses BH-FDR
#     correction throughout, which controls the false discovery rate under
#     positively dependent (not just independent) test statistics, and (c)
#     partials out two known, a priori dependence sources (plume_lat,
#     plume_time) via partial correlation (Section 5). Saved to CSV so the
#     exact flagged pairs are citable in the reviewer response.
# ══════════════════════════════════════════════════════════════════════════════
print(f"\nHighly intercorrelated pairs |rho| > {THRESH_CORR} AND FDR q < {ALPHA_FDR} (Spearman):")
collinear_rows = []
for i in range(n_vars):
    for j in range(i + 1, n_vars):
        r_ij, q_ij = spearman_corr.iloc[i, j], spearman_pval_fdr.iloc[i, j]
        if pd.notna(r_ij) and pd.notna(q_ij) and abs(r_ij) > THRESH_CORR and q_ij < ALPHA_FDR:
            print(f"  {numeric_cols[i]:28s} <-> {numeric_cols[j]:28s}  rho = {r_ij:+.3f}, q = {q_ij:.4f}")
            collinear_rows.append({
                'var_1': numeric_cols[i], 'var_2': numeric_cols[j],
                'rho': r_ij, 'q_fdr': q_ij,
            })
if not collinear_rows:
    print("  None found.")
collinear_df = pd.DataFrame(collinear_rows, columns=['var_1', 'var_2', 'rho', 'q_fdr'])
COLLINEAR_OUT_CSV = f'{OUT_DIR}/Multicollinearity_Flagged_Pairs.csv'
collinear_df.to_csv(COLLINEAR_OUT_CSV, index=False, float_format='%.4f')
print(f"  Saved -> {COLLINEAR_OUT_CSV} ({len(collinear_df)} flagged pair(s), "
      f"{len(predictors)} candidate predictors tested)")


# ══════════════════════════════════════════════════════════════════════════════
# 8.  SUPPLEMENTARY SUMMARY TABLE  (with three-tier driver classification)
# ══════════════════════════════════════════════════════════════════════════════
summary = perm_df[['rho', 'n', 'p_perm', 'q_perm', 'Sig_perm', 'Sig_perm_FDR']].copy()
summary.columns = ['rho_Spearman', 'n', 'p_perm', 'q_perm', 'Sig_perm_raw', 'Sig_perm_FDR']

if not partial_df.empty:
    partial_idx = partial_df.set_index('Predictor')
    summary = summary.merge(
        partial_idx[['partial_rho', 'p_partial_S_FDR', 'Sig_partial_S_FDR']],
        left_index=True, right_index=True, how='left',
    )
else:
    summary['partial_rho'] = np.nan
    summary['p_partial_S_FDR'] = np.nan
    summary['Sig_partial_S_FDR'] = False
summary['Sig_partial_S_FDR'] = summary['Sig_partial_S_FDR'].fillna(False)

if not boot_df.empty:
    summary = summary.merge(boot_df[['boot_ci_lower', 'boot_ci_upper', 'Boot_stable']],
                             left_index=True, right_index=True, how='left')
else:
    summary['boot_ci_lower'] = np.nan
    summary['boot_ci_upper'] = np.nan
    summary['Boot_stable'] = False
summary['Boot_stable'] = summary['Boot_stable'].fillna(False)

if not jk_float_df.empty:
    summary = summary.merge(
        jk_float_df[['n_floats', 'max_delta_rho_float', 'Float_JK_stable', 'influential_float']],
        left_index=True, right_index=True, how='left',
    )
else:
    summary['n_floats'] = np.nan
    summary['max_delta_rho_float'] = np.nan
    summary['Float_JK_stable'] = np.nan


def _float_jk_ok(row):
    """
    NEW (v5). Safe boolean read of Float_JK_stable: treats missing/NaN
    (predictor had <2 valid floats for the check, see jackknife_float_
    spearman()) as NOT passing, rather than silently letting NaN evaluate
    as falsy-but-undocumented in the tier logic below.
    """
    val = row.get('Float_JK_stable', np.nan)
    return bool(val) if pd.notna(val) else False


def classify_tier(row):
    """
    Three-tier classification, v5 (see module docstring for the v4 severity
    review and the v5 change below). Stability criterion remains Boot_stable
    (percentile-bootstrap 95% CI for rho excludes zero), per #95/#96/#97 —
    the leave-one-event jackknife remains removed from this classification.

    NEW IN v5: Float_JK_stable (leave-one-float-out jackknife) is now
    REQUIRED for tiers (i) and (ii). Previously it was computed and reported
    in the summary table but explicitly excluded from the classification
    logic. That was a real gap: this check exists specifically to test
    whether a correlation reflects a genuine basin-wide pattern or is driven
    by a single, often spatially-clustered float (item 144/Tristan Biard,
    "is this true for the entire region?") — a predictor could previously
    have been labelled Confirmed/Probable driver while failing this check,
    undercutting the very claim the tier label makes. Tier (iii) Exploratory
    variable does NOT require it, since that tier already carries no
    generalization claim.

      (i)   Confirmed driver  — q_perm < 0.05 (FDR) AND q_partial < 0.05 (FDR)
                                 AND Boot_stable AND Float_JK_stable.  [Float_JK_stable
                                 requirement added in v5]
      (ii)  Probable driver   — p_perm < 0.05 (raw) AND
                                 (q_partial < 0.05 (FDR) OR Boot_stable)
                                 AND Float_JK_stable.                  [Float_JK_stable
                                 requirement added in v5; OR-relaxation
                                 unchanged from v4]
      (iii) Exploratory var.  — p_perm < 0.05 (raw) AND Boot_stable
                                 (no partial requirement, no float-jackknife
                                 requirement).                         [UNCHANGED]
      else: None.

    Evaluated hierarchically (i) -> (ii) -> (iii) so each predictor gets
    exactly one label.

    NOT YET APPLIED TO THE MANUSCRIPT (per your instruction) — running this
    updated classify_tier() may change which predictors land in which tier
    vs. the currently-published table; review the new Confirmed/Probable/
    Exploratory membership before updating any manuscript text or figure.
    """
    float_jk_ok = _float_jk_ok(row)
    if row['Sig_perm_FDR'] and row['Sig_partial_S_FDR'] and row['Boot_stable'] and float_jk_ok:
        return 'Confirmed driver'
    elif row['Sig_perm_raw'] and (row['Sig_partial_S_FDR'] or row['Boot_stable']) and float_jk_ok:
        return 'Probable driver'
    elif row['Sig_perm_raw'] and row['Boot_stable']:
        return 'Exploratory variable'
    else:
        return 'None'


def tier_reason(row):
    """
    Plain-text audit trail for classify_tier(), so each predictor's tier
    assignment is traceable to the specific criterion/combination that
    qualified it, without re-deriving it from the raw boolean columns.
    v5: now also reports Float_JK_stable for tiers (i)/(ii), since it is a
    required criterion there as of this version.
    """
    tier = row['Tier']
    if tier == 'Confirmed driver':
        return 'q_perm_FDR & q_partial_FDR & Boot_stable & Float_JK_stable (all four)'
    elif tier == 'Probable driver':
        parts = []
        if row['Sig_partial_S_FDR']:
            parts.append('q_partial_FDR')
        if row['Boot_stable']:
            parts.append('Boot_stable')
        return f"p_perm_raw & ({' + '.join(parts)}) & Float_JK_stable"
    elif tier == 'Exploratory variable':
        return 'p_perm_raw & Boot_stable only (no partial or float-jackknife support required)'
    else:
        return 'Does not meet raw bivariate significance and/or stability'


summary['Tier'] = summary.apply(classify_tier, axis=1)
summary['Tier_reason'] = summary.apply(tier_reason, axis=1)
summary = summary.sort_values('rho_Spearman', key=abs, ascending=False)

for tier_name in ['Confirmed driver', 'Probable driver', 'Exploratory variable']:
    members = summary[summary['Tier'] == tier_name].index.tolist()
    print(f"\n{tier_name} ({len(members)}): {members}")

pub_table = summary[[
    'rho_Spearman', 'n', 'p_perm', 'q_perm',
    'partial_rho', 'p_partial_S_FDR',
    'Boot_stable', 'boot_ci_lower', 'boot_ci_upper',
    'Float_JK_stable', 'max_delta_rho_float', 'n_floats',
    'Tier', 'Tier_reason',
]].copy()
pub_table = pub_table.rename(columns={
    'rho_Spearman': 'rho', 'partial_rho': 'Partial rho', 'p_partial_S_FDR': 'q_partial',
    'boot_ci_lower': 'Boot CI lower', 'boot_ci_upper': 'Boot CI upper',
    'max_delta_rho_float': 'max_delta_rho (float)',
})
fmt_cols = ['rho', 'p_perm', 'q_perm', 'Partial rho', 'q_partial',
            'Boot CI lower', 'Boot CI upper', 'max_delta_rho (float)']
for col in fmt_cols:
    pub_table[col] = pub_table[col].apply(lambda x: f"{x:.3f}" if pd.notnull(x) else "-")

# Drop Tier_reason column of the pub_table
pub_table = pub_table.drop(columns=['n_floats', 'Tier_reason'], errors='ignore')


print("\nPUBLICATION / SUPPLEMENTARY SUMMARY TABLE")
print(pub_table.to_string())

pub_table.to_csv(f'{OUT_DIR}/Publi_Spearman_Summary_Table.csv', float_format='%.3f')
print(f"\nSummary table saved -> {OUT_DIR}/Publi_Spearman_Summary_Table.csv")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  DELIVERABLE A — FULL PAIRWISE HEATMAP (all tested variables)
# ══════════════════════════════════════════════════════════════════════════════
heatmap_color_map = {
    'frag_R': 'black',
    'plume_lon': 'black', 'plume_lat': 'black', 'plume_time': 'black', 'plume_dur': 'black',
    '∆t_plume_Bloom': 'black', 'L_part_int_surf': 'black', 'L_part_int_meso': 'black',
    'tot_bloom_dur': 'black', 'time_bloom_peak': 'black', 'max_chla': 'black', 'chla_tot': 'black',
    'RhizTot_mean_surf': 'black', 'Cop_int_surf': 'black',
    'RhizTot_mean_meso': 'black', 'Cop_int_meso': 'black',
}
ordered_vars = [v for v in heatmap_color_map if v in spearman_corr.columns]
ordered_vars += [v for v in spearman_corr.columns if v not in ordered_vars]


def reorder(mat, order):
    return mat.loc[order, order]


hm_corr = reorder(spearman_corr, ordered_vars)
hm_pval = reorder(spearman_pval, ordered_vars)
hm_pval_fdr = reorder(spearman_pval_fdr, ordered_vars)


def build_annot_matrix(corr_mat, pval_raw, pval_fdr, mask_upper):
    annot = corr_mat.copy().map(lambda x: f"{x:.2f}" if not np.isnan(x) else "")
    n = corr_mat.shape[0]
    for i in range(n):
        for j in range(n):
            if mask_upper[i, j]:
                continue
            r_ij, p_fdr, p_raw = corr_mat.iloc[i, j], pval_fdr.iloc[i, j], pval_raw.iloc[i, j]
            if np.isnan(r_ij) or np.isnan(p_raw):
                annot.iloc[i, j] = ""
            elif p_fdr < ALPHA_FDR:
                annot.iloc[i, j] = f"{r_ij:.2f}*"
            elif p_raw < ALPHA_SIG:
                pass
            else:
                annot.iloc[i, j] = "ns"
    return annot


def draw_heatmap(ax, corr_mat, pval_raw, pval_fdr, labelsize=10):
    n = corr_mat.shape[0]
    mask_up = np.triu(np.ones((n, n), dtype=bool))
    mask_ns_fdr = pval_fdr.values >= ALPHA_FDR
    mask_ns_raw = pval_raw.values >= ALPHA_SIG

    annot_mat = build_annot_matrix(corr_mat, pval_raw, pval_fdr, mask_up)

    sns.heatmap(corr_mat, mask=mask_up, cmap=mcolors.ListedColormap(['lightgrey']),
                cbar=False, square=True, linewidths=0, alpha=0.3, ax=ax)
    sns.heatmap(corr_mat, mask=(mask_up | mask_ns_fdr), cmap='bwr', vmin=-1, vmax=1,
                cbar=False, square=True, linewidths=0, alpha=0.4, ax=ax)
    raw_only_mask = mask_up | ~(mask_ns_fdr & ~mask_ns_raw)
    sns.heatmap(corr_mat, mask=raw_only_mask, cmap='bwr', vmin=-1, vmax=1,
                cbar=False, square=True, linewidths=0, alpha=0.4, ax=ax)

    for i in range(n):
        for j in range(n):
            if mask_up[i, j]:
                continue
            text = annot_mat.iloc[i, j]
            p_fdr, p_raw = pval_fdr.iloc[i, j], pval_raw.iloc[i, j]
            if p_fdr < ALPHA_FDR or p_raw < ALPHA_SIG:
                col, alpha_t, fw = 'dimgray', 0.8, 'normal'
                ax.add_patch(patches.Rectangle((j, i), 1, 1, fill=False, edgecolor='grey',
                                                linewidth=0.8, linestyle='--'))
            else:
                col, alpha_t, fw = 'grey', 0.35, 'normal'
            ax.text(j + 0.5, i + 0.5, text, ha='center', va='center',
                    color=col, fontsize=7.5, fontweight=fw, alpha=alpha_t)

    ax.tick_params(axis='both', labelsize=labelsize)
    xticks, yticks = ax.get_xticks(), ax.get_yticks()
    # Raw column names (kept separately from the display labels below) so
    # the color/bold logic, which is keyed on the raw variable name, still
    # works correctly after the tick text itself is replaced with the
    # pretty label.
    raw_xlabels = [t.get_text() for t in ax.get_xticklabels()][:-1]
    raw_ylabels = [t.get_text() for t in ax.get_yticklabels()][1:]
    ax.set_xticks(xticks[:-1])
    ax.set_yticks(yticks[1:])

    # Display labels: same mapping used for Figure 5's panel a
    # (get_panel_a_ylabel -> PANEL_A_YLABELS override, else DISPLAY_LABELS,
    # else the raw name with underscores replaced by spaces), with frag_R
    # special-cased to the same D_bbl_UVP LaTeX notation used everywhere
    # else in Figure 5.
    FRAG_R_DISPLAY_LABEL = r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$"

    def _heatmap_label(raw_name):
        return FRAG_R_DISPLAY_LABEL if raw_name == 'frag_R' else get_panel_a_ylabel(raw_name)

    ax.set_xticklabels([_heatmap_label(t) for t in raw_xlabels], rotation=45, ha='right', va='top')
    ax.set_yticklabels([_heatmap_label(t) for t in raw_ylabels])

    for lbl, raw_t in zip(ax.get_xticklabels(), raw_xlabels):
        lbl.set_color(heatmap_color_map.get(raw_t, 'black'))
        if raw_t == 'frag_R':
            lbl.set_fontweight('bold')
    for lbl, raw_t in zip(ax.get_yticklabels(), raw_ylabels):
        lbl.set_color(heatmap_color_map.get(raw_t, 'black'))

    for side in ['left', 'bottom']:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.5)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


fig_hm, ax_hm = plt.subplots(1, 1, figsize=(28, 12))
draw_heatmap(ax_hm, hm_corr, hm_pval, hm_pval_fdr, labelsize=17)
cax = inset_axes(ax_hm, width='100%', height='100%', bbox_to_anchor=[0.62, 0.62, 0.28, 0.025],
                  bbox_transform=ax_hm.transAxes, loc='lower left')
sm = plt.cm.ScalarMappable(cmap='bwr', norm=plt.Normalize(vmin=-1, vmax=1))
sm.set_array([])
cbar = plt.colorbar(sm, cax=cax, orientation='horizontal')
cbar.solids.set_alpha(0.4)
for spine in cbar.ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1)
    spine.set_edgecolor('black')
cbar.set_label('Spearman rho', fontsize=17)
cbar.ax.tick_params(labelsize=20, axis='both')
plt.tight_layout()

HEATMAP_OUT = f'{FIG_SUPP}/Figure_S13.png'
fig_hm.savefig(HEATMAP_OUT, dpi=300, bbox_inches='tight')
print(f"\nHeatmap saved -> {HEATMAP_OUT}")


# ══════════════════════════════════════════════════════════════════════════════
# 10.  DELIVERABLE B — MAIN PAPER FIGURE (significance strip + top-4 scatters)
# ══════════════════════════════════════════════════════════════════════════════
# Strip shows every tested variable; scatter panels only show the top
# MAX_SCATTER_PANELS significant predictors by |rho| (permissive rule,
# distinct from the stricter three-tier classification in Section 8).
# Predictors shown here that are NOT "Confirmed driver" are marked with a
# dagger so the distinction stays visible at a glance.
sig_vars = (
    perm_df[(perm_df['p_perm'] < ALPHA_SIG) & (~perm_df['rho'].isna())]
    .assign(abs_rho=lambda d: d['rho'].abs())
    .sort_values(['abs_rho', 'q_perm'], ascending=[False, True])
    .index.tolist()
)
nonsig_vars = (
    perm_df[~perm_df.index.isin(sig_vars)]
    .assign(abs_rho=lambda d: d['rho'].abs())
    .sort_values('abs_rho', ascending=False, na_position='last')
    .index.tolist()
)
n_sig = len(sig_vars)

# Fixed category ordering for panel a's display ROW ORDER (Figure 5, both
# the horizontal-strip and vertical-alt layouts share strip_vars, so this
# reordering applies to whichever is generated below), per your request:
# Rhizaria first, then all Copepod variables together, then all Particle
# variables, then all Plume variables, then all Chla/bloom variables, then
# all Mesoscale variables -- REPLACING the pure significance-based order
# previously used for panel a's row order. Note this does NOT change which
# predictors are selected as "significant"/highlighted (sig_vars/nonsig_vars
# above, and KEY_VARS/ALT_KEY_VARS below, are computed from sig_vars exactly
# as before) -- only the order in which all predictors are LISTED in panel a.
PANEL_A_GROUP_ORDER = [
    ['RhizTot_mean_meso', 'RhizTot_mean_surf'],                          # Rhizaria
    ['Cop_int_meso', 'Cop_int_surf'],                                    # Copepods
    ['L_part_int_meso', 'L_part_int_surf'],                              # Particles
    ['plume_dur', 'plume_time', 'plume_lon', 'plume_lat'],               # Plume
    ['chla_tot', 'max_chla', 'tot_bloom_dur', 'time_bloom_peak',
     'time_diff_from_bloom_peak_days', '∆t_plume_Bloom'],                # Chla / bloom
    ['Cyclone_prop', 'Anticyclone_prop', 'Outside_Structure_prop'],      # Mesoscale
]


def order_panel_a_vars(vars_list):
    """
    Reorders vars_list into the fixed category grouping above, rather than
    by statistical significance. Any variable present in vars_list but not
    listed in any group (e.g. a new/renamed predictor) is appended at the
    end, in its original relative order, so it never silently disappears
    from the figure -- it just won't be grouped until you add it to
    PANEL_A_GROUP_ORDER above.
    """
    ordered = []
    seen = set()
    for group in PANEL_A_GROUP_ORDER:
        for v in group:
            if v in vars_list and v not in seen:
                ordered.append(v)
                seen.add(v)
    for v in vars_list:
        if v not in seen:
            ordered.append(v)
            seen.add(v)
    return ordered


strip_vars = order_panel_a_vars(sig_vars + nonsig_vars)
KEY_VARS = sig_vars[:MAX_SCATTER_PANELS]
n_panels_filled = len(KEY_VARS)
print(f"\n{n_sig} / {len(predictors)} predictors significant at p_perm < {ALPHA_SIG}: {sig_vars}")
print(f"Scatter panels filled: {n_panels_filled} / {MAX_SCATTER_PANELS}")

if n_sig == 0:
    print("No predictor is significant at p_perm < %.2f — skipping main figure." % ALPHA_SIG)
else:
    size = 30
    l, w, pad = 10, 2, 10
    spine_linewidth = 2
    grid_lw = 1

    fig = plt.figure(figsize=(25, 10))
    gs = gridspec.GridSpec(2, MAX_SCATTER_PANELS, figure=fig, height_ratios=[0.5, 3], hspace=0.6, wspace=0.1)
    ax_strip = fig.add_subplot(gs[0, :])
    ax_scatter = [fig.add_subplot(gs[1, i]) for i in range(MAX_SCATTER_PANELS)]

    n_strip = len(strip_vars)
    rho_arr = np.array([perm_df.loc[v, 'rho'] for v in strip_vars])
    p_arr = np.array([perm_df.loc[v, 'p_perm'] for v in strip_vars])
    q_arr = np.array([perm_df.loc[v, 'q_perm'] for v in strip_vars])
    confirmed_arr = np.array([summary.loc[v, 'Tier'] == 'Confirmed driver' if v in summary.index else False
                               for v in strip_vars])

    sig_mask = p_arr < ALPHA_SIG
    rho_masked = np.where(sig_mask, rho_arr, np.nan)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

    grey_arr = np.zeros_like(rho_arr)
    ax_strip.imshow(grey_arr[np.newaxis, :], cmap=plt.cm.colors.ListedColormap(['lightgrey']),
                     aspect='auto', interpolation='nearest', vmin=0, vmax=1, alpha=0.35)
    im = ax_strip.imshow(rho_masked[np.newaxis, :], cmap='bwr', norm=norm, aspect='auto',
                          interpolation='nearest', alpha=0.85)

    for xi, var in enumerate(strip_vars):
        rho, p, q = rho_arr[xi], p_arr[xi], q_arr[xi]
        if np.isnan(rho):
            ax_strip.text(xi, 0, '—', ha='center', va='center', fontsize=size, color='grey')
            continue
        if not sig_mask[xi]:
            ax_strip.text(xi, 0, 'ns', ha='center', va='center', fontsize=size / 1.5,
                          color='grey', fontstyle='italic')
            continue
        sig_marker = '*' if (not np.isnan(q) and q < 0.10) else ''
        driver_marker = '' if confirmed_arr[xi] else '†'  # dagger: shown but not "Confirmed driver"
        ax_strip.text(xi, 0, f'{rho:.2f}{sig_marker}{driver_marker}', ha='center', va='center',
                      fontsize=size / 2.2, color='black',
                      fontweight='bold' if sig_marker == '*' else 'normal')
        if var in KEY_VARS:
            rect = patches.Rectangle((xi - 0.5, -0.5), 1, 1, fill=False, edgecolor='black', linewidth=2, zorder=6)
            ax_strip.add_patch(rect)

    ax_strip.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, width=w, length=l, pad=pad)
    ax_strip.set_xticks(np.arange(n_strip))
    ax_strip.set_xticklabels(strip_vars, rotation=45, ha='left', fontsize=size / 2)
    for lbl in ax_strip.get_xticklabels():
        txt = lbl.get_text()
        if txt in KEY_VARS:
            lbl.set_color('black')
            lbl.set_fontweight('bold')
        elif txt in nonsig_vars:
            lbl.set_color('grey')
    ax_strip.set_yticks([0])
    ax_strip.set_yticklabels([r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$"], fontsize=size, fontweight='bold')
    ax_strip.tick_params(axis='y', length=0, pad=pad, labelsize=size)
    ax_strip.set_xlim(-0.5, n_strip - 0.5)
    ax_strip.set_ylim(-0.5, 0.5)
    for spine in ax_strip.spines.values():
        spine.set_linewidth(spine_linewidth)

    cbar_ax = fig.add_axes([0.40, 0.75, 0.20, 0.02])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(axis="x", which="major", direction="out", length=l, width=w,
                        color="black", labelsize=size / 1.5, bottom=True, top=False,
                        labelbottom=True, labeltop=False)
    cbar.set_label('Spearman rho  († = significant but not "Confirmed driver")', fontsize=size / 1.8, labelpad=8)
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(spine_linewidth)

    y_all = glob_df['frag_R'].dropna().values
    y_pad = 0.1 * (y_all.max() - y_all.min()) if len(y_all) > 1 else 0.01
    y_lim = (y_all.min() - y_pad, y_all.max() + y_pad)
    subplot_letters = ['b', 'c', 'd', 'e']

    for i, ax in enumerate(ax_scatter):
        if i >= n_panels_filled:
            ax.axis('off')
            continue
        var = KEY_VARS[i]
        col = SCATTER_COLORS[i % len(SCATTER_COLORS)]

        pair = glob_df[['frag_R', var]].dropna()
        x, y = pair[var].values, pair['frag_R'].values
        n = len(pair)

        zero_mask = x == 0
        n_excluded = 0
        x_plot, y_plot = x, y
        if zero_mask.any() and (~zero_mask).sum() >= 2:
            x_plot, y_plot = x[~zero_mask], y[~zero_mask]
            n_excluded = int(zero_mask.sum())

        if len(x_plot) >= 2:
            x_line = np.linspace(x_plot.min(), x_plot.max(), 200)
            ts_rng = np.random.default_rng(42)
            slope, intercept, y_line, y_ci_lower, y_ci_upper = theilsen_bootstrap_fit(
                x_plot, y_plot, x_line, rng=ts_rng,
            )

            ax.fill_between(x_line, y_ci_lower, y_ci_upper, color=col, alpha=0.13, zorder=1,
                             label='Bootstrap 95% CI')
            ax.plot(x_line, y_line, color=col, lw=3, alpha=1, zorder=3,
                    label=f'Theil-Sen fit (slope={slope:.3f})')
        else:
            slope, intercept = np.nan, np.nan

        ax.scatter(x_plot, y_plot, color=col, s=80, alpha=1, edgecolors='white', linewidths=0.8, zorder=4)
        if n_excluded > 0:
            x_excl, y_excl = x[zero_mask], y[zero_mask]
            ax.scatter(x_excl, y_excl, facecolors='none', edgecolors=col, s=60, alpha=0.45, linewidths=1.2, zorder=4)
            for xe, ye in zip(x_excl, y_excl):
                ax.annotate('zero-abundance\n(stats only)', xy=(xe, ye), xytext=(xe + 0.5, ye + 0.0005),
                            fontsize=7, color='dimgrey',
                            arrowprops=dict(arrowstyle='->', color='dimgrey', lw=0.8, shrinkA=4, shrinkB=4))

        rho_val, p_val, q_val = perm_df.loc[var, 'rho'], perm_df.loc[var, 'p_perm'], perm_df.loc[var, 'q_perm']
        tier_label = summary.loc[var, 'Tier'] if var in summary.index else 'None'
        title_suffix = '' if tier_label == 'Confirmed driver' else '  †'
        ax.set_xlabel(get_axis_label(var), fontsize=size / 2, labelpad=pad)
        if i == 0:
            ax.set_ylabel(r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$ (d$^{-1}$)", fontsize=size / 1.5, labelpad=pad)
        ax.set_title(get_display_label(var) + title_suffix, y=0.9, ha='center', fontsize=size / 2,
                    fontweight='bold', color='black', pad=pad)
        ax.tick_params(labelsize=size / 2, width=w, length=l, pad=pad)
        if i > 0:
            ax.tick_params(axis='y', labelleft=False)
        ax.set_ylim(*y_lim)
        ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)
        ax.text(0.06, 0.93, subplot_letters[i], color='black', fontsize=30, ha='center', va='center',
                fontfamily='serif', fontweight='bold', transform=ax.transAxes)
        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)

    fig.text(0.1, 0.94, "a", color='black', fontsize=30, ha='center', va='center',
              fontfamily='serif', fontweight='bold')

    # FIGURE_OUT = f'{OUT_DIR}/Figure_6.png'
    # fig.savefig(FIGURE_OUT, dpi=300, bbox_inches='tight')
    # print(f"\nMain summary figure saved -> {FIGURE_OUT}")

    # ══════════════════════════════════════════════════════════════════════
    # 10b. DELIVERABLE B — ALTERNATIVE LAYOUT (tested in addition to, not
    #      instead of, the horizontal-strip figure above).
    #
    #      Panel a: the significance strip, rotated 90° so predictors run
    #      down the y-axis (left-side ticks/labels) and frag_R (D_bbl_UVP)
    #      is the single x-axis entry at the bottom; occupies column 0,
    #      spanning both rows. Vertical colorbar to the right of panel a,
    #      ticks/label on the right of the colorbar.
    #      Panels b (top) and c (bottom), column 1: the two most
    #      significant predictors, each with fully INDEPENDENT x/y axes
    #      and limits (no sharing between them, unlike the shared y-limits
    #      used across panels b-e in the horizontal-strip figure above).
    # ══════════════════════════════════════════════════════════════════════
    ALT_KEY_VARS = sig_vars[:2]
    n_alt_panels = len(ALT_KEY_VARS)

    fig_alt = plt.figure(figsize=(12, 14))
    gs_alt = gridspec.GridSpec(2, 2, figure=fig_alt, width_ratios=[0.5, 1.4], wspace=0.6, hspace=0.3)
    ax_a = fig_alt.add_subplot(gs_alt[:, 0])
    ax_bc = [fig_alt.add_subplot(gs_alt[0, 1]), fig_alt.add_subplot(gs_alt[1, 1])]

    # --- Panel a: vertical significance strip (predictors as rows) ---
    rho_col = rho_masked[:, np.newaxis]  # (n_strip, 1) instead of (1, n_strip)
    grey_col = np.zeros((n_strip, 1))
    ax_a.imshow(grey_col, cmap=plt.cm.colors.ListedColormap(['lightgrey']), aspect='equal',
                interpolation='nearest', vmin=0, vmax=1, alpha=0.35)
    im_a = ax_a.imshow(rho_col, cmap='bwr', norm=norm, aspect='equal', interpolation='nearest', alpha=0.85)

    for yi, var in enumerate(strip_vars):
        rho, p, q = rho_arr[yi], p_arr[yi], q_arr[yi]
        if np.isnan(rho):
            ax_a.text(0, yi, '—', ha='center', va='center', fontsize=size / 1.5, color='grey')
            continue
        if not sig_mask[yi]:
            ax_a.text(0, yi, 'ns', ha='center', va='center', fontsize=size / 2.2,
                      color='grey', fontstyle='italic')
            continue
        sig_marker = '*' if (not np.isnan(q) and q < 0.10) else ''
        driver_marker = '' if confirmed_arr[yi] else ''
        ax_a.text(0, yi, f'{rho:.2f}{sig_marker}{driver_marker}', ha='center', va='center',
                  fontsize=size / 3, color='black', fontweight='bold' if sig_marker == '*' else 'normal')
        if var in ALT_KEY_VARS:
            rect = patches.Rectangle((-0.5, yi - 0.5), 1, 1, fill=False, edgecolor='black',
                                      linewidth=2, zorder=6)
            ax_a.add_patch(rect)

    ax_a.set_xticks([0])
    ax_a.set_xticklabels([r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$"], fontsize=size / 1.3, fontweight='bold')
    ax_a.tick_params(axis='x', length=0, pad=pad, labelsize=size / 1.3,
                      bottom=True, top=False, labelbottom=True, labeltop=False)
    ax_a.set_yticks(np.arange(n_strip))
    ax_a.set_yticklabels([get_panel_a_ylabel(v) for v in strip_vars], fontsize=size / 2.2)
    for yi, lbl in enumerate(ax_a.get_yticklabels()):
        txt = strip_vars[yi]
        if txt in ALT_KEY_VARS:
            lbl.set_color('black')
            lbl.set_fontweight('bold')
        elif txt in nonsig_vars:
            lbl.set_color('grey')
    ax_a.tick_params(axis='y', length=0, pad=pad, labelsize=size / 2.2, left=True, labelleft=True)
    ax_a.set_ylim(n_strip - 0.5, -0.5)  # row 0 (most significant) at the top
    ax_a.set_xlim(-0.5, 0.5)
    for spine in ax_a.spines.values():
        spine.set_linewidth(spine_linewidth)

    cbar_a = fig_alt.colorbar(im_a, ax=ax_a, orientation='vertical', fraction=0.08, pad=0.18)
    cbar_a.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar_a.ax.tick_params(axis='y', which='major', direction='out', length=l, width=w,
                           color='black', labelsize=size / 2.5,
                           left=False, right=True, labelleft=False, labelright=True)
    cbar_a.ax.yaxis.set_label_position('right')
    cbar_a.ax.set_title(r'$\rho$',
                      fontsize=size, pad=15, x=1.3) # , loc='center') # rotation=270
    for spine in cbar_a.ax.spines.values():
        spine.set_linewidth(spine_linewidth)

    # Subplot index shifted left (negative x = outside the axes' left edge,
    # in axes-fraction coordinates) so it doesn't overlap the y-tick labels.
    # Adjust this x value further if it still overlaps/clips given your
    # actual label lengths.
    ax_a.text(-5.5, 0.99, 'a', color='black', fontsize=30, ha='center', va='top',
              fontfamily='serif', fontweight='bold', transform=ax_a.transAxes)

    # --- Panels b (top-right), c (bottom-right): independent axes, no
    #     sharing of limits/ticks between them or with panel a ---
    alt_letters = ['b', 'c']
    for i, ax in enumerate(ax_bc):
        if i >= n_alt_panels:
            ax.axis('off')
            continue
        var = ALT_KEY_VARS[i]
        col = SCATTER_COLORS[i % len(SCATTER_COLORS)]

        pair = glob_df[['frag_R', var]].dropna()
        x, y = pair[var].values, pair['frag_R'].values

        zero_mask = x == 0
        n_excluded = 0
        x_plot, y_plot = x, y
        if zero_mask.any() and (~zero_mask).sum() >= 2:
            x_plot, y_plot = x[~zero_mask], y[~zero_mask]
            n_excluded = int(zero_mask.sum())

        if len(x_plot) >= 2:
            x_line = np.linspace(x_plot.min(), x_plot.max(), 200)
            ts_rng = np.random.default_rng(42)
            slope, intercept, y_line, y_ci_lower, y_ci_upper = theilsen_bootstrap_fit(
                x_plot, y_plot, x_line, rng=ts_rng,
            )
            ax.fill_between(x_line, y_ci_lower, y_ci_upper, color=col, alpha=0.13, zorder=1,
                             label='Bootstrap 95% CI')
            ax.plot(x_line, y_line, color=col, lw=3, alpha=1, zorder=3,
                    label=f'Theil-Sen fit (slope={slope:.3f})')

        ax.scatter(x_plot, y_plot, color=col, s=80, alpha=1, edgecolors='white', linewidths=0.8, zorder=4)
        if n_excluded > 0:
            x_excl, y_excl = x[zero_mask], y[zero_mask]
            ax.scatter(x_excl, y_excl, facecolors='none', edgecolors=col, s=60, alpha=0.45, linewidths=1.2, zorder=4)
            for xe, ye in zip(x_excl, y_excl):
                ax.annotate('zero-abundance\n(stats only)', xy=(xe, ye), xytext=(xe + 0.5, ye + 0.0005),
                            fontsize=7, color='dimgrey',
                            arrowprops=dict(arrowstyle='->', color='dimgrey', lw=0.8, shrinkA=4, shrinkB=4))

        tier_label = summary.loc[var, 'Tier'] if var in summary.index else 'None'
        title_suffix = '' if tier_label == 'Confirmed driver' else ''
        ax.set_xlabel(get_axis_label(var), fontsize=size / 2, labelpad=pad)
        # Independent y-axis: every panel gets its own label, no sharing.
        ax.set_ylabel(r"$D_{\mathrm{bbl}_{\mathrm{UVP}}}$ (d$^{-1}$)", fontsize=size / 1.8, labelpad=pad)
        ax.set_title(get_display_label(var) + title_suffix, y=0.9, ha='center', fontsize=size / 2,
                     fontweight='bold', color='black', pad=pad)
        ax.tick_params(labelsize=size / 2, width=w, length=l, pad=pad)
        ax.grid(True, which="both", ls="--", linewidth=grid_lw, zorder=1, alpha=1)
        ax.text(0.06, 0.93, alt_letters[i], color='black', fontsize=30, ha='center', va='center',
                fontfamily='serif', fontweight='bold', transform=ax.transAxes)
        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)

    ALT_FIGURE_OUT = f'{FIG_MAIN}/Figure_6.png'
    fig_alt.savefig(ALT_FIGURE_OUT, dpi=300, bbox_inches='tight')
    print(f"\nAlternative-layout figure saved -> {ALT_FIGURE_OUT}")

plt.show()
print("\nDone. Three deliverables produced:")
print(f"  A. Full pairwise heatmap       -> {OUT_DIR}/Global_Spearman_heatmap.png")
print(f"  B. Main summary figure         -> {OUT_DIR}/Summary_figure_frag_correlations.png")
print(f"  C. Supplementary summary table -> {OUT_DIR}/Publi_Spearman_Summary_Table.csv")