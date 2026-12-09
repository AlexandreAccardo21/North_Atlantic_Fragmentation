# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
_sys.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis'))  # shared Frag_functions.py
# -------------------------------------------------------------------------------------------
# =============================================================================
# Diagnostic_uncertainty_narrative_reconciliation.py
#
# Purpose: resolve tracker comment #167 (Nathan Briggs, flagged HIGH PRIORITY,
# "reviewer would catch this"). The Results text states:
#   "at depths of 600-800 m, the systematic sensitivity of the fragmentation
#   rate ranged from 0 to 2.9 d-1"
# which looks wildly larger than Fig. 3b's total uncertainty band
# (~ -0.02 to 0.04 d-1). Nathan asks whether this is a misunderstanding or a
# per-pulse-vs-aggregated mismatch.
#
# Diagnosis (from reading Compute_rate_uncertainties_robust.py): these are
# TWO DIFFERENT QUANTITIES that the text is conflating:
#   1. `delta_ws_lower` / `delta_ws_upper` - the RAW, single-parameter
#      sensitivity of frag_rate to w_s alone: |median(frag_rate) at the
#      CENTRAL w_s=5 minus median(frag_rate) at the EXTREME w_s=0 or w_s=10|,
#      BEFORE being combined with the other three uncertainty terms. This is
#      a large, standalone "how much would the answer change if we used the
#      most extreme plausible w_s" bound, not something ever meant to be read
#      on its own as "the uncertainty."
#   2. `total_uncert_lower` / `total_uncert_upper` - the actual quantity
#      plotted in Fig. 3b - all four terms (natural variability, ws, K, wbbl)
#      combined IN QUADRATURE (sqrt of sum of squares) around the median.
#      Quadrature combination is why the combined band is much narrower than
#      any single raw component: squaring then sqrt-ing a sum systematically
#      shrinks the combined value relative to its largest input term,
#      especially when (as the text's own variance breakdown states) ws only
#      contributes 21-30% of the total variance.
# The "0 to 2.9 d-1" figure is almost certainly the raw delta_ws range (item
# 1), mistakenly reported in the same sentence/units as if it were comparable
# to the combined uncertainty band shown in Fig. 3b (item 2). This script
# recomputes both quantities directly from the robust uncertainty-budget CSV
# so the Results paragraph can be corrected with numbers that are internally
# consistent with Fig. 3b, and so the raw-vs-combined distinction is labeled
# explicitly if the raw number is still worth reporting somewhere.
#
# NOTE: this is a read-only diagnostic - it does not modify
# Compute_rate_uncertainties_robust.py or its outputs, it only reconciles the
# numbers already produced by that script against what the text claims.
# =============================================================================
import os

import numpy as np
import pandas as pd

# Same PROJECT_ROOT/DATA_ROOT convention as Compute_rate_uncertainties_robust.py
PROJECT_ROOT = ROOT  # repository root (see config.py)
DATA_ROOT = f'{FRAG}'

BUDGET_CSV = f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_FragRate_Robust.csv'
OUT_CSV = f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/FragRate_Narrative_Reconciliation_Summary.csv'

TARGET_VAR = 'frag_rate'
MEDIAN_COL = f'{TARGET_VAR}_median'

# ffrag (contrib_frag_tot_turnover) - the second variable quoted alongside
# DbblUVP/frag_rate in the same Results paragraph (item 204's flagged,
# still-unchecked piece). Defined here (not just in Section 4) so both the
# per-layer magnitude summary (Section 1b) and the integrated variance
# decomposition (Section 4) can share one load of this CSV.
CONTRIB_VAR = 'contrib_frag_tot_turnover'
CONTRIB_MEDIAN_COL = f'{CONTRIB_VAR}_median'
CONTRIB_BUDGET_CSV = f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/Global_Uncert_Budget_ContribFrag_Robust.csv'
CONTRIB_OUT_CSV = f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/ContribFrag_Narrative_Reconciliation_Summary.csv'

# Depth layers exactly as described in the Results paragraph.
# Convention: lower bound exclusive, upper bound inclusive, except the first
# layer's lower bound (200 m) is inclusive - avoids double-counting the
# 400 m / 800 m boundary bins between layers.
LAYERS = [
    ('upper_mesopelagic_200_400', 200, 400),
    ('mid_mesopelagic_400_800', 400, 800),
    ('lower_mesopelagic_800_1000', 800, 1000),
]


def assign_layer(depth):
    for name, lo, hi in LAYERS:
        if (depth >= lo if lo == 200 else depth > lo) and depth <= hi:
            return name
    return None


if not os.path.exists(BUDGET_CSV):
    raise FileNotFoundError(
        f"{BUDGET_CSV} not found - run Compute_rate_uncertainties_robust.py first "
        f"(this diagnostic only reads its output, never recomputes the budget itself)."
    )

df = pd.read_csv(BUDGET_CSV)
df['depth_layer'] = df['depth_binned'].apply(assign_layer)
unassigned = df[df['depth_layer'].isna()]
if not unassigned.empty:
    print(f"[INFO] {len(unassigned)} depth bin(s) fall outside the 200-1000 m range "
          f"described in the paragraph and are excluded from the layer summary: "
          f"{sorted(unassigned['depth_binned'].unique())}")
df_meso = df[df['depth_layer'].notna()].copy()


# =============================================================================
# 1. What Fig. 3b actually shows: the COMBINED (quadrature) uncertainty band,
#    per depth layer - this is what the Results text should be quoting.
#    Refactored into a reusable function so it can be run once for frag_rate
#    (DbblUVP) and once for contrib_frag_tot_turnover (ffrag) - item 204's
#    flagged, still-unchecked piece - without duplicating the loop.
# =============================================================================
def combined_layer_summary(budget_df, median_col, var_label):
    """
    Per-layer magnitude summary: mean median value, mean combined
    (quadrature) uncertainty, and the min/max combined band across the
    bins in each layer. budget_df must already have a 'depth_layer' column
    assigned via assign_layer() and be filtered to the mesopelagic rows.
    """
    rows = []
    for name, lo, hi in LAYERS:
        sub = budget_df[budget_df['depth_layer'] == name]
        if sub.empty:
            continue
        rows.append({
            'depth_layer': name,
            'n_depth_bins': len(sub),
            f'{var_label}_median_mean': sub[median_col].mean(),
            'total_uncert_lower_mean': sub['total_uncert_lower'].mean(),
            'total_uncert_upper_mean': sub['total_uncert_upper'].mean(),
            'combined_band_min_across_bins': (sub[median_col] - sub['total_uncert_lower']).min(),
            'combined_band_max_across_bins': (sub[median_col] + sub['total_uncert_upper']).max(),
        })
    return pd.DataFrame(rows)


combined_summary_df = combined_layer_summary(df_meso, MEDIAN_COL, TARGET_VAR)

# =============================================================================
# 1b. Same per-layer magnitude summary, but for ffrag (contrib_frag_tot_turnover)
#     - this is the piece tracker item 204 flagged as still unchecked, since
#     the Results paragraph quotes ffrag magnitudes alongside DbblUVP/frag_rate
#     but only frag_rate had been reconciled so far. UVP pipeline only (per
#     your instruction - bbp-spikes follows the same pattern).
# =============================================================================
contrib_df = None
contrib_summary_df = pd.DataFrame()
if os.path.exists(CONTRIB_BUDGET_CSV):
    contrib_df = pd.read_csv(CONTRIB_BUDGET_CSV)
    contrib_df['depth_layer'] = contrib_df['depth_binned'].apply(assign_layer)
    contrib_df_meso = contrib_df[contrib_df['depth_layer'].notna()].copy()
    contrib_summary_df = combined_layer_summary(contrib_df_meso, CONTRIB_MEDIAN_COL, CONTRIB_VAR)
else:
    print(f"[SKIP] {CONTRIB_BUDGET_CSV} not found - ffrag per-layer magnitude summary skipped.")

# =============================================================================
# 2. What "0 to 2.9 d-1" is actually measuring: the RAW, single-parameter ws
#    sensitivity (pre-quadrature), isolated at 600-800 m specifically (the
#    depth range named in the flagged sentence).
# =============================================================================
band_600_800 = df[(df['depth_binned'] > 600) & (df['depth_binned'] <= 800)]
raw_ws_rows = []
for label, col in [('delta_ws_lower', 'delta_ws_lower'), ('delta_ws_upper', 'delta_ws_upper')]:
    raw_ws_rows.append({
        'component': label,
        'min_at_600_800m': band_600_800[col].min() if not band_600_800.empty else np.nan,
        'max_at_600_800m': band_600_800[col].max() if not band_600_800.empty else np.nan,
    })
raw_ws_600_800_df = pd.DataFrame(raw_ws_rows)

combined_600_800 = df_meso[df_meso['depth_layer'] == 'mid_mesopelagic_400_800']
combined_600_800 = combined_600_800[
    (combined_600_800['depth_binned'] > 600) & (combined_600_800['depth_binned'] <= 800)
]

print("=" * 78)
print("RECONCILIATION FOR TRACKER ITEM #167 (Nathan Briggs)")
print("=" * 78)
print("\n1) Combined (quadrature) uncertainty band per depth layer - THIS is what")
print("   Fig. 3b plots and what the Results text should quote for the overall")
print("   uncertainty magnitude (DbblUVP / frag_rate):")
print(combined_summary_df.to_string(index=False))

if not contrib_summary_df.empty:
    print("\n1b) Same per-layer magnitude summary for ffrag (contrib_frag_tot_turnover)")
    print("   - the variable quoted alongside DbblUVP in the same paragraph, now")
    print("   checked for the first time (item 204):")
    print(contrib_summary_df.to_string(index=False))

print("\n2) Raw, single-parameter w_s sensitivity at 600-800 m specifically (the")
print("   depth range named in the flagged sentence) - this is the likely source")
print("   of the '0 to 2.9 d-1' figure. It is NOT the same quantity as (1) above:")
print(raw_ws_600_800_df.to_string(index=False))

if not combined_600_800.empty:
    print(f"\n   For direct comparison, the COMBINED total_uncert at 600-800 m is:")
    print(f"   lower = {combined_600_800['total_uncert_lower'].mean():.4f} d-1, "
          f"upper = {combined_600_800['total_uncert_upper'].mean():.4f} d-1")
    print(f"   (i.e. the number that should appear alongside/instead of '0 to 2.9 d-1'")
    print(f"   if the sentence is meant to describe the same overall uncertainty shown")
    print(f"   in Fig. 3b, rather than the ws-only pre-quadrature bound.)")

# =============================================================================
# 3. Variance-decomposition percentages, recomputed per depth bin and
#    summarized as a min-max range per layer - to check against the text's
#    quoted ranges (e.g. "62.8-70.7%" natural, "21.1-30.3%" ws, etc.)
# =============================================================================
var_terms = ['natural', 'ws', 'k', 'wbbl'] + (['Q'] if 'delta_Q_lower' in df.columns else [])  # Qbb term (revised budget)


def pct_variance_row(row, bound):
    total_var = sum(row[f'delta_{t}_{bound}'] ** 2 for t in var_terms)
    if total_var == 0:
        return {f'pct_var_{t}_{bound}': np.nan for t in var_terms}
    return {f'pct_var_{t}_{bound}': 100 * row[f'delta_{t}_{bound}'] ** 2 / total_var for t in var_terms}


pct_rows = []
for _, row in df_meso.iterrows():
    entry = {'depth_binned': row['depth_binned'], 'depth_layer': row['depth_layer']}
    entry.update(pct_variance_row(row, 'lower'))
    entry.update(pct_variance_row(row, 'upper'))
    pct_rows.append(entry)
pct_df = pd.DataFrame(pct_rows)

print("\n3) Recomputed variance-decomposition ranges across all 200-1000 m depth")
print("   bins (compare against the text's quoted 62.8-70.7% / 21.1-30.3% / <=7.7%")
print("   / <=2.7% figures - a mismatch here would indicate the text is still")
print("   quoting the OLD mean+t*SE budget (Compute_rate_uncertainties.py) rather")
print("   than this robust median+bootstrap-CI budget, which item 200 designated")
print("   as primary):")
for t in var_terms:
    lo_col, up_col = f'pct_var_{t}_lower', f'pct_var_{t}_upper'
    combined_vals = pd.concat([pct_df[lo_col], pct_df[up_col]]).dropna()
    if combined_vals.empty:
        continue
    print(f"   {t:8s}: {combined_vals.min():5.1f}% - {combined_vals.max():5.1f}%")

# =============================================================================
# 4. INTEGRATED (whole 200-1000 m water column) variance decomposition -
#    UVP pipeline only (per your instruction: bbp-spikes follows the same
#    pattern, no need to detail it separately here). This sums the squared
#    deltas across ALL mesopelagic depth bins FIRST, then takes each term's
#    share of that pooled total - matching the text's own "integrated
#    water-column uncertainty budget" / "general variance pool" language,
#    which is a single aggregated number per term, not a per-bin range (what
#    Section 3 above computed). Done for BOTH variables named in the text
#    (DbblUVP = frag_rate, ffrag = contrib_frag_tot_turnover), since the text
#    quotes a separate range for each ("62.8-70.7% ... for DbblUVP and
#    67.1-74.2% for ffrag").
# =============================================================================
def integrated_pct_variance(budget_df, layers=LAYERS):
    """
    Pools delta^2 across every depth bin in the 200-1000 m range (summed,
    not averaged - the text's 'general variance pool' framing), separately
    for the lower and upper bound, then returns each term's percentage share
    of that pooled total. Returns a dict: {term: (pct_lower, pct_upper)}.
    """
    d = budget_df.copy()
    d['depth_layer'] = d['depth_binned'].apply(assign_layer)
    d = d[d['depth_layer'].notna()]

    result = {}
    for bound in ['lower', 'upper']:
        pooled_sq = {t: (d[f'delta_{t}_{bound}'] ** 2).sum() for t in var_terms}
        total_sq = sum(pooled_sq.values())
        for t in var_terms:
            pct = 100 * pooled_sq[t] / total_sq if total_sq > 0 else np.nan
            result.setdefault(t, {})[bound] = pct
    return result


print("\n4) INTEGRATED (whole 200-1000 m water column) variance decomposition -")
print("   UVP pipeline only, pooling delta^2 across ALL mesopelagic depth bins")
print("   before taking each term's share (matches the text's 'integrated")
print("   water-column' / 'general variance pool' framing, unlike Section 3's")
print("   per-bin range):")

integrated_results = {}
if contrib_df is not None:
    integrated_results['ffrag (contrib_frag_tot_turnover)'] = integrated_pct_variance(contrib_df)
else:
    print(f"   [SKIP] {CONTRIB_BUDGET_CSV} not found - ffrag integrated decomposition skipped.")

integrated_results['DbblUVP (frag_rate)'] = integrated_pct_variance(df)

integrated_rows = []
for var_label, term_dict in integrated_results.items():
    for t in var_terms:
        bounds = term_dict.get(t, {})
        lo, hi = bounds.get('lower', np.nan), bounds.get('upper', np.nan)
        pct_lo, pct_hi = (min(lo, hi), max(lo, hi)) if pd.notna(lo) and pd.notna(hi) else (lo, hi)
        integrated_rows.append({
            'variable': var_label, 'term': t,
            'pct_variance_lower_bound': lo, 'pct_variance_upper_bound': hi,
            'pct_variance_range_min': pct_lo, 'pct_variance_range_max': pct_hi,
        })
        print(f"   {var_label:32s} | {t:8s}: {pct_lo:5.1f}% - {pct_hi:5.1f}%  "
              f"(lower-bound calc = {lo:5.1f}%, upper-bound calc = {hi:5.1f}%)")

integrated_df = pd.DataFrame(integrated_rows)
INTEGRATED_OUT_CSV = f'{DATA_ROOT}/Results/Uncertainty_Budget_Robust/Integrated_Variance_Decomposition_UVP.csv'
integrated_df.to_csv(INTEGRATED_OUT_CSV, index=False, float_format='%.2f')
print(f"\n   Saved integrated variance-decomposition table -> {INTEGRATED_OUT_CSV}")
print("   Compare each 'pct_variance_range_min - max' above directly against the")
print("   text's quoted 62.8-70.7% (natural, DbblUVP) / 67.1-74.2% (natural, ffrag) /")
print("   21.1-30.3% (ws, DbblUVP) / 18.9-25.2% (ws, ffrag) / <=7.7% (K) / <=2.7% (wbbl).")

# =============================================================================
# Save the narrative-ready summary table
# =============================================================================
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
combined_summary_df.to_csv(OUT_CSV, index=False, float_format='%.4f')
print(f"\nSaved narrative-reconciliation summary table (DbblUVP/frag_rate) -> {OUT_CSV}")

if not contrib_summary_df.empty:
    contrib_summary_df.to_csv(CONTRIB_OUT_CSV, index=False, float_format='%.4f')
    print(f"Saved narrative-reconciliation summary table (ffrag/contrib_frag_tot_turnover) -> {CONTRIB_OUT_CSV}")
print("\nSuggested text fix: replace 'the systematic sensitivity of the fragmentation")
print("rate ranged from 0 to 2.9 d-1' with the COMBINED total_uncert range for that")
print("depth layer printed in section (1)/(2) above (matching Fig. 3b's units and")
print("magnitude), OR keep the raw w_s-only figure but explicitly label it as a")
print("single-parameter, pre-quadrature sensitivity bound distinct from the combined")
print("uncertainty envelope shown in the figure.")