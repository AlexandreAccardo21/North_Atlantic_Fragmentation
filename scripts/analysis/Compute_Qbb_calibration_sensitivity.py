# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Compute_Qbb_calibration_sensitivity.py
#
# Empirical calibration of the backscattering efficiency (Qbb, called C_BBP in
# the manuscript, central value 0.024 from Briggs et al., 2013) used to convert
# UVP6 size spectra into large-particle backscattering (bbl_UVP), and the
# sensitivity of the fragmentation metrics to it.
#
# Principle. For a population of particles, the mean backscattering-spike
# signal equals Qbb x the total cross-sectional area concentration (the sensor
# sampling volume cancels out of averages). Because bbl_UVP = 0.024 x area
# while bbl_BBP (spike signal) does not depend on Qbb,
#     Qbb_eff = 0.024 x bbl_BBP / bbl_UVP
# gives an effective efficiency for the particles actually sampled.
#
# 0.024 is KEPT as the central value of the analysis (so that the comparison
# of the UVP6- and spike-based estimates remains an independent test); the
# calibration is used to (i) check that 0.024 is consistent with the data,
# (ii) bound the Qbb uncertainty term (delta_Q) added to the robust budget in
# Compute_rate_uncertainty_robust.py, and (iii) test the robustness of the
# results to plume-specific efficiencies.
#
# Inputs  (data/):
#   frag_analysis/WMO_*_plume_*_big_part_df.csv / _big_part_BBP_df.csv / _small_part_df.csv
#   frag_analysis/Results/North_Atlantic_frag_results.csv
#   proxy_comparison/paired_bbl_uvp_bbp_25m_bins_195_875dbar.csv
#   predictors/zooplankton/zooplankton_df_for_pca_new.csv
# Outputs (data/frag_analysis/Qbb_calibration/):
#   Qeff_per_bin_plume_windows.csv, Qeff_per_plume.csv,
#   Qbb_calibration_summary.csv, Qbb_scenario_profiles.csv,
#   per_plume_frag_rate_plume_specific_Q.csv, Rhizaria_correlation_plume_specific_Q.csv
# =============================================================================
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

import Frag_functions as frag_func

Q_REF = BBP_CONSTANT_CENTRAL          # 0.024
CENTRAL_WS, CENTRAL_K = 5, 2
DEPTH_MIN_MESO, DEPTH_MAX_MESO = 225, 875
N_BOOT, N_PERMS = 10000, 9999
RNG = np.random.default_rng(12345)
OUT_DIR = QBB
os.makedirs(OUT_DIR, exist_ok=True)


def boot_median_ci(values, n_boot=N_BOOT, rng=RNG):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    med = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    return np.median(v), *np.percentile(med, [2.5, 97.5])


def perm_spearman(x, y, n_perms=N_PERMS, seed=42):
    """Spearman rho with a two-tailed permutation p-value (same design as Figure_6_S13)."""
    ok = np.isfinite(x) & np.isfinite(y)
    xr, yr = rankdata(np.asarray(x)[ok]), rankdata(np.asarray(y)[ok])
    rho = spearmanr(xr, yr)[0]
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(xr[rng.permutation(len(xr))], yr)[0, 1] for _ in range(n_perms)])
    p = (np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perms + 1)
    return rho, p, int(ok.sum())


def basin_profile(df, var, ws=CENTRAL_WS, k=CENTRAL_K):
    """Median across plumes of per-plume medians (same aggregation as the robust budget)."""
    s = df[(df['w_s_m_d'] == ws) & (df['K'] == k)].dropna(subset=[var])
    pm = s.groupby(['WMO', 'plume_id', 'depth_binned'])[var].median()
    return pm.groupby('depth_binned').median()


# =============================================================================
# 1. Calibration within the plume windows (both proxies, same bins, same smoothing)
# =============================================================================
rows = []
for f in sorted(glob.glob(f'{FRAG}/WMO_*_big_part_df.csv')):
    stem = f.replace('_big_part_df.csv', '')
    u = pd.read_csv(f)
    b = pd.read_csv(f'{stem}_big_part_BBP_df.csv')
    m = u.merge(b[['depth_binned', 'temporal_bin', 'mean_bbl_martin_curve']], on=['depth_binned', 'temporal_bin'])
    m = m.rename(columns={'mean_total_bbp_est_UVP_martin_curve': 'bbl_UVP', 'mean_bbl_martin_curve': 'bbl_BBP'})
    rows.append(m[['WMO', 'plume_id', 'depth_binned', 'temporal_bin', 'bbl_UVP', 'bbl_BBP']])
bins = pd.concat(rows, ignore_index=True)
bins = bins[bins['depth_binned'].between(DEPTH_MIN_MESO, DEPTH_MAX_MESO)]
bins = bins[(bins['bbl_UVP'] > 0) & (bins['bbl_BBP'] > 0)].copy()
bins['Qeff'] = Q_REF * bins['bbl_BBP'] / bins['bbl_UVP']
bins.to_csv(f'{OUT_DIR}/Qeff_per_bin_plume_windows.csv', index=False)

per_plume = bins.groupby(['WMO', 'plume_id']).apply(lambda g: pd.Series({
    'Qeff_median': g['Qeff'].median(),
    'Qeff_ratio_of_means': Q_REF * g['bbl_BBP'].mean() / g['bbl_UVP'].mean(),
    'n_bins': len(g)}), include_groups=False).reset_index()
per_plume.to_csv(f'{OUT_DIR}/Qeff_per_plume.csv', index=False)

q_med, q_lo, q_hi = boot_median_ci(per_plume['Qeff_median'])
layers = {'200-400 m': (200, 400), '400-600 m': (400, 600), '600-800 m': (600, 800), '800-1000 m': (800, 1000)}
layer_med = {k: bins[bins['depth_binned'].between(a, b, inclusive='left')]['Qeff'].median() for k, (a, b) in layers.items()}

# =============================================================================
# 2. Calibration over the full float time series (paired 25-dbar bins)
# =============================================================================
pairs = pd.read_csv(f'{PROXY}/paired_bbl_uvp_bbp_25m_bins_195_875dbar.csv')
pairs['Qeff'] = Q_REF * pairs['bbp_bbl'] / pairs['uvp_bbp']
pairs = pairs[np.isfinite(pairs['Qeff'])]

# =============================================================================
# 3. Sensitivity of the fragmentation metrics (exact rescaling, see Frag_functions)
# =============================================================================
res = pd.read_csv(f'{FRAG}/Results/North_Atlantic_frag_results.csv')
res = frag_func.attach_bbl_bbs_ratio(res, FRAG)
res = res.merge(per_plume[['WMO', 'plume_id', 'Qeff_median']], on=['WMO', 'plume_id'], how='left')

scenarios = {
    'baseline_Q0.024': 1.0,
    'plume_specific_Q': res['Qeff_median'] / Q_REF,
    f'uniform_Q_CI_low_{q_lo:.4f}': q_lo / Q_REF,
    f'uniform_Q_CI_high_{q_hi:.4f}': q_hi / Q_REF,
    'uniform_x0.5_0.012': 0.5, 'uniform_x2_0.048': 2.0,
    'uniform_x1/3_0.008': 1 / 3, 'uniform_x3_0.072': 3.0,
}
prof_rows = []
scen_tables = {}
for name, r in scenarios.items():
    d = frag_func.rescale_rates_for_qbb(res, r)
    scen_tables[name] = d
    for var in ['frag_rate', 'contrib_frag_tot_turnover']:
        p = basin_profile(d, var)
        prof_rows.append(pd.DataFrame({'scenario': name, 'variable': var, 'depth_binned': p.index, 'median': p.values}))
profiles = pd.concat(prof_rows, ignore_index=True)
profiles.to_csv(f'{OUT_DIR}/Qbb_scenario_profiles.csv', index=False)


def layer_summary(var, name, a, b):
    s = profiles[(profiles.variable == var) & (profiles.scenario == name) & profiles.depth_binned.between(a, b)]
    return s['median'].median()


# per-plume means at the central parameterization (the quantity used in the driver analysis)
def plume_means(d):
    s = d[(d['w_s_m_d'] == CENTRAL_WS) & (d['K'] == CENTRAL_K)]
    return s.groupby(['WMO', 'plume_id']).agg(frag_rate_mean=('frag_rate', 'mean'),
                                              contrib_frag_tot_turnover_mean=('contrib_frag_tot_turnover', 'mean'))


base_pm, plq_pm = plume_means(scen_tables['baseline_Q0.024']), plume_means(scen_tables['plume_specific_Q'])
pm = base_pm.join(plq_pm, rsuffix='_plume_specific_Q').join(per_plume.set_index(['WMO', 'plume_id'])['Qeff_median'])
pm['frag_rate_change_pct'] = 100 * (pm['frag_rate_mean_plume_specific_Q'] - pm['frag_rate_mean']) / pm['frag_rate_mean'].abs()
pm.reset_index().to_csv(f'{OUT_DIR}/per_plume_frag_rate_plume_specific_Q.csv', index=False)
rank_stability = spearmanr(pm['frag_rate_mean'], pm['frag_rate_mean_plume_specific_Q'])[0]
rho_q_vs_d = spearmanr(pm['Qeff_median'], pm['frag_rate_mean'])[0]

# Rhizaria correlation (Fig. 6 predictors) with plume-specific efficiencies
zoo = pd.read_csv(f'{PRED}/zooplankton/zooplankton_df_for_pca_new.csv')
zoo['plume_id'] = zoo['plume_id'].str.replace(r'^WMO_.*_plume_', 'plume_', regex=True)  # as in Figure_6_S13_drivers.py
zz = pm.reset_index().merge(zoo, on=['WMO', 'plume_id'], how='left')
rh_rows = []
for col in ['rhizaria_total_mean_nb_m3_meso', 'rhizaria_total_mean_nb_m3_surf']:
    for lab, dcol in [('Qbb = 0.024 (central)', 'frag_rate_mean'), ('plume-specific Qbb', 'frag_rate_mean_plume_specific_Q')]:
        rho, p, n = perm_spearman(zz[dcol].values, zz[col].values)
        rh_rows.append({'predictor': col, 'efficiency': lab, 'spearman_rho': rho, 'p_perm': p, 'n': n})
rh = pd.DataFrame(rh_rows)
rh.to_csv(f'{OUT_DIR}/Rhizaria_correlation_plume_specific_Q.csv', index=False)

# =============================================================================
# 4. Summary table (values quoted in the manuscript / SI)
# =============================================================================
summary = {
    'Q_central_reference': Q_REF,
    'Qeff_basin_median_of_plume_medians': q_med, 'Qeff_basin_CI95_low': q_lo, 'Qeff_basin_CI95_high': q_hi,
    'Qeff_interplume_min': per_plume['Qeff_median'].min(), 'Qeff_interplume_max': per_plume['Qeff_median'].max(),
    'Qeff_interplume_P10': per_plume['Qeff_median'].quantile(0.1), 'Qeff_interplume_P90': per_plume['Qeff_median'].quantile(0.9),
    'n_plumes': len(per_plume), 'n_bins_plume_windows': len(bins),
    **{f'Qeff_median_{k}': v for k, v in layer_med.items()},
    'Qeff_median_full_timeseries_195_875dbar': pairs['Qeff'].median(), 'n_paired_bins_full_timeseries': len(pairs),
    'rank_stability_spearman_plume_D_baseline_vs_plumeQ': rank_stability,
    'spearman_Qeff_vs_plume_D': rho_q_vs_d,
}
for var, lab in [('frag_rate', 'D'), ('contrib_frag_tot_turnover', 'ffrag')]:
    for zlab, (a, b) in {'200_400m': (225, 375), '400_800m': (425, 775)}.items():
        for name in scenarios:
            summary[f'{lab}_{zlab}_{name}'] = layer_summary(var, name, a, b)
pd.Series(summary).to_frame('value').to_csv(f'{OUT_DIR}/Qbb_calibration_summary.csv')

print('=' * 70)
print('Backscattering-efficiency calibration')
print('=' * 70)
print(f'  Basin Qeff (median of {len(per_plume)} plume medians): {q_med:.4f} (95% CI {q_lo:.4f}-{q_hi:.4f})')
print(f'  Inter-plume range: {per_plume.Qeff_median.min():.4f}-{per_plume.Qeff_median.max():.4f}')
print('  By layer: ' + ', '.join(f'{k}: {v:.4f}' for k, v in layer_med.items()))
print(f'  Full time series (paired 25-dbar bins, n={len(pairs)}): {pairs.Qeff.median():.4f}')
print(f'  Plume-ranking stability (baseline vs plume-specific Q): rho = {rank_stability:.3f}; '
      f'rho(Qeff, D) = {rho_q_vs_d:.3f}')
for var, lab in [('frag_rate', 'D'), ('contrib_frag_tot_turnover', 'f_frag')]:
    for zlab, (a, b) in {'200-400 m': (225, 375), '400-800 m': (425, 775)}.items():
        print(f'  {lab} {zlab}: baseline {layer_summary(var, "baseline_Q0.024", a, b):.4f} | '
              f'plume-specific {layer_summary(var, "plume_specific_Q", a, b):.4f}')
print(rh.round(4).to_string(index=False))
print(f'\nOutputs written to {OUT_DIR}')
