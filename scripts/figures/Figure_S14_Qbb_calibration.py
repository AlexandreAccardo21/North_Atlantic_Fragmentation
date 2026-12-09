# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Figure S14 (new; renumber as needed)
# Empirical calibration of the backscattering efficiency (Qbb = C_BBP) used to
# convert UVP6 size spectra into bbl_UVP, and robustness of the fragmentation
# rates. Reads the outputs of scripts/analysis/Compute_Qbb_calibration_sensitivity.py.
#   (a) Qeff = 0.024 x bbl_BBP / bbl_UVP by depth (17 plume windows)
#   (b) Qeff per plume event
#   (c) basin median D_bbl profile with Qbb = 0.024 vs plume-specific Qbb
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

UVP_COLOR = '#8B0000'      # dark red, as for bbl_UVP in Figure 4
REF_COLOR = '#555555'
BAND_COLOR = '#9e9e9e'     # neutral grey for the calibration CI band
LABELSIZE, TICKSIZE, SPINE_W = 15, 13, 2

summ = pd.read_csv(f'{QBB}/Qbb_calibration_summary.csv', index_col=0)['value']
bins = pd.read_csv(f'{QBB}/Qeff_per_bin_plume_windows.csv')
plume = pd.read_csv(f'{QBB}/Qeff_per_plume.csv')
prof = pd.read_csv(f'{QBB}/Qbb_scenario_profiles.csv')
q_ref, q_med = summ['Q_central_reference'], summ['Qeff_basin_median_of_plume_medians']
q_lo, q_hi = summ['Qeff_basin_CI95_low'], summ['Qeff_basin_CI95_high']

fig, axes = plt.subplots(1, 3, figsize=(17, 8.5), gridspec_kw={'width_ratios': [1, 1.25, 1]})


def ref_band(ax, vertical=True):
    f = ax.axvspan if vertical else ax.axhspan
    line = ax.axvline if vertical else ax.axhline
    f(q_lo, q_hi, color=BAND_COLOR, alpha=0.25, lw=0, label=f'Basin median $Q_{{eff}}$, 95% CI ({q_lo:.3f}–{q_hi:.3f})')
    line(q_ref, color=REF_COLOR, ls='--', lw=2, label=f'$C_{{BBP}}$ = {q_ref:.3f} (Briggs et al., 2013)')


# (a) depth profile
ax = axes[0]
g = bins.groupby('depth_binned')['Qeff']
z = g.median().index
ax.fill_betweenx(z, g.quantile(0.25), g.quantile(0.75), color=UVP_COLOR, alpha=0.25, lw=0, label='Interquartile range (bins)')
ax.plot(g.median(), z, color=UVP_COLOR, lw=2.5, marker='o', ms=7, label='Median')
ref_band(ax)
ax.set_ylim(900, 200)
ax.set_ylabel('Depth (m)', fontsize=LABELSIZE)
ax.set_xlabel('$Q_{eff}$ (–)', fontsize=LABELSIZE)

# (b) per plume
ax = axes[1]
p = plume.sort_values('Qeff_median').reset_index(drop=True)
lab = [f"{w} {pid.replace('plume_', 'p')}" for w, pid in zip(p['WMO'], p['plume_id'])]
ref_band(ax)
ax.plot(p['Qeff_median'], np.arange(len(p)), 'o', color=UVP_COLOR, ms=9)
ax.set_yticks(np.arange(len(p)))
ax.set_yticklabels(lab, fontsize=11)
ax.set_xlabel('Plume median $Q_{eff}$ (–)', fontsize=LABELSIZE)

# (c) D profile robustness
ax = axes[2]
d = prof[prof['variable'] == 'frag_rate']
for scen, ls, lbl in [('baseline_Q0.024', '-', '$C_{BBP}$ = 0.024'), ('plume_specific_Q', '--', 'Plume-specific $Q_{eff}$')]:
    s = d[d['scenario'] == scen].sort_values('depth_binned')
    ax.plot(s['median'], s['depth_binned'], ls, color=UVP_COLOR if ls == '-' else 'black', lw=2.5, marker='o', ms=6, label=lbl)
lo = d[d['scenario'].str.startswith('uniform_Q_CI_low')].sort_values('depth_binned')
hi = d[d['scenario'].str.startswith('uniform_Q_CI_high')].sort_values('depth_binned')
ax.fill_betweenx(lo['depth_binned'], lo['median'].values, hi['median'].values, color=UVP_COLOR, alpha=0.2, lw=0,
                 label='Uniform $Q_{eff}$ over 95% CI')
ax.axvline(0, color=REF_COLOR, lw=1)
ax.set_ylim(900, 200)
ax.set_xlabel('$D_{bbl_{UVP}}$ (d$^{-1}$)', fontsize=LABELSIZE)
ax.set_ylabel('Depth (m)', fontsize=LABELSIZE)

for i, ax in enumerate(axes):
    ax.tick_params(labelsize=TICKSIZE, width=SPINE_W, length=6)
    for sp in ax.spines.values():
        sp.set_linewidth(SPINE_W)
    ax.grid(alpha=0.3)
    ax.text(0.02, 1.02, 'abc'[i], transform=ax.transAxes, fontsize=20, fontweight='bold', va='bottom')
    if i == 0:
        ax.legend(fontsize=10, loc='upper center', bbox_to_anchor=(0.5, -0.11), frameon=False)
    else:
        ax.legend(fontsize=10.5, loc={1: 'lower right', 2: 'lower right'}[i], frameon=True, framealpha=0.95)
axes[1].tick_params(axis='y', labelsize=11)

plt.tight_layout()
save_path = f'{FIG_SUPP}/Figure_S14.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f'Saved: {save_path}')
