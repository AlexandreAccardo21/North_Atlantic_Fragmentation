# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
_sys.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis'))
# -------------------------------------------------------------------------------------------
# =============================================================================
# make_processed_extracts_from_raw.py
#
# Builds the small processed tables distributed in data/ from the large raw
# files that are NOT distributed with the repository (see data/raw/README.md).
# Run only if you want to regenerate them from the raw float data.
#
# Expected raw inputs (data/raw/):
#   float_data.csv                         BGC-Argo core/BGC profiles (338 MB)
#   uvp6_float_contextual_chl_data.csv     Chl-a profiles + integrated Chl (513 MB)
#   BBP_data/test_BBP_data_WMO_*.csv       BBP profiles with spike decomposition (315 MB)
# plus data/float_profiles/uvp_data/uvp_data_WMO_*_clean.csv (distributed).
#
# Outputs:
#   data/float_profiles/float_positions.csv              one row per profile (WMO, date, lon, lat)
#   data/float_profiles/chl_integrated_per_profile.csv   integrated Chl-a per profile (Figs S10-S12)
#   data/float_profiles/bbp_example_WMO_4903739_2023-07-01.csv   example profile (Fig. S2)
#   data/proxy_comparison/paired_bbl_uvp_bbp_25m_bins_195_875dbar.csv   (Figs 1, S3; SI Section 1.1)
#   data/proxy_comparison/paired_bbl_uvp_bbp_25m_bins_195_1000dbar.csv
#
# The paired-bin logic reproduces exactly the loading/binning/merging blocks of
# Figure_1_proxy_comparison.py, Figure_S3.py and bbl_vs_bbp_uvp_v2_NEW.py (which
# now read these tables). Note: the 1000-m seafloor filter written in
# bbl_vs_bbp_uvp_v2_NEW.py was never applied in practice, because
# compute_bbp_from_uvp() drops the distance_from_bottom column before the
# filter is reached; the tables therefore contain no seafloor filter either.
# =============================================================================
import glob
import os
import numpy as np
import pandas as pd
import Frag_functions as ff

os.makedirs(FLOAT, exist_ok=True)
os.makedirs(PROXY, exist_ok=True)

# 1) float positions (one row per profile)
cols = ['N_PROF', 'PLATFORM_NUMBER', 'JULD', 'LONGITUDE', 'LATITUDE']
pos = pd.concat(c.drop_duplicates() for c in pd.read_csv(f'{RAW}/float_data.csv', usecols=cols, chunksize=500000)).drop_duplicates()
pos.to_csv(f'{FLOAT}/float_positions.csv', index=False)
print('float positions', pos.shape)

# 2) integrated Chl-a per profile
cols = ['lon', 'lat', 'date', 'prof_number', 'float_wmo', 'MLD', 'chl_cline', 'int_chl']
chl = pd.concat(c.drop_duplicates() for c in pd.read_csv(f'{RAW}/uvp6_float_contextual_chl_data.csv', usecols=cols, chunksize=500000)).drop_duplicates()
chl.to_csv(f'{FLOAT}/chl_integrated_per_profile.csv', index=False)
print('integrated Chl', chl.shape)

# 3) example BBP profile (Fig. S2)
b = pd.read_csv(f'{RAW}/BBP_data/test_BBP_data_WMO_4903739.csv')
b[b['date'] == '2023-07-01'].to_csv(f'{FLOAT}/bbp_example_WMO_4903739_2023-07-01.csv', index=False)

# 4) paired 25-dbar bins
BIN = 25
u = pd.concat([pd.read_csv(f) for f in glob.glob(f'{FLOAT}/uvp_data/*_clean.csv')], ignore_index=True)
u = u.rename(columns={"Pressure [dbar]": "Pressure_dbar"})
_, AREA = ff.compute_midpoint_and_area()
u['total_bbp_est_UVP'] = ff.compute_bbp_from_uvp(u, AREA, BBP_CONSTANT_CENTRAL)['total_bbp_est_UVP'].values
u['date'] = pd.to_datetime(u['date']).dt.strftime('%Y-%m-%d')
bb = pd.concat([pd.read_csv(f, usecols=['Profile', 'WMO', 'date', 'Pressure [dbar]', 'bbl'])
                for f in glob.glob(f'{RAW}/BBP_data/test_BBP_data_WMO_*.csv')], ignore_index=True)
bb = bb.rename(columns={"Pressure [dbar]": "Pressure_dbar"}).dropna(subset=['bbl'])


def make(depth_min, depth_max):
    edges = np.arange(depth_min, depth_max + BIN, BIN)
    labs = edges[:-1] + BIN / 2
    uf = u[u.Pressure_dbar.between(depth_min, depth_max)].copy()
    bf = bb[bb.Pressure_dbar.between(depth_min, depth_max)].copy()
    for d in (uf, bf):
        d['depth_bin'] = pd.cut(d.Pressure_dbar, bins=edges, labels=labs, right=False, include_lowest=True).astype(float)
    keys = ['WMO', 'date', 'depth_bin']
    ub = uf.groupby(keys, as_index=False).agg(uvp_bbp=('total_bbp_est_UVP', 'mean'), n_uvp=('total_bbp_est_UVP', 'size'))
    bn = bf.groupby(keys, as_index=False).agg(bbp_bbl=('bbl', 'mean'), n_bbp=('bbl', 'size'))
    m = pd.merge(ub, bn, on=keys, how='inner').dropna(subset=['uvp_bbp', 'bbp_bbl'])
    m = m[(m.uvp_bbp > 0) & (m.bbp_bbl > 0)]
    m.to_csv(f'{PROXY}/paired_bbl_uvp_bbp_25m_bins_{depth_min}_{depth_max}dbar.csv', index=False)
    print(depth_min, depth_max, 'paired bins:', len(m))


make(195, 875)
make(195, 1000)
