"""
Central path configuration for the North Atlantic fragmentation repository.

Every analysis and figure script finds this file by walking up from its own
location and does ``from config import *``. All paths are relative to the
repository root, so the repository can be cloned anywhere.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- data (distributed with the repository) --------------------------------
DATA = os.path.join(ROOT, 'data')
PLUME_EVENTS = os.path.join(DATA, 'plume_events')      # per-plume UVP6 data, peak timings, bulk sinking speeds
GOOD_PLUMES_LIST = os.path.join(PLUME_EVENTS, 'Plumes_to_keep')   # read as Plumes_to_keep.txt (list of retained plumes)
FRAG = os.path.join(DATA, 'frag_analysis')             # per-plume particle pools + fragmentation results
FLOAT = os.path.join(DATA, 'float_profiles')           # float positions, UVP6 per-float files, Chl, BBP example
PROXY = os.path.join(DATA, 'proxy_comparison')         # paired bbl_UVP / bbl_BBP 25-m bins (Figs 1, S3; SI 1.1)
PRED = os.path.join(DATA, 'predictors')                # Rhizaria, particles, bloom metrics, mesoscale context
QBB = os.path.join(FRAG, 'Qbb_calibration')            # backscattering-efficiency calibration & sensitivity

# ---- raw data (NOT distributed: large; see data/raw/README.md) ------------
RAW = os.path.join(DATA, 'raw')

# ---- outputs ---------------------------------------------------------------
FIG_MAIN = os.path.join(ROOT, 'figures', 'main')
FIG_SUPP = os.path.join(ROOT, 'figures', 'supplementary')
OUT = os.path.join(ROOT, 'outputs')                    # diagnostic plots / tables (not tracked by git)
TABLES = os.path.join(OUT, 'tables')

for _d in (FIG_MAIN, FIG_SUPP, OUT, TABLES, QBB):
    os.makedirs(_d, exist_ok=True)

# ---- constants ---------------------------------------------------------------
BBP_CONSTANT_CENTRAL = 0.024   # backscattering efficiency (Briggs et al., 2013) used for bbl_UVP
