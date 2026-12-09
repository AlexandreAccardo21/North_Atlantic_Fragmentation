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
# Diagnostic_distance_from_bottom.py
#
# Standalone diagnostic - does NOT touch or depend on the fragmentation-rate
# pipeline itself. It reuses the exact same plume list and file paths as
# Initialization_rates.py (see GOOD_PLUMES_FOLDER / PLUME_DF_FOLDER / the
# per-plume CSV load at that script's line 168/179:
#   full_path = os.path.join(PLUME_DF_FOLDER, f"{plume_id}.csv")
#   plume_df  = pd.read_csv(full_path)
# ) so that "for each plume processed here" means exactly the same set of
# plumes Initialization_rates.py would process.
#
# NOTE (per Alex): distance_from_bottom is computed per ROW of the plume
# dataframe, so it genuinely varies within a profile (deeper measurements
# are naturally closer to the seafloor). The diagnostic therefore reports,
# for each profile, ONLY the value at its DEEPEST measurement (max
# Pressure_dbar) - the single most meaningful "how close to the bottom did
# this cast get" number - rather than a min/max/mean across the whole
# profile, which would just describe the profile's own depth range.
#
# Outputs:
#   - a per-PROFILE table (one row per WMO/plume_id/date): deepest
#     Pressure_dbar reached and the distance_from_bottom at that depth
#   - a per-PLUME summary (min/mean/max/std/n) of that deepest-measurement
#     distance_from_bottom, across all profiles making up the plume
#
# Nothing is filtered, dropped, or "corrected" here - this is read-only
# inspection to let you decide what (if anything) needs fixing.
# =============================================================================

import os
import pandas as pd

import Frag_functions as frag_func

# =============================================================================
# 0.  Configuration - identical to Initialization_rates.py
# =============================================================================
PROJECT_ROOT = ROOT  # repository root (see config.py)
GOOD_PLUMES_FOLDER = f'{GOOD_PLUMES_LIST}'
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'

OUT_DIR = f'{FRAG}/Diagnostics'
os.makedirs(OUT_DIR, exist_ok=True)

COL = 'distance_from_bottom'
DEPTH_COL = 'Pressure_dbar'

# =============================================================================
# 1.  Build plume ID list (same call as Initialization_rates.py)
# =============================================================================
good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)
print(f"Total plumes to check: {len(good_plumes)}")

# =============================================================================
# 2.  Loop over plumes, load each per-plume CSV, and keep only the deepest
#     row of each profile (max Pressure_dbar within each WMO/plume_id/date)
# =============================================================================
deepest_records = []
missing_col_plumes = []
missing_depth_plumes = []
missing_file_plumes = []

for plume_id in good_plumes:
    file_name = f"{plume_id}.csv"
    full_path = os.path.join(PLUME_DF_FOLDER, file_name)

    if not os.path.exists(full_path):
        print(f"  [WARNING] File not found, skipping: {full_path}")
        missing_file_plumes.append(plume_id)
        continue

    plume_df = pd.read_csv(full_path)

    if COL not in plume_df.columns:
        print(f"  [WARNING] '{COL}' column not found in {file_name} - "
              f"available columns: {list(plume_df.columns)}")
        missing_col_plumes.append(plume_id)
        continue

    if DEPTH_COL not in plume_df.columns:
        print(f"  [WARNING] '{DEPTH_COL}' column not found in {file_name} - "
              f"can't determine the deepest measurement, skipping.")
        missing_depth_plumes.append(plume_id)
        continue

    sub = plume_df[['WMO', 'date', DEPTH_COL, COL]].copy()
    sub['plume_id'] = plume_id

    # Keep only the deepest row (max Pressure_dbar) for each profile (date)
    deepest_idx = sub.groupby('date')[DEPTH_COL].idxmax()
    deepest_records.append(sub.loc[deepest_idx])

if not deepest_records:
    raise SystemExit(
        f"No plume CSVs yielded a usable '{COL}'/'{DEPTH_COL}' pair - "
        f"nothing to summarize."
    )

# =============================================================================
# 3.  Per-PROFILE table: deepest measurement of each profile
# =============================================================================
profile_summary = pd.concat(deepest_records, ignore_index=True)
profile_summary = profile_summary.rename(columns={
    DEPTH_COL: 'deepest_pressure_dbar',
    COL: 'distance_from_bottom_at_deepest',
})
profile_summary = profile_summary[
    ['plume_id', 'WMO', 'date', 'deepest_pressure_dbar', 'distance_from_bottom_at_deepest']
].sort_values(['plume_id', 'date']).reset_index(drop=True)

# =============================================================================
# 4.  Per-PLUME summary across its profiles' deepest-measurement values
# =============================================================================
plume_summary = profile_summary.groupby('plume_id', as_index=False).agg(
    n_profiles=('date', 'nunique'),
    dist_min=('distance_from_bottom_at_deepest', 'min'),
    dist_max=('distance_from_bottom_at_deepest', 'max'),
    dist_mean=('distance_from_bottom_at_deepest', 'mean'),
    dist_std=('distance_from_bottom_at_deepest', 'std'),
)

# =============================================================================
# 5.  Save + print
# =============================================================================
profile_path = f'{OUT_DIR}/distance_from_bottom_deepest_per_profile.csv'
plume_path = f'{OUT_DIR}/distance_from_bottom_deepest_per_plume.csv'

profile_summary.to_csv(profile_path, index=False)
plume_summary.to_csv(plume_path, index=False)

print(f"\nSaved per-profile (deepest measurement) table: {profile_path}  "
      f"({len(profile_summary)} profiles)")
print(f"Saved per-plume summary:                       {plume_path}  "
      f"({len(plume_summary)} plumes)")

if missing_col_plumes:
    print(f"\n[NOTE] {len(missing_col_plumes)} plume(s) had no "
          f"'{COL}' column at all: {missing_col_plumes}")
if missing_depth_plumes:
    print(f"[NOTE] {len(missing_depth_plumes)} plume(s) had no "
          f"'{DEPTH_COL}' column: {missing_depth_plumes}")
if missing_file_plumes:
    print(f"[NOTE] {len(missing_file_plumes)} plume(s) had no CSV file on disk: "
          f"{missing_file_plumes}")

print("\n--- Per-plume summary (distance_from_bottom at each profile's deepest measurement) ---")
print(plume_summary.to_string(index=False))