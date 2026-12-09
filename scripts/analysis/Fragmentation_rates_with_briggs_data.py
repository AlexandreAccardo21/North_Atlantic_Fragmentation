# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Briggs_2020_North_Atlantic_frag_rates.py
#
# Recompute Briggs et al. (2020) specific fragmentation (Dbbl) and
# consumption (mbbl) rates from their own published bin-averaged optical
# dataset, restricted to North Atlantic floats, using the same mass-balance
# formula and central parameterization (w_bbs = 5 m/d, K = 2) as this
# thesis's own Fragmentation_rates.py pipeline.
#
# Data source: Briggs_et_al_2020_dataframe.csv (float_WMO, depth, temporal
# bin 1-5 centered on plume peak, bb/F bin times, bbl/bbl_smoothed/dbbl_dz,
# bbs and dbbs/dt at ws in {0,5,10}, etc.)
#
# Plume detection:
# The file has no explicit plume_id. Some floats contain more than one
# distinct sinking event (e.g. 110 rows = two full temporal-bin (1-5) x
# depth cycles instead of 55 for one). Each event is a contiguous run of
# rows starting at "temporal bin number" == 1 (all depths) and ending at
# temporal bin 5 (all depths). Plume boundaries are therefore detected as
# the first row of each new temporal-bin-1 block per float.
#
# Method note on dbbl/dt:
# Briggs' file provides dbbl_dz (a depth derivative used for their Martin-
# curve smoothing) but not dbbl_dt directly. Each depth bin also carries
# 5 temporal bins (1-5) with real timestamps ("bb bin time") as the pulse
# passes that depth, analogous to this thesis's own per-depth peak-centered
# time axis. dbbl/dt is computed as the time derivative of bbl_smoothed
# across those temporal bins at fixed (float, plume, depth) (central finite
# differences). dbbs/dt is used as-is from Briggs' own pre-computed columns
# (ws = 5 m/d, matching both this thesis's and Briggs' central
# parameterization).
# =============================================================================
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------
# 0. Configuration
# -----------------------------------------------------------------------
DATA_PATH = f"{FRAG}/Briggs_et_al_2020_dataframe.csv"
K = 2                     # central lability ratio, mbbl = K * mbbs
W_BBS = 5                 # central small-particle sinking speed [m/d]

# North Atlantic bounding box used throughout this thesis
LAT_MIN = 43.0
LON_MIN = -58.0
LON_MAX = 22.0

# Mesopelagic depth ceiling, matching this thesis's own pipeline
# ("Select only depth above 900m to focus on the mesopelagic zone")
DEPTH_MAX_MESO = 900

# -----------------------------------------------------------------------
# 1. Load data
# -----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, sep=";", decimal=".")
df.columns = [c.strip() for c in df.columns]

rename = {
    "depth (m)": "depth",
    "temporal bin number": "temporal_bin",
    "Latitude (degrees N)": "lat",
    "Longitude (degrees East)": "lon",
    "bbl (m^-1)": "bbl",
    "bbl_smoothed (m^-1)": "bbl_smoothed",
    "bbs (m^-1)": "bbs",
    "dbbs/dt (ws=0) (m^-1 d^-1)": "dbbs_dt_w0",
    "dbbs/dt (ws=5 m d^-1) (m^-1 d^-1)": "dbbs_dt_w5",
    "dbbs/dt (ws=10 m d^-1) (m^-1 d^-1)": "dbbs_dt_w10",
}
df = df.rename(columns=rename)

df["bb bin time"] = pd.to_datetime(df["bb bin time"], format="%Y-%b-%d", errors="coerce")

for col in ["lat", "lon", "bbl", "bbl_smoothed", "bbs",
            "dbbs_dt_w0", "dbbs_dt_w5", "dbbs_dt_w10", "depth", "temporal_bin"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(f"Loaded {len(df):,} rows, {df['float_WMO'].nunique()} floats.")

# -----------------------------------------------------------------------
# 2. Restrict to North Atlantic floats
# -----------------------------------------------------------------------
na_mask = (df["lat"] > LAT_MIN) & (df["lon"] >= LON_MIN) & (df["lon"] <= LON_MAX)
df_na = df.loc[na_mask].copy()
print(f"North Atlantic subset (lat > {LAT_MIN}N, {LON_MIN} to {LON_MAX} E): "
      f"{len(df_na):,} rows, {df_na['float_WMO'].nunique()} floats.")

# -----------------------------------------------------------------------
# 3. Detect individual plume events per float
# -----------------------------------------------------------------------
df_na = df_na.sort_index()  # preserve original (chronological, depth-cycled) row order
is_block_start = (df_na["temporal_bin"] == 1) & (
    df_na.groupby("float_WMO")["temporal_bin"].shift(1) != 1
)
df_na["plume_num"] = is_block_start.groupby(df_na["float_WMO"]).cumsum()
df_na["plume_event"] = "WMO_" + df_na["float_WMO"].astype(str) + "_plume_" + df_na["plume_num"].astype(str)

n_plumes = df_na["plume_event"].nunique()
print(f"Detected {n_plumes} distinct plume events across "
      f"{df_na['float_WMO'].nunique()} North Atlantic floats.")

# -----------------------------------------------------------------------
# 4. Compute dbbl/dt as the time derivative of bbl_smoothed across
#    temporal bins at fixed (plume_event, depth)
# -----------------------------------------------------------------------
def add_dbbl_dt(group):
    group = group.sort_values("bb bin time")
    t_days = (group["bb bin time"] - group["bb bin time"].iloc[0]).dt.total_seconds() / 86400
    if group["bb bin time"].notna().sum() < 2 or t_days.nunique() < 2:
        group["dbbl_dt"] = np.nan
    else:
        group["dbbl_dt"] = np.gradient(group["bbl_smoothed"].values, t_days.values)
    return group

df_na = (
    df_na.groupby(["plume_event", "depth"], group_keys=False)
    .apply(add_dbbl_dt, include_groups=False)
    .join(df_na[["plume_event", "depth"]])
) if False else df_na  # placeholder, replaced below for pandas-version robustness

# pandas-version-robust variant (avoids include_groups arg differences)
tmp = []
for (pe, dep), g in df_na.groupby(["plume_event", "depth"]):
    g = g.sort_values("bb bin time").copy()
    t_days = (g["bb bin time"] - g["bb bin time"].iloc[0]).dt.total_seconds() / 86400
    if g["bb bin time"].notna().sum() < 2 or t_days.nunique() < 2:
        g["dbbl_dt"] = np.nan
    else:
        g["dbbl_dt"] = np.gradient(g["bbl_smoothed"].values, t_days.values)
    tmp.append(g)
df_na = pd.concat(tmp, ignore_index=True)

# -----------------------------------------------------------------------
# 5. Compute Dbbl, mbbl, contribution -- identical formula to this
#    thesis's own Fragmentation_rates.py
# -----------------------------------------------------------------------
bbl = df_na["bbl_smoothed"]
bbs = df_na["bbs"]
dbbl_dt = df_na["dbbl_dt"]
dbbs_dt = df_na["dbbs_dt_w5"]

numerator = dbbs_dt - (bbs / K) * (dbbl_dt / bbl)
denominator = bbl + (bbs / K)

df_na["Dbbl"] = numerator / denominator
df_na["mbbl"] = -(dbbl_dt / bbl) - df_na["Dbbl"]
denom_star = df_na["Dbbl"] + df_na["mbbl"]
df_na["contrib_frag_tot_turnover"] = np.where(denom_star != 0, df_na["Dbbl"] / denom_star, np.nan)

# Restrict to the mesopelagic zone, matching this thesis's own pipeline
df_meso = df_na[df_na["depth"] <= DEPTH_MAX_MESO].copy()
valid = df_meso.dropna(subset=["Dbbl", "mbbl", "contrib_frag_tot_turnover"])
print(f"\nValid (Dbbl, mbbl, contrib) rows <= {DEPTH_MAX_MESO} m: {len(valid):,} "
      f"out of {len(df_meso):,} candidate rows.")

# -----------------------------------------------------------------------
# 6. Per-plume-event mean (and median), then North Atlantic basin-scale
#    mean/median across plume events -- mirrors this thesis's own
#    plume_mean_frag_df -> basin-scale aggregation structure.
# -----------------------------------------------------------------------
plume_mean = valid.groupby("plume_event").agg(
    WMO=("float_WMO", "first"),
    n_obs=("Dbbl", "size"),
    Dbbl_mean=("Dbbl", "mean"),
    Dbbl_median=("Dbbl", "median"),
    mbbl_mean=("mbbl", "mean"),
    contrib_mean=("contrib_frag_tot_turnover", "mean"),
    contrib_median=("contrib_frag_tot_turnover", "median"),
).reset_index()

print("\n--- Per-plume-event mean fragmentation metrics (North Atlantic, <= 900 m) ---")
print(plume_mean.to_string(index=False))

print("\n--- North Atlantic basin-scale summary (across plume events) ---")
print(f"n plume events = {len(plume_mean)}")
print(f"Dbbl_mean   : basin mean = {plume_mean['Dbbl_mean'].mean():.4f} d-1, "
      f"basin median = {plume_mean['Dbbl_mean'].median():.4f} d-1")
print(f"Dbbl_median : basin mean = {plume_mean['Dbbl_median'].mean():.4f} d-1, "
      f"basin median = {plume_mean['Dbbl_median'].median():.4f} d-1")
print(f"mbbl_mean   : basin mean = {plume_mean['mbbl_mean'].mean():.4f} d-1, "
      f"basin median = {plume_mean['mbbl_mean'].median():.4f} d-1")
print(f"contrib_mean: basin mean = {plume_mean['contrib_mean'].mean():.4f}, "
      f"basin median = {plume_mean['contrib_mean'].median():.4f}")
print(f"contrib_median: basin mean = {plume_mean['contrib_median'].mean():.4f}, "
      f"basin median = {plume_mean['contrib_median'].median():.4f}")

plume_mean.to_csv("Briggs_2020_North_Atlantic_plume_mean_results.csv", index=False)
valid.to_csv("Briggs_2020_North_Atlantic_frag_results.csv", index=False)
print("\nSaved per-plume means to Briggs_2020_North_Atlantic_plume_mean_results.csv")
print("Saved row-level results to Briggs_2020_North_Atlantic_frag_results.csv")