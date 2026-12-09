# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
# =============================================================================
# Fragmentation_rates_BBP_spikes_NEW.py
# Compute specific fragmentation (Dbbl) and consumption (mbbl) rates of large
# mesopelagic particles from pre-processed large- and small-particle datasets
# (bbp-spikes large-particle proxy).
# Methods adapted from Briggs et al. (2020), Science 367, 791-793.
#
# Prerequisites (produced by Initialization_rates_BBP_spikes_NEW.py):
#   {plume_id}_big_part_BBP_df.csv — Martin-smoothed bbl, dbbl/dt (bbp-spikes)
#   {plume_id}_small_part_df.csv   — binned bbs
#   {plume_id}_dbbs_dt_w{w}.csv    — binned dbbs/dt for each sinking speed w
#
# REVISION NOTE (merge-timestamp mismatch fix, this pass):
# Diagnostic_merge_timestamp_mismatch.py found that big_part_df,
# small_part_df, and small_part_rate_df each compute
# 'linear_peak_timing_centered_filled' independently (in Initialization_
# rates_BBP_spikes_NEW.py), and the three copies can differ by as little as
# one second for what is conceptually the same temporal bin - almost
# certainly floating-point timedelta drift. The merges below join on this
# timestamp as an EXACT match across all three files, so a one-second
# mismatch silently drops that row (left-merge -> NaN) instead of raising
# any error. Checked basin-wide on the UVP-based pipeline (same merge
# pattern, same upstream timestamp computation): affects all 17 plumes,
# dropping 26.8% of temporal-bin-level rows on average (up to 50% for
# individual plumes); rounding the timestamp to the nearest minute in all
# three dataframes before merging recovers 91.9% of the dropped rows. The
# same fix is applied here for the bbp-spikes pipeline, which shares the
# identical merge structure and is expected to have the identical bug.
# =============================================================================

# Import the helper-function module
import Frag_functions as frag_func
import numpy as np
import pandas as pd
import os
import importlib
importlib.reload(frag_func)


# =============================================================================
# 0.  Configuration
# =============================================================================

# Path to the folder containing quality-controlled plume PNGs
GOOD_PLUMES_FOLDER = (
    f'{GOOD_PLUMES_LIST}'
)
# Folder containing per-plume CSV files exported by the UVP processing pipeline
PLUME_DF_FOLDER = f'{PLUME_EVENTS}/Data'
# Folder containing pre-processed large- and small-particle DataFrames and dbbs/dt CSVs
DATA_ROOT = f'{FRAG}'
FIG_ROOT = f'{OUT}/analysis_figures/Frag_analysis_with_BBP_spikes_results/Plume_averaged_quantities'

# Hypothetical small-particle sinking speeds [m d⁻¹]
SMALL_PART_SV = [0, 5, 10]

# Ratio of large-particle to small-particle consumption (K hypothesis set)
# mbbl = K · mbbs  (Briggs et al. 2020, Supplementary Methods)
K_VALUES = [1, 2, 3, 4]

# Define if plots should be generated for each (plume_id, w, K) combination
PLOT_RESULTS = False

# =============================================================================
# 1.  Build plume list
# =============================================================================
good_plumes = frag_func.extract_good_plumes(GOOD_PLUMES_FOLDER)

# =============================================================================
# 2.  Main computation loop
# =============================================================================

# Container to accumulate per-plume results before writing to disk
global_results = []

for plume_id in good_plumes:
    print(f'\nProcessing plume: {plume_id}')

    # Load pre-processed large-particle DataFrame
    # Columns required: depth_binned, temporal_bin,
    # linear_peak_timing_centered_filled,
    # mean_total_bbp_est_UVP_martin_curve, dbbl_dt
    big_part_df = pd.read_csv(f'{DATA_ROOT}/{plume_id}_big_part_BBP_df.csv')

    # Load pre-processed small-particle (bbs) DataFrame
    # Columns required: depth_binned, temporal_bin,
    # linear_peak_timing_centered_filled, mean_bbs
    small_part_df = pd.read_csv(f'{DATA_ROOT}/{plume_id}_small_part_df.csv')

    # ------------------------------------------------------------------
    # Merge-timestamp mismatch fix: round to the nearest minute so a
    # one-second discrepancy between how big_part_df/small_part_df/
    # small_part_rate_df each computed this timestamp doesn't silently
    # break the exact-match merges below. See REVISION NOTE at top of file.
    # ------------------------------------------------------------------
    big_part_df['linear_peak_timing_centered_filled'] = pd.to_datetime(
        big_part_df['linear_peak_timing_centered_filled']
    ).dt.round('min')
    small_part_df['linear_peak_timing_centered_filled'] = pd.to_datetime(
        small_part_df['linear_peak_timing_centered_filled']
    ).dt.round('min')

    # Load large-particles sinking speed
    peak_timing_reg_df = pd.read_csv(
            f'{PLUME_DF_FOLDER}/peak_timings/{plume_id}_sv.csv'
                                        )
    # Extract the sinking speed and std for this plume
    large_part_sv = peak_timing_reg_df['SV_m_d'].iloc[0]
    large_part_sv_std = peak_timing_reg_df['Std_sv'].iloc[0]

    for w in SMALL_PART_SV:
        print(f'  Small-particle sinking speed: wₛ = {w} m d⁻¹')

        # Load dbbs/dt for this sinking-speed hypothesis
        small_part_rate_df = pd.read_csv(
            f'{DATA_ROOT}/{plume_id}_dbbs_dt_w{w}.csv'
        )
        # Drop float-identification columns (not needed for merging)
        small_part_rate_df = small_part_rate_df.drop(
            columns=['WMO', 'plume_id'], errors='ignore'
        )
        # Same merge-timestamp-mismatch fix as above, applied to this file too.
        small_part_rate_df['linear_peak_timing_centered_filled'] = pd.to_datetime(
            small_part_rate_df['linear_peak_timing_centered_filled']
        ).dt.round('min')

        for k in K_VALUES:
            print(f'    K = {k}')

            # ------------------------------------------------------------------
            # Merge large-particle, small-particle, and rate DataFrames
            # on the common (depth, temporal, timing) key.
            # ------------------------------------------------------------------
            merged_1 = big_part_df.merge(
                small_part_df,
                on=['depth_binned', 'temporal_bin',
                    'linear_peak_timing_centered_filled'],
                how='left',
            )
            final_df = merged_1.merge(
                small_part_rate_df,
                on=['depth_binned', 'temporal_bin',
                    'linear_peak_timing_centered_filled'],
                how='left',
            )

            # ------------------------------------------------------------------
            # Compute fragmentation rate Dbbl  [d⁻¹]
            # ------------------------------------------------------------------
            # Derivation (Briggs et al. 2020 notation):
            #
            # Large-particle mass balance (in the reference frame of the sinking pulse):
            #   dbbl/dt = -(mbbl + Dbbl) · bbl (1)
            #
            # Small-particle mass balance:
            #   dbbs/dt = Dbbl · bbl - mbbs · bbs (2)
            #
            # Consumption-rate assumption:  mbbl = K · mbbs (3)
            #
            # From (1): mbbl + Dbbl = -dbbl_dt / bbl
            #           mbbs = (mbbl) / K = (-dbbl_dt/bbl - Dbbl) / K
            #
            # Substituting into (2) and solving for Dbbl:
            #   dbbs_dt = Dbbl · bbl + (-dbbl_dt/bbl - Dbbl)/K · bbs
            #   dbbs_dt - (bbs/K) · (dbbl_dt/bbl) = Dbbl · (bbl + bbs/K)
            #
            #   Dbbl = [dbbs_dt - (bbs/K)·(dbbl_dt/bbl)] / (bbl + bbs/K)
            #
            # Symbols in the DataFrame:
            #   bbl  → mean_total_bbp_est_UVP_martin_curve
            #   bbs  → mean_bbs
            #   dbbl/dt → dbbl_dt
            #   dbbs/dt → mean_dbbs_dt

            bbl = final_df['mean_bbl_martin_curve']
            bbs = final_df['mean_bbs']
            dbbl_dt = final_df['dbbl_dt']
            dbbs_dt = final_df['mean_dbbs_dt']

            numerator = dbbs_dt - (bbs / k) * (dbbl_dt / bbl)
            denominator = bbl + (bbs / k)
            final_df['Dbbl'] = numerator / denominator

            # ------------------------------------------------------------------
            # Compute consumption rate mbbl  [d⁻¹]
            # ------------------------------------------------------------------
            # Rearranging (1):  mbbl = -dbbl_dt/bbl - Dbbl
            final_df['mbbl'] = -(dbbl_dt / bbl) - final_df['Dbbl']

            # ------------------------------------------------------------------
            # Fragmentation rate and contribution ratio — CORRECTED per
            # Nathan Briggs's tracker comment #43 ("Why abs value? Doesn't
            # make sense; needs justification or removal, re-check equation").
            #
            # Dbbl and D*bbl = Dbbl/(Dbbl+mbbl) are signed, unclipped
            # quantities (Briggs et al. 2020's own Table S1/S2 contain
            # negative and >1 values as legitimate diagnostic results —
            # negative Dbbl indicates net aggregation, not "no
            # fragmentation"). Kept consistent with the UVP-based production
            # pipeline (Fragmentation_rates.py) and Compute_rate_
            # uncertainties_BBP_spikes_NEW.py / bbp_spikes_vs_uvp_frag_
            # rate_NEW.py, which both already assume this signed, unclipped
            # definition.
            # ------------------------------------------------------------------
            final_df['frag_rate'] = final_df['Dbbl']  # raw, signed — no clipping
            denom = final_df['Dbbl'] + final_df['mbbl']
            final_df['contrib_frag_tot_turnover'] = np.where(
                denom != 0,
                final_df['Dbbl'] / denom,  # raw, signed — matches Briggs' D*bbl
                np.nan,
            )

            if PLOT_RESULTS:
                print('Generating plots for this combination...')

                # Average quantities
                plume_frag_df = final_df.groupby(
                    ['WMO', 'plume_id', 'depth_binned'],
                    as_index=False).agg(
                                frag_rate_mean=('frag_rate', 'mean'),
                                frag_rate_std=('frag_rate', 'std'),
                                frag_contrib_mean=('contrib_frag_tot_turnover', 'mean'),
                                frag_contrib_std=('contrib_frag_tot_turnover', 'std'))

                # Plotting part

                # --- Temporal-bin plots ---
                frag_func.plot_frag_agg_contrib_by_temporal_bin(
                    final_df,
                    plume_id, w, k,
                    save_path=f'{FIG_ROOT}/{plume_id}_frag_agg_contrib_temp_bin_w{w}_K{k}_with_bbp_spikes.png'
                )

                # --- Mean rates ---
                frag_func.plot_mean_frag_agg_rates(
                    plume_frag_df,
                    plume_id, w, k,
                    save_path=f'{FIG_ROOT}/{plume_id}_mean_frag_agg_rate_w{w}_K{k}_with_bbp_spikes.png'
                )

                # --- Mean contributions ---
                frag_func.plot_mean_frag_agg_contrib(
                    plume_frag_df,
                    plume_id, w, k,
                    save_path=f'{FIG_ROOT}/{plume_id}_mean_frag_agg_contrib_w{w}_K{k}_with_bbp_spikes.png'
                )

            # ------------------------------------------------------------------
            # Collect results for this (plume_id, w, k) combination
            # ------------------------------------------------------------------
            df_out = final_df[[
                'depth_binned',
                'temporal_bin',
                'linear_peak_timing_centered_filled',
                'Dbbl',
                'mbbl',
                'frag_rate',
                'contrib_frag_tot_turnover',
            ]].copy()

            df_out['plume_id'] = plume_id
            df_out['w_s_m_d'] = w
            df_out['K'] = k
            df_out['big_part_SV'] = large_part_sv
            df_out['big_part_SV_std'] = large_part_sv_std

            global_results.append(df_out)

    print(f'Process done for: {plume_id}')

# =============================================================================
# 3.  Concatenate and save global results
# =============================================================================

global_df = pd.concat(global_results, ignore_index=True)

# Reorder columns for readability
global_df = global_df[[
    'plume_id',
    'big_part_SV',
    'big_part_SV_std',
    'w_s_m_d',
    'K',
    'depth_binned',
    'temporal_bin',
    'linear_peak_timing_centered_filled',
    'Dbbl',
    'mbbl',
    'frag_rate',
    'contrib_frag_tot_turnover',
]]

global_df['WMO'] = global_df['plume_id'].str.extract(r'WMO_(\d+)_plume_\d+')
global_df['plume_id'] = global_df['plume_id'].str.extract(r'WMO_\d+_(plume_\d+)')

# Select only depth above 900m to focus on the mesopelagic zone
global_df = global_df[global_df['depth_binned'] <= 900].reset_index(drop=True)

RESULT_PATH = f'{DATA_ROOT}/Results_with_bbp_spikes/North_Atlantic_frag_results_with_bbp_spikes.csv'
os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
global_df.to_csv(RESULT_PATH, index=False)
print(f'\nResults saved to: {RESULT_PATH}')
print(f'Total rows: {len(global_df):,}')

# Average results for each plume
# List of columns to compute mean and std
cols_to_agg = ['Dbbl', 'mbbl', 'frag_rate', 'contrib_frag_tot_turnover']

# Define aggregation dictionary: mean and std for each column
agg_dict = {col: ['mean', 'std'] for col in cols_to_agg}

# Group by the desired columns and aggregate
plume_mean_frag_df = global_df.groupby(['WMO', 'plume_id', 'w_s_m_d', 'K']).agg(agg_dict)

# Optional: flatten the multi-level columns
plume_mean_frag_df.columns = ['_'.join(col).strip() for col in plume_mean_frag_df.columns.values]

# Reset index to turn groupby keys into columns
plume_mean_frag_df = plume_mean_frag_df.reset_index()

# Add the geographical extent
plume_df_all = global_df[['WMO', 'plume_id', 'depth_binned', 'temporal_bin', 'linear_peak_timing_centered_filled']].drop_duplicates()

# Ensure temporal column is datetime
plume_df_all['linear_peak_timing_centered_filled'] = pd.to_datetime(plume_df_all['linear_peak_timing_centered_filled'])

# Filter for the min-depth condition
min_filter = plume_df_all['temporal_bin'] == 't-25:t-15'
min_rows = plume_df_all[min_filter].loc[plume_df_all[min_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmin()]

# Filter for the max-depth condition
max_filter = plume_df_all['temporal_bin'] == 't+15:t+25'
max_rows = plume_df_all[max_filter].loc[plume_df_all[max_filter].groupby(['WMO', 'plume_id'])['depth_binned'].idxmax()]

# Combine the results
plume_df_all = pd.concat([min_rows, max_rows]).sort_values(['WMO', 'plume_id', 'depth_binned']).reset_index(drop=True)

start_df = plume_df_all[plume_df_all['temporal_bin'] == 't-25:t-15']
start_df['linear_peak_timing_centered_filled'] = pd.to_datetime(start_df['linear_peak_timing_centered_filled'])

# Create new column 'plume_start' by adding 5 days
start_df['plume_start'] = start_df['linear_peak_timing_centered_filled'] - pd.Timedelta(days=5)
start_df['plume_start'] = pd.to_datetime(start_df['plume_start']).dt.floor('d')
start_df = start_df[['WMO', 'plume_id', 'plume_start']]

end_df = plume_df_all[plume_df_all['temporal_bin'] == 't+15:t+25']
end_df['linear_peak_timing_centered_filled'] = pd.to_datetime(end_df['linear_peak_timing_centered_filled'])

# Create new column 'plume_start' by adding 5 days
end_df['plume_end'] = end_df['linear_peak_timing_centered_filled'] + pd.Timedelta(days=5)
end_df['plume_end'] = pd.to_datetime(end_df['plume_end']).dt.floor('d')
end_df = end_df[['WMO', 'plume_id', 'plume_end']]
plume_df_all = pd.merge(start_df, end_df, on = ['WMO', 'plume_id'])


# Ensure date columns are datetime
plume_df_all['plume_start'] = pd.to_datetime(plume_df_all['plume_start'])
plume_df_all['plume_end'] = pd.to_datetime(plume_df_all['plume_end'])
floats_df = pd.read_csv(f'{FLOAT}/float_positions.csv')
floats_df = floats_df.rename(columns={
    "PLATFORM_NUMBER": "WMO",
    "JULD": "date",
    "LONGITUDE": "Longitude",
    "LATITUDE": "Latitude"
})
floats_df['date'] = pd.to_datetime(floats_df['date']).dt.floor('d')
floats_df = floats_df[['WMO', 'date', 'Longitude', 'Latitude']].drop_duplicates()
floats_df['date'] = pd.to_datetime(floats_df['date'])
floats_df['WMO'] = floats_df['WMO'].astype(str)

# Initialize the new columns
plume_df_all['longitude_min'] = None
plume_df_all['longitude_max'] = None
plume_df_all['latitude_min'] = None
plume_df_all['latitude_max'] = None

# Loop through each plume event
for idx, row in plume_df_all.iterrows():
    wmo = row['WMO']
    start = row['plume_start']
    end = row['plume_end']

    # Filter float positions for this WMO and date range
    mask = (floats_df['WMO'] == wmo) & (floats_df['date'] >= start) & (floats_df['date'] <= end)
    relevant_positions = floats_df.loc[mask]

    if not relevant_positions.empty:
        plume_df_all.at[idx, 'longitude_min'] = relevant_positions['Longitude'].min()
        plume_df_all.at[idx, 'longitude_max'] = relevant_positions['Longitude'].max()
        plume_df_all.at[idx, 'latitude_min'] = relevant_positions['Latitude'].min()
        plume_df_all.at[idx, 'latitude_max'] = relevant_positions['Latitude'].max()
    else:
        # Optional: handle cases where no positions exist for this plume
        plume_df_all.at[idx, 'longitude_min'] = float('nan')
        plume_df_all.at[idx, 'longitude_max'] = float('nan')
        plume_df_all.at[idx, 'latitude_min'] = float('nan')
        plume_df_all.at[idx, 'latitude_max'] = float('nan')

plume_mean_frag_df = pd.merge(plume_mean_frag_df, plume_df_all, on = ['WMO', 'plume_id'])
plume_mean_frag_df['plume_event'] = 'WMO' + '_' + plume_mean_frag_df['WMO'].astype(str) + '_' + plume_mean_frag_df['plume_id'].astype(str)
# NOTE: frag_rate is now the raw, signed Dbbl (per comment #43 correction) —
# no rectification/abs() is applied to it or to any derived quantity.

# Average results for each plume
plume_mean_frag_df.to_csv(f'{DATA_ROOT}/Results_with_bbp_spikes/North_Atlantic_frag_avg_results_with_bbp_spikes.csv', index = False)


# Adapt the format for statistical analysis
df = plume_mean_frag_df[(plume_mean_frag_df['w_s_m_d'] == 5) & (plume_mean_frag_df['K'] == 2)]
df['plume_start'] = pd.to_datetime(df['plume_start'])
df['plume_end'] = pd.to_datetime(df['plume_end'])
df['plume_duration'] = df['plume_end'] - df['plume_start']

df['plume_duration_days'] = (
    pd.to_timedelta(df['plume_duration'])
      .dt.total_seconds() / 86400
)

df['plume_duration_days'] = df['plume_duration_days'].astype(int)
df['plume_date_mean_day_of_the_year'] = df[['plume_start', 'plume_end']].mean(axis=1).dt.dayofyear

df['plume_mean_lat'] = (df['latitude_min'] + df['latitude_max']) / 2
df['plume_mean_lon'] = (df['longitude_min'] + df['longitude_max']) / 2
df = df[['WMO', 'plume_id', 'frag_rate_mean', 'contrib_frag_tot_turnover_mean',
         'plume_mean_lon', 'plume_mean_lat', 'plume_date_mean_day_of_the_year', 'plume_duration_days']]

df.to_csv(f'{DATA_ROOT}/Results_with_bbp_spikes/North_Atlantic_frag_avg_for_PCA_with_bbp_spikes.csv', index = False)

print('PROCESS FINISHED!')