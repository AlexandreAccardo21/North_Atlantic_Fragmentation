#!/usr/bin/env bash
# Reproduce the analysis and all manuscript figures from the data distributed
# in data/. Steps that need the large raw float files (not distributed, see
# data/raw/README.md) are skipped unless those files are present.
#   usage:  bash run_all.sh            (analysis + figures)
#           bash run_all.sh figures    (figures only)
set -u
cd "$(dirname "$0")"
export MPLBACKEND=Agg
mkdir -p outputs/logs
run () {  # run <script> : executes from the script's own folder (local imports)
    local s="$1"; local log="outputs/logs/$(basename "${s%.py}").log"
    printf '%-82s' "$s"
    if (cd "$(dirname "$s")" && python -W ignore "$(basename "$s")") > "$log" 2>&1; then echo "ok"; else echo "FAILED (see $log)"; fi
}
have_raw () { [ -d data/raw/BBP_data ] && ls data/raw/BBP_data/*.csv >/dev/null 2>&1; }

if [ "${1:-all}" != "figures" ]; then
  echo "== 1. Plume detection and bulk sinking speeds"
  run scripts/analysis/Plume_peak_timing.py
  run scripts/analysis/bulk_sv_stats.py
  echo "== 2. Particle pools (needs raw BBP profiles)"
  if have_raw; then
    run scripts/analysis/Initialization_rates.py
    run scripts/analysis/Initialization_rates_BBP_spikes_NEW.py
  else
    echo "   skipped: data/raw/BBP_data not present - using the distributed pools in data/frag_analysis/"
  fi
  echo "== 3. Fragmentation rates"
  run scripts/analysis/Fragmentation_rates.py
  run scripts/analysis/Fragmentation_rates_BBP_spikes_NEW.py
  echo "== 4. Backscattering-efficiency calibration, then uncertainty budget (incl. Qbb term)"
  run scripts/analysis/Compute_Qbb_calibration_sensitivity.py
  run scripts/analysis/Compute_rate_uncertainty_robust.py
  run scripts/analysis/Compute_rate_uncertainty_robust_sensitivity.py
  echo "== 5. Proxy comparison, summaries and comparison with Briggs et al. (2020)"
  run scripts/analysis/bbl_vs_bbp_uvp_v2_NEW.py
  run scripts/analysis/bbp_spikes_vs_uvp_frag_rate_NEW.py
  run scripts/analysis/stats_summary.py
  run scripts/analysis/Fragmentation_rates_with_briggs_data.py
  run scripts/analysis/Diagnostic_steady_sate.py
  echo "== 6. Diagnostics"
  for s in Diagnostic_contrib_uncertainty_outliers Diagnostic_contrib_uncertainty_outliers_Robust \
           Diagnostic_plume_denominator_inspection Diagnostic_plume_steady_state Diagnostic_bbs_plume \
           Diagnostic_bbl_filter Diagnostic_timestamp_mismatch Diagnostic_uncertainty_narrative_reconciliation \
           Diagnostic_plume_depth_coverage Distance_from_bottom_diagnose Distance_from_bottom_filter_diagnose; do
    run scripts/analysis/diagnostics/$s.py
  done
  if have_raw; then run scripts/analysis/diagnostics/Distance_from_bottom_filter_diagnose_BBP.py; fi
fi

echo "== 7. Figures"
for s in Figure_1_proxy_comparison Figure_2_lagrangian_tracking Figure_4_fragmentation_map_profiles \
         Figure_5_rhizaria Figure_6_S13_drivers \
         Figure_S1 Figure_S2 Figure_S3 Figure_S4 Figure_S5 Figure_S6 Figure_S7 Figure_S8 Figure_S9 \
         Figure_S10 Figure_S11_S12 Figure_S14_Qbb_calibration; do
  run scripts/figures/$s.py
done
echo "Figure 3 (schematic) is a static drawing: figures/main/Figure_3.png"
