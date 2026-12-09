# Mesopelagic particle fragmentation in the North Atlantic from BGC-Argo floats — code and data

Code and processed data to reproduce the analyses, tables and figures of:

> Accardo, A., Petit, F., Hilder, H., Williams, J. A. B., Biard, T., Memery, L., Irisson, J.-O., Claustre, H., Henson, S., Briggs, N., & Guidi, L. (submitted). Manuscript submitted to *Global Biogeochemical Cycles*. Final title and DOI will be added on publication.

Fragmentation rates of large sinking particles are derived from BGC-Argo floats equipped with an Underwater Vision Profiler 6 (UVP6) and an optical backscattering sensor, using the Lagrangian mass-balance framework of Briggs et al. (2020) with the large-particle pool imaged by the UVP6 (bbl_UVP) instead of backscattering spikes.

## Repository layout

```
config.py                 all paths (relative to the repository root); every script imports it
run_all.sh                reproduces the analysis and all figures
requirements.txt
data/
  plume_events/           per-plume UVP6 size spectra, peak timings, bulk sinking speeds,
                          Plumes_to_keep.txt (the 17 retained plume events)
  frag_analysis/          per-plume particle pools (bbl_UVP, bbl_BBP, bbs, dbbs/dt),
                          Results/ (UVP6-based rates + uncertainty budgets),
                          Results_with_bbp_spikes/ (spike-based rates), Diagnostics/,
                          Qbb_calibration/ (backscattering-efficiency calibration and sensitivity),
                          Briggs_et_al_2020_dataframe.csv
  float_profiles/         float positions, UVP6 per-float files, integrated Chl-a per profile,
                          example BBP profile
  proxy_comparison/       paired bbl_UVP / bbl_BBP 25-dbar bins over the full float time series
  predictors/             Rhizaria / copepods (zooplankton), particle load, bloom metrics,
                          mesoscale (TOEddies) context per plume event
  raw/                    NOT distributed (large raw files) - see data/raw/README.md
scripts/
  analysis/               fragmentation pipeline, uncertainty budget, calibration, statistics
    diagnostics/          diagnostics quoted in the Supplementary Information
    classifier_validation/  regional validation of the UVP6 embedded classifier (SI Section 3)
    mesoscale/            TOEddies colocation notebook (needs raw TOEddies tables)
  figures/                one script per manuscript figure (named by manuscript number)
  make_processed_extracts_from_raw.py   rebuilds the small tables of data/ from the raw files
figures/
  main/                   Figure_1.png ... Figure_6.png
  supplementary/          Figure_S1.png ... Figure_S14.png
outputs/                  logs, diagnostic plots and tables written by the scripts (not tracked)
```

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10
pip install -r requirements.txt
bash run_all.sh            # analysis + figures (about 10 min)
bash run_all.sh figures    # figures only
```

`run_all.sh` runs every script from its own folder (scripts import the local `Frag_functions.py`) and writes one log per script to `outputs/logs/`. The particle-pool initialisation (`Initialization_rates*.py`) needs the raw BBP profiles and is skipped when `data/raw/BBP_data/` is absent; all later steps start from the distributed pools in `data/frag_analysis/`.

Running the pipeline from the distributed data reproduces the distributed results exactly (fragmentation-rate tables are byte-identical; the robust uncertainty budget is identical for all four original terms).

### Pipeline (in order)

| Step | Script (`scripts/analysis/`) | Output |
|---|---|---|
| Plume detection, bulk sinking speed (Section 2.4) | `Plume_peak_timing.py`, `bulk_sv_stats.py` | `data/plume_events/` |
| Particle pools bbl_UVP, bbl_BBP, bbs, dbbs/dt (2.2–2.6) | `Initialization_rates.py`, `Initialization_rates_BBP_spikes_NEW.py` (raw data) | `data/frag_analysis/WMO_*` |
| Fragmentation rates and f_frag (2.7) | `Fragmentation_rates.py`, `Fragmentation_rates_BBP_spikes_NEW.py` | `data/frag_analysis/Results*/` |
| Backscattering-efficiency calibration and sensitivity | `Compute_Qbb_calibration_sensitivity.py` | `data/frag_analysis/Qbb_calibration/` |
| Robust uncertainty budget incl. Qbb term (SI 1.2) | `Compute_rate_uncertainty_robust.py`, `..._robust_sensitivity.py` | `Results*/Uncertainty_Budget_Robust*/` |
| Proxy comparison (SI 1.1, 1.3) | `bbl_vs_bbp_uvp_v2_NEW.py`, `bbp_spikes_vs_uvp_frag_rate_NEW.py` | logs, `outputs/` |
| Depth-layer numbers quoted in Results 3.2 | `stats_summary.py` | log |
| Comparison with Briggs et al. (2020) North Atlantic floats (Discussion 4.2) | `Fragmentation_rates_with_briggs_data.py` | log |
| f_frag steady-state diagnostics (SI 1.4, Fig. S9) | `Diagnostic_steady_sate.py`, `diagnostics/*` | `data/frag_analysis/Diagnostics/` |
| Driver statistics (Section 2.11, Fig. 6, Table S7) | `scripts/figures/Figure_6_S13_drivers.py` | `outputs/tables/drivers/` |

### Figures

| Manuscript | Script (`scripts/figures/`) |
|---|---|
| Fig. 1 – bbl_UVP vs bbl_BBP | `Figure_1_proxy_comparison.py` |
| Fig. 2 – Lagrangian tracking (WMO 2903794 plume 1) | `Figure_2_lagrangian_tracking.py` |
| Fig. 3 – mass-balance schematic | static drawing (`figures/main/Figure_3.png`) |
| Fig. 4 – fragmentation map and profiles | `Figure_4_fragmentation_map_profiles.py` |
| Fig. 5 – Rhizaria map and profile | `Figure_5_rhizaria.py` |
| Fig. 6 and Fig. S13 – drivers of fragmentation | `Figure_6_S13_drivers.py` |
| Figs S1–S10 | `Figure_S1.py` … `Figure_S10.py` |
| Figs S11–S12 – bloom detection and map | `Figure_S11_S12.py` |
| Fig. S14 – backscattering-efficiency calibration | `Figure_S14_Qbb_calibration.py` |

## Backscattering efficiency (C_BBP = Qbb) – calibration and uncertainty term

bbl_UVP = Qbb × Σ NᵢAᵢ, with Qbb = 0.024 (Briggs et al., 2013). Because the backscattering-spike signal bbl_BBP does not depend on Qbb, the effective efficiency of the sampled particles is Q_eff = 0.024 × bbl_BBP / bbl_UVP (the sensor volume cancels out of population averages). `Compute_Qbb_calibration_sensitivity.py` gives:

| Quantity | Value |
|---|---|
| Basin Q_eff (median of 17 plume medians, 95% bootstrap CI) | 0.027 (0.023–0.031) |
| Q_eff by layer (200–400 / 400–600 / 600–800 / 800–1000 m) | 0.025 / 0.027 / 0.027 / 0.027 |
| Q_eff, full float time series (20,179 paired 25-dbar bins) | 0.024 |
| Inter-plume range (P10–P90) | 0.017–0.041 (0.019–0.039) |

0.024 is kept as the central value, so that the agreement between the UVP6- and spike-based estimates remains an independent test. The calibration is used to bound a fifth uncertainty term, **δ_Q**, added in quadrature to the robust budget (Qbb at 0.0229 and 0.0306; rates recomputed exactly, see `Frag_functions.rescale_rates_for_qbb`): it accounts for ≤ 1.3% (D_bbl) and ≤ 1.9% (f_frag) of the layer-integrated variance (Supplementary Section 1.2). Factor-2 and factor-3 ranges are given as worst cases in `Qbb_calibration/*_Qbb_range_x2|x3.csv`. With plume-specific efficiencies, median D_bbl changes from 0.023 to 0.023 d⁻¹ (200–400 m) and 0.015 to 0.013 d⁻¹ (400–800 m), f_frag from 37.6% to 36.4% and 40.9% to 42.9%, the plume ranking is preserved (Spearman ρ = 0.985) and the Rhizaria correlation is unchanged (mesopelagic ρ = 0.64 → 0.63, p_perm = 0.007 → 0.008).

## Data sources

* BGC-Argo float data: Argo Global Data Assembly Centre (Argo, 2000; https://doi.org/10.17882/42182), floats listed in Table S4.
* UVP6 embedded classification: UVPec v1.5.0.1 (Ricour et al., 2024, https://doi.org/10.5281/ZENODO.10694204); regional validation against APERO EcoTaxa annotations.
* Mesoscale eddies: TOEddies atlas colocated with Argo profiles (Laxenaire et al., 2024, https://doi.org/10.17882/102877).
* Briggs et al. (2020) North Atlantic float data (`data/frag_analysis/Briggs_et_al_2020_dataframe.csv`).

## Known limitations

* **Provenance of three predictor tables.** The scripts that build `data/predictors/zooplankton/zooplankton_df_for_pca_new.csv` (per-plume Rhizaria/copepod concentrations), `data/predictors/particles/particles_df_for_pca_new.csv` and `data/predictors/blooms/North_Atlantic_bloom_metrics_for_PCA.csv` are not included; the tables themselves are.
* **Raw-data steps.** `Initialization_rates*.py`, `Distance_from_bottom_filter_diagnose_BBP.py`, `make_processed_extracts_from_raw.py` and the TOEddies notebook need the raw files of `data/raw/`, which are not distributed (see `data/raw/README.md`). The classifier validation needs the APERO EcoTaxa exports (EcoTaxa account required) and the embedded-model archive (`Mglob_20220421`).
* **Seafloor filter in the proxy comparison.** In `bbl_vs_bbp_uvp_v2_NEW.py`, the 1,000-m seafloor filter is not applied to the paired-bin comparison (SI Section 1.1); the fragmentation pipeline itself applies it.

## Licence

* Code (all `.py`, `.sh` and notebook files): MIT licence, see `LICENSE`.
* Processed data (`data/`) and figures (`figures/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA`.

## Citation

If you use this code or data, please cite the article above (DOI to be added on publication).
