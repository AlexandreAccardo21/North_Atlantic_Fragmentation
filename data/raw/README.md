# Raw data (not distributed)

These files are too large for the repository (GitHub refuses files > 100 MB). They are only needed to
re-run the first steps of the pipeline; every later step starts from the processed data in `data/`.
Place them here with the names below.

| File | Size | Source | Used by |
|---|---|---|---|
| `float_data.csv` | 338 MB | BGC-Argo profiles (Argo GDAC, floats of Table S4) | `make_processed_extracts_from_raw.py` |
| `uvp6_float_contextual_chl_data.csv` | 513 MB | Chl-a profiles and integrated Chl-a (from the BGC-Argo floats) | `make_processed_extracts_from_raw.py` |
| `BBP_data/test_BBP_data_WMO_<wmo>.csv` (11 files) | 315 MB | BBP700 profiles with spike decomposition (Briggs et al., 2020 method) | `make_processed_extracts_from_raw.py`, `Distance_from_bottom_filter_diagnose_BBP.py`, `Initialization_rates_BBP_spikes_NEW.py` |
| `BBP_data/new_BBP_data_WMO_<wmo>.csv` (11 files) | – | same, file name used by `Initialization_rates.py` | `Initialization_rates.py` |
| `TOEddies/Parameters_Colocalisation_{Cyclo,Anti}.csv` | 2 GB | TOEddies atlas colocated with Argo profiles (Laxenaire et al., 2024) | `scripts/analysis/mesoscale/TOEddies_analysis.ipynb` |

Suggested: archive these files on Zenodo together with the repository release.
