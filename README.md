# Spatially explicit tritrophic chemotaxis model: reproducibility package

Code and processed inputs for reproducing the numerical results in *Dynamics of a spatially explicit tritrophic chemotaxis model on a discrete habitat network and its application to two-spotted spider mite control* by Qinghe Zhang and Peng Wu.

All analyses run offline from the processed inputs in `data/`, with numerical reference outputs stored in `reference/` and regenerated results written to `output/`. Data provenance and upstream reconstruction steps are documented in [DATA_SOURCES.md](DATA_SOURCES.md). Code in this archive is released under the MIT License ([LICENSE](LICENSE)); third-party datasets remain subject to their original providers' terms.

## Quick start

Run from the directory containing `run.py` with a 64-bit Python environment (tested with Python 3.12 and the package versions pinned in `requirements.txt`). The `verify` command uses only the Python standard library.

```sh
python run.py verify
python -m pip install -r requirements.txt
python run.py quick
python run.py figures
```

- `verify` checks every archived file against `SHA256SUMS`. Run it before editing any file, because changing line endings can change file hashes.
- `quick` runs the fast plotting and linear-analysis checks from the cached reference outputs and writes diagnostic figures to `output/figures/`.
- `figures` runs the plotting scripts that produce the article's Figures 5.1-5.10 from the archived processed inputs and reference results.

Each script is run in a temporary staging directory containing copies of `src/`, `data/` and `reference/`, so the archive itself is never overwritten.

## Package layout

```text
.
├── data/            processed inputs (occurrence records, NDVI, host-crop layers, geometry)
├── reference/       archived numerical outputs used as reference results
├── src/             simulation, analysis and plotting scripts
├── DATA_SOURCES.md  provenance of every dataset and upstream processing step
├── LICENSE          MIT licence for the code in this archive
├── README.md        this file
├── SHA256SUMS       SHA-256 checksums of all archived files
├── requirements.txt Python dependencies
└── run.py           command-line entry point
```

## Contents

### `data/`

| File | Description |
|---|---|
| `Tetranychus_urticae_AU_occurrences.csv` | GBIF occurrence records of *T. urticae* in Australia (1858 records) |
| `Phytoseiulus_persimilis_AU_occurrences.csv` | GBIF occurrence records of *P. persimilis* in Australia (232 records) |
| `vegetation_ndvi_au.npz`, `vegetation_ndvi_au.csv` | MODIS/Terra NDVI aggregated to the analysis grid |
| `host_crop_density_au.npz`, `host_crop_density_au.csv` | Horticultural host-crop density from CLUM-C 2017 |
| `host_crop_groups.npz` | Host-crop polygons grouped into commodity classes |
| `grid_meta_AU.npz` | 0.25-degree Australian computational grid metadata |
| `transect_NSW_band.csv`, `transect_NSW_band.npz` | New South Wales transect data |
| `_geo/au_geo.json` | Natural Earth coastline and state boundaries for Australia |

### `reference/`

| File | Description | Produced by |
|---|---|---|
| `pattern_run.npz`, `pattern_stats.txt` | Cached two-dimensional Turing-pattern run and summary | `src/hipv_pattern_fig.py` |
| `thr2d_run.npz` | Cached two-dimensional threshold-trichotomy run | `src/hipv_threshold_wu_style.py` |
| `PRCC_table.csv` | Partial rank correlation coefficients | `src/hipv_prcc.py` |
| `AU_risk_maps/au_risk_fields.npz` | Habitat suitability, occurrence, risk and threshold fields | `src/au_hipv_risk_maps.py` |
| `AU_control/au_control_fields.npz` | Fields for the eight control scenarios | `src/au_hipv_control.py` |
| `AU_control/control_scenarios.csv` | Suppression and relative cost-benefit comparison | `src/au_hipv_control.py` |

### `src/`

| Script | Purpose | Main outputs |
|---|---|---|
| `hipv_numerics.py` | Linear dispersion relation, equilibria, one- and two-dimensional PDE solvers | shared module and diagnostic figures |
| `hipv_threshold_1d_surfaces.py` | Threshold dynamics of the three branches (Figure 5.1) | `figThr_3D_xt.png` |
| `hipv_threshold_wu_style.py` | Two-dimensional verification and terminal-error table (Table 5.2) | `thr2d_run.npz` |
| `hipv_linthr_fig.py` | Linear analysis at the coexistence state (Figure 5.2) | `figLinThr.png` |
| `hipv_pattern_fig.py` | Turing-type pattern beyond the threshold (Figure 5.3) | `figPattern.png`, `pattern_stats.txt` |
| `hipv_prcc.py` | Latin-hypercube PRCC sensitivity analysis | `PRCC_table.csv` |
| `hipv_prcc_r1r2_plot.py` | PRCC bar chart (Figure 5.4) | `figPRCC_R1R2.png` |
| `model_hipv_chemotaxis.py` | Auxiliary model checks and equilibrium diagnostics | diagnostic outputs |
| `host_crop_layer.py` | Builds host-crop density from the CLUM-C shapefile | `host_crop_density_au.npz/.csv` |
| `host_crop_groups.py` | Groups host-crop polygons by commodity | `host_crop_groups.npz` |
| `fetch_ndvi_au.py` | Downloads MODIS NDVI through the Planetary Computer STAC API | `vegetation_ndvi_au.npz/.csv` |
| `extract_au.py` | Reduces Natural Earth geometry to Australia | `_geo/au_geo.json` |
| `au_hipv_risk_maps.py` | Logistic habitat suitability, risk reconstruction and threshold maps (Figures 5.5-5.8) | `AU_risk_maps/au_risk_fields.npz`, `AU_risk_maps/*.png` |
| `au_thrmap_fig.py` | Maps of the two thresholds on the Australian grid (Figure 5.8) | `figAU_R1R2.png` |
| `au_hipv_control.py` | Control-scenario simulations and cost-benefit analysis (Tables 5.3-5.4) | `AU_control/au_control_fields.npz`, `AU_control/control_scenarios.csv` |
| `au_hipv_control_plots.py` | Control-scenario figures (Figures 5.9-5.10) | `AU_control/*.png` |
| `au_roc_fig.py` | ROC curve of the simulated risk field | `figAU_roc.png` |
| `au_cost_robust_fig.py` | Robustness of net benefit to unit costs | `figCTRL_robust.png` |

## Running individual scripts

`run.py` also accepts a script name from `src/`:

```sh
python run.py script hipv_linthr_fig.py
python run.py script hipv_pattern_fig.py
```

The named script is executed in a staged copy of `src/`, `data/` and `reference/`; its outputs are copied to `output/figures/` when they are PNG or PDF files. Scripts that download upstream data (`fetch_ndvi_au.py`, `host_crop_layer.py`) or require the raw Natural Earth GeoJSON (`extract_au.py`) need network access or the raw upstream files, respectively; the processed outputs are already provided in `data/`.

## Reproducing the article workflow

1. `python run.py verify` checks the archive.
2. `python run.py quick` reproduces the fast linear and cached-pattern checks.
3. `python run.py figures` reproduces the numerical figures that can be generated from the archived reference results.
4. To regenerate the cached numerical results from scratch, run `src/hipv_numerics.py`, `src/hipv_pattern_fig.py`, `src/hipv_prcc.py`, `src/au_hipv_risk_maps.py`, `src/au_hipv_control.py` and the plotting scripts in the order shown in the table above.
