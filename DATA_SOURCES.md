# Data sources and archive contents

This archive provides processed input layers and archived numerical reference outputs for the article *Dynamics of a spatially explicit tritrophic chemotaxis model on a discrete habitat network and its application to two-spotted spider mite control*. Raw third-party downloads are omitted; users reusing the underlying datasets should cite and follow the original providers' terms.

## Source datasets

- **Global Biodiversity Information Facility (GBIF).** Australian occurrence records of *Tetranychus urticae* and its predator *Phytoseiulus persimilis* were obtained from [GBIF](https://www.gbif.org/) in 2025. The archive includes the processed tables `data/Tetranychus_urticae_AU_occurrences.csv` (1858 records) and `data/Phytoseiulus_persimilis_AU_occurrences.csv` (232 records). These records are used for the logistic habitat-suitability fit, the initial predator field, and the monthly comparison between observed records and simulated risk.
- **MODIS vegetation index.** Satellite vegetation data are from the MODIS/Terra Vegetation Indices 16-Day L3 Global 250m SIN Grid V061 product (MOD13Q1/MYD13Q1), served through the Microsoft Planetary Computer STAC API. `src/fetch_ndvi_au.py` downloads the data and aggregates the annual-maximum NDVI to the analysis grid, producing `data/vegetation_ndvi_au.npz` and `data/vegetation_ndvi_au.csv`.
- **Catchment Scale Land Use of Australia (CLUM-C 2017).** Horticultural crop polygons are from ABARES/ACLUMP, *Catchment Scale Land Use of Australia - Commodities* (September 2017), distributed via data.gov.au under CC BY 4.0: <https://data.gov.au/data/dataset/20df136e-f375-4c2a-b093-db1b40833f14/resource/d96de336-3847-4db2-bc29-95f2ca5e663f/download/vectorpackageclumc0917.zip>. `src/host_crop_layer.py` aggregates the commodity polygons onto the model grid to produce `data/host_crop_density_au.npz` and `data/host_crop_density_au.csv`; `src/host_crop_groups.py` groups host-crop polygons into commodity classes (`data/host_crop_groups.npz`). The raw shapefile is downloaded on demand by `src/host_crop_layer.py` and is not duplicated in this archive.
- **Australian Bureau of Statistics (ABS).** National gross values of agricultural commodities are from ABS, *Value of Agricultural Commodities Produced, Australia, 2022-23*, cat. no. 7503.0 (Canberra, 2024), used for the commodity-value weighting of host-crop groups.
- **Natural Earth.** Coastline and state-boundary polygons for Australia are derived from the public-domain Natural Earth 1:10m Admin 0 countries and Admin 1 states/provinces lines layers. `src/extract_au.py` reduces the raw GeoJSON downloads to the compact file `data/_geo/au_geo.json`; the raw Natural Earth downloads are not redistributed here.

## Model-derived inputs and reference outputs

No new experimental data were collected. The remaining files in `data/` and `reference/` are model-derived:

- `data/grid_meta_AU.npz` and `data/transect_NSW_band.csv` / `.npz` define the Australian computational grid and the New South Wales transect used in the numerical section.
- `reference/pattern_run.npz` and `reference/pattern_stats.txt` are the cached two-dimensional Turing-pattern run and its summary, produced by `src/hipv_pattern_fig.py`.
- `reference/thr2d_run.npz` is the cached two-dimensional verification of the threshold trichotomy, produced by `src/hipv_threshold_wu_style.py`.
- `reference/PRCC_table.csv` contains the Latin-hypercube partial rank correlation coefficients produced by `src/hipv_prcc.py`.
- `reference/AU_risk_maps/au_risk_fields.npz` contains the fitted habitat suitability, occurrence fields, risk reconstruction and threshold fields produced by `src/au_hipv_risk_maps.py`.
- `reference/AU_control/au_control_fields.npz` and `reference/AU_control/control_scenarios.csv` contain the eight control-scenario fields and the relative cost-benefit comparison produced by `src/au_hipv_control.py`.

## Upstream reconstruction steps

1. `python src/fetch_ndvi_au.py` downloads MODIS NDVI and writes `vegetation_ndvi_au.npz` / `.csv`.
2. `python src/host_crop_layer.py` downloads the CLUM-C 2017 shapefile (if absent) and writes `host_crop_density_au.npz` / `.csv`; `python src/host_crop_groups.py` writes `host_crop_groups.npz`.
3. `python src/extract_au.py` reduces the raw Natural Earth downloads to `_geo/au_geo.json` (the raw GeoJSON downloads must be present beside the script).
4. `python src/au_hipv_risk_maps.py` builds `AU_risk_maps/au_risk_fields.npz` and the habitat-suitability, occurrence and risk figures.
5. `python src/au_hipv_control.py` builds `AU_control/au_control_fields.npz` and `AU_control/control_scenarios.csv`.
6. The remaining scripts in `src/` reproduce the local-model figures and sensitivity outputs from the parameter set and cached reference files.

## Checksums

`SHA256SUMS` lists the SHA-256 hash of every archived file other than itself. Run `python run.py verify` to check the integrity of the archive.
