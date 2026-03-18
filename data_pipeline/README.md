# Data Pipeline

Data preparation pipeline for basin-wide training data extraction and processing (Paper Section 2.1). This module handles watershed delineation, climate data extraction, feature engineering, and conversion to tabular training format.

## Files

| File | Description |
|------|-------------|
| `coordinate_utils.py` | Coordinate formatting utilities (4 decimal places, e.g., `Lat35.6185_Lon-82.6336`) |
| `delineateWatersheds.py` | Watershed delineation using HydroBASINS Level 12 subwatersheds |
| `extractClimateData.py` | ERA5 daily meteorological reanalysis extraction (1978-present) |
| `processAllTrainingData.py` | Main orchestration pipeline for basin-wide data preparation |
| `processDataToParquet.py` | Converts raster + climate data into tabular parquet format for model training |
| `flood_data_container.py` | Unified data container class for loading and managing training data |
| `feature_processor.py` | Tabular feature engineering (rolling windows, derived features, temporal aggregations) |

## Note on Raster Extraction

The raster extraction module (`extractRasterData.py`) is excluded from this repository because it depends on the internal `climateai.geolately` library. See `docs/INTERNAL_DEPENDENCIES.md` for details on replicating raster extraction using standard open-source tools (rasterio, GDAL, etc.).

## Data Sources

| Source | Type | Resolution | Description |
|--------|------|------------|-------------|
| ERA5 | Dynamic | ~31 km | Historical daily meteorological reanalysis (precipitation, temperature, solar radiation, pressure, wind) |
| NASADEM | Static | 30 m | Base elevation and derived terrain metrics (slope, aspect, curvature, flow accumulation) |
| COPDEM / HAND | Static | 30 m | Height Above Nearest Drainage |
| SoilGrids 2.0 | Static | 250 m | Soil texture properties (clay, sand, silt at multiple depths) |
| Impact Observatory LULC | Static | 10 m | Land use/land cover with modal smoothing |
| OPERA DSWx-S1 | Dynamic | 30 m | SAR-based surface water extent (training ground truth) |
| HydroBASINS | Static | Vector | Watershed delineation boundaries (Level 12) |

## Pipeline Overview

For each watershed, the pipeline extracts:

1. **Watershed boundaries** -- HydroBASINS Level 12 subwatershed and upstream river basin polygons
2. **Climate data** -- ERA5 historical reanalysis time series
3. **Raster features** -- DEM derivatives, HAND, LULC, soil texture (multi-band GeoTIFF)
4. **Flood maps** -- OPERA DSWx-S1 water extent time series
5. **Tabular format** -- All features merged into parquet files for model training

## Usage

The recommended approach is through the config-driven workflow:

```python
from experiment_runner import run_preprocessing
run_preprocessing("asheville")
```

Direct usage of the orchestration pipeline:

```python
from data_pipeline.processAllTrainingData import define_all_watersheds_in_basin

result = define_all_watersheds_in_basin(
    latitude=35.6185,
    longitude=-82.6336,
    n_neighbors=5,
    include_dswx=True,
    dswx_start_date='2024-09-01'
)
```

Typical processing time per watershed is 20-30 minutes (dominated by raster feature extraction).
