# Internal Dependencies

This document describes code and libraries that are excluded from the public repository
because they depend on proprietary infrastructure. It provides sufficient detail for
external users to replicate the excluded functionality using standard open-source tools.

---

## Excluded File: `extractRasterData.py`

### Overview

`extractRasterData.py` is the comprehensive raster data extraction and processing
pipeline used in the study. It extracts, derives, and harmonizes multiple geospatial
datasets (DEM, LULC, soil, HAND, water extent) for watershed regions, producing a
single multi-band GeoTIFF with all features aligned to a common grid.

This file is excluded from the public repository because it depends on `climateai.geolately`,
an internal Python library for geospatial asset management.

### Two Processing Workflows

The script supports two workflows depending on the desired output resolution:

1. **DEM-first (30m)**: Uses NASADEM as the reference grid. All other rasters are
   resampled to match the 30m DEM grid. This is the default for most experiments.

2. **LULC-first (10m)**: Uses Impact Observatory LULC as the reference grid. Produces
   higher-resolution outputs but with significantly larger file sizes and processing time.

### Internal Library: `climateai.geolately`

The following imports from `climateai.geolately` are used in `extractRasterData.py`:

```python
from climateai.geolately.db_utils import Geospatial_DB
from climateai.geolately.raster_utils import clip_raster_to_vector, mosaic_and_fn, resample_raster_to_raster
```

**Usage of each function**:

| Function | Purpose | How It Is Used |
|----------|---------|----------------|
| `Geospatial_DB(enable_s3=True)` | Instantiates a database client for querying assets from ClimateAi's geospatial catalog | Called once at initialization to connect to the internal asset catalog |
| `geo_db.query_asset_catalog(geojson_pth, product, start_date, end_date)` | Queries the catalog for raster tiles intersecting a given geometry | Used to find HAND, SOIL, NASADEM, IO_LULC, and OPERA_DSWX_S1 tiles for each watershed; returns a DataFrame with URIs |
| `mosaic_and_fn(input_filelist, output_pth, fn, dtype)` | Combines multiple raster tiles into a single mosaic using an aggregation function | Used to merge adjacent tiles (e.g., `fn="max"` for HAND, `fn="mean"` for DEM) |
| `clip_raster_to_vector(gd_raster, gpd_shp, out_pth, crop, alltouched, crs)` | Clips a raster to a vector polygon boundary | Used to crop all rasters to the watershed polygon extent |
| `resample_raster_to_raster(gd_raster, ref_raster, interp, out_pth)` | Resamples one raster to match another raster's grid (resolution and extent) | Used to align LULC, soil, and HAND rasters to the reference grid |

### Key Functions in `extractRasterData.py`

| Function | Purpose |
|----------|---------|
| `run_complete_workflow()` | Top-level entry point; orchestrates the full extraction pipeline |
| `extract_raster_data_for_polygon()` | Master function; coordinates all extraction steps for a single watershed |
| `derive_dem_features()` | Calculates elevation anomalies at multiple window sizes from the DEM |
| `derive_lulc_features()` | Computes modal LULC class in sliding windows and built area ratios |
| `query_and_process_hand()` | Queries and processes HAND (Height Above Nearest Drainage) data |
| `query_and_process_soil_features()` | Queries and processes SoilGrids 2.0 features at multiple depths |
| `process_opera_dswx_to_tiff()` | Processes OPERA DSWx-S1 water extent time series into multi-band GeoTIFF |

### Raster Products and Resolutions

| Raster | Product | Native Resolution | Source | Catalog Product Key |
|--------|---------|-------------------|--------|---------------------|
| DEM | NASADEM | 30m | NASA Earthdata | `NASADEM` |
| HAND | COPDEM-derived | ~30m | HydroSHEDS | `HAND` |
| LULC | Impact Observatory | 10m | Esri / Impact Observatory | `IO_LULC` |
| Soil | SoilGrids 2.0 | 250m | ISRIC | `SOIL` |
| Water Extent | OPERA DSWx-S1 | ~30m | NASA Earthdata | `OPERA_DSWX_S1` |

### Derived Features

**From DEM (NASADEM)**:

| Feature | Description |
|---------|-------------|
| Elevation | Raw elevation values |
| Elevation anomaly (standard) | Deviation from local mean at window sizes [3, 5, 7, 9, 15, 17, 19, 31, 33, 35] |
| Elevation anomaly (inverse) | Negative of standard anomaly (highlights depressions) |
| Elevation anomaly (relative) | Normalized anomaly relative to local range |
| Upslope area ratios | Fraction of upslope contributing area at multiple scales |

**From LULC (Impact Observatory)**:

| Feature | Description |
|---------|-------------|
| Modal LULC class | Most common land cover class in windows of size [3, 9, 27, 81] pixels |
| Built area ratio | Fraction of built/impervious pixels in windows of size [3, 9, 27] pixels |

### Output Format

The final output is a multi-band GeoTIFF with:
- One band per feature (DEM derivatives, HAND, LULC features, soil properties)
- All bands aligned to the same grid (resolution and extent)
- CRS matching the reference raster (typically EPSG:4326)
- Stored at: `{training_folder}/rasters/`

---

## How to Replicate Without Internal Dependencies

External users can replicate the `extractRasterData.py` functionality using standard
open-source tools. The pipeline consists of five stages:

### Stage 1: Acquire Raw Rasters

Download raster tiles from public sources for your watershed extent:

- **NASADEM**: NASA Earthdata (<https://www.earthdata.nasa.gov/>)
- **HAND**: HydroSHEDS (<https://www.hydrosheds.org/>)
- **LULC**: Impact Observatory via Esri Living Atlas or Planetary Computer
- **SoilGrids**: ISRIC WCS service (<https://soilgrids.org/>)
- **OPERA DSWx-S1**: NASA Earthdata

### Stage 2: Mosaic Tiles

If your watershed spans multiple tiles, mosaic them using GDAL:

```bash
gdal_merge.py -o mosaic.tif -of GTiff tile1.tif tile2.tif tile3.tif
```

Or in Python with `rasterio`:

```python
from rasterio.merge import merge
import rasterio

datasets = [rasterio.open(f) for f in tile_files]
mosaic, transform = merge(datasets)
```

### Stage 3: Clip to Watershed Boundary

Clip each raster to the watershed polygon:

```bash
gdalwarp -cutline watershed.gpkg -crop_to_cutline -of GTiff input.tif clipped.tif
```

Or in Python:

```python
from rasterio.mask import mask
import geopandas as gpd

watershed = gpd.read_file("watershed.gpkg")
with rasterio.open("input.tif") as src:
    out_image, out_transform = mask(src, watershed.geometry, crop=True)
```

### Stage 4: Resample to Common Grid

Align all rasters to the reference grid (DEM or LULC):

```bash
gdalwarp -tr 0.00027778 0.00027778 -r bilinear -te xmin ymin xmax ymax input.tif resampled.tif
```

Use nearest-neighbor interpolation (`-r near`) for categorical data (LULC) and
bilinear (`-r bilinear`) for continuous data (soil, HAND).

### Stage 5: Derive Features

Compute derived features using NumPy and SciPy:

```python
import numpy as np
from scipy.ndimage import uniform_filter

# Elevation anomaly at window size w
def elevation_anomaly(dem, w):
    local_mean = uniform_filter(dem, size=w)
    return dem - local_mean

# Modal LULC class at window size w
def modal_lulc(lulc, w):
    from scipy.ndimage import generic_filter
    from scipy.stats import mode
    def local_mode(values):
        return mode(values, keepdims=False).mode
    return generic_filter(lulc, local_mode, size=w)

# Built area ratio at window size w
def built_ratio(lulc, w, built_class=7):
    kernel = np.ones((w, w))
    built_mask = (lulc == built_class).astype(float)
    return uniform_filter(built_mask, size=w)
```

### Stage 6: Stack into Multi-Band GeoTIFF

Combine all features into a single output file:

```python
import rasterio
import numpy as np

bands = [dem, hand, slope, aspect, *anomalies, *lulc_features, *soil_bands]
profile = reference_profile.copy()
profile.update(count=len(bands), dtype='float32')

with rasterio.open("features.tif", "w", **profile) as dst:
    for i, band in enumerate(bands, start=1):
        dst.write(band.astype(np.float32), i)
```

---

## Summary

The exclusion of `extractRasterData.py` does not prevent reproduction of results.
All source datasets are publicly available, and the processing steps (mosaicking,
clipping, resampling, feature derivation) can be implemented with GDAL, rasterio,
NumPy, and SciPy. The descriptions above provide sufficient detail to reconstruct
equivalent feature stacks. Pre-processed raster datasets may also be available upon
request to the corresponding author.
