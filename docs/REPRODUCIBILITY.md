# Reproducibility Guide

Step-by-step instructions for reproducing all results presented in the paper.

---

## Prerequisites

- **Python**: 3.9 or later
- **conda**: Required for GDAL installation
- **AWS CLI**: Configured with appropriate credentials (for S3 data access)
- **Disk space**: Approximately 50 GB per basin for raw and processed data
- **GPU** (optional): Recommended for U-Net-FiLM and TabNet training; not required for tree-based models

## Environment Setup

### 1. Create conda environment with GDAL

```bash
conda create -n flood-inundation python=3.9 gdal -c conda-forge
conda activate flood-inundation
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

Key dependencies include: xgboost, pytorch-lightning, geopandas, rasterio, xarray,
boto3, optuna, scikit-learn, shap, and matplotlib.

### 3. Configure AWS credentials

```bash
aws configure
```

Ensure you have read access to `s3://climate-ai-data-science-datasets/arrakis-data/`.
External users without S3 access should follow the data pipeline to generate
equivalent datasets from public sources (see `docs/DATA_ACCESS.md`).

---

## Step-by-Step Reproduction

### Step 1: Data Preparation

For each of the 8 study basins, run the preprocessing pipeline to extract watershed
boundaries, climate data, raster features, and OPERA DSWx water extent labels.

**Option A: Config-driven (recommended)**

```python
from experiment_runner import run_preprocessing

# Run for each basin (example: Togo)
run_preprocessing("togo")
```

**Option B: Direct API call**

```python
from data_pipeline.processAllTrainingData import define_all_watersheds_in_basin

result = define_all_watersheds_in_basin(
    latitude=6.1725,         # Basin seed latitude
    longitude=1.2314,        # Basin seed longitude
    n_neighbors=5,           # Number of neighboring watersheds
    include_dswx=True,       # Include OPERA DSWx labels
    dswx_start_date='2024-01-01',
    reference_raster_type='DEM',
    parallel_processing=False
)
```

**What this produces** (per watershed):
- `watershedBoundaries/` -- HydroBASINS Level 12 polygons (GeoPackage)
- `climateData/` -- ERA5 daily meteorological time series (CSV)
- `rasters/` -- Multi-band GeoTIFF feature stacks
- `floodMaps/` -- OPERA DSWx-S1 water extent time series

**Important note on raster processing**: The raster extraction step uses
`extractRasterData.py`, which depends on the internal `climateai.geolately` library
and is excluded from this repository. See `docs/INTERNAL_DEPENDENCIES.md` for
detailed instructions on replicating this step with standard open-source tools.
Pre-processed rasters are available upon request.

### Step 2: Feature Engineering

Convert raw spatial data into the tabular feature format required by the models.

```
1. Convert raw data to parquet format:
   data_pipeline/processDataToParquet.py

2. Engineer tabular features (temporal aggregations, spatial statistics):
   data_pipeline/feature_processor.py

3. Add streamflow predictions as input features:
   streamflow/processAllStreamflowDataForTraining.py
```

The feature engineering pipeline produces a single parquet file per basin containing
all pixels, all time steps, and all features in tabular form.

### Step 3: Model Training

Train each of the six model architectures on each basin.

**Option A: Config-driven**

```python
from experiment_runner import run_training

# Train XGBoost (default) for a basin
run_training("togo")
```

To train a different architecture, modify the training config:

```yaml
# configs/training/togo.yaml
location:
  name: "togo"
model:
  type: "random_forest"  # or: xgboost, glm, tabnet, mlp_film, unet_film
```

**Option B: Notebook-based**

Each model architecture has a dedicated runbook notebook:

| Architecture | Notebook |
|-------------|----------|
| GLM | `models/glm/runGlmFloods.ipynb` |
| Random Forest | `models/random_forest/runRandomForestFloods.ipynb` |
| XGBoost | `models/xgboost/runXgboostFloods.ipynb` |
| TabNet | `models/tabnet/runTabnetFloods.ipynb` |
| MLP-FiLM | `models/mlp_film/runMlpFilmFloods.ipynb` |
| U-Net-FiLM | `models/unet_film/runUnetFilmFloods.ipynb` |

For each notebook:
1. Set the training folder path to the appropriate basin
2. Run all cells sequentially
3. Model artifacts and metrics are saved to the training folder

**XGBoost feature ablation variants** (Section 3.2):

| Variant | Notebook / Script |
|---------|-------------------|
| Traditional features only | `models/xgboost/runXgboostTraditionalFloods.ipynb` |
| Weather features only | `models/xgboost/runXgboostWeatherFloods.ipynb` |
| Noisy features | `models/xgboost/runXgboostNoisyFloods.ipynb` |
| Multi-objective | `models/xgboost/runXgboostMultiLearnFloods.ipynb` |

### Step 4: Evaluation

Run the evaluation scripts to generate the metrics, comparisons, and analyses
presented in the paper.

**4a. Cross-validated metrics (Section 3.1, Figure 5)**

```bash
python evaluation/assessMetricsFromAllModels.py
```

Aggregates performance metrics (MCC, F1, precision, recall) across all model
architectures and basins.

**4b. Feature importance analysis (Section 3.2, Figure 4, Table 1)**

Open and run:
```
evaluation/featureImportanceAnalyzer.ipynb
```

Computes SHAP values and permutation importance rankings for each model architecture.

**4c. Transfer learning evaluation (Section 3.3, Figure 7)**

```bash
python evaluation/outOfBasinTransferTesting.py
```

Evaluates cross-basin generalization by training on each basin and testing on all
others.

**4d. STURM extreme event validation (Section 3.4, Figure 8)**

```bash
python evaluation/sturmComparator.py
```

Supporting scripts for stitching STURM flood maps:
```bash
python evaluation/sturmFloodStitcher.py
python evaluation/sturmStitcher.py
```

### Step 5: Figure Generation

Regenerate all paper figures (Figures 1-8):

1. Open `figures/Figures.ipynb`
2. Ensure all model training and evaluation outputs are available
3. Run all cells sequentially
4. Figures are rendered inline and can be exported to publication-quality formats

---

## Processing Time Estimates

| Stage | Time per Basin | Notes |
|-------|---------------|-------|
| Data preparation | ~30 minutes | Includes watershed delineation, climate extraction, raster processing, DSWx |
| Feature engineering | ~10 minutes | Parquet conversion and tabular feature construction |
| GLM training | ~2 minutes | Fast convergence |
| Random Forest training | ~10 minutes | 460 estimators |
| XGBoost training | ~5 minutes | GPU acceleration available |
| TabNet training | ~30 minutes | GPU recommended |
| MLP-FiLM training | ~30 minutes | GPU recommended |
| U-Net-FiLM training | ~60 minutes | GPU required for practical training times |
| Evaluation scripts | ~15 minutes | All architectures and basins |
| Figure generation | ~5 minutes | Requires all prior outputs |

**Full reproduction** (8 basins, 6 architectures, all evaluations): approximately
24-48 hours depending on hardware.

---

## Known Limitations

1. **`extractRasterData.py` is excluded**: This file depends on the internal
   `climateai.geolately` library and cannot be distributed publicly. See
   `docs/INTERNAL_DEPENDENCIES.md` for detailed replication instructions using
   GDAL, rasterio, and standard Python libraries.

2. **Streamflow model trained separately**: The LSTM-FiLM streamflow model was
   trained on the Caravan database (>2000 gauged watersheds) as a separate project.
   Pre-computed streamflow predictions are used as input features. The streamflow
   model code and training data are outside the scope of this repository.

3. **STURM-Flood validation data**: The STURM-Flood extreme event dataset must be
   obtained independently from its original source. It is not redistributed with
   this repository.

4. **OPERA DSWx-S1 temporal coverage**: OPERA DSWx-S1 data availability begins in
   2023. Earlier flood events cannot be used as training labels with this product.

5. **S3 data access**: Internal S3 paths require ClimateAi credentials. External
   users should generate equivalent datasets from public sources following the
   data pipeline.

---

## Verification Checklist

After completing all steps, verify reproduction by checking:

- [ ] All 8 basins have complete training data folders
- [ ] Each basin has trained models for all 6 architectures
- [ ] Cross-validated MCC values are within 0.01 of reported values
- [ ] Feature importance rankings match Table 1 (top-5 features per architecture)
- [ ] Transfer learning matrix matches Figure 7 patterns
- [ ] STURM validation metrics match Figure 8
- [ ] All 8 figures render without errors
