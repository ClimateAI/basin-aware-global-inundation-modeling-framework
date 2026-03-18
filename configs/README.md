# Configuration Files

This directory contains YAML configuration files that define preprocessing and training parameters for each study location. The config-driven workflow is orchestrated by `experiment_runner.py` in the repository root.

## Directory Structure

```
configs/
├── preprocessing/   # Data preparation configs (watershed selection, feature extraction)
└── training/        # Model training configs (architecture, hyperparameters)
```

## Locations

Configs are provided for all 11 study locations: 8 basins from the paper and 3 additional operational sites.

### Paper Study Basins

| Location | Config Name | EMSR Event | Flood Type |
|----------|-------------|------------|------------|
| Togo | `togo` | EMSR470 | Flash flood |
| Ukraine | `ukraine` | EMSR444 | Riverine flood |
| United Kingdom | `united_kingdom` | EMSR407 | Riverine flood |
| Madagascar | `madagascar` | EMSR424 | Riverine flood |
| Uganda | `uganda` | EMSR438 | Riverine flood |
| Greece | `greece` | EMSR292 | Riverine flood |
| Pakistan | `pakistan` | EMSR629 | Riverine flood |
| Spain | `spain` | EMSR279 | Coastal flood |

### Additional Locations

| Location | Config Name | Notes |
|----------|-------------|-------|
| Asheville, NC | `asheville` | Operational deployment site |
| Chapel Hill, NC | `chapel_hill` | Operational deployment site |
| Tuscaloosa, AL | `tuscaloosa` | Operational deployment site |

## Preprocessing Config Schema

File: `preprocessing/{location}.yaml`

```yaml
# Required - Location identification
location:
  name: "location_name"          # Human-readable name (used as folder identifier)
  latitude: 35.6185              # Seed watershed latitude
  longitude: -82.6336            # Seed watershed longitude

# Optional - Watershed selection
watershed:
  n_neighbors: 5                 # Number of neighboring watersheds (total = n_neighbors + 1)
  level: 12                      # BasinATLAS hierarchy level (1-12, default 12)

# Optional - OPERA DSWx ground truth data
dswx:
  enabled: true                  # Whether to process DSWx water extent time series
  start_date: "2024-09-01"      # Start date for DSWx query (YYYY-MM-DD)
  end_date: null                 # End date (null = today)

# Optional - Reference resolution
resolution:
  type: "DEM"                    # "DEM" (30m) or "LULC" (10m)

# Optional - Physical features configuration
features:
  dem:
    enabled: true
    elevation: true                              # Base elevation
    anomaly_windows: [3, 7, 15, 31]              # Elevation anomaly window sizes
    anomaly_inverse_windows: [5, 9, 17, 33]      # Inverse elevation anomaly windows
    anomaly_relative_windows: [7, 19, 35]        # Relative elevation anomaly windows
  hand:
    enabled: true                                # Height Above Nearest Drainage
  lulc:
    enabled: true
    modal_windows: [3, 9, 27, 81]               # Modal LULC smoothing windows
    built_area_windows: [3, 9, 27]               # Built area ratio windows
  soil:
    enabled: true
    variables:                                   # SoilGrids 2.0 variables
      - "CLAY_0_TO_5CM"
      - "CLAY_30_TO_60CM"
      - "SAND_5_TO_15CM"
      - "SAND_60_TO_100CM"
      - "SILT_15_TO_30CM"
      - "SILT_100_TO_200CM"

# Optional - Time series features configuration
timeseries:
  streamflow:
    enabled: true
    include_subwatershed: true                   # Local watershed streamflow
    include_river_basin: true                    # Basin-scale streamflow
    rolling_windows: [2, 4, 8, 16, 32]          # Rolling mean aggregation (days)
  climate:
    enabled: true
    variables:
      - "t2m"                                    # 2-meter temperature
      - "tp"                                     # Total precipitation
      - "ssrd"                                   # Surface solar radiation downwards
    rolling_windows: [3, 9]                      # Rolling mean aggregation (days)
```

## Training Config Schema

File: `training/{location}.yaml`

```yaml
# Required - Location identification (must match preprocessing config)
location:
  name: "location_name"

# Optional - Model selection
model:
  type: "xgboost"               # Options: xgboost, xgboost_traditional, xgboost_weather,
                                 #          random_forest, mlp_film, tabnet, glm

# Model-specific hyperparameters (only the block matching model.type is used)
xgboost:
  n_estimators: 320
  max_depth: 8
  learning_rate: 0.1
  subsample: 0.8
  colsample_bytree: 0.8
  min_child_weight: 3
  gamma: 0.1
  reg_alpha: 0.05
  reg_lambda: 1.0
  tune_hyperparameters: false
  n_tuning_iterations: 20

random_forest:
  n_estimators: 460
  max_depth: 30
  min_samples_split: 3
  max_features: 0.7
  tune_hyperparameters: false

mlp_film:
  hidden_dims: [256, 128, 64]
  dropout: 0.3
  epochs: 30
  batch_size: 512
  learning_rate: 0.001
  use_film: true
  focal_loss: true

tabnet:
  n_d: 64
  n_a: 64
  n_steps: 5
  epochs: 50
  batch_size: 2048
  learning_rate: 0.02

glm:
  penalty: "l1"
  C: 0.006
  solver: "saga"
  max_iter: 2000

# Training configuration (applies to all models)
training:
  n_folds: 5
  seed: 42
  use_adaptive_sampling: true
  min_target_rate: 0.05
  max_target_rate: 0.50
  max_pixels_per_watershed: 200000
```

## Adding a New Location

1. Create a preprocessing config at `preprocessing/{name}.yaml` with at minimum the `location` block (name, latitude, longitude). All other fields have sensible defaults.

2. Create a training config at `training/{name}.yaml` with the `location.name` field matching the preprocessing config. Defaults to XGBoost with the standard hyperparameters shown above.

3. Run the experiment:

```python
from experiment_runner import run_experiment

result = run_experiment("name")
```

Or run preprocessing and training separately:

```python
from experiment_runner import run_preprocessing, run_training

run_preprocessing("name")
run_training("name")
```
