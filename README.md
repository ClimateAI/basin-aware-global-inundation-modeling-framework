# A Basin-Aware Global Framework for Computationally Efficient Surface Water Inundation Prediction

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**Arik M. Tashie\*, Isaac D. Gerg, Evan Koester, Carlos D. Hoyos, Eduardo Galindo, David J. Farnham**

ClimateAi | \*Corresponding author: arik@climate.ai

**Keywords**: Inundation, Flood, Forecasting, Machine Learning, Bias

---

## Abstract

This work systematically evaluates six machine learning architectures across eight geographically diverse basins for surface water inundation prediction. We assess three hypotheses regarding basin-aware training for regional bias mitigation, generalization from non-extreme to extreme flood events, and the relative importance of hydrologically meaningful feature engineering versus model complexity. Our results demonstrate that tree-based ensembles with rich hydrometeorological features consistently outperform more complex deep learning architectures, and that features commonly used in operational flood forecasting -- basin-scale streamflow, height above nearest drainage, and elevation -- are neither sufficient nor necessary for reliable inundation prediction.

## Key Findings

- **Feature engineering outweighs model complexity.** Hydrologically informed feature engineering is consistently more critical to model skill than increased architectural complexity. Tree-based ensembles (XGBoost, Random Forest) outperform more complex models (U-Net, TabNet, MLP-FiLM).
- **Standard operational features are neither sufficient nor necessary.** Basin-scale streamflow, HAND, and elevation -- features central to many operational flood forecasting systems -- do not drive model performance on their own.
- **Qualified generalization to extreme events.** Models trained exclusively on non-extreme events produce directionally correct and hydrologically plausible predictions for extreme flood scenarios, though with conservative bias (higher precision, lower recall).
- **Basin-aware training mitigates regional bias, but transferability is limited.** Basin-centric calibration reduces biases from global geospatial datasets, while cross-basin transfer learning shows limited skill, underscoring the need for per-basin calibration.

## Repository Structure

```
basin-aware-global-inundation-modeling-framework/
|
|-- configs/                          # Experiment configuration files
|   |-- preprocessing/                #   Basin-specific data preparation configs (Section 2.1)
|   |   |-- togo.yaml
|   |   |-- ukraine.yaml
|   |   |-- ...
|   +-- training/                     #   Model training configs (Section 2.3)
|       |-- togo.yaml
|       |-- ukraine.yaml
|       +-- ...
|
|-- data_pipeline/                    # Training data preparation (Section 2.1)
|   |-- processAllTrainingData.py     #   Main orchestration pipeline
|   |-- processDataToParquet.py       #   Raster-to-tabular conversion
|   |-- delineateWatersheds.py        #   HydroBASINS watershed delineation
|   |-- extractClimateData.py         #   ERA5 climate variable extraction
|   |-- feature_processor.py          #   Tabular feature engineering (Section 2.2)
|   |-- flood_data_container.py       #   Unified data container class
|   +-- coordinate_utils.py           #   Coordinate formatting utilities
|
|-- models/                           # Model implementations (Section 2.3)
|   |-- glm/                          #   Regularized logistic regression (Section 2.3.2)
|   |-- random_forest/                #   Random Forest ensemble (Section 2.3.3)
|   |-- xgboost/                      #   XGBoost + ablation variants (Section 2.3.4)
|   |-- tabnet/                       #   TabNet attention network (Section 2.3.5)
|   |-- mlp_film/                     #   MLP with FiLM conditioning (Section 2.3.6)
|   +-- unet_film/                    #   U-Net with FiLM conditioning (Section 2.3.7)
|
|-- evaluation/                       # Model evaluation and analysis (Section 3)
|   |-- assessFinalModels.ipynb       #   Cross-basin model comparison (Section 3.1)
|   |-- assessMetricsFromAllModels.py #   Metric aggregation across architectures
|   |-- featureImportanceAnalyzer.ipynb#  Feature importance and ablation (Section 3.2)
|   |-- outOfBasinTransferTesting.py  #   Transfer learning experiments (Section 3.3)
|   |-- sturmComparator.py            #   STURM-Flood extreme event validation (Section 3.4)
|   |-- sturmFloodStitcher.py         #   STURM flood map assembly
|   +-- sturmStitcher.py              #   STURM reference map stitching
|
|-- figures/                          # Figure generation (paper figures)
|   +-- Figures.ipynb                 #   All publication figures
|
|-- publicity/                        # Outreach visuals accompanying the paper
|   |-- i5-build.py                   #   Builds the "I5" hero image: label-noise robustness (Section 3.2, Fig 6)
|   +-- i5-hero.png                   #   Rendered hero image
|
|-- streamflow/                       # Streamflow prediction interface (Section 2.2)
|   |-- processAllStreamflowDataForTraining.py
|   +-- runStreamflowPrediction.py
|
|-- utils/                            # Shared utilities
|   +-- visualization.py              #   Plotting and map visualization
|
|-- experiment_runner.py              # Config-driven experiment orchestration
|-- requirements.txt                  # Python dependencies
|-- LICENSE                           # Apache 2.0
+-- CITATION.cff                      # Citation metadata
```

## Study Basins

| # | EMSR ID | Country        | Flood Type | Latitude  | Longitude |
|---|---------|----------------|------------|-----------|-----------|
| 1 | EMSR470 | Togo           | Flash      |  10.7875  |    0.7479 |
| 2 | EMSR444 | Ukraine        | Riverine   |  48.1747  |   23.3978 |
| 3 | EMSR407 | United Kingdom | Flash      |  53.6583  |   -1.1398 |
| 4 | EMSR424 | Madagascar     | Riverine   | -16.5646  |   46.7857 |
| 5 | EMSR438 | Uganda         | Coastal    |  -1.8038  |   33.3857 |
| 6 | EMSR292 | Greece         | Flash      |  40.9437  |   24.7669 |
| 7 | EMSR629 | Pakistan       | Riverine   |  27.2981  |   68.1875 |
| 8 | EMSR279 | Spain          | Riverine   |  41.9275  |   -1.3792 |

## Model Architectures

| Model      | Type                        | Paper Section | Key Details                              |
|------------|-----------------------------|---------------|------------------------------------------|
| GLM        | Baseline                    | Section 2.3.2 | Regularized logistic regression          |
| Random Forest | Tree ensemble            | Section 2.3.3 | 460 estimators, max_depth=30             |
| **XGBoost**   | **Tree ensemble (best performer)** | **Section 2.3.4** | **+ ablation variants (traditional, weather, noisy, multi-learn)** |
| TabNet     | Deep tabular                | Section 2.3.5 | Attention-based feature selection         |
| MLP-FiLM   | Neural network              | Section 2.3.6 | FiLM conditioning on temporal features   |
| U-Net-FiLM | CNN                         | Section 2.3.7 | Spatial predictions with FiLM            |

## Installation

GDAL must be installed via conda before installing the remaining Python dependencies.

```bash
# Create and activate a conda environment
conda create -n flood-inundation python=3.10
conda activate flood-inundation

# Install GDAL (required -- must be installed via conda)
conda install -c conda-forge gdal

# Install remaining Python dependencies
pip install -r requirements.txt
```

## Quick Start

The config-driven experiment runner provides a single entry point for data preparation and model training. To train XGBoost on one basin (e.g., Togo):

```python
from experiment_runner import run_experiment

# Run full pipeline: preprocessing + training
result = run_experiment("togo")

# Inspect test metrics
print(f"Test MCC: {result['training']['metrics_summary']['test']['mcc']:.4f}")
```

To run preprocessing and training as separate steps:

```python
from experiment_runner import run_preprocessing, run_training

# Step 1: Prepare training data (watershed delineation, feature extraction, flood maps)
run_preprocessing("togo")

# Step 2: Train model using prepared data
result = run_training("togo")
```

Configuration files for each basin are located in `configs/preprocessing/` and `configs/training/`. See the YAML files for the full set of configurable parameters including feature selection, model hyperparameters, and training settings.

## Data Sources

| Dataset | Description | Resolution | Usage |
|---------|-------------|------------|-------|
| [OPERA DSWx-S1](https://www.jpl.nasa.gov/go/opera) | SAR-based surface water extent | 30 m | Training labels |
| [ERA5](https://cds.climate.copernicus.eu/) | Historical meteorological reanalysis | 0.25 deg | Dynamic forcing |
| [NASADEM](https://doi.org/10.5067/MEaSUREs/NASADEM/NASADEM_HGT.001) | Digital elevation model | 30 m | Terrain features |
| [COPDEM](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model) | Copernicus DEM / HAND | 30 m | Height above nearest drainage |
| [SoilGrids 2.0](https://soilgrids.org/) | Global soil property maps | 250 m | Soil texture features |
| [HydroBASINS](https://www.hydrosheds.org/products/hydrobasins) | Global watershed boundaries | Level 12 | Watershed delineation |
| [Impact Observatory LULC](https://www.impactobservatory.com/) | Land use / land cover | 10 m | Land cover features |
| [STURM-Flood](https://zenodo.org/records/13311987) | Extreme event flood extent maps | 30 m | Out-of-sample validation |

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{tashie2026inundation,
  title   = {A Basin-Aware Global Framework for Computationally Efficient
             Surface Water Inundation Prediction},
  author  = {Tashie, Arik M. and Gerg, Isaac D. and Koester, Evan and Hoyos, Carlos D. and Galindo, Eduardo and Farnham, David J.},
  year    = {2026},
  journal = {},
  note    = {Manuscript in preparation}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 ClimateAi.
