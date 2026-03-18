# Paper-to-Code Mapping

Maps every figure, table, and major section of the paper to the corresponding code
in this repository.

## Paper Title

**An Assessment of Empirical Machine Learning Frameworks for Surface Water Inundation Prediction**

---

## Figures

| Figure | Description | Code File | Notes |
|--------|-------------|-----------|-------|
| Fig 1 | Study area / framework overview | `figures/Figures.ipynb` | Schematic diagram of the modeling framework and study basin locations |
| Fig 2 | Data pipeline architecture | `figures/Figures.ipynb` | Visualization of the end-to-end data processing and feature extraction pipeline |
| Fig 3 | Model architecture comparison | `figures/Figures.ipynb` | Architecture diagrams for all six model types (GLM through U-Net-FiLM) |
| Fig 4 | Feature importance analysis | `figures/Figures.ipynb`, `evaluation/featureImportanceAnalyzer.ipynb` | SHAP values and permutation importance plots across model architectures |
| Fig 5 | Model comparison metrics | `figures/Figures.ipynb`, `evaluation/assessMetricsFromAllModels.py` | Cross-validated performance metrics (MCC, F1, precision, recall) across basins |
| Fig 6 | Spatial prediction maps | `figures/Figures.ipynb` | Example inundation prediction maps showing spatial agreement with OPERA DSWx |
| Fig 7 | Transfer learning results | `figures/Figures.ipynb`, `evaluation/outOfBasinTransferTesting.py` | Out-of-basin transfer testing performance across all basin pairs |
| Fig 8 | STURM extreme event validation | `figures/Figures.ipynb`, `evaluation/sturmComparator.py` | Validation against independent extreme flood observations from STURM-Flood |

## Tables

| Table | Description | Code File | Notes |
|-------|-------------|-----------|-------|
| Table 1 | Feature importance rankings | `evaluation/featureImportanceAnalyzer.ipynb` | Top-ranked features per model architecture, highlighting dominance of derived LULC features |

## Paper Sections to Code

| Section | Title | Primary Code | Description |
|---------|-------|-------------|-------------|
| 2.1 | Data Pipeline | `data_pipeline/processAllTrainingData.py`, `data_pipeline/extractClimateData.py`, `data_pipeline/delineateWatersheds.py` | Watershed delineation, climate data extraction, and training data assembly |
| 2.1 | Raster Processing | Excluded from repository | Uses internal `climateai.geolately` library; see `docs/INTERNAL_DEPENDENCIES.md` for replication guidance |
| 2.2 | Streamflow Prediction | `streamflow/runStreamflowPrediction.py` | LSTM-FiLM streamflow model inference for generating streamflow features |
| 2.3.1 | Feature Engineering | `data_pipeline/feature_processor.py`, `data_pipeline/processDataToParquet.py` | Tabular feature construction from raw rasters and climate data |
| 2.3.2 | GLM | `models/glm/glmFloods.py` | Regularized logistic regression baseline |
| 2.3.3 | Random Forest | `models/random_forest/randomForestFloods.py` | 460-estimator ensemble with max_depth=30 |
| 2.3.4 | XGBoost | `models/xgboost/xgboostFloods.py` and variants | Best-performing model; includes ablation variants |
| 2.3.5 | TabNet | `models/tabnet/tabnetFloods.py` | Attention-based deep tabular model |
| 2.3.6 | MLP-FiLM | `models/mlp_film/mlpFilmFloods.py` | Multi-layer perceptron with Feature-wise Linear Modulation |
| 2.3.7 | U-Net-FiLM | `models/unet_film/unetFilmFloods.py` | Convolutional architecture with FiLM conditioning for spatial predictions |
| 3.1 | Cross-Validation | `evaluation/assessMetricsFromAllModels.py` | Aggregates and compares metrics across all model architectures and basins |
| 3.2 | Feature Ablation | `models/xgboost/xgboostTraditionalFloods.py`, `models/xgboost/xgboostWeatherFloods.py` | XGBoost trained on restricted feature subsets to test H1 |
| 3.3 | Transfer Learning | `evaluation/outOfBasinTransferTesting.py` | Cross-basin generalization experiments to test H3 |
| 3.4 | Extreme Events (STURM) | `evaluation/sturmComparator.py`, `evaluation/sturmFloodStitcher.py`, `evaluation/sturmStitcher.py` | Independent validation against STURM-Flood extreme event dataset |

## XGBoost Feature Ablation Variants

The following XGBoost variants support the feature ablation analysis in Section 3.2:

| Variant | Code File | Feature Set |
|---------|-----------|-------------|
| Full (baseline) | `models/xgboost/xgboostFloods.py` | All features |
| Traditional only | `models/xgboost/xgboostTraditionalFloods.py` | HAND, elevation, streamflow (standard operational features) |
| Weather only | `models/xgboost/xgboostWeatherFloods.py` | Meteorological forcing variables only |
| Noisy features | `models/xgboost/xgboostNoisyFloods.py` | Full features with injected noise for robustness testing |
| Multi-objective | `models/xgboost/xgboostMultiLearnFloods.py` | Full features with multi-objective learning |

## Study Basins

The eight basins used in the paper, with corresponding EMSR event identifiers:

| Basin | EMSR ID | Flood Type |
|-------|---------|------------|
| Togo | EMSR279 | Flash flood |
| Ukraine | EMSR292 | Riverine flood |
| United Kingdom | EMSR407 | Riverine flood |
| Madagascar | EMSR424 | Riverine flood |
| Uganda | EMSR438 | Riverine flood |
| Greece | EMSR444 | Riverine flood |
| Pakistan | EMSR470 | Riverine flood |
| Spain | EMSR629 | Coastal flood |
