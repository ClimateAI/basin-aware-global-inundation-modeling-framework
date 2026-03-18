# Evaluation

Model evaluation and validation methodology (Paper Section 3). This directory contains scripts for cross-model comparison, out-of-basin transfer testing, extreme event validation, and feature importance analysis.

## Files

| File | Description |
|------|-------------|
| `assessMetricsFromAllModels.py` | Cross-validated metric comparison across all architectures (generates Fig 5) |
| `assessFinalModels.ipynb` | Final model assessment notebook |
| `outOfBasinTransferTesting.py` | Out-of-basin transfer learning experiments (generates Fig 7) |
| `sturmComparator.py` | STURM-Flood extreme event validation (generates Fig 8) |
| `sturmFloodStitcher.py` | Stitches STURM flood map tiles into continuous mosaics |
| `sturmStitcher.py` | General STURM data stitching utilities |
| `featureImportanceAnalyzer.ipynb` | Feature importance analysis (generates Table 1) |

## Metrics

The following metrics are computed for all models:

- **MCC** (Matthews Correlation Coefficient) -- primary evaluation metric, robust to class imbalance
- **F1 Score** -- harmonic mean of precision and recall
- **Precision** -- fraction of predicted positives that are true positives
- **Recall** -- fraction of actual positives correctly identified
- **Accuracy** -- overall classification accuracy

## Cross-Validation Strategy

Models are evaluated using **5-fold spatial cross-validation**. Folds are defined at the watershed level to prevent spatial data leakage -- all pixels from a given watershed appear in the same fold. This ensures that evaluation measures true generalization to unseen watersheds rather than spatial interpolation within known watersheds.

## Validation Datasets

- **OPERA DSWx-S1**: SAR-based surface water extent used for standard cross-validated evaluation
- **STURM-Flood**: Independent extreme event validation dataset used to assess model performance during high-impact flood events (`sturmComparator.py`)
