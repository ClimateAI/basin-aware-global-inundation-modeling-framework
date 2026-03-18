# Streamflow Prediction

Streamflow prediction component for the inundation modeling framework (Paper Section 2.2). This module runs a pre-trained LSTM-FiLM streamflow model and integrates its predictions into the training data pipeline.

## Files

| File | Description |
|------|-------------|
| `runStreamflowPrediction.py` | Runs the pre-trained LSTM-FiLM streamflow model to generate daily streamflow predictions |
| `processAllStreamflowDataForTraining.py` | Processes streamflow predictions and integrates them into the inundation training data |

## LSTM-FiLM Streamflow Model

The streamflow model is trained separately and is **not included** in this repository -- only the inference code is provided.

Key details:

- **Architecture**: LSTM with Feature-wise Linear Modulation (FiLM) conditioning
- **Training data**: Caravan database (>2,000 gauged watersheds worldwide)
- **Inputs**: ERA5 meteorological forcings + HydroATLAS static watershed attributes
- **Output**: Daily streamflow predictions in mm/day, converted to km^3/day
- **Spatial scales**: Predictions are generated at both the subwatershed and upstream river basin scales

## Integration with Inundation Models

Streamflow predictions are used as dynamic temporal features for inundation prediction. The `processAllStreamflowDataForTraining.py` script:

1. Loads raw streamflow predictions for each watershed
2. Computes rolling-window aggregations (configurable via `timeseries.streamflow.rolling_windows` in the preprocessing config)
3. Merges streamflow features with the pixel-level training data

Both subwatershed-scale and river-basin-scale streamflow can be included as features, controlled by the `include_subwatershed` and `include_river_basin` flags in the preprocessing config.
