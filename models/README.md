# Model Architectures

Implementations of six machine learning architectures evaluated for surface water inundation prediction (Paper Section 2.3). Each model directory contains a Python training script and a Jupyter notebook for execution.

## Architecture Summary

| Model | Type | Section | Directory | Training Script | Execution Notebook |
|-------|------|---------|-----------|-----------------|-------------------|
| GLM | Baseline | 2.3.2 | `glm/` | `glmFloods.py` | `runGlmFloods.ipynb` |
| Random Forest | Tree ensemble | 2.3.3 | `random_forest/` | `randomForestFloods.py` | `runRandomForestFloods.ipynb` |
| XGBoost | Tree ensemble | 2.3.4 | `xgboost/` | `xgboostFloods.py` | `runXgboostFloods.ipynb` |
| TabNet | Deep tabular | 2.3.5 | `tabnet/` | `tabnetFloods.py` | `runTabnetFloods.ipynb` |
| MLP-FiLM | Neural network | 2.3.6 | `mlp_film/` | `mlpFilmFloods.py` | `runMlpFilmFloods.ipynb` |
| U-Net-FiLM | CNN | 2.3.7 | `unet_film/` | `unetFilmFloods.py` | `runUnetFilmFloods.ipynb` |

## Key Findings

- **XGBoost and Random Forest consistently outperform** more complex architectures (U-Net, TabNet, MLP-FiLM)
- Feature engineering is more important than model complexity
- Standard operational features (HAND, elevation, streamflow) are neither sufficient nor necessary for accurate prediction
- Models show conservative bias during extreme events (higher precision, lower recall)

## XGBoost Ablation Variants

The `xgboost/` directory contains additional ablation variants used to evaluate feature set contributions:

| File | Description |
|------|-------------|
| `xgboostFloods.py` | Full feature set (baseline) |
| `xgboostTraditionalFloods.py` | Traditional features only (elevation, HAND, streamflow) |
| `xgboostWeatherFloods.py` | Weather features only (no streamflow) |
| `xgboostNoisyFloods.py` | 25% noise injection for robustness testing |
| `xgboostMultiLearnFloods.py` | Multi-objective learning |

Each variant has a corresponding execution notebook (`run*.ipynb`).

## Usage

The recommended approach is through the config-driven workflow via `experiment_runner.py`:

```python
from experiment_runner import run_training

# Train XGBoost (default) for a location
run_training("asheville")
```

Select a different model by setting `model.type` in the training config:

```yaml
# configs/training/asheville.yaml
model:
  type: "random_forest"   # xgboost, xgboost_traditional, xgboost_weather,
                           # random_forest, mlp_film, tabnet, glm
```

Alternatively, run models directly via the execution notebooks in each model directory. Hyperparameters for all architectures are defined in the training config files (see `configs/README.md`).
