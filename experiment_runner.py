"""
experiment_runner.py - Config-driven flood inundation experiments

This module provides a standardized interface for running flood inundation experiments
using YAML configuration files for preprocessing and model training.

Usage:
    from experiment_runner import run_experiment, run_preprocessing, run_training

    # Run full experiment
    result = run_experiment("asheville")

    # Run preprocessing only
    prep_result = run_preprocessing("asheville")

    # Run training only
    train_result = run_training("asheville")
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Optional, Any
from dataclasses import dataclass, field


# ============================================================================
# Configuration Loading
# ============================================================================

def get_config_dir() -> Path:
    """Get the configs directory path."""
    return Path(__file__).parent / "configs"


def load_config(config_type: str, location: str) -> Dict:
    """
    Load YAML config for preprocessing or training.

    Args:
        config_type: "preprocessing" or "training"
        location: Location name (e.g., "asheville")

    Returns:
        Parsed YAML config as dictionary
    """
    config_path = get_config_dir() / config_type / f"{location}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}\n"
            f"Create a config file at: configs/{config_type}/{location}.yaml"
        )

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def get_training_folder(location: str) -> str:
    """
    Get S3 training folder path from location name.

    Args:
        location: Location name from config

    Returns:
        S3 path to training folder
    """
    config = load_config("preprocessing", location)
    loc = config['location']
    # Use watershed center coordinates if available (may differ from seed point)
    lat = f"{loc.get('watershed_latitude', loc['latitude']):.4f}"
    lon = f"{loc.get('watershed_longitude', loc['longitude']):.4f}"

    return (
        f"s3://climate-ai-data-science-datasets/arrakis-data/floodOutputs/"
        f"trainingFolderFor_Lat_{lat}_Lon_{lon}"
    )


def get_parquet_path(location: str) -> str:
    """Get S3 path to parquet file for a location."""
    training_folder = get_training_folder(location)
    return f"{training_folder}/postProcessedTable/flood_training.parquet"


# ============================================================================
# Default Configuration Values
# ============================================================================

DEFAULT_PREPROCESSING = {
    "watershed": {
        "n_neighbors": 5,
        "level": 12
    },
    "dswx": {
        "enabled": True,
        "start_date": "2024-09-01",
        "end_date": None
    },
    "resolution": {
        "type": "DEM"
    },
    "features": {
        "dem": {
            "enabled": True,
            "elevation": True,
            "anomaly_windows": [3, 7, 15, 31],
            "anomaly_inverse_windows": [5, 9, 17, 33],
            "anomaly_relative_windows": [7, 19, 35]
        },
        "hand": {"enabled": True},
        "lulc": {
            "enabled": True,
            "modal_windows": [3, 9, 27, 81],
            "built_area_windows": [3, 9, 27]
        },
        "soil": {
            "enabled": True,
            "variables": [
                "CLAY_0_TO_5CM", "CLAY_30_TO_60CM",
                "SAND_5_TO_15CM", "SAND_60_TO_100CM",
                "SILT_15_TO_30CM", "SILT_100_TO_200CM"
            ]
        }
    },
    "timeseries": {
        "streamflow": {
            "enabled": True,
            "include_subwatershed": True,
            "include_river_basin": True,
            "rolling_windows": [2, 4, 8, 16, 32]
        },
        "climate": {
            "enabled": True,
            "variables": ["t2m", "tp", "ssrd"],
            "rolling_windows": [3, 9]
        }
    }
}

DEFAULT_TRAINING = {
    "model": {"type": "xgboost"},
    "xgboost": {
        "n_estimators": 320,
        "max_depth": 8,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "tune_hyperparameters": False,
        "n_tuning_iterations": 20
    },
    "training": {
        "n_folds": 5,
        "seed": 42,
        "use_adaptive_sampling": True,
        "min_target_rate": 0.05,
        "max_target_rate": 0.50,
        "max_pixels_per_watershed": 200000
    }
}


def merge_config(user_config: Dict, defaults: Dict) -> Dict:
    """Deep merge user config with defaults."""
    result = defaults.copy()

    for key, value in user_config.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_config(value, result[key])
        else:
            result[key] = value

    return result


# ============================================================================
# Preprocessing Pipeline
# ============================================================================

def run_preprocessing(location: str, skip_existing: bool = False) -> Dict:
    """
    Run data preprocessing for a location.

    Args:
        location: Location name (must have config at configs/preprocessing/{location}.yaml)
        skip_existing: If True, skip if training folder exists

    Returns:
        Preprocessing results dictionary
    """
    from processAllTrainingData import define_all_watersheds_in_basin
    from processDataToParquet import build_flood_training_parquet_v3

    # Load and merge config
    user_config = load_config("preprocessing", location)
    config = merge_config(user_config, DEFAULT_PREPROCESSING)

    loc = config["location"]
    ws = config["watershed"]
    dswx = config["dswx"]
    res = config["resolution"]

    print("=" * 70)
    print(f"PREPROCESSING: {location.upper()}")
    print("=" * 70)
    print(f"Location: ({loc['latitude']}, {loc['longitude']})")
    print(f"Neighbors: {ws['n_neighbors']}")
    print(f"Resolution: {res['type']}")
    print()

    # Step 1: Run watershed processing and feature extraction
    print("Step 1: Processing watersheds and extracting features...")
    prep_result = define_all_watersheds_in_basin(
        latitude=loc["latitude"],
        longitude=loc["longitude"],
        n_neighbors=ws["n_neighbors"],
        level=ws.get("level", 12),
        include_dswx=dswx["enabled"],
        dswx_start_date=dswx["start_date"],
        dswx_end_date=dswx["end_date"],
        reference_raster_type=res["type"],
        skip_existing=skip_existing,
        parallel_processing=False
    )

    if prep_result.get("status") == "exists" and skip_existing:
        print("Training folder exists, skipping to parquet build...")

    # Step 2: Build parquet file
    print("\nStep 2: Building training parquet...")
    # Use actual watershed folder coordinates (may differ from user input)
    lat_str = prep_result.get('latitude_folder', f"{loc['latitude']:.4f}")
    lon_str = prep_result.get('longitude_folder', f"{loc['longitude']:.4f}")

    parquet_result = build_flood_training_parquet_v3(
        base_lat_4=lat_str,
        base_lon_4=lon_str,
        include_pixel_coords=True,
        gdal_quiet=True
    )

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"Training folder: {get_training_folder(location)}")
    print(f"Parquet file: {parquet_result}")

    return {
        "status": "success",
        "location": location,
        "training_folder": get_training_folder(location),
        "parquet_path": parquet_result,
        "watersheds_processed": prep_result.get("successful", 0),
        "config": config
    }


# ============================================================================
# Model Training Pipeline
# ============================================================================

def run_training(location: str) -> Dict:
    """
    Run model training for a location.

    Args:
        location: Location name (must have config at configs/training/{location}.yaml)

    Returns:
        Training results dictionary
    """
    # Load and merge config
    user_config = load_config("training", location)
    config = merge_config(user_config, DEFAULT_TRAINING)

    model_type = config["model"]["type"]
    training_folder = get_training_folder(location)
    parquet_path = get_parquet_path(location)

    print("=" * 70)
    print(f"TRAINING: {location.upper()}")
    print("=" * 70)
    print(f"Model: {model_type}")
    print(f"Training folder: {training_folder}")
    print()

    # Select and configure model
    if model_type == "xgboost":
        result = _train_xgboost(parquet_path, training_folder, config)
    elif model_type == "xgboost_traditional":
        result = _train_xgboost_traditional(parquet_path, training_folder, config)
    elif model_type == "xgboost_weather":
        result = _train_xgboost_weather(parquet_path, training_folder, config)
    elif model_type == "random_forest":
        result = _train_random_forest(parquet_path, training_folder, config)
    elif model_type == "mlp_film":
        result = _train_mlp_film(parquet_path, training_folder, config)
    elif model_type == "tabnet":
        result = _train_tabnet(parquet_path, training_folder, config)
    elif model_type == "glm":
        result = _train_glm(parquet_path, training_folder, config)
    else:
        raise ValueError(
            f"Unknown model type: {model_type}\n"
            f"Valid options: xgboost, xgboost_traditional, xgboost_weather, "
            f"random_forest, mlp_film, tabnet, glm"
        )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    return result


def _train_xgboost(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train XGBoost model with full feature set."""
    from xgboostFloods import train_xgboost_flood_model, XGBoostConfig

    xgb_config = config.get("xgboost", {})
    train_config = config.get("training", {})

    model_config = XGBoostConfig(
        n_estimators=xgb_config.get("n_estimators", 320),
        max_depth=xgb_config.get("max_depth", 8),
        learning_rate=xgb_config.get("learning_rate", 0.1),
        subsample=xgb_config.get("subsample", 0.8),
        colsample_bytree=xgb_config.get("colsample_bytree", 0.8),
        min_child_weight=xgb_config.get("min_child_weight", 3),
        gamma=xgb_config.get("gamma", 0.1),
        reg_alpha=xgb_config.get("reg_alpha", 0.05),
        reg_lambda=xgb_config.get("reg_lambda", 1.0),
        tune_hyperparameters=xgb_config.get("tune_hyperparameters", False),
        n_tuning_iterations=xgb_config.get("n_tuning_iterations", 20),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42),
        force_test_ws=train_config.get("force_test_ws", None),
        use_adaptive_sampling=train_config.get("use_adaptive_sampling", True),
        min_target_rate=train_config.get("min_target_rate", 0.05),
        max_target_rate=train_config.get("max_target_rate", 0.50),
        max_pixels_per_watershed=train_config.get("max_pixels_per_watershed", 200000)
    )

    result = train_xgboost_flood_model(
        parquet_uri=parquet_path,
        training_folder=training_folder,
        config=model_config
    )

    return {
        "status": "success",
        "model_type": "xgboost",
        "model_path": f"{training_folder}/modelXGBoost/xgb_model.pkl",
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold"),
        "top_features": result.get("feature_importance", {}).head(10).to_dict() if hasattr(result.get("feature_importance", {}), 'head') else {}
    }


def _train_xgboost_traditional(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train XGBoost with traditional features only (HAND, elevation, streamflow)."""
    from xgboostTraditionalFloods import train_xgboost_flood_model, XGBoostConfig

    xgb_config = config.get("xgboost", {})
    train_config = config.get("training", {})

    model_config = XGBoostConfig(
        n_estimators=xgb_config.get("n_estimators", 320),
        max_depth=xgb_config.get("max_depth", 8),
        learning_rate=xgb_config.get("learning_rate", 0.1),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    result = train_xgboost_flood_model(
        parquet_uri=parquet_path,
        training_folder=training_folder,
        config=model_config
    )

    return {
        "status": "success",
        "model_type": "xgboost_traditional",
        "model_path": f"{training_folder}/modelXGBoostTraditional/xgb_model.pkl",
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


def _train_xgboost_weather(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train XGBoost without streamflow features."""
    from xgboostWeatherFloods import train_xgboost_flood_model, XGBoostConfig

    xgb_config = config.get("xgboost", {})
    train_config = config.get("training", {})

    model_config = XGBoostConfig(
        n_estimators=xgb_config.get("n_estimators", 320),
        max_depth=xgb_config.get("max_depth", 8),
        learning_rate=xgb_config.get("learning_rate", 0.1),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    result = train_xgboost_flood_model(
        parquet_uri=parquet_path,
        training_folder=training_folder,
        config=model_config
    )

    return {
        "status": "success",
        "model_type": "xgboost_weather",
        "model_path": f"{training_folder}/modelXGBoostWeather/xgb_model.pkl",
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


def _train_random_forest(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train Random Forest model."""
    from randomForestFloods import train_random_forest_flood_model, RandomForestConfig

    rf_config = config.get("random_forest", {})
    train_config = config.get("training", {})

    model_config = RandomForestConfig(
        n_estimators=rf_config.get("n_estimators", 460),
        max_depth=rf_config.get("max_depth", 30),
        min_samples_split=rf_config.get("min_samples_split", 3),
        max_features=rf_config.get("max_features", 0.7),
        tune_hyperparameters=rf_config.get("tune_hyperparameters", False),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    save_path = f"{training_folder}/modelRandomForest/rf_model.pkl"

    result = train_random_forest_flood_model(
        parquet_uri=parquet_path,
        config=model_config,
        save_path=save_path
    )

    return {
        "status": "success",
        "model_type": "random_forest",
        "model_path": save_path,
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


def _train_mlp_film(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train MLP+FiLM neural network model."""
    from mlpFilmFloods import train_mlp_flood_model, MLPConfig

    mlp_config = config.get("mlp_film", {})
    train_config = config.get("training", {})

    model_config = MLPConfig(
        hidden_dims=mlp_config.get("hidden_dims", [256, 128, 64]),
        dropout=mlp_config.get("dropout", 0.3),
        epochs=mlp_config.get("epochs", 30),
        batch_size=mlp_config.get("batch_size", 512),
        learning_rate=mlp_config.get("learning_rate", 0.001),
        use_film=mlp_config.get("use_film", True),
        focal_loss=mlp_config.get("focal_loss", True),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    save_path = f"{training_folder}/modelMLPFiLM/mlp_model.pkl"

    result = train_mlp_flood_model(
        parquet_uri=parquet_path,
        config=model_config,
        save_path=save_path
    )

    return {
        "status": "success",
        "model_type": "mlp_film",
        "model_path": save_path,
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


def _train_tabnet(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train TabNet model."""
    from tabnetFloods import train_tabnet_flood_model, TabNetConfig

    tabnet_config = config.get("tabnet", {})
    train_config = config.get("training", {})

    model_config = TabNetConfig(
        n_d=tabnet_config.get("n_d", 64),
        n_a=tabnet_config.get("n_a", 64),
        n_steps=tabnet_config.get("n_steps", 5),
        epochs=tabnet_config.get("epochs", 50),
        batch_size=tabnet_config.get("batch_size", 2048),
        learning_rate=tabnet_config.get("learning_rate", 0.02),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    save_path = f"{training_folder}/modelTabNet/tabnet_model.pkl"

    result = train_tabnet_flood_model(
        parquet_uri=parquet_path,
        config=model_config,
        save_path=save_path
    )

    return {
        "status": "success",
        "model_type": "tabnet",
        "model_path": save_path,
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


def _train_glm(parquet_path: str, training_folder: str, config: Dict) -> Dict:
    """Train GLM (regularized logistic regression) model."""
    from glmFloods import train_glm_flood_model, GLMConfig

    glm_config = config.get("glm", {})
    train_config = config.get("training", {})

    model_config = GLMConfig(
        penalty=glm_config.get("penalty", "l1"),
        C=glm_config.get("C", 0.006),
        solver=glm_config.get("solver", "saga"),
        max_iter=glm_config.get("max_iter", 2000),
        n_folds=train_config.get("n_folds", 5),
        seed=train_config.get("seed", 42)
    )

    save_path = f"{training_folder}/modelGLM/glm_model.pkl"

    result = train_glm_flood_model(
        parquet_uri=parquet_path,
        config=model_config,
        save_path=save_path
    )

    return {
        "status": "success",
        "model_type": "glm",
        "model_path": save_path,
        "metrics": result.get("metrics_summary", {}),
        "threshold": result.get("threshold")
    }


# ============================================================================
# Full Experiment Pipeline
# ============================================================================

def run_experiment(location: str, skip_existing: bool = False) -> Dict:
    """
    Run full experiment pipeline (preprocessing + training).

    Args:
        location: Location name (must have configs at configs/preprocessing/{location}.yaml
                  and configs/training/{location}.yaml)
        skip_existing: If True, skip preprocessing if training folder exists

    Returns:
        Combined results dictionary
    """
    print("=" * 70)
    print(f"RUNNING FULL EXPERIMENT: {location.upper()}")
    print("=" * 70)
    print()

    # Run preprocessing
    prep_result = run_preprocessing(location, skip_existing=skip_existing)

    print()

    # Run training
    train_result = run_training(location)

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Location: {location}")
    print(f"Watersheds processed: {prep_result.get('watersheds_processed', 'N/A')}")
    print(f"Model: {train_result.get('model_type', 'N/A')}")

    test_metrics = train_result.get("metrics", {}).get("test", {})
    if test_metrics:
        print(f"Test MCC: {test_metrics.get('mcc', 'N/A'):.4f}")
        print(f"Test F1: {test_metrics.get('f1', 'N/A'):.4f}")

    return {
        "status": "success",
        "location": location,
        "preprocessing": prep_result,
        "training": train_result
    }


# ============================================================================
# Utility Functions
# ============================================================================

def list_locations() -> Dict[str, list]:
    """List all configured locations."""
    config_dir = get_config_dir()

    preprocessing = []
    training = []

    prep_dir = config_dir / "preprocessing"
    train_dir = config_dir / "training"

    if prep_dir.exists():
        preprocessing = [f.stem for f in prep_dir.glob("*.yaml")]

    if train_dir.exists():
        training = [f.stem for f in train_dir.glob("*.yaml")]

    return {
        "preprocessing": sorted(preprocessing),
        "training": sorted(training),
        "ready_for_experiment": sorted(set(preprocessing) & set(training))
    }


def create_config_template(location: str, config_type: str = "both") -> None:
    """
    Create config template files for a new location.

    Args:
        location: Location name
        config_type: "preprocessing", "training", or "both"
    """
    config_dir = get_config_dir()

    if config_type in ("preprocessing", "both"):
        prep_path = config_dir / "preprocessing" / f"{location}.yaml"
        if not prep_path.exists():
            prep_path.parent.mkdir(parents=True, exist_ok=True)
            with open(prep_path, "w") as f:
                yaml.dump({
                    "location": {
                        "name": location,
                        "latitude": 0.0,
                        "longitude": 0.0
                    }
                }, f, default_flow_style=False)
            print(f"Created: {prep_path}")
            print("  Edit latitude/longitude before running")

    if config_type in ("training", "both"):
        train_path = config_dir / "training" / f"{location}.yaml"
        if not train_path.exists():
            train_path.parent.mkdir(parents=True, exist_ok=True)
            with open(train_path, "w") as f:
                yaml.dump({
                    "location": {"name": location},
                    "model": {"type": "xgboost"}
                }, f, default_flow_style=False)
            print(f"Created: {train_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python experiment_runner.py <location> [--preprocess-only | --train-only]")
        print()
        print("Configured locations:")
        locations = list_locations()
        for loc in locations.get("ready_for_experiment", []):
            print(f"  - {loc}")
        sys.exit(1)

    location = sys.argv[1]

    if "--preprocess-only" in sys.argv:
        run_preprocessing(location)
    elif "--train-only" in sys.argv:
        run_training(location)
    else:
        run_experiment(location)
