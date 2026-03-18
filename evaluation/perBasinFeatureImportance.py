"""
perBasinFeatureImportance.py - Per-Basin Feature Importance Analysis

Breaks down feature importance by basin to show which features matter where,
complementing the aggregated analysis in featureImportanceAnalyzer.ipynb.

Produces:
  - per_basin_feature_importance.csv: Mean importance per (basin, feature) with ranks
  - feature_universality_top{N}.csv: How many basins each feature appears in top-N
  - feature_universality_top{N}.png/pdf: Horizontal barplot of feature universality
"""

import os
import re
import tempfile
from typing import List, Tuple

import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────
# Basin lookup
# ──────────────────────────────────────────────────────────────────────

BASIN_LOOKUP = {
    "Lat_10.7875_Lon_0.7479":    "Togo",
    "Lat_48.1747_Lon_23.3978":   "Ukraine",
    "Lat_53.6583_Lon_-1.1398":   "United Kingdom",
    "Lat_-16.5646_Lon_46.7857":  "Madagascar",
    "Lat_-1.8038_Lon_33.3857":   "Uganda",
    "Lat_40.9437_Lon_24.7669":   "Greece",
    "Lat_27.2981_Lon_68.1875":   "Pakistan",
    "Lat_41.9275_Lon_-1.3792":   "Spain",
}

# The 8 study locations (lat/lon strings as used in S3 folder names)
SELECTED_LOCATIONS = [
    {"lat": "10.7875",  "lon": "0.7479"},     # EMSR470 - Togo
    {"lat": "48.1747",  "lon": "23.3978"},    # EMSR444 - Ukraine
    {"lat": "53.6583",  "lon": "-1.1398"},    # EMSR407 - United Kingdom
    {"lat": "-16.5646", "lon": "46.7857"},    # EMSR424 - Madagascar
    {"lat": "-1.8038",  "lon": "33.3857"},    # EMSR438 - Uganda
    {"lat": "40.9437",  "lon": "24.7669"},    # EMSR292 - Greece
    {"lat": "27.2981",  "lon": "68.1875"},    # EMSR629 - Pakistan
    {"lat": "41.9275",  "lon": "-1.3792"},    # EMSR279 - Spain
]

# Only the 5 model types used in the paper
ALLOWED_ASSESS_FOLDERS = {
    "assessGLMModel",
    "assessRandomForestModel",
    "assessUNetModel",
    "assessTabNetModel",
    "assessXGBoostModel",
}

# Meta-features to exclude
EXCLUDE_FEATURES = [
    "static_features",
    "spatial_features",
    "temporal_features",
    "FiLM_conditioning",
    "interaction_features",
]


def extract_basin_name(training_folder: str) -> str:
    """Extract basin name from a training folder path/name.

    Parses 'trainingFolderFor_Lat_X_Lon_Y' and maps to country name
    via BASIN_LOOKUP.

    Args:
        training_folder: S3 URI or folder name containing Lat_X_Lon_Y

    Returns:
        Country name string, or the raw Lat_Lon key if not in lookup.
    """
    folder_name = training_folder.rstrip("/").split("/")[-1]
    match = re.search(r"Lat_([-\d.]+)_Lon_([-\d.]+)", folder_name)
    if not match:
        return folder_name
    key = f"Lat_{match.group(1)}_Lon_{match.group(2)}"
    return BASIN_LOOKUP.get(key, key)


# ──────────────────────────────────────────────────────────────────────
# S3 data loading (same pattern as featureImportanceAnalyzer /
# Figures.ipynb, restricted to 8 study basins and 5 model types)
# ──────────────────────────────────────────────────────────────────────

def _build_training_folder_uris(bucket: str, base_prefix: str) -> List[str]:
    """Build S3 URIs for the 8 study-basin training folders."""
    base_prefix = base_prefix.rstrip("/")
    uris = []
    for loc in SELECTED_LOCATIONS:
        folder = f"trainingFolderFor_Lat_{loc['lat']}_Lon_{loc['lon']}"
        uris.append(f"s3://{bucket}/{base_prefix}/{folder}")
    return uris


def find_assessment_subfolders(training_folder: str) -> List[str]:
    """Find allowed assess* subfolders within a training folder."""
    bucket, prefix = training_folder.replace("s3://", "").split("/", 1)
    s3_client = boto3.client("s3")
    assessment_folders = []

    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/", Delimiter="/"):
        if "CommonPrefixes" not in page:
            continue
        for prefix_obj in page["CommonPrefixes"]:
            subfolder_prefix = prefix_obj["Prefix"]
            subfolder_name = subfolder_prefix.rstrip("/").split("/")[-1]
            if subfolder_name in ALLOWED_ASSESS_FOLDERS:
                full_uri = f"s3://{bucket}/{subfolder_prefix.rstrip('/')}"
                assessment_folders.append(full_uri)
    return assessment_folders


def find_feature_importance_csvs(assessment_folder: str) -> List[str]:
    """Find feature_importance CSV files at the top level of an assessment folder."""
    bucket, prefix = assessment_folder.replace("s3://", "").split("/", 1)
    prefix = prefix.rstrip("/")
    s3_client = boto3.client("s3")
    csv_files = []

    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        if "Contents" not in page:
            continue
        for obj in page["Contents"]:
            key = obj["Key"]
            filename = os.path.basename(key)
            parent = os.path.dirname(key)
            # Only top-level files
            if parent != prefix:
                continue
            if filename.endswith("feature_importance.csv") or filename.endswith("feature_importances.csv"):
                csv_files.append(f"s3://{bucket}/{key}")
    return csv_files


def load_and_validate_csv(csv_uri: str) -> pd.DataFrame:
    """Load a feature importance CSV from S3, normalize importance to sum=1."""
    try:
        s3_client = boto3.client("s3")
        bucket, key = csv_uri.replace("s3://", "").split("/", 1)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            temp_path = tmp.name
        s3_client.download_file(bucket, key, temp_path)
        df = pd.read_csv(temp_path)
        os.remove(temp_path)

        if "feature" not in df.columns or "importance" not in df.columns:
            print(f"  Warning: Skipping {os.path.basename(csv_uri)}: missing required columns")
            return None

        total = df["importance"].sum()
        df["importance_normalized"] = df["importance"] / total if total > 0 else 0.0
        return df

    except Exception as e:
        print(f"  Warning: Error loading {os.path.basename(csv_uri)}: {e}")
        return None


def aggregate_feature_importances(
    s3_base_uri: str = "s3://climate-ai-data-science-datasets/arrakis-data/floodOutputs/",
) -> pd.DataFrame:
    """Load and aggregate feature importances for all 8 basins x 5 models.

    Returns:
        DataFrame with columns: feature, importance_normalized, model_id, training_folder
    """
    bucket = s3_base_uri.replace("s3://", "").split("/")[0]
    base_prefix = "/".join(s3_base_uri.replace("s3://", "").split("/")[1:])

    training_folders = _build_training_folder_uris(bucket, base_prefix)
    print(f"Processing {len(training_folders)} training folders...")

    all_importances = []
    model_count = 0

    for training_folder in training_folders:
        folder_name = training_folder.split("/")[-1]
        basin = extract_basin_name(folder_name)
        print(f"\n  {basin} ({folder_name})")

        assessment_folders = find_assessment_subfolders(training_folder)
        if not assessment_folders:
            print("    No assessment folders found")
            continue

        for assess_folder in assessment_folders:
            assess_name = assess_folder.split("/")[-1]
            csv_files = find_feature_importance_csvs(assess_folder)
            if not csv_files:
                continue

            for csv_uri in csv_files:
                df = load_and_validate_csv(csv_uri)
                if df is None:
                    continue
                df["model_id"] = f"{folder_name}_{assess_name}"
                df["training_folder"] = folder_name
                all_importances.append(
                    df[["feature", "importance_normalized", "model_id", "training_folder"]]
                )
                model_count += 1
                print(f"    {assess_name}: {len(df)} features")

    if not all_importances:
        print("No valid feature importance files found")
        return pd.DataFrame()

    combined = pd.concat(all_importances, ignore_index=True)
    combined = combined[~combined["feature"].isin(EXCLUDE_FEATURES)]
    print(f"\nLoaded {model_count} model runs, {combined['feature'].nunique()} unique features")
    return combined


# ──────────────────────────────────────────────────────────────────────
# Core analysis
# ──────────────────────────────────────────────────────────────────────

def compute_per_basin_importance(
    raw_df: pd.DataFrame,
    top_n: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-basin feature importance and feature universality.

    Args:
        raw_df: Aggregated DataFrame (feature, importance_normalized, model_id, training_folder)
        top_n: Number of top features per basin

    Returns:
        per_basin_df: Full per-basin importance table
            Columns: basin, feature, mean_importance, std_importance, n_models, rank
        universality_df: Feature universality counts
            Columns: feature, n_basins_top_n, basins
    """
    # Map training_folder -> basin name
    df = raw_df.copy()
    df["basin"] = df["training_folder"].apply(extract_basin_name)

    # Mean/std of importance across models within each basin
    grouped = (
        df.groupby(["basin", "feature"])["importance_normalized"]
        .agg(mean_importance="mean", std_importance="std", n_models="count")
        .reset_index()
    )
    grouped["std_importance"] = grouped["std_importance"].fillna(0.0)

    # Rank features within each basin (1 = most important)
    grouped["rank"] = grouped.groupby("basin")["mean_importance"].rank(
        ascending=False, method="min"
    ).astype(int)

    per_basin_df = grouped.sort_values(["basin", "rank"])

    # Universality: for each basin, take top-N features; count how many basins each appears in
    top_per_basin = grouped[grouped["rank"] <= top_n]

    universality = (
        top_per_basin.groupby("feature")
        .agg(
            n_basins_top_n=("basin", "count"),
            basins=("basin", lambda x: ",".join(sorted(x))),
        )
        .reset_index()
        .sort_values("n_basins_top_n", ascending=False)
    )

    return per_basin_df, universality


# ──────────────────────────────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────────────────────────────

def plot_feature_universality(
    universality_df: pd.DataFrame,
    output_path: str,
    top_n: int = 5,
) -> None:
    """Horizontal barplot showing how many basins each feature appears in top-N.

    Args:
        universality_df: DataFrame with columns feature, n_basins_top_n, basins
        output_path: Path (local or S3) to save the figure (without extension)
        top_n: The top-N value used to compute universality
    """
    df = universality_df.sort_values("n_basins_top_n", ascending=True).reset_index(drop=True)
    n_features = len(df)

    fig_height = max(4, 0.4 * n_features)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    bars = ax.barh(
        df["feature"],
        df["n_basins_top_n"],
        color="#4878A8",
        edgecolor="white",
        linewidth=0.5,
    )


    ax.set_xlabel(f"Number of basins (out of {len(BASIN_LOOKUP)})", fontsize=11)
    ax.set_title(
        f"Feature Universality: Top {top_n} Features Across {len(BASIN_LOOKUP)} Study Basins",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax.set_xticks(range(1, len(BASIN_LOOKUP) + 1))
    ax.set_xlim(0, len(BASIN_LOOKUP) + 0.5)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)

    plt.tight_layout()

    # Save locally first, then upload to S3 if needed
    if output_path.startswith("s3://"):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            png_path = tmp.name
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            pdf_path = tmp.name

        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close()

        s3_client = boto3.client("s3")
        for local, suffix in [(png_path, ".png"), (pdf_path, ".pdf")]:
            bucket, key = output_path.replace("s3://", "").split("/", 1)
            s3_client.upload_file(local, bucket, key.rsplit(".", 1)[0] + suffix if "." in key else key + suffix)
            os.remove(local)
        print(f"Saved figure to S3: {output_path} (.png and .pdf)")
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        base = output_path.rsplit(".", 1)[0] if "." in output_path else output_path
        plt.savefig(base + ".png", dpi=300, bbox_inches="tight")
        plt.savefig(base + ".pdf", bbox_inches="tight")
        plt.close()
        print(f"Saved figure: {base}.png and {base}.pdf")


# ──────────────────────────────────────────────────────────────────────
# Main driver
# ──────────────────────────────────────────────────────────────────────

def run_per_basin_analysis(
    s3_base_uri: str = "s3://climate-ai-data-science-datasets/arrakis-data/floodOutputs/",
    output_dir: str = "./output",
    top_n: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Full pipeline: load data, compute per-basin importance, save outputs.

    Args:
        s3_base_uri: S3 URI containing training folders
        output_dir: Local directory for CSV and figure outputs
        top_n: Number of top features per basin for universality analysis

    Returns:
        (per_basin_df, universality_df)
    """
    # 1. Load raw feature importance from S3
    raw_df = aggregate_feature_importances(s3_base_uri)
    if raw_df.empty:
        print("No data loaded — aborting.")
        return pd.DataFrame(), pd.DataFrame()

    # 2. Compute per-basin importance
    per_basin_df, universality_df = compute_per_basin_importance(raw_df, top_n=top_n)

    # 3. Save outputs
    os.makedirs(output_dir, exist_ok=True)

    per_basin_path = os.path.join(output_dir, "per_basin_feature_importance.csv")
    per_basin_df.to_csv(per_basin_path, index=False)
    print(f"\nSaved: {per_basin_path}  ({len(per_basin_df)} rows)")

    universality_path = os.path.join(output_dir, f"feature_universality_top{top_n}.csv")
    universality_df.to_csv(universality_path, index=False)
    print(f"Saved: {universality_path}  ({len(universality_df)} rows)")

    fig_path = os.path.join(output_dir, f"feature_universality_top{top_n}.png")
    plot_feature_universality(universality_df, fig_path, top_n=top_n)

    # 4. Print summary
    print(f"\n{'='*60}")
    print(f"PER-BASIN FEATURE IMPORTANCE SUMMARY (top {top_n})")
    print(f"{'='*60}")
    for basin in sorted(per_basin_df["basin"].unique()):
        top = per_basin_df[per_basin_df["basin"] == basin].head(top_n)
        features = ", ".join(top["feature"].values)
        print(f"  {basin:20s}: {features}")

    print(f"\nMost universal features (in top {top_n} for most basins):")
    for _, row in universality_df.head(5).iterrows():
        print(f"  {row['feature']:30s}  {int(row['n_basins_top_n'])}/{len(BASIN_LOOKUP)} basins")

    return per_basin_df, universality_df


if __name__ == "__main__":
    run_per_basin_analysis()
