import os
import io
import boto3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

def assessTestMetricsForAllModels(latitude: str, longitude: str, 
                                  s3_bucket: str = "climate-ai-data-science-datasets",
                                  base_path: str = "arrakis-data/floodOutputs") -> Dict[str, str]:
    """
    Extract and visualize test metrics for all model architectures at a specific location.
    
    Args:
        latitude: Latitude string (e.g., "23.6810")
        longitude: Longitude string (e.g., "90.6627")
        s3_bucket: S3 bucket name
        base_path: Base path in bucket
    
    Returns:
        Dictionary of saved plot paths
    """
    
    # Initialize S3 client
    s3_client = boto3.client('s3')
    
    # Format coordinates
    watershed_id = f"Lat_{latitude}_Lon_{longitude}"
    training_folder = f"{base_path}/trainingFolderFor_{watershed_id}"
    
    # Define model configurations
    models = {
        'GLM': {
            'folder': 'assessGLMModel',
            'file': f'glm_per_date_metrics_{watershed_id}.csv',
            'color': '#1f77b4'  # Blue
        },
        'MLP': {
            'folder': 'assessMLPModel', 
            'file': f'mlp_per_date_metrics_{watershed_id}.csv',
            'color': '#ff7f0e'  # Orange
        },
        'Random Forest': {
            'folder': 'assessRandomForestModel',
            'file': f'randomforest_per_date_metrics_{watershed_id}.csv',
            'color': '#2ca02c'  # Green
        },
        'TabNet': {
            'folder': 'assessTabNetModel',
            'file': f'tabnet_per_date_metrics_{watershed_id}.csv',
            'color': '#d62728'  # Red
        },
        'U-Net': {
            'folder': 'assessUNetModel',
            'file': f'unet_per_date_metrics_{watershed_id}.csv',
            'color': '#9467bd'  # Purple
        },
        'XGBoost': {
            'folder': 'assessXGBoostModel',
            'file': f'xgboost_per_date_metrics_{watershed_id}.csv',
            'color': '#8c564b'  # Brown
        },
        'XGBoostMultiLearn': {
            'folder': 'assessXGBoostMultiLearnModel',
            'file': f'xgboostmultilearn_per_date_metrics_{watershed_id}.csv',
            'color': '#d5a6bd'  # Brown
        }
    }
    
    # Load all model data
    model_data = {}
    available_models = []
    
    print(f"Loading metrics for watershed {watershed_id}...")
    
    for model_name, config in models.items():
        s3_path = f"{training_folder}/{config['folder']}/{config['file']}"
        try:
            obj = s3_client.get_object(Bucket=s3_bucket, Key=s3_path)
            df = pd.read_csv(io.BytesIO(obj['Body'].read()))
            model_data[model_name] = df
            available_models.append(model_name)
            print(f"  ✓ Loaded {model_name}: {len(df)} dates")
        except s3_client.exceptions.NoSuchKey:
            print(f"  ✗ {model_name} metrics not found at {s3_path}")
        except Exception as e:
            print(f"  ✗ Error loading {model_name}: {str(e)}")
    
    if not available_models:
        raise ValueError(f"No model metrics found for watershed {watershed_id}")
    
    # Define metrics to plot (excluding date and fraction columns)
    metrics = ['F1', 'Accuracy', 'Precision', 'Recall', 'ROC_AUC', 
               'PR_AUC', 'Kappa', 'MCC', 'actual_pos_frac', 'pred_pos_frac']
    
    # Output folder
    output_folder = f"{training_folder}/allModelsTestAnalysis"
    saved_plots = {}
    
    print(f"\nGenerating boxplots for {len(metrics)} metrics...")
    
    for metric in metrics:
        # Prepare data for boxplot
        plot_data = []
        labels = []
        colors = []
        positions = []
        
        for i, model_name in enumerate(available_models):
            df = model_data[model_name]
            if metric in df.columns:
                # Remove NaN values
                values = df[metric].dropna()
                if len(values) > 0:
                    plot_data.append(values)
                    labels.append(model_name)
                    colors.append(models[model_name]['color'])
                    positions.append(i)
        
        if not plot_data:
            print(f"  ✗ No valid data for {metric}")
            continue
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create boxplots
        bp = ax.boxplot(plot_data, 
                       positions=positions,
                       labels=labels,
                       patch_artist=True,
                       notch=True,  # Show confidence interval
                       showmeans=True,  # Show mean as well as median
                       meanprops=dict(marker='D', markeredgecolor='black', markerfacecolor='red'))
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Style the plot
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric, fontsize=12, fontweight='bold')
        ax.set_title(f'{metric} Comparison Across Models\nWatershed: {watershed_id}', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add horizontal line at key values
        if metric == 'F1' or metric == 'Accuracy':
            ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Baseline (0.5)')
        elif metric in ['Precision', 'Recall']:
            ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        elif metric == 'Kappa':
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='No Agreement')
            ax.axhline(y=0.2, color='gray', linestyle=':', alpha=0.3, label='Slight Agreement')
            ax.axhline(y=0.4, color='gray', linestyle=':', alpha=0.3, label='Fair Agreement')
        
        # Rotate x-axis labels if needed
        if len(labels) > 4:
            plt.xticks(rotation=45, ha='right')
        
        # Add statistics text
        stats_text = []
        for i, (data, label) in enumerate(zip(plot_data, labels)):
            median = np.median(data)
            mean = np.mean(data)
            stats_text.append(f"{label}: μ={mean:.3f}, M={median:.3f}")
        
        # Add text box with statistics
        textstr = '\n'.join(stats_text)
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.02, 0.02, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='bottom', bbox=props)

        # Set y-axis limits based on metric
        if metric in ['F1', 'Accuracy', 'Precision', 'Recall', 'ROC_AUC', 'PR_AUC']:
            ax.set_ylim(0, 1.05)
        elif metric == 'Kappa':
            ax.set_ylim(-1, 1)
        elif metric == 'MCC':
            ax.set_ylim(-1, 1)
        elif metric in ['actual_pos_frac', 'pred_pos_frac']:
            ax.set_ylim(0, max([d.max() for d in plot_data]) * 1.1)
        
        plt.tight_layout()
        
        # Save to temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            temp_path = tmp.name
        plt.savefig(temp_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Upload to S3
        s3_key = f"{output_folder}/{metric}_test_boxplots.png"
        try:
            s3_client.upload_file(temp_path, s3_bucket, s3_key)
            saved_plots[metric] = f"s3://{s3_bucket}/{s3_key}"
            print(f"  ✓ Saved {metric} boxplot")
        except Exception as e:
            print(f"  ✗ Failed to save {metric}: {str(e)}")
        finally:
            os.remove(temp_path)
    
    # Create summary comparison plot
    print("\nGenerating summary comparison plot...")
    
    # Select key metrics for summary
    key_metrics = ['F1', 'Precision', 'Recall', 'ROC_AUC', 'PR_AUC']
    
    fig, axes = plt.subplots(1, len(key_metrics), figsize=(20, 6))
    
    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        
        plot_data = []
        labels = []
        colors = []
        
        for model_name in available_models:
            df = model_data[model_name]
            if metric in df.columns:
                values = df[metric].dropna()
                if len(values) > 0:
                    plot_data.append(values)
                    labels.append(model_name)
                    colors.append(models[model_name]['color'])
        
        if plot_data:
            bp = ax.boxplot(plot_data, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=45)
            
            # Rotate labels
            for tick in ax.get_xticklabels():
                tick.set_rotation(45)
                tick.set_ha('right')
    
    plt.suptitle(f'Model Performance Summary - {watershed_id}', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save summary plot
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        temp_path = tmp.name
    plt.savefig(temp_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    s3_key = f"{output_folder}/summary_test_boxplots.png"
    try:
        s3_client.upload_file(temp_path, s3_bucket, s3_key)
        saved_plots['summary'] = f"s3://{s3_bucket}/{s3_key}"
        print("  ✓ Saved summary comparison plot")
    except Exception as e:
        print(f"  ✗ Failed to save summary: {str(e)}")
    finally:
        os.remove(temp_path)
    
    # Generate performance ranking table
    print("\nGenerating performance ranking...")
    
    ranking_data = []
    for model_name in available_models:
        df = model_data[model_name]
        row = {'Model': model_name}
        for metric in key_metrics:
            if metric in df.columns:
                row[f'{metric}_mean'] = df[metric].dropna().mean()
                row[f'{metric}_std'] = df[metric].dropna().std()
        ranking_data.append(row)
    
    ranking_df = pd.DataFrame(ranking_data)
    
    # Save ranking table
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as tmp:
        temp_csv = tmp.name
    ranking_df.to_csv(temp_csv, index=False)
    
    s3_key = f"{output_folder}/model_performance_ranking.csv"
    try:
        s3_client.upload_file(temp_csv, s3_bucket, s3_key)
        saved_plots['ranking'] = f"s3://{s3_bucket}/{s3_key}"
        print("  ✓ Saved performance ranking table")
    except Exception as e:
        print(f"  ✗ Failed to save ranking: {str(e)}")
    finally:
        os.remove(temp_csv)
    
    print(f"\n✅ Analysis complete! Generated {len(saved_plots)} outputs")
    print(f"   Output folder: s3://{s3_bucket}/{output_folder}/")
    
    return saved_plots
