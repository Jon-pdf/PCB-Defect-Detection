import json
import pandas as pd

def flatten_metrics(data_dict):
    """Flattens the nested metrics dictionary into a single-level dictionary."""
    results = {}
    
    # Process overall metrics
    if 'overall' in data_dict:
        # Sort keys for consistent order
        for key in sorted(data_dict['overall'].keys()):
            value = data_dict['overall'][key]
            results[f"Overall - {key}"] = value
            
    # Process per-class metrics
    if 'per_class' in data_dict:
        # Sort class names for consistent order
        for class_name in sorted(data_dict['per_class'].keys()):
            metrics = data_dict['per_class'][class_name]
            # Sort metric names for consistent order
            for metric_name in sorted(metrics.keys()):
                value = metrics[metric_name]
                # Format: "class_name - metric_name"
                results[f"{class_name} - {metric_name}"] = value
                
    return results

try:
    # Load the baseline data
    with open('metrics/results_baseline.json', 'r') as f:
        baseline_data = json.load(f)

    # Load the enhanced data
    with open('metrics/results_enhanced.json', 'r') as f:
        enhanced_data = json.load(f)

    # Flatten both dictionaries
    baseline_flat = flatten_metrics(baseline_data)
    enhanced_flat = flatten_metrics(enhanced_data)

    # Create a pandas DataFrame for comparison
    # The keys from the flat dictionaries will align as the index
    comparison_df = pd.DataFrame({
        'Baseline': baseline_flat,
        'Enhanced': enhanced_flat
    })

    # Add a difference column to make comparison easier
    comparison_df['Difference (E - B)'] = comparison_df['Enhanced'] - comparison_df['Baseline']

    # Set display options for better readability
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    pd.set_option('display.precision', 4)

    print("--- PCB Defect Detection Model Comparison ---")
    print(comparison_df)

except FileNotFoundError as e:
    print(f"Error: Could not find file. Make sure 'results_baseline.json' and 'results_enhanced.json' are available.")
    print(e)
except Exception as e:
    print(f"An error occurred: {e}")