import os
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_class_counts(labels_path):
    """
    Scans a directory of YOLO TXT files and counts occurrences of each class index.

    Args:
        labels_path (str): The path to the 'labels' folder containing .txt files.

    Returns:
        Counter: A Counter object where keys are class indices (int) and 
                 values are the counts of each class.
    """
    class_counts = Counter()
    
    # Check if the directory exists
    if not os.path.isdir(labels_path):
        print(f"Error: Directory not found: {labels_path}")
        return class_counts

    try:
        # Loop over all .txt files in the directory
        for filename in os.listdir(labels_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(labels_path, filename)
                
                # Check if file is empty, skip if it is
                if os.path.getsize(file_path) == 0:
                    continue
                    
                with open(file_path, 'r') as f:
                    for line in f:
                        try:
                            # YOLO format: class_id x_center y_center width height
                            class_id = int(line.split()[0])
                            class_counts[class_id] += 1
                        except (IndexError, ValueError, TypeError):
                            # This handles empty lines or malformed content
                            print(f"Warning: Skipping malformed line in {filename}: '{line.strip()}'")
                            
    except Exception as e:
        print(f"An error occurred while processing {labels_path}: {e}")
        
    return class_counts

def main():
    """
    Main function to analyze class distribution for train, val, and test splits.
    """
    # --- Configuration ---
    base_data_path = "data/PCB_DATASET/yolo" 
    class_names = {
        0: "missing_hole",
        1: "mouse_bite",
        2: "open_circuit",
        3: "short",
        4: "spur",
        5: "spurious_copper"
    }
    
    splits = ["train", "val", "test"]
    # ---------------------

    all_dataframes = []
    total_counts = Counter()

    print("--- Analyzing Class Distributions ---")

    for split in splits:
        labels_dir = os.path.join(base_data_path, split, "labels")
        print(f"\nProcessing: {labels_dir}")
        
        counts = get_class_counts(labels_dir)
        
        if not counts:
            print(f"No labels found or directory missing for '{split}' split.")
            continue

        # --- Create DataFrame for this split ---
        df = pd.DataFrame.from_dict(counts, orient='index', columns=['Count'])
        df = df.sort_index() # Sort by class ID
        df['Class Name'] = df.index.map(class_names).fillna(f'Unknown_Class_ID')
        df['Split'] = split
        df['Percentage'] = (df['Count'] / df['Count'].sum() * 100).round(2)
        
        # Reorder columns for clarity
        df = df.reset_index().rename(columns={'index': 'Class ID'})
        df = df[['Split', 'Class ID', 'Class Name', 'Count', 'Percentage']]

        all_dataframes.append(df)
        total_counts.update(counts) # Add this split's counts to the total

        # --- Print Summary for the split ---
        print(f"\n📊 Summary for '{split}' Split:")
        print(df.to_string(index=False))
        print("-" * 50)
        print(f"Total Labels in '{split}': {df['Count'].sum()}")
        print("-" * 50)

    # --- Overall Summary ---
    if not all_dataframes:
        print("No data processed. Exiting.")
        return

    # Concatenate all dataframes for a combined view and plotting
    combined_df = pd.concat(all_dataframes, ignore_index=True)

    print("\n\n📈 Overall Dataset Summary:")
    
    # Create total summary DataFrame
    total_df = pd.DataFrame.from_dict(total_counts, orient='index', columns=['Count'])
    total_df = total_df.sort_index()
    total_df['Class Name'] = total_df.index.map(class_names).fillna('Unknown_Class_ID')
    total_df['Percentage'] = (total_df['Count'] / total_df['Count'].sum() * 100).round(2)
    total_df = total_df.reset_index().rename(columns={'index': 'Class ID'})
    total_df = total_df[['Class ID', 'Class Name', 'Count', 'Percentage']]

    print(total_df.to_string(index=False))
    print("-" * 50)
    print(f"Total Labels in Dataset: {total_df['Count'].sum()}")
    print("-" * 50)

    # --- Generate Plots ---
    # Create an 'outputs' directory to save plots
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 1. Plot: Absolute Counts per Split
        plt.figure(figsize=(15, 8))
        sns.barplot(data=combined_df, x='Class Name', y='Count', hue='Split')
        plt.title('Class Counts per Dataset Split')
        plt.ylabel('Count')
        plt.xlabel('Class Name')
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Split')
        plt.tight_layout()
        plot_path_counts = os.path.join(output_dir, "class_counts_per_split.png")
        plt.savefig(plot_path_counts)
        print(f"\nSaved plot to: {plot_path_counts}")

        # 2. Plot: Percentage Distribution per Split
        plt.figure(figsize=(15, 8))
        sns.barplot(data=combined_df, x='Class Name', y='Percentage', hue='Split')
        plt.title('Class Distribution (Percentage) per Dataset Split')
        plt.ylabel('Percentage (%)')
        plt.xlabel('Class Name')
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Split')
        plt.tight_layout()
        plot_path_percent = os.path.join(output_dir, "class_distribution_per_split.png")
        plt.savefig(plot_path_percent)
        print(f"Saved plot to: {plot_path_percent}")

        # 3. Plot: Total Dataset Distribution
        plt.figure(figsize=(12, 7))
        sns.barplot(data=total_df, x='Class Name', y='Count', palette='viridis')
        plt.title('Total Class Distribution (All Splits)')
        plt.ylabel('Total Count')
        plt.xlabel('Class Name')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plot_path_total = os.path.join(output_dir, "total_class_distribution.png")
        plt.savefig(plot_path_total)
        print(f"Saved plot to: {plot_path_total}")
        
        plt.close('all') # Close all figures to free up memory
    
    except Exception as e:
        print(f"An error occurred during plotting: {e}")


if __name__ == "__main__":
    main()