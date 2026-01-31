import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_results(csv_path='results.csv', output_plot_name='lr_schedule_plot.png'):
    """
    Analyzes a YOLO training results.csv file to find the best epoch
    and plot the learning rate schedule.
    """
    
    try:
        # --- 1. Load Data ---
        df = pd.read_csv(csv_path)
        # Clean column names (remove leading/trailing spaces)
        df.columns = df.columns.str.strip()
        print(f"Successfully loaded '{csv_path}'.")

        # --- 2. Find and Print Best Epoch ---
        
        # Define the metric to use for "best"
        best_metric_col = 'metrics/mAP50(B)'
        
        if best_metric_col in df.columns:
            # Find the index (row number) of the best score
            best_epoch_index = df[best_metric_col].idxmax()
            
            # Get the data (as a Series) from that row
            best_epoch_data = df.loc[best_epoch_index]
            
            # Extract the specific values
            best_epoch_num = int(best_epoch_data['epoch'])
            best_score = best_epoch_data[best_metric_col]
            
            print("\n--- Best Epoch Information ---")
            print(f"📈 Best Epoch (based on max '{best_metric_col}'):")
            print(f"   Epoch Number: {best_epoch_num}")
            print(f"   Score: {best_score:.4f}")
        else:
            print(f"\nWarning: Column '{best_metric_col}' not found. Cannot determine best epoch.")

        # --- 3. Plot the LR Schedule ---
        
        # Find all columns that start with 'lr/'
        lr_cols = [col for col in df.columns if col.startswith('lr/')]
        
        if 'epoch' in df.columns and lr_cols:
            # Melt the DataFrame to a "long" format for easy plotting
            # 'id_vars' are the columns to keep
            # 'value_vars' are the columns to "unpivot"
            df_melted_lr = df.melt(
                id_vars=['epoch'], 
                value_vars=lr_cols, 
                var_name='Parameter Group',  # New column for 'lr/pg0', 'lr/pg1', etc.
                value_name='Learning Rate'    # New column for the actual LR value
            )
            
            print(f"\nIdentified LR columns for plotting: {lr_cols}")
            
            # Create the plot
            plt.figure(figsize=(12, 7))
            sns.set_theme(style="whitegrid")
            
            ax = sns.lineplot(
                data=df_melted_lr,
                x='epoch',
                y='Learning Rate',
                hue='Parameter Group', # Creates a different colored line for each group
                marker='o',             # Adds a marker to each data point
                markersize=5
            )
            
            ax.set_title('Learning Rate (LR) Schedule per Epoch', fontsize=16)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Learning Rate', fontsize=12)
            
            # Ensure x-axis shows integer epochs, especially if many epochs
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            
            plt.legend(title='LR Parameter Group')
            plt.tight_layout()
            
            # Save the plot
            plt.savefig(output_plot_name)
            print(f"✅ Successfully created and saved LR schedule plot to: {output_plot_name}")

        else:
            print("\nWarning: Could not create LR plot. 'epoch' column or LR columns ('lr/pg...') not found.")

    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    # This makes the script runnable from the command line
    # It will use 'results.csv' and save the plot as 'lr_schedule.png'
    analyze_results(csv_path='runs/detect/yolov12_baseline7/results.csv', output_plot_name='lr_schedule.png')