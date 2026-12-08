
import pandas as pd
import numpy as np

def generate_table():
    file_path = "results/gp_seed_experiment/gp_seeds_summary_20260125_021216.csv"
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return

    # Calculate Median and IQR per group
    def iqr(x):
        return x.quantile(0.75) - x.quantile(0.25)

    grouped = df.groupby(['dataset', 'missing_ratio'])['best_fitness'].agg(['median', iqr]).reset_index()
    
    # Sort for better presentation
    grouped = grouped.sort_values(by=['dataset', 'missing_ratio'])

    print("% LaTeX Table")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Median RMSE (Training) and IQR by Dataset and Missing Ratio}")
    print("\\label{tab:rmse_training}")
    print("\\begin{tabular}{lccc}")
    print("\\hline")
    print("\\textbf{Dataset} & \\textbf{Missing Ratio} & \\textbf{Median RMSE} & \\textbf{IQR} \\\\")
    print("\\hline")
    
    current_dataset = None
    
    for _, row in grouped.iterrows():
        dataset = row['dataset'].replace('_', ' ').title()
        missing_ratio = row['missing_ratio']
        median = row['median']
        iqr_val = row['iqr']
        
        # Prepare dataset name display (only first time)
        dataset_display = dataset if dataset != current_dataset else ""
        current_dataset = dataset
        
        print(f"{dataset_display} & {missing_ratio:.1f} & {median:.4f} & {iqr_val:.4f} \\\\")

    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")

if __name__ == "__main__":
    generate_table()
