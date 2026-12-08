import pandas as pd
import numpy as np
import sys

def generate_rmse_latex(gp_csv_path='test_rmse_results_incremental.csv', baseline_csv_path='baseline_test_rmse_results.csv'):
    # Load GP Data
    try:
        gp_df = pd.read_csv(gp_csv_path)
        gp_df['method'] = 'GP'
    except FileNotFoundError:
        print(f"Error: File {gp_csv_path} not found.")
        return

    # Load Baseline Data
    try:
        base_df = pd.read_csv(baseline_csv_path)
        base_df = base_df.rename(columns={'imputer': 'method'})
    except FileNotFoundError:
        print(f"Error: File {baseline_csv_path} not found.")
        return

    # Combine for processing consistent with F1 script
    # (Though we keep them separate mostly)
    
    # Get unique Datasets and Ratios
    datasets = sorted(list(set(gp_df['dataset'].unique()) | set(base_df['dataset'].unique())))
    ratios = sorted(list(set(gp_df['missing_ratio'].unique()) | set(base_df['missing_ratio'].unique())))
    
    # Pre-calculate GP stats (Mean/Std)
    gp_stats = gp_df.groupby(['dataset', 'missing_ratio'])['test_rmse'].agg(['mean', 'std']).reset_index()
    
    # Pivot Baselines columns=[method]
    baseline_pivoted = base_df.pivot_table(index=['dataset', 'missing_ratio'], columns='method', values='test_rmse', aggfunc='mean')
    
    # Determine Baseline Methods present
    methods = sorted(base_df['method'].unique())
    # Ensure Mean/Median come first or last? Alphabetical is fine for now, matches F1.
    
    # Start LaTeX
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\resizebox{\\textwidth}{!}{")
    print("\\begin{tabular}{lcccccc}")
    print("\\hline")
    
    # Header
    header = "Dataset & Ratio & " + " & ".join([m.upper().replace('_', ' ') for m in methods]) + " & GP (Mean $\\pm$ Std) \\\\"
    print(header)
    print("\\hline")
    
    for ds in datasets:
        # Check if dataset has any results in either
        ds_has_data = (gp_df['dataset'] == ds).any() or (base_df['dataset'] == ds).any()
        if not ds_has_data:
            continue
            
        display_name = ds.replace('_', ' ').title()
        
        # We process ratios in order
        ds_ratios = ratios # Assumes all datasets run on all ratios usually, or filter check
        # Filter ratios that actually exist for this dataset to determine multirow count correctly
        valid_ratios = []
        for r in ds_ratios:
             if ((gp_df['dataset'] == ds) & (gp_df['missing_ratio'] == r)).any() or \
                ((base_df['dataset'] == ds) & (base_df['missing_ratio'] == r)).any():
                valid_ratios.append(r)
        
        if not valid_ratios:
            continue
            
        first_row = True
        for r in valid_ratios:
            row_str = ""
            if first_row:
                row_str += f"\\multirow{{{len(valid_ratios)}}}{{*}}{{{display_name}}} & {r*100:.0f}\\%"
                first_row = False
            else:
                row_str += f" & {r*100:.0f}\\%"
            
            # Find Best Value (Lowest RMSE)
            best_val = float('inf')
            
            # Check Baselines
            row_vals = {}
            for m in methods:
                if (ds, r) in baseline_pivoted.index:
                    val = baseline_pivoted.loc[(ds, r), m]
                    if pd.notna(val):
                        row_vals[m] = val
                        if val < best_val:
                            best_val = val
            
            # Check GP
            gp_mean = np.nan
            gp_std = np.nan
            has_gp = False
            
            gp_row = gp_stats[(gp_stats['dataset'] == ds) & (gp_stats['missing_ratio'] == r)]
            if not gp_row.empty:
                gp_mean = gp_row['mean'].values[0]
                gp_std = gp_row['std'].values[0]
                has_gp = True
                if pd.notna(gp_mean):
                    if gp_mean < best_val:
                        best_val = gp_mean
            
            # Build Row String
            
            # Baselines
            for m in methods:
                val = row_vals.get(m, np.nan)
                if pd.isna(val):
                    row_str += " & -"
                else:
                    # Check for bold
                    if val <= best_val + 1e-6:
                        row_str += f" & \\textbf{{{val:.4f}}}"
                    else:
                        row_str += f" & {val:.4f}"
            
            # GP
            if has_gp and pd.notna(gp_mean):
                mean_str = f"{gp_mean:.4f}"
                if gp_mean <= best_val + 1e-6:
                    mean_str = f"\\textbf{{{mean_str}}}"
                
                # Handle NaN std if single seed
                if pd.isna(gp_std):
                    gp_std = 0.0
                    
                row_str += f" & {mean_str} $\\pm$ {gp_std:.4f}"
            else:
                row_str += " & -"
            
            row_str += " \\\\"
            print(row_str)
        print("\\hline")

    print("\\end{tabular}")
    print("}")
    print("\\caption{Test RMSE Comparison (Mean $\\pm$ Std for GP) - Lower is Better}")
    print("\\label{tab:test_rmse_comparison}")
    print("\\end{table}")

if __name__ == "__main__":
    generate_rmse_latex()
