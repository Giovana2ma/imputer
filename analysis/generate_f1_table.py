import pandas as pd
import numpy as np

def generate_f1_latex():
    df = pd.read_csv('test_f1_results.csv')
    
    # Pivot / Aggregate
    # We want: Index=[Dataset, Ratio], Columns=[Method], Values=Score
    
    datasets = sorted(df['dataset'].unique())
    ratios = sorted(df['missing_ratio'].unique())
    
    # Pre-calculate GP stats
    gp_df = df[df['method'] == 'GP']
    gp_stats = gp_df.groupby(['dataset', 'missing_ratio'])['f1_score'].agg(['mean', 'std']).reset_index()
    
    # Baselines
    baseline_df = df[df['method'] != 'GP']
    # If multiple seeds for baselines exist, we aggregate. Logic says 'optuna' is unique per config
    # but let's be safe and take mean if duplicates exist.
    baseline_pivoted = baseline_df.pivot_table(index=['dataset', 'missing_ratio'], columns='method', values='f1_score', aggfunc='mean')
    
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\resizebox{\\textwidth}{!}{")
    print("\\begin{tabular}{lcccccc}")
    print("\\hline")
    # Determine columns dynamically
    methods = sorted(baseline_df['method'].unique())
    header = "Dataset & Ratio & " + " & ".join([m.upper() for m in methods]) + " & GP (Mean $\\pm$ Std) \\\\"
    print(header)
    print("\\hline")
    
    for ds in datasets:
        # Check if dataset has any results
        ds_subset = df[df['dataset'] == ds]
        if ds_subset.empty: continue
        
        display_name = ds.replace('_', ' ').title()
        
        # Determine number of ratios for multirow
        ds_ratios = sorted(ds_subset['missing_ratio'].unique())
        
        first_row = True
        for r in ds_ratios:
            row_str = ""
            if first_row:
                row_str += f"\\multirow{{{len(ds_ratios)}}}{{*}}{{{display_name}}} & {r*100:.0f}\\%"
                first_row = False
            else:
                row_str += f" & {r*100:.0f}\\%"
            
            # Baselines
            best_val = -1.0
            best_is_gp = False
            
            # Find best value in row for bolding
            row_vals = {}
            for m in methods:
                 if (ds, r) in baseline_pivoted.index:
                    val = baseline_pivoted.loc[(ds, r), m]
                    if not np.isnan(val):
                        row_vals[m] = val
                        if val > best_val:
                            best_val = val
            
            # GP Stat
            gp_mean, gp_std = 0, 0
            has_gp = False
            gp_row = gp_stats[(gp_stats['dataset'] == ds) & (gp_stats['missing_ratio'] == r)]
            if not gp_row.empty:
                gp_mean = gp_row['mean'].values[0]
                gp_std = gp_row['std'].values[0]
                has_gp = True
                if gp_mean > best_val:
                    best_val = gp_mean
                    best_is_gp = True
                elif gp_mean == best_val: # Tie
                    # Keep as is, handle bolding later
                    pass
            
            # Print columns
            for m in methods:
                val = row_vals.get(m, np.nan)
                if np.isnan(val):
                    row_str += " & -"
                else:
                    if val >= best_val - 1e-6: # Tolerance
                        row_str += f" & \\textbf{{{val:.4f}}}"
                    else:
                        row_str += f" & {val:.4f}"
            
            # GP Column
            if has_gp:
                if np.isnan(gp_mean):
                     row_str += " & -"
                else:
                    mean_str = f"{gp_mean:.4f}"
                    if gp_mean >= best_val - 1e-6:
                        mean_str = f"\\textbf{{{mean_str}}}"
                    row_str += f" & {mean_str} $\\pm$ {gp_std:.4f}"
            else:
                row_str += " & -"
                
            row_str += " \\\\"
            print(row_str)
        print("\\hline")

    print("\\end{tabular}")
    print("}")
    print("\\caption{F1 Score Comparison (Mean $\\pm$ Std for GP)}")
    print("\\label{tab:f1_results}")
    print("\\end{table}")

if __name__ == "__main__":
    generate_f1_latex()
