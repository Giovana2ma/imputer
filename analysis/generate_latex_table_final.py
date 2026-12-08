import pandas as pd
import numpy as np
import scipy.stats as stats
import scikit_posthocs as sp
import re
from pathlib import Path

def main():
    csv_path = '/scratch/giovana.assis/pocii/test_f1_results.csv'
    output_tex_path = '/scratch/giovana.assis/pocii/f1_score_summary_table_final.tex'
    
    # 1. Load Data
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Normalize
    df['method'] = df['method'].str.lower()
    df['missing_ratio'] = df['missing_ratio'].round(1)
    
    # Filter datasets? Use all in CSV
    datasets = sorted(df['dataset'].unique())
    ratios = sorted(df['missing_ratio'].unique())
    methods = ['mean', 'median', 'knn', 'mice', 'svd', 'gp']
    
    # Ensure ordered methods exist in df
    available_methods = [m for m in methods if m in df['method'].unique()]
    
    print(f"Datasets: {len(datasets)}")
    print(f"Methods: {available_methods}")
    
    # 2. Compute Stats and Ranks
    # Pivot for statistical tests: Index=[Dataset, Ratio, Seed/Fold], Column=Method, Value=Score
    # We need a unique identifier for the fold/seed.
    # The CSV 'seed' col value is 'optuna' for everything except maybe GP?
    # This means we LOST the fold info in the CSV for earlier baselines :(
    # Wait, if seed is 'optuna', then we cannot distinguish folds.
    
    # However, let's look at duplicates again.
    # The previous script said: "Warning: Duplicate entries found. taking mean."
    # If there are duplicates with seed='optuna', and we take mean, we collapse everything to 1 value per dataset/ratio.
    # That means we have sample size = 1 per dataset! Friedman needs multiple samples (datasets can be samples).
    
    # If we use Dataset as the sample unit (N=10 datasets), we can do Friedman across datasets.
    # This is a common way to compare algorithms: "Is Algo A consistently better across diverse datasets?"
    
    # Let's aggregate by (Dataset, Ration) -> Mean Score.
    # Then for each Ratio, we have N=10 samples (datasets).
    # Then we run Friedman on those 10 samples.
    
    pivot = df.groupby(['dataset', 'missing_ratio', 'method'])['f1_score'].mean().reset_index()
    # Now Pivot: Index=[Dataset, MissingRatio], Columns=Method
    pivot = pivot.pivot_table(index=['dataset', 'missing_ratio'], columns='method', values='f1_score')
    
    # Now we have rows = (Dataset, Ratio).
    # For Friedman, we usually treat each "Dataset" as a block.
    # If we want to check significant difference overall, we can use all (Dataset, Ratio) pairs as samples (N=30).
    # But usually samples should be independent. Ratios on same dataset are dependent? Maybe.
    # Standard practice: Average rank across datasets.
    
    pivot_full = pivot.dropna()
    print(f"Data points corresponding to (Dataset, Ratio) pairs: {len(pivot_full)}")

    # Friedman Test
    friedman_p = 1.0
    avg_ranks = None
    avg_ranks_by_rate = None
    
    if len(available_methods) >= 3 and len(pivot_full) > 5:
        data_arrays = [pivot_full[m] for m in available_methods]
        stat, friedman_p = stats.friedmanchisquare(*data_arrays)
        print(f"Friedman p-value: {friedman_p}")
        
        # Ranks (Descending because F1)
        ranks = pivot_full[available_methods].rank(axis=1, ascending=False)
        avg_ranks = ranks.mean()
        avg_ranks_by_rate = ranks.groupby(level='missing_ratio').mean()
    
    # Wilcoxon vs GP
    wilcoxon_results = {} # {rate: {method: p_val}}
    if 'gp' in available_methods:
        for r in ratios:
            wilcoxon_results[r] = {}
            # Filter data for this ratio
            try:
                # Get the pivot subset for this ratio (Index is Dataset)
                # pivot has MultiIndex (dataset, ratio)
                df_r = pivot.xs(r, level='missing_ratio')
                
                # We have 10 data points (one per dataset). Is N=10 enough for Wilcoxon?
                # It's small but technically possible.
                
                # Bonferroni correction: number of comparisons
                others = [m for m in available_methods if m != 'gp']
                m_bonf = len(others)
                
                for other in others:
                    # Paired data (matched by dataset)
                    paired = df_r[['gp', other]].dropna()
                    if len(paired) >= 5: # Wilcoxon needs at least some samples
                        s, p = stats.wilcoxon(paired['gp'], paired[other], alternative='two-sided')
                        wilcoxon_results[r][other] = p * m_bonf
            except Exception as e:
                print(f"Error wilcoxon ratio {r}: {e}")


    # 3. Generate LaTeX
    latex = []
    latex.append(r"\begin{table}[ht]")
    latex.append(r"\centering")
    latex.append(r"\caption{F1 Score Comparison with Statistical Analysis}")
    latex.append(r"\resizebox{\textwidth}{!}{")
    
    # Columns: Dataset, Ratio, Method1, Method2...
    header_cols = "ll" + "c" * len(available_methods)
    latex.append(r"\begin{tabular}{" + header_cols + r"}")
    latex.append(r"\toprule")
    
    # Header Row
    header_row = " & ".join(["Dataset", "Ratio"] + [m.upper() for m in available_methods]) + r" \\"
    latex.append(header_row)
    latex.append(r"\midrule")
    
    # Data Rows
    # Calculate Mean/Std per group
    stats_df = df.groupby(['dataset', 'missing_ratio', 'method'])['f1_score'].agg(['mean', 'std']).reset_index()
    
    for ds in datasets:
        first_row = True
        for r in ratios:
            # Determine Best (highest mean)
            row_means = {}
            for m in available_methods:
                val = stats_df[(stats_df['dataset'] == ds) & (stats_df['missing_ratio'] == r) & (stats_df['method'] == m)]['mean']
                if not val.empty:
                    row_means[m] = val.values[0]
            
            if not row_means:
                continue
                
            best_m = max(row_means, key=row_means.get)
            
            # Construct Row
            ds_str = f"\\multirow[t]{{3}}{{*}}{{{ds.replace('_', ' ')}}}" if first_row else ""
            r_int = int(r * 100)
            row = f"{ds_str} & {r_int}"
            
            for m in available_methods:
                sub = stats_df[(stats_df['dataset'] == ds) & (stats_df['missing_ratio'] == r) & (stats_df['method'] == m)]
                if not sub.empty:
                    mu = sub['mean'].values[0]
                    sigma = sub['std'].values[0]
                    if pd.isna(sigma):
                        cell = f"{mu:.3f}"
                    else:
                        cell = f"{mu:.3f} $\\pm$ {sigma:.3f}"
                    if m == best_m:
                        cell = f"\\textbf{{{cell}}}"
                    row += f" & {cell}"
                else:
                    row += " & -"
            row += r" \\"
            latex.append(row)
            first_row = False
        latex.append(r"\cline{1-" + str(2 + len(available_methods)) + r"}")
    
    # Remove last cline and add midrule
    latex.pop() 
    latex.append(r"\midrule")
    
    # Ranks
    if avg_ranks is not None:
         # Per Rate
        if avg_ranks_by_rate is not None:
            for r in ratios:
                r_int = int(r * 100)
                row = f"\\textbf{{Avg. Rank ({r_int}\%)}} & -"
                for m in available_methods:
                    val = avg_ranks_by_rate.loc[r, m]
                    row += f" & {val:.2f}"
                row += r" \\"
                latex.append(row)
        
        # Overall
        row = r"\textbf{Avg. Rank (All)} & -"
        for m in available_methods:
            row += f" & {avg_ranks[m]:.2f}"
        row += r" \\"
        latex.append(row)
        
        # Friedman P
        latex.append(r"\midrule")
        p_str = f"{friedman_p:.2e}"
        if friedman_p < 0.05: p_str = f"\\textbf{{{p_str}}}"
        latex.append(r"\multicolumn{2}{l}{\textit{Friedman p-val}} & \multicolumn{" + str(len(available_methods)) + r"}{c}{" + p_str + r"} \\")

    # Wilcoxon
    if wilcoxon_results:
        latex.append(r"\midrule")
        for r in ratios:
            r_int = int(r * 100)
            row = f"\\multicolumn{{2}}{{l}}{{\\textit{{Wilcoxon p-val (vs GP, {r_int}\%)}}}} & "
            cells = []
            for m in available_methods:
                if m == 'gp':
                    cells.append("-")
                elif m in wilcoxon_results[r]:
                    p = wilcoxon_results[r][m]
                    s = f"{p:.2e}"
                    if p < 0.05: s = f"\\textbf{{{s}}}"
                    cells.append(s)
                else:
                    cells.append("-")
            row += " & ".join(cells) + r" \\"
            latex.append(row)
            
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"}")
    latex.append(r"\end{table}")
    
    final = "\n".join(latex)
    with open(output_tex_path, 'w') as f:
        f.write(final)
        
    print(f"Saved to {output_tex_path}")

if __name__ == "__main__":
    main()
