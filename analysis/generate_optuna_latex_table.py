import os
import sys
import glob
import yaml
import pandas as pd
import numpy as np
from scipy import stats
import scikit_posthocs as sp
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Add parent directory to path to import local modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from data.missingness import generate_missing_data
    from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset
    from evaluation.metrics import rmse
    from download_datasets import download_datasets
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
except ImportError:
    print("Could not import local modules. Make sure you are in the project root or analysis folder.")
    sys.exit(1)


def load_optuna_results():
    results_dir = '/scratch/giovana.assis/pocii/results/optuna_optimization'
    files = glob.glob(os.path.join(results_dir, 'best_params_*.yaml'))

    data = []

    for file_path in files:
        with open(file_path, 'r') as f:
            try:
                content = yaml.safe_load(f)
                
                dataset = content.get('dataset')
                imputer = content.get('imputer')
                missing_ratio = content.get('missing_ratio')
                test_score = content.get('test_score')
                fold = content.get('fold')
                
                if dataset and imputer and missing_ratio is not None and test_score is not None:
                    data.append({
                        'Dataset': dataset,
                        'Imputer': imputer.upper(), # Unify case
                        'Missing Rate': int(missing_ratio * 100),
                        'Fold': fold if fold is not None else 0,
                        'Score': test_score
                    })
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    
    return data

def load_gp_results():
    results_dir = '/scratch/giovana.assis/pocii/results/gp_optimization_teste'
    files = glob.glob(os.path.join(results_dir, 'best_params_*.yaml'))

    data = []

    for file_path in files:
        with open(file_path, 'r') as f:
            try:
                content = yaml.safe_load(f)
                
                dataset = content.get('dataset')
                imputer = content.get('imputer', 'GP')
                missing_ratio = content.get('missing_ratio')
                test_score = content.get('test_score')
                fold = content.get('fold')
                
                if dataset and missing_ratio is not None and test_score is not None:
                    data.append({
                        'Dataset': dataset,
                        'Imputer': str(imputer).upper(),
                        'Missing Rate': int(missing_ratio * 100),
                        'Fold': fold if fold is not None else 0,
                        'Score': test_score
                    })
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    
    return data

def calculate_baselines():
    print("\nCalculating Baselines (Mean/Median)...")
    
    ratios = [0.1, 0.2, 0.3]
    mechanism = 'MCAR'
    seed = 42

    dataset_configs = load_dataset_configs("config/datasets_config.yaml")
    datasets = list(dataset_configs.keys())

    results = []

    for dataset_name in datasets:
        # print(f"Processing {dataset_name}...")
        try:
            config = dataset_configs[dataset_name]
            X, y = load_and_preprocess_dataset(dataset_name, config, verbose=False, normalize=False)
            X = X.astype(float)
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            continue

        for missing_ratio in ratios:
            # print(f"  Missing Ratio: {missing_ratio}")
            
            X_missing_full, mask_full = generate_missing_data(
                X.copy(),
                mechanism=mechanism,
                missing_rate=missing_ratio,
                seed=seed
            )

            # 5-Fold Stratified CV
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            
            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_full, y)):
                X_train_miss = X_missing_full[train_idx]
                X_test_miss = X_missing_full[test_idx]
                X_test_true = X[test_idx]

                scaler = StandardScaler()
                scaler.fit(X_train_miss)
                
                X_train_miss = scaler.transform(X_train_miss)
                X_test_miss = scaler.transform(X_test_miss)
                X_test_true = scaler.transform(X_test_true)

                mask_test = np.isnan(X_test_miss)
                
                if not np.any(mask_test):
                     continue

                y_true_t = y[test_idx]

                for strategy in ['mean', 'median']:
                    imputer = SimpleImputer(strategy=strategy)
                    imputer.fit(X_train_miss)
                    
                    X_train_imputed = imputer.transform(X_train_miss)
                    X_test_imputed = imputer.transform(X_test_miss)
                    
                    # Train Classifier (Logistic Regression to match GP)
                    clf = LogisticRegression(solver='liblinear', n_jobs=1, random_state=seed)
                    clf.fit(X_train_imputed, y[train_idx])
                    
                    y_pred = clf.predict(X_test_imputed)
                    score = f1_score(y_true_t, y_pred, average='weighted')
                    
                    results.append({
                        'Dataset': dataset_name,
                        'Imputer': strategy.upper(),
                        'Missing Rate': int(missing_ratio * 100),
                        'Fold': fold_idx,
                        'Score': score
                    })

    return results

def main():
    # 0. Download datasets if not present
    print("Checking for datasets...")
    download_datasets()

    # 1. Load Optuna Results
    optuna_data = load_optuna_results()
    print(f"Loaded {len(optuna_data)} records from Optuna optimization.")

    # 2. Load GP Results
    gp_data = load_gp_results()
    print(f"Loaded {len(gp_data)} records from GP optimization.")
    
    # 3. Calculate Baselines
    baseline_data = calculate_baselines()
    print(f"Calculated {len(baseline_data)} records for baselines.")
    
    # 4. Combine
    all_data = optuna_data + gp_data + baseline_data
    df = pd.DataFrame(all_data)
    
    if df.empty:
        print("No data available.")
        return

    # 4. Process and Generate Table
    # Calculate Mean and Std for each group
    grouped = df.groupby(['Dataset', 'Missing Rate', 'Imputer'])['Score'].agg(['mean', 'std']).reset_index()
    
    # Define Column Order
    imputer_order = ['MEAN', 'MEDIAN', 'KNN', 'MICE', 'SVD', 'GP']
    
    # Check present imputers
    present_imputers = sorted(grouped['Imputer'].unique(), key=lambda x: imputer_order.index(x) if x in imputer_order else 999)
    
    datasets = sorted(grouped['Dataset'].unique())
    missing_rates = sorted(grouped['Missing Rate'].unique())
    
    # --- Statistical Analysis ---
    print("\nPerforming Statistical Analysis (Friedman + Nemenyi)...")
    
    # Create Pivot Table: Rows=(Dataset/Rate/Fold), Cols=Imputer
    # We need to make sure we have matching samples.
    pivot = df.pivot_table(index=['Dataset', 'Missing Rate', 'Fold'], columns='Imputer', values='Score')
    
    # Drop rows with missing values (if some algorithm failed for a specific fold)
    pivot_clean = pivot.dropna()
    print(f"Data points for statistics: {len(pivot_clean)} (dropped {len(pivot) - len(pivot_clean)})")
    
    avg_ranks_by_rate = None
    
    if len(pivot_clean) > 5 and len(present_imputers) > 1:
        # Friedman Test
        friedman_stat, friedman_p = stats.friedmanchisquare(*[pivot_clean[col] for col in present_imputers if col in pivot_clean.columns])
        print(f"Friedman Test: Statistic={friedman_stat:.4f}, p-value={friedman_p:.4e}")
        
        # Calculate Ranks (Higher score is better for F1, so ascending=False)
        ranks = pivot_clean[present_imputers].rank(axis=1, ascending=False)
        avg_ranks = ranks.mean()
        
        # Calculate ranks per missing rate
        avg_ranks_by_rate = ranks.groupby(level='Missing Rate').mean()

        print("\nAverage Ranks:")
        print(avg_ranks)
        
        # Nemenyi Test
        if friedman_p < 0.05:
            # Drop MultiIndex for scikit-posthocs compatibility
            pivot_nemenyi = pivot_clean[present_imputers].copy()
            pivot_nemenyi.index = range(len(pivot_nemenyi))
            nemenyi_pvals = sp.posthoc_nemenyi_friedman(pivot_nemenyi)
            print("\nNemenyi p-values:")
            print(nemenyi_pvals)
        else:
            nemenyi_pvals = None
    else:
        print("Not enough data for statistical tests.")
        avg_ranks = None
        friedman_p = 1.0

    # Wilcoxon Signed-Rank Test (Pairwise against GP) with Bonferroni Correction per Missing Rate
    print("\nPerforming Wilcoxon Signed-Rank Test (GP vs Others) with Bonferroni Correction per Missing Rate...")
    wilcoxon_results_by_rate = {} # {rate: {imp: p_adj}}
    
    if 'GP' in pivot_clean.columns:
        unique_rates = pivot_clean.index.get_level_values('Missing Rate').unique()
        
        for rate in sorted(unique_rates):
            print(f"\nMissing Rate: {rate}%")
            wilcoxon_results_by_rate[rate] = {}
            
            # Filter data for this rate
            # pivot_clean index is (Dataset, Missing Rate, Fold)
            try:
                df_rate = pivot_clean.xs(rate, level='Missing Rate') # This drops the level
            except KeyError:
                print(f"  No data for Missing Rate {rate}% in pivot table.")
                continue

            # Count valid comparisons for Bonferroni within this rate
            valid_imputers = [imp for imp in present_imputers if imp != 'GP' and imp in df_rate.columns]
            num_comparisons = len(valid_imputers)
            print(f"  Bonferroni correction factor (m): {num_comparisons}")

            if num_comparisons > 0:
                for imp in valid_imputers:
                     try:
                        # Alternative: two-sided
                        stat, p_val = stats.wilcoxon(df_rate['GP'], df_rate[imp])
                        
                        # Bonferroni adjustment
                        p_adj = min(1.0, p_val * num_comparisons)
                        
                        wilcoxon_results_by_rate[rate][imp] = p_adj
                        print(f"  GP vs {imp}: p-value={p_val:.4e}, p-adj={p_adj:.4e}")
                     except Exception as e:
                        print(f"  Could not calculate Wilcoxon for GP vs {imp} at {rate}%: {e}")

    # LaTeX Generation
    latex_output = []
    latex_output.append(r"\begin{table}[ht]")
    latex_output.append(r"\centering")
    latex_output.append(r"\resizebox{\textwidth}{!}{")  # Resize to fit
    latex_output.append(r"\caption{Imputation Results (F1 Score) - Test Set. \textbf{Bold} indicates best result. * indicates statistical significance (if applicable).}")
    
    col_def = "ll" + "c" * len(present_imputers)
    latex_output.append(r"\begin{tabular}{" + col_def + "}")
    latex_output.append(r"\hline")
    
    header = r"Dataset & Miss\% & " + " & ".join(present_imputers) + r" \\"
    latex_output.append(header)
    latex_output.append(r"\hline")
    
    for dataset in datasets:
        first_row = True
        for mr in missing_rates:
            row_str = ""
            if first_row:
                row_str += f"{dataset.replace('_', ' ').title()} & {mr}"
                first_row = False
            else:
                row_str += f" & {mr}"
            
            # Find best mean for bolding (Maximization for F1)
            row_means = {}
            for imp in present_imputers:
                subset = grouped[(grouped['Dataset'] == dataset) & 
                                 (grouped['Missing Rate'] == mr) & 
                                 (grouped['Imputer'] == imp)]
                if not subset.empty:
                    row_means[imp] = subset['mean'].values[0]
            
            if row_means:
                best_imp = max(row_means, key=row_means.get)
            else:
                best_imp = None

            for imp in present_imputers:
                subset = grouped[(grouped['Dataset'] == dataset) & 
                                 (grouped['Missing Rate'] == mr) & 
                                 (grouped['Imputer'] == imp)]
                
                if not subset.empty:
                    mean_val = subset['mean'].values[0]
                    std_val = subset['std'].values[0]
                    
                    val_str = f"{mean_val:.3f} \\pm {std_val:.3f}"
                    if imp == best_imp:
                        val_str = f"\\textbf{{{val_str}}}"
                        
                    row_str += f" & ${val_str}$"
                else:
                    row_str += " & -"
            
            row_str += r" \\"
            latex_output.append(row_str)
        latex_output.append(r"\hline")

    # Add Average Rank Row
    if avg_ranks is not None:
        latex_output.append(r"\hline")
        
        # Add Ranks per Missing Rate
        if avg_ranks_by_rate is not None:
            for rate in sorted(avg_ranks_by_rate.index):
                rank_row = f"\\textbf{{Avg. Rank ({rate}\\%)}} & -"
                for imp in present_imputers:
                    if imp in avg_ranks_by_rate.columns:
                        rank_row += f" & {avg_ranks_by_rate.loc[rate, imp]:.2f}"
                    else:
                        rank_row += " & -"
                rank_row += r" \\"
                latex_output.append(rank_row)
        
        rank_row = r"\textbf{Avg. Rank (All)} & -"
        for imp in present_imputers:
            if imp in avg_ranks:
                rank_row += f" & {avg_ranks[imp]:.2f}"
            else:
                rank_row += " & -"
        rank_row += r" \\"
        latex_output.append(r"\hline")
        latex_output.append(rank_row)
        
        # Add Friedman p-value row
        p_row = r"\multicolumn{2}{l}{\textit{Friedman p-val}} & \multicolumn{" + str(len(present_imputers)) + r"}{c}{" + f"{friedman_p:.2e}" + r"} \\"
        latex_output.append(p_row)
        
    # Add Wilcoxon p-value rows (GP vs Others) per Missing Rate
    if wilcoxon_results_by_rate:
        latex_output.append(r"\hline")
        for rate in sorted(wilcoxon_results_by_rate.keys()):
            w_row = r"\multicolumn{2}{l}{\textit{Wilcoxon p-val (vs GP, " + str(rate) + r"\%)}} & "
            cells = []
            for imp in present_imputers:
                if imp == 'GP':
                    cells.append("-")
                elif imp in wilcoxon_results_by_rate[rate]:
                    p = wilcoxon_results_by_rate[rate][imp]
                    # Bold if significant < 0.05
                    p_str = f"{p:.2e}"
                    if p < 0.05:
                        p_str = f"\\textbf{{{p_str}}}"
                    cells.append(p_str)
                else:
                    cells.append("-")
            w_row += " & ".join(cells) + r" \\"
            latex_output.append(w_row)
        
    latex_output.append(r"\hline")
    latex_output.append(r"\end{tabular}")
    latex_output.append(r"}") # End resizebox
    latex_output.append(r"\end{table}")
    
    final_latex = "\n".join(latex_output)
    
    print("\n" + "="*50)
    print(final_latex)
    print("="*50)
    
    output_path = 'results_table_combined.tex'
    with open(output_path, 'w') as f:
        f.write(final_latex)
    print(f"\nTable saved to {output_path}")

if __name__ == "__main__":
    main()
