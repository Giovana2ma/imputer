
import os
import sys
import yaml
import glob
import re
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from scipy import stats
try:
    import scikit_posthocs as sp
except ImportError:
    sp = None
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from deap import gp as deap_gp
import copy

# Add workspace root to path
sys.path.append(os.getcwd())

from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset
from data.missingness import generate_missing_data
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from gp.gp_imputer import GPImputer
from gp.primitives import setup_primitives

# Configurations
RESULTS_DIRS = [
    'results/gp_optimization',
    'results/optuna_optimization'
]
DATASETS_CONFIG_PATH = 'config/datasets_config.yaml'
MISSING_RATIOS = [0.1, 0.2, 0.3]
FOLDS = 5
SEED = 42

def parse_filename(filename):
    """
    Parses filename to extract algo, dataset, missing_ratio, fold.
    Pattern: best_params_{algo}_{dataset}_miss{ratio}_fold{fold}_{timestamp}.yaml
    """
    path = Path(filename)
    name = path.name
    
    # Regex to handle dataset names with underscores
    # best_params_gp_australian_credit_miss10_fold0_...
    # Algo is strictly gp, knn, mice, svd (no underscores inside algo name)
    match = re.match(r'best_params_([a-z]+)_(.+)_miss(\d+)_fold(\d+)_(\d{8}_\d{6})\.yaml', name)
    
    if match:
        algo = match.group(1)
        dataset = match.group(2)
        ratio_str = match.group(3)
        fold = int(match.group(4))
        
        # Convert ratio_str "10" to 0.1
        ratio = float(ratio_str) / 100.0
        
        return {
            'algo': algo,
            'dataset': dataset,
            'ratio': ratio,
            'fold': fold,
            'path': str(path.absolute())
        }
    return None

def build_config_map():
    """Builds a nested dictionary map of config files."""
    config_map = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for res_dir in RESULTS_DIRS:
        if not os.path.exists(res_dir):
            print(f"Warning: Directory {res_dir} does not exist.")
            continue
            
        files = glob.glob(os.path.join(res_dir, "*.yaml"))
        for f in files:
            info = parse_filename(f)
            if info:
                # info['dataset'] might use underscores like "spectf_heart"
                # which aligns with dataset keys usually
                config_map[info['dataset']][info['ratio']][info['fold']][info['algo']] = info['path']
                
    return config_map

def get_base_imputers_for_gp():
    """Return new instances of base imputers for GP."""
    return {
        'mean': MeanImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'median': MedianImputer(),
        'svd': SVDImputerWrapper(rank=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=SEED)
    }

def main():
    print("Starting Table Generation Script...")
    
    # 1. Load Configs
    dataset_configs = load_dataset_configs(DATASETS_CONFIG_PATH)
    config_map = build_config_map()
    
    # Determine datasets to process based on what we found in results
    found_datasets = sorted(list(config_map.keys()))
    print(f"Found results for datasets: {found_datasets}")
    
    raw_results = [] # Rows: (Dataset, Algo, Ratio, Fold, Score)
    
    for dataset_name in found_datasets:
        if dataset_name not in dataset_configs:
            print(f"Warning: Dataset {dataset_name} not found in datasets_config.yaml. Skipping.")
            continue
            
        print(f"\nProcessing Dataset: {dataset_name}")
        
        # Load Data
        try:
            X_full, y_full = load_and_preprocess_dataset(
                dataset_name, 
                dataset_configs[dataset_name], 
                verbose=False
            )
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            continue
            
        for ratio in MISSING_RATIOS:
            print(f"  Missing Ratio: {ratio}")
            
            # Generate Missingness (MCAR, Seed 42 - same as optimization)
            X_missing_full, _ = generate_missing_data(X_full.copy(), 'MCAR', ratio, seed=SEED)
            
            # K-Fold Structure
            skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
            
            # Iterate Folds
            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_full, y_full)):
                # Prepare Fold Data
                X_train_miss = X_missing_full[train_idx]
                X_test_miss = X_missing_full[test_idx]
                y_train = y_full[train_idx]
                y_test = y_full[test_idx]
                X_train_true = X_full[train_idx] # For GP reference
                
                # Normalize
                scaler = StandardScaler()
                X_train_norm = scaler.fit_transform(X_train_miss)
                X_test_norm = scaler.transform(X_test_miss)
                X_train_true_norm = scaler.transform(X_train_true)
                
                # --- 1. Baselines (Mean, Median) ---
                for algo_name, imputer_cls in [('mean', MeanImputer), ('median', MedianImputer)]:
                    imp = imputer_cls()
                    try:
                        imp.fit(X_train_norm)
                        X_train_imp = imp.transform(X_train_norm)
                        X_test_imp = imp.transform(X_test_norm)
                        
                        # Train Classifier
                        clf = LogisticRegression(n_jobs=1, random_state=SEED, max_iter=1000)
                        clf.fit(X_train_imp, y_train)
                        y_pred = clf.predict(X_test_imp)
                        f1 = f1_score(y_test, y_pred, average='weighted')
                        raw_results.append({
                            'Dataset': dataset_name,
                            'Algo': algo_name,
                            'Ratio': ratio,
                            'Fold': fold_idx,
                            'Score': f1
                        })
                    except Exception as e:
                        print(f"    Fold {fold_idx} {algo_name} failed: {e}")

                # --- 2. Optimized Baselines (KNN, MICE, SVD) ---
                for algo in ['knn', 'mice', 'svd']:
                    config_path = config_map[dataset_name][ratio][fold_idx].get(algo)
                    if config_path:
                        with open(config_path, 'r') as f:
                            best_params = yaml.safe_load(f)
                        
                        try:
                            # Extract nested best_params
                            params = best_params.get('best_params', best_params)
                            
                            if algo == 'knn':
                                imp = KNNImputerWrapper(**params)
                            elif algo == 'mice':
                                imp = MICEImputerWrapper(random_state=SEED, **params)
                            elif algo == 'svd':
                                imp = SVDImputerWrapper(**params)
                                
                            imp.fit(X_train_norm)
                            X_train_imp = imp.transform(X_train_norm)
                            X_test_imp = imp.transform(X_test_norm)
                            
                            clf = LogisticRegression(n_jobs=1, random_state=SEED, max_iter=1000)
                            clf.fit(X_train_imp, y_train)
                            y_pred = clf.predict(X_test_imp)
                            f1 = f1_score(y_test, y_pred, average='weighted')
                            raw_results.append({
                                'Dataset': dataset_name,
                                'Algo': algo,
                                'Ratio': ratio,
                                'Fold': fold_idx,
                                'Score': f1
                            })
                        except Exception as e:
                            print(f"    Fold {fold_idx} {algo} failed: {e}")
                
               # --- 3. GP Imputer ---
                gp_config_path = config_map[dataset_name][ratio][fold_idx].get('gp')
                if gp_config_path:
                    try:
                        # Load BASE config (for primitives, operators, etc.)
                        base_gp_config_path = 'config/gp_config_classifier.yaml'
                        with open(base_gp_config_path, 'r') as f:
                            full_gp_config = yaml.safe_load(f)

                        # Load OPTIMIZED params
                        with open(gp_config_path, 'r') as f:
                            optimized_results = yaml.safe_load(f)
                        
                        optimized_params = optimized_results.get('best_params', {})

                        # Merge optimized params into full config
                        if 'population_size' in optimized_params:
                            full_gp_config['population']['size'] = optimized_params['population_size']
                        if 'generations' in optimized_params:
                            full_gp_config['population']['generations'] = optimized_params['generations']
                        if 'max_depth' in optimized_params:
                            full_gp_config['tree']['max_depth'] = optimized_params['max_depth']
                        if 'crossover_rate' in optimized_params:
                            full_gp_config['evolution']['crossover_rate'] = optimized_params['crossover_rate']
                        if 'mutation_rate' in optimized_params:
                            full_gp_config['evolution']['mutation_rate'] = optimized_params['mutation_rate']
                        if 'vector_crossover_probability' in optimized_params:
                            full_gp_config['evolution']['vector_crossover_probability'] = optimized_params['vector_crossover_probability']
                        if 'feature_selection_probability' in optimized_params:
                            full_gp_config['evolution']['feature_selection_probability'] = optimized_params['feature_selection_probability']
                        if 'feature_mutation_probability' in optimized_params:
                            full_gp_config['evolution']['feature_mutation_probability'] = optimized_params['feature_mutation_probability']
                        if 'tournament_size' in optimized_params:
                            full_gp_config['evolution']['tournament_size'] = optimized_params['tournament_size']
                        
                        # Add seed if missing
                        if 'seed' not in full_gp_config:
                             full_gp_config['seed'] = SEED
                        
                        # Need to pre-calculate base imputers for GP
                        base_imputers = get_base_imputers_for_gp()
                        
                        # Pre-compute base outputs for GP (it expects them)
                        # We must replicate the GPImputer internal logic or just pass them
                        # optimize_gp_params.py calculated them externally.
                        
                        imputer_outputs_train = {}
                        imputer_outputs_test = {}
                        
                        base_imputers_fitted = {}

                        for name, imp in base_imputers.items():
                            imp.fit(X_train_norm)
                            imputer_outputs_train[name] = imp.transform(X_train_norm)
                            imputer_outputs_test[name] = imp.transform(X_test_norm)
                            base_imputers_fitted[name] = imp

                        # Init GP with MERGED config
                        gp_model = GPImputer(config=full_gp_config, original_dataset=X_train_true_norm)
                        
                        # Check if we can load the best program directly
                        best_program_strs = optimized_results.get('best_program_str')
                        
                        if best_program_strs:
                            # print(f"    Restoring evolved program from {gp_config_path}...")
                            
                            # 1. Setup minimal state needed for transform/reconstruction
                            gp_model.n_features_ = X_train_norm.shape[1]
                            
                            # 2. Setup Primitives
                            # We must pass the imputer outputs to get the same ARG names
                            gp_model.pset = setup_primitives(gp_model.config, imputer_outputs_train)
                            
                            # 3. Setup Toolbox (creates creator classes and registers compile)
                            gp_model._create_multitree_toolbox()
                            
                            # 4. Reconstruct Trees
                            trees = []
                            for s in best_program_strs:
                                tree = deap_gp.PrimitiveTree.from_string(s, gp_model.pset)
                                trees.append(tree)
                            
                            gp_model.best_individual_ = trees
                            
                            # Manually set ready state
                            # transform() only needs best_individual_ and toolbox (for compile)
                            
                        else:
                            print(f"    No program string found. Re-running evolution...")
                            gp_model.fit(
                                X_train_norm,
                                base_imputers=base_imputers_fitted,
                                imputer_outputs=imputer_outputs_train,
                                y_true=X_train_true_norm,
                                y_target=y_train 
                            )
                        
                        X_test_gp = gp_model.transform(X_test_norm, imputer_outputs=imputer_outputs_test)
                        X_train_gp = gp_model.transform(X_train_norm, imputer_outputs=imputer_outputs_train)

                        clf = LogisticRegression(n_jobs=1, random_state=SEED, max_iter=1000)
                        clf.fit(X_train_gp, y_train)
                        y_pred = clf.predict(X_test_gp)
                        f1 = f1_score(y_test, y_pred, average='weighted')
                        raw_results.append({
                            'Dataset': dataset_name,
                            'Algo': 'gp',
                            'Ratio': ratio,
                            'Fold': fold_idx,
                            'Score': f1
                        })
                        
                    except Exception as e:
                         print(f"    Fold {fold_idx} GP failed: {e}")

    # --- Generate LaTeX Table with Stats ---
    generate_latex_with_stats(raw_results)

def generate_latex_with_stats(results_list):
    if not results_list:
        print("No results to process.")
        return

    df_full = pd.DataFrame(results_list)
    
    # Calculate Mean/Std for aggregations
    grouped = df_full.groupby(['Dataset', 'Ratio', 'Algo'])['Score'].agg(['mean', 'std']).reset_index()
    
    # Pivot for statistical analysis (Wide Format: Index=[Dataset, Ratio, Fold], Columns=[Algo], Values=Score)
    pivot_stats = df_full.pivot_table(index=['Dataset', 'Ratio', 'Fold'], columns='Algo', values='Score')
    
    # Algorithms present
    algos = [c for c in ['mean', 'median', 'knn', 'mice', 'svd', 'gp'] if c in df_full['Algo'].unique()]
    
    # --- Statistical Analysis ---
    friedman_p = 1.0
    avg_ranks = None
    avg_ranks_by_rate = None
    wilcoxon_results_by_rate = {}
    
    # Friedman Test
    if len(algos) >= 3:
        # Drop missing
        pivot_clean = pivot_stats.dropna()
        if not pivot_clean.empty:
            friedman_stat, friedman_p = stats.friedmanchisquare(*[pivot_clean[a] for a in algos])
            print(f"\nFriedman Test: p={friedman_p:.4e}")
            
            # Ranks (Higher F1 is better -> ascending=False)
            ranks = pivot_clean[algos].rank(axis=1, ascending=False)
            avg_ranks = ranks.mean()
            avg_ranks_by_rate = ranks.groupby(level='Ratio').mean()
            print("Average Ranks:\n", avg_ranks)
            
    # Wilcoxon vs GP
    if 'gp' in algos:
        unique_rates = df_full['Ratio'].unique()
        for rate in sorted(unique_rates):
            wilcoxon_results_by_rate[rate] = {}
            # Filter for this rate
            try:
                # Need to filter pivot_stats for this rate
                df_rate = pivot_stats.xs(rate, level='Ratio')
                
                # Compare GP vs Others
                targets = [a for a in algos if a != 'gp']
                m = len(targets) # Bonferroni factor
                
                for algo in targets:
                    valid_data = df_rate[['gp', algo]].dropna()
                    if not valid_data.empty:
                        stat, p = stats.wilcoxon(valid_data['gp'], valid_data[algo], alternative='two-sided')
                        wilcoxon_results_by_rate[rate][algo] = p * m # Bonferroni
            except Exception as e:
                print(f"Error calculating Wilcoxon for rate {rate}: {e}")

    # --- Generate LaTeX Table ---
    # Rows: Dataset -> 10%, 20%, 30%
    # Cols: Algo (Mean +/- Std)
    
    latex_output = []
    latex_output.append(r"\begin{table}[ht]")
    latex_output.append(r"\centering")
    latex_output.append(r"\caption{F1 Score Comparison with Statistical Analysis}")
    latex_output.append(r"\resizebox{\textwidth}{!}{")
    
    # Header
    header = r"\begin{tabular}{ll" + "c" * len(algos) + "}"
    latex_output.append(header)
    latex_output.append(r"\hline")
    
    algo_header = " & ".join([a.upper() for a in algos])
    latex_output.append(f"Dataset & Miss. & {algo_header} \\\\")
    latex_output.append(r"\hline")
    
    datasets = sorted(df_full['Dataset'].unique())
    unique_rates = sorted(df_full['Ratio'].unique())
    
    for dataset in datasets:
        first_row = True
        for rate in unique_rates:
            rate_int = int(rate * 100)
            row_str = ""
            if first_row:
                row_str += f"{dataset.replace('_', ' ').title()} & {rate_int}\\%"
                first_row = False
            else:
                row_str += f" & {rate_int}\\%"
            
            # Identify best per row for boling
            row_means = {}
            for alg in algos:
                row = grouped[(grouped['Dataset'] == dataset) & (grouped['Ratio'] == rate) & (grouped['Algo'] == alg)]
                if not row.empty:
                    row_means[alg] = row['mean'].values[0]
            
            best_alg = max(row_means, key=row_means.get) if row_means else None
            
            for alg in algos:
                row = grouped[(grouped['Dataset'] == dataset) & (grouped['Ratio'] == rate) & (grouped['Algo'] == alg)]
                if not row.empty:
                    m = row['mean'].values[0]
                    s = row['std'].values[0]
                    cell = f"{m:.3f} $\\pm$ {s:.3f}"
                    if alg == best_alg:
                        cell = f"\\textbf{{{cell}}}"
                    row_str += f" & {cell}"
                else:
                    row_str += " & -"
            
            row_str += r" \\"
            latex_output.append(row_str)
        latex_output.append(r"\hline")
        
    # --- Ranks ---
    if avg_ranks is not None:
        latex_output.append(r"\hline")
        
        # Rank per rate
        if avg_ranks_by_rate is not None:
            for rate in sorted(avg_ranks_by_rate.index):
                rate_int = int(rate * 100)
                rank_row = f"\\textbf{{Avg. Rank ({rate_int}\\%)}} & -"
                for alg in algos:
                    if alg in avg_ranks_by_rate.columns:
                        rank_row += f" & {avg_ranks_by_rate.loc[rate, alg]:.2f}"
                    else:
                        rank_row += " & -"
                rank_row += r" \\"
                latex_output.append(rank_row)
        
        # Overall Rank
        rank_row = r"\textbf{Avg. Rank (All)} & -"
        for alg in algos:
            rank_row += f" & {avg_ranks[alg]:.2f}"
        rank_row += r" \\"
        latex_output.append(r"\hline")
        latex_output.append(rank_row)
        
        # Friedman p
        p_row = r"\multicolumn{2}{l}{\textit{Friedman p-val}} & \multicolumn{" + str(len(algos)) + r"}{c}{" + f"{friedman_p:.2e}" + r"} \\"
        latex_output.append(p_row)
        
    # --- Wilcoxon ---
    if wilcoxon_results_by_rate:
        latex_output.append(r"\hline")
        for rate in sorted(wilcoxon_results_by_rate.keys()):
            rate_int = int(rate * 100)
            res = wilcoxon_results_by_rate[rate]
            w_row = r"\multicolumn{2}{l}{\textit{Wilcoxon p-val (vs GP, " + str(rate_int) + r"\%})}} & "
            
            cells = []
            for alg in algos:
                if alg == 'gp':
                    cells.append("-")
                elif alg in res:
                    p = res[alg]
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
    latex_output.append(r"}")
    latex_output.append(r"\end{table}")
    
    final_latex = "\n".join(latex_output)
    
    output_file = "f1_score_summary_table.tex"
    with open(output_file, "w") as f:
        f.write(final_latex)
        
    print(f"\nLaTeX table saved to {output_file}")


if __name__ == "__main__":
    main()
